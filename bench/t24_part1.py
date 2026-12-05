#!/usr/bin/env python3
"""T24 Part 1: where does nvCOMP zstd win? Per-cell kernel times against sequence statistics.

Three steps (bench/t24_part1.sbatch runs them all):

  ksig KDIR OUT.json      on the GPU: (registers, static shared bytes, block x) of every slabitz
                          kernel cubin in KDIR. Every slabitz entry is named main_0, so this
                          signature is how nsys kernel rows are given their kernel names.
  stats DUMPDIR OUT.json  on the CPU: per dumped chunk (bench/nvcomp_decode.py --dump-dir), the
                          zstd frames, blocks, sequences, literal bytes (Huffman-coded and raw),
                          match bytes, decoded by tools/edu_oracle.py and checked byte-exact
                          against the bitshuffled block.
  table --sqlite S --ksig K --stats T [--json OUT]
                          per (case, zstd block size): nvCOMP kernel time and its per-kernel
                          split, slabitz kernel time per stage group, and the statistics; then
                          least-squares fits of each tool's time against the statistics.

Times are nsys kernel durations (no syncs between kernels), the median over reps >= 2 of the
NVTX ranges "<tool>|<case>|<codec>|<rep>" written by bench/nvcomp_decode.py.

Python 2/3 subset, but the stats step needs tools/edu_oracle.py (Python 3).
"""
from __future__ import division, print_function

import bisect
import collections
import ctypes
import glob
import json
import os
import re
import sqlite3
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# slabitz kernel -> stage group (decode path only)
GROUPS = [
    ("parse", ("BshufWalkZstd", "BshufWalkChunks", "ParseFrames", "ParseCompressedBlocks",
               "ComputeDestBlockOffsets", "InitResources", "PrefixSum", "ComputePrefixSum",
               "MemsetMemcpy", "FinalizeStatus", "PropagateFseIndex")),
    ("literals", ("DecodeHuffmanWeights", "DecompressHuffmanWeights",
                  "InitHuffmanTableAndDecompressLiterals")),
    ("sequences", ("InitFseTable", "DecompressSequences", "DecompressSequencesMultiStream",
                   "PrefixSequenceOffsets", "FinaliseSequenceOffsets", "CheckSequenceOffsets")),
    ("execute", ("ExecuteSequences",)),
    ("unshuffle", ("BitUnshuffleSlow", "BitUnshuffleWarp")),
]
GROUP_OF = dict((k, g) for g, ks in GROUPS for k in ks)


# ---------------------------------------------------------------- ksig (GPU)

def kernel_table():
    """[(name, cubin relative path, block x)] from src/sbz_kernels_gen.h."""
    rx = re.compile(r'\{ "(\w+)", "([\w/]+\.cubin)", "main_0", (\d+),')
    out = []
    with open(os.path.join(ROOT, "src", "sbz_kernels_gen.h")) as f:
        for line in f:
            m = rx.search(line)
            if m:
                out.append((m.group(1), m.group(2), int(m.group(3))))
    assert len(out) >= 25, "kernel table not found"
    return out


def sigkey(s):
    return (s["regs"], s["smem"], s["local"], s["block"])


def cmd_ksig(kdir, out):
    cu = ctypes.CDLL("libcuda.so.1")
    dev, ctx = ctypes.c_int(), ctypes.c_void_p()
    assert cu.cuInit(0) == 0
    assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
    assert cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0
    sig = []
    for name, rel, bx in kernel_table():
        path = os.path.join(kdir, rel)
        if not os.path.exists(path):
            continue
        mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
        assert cu.cuModuleLoad(ctypes.byref(mod), path.encode()) == 0, path
        assert cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"main_0") == 0, path
        regs, smem, local = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        assert cu.cuFuncGetAttribute(ctypes.byref(regs), 4, fn) == 0   # NUM_REGS
        assert cu.cuFuncGetAttribute(ctypes.byref(smem), 1, fn) == 0   # SHARED_SIZE_BYTES
        assert cu.cuFuncGetAttribute(ctypes.byref(local), 3, fn) == 0  # LOCAL_SIZE_BYTES
        sig.append({"name": name, "regs": regs.value, "smem": smem.value, "local": local.value,
                    "block": bx})
        cu.cuModuleUnload(mod)
    keys = collections.Counter(sigkey(s) for s in sig)
    for s in sig:
        s["unique"] = keys[sigkey(s)] == 1
    with open(out, "w") as f:
        json.dump(sig, f, indent=1)
    print("%d kernels, %d with a unique signature" % (len(sig), sum(s["unique"] for s in sig)))


# ---------------------------------------------------------------- stats (CPU)

def split_blocks(chunk, elem):
    """[(zstd frame bytes, bitshuffled block bytes)] of one bitshuffle-zstd chunk; the raw tail
    (elements past the last multiple of 8) is skipped, as in nvcomp_decode.split_blocks."""
    total, bb = struct.unpack_from(">QI", chunk, 0)
    pos, done, blocks = 12, 0, []
    while done < total:
        n = min(bb, total - done)
        nn = n - n % (8 * elem)
        if nn == 0:
            break
        (cl,) = struct.unpack_from(">I", chunk, pos)
        blocks.append((chunk[pos + 4:pos + 4 + cl], nn))
        pos += 4 + cl
        done += nn
        if nn != n:
            pos += n - nn
            done += n - nn
    return blocks


def chunk_stats(chunk, elem):
    sys.path.insert(0, ROOT)
    from tools.edu_oracle import run_oracle
    s = collections.OrderedDict((k, 0) for k in (
        "frames", "compressed_zblocks", "seqs", "out_bytes", "comp_bytes", "match_bytes", "lit_bytes",
        "huf_lit_bytes", "huf_sections", "raw_sections", "rle_sections", "treeless_sections"))
    for zst, nbytes in split_blocks(chunk, elem):
        d = run_oracle(zst)
        out = d["_output"]
        assert len(out) == nbytes, (len(out), nbytes)
        s["frames"] += 1
        s["out_bytes"] += nbytes
        s["comp_bytes"] += len(zst)
        s["compressed_zblocks"] += len(d.get("SEQCOUNT", []))
        for seq in d.get("SEQ", []):
            for j in range(0, len(seq), 3):
                s["seqs"] += 1
                s["match_bytes"] += seq[j + 1]
        for v in d.get("LITS", []):
            s["huf_lit_bytes"] += len(v)
        for v in d.get("LITBLK", []):
            s[("raw_sections", "rle_sections", "huf_sections", "treeless_sections")[v[0]]] += 1
    s["lit_bytes"] = s["out_bytes"] - s["match_bytes"]
    return s


def cmd_stats(dump_dir, out):
    res = {}
    for p in sorted(glob.glob(os.path.join(dump_dir, "*_zstd_*.chunk"))):
        base = os.path.basename(p)[:-len(".chunk")]
        case, _, bb = base.rsplit("_", 2)
        elem = int(re.search(r"_u(\d+)_", case).group(1)) // 8
        with open(p, "rb") as f:
            chunk = f.read()
        s = chunk_stats(chunk, elem)
        with open(p[:-len(".chunk")] + ".nframes") as f:
            s["nframes"] = int(f.read())
        res["%s|%s" % (case, bb)] = s
        print(base, dict(s))
        sys.stdout.flush()
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


# ---------------------------------------------------------------- table

# Kernels that share a (regs, smem, local, block) signature on sm_89, told apart by their place
# in the zstd decode launch order (src/sbz_chain.c): name for the first launch of the group in a
# call, for the last, and for those in between. Checked against a trace: BshufWalkZstd (grid 1),
# ParseFrames x2, DecompressSequencesMultiStream; ParseCompressedBlocks, ExecuteSequences.
BY_ORDER = {
    frozenset(("ParseFrames", "DecompressSequencesMultiStream", "BshufWalkChunks",
               "BshufWalkZstd")):
        ("BshufWalkZstd", "ParseFrames", "DecompressSequencesMultiStream"),
    frozenset(("ParseCompressedBlocks", "ExecuteSequences")):
        ("ParseCompressedBlocks", "ParseCompressedBlocks", "ExecuteSequences"),
}


def name_rows(rows, sig):
    """Kernel name per nsys row [(dur us, regs, smem, local, block)] of one call."""
    groups = collections.defaultdict(list)
    for s in sig:
        groups[sigkey(s)].append(s["name"])
    names, seen = [], collections.defaultdict(list)
    for i, (_, regs, smem, local, bx) in enumerate(rows):
        key = (regs, smem, local, bx)
        g = groups.get(key)
        if not g:
            # CUPTI can report more registers than cuFuncGetAttribute (seen: FinalizeStatus
            # 10 -> 16); accept the one kernel with the same smem, local and block, fewer regs.
            near = [s["name"] for s in sig if (s["smem"], s["local"], s["block"]) ==
                    (smem, local, bx) and s["regs"] < regs]
            g = near if len(near) == 1 else None
        if not g:
            names.append("slabitz?(%d,%d,%d,%d)" % key)
        elif len(g) == 1:
            names.append(g[0])
        else:
            names.append(None)
            seen[key].append(i)
    for key, idx in seen.items():
        rule = BY_ORDER.get(frozenset(groups[key]))
        for j, i in enumerate(idx):
            if rule is None:
                names[i] = "+".join(sorted(groups[key]))
            else:
                names[i] = rule[0] if j == 0 else (rule[2] if j == len(idx) - 1 else rule[1])
    return names


def load_ranges(db, sig):
    """{(tool, case, codec): [ {kernel name: us} per rep >= 2 ]}"""
    q = ("select k.start, k.end, s.value, k.registersPerThread, k.staticSharedMemory, "
         "k.localMemoryPerThread, k.blockX "
         "from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName "
         "order by k.start")
    kern = db.execute(q).fetchall()
    ks = [k[0] for k in kern]
    rng = db.execute("select text, start, end from NVTX_EVENTS "
                     "where text is not null and end is not null").fetchall()
    agg = collections.defaultdict(list)
    for text, s, e in rng:
        p = text.split("|")
        if len(p) != 4 or int(p[3]) < 2:
            continue
        i = bisect.bisect_left(ks, s)
        per, sl = collections.defaultdict(float), []
        while i < len(kern) and kern[i][0] <= e:
            st, en, nm, regs, smem, local, bx = kern[i]
            if nm == "main_0":
                sl.append(((en - st) / 1e3, regs, smem, local, bx))
            else:
                per[nm] += (en - st) / 1e3
            i += 1
        for row, nm in zip(sl, name_rows(sl, sig)):
            per[nm] += row[0]
        if per:
            agg[(p[0], p[1], p[2])].append(per)
    return agg


def median(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def med_split(reps):
    names = set()
    for r in reps:
        names.update(r)
    return dict((n, median([r.get(n, 0.0) for r in reps])) for n in names)


def lstsq(rows, ys):
    """Least squares y = X b with an intercept column; returns (b, r2). numpy if present."""
    import numpy as np
    X = np.array([[1.0] + list(r) for r in rows])
    y = np.array(ys)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X.dot(b)
    tot = ((y - y.mean()) ** 2).sum()
    return list(b), (1.0 - (res ** 2).sum() / tot) if tot > 0 else float("nan")


def cmd_table(a):
    with open(a.ksig) as f:
        sig = json.load(f)
    stats = {}
    for p in a.stats:
        with open(p) as f:
            stats.update(json.load(f))
    cells = []
    for sq, bb in zip(a.sqlite, a.block):
        agg = load_ranges(sqlite3.connect(sq), sig)
        for (tool, case, codec), reps in agg.items():
            if codec != "zstd" or tool != "nvcomp":
                continue
            sb = agg.get(("slabitz", case, codec))
            st = stats.get("%s|%d" % (case, bb))
            if not sb or not st:
                print("skip %s %d: slabitz %s stats %s" % (case, bb, bool(sb), bool(st)))
                continue
            nv = med_split(reps)
            sl = med_split(sb)
            grp = collections.defaultdict(float)
            for k, v in sl.items():
                grp[GROUP_OF.get(k, "other")] += v
            cells.append({"case": case, "block": bb, "nv": nv, "sb": sl, "sb_groups": dict(grp),
                          "nv_us": sum(nv.values()), "sb_us": sum(sl.values()),
                          "stats": st})
    cells.sort(key=lambda c: (c["block"], c["case"]))
    out = []
    w = out.append
    w("Kernel times are us per call (16 frames, 14 for thaumatin u32; nsys, median of reps). "
      "Statistics are per call (one frame's chunk x frames).")
    w("")
    w("| block | case | comp MB | Huff lit MB | raw lit MB | seqs k | mean ML | nvCOMP us | "
      "slabitz us | no unshuf | ratio | lit | seq | exec | unshuf | parse+other |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in cells:
        st, g = c["stats"], c["sb_groups"]
        f = st["nframes"]
        nounsh = c["sb_us"] - g.get("unshuffle", 0.0)
        w("| %d | %s | %.2f | %.2f | %.2f | %.1f | %.1f | %.0f | %.0f | %.0f | %.2f | %.0f | %.0f "
          "| %.0f | %.0f | %.0f |" % (
              c["block"], c["case"], f * st["comp_bytes"] / 1e6, f * st["huf_lit_bytes"] / 1e6,
              f * (st["lit_bytes"] - st["huf_lit_bytes"]) / 1e6, f * st["seqs"] / 1e3,
              st["match_bytes"] / max(1, st["seqs"]), c["nv_us"], c["sb_us"], nounsh,
              nounsh / c["nv_us"], g.get("literals", 0), g.get("sequences", 0),
              g.get("execute", 0), g.get("unshuffle", 0),
              g.get("parse", 0) + g.get("other", 0)))
    w("")
    feats = [("comp_bytes", "compressed bytes"), ("huf_lit_bytes", "Huffman literal bytes"),
             ("lit_bytes", "all literal bytes"), ("seqs", "sequences"),
             ("frames", "zstd frames"), ("out_bytes", "output bytes")]
    for bb in sorted(set(c["block"] for c in cells)):
        sel = [c for c in cells if c["block"] == bb]
        if len(sel) < 4:
            continue
        w("Fits, block %d (%d cells), time us = a + b * feature (per call); R^2:" % (bb, len(sel)))
        w("")
        w("| feature | nvCOMP R^2 | nvCOMP b (ns/unit) | slabitz (no unshuf) R^2 | "
          "slabitz b (ns/unit) |")
        w("|---|---|---|---|---|")
        for k, label in feats:
            x = [[c["stats"]["nframes"] * c["stats"][k]] for c in sel]
            bn, rn = lstsq(x, [c["nv_us"] for c in sel])
            ys = [c["sb_us"] - c["sb_groups"].get("unshuffle", 0.0) for c in sel]
            bs, rs = lstsq(x, ys)
            w("| %s | %.3f | %.3g | %.3f | %.3g |" % (label, rn, 1e3 * bn[1], rs, 1e3 * bs[1]))
        w("")
        w("Two features, Huffman literal bytes + sequences: time = a + b1 lit + b2 seq")
        w("")
        x = [[c["stats"]["nframes"] * c["stats"]["huf_lit_bytes"],
              c["stats"]["nframes"] * c["stats"]["seqs"]] for c in sel]
        for label, ys in (("nvCOMP", [c["nv_us"] for c in sel]),
                          ("slabitz (no unshuf)",
                           [c["sb_us"] - c["sb_groups"].get("unshuffle", 0.0) for c in sel])):
            b, r = lstsq(x, ys)
            w("- %s: a %.0f us, b1 %.3g ns/literal byte, b2 %.3g ns/sequence, R^2 %.3f" % (
                label, b[0], 1e3 * b[1], 1e3 * b[2], r))
        w("")
    txt = "\n".join(out)
    print(txt)
    if a.md:
        with open(a.md, "w") as f:
            f.write(txt + "\n")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(cells, f, indent=1)
    unknown = set(k for c in cells for k in c["sb"] if k.startswith("slabitz?"))
    if unknown:
        print("unattributed slabitz kernels: %s" % sorted(unknown))
    nvk = collections.defaultdict(float)
    for c in cells:
        for k, v in c["nv"].items():
            nvk[k] += v / c["nv_us"] / len(cells)
    print("nvCOMP mean share per kernel: %s" % dict((k, round(v, 3)) for k, v in nvk.items()))


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("ksig")
    p.add_argument("kdir")
    p.add_argument("out")
    p = sub.add_parser("stats")
    p.add_argument("dump_dir")
    p.add_argument("out")
    p = sub.add_parser("table")
    p.add_argument("--sqlite", action="append", required=True)
    p.add_argument("--block", action="append", type=int, required=True,
                   help="zstd block bytes of each --sqlite, in the same order")
    p.add_argument("--ksig", required=True)
    p.add_argument("--stats", action="append", required=True)
    p.add_argument("--md", default="")
    p.add_argument("--json", default="")
    a = ap.parse_args()
    if a.cmd == "ksig":
        cmd_ksig(a.kdir, a.out)
    elif a.cmd == "stats":
        cmd_stats(a.dump_dir, a.out)
    elif a.cmd == "table":
        assert len(a.sqlite) == len(a.block)
        cmd_table(a)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
