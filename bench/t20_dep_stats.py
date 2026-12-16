#!/usr/bin/env python3
"""T20 Commit 1: CPU-only dependency statistics for ExecuteSequences parallelism.

Parses zstd frames via tools/edu_oracle.py across:
  - data/*.chunk.bin (committed bitshuffle-zstd chunks)
  - data/pac/*.chunk.bin (committed pac-zstd fixtures)
  - real gate cases ($SLABITZ_EXAMPLES): silicon_u16, ceo2_u32, thaumatin_u16 (zstd3 & pac-zstd)
  - T06 feature matrix corpus (tests/run_features.py)
  - T07 version compat committed subset (tests/data/compat/manifest.json)

Measures:
  1. Frame / block / sequence geometry
  2. Approach 1: block-level wave parallelism
  3. Approach 2: within-block sequence batching (B = 32, 64, 128, 256) with literals-first
  4. Approach 3: sequence-range chunking across workgroups (C = 256, 512, 1024)
  5. Resolved match offset histogram
"""
from __future__ import print_function, division

import argparse
import glob
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from tools.edu_oracle import run_oracle  # noqa: E402
import run_features as rf  # noqa: E402
from py23 import from_le  # noqa: E402

ZSTD_MAGIC = 0xFD2FB528
SKIP_BASE = 0x184D2A50

OFF_BUCKETS = [
    ("==1", lambda o: o == 1),
    ("2..31", lambda o: 2 <= o <= 31),
    ("32..255", lambda o: 32 <= o <= 255),
    ("256..4k", lambda o: 256 <= o <= 4095),
    ("4k..16k", lambda o: 4096 <= o <= 16383),
    ("16k..64k", lambda o: 16384 <= o <= 65535),
    ("64k..128k", lambda o: 65536 <= o <= 131071),
    (">=128k", lambda o: o >= 131072),
]


def parse_lit_size(blk_bytes):
    """Return regenerated literal byte count from a compressed block's literals header."""
    h0 = blk_bytes[0]
    ltype = h0 & 3
    sf = (h0 >> 2) & 3
    if ltype in (0, 1):  # raw or RLE
        if sf in (0, 2):
            return h0 >> 3
        if sf == 1:
            return (h0 >> 4) | (blk_bytes[1] << 4)
        return (h0 >> 4) | (blk_bytes[1] << 4) | (blk_bytes[2] << 12)
    # compressed or treeless
    if sf in (0, 1):
        v = h0 | (blk_bytes[1] << 8) | (blk_bytes[2] << 16)
        return (v >> 4) & 0x3FF
    if sf == 2:
        v = h0 | (blk_bytes[1] << 8) | (blk_bytes[2] << 16) | (blk_bytes[3] << 24)
        return (v >> 4) & 0x3FFF
    # sf == 3
    v = from_le(blk_bytes[:5])
    return (v >> 4) & 0x3FFFF


def split_blocks(frame_bytes):
    """Return [(btype, bsize, body_bytes)] for a single zstd frame."""
    info = rf.parse_frame_header(frame_bytes)
    pos = info["header_end"]
    out = []
    while True:
        bh = from_le(frame_bytes[pos:pos + 3])
        last = bh & 1
        btype = (bh >> 1) & 3
        bsize = (bh >> 3) & 0x3FFFFF
        pos += 3
        if btype == 0:
            body = frame_bytes[pos:pos + bsize]
            pos += bsize
        elif btype == 1:
            body = frame_bytes[pos:pos + 1]
            pos += 1
        elif btype == 2:
            body = frame_bytes[pos:pos + bsize]
            pos += bsize
        else:
            raise ValueError("reserved block type")
        out.append((btype, bsize, body))
        if last:
            break
    return out


def split_zst_frames(buf):
    """Split a possibly concatenated/skippable zstd stream into single zstd frames."""
    frames = []
    for item in rf.classify_stream(buf):
        if item[0] == "z":
            frames.append(item[1])
    return frames


def bshuf_block_frames(chunk):
    """Extract zstd frames from a bitshuffle-zstd chunk."""
    total, blk = struct.unpack(">QI", chunk[:12])
    pos, left, out = 12, total, []
    while left > 0:
        (n,) = struct.unpack(">I", chunk[pos:pos + 4])
        out.append(chunk[pos + 4:pos + 4 + n])
        pos += 4 + n
        left -= min(blk, left)
    return out


class Stats:
    def __init__(self, name):
        self.name = name
        self.frames = 0
        self.blocks_all = 0
        self.blocks_cmp = 0
        self.blocks_per_frame = []
        self.seqs_per_cmp_block = []
        self.total_bytes = 0
        self.lit_bytes = 0
        self.match_bytes = 0
        self.total_seqs = 0
        # Approach 1: block waves
        self.b_wave0 = 0
        self.b_waves_per_frame = []
        self.b_max_wave = 0
        # Approach 2: batching B in {32, 64, 128, 256}
        self.batches = {B: dict(batches=0, matches=0, round0_matches=0,
                                match_bytes=0, round0_bytes=0, rounds_sum=0)
                        for B in (32, 64, 128, 256)}
        # Approach 3: sequence chunks C in {256, 512, 1024}
        self.chunks = {C: dict(chunks=0, wave0=0, waves_sum=0, blocks=0)
                       for C in (256, 512, 1024)}
        # Offset histogram
        self.off_hist = {k: 0 for k, _ in OFF_BUCKETS}

    def add_frame(self, frame_bytes):
        blocks = split_blocks(frame_bytes)
        d = run_oracle(frame_bytes)
        out_len = len(d["_output"])

        seqcounts = [v[0] for v in d.get("SEQCOUNT", [])]
        seqs_list = d.get("SEQ", [])
        offs_list = [v[0] for v in d.get("OFFS", [])]

        sc_idx = 0
        sq_idx = 0
        of_idx = 0
        dst_pos = 0

        # Track all blocks in the frame for Approach 1
        frame_blocks = []  # (beg, end, wave)
        cmp_in_frame = 0

        for btype, bsize, body in blocks:
            self.blocks_all += 1
            if btype in (0, 1):
                blk_beg = dst_pos
                blk_end = dst_pos + bsize
                frame_blocks.append((blk_beg, blk_end, 0))
                dst_pos = blk_end
                continue

            # Compressed block
            self.blocks_cmp += 1
            cmp_in_frame += 1
            nseq = seqcounts[sc_idx]
            sc_idx += 1
            self.seqs_per_cmp_block.append(nseq)

            lit_sz = parse_lit_size(body)
            blk_seqs = []
            if nseq > 0:
                raw_seq = seqs_list[sq_idx]
                sq_idx += 1
                assert len(raw_seq) == 3 * nseq
                for j in range(nseq):
                    ll = raw_seq[3 * j]
                    ml = raw_seq[3 * j + 1]
                    off = offs_list[of_idx]
                    of_idx += 1
                    blk_seqs.append((ll, ml, off))

            blk_beg = dst_pos
            min_src = blk_beg
            sum_ll = 0
            sum_ml = 0
            seq_records = []  # (dst_beg, dst_end, src_beg, src_read_end, ll, ml, off)
            for ll, ml, off in blk_seqs:
                self.total_seqs += 1
                sum_ll += ll
                sum_ml += ml
                for k, pred in OFF_BUCKETS:
                    if pred(off):
                        self.off_hist[k] += 1
                        break
                m_dst_beg = dst_pos + ll
                m_dst_end = m_dst_beg + ml
                m_src_beg = m_dst_beg - off
                m_src_read_end = min(m_src_beg + ml, m_dst_beg)
                if ml > 0 and m_src_beg < min_src:
                    min_src = m_src_beg
                seq_records.append((m_dst_beg, m_dst_end, m_src_beg, m_src_read_end, ll, ml, off))
                dst_pos = m_dst_end

            rem_lit = lit_sz - sum_ll
            assert rem_lit >= 0
            dst_pos += rem_lit
            blk_end = dst_pos
            self.lit_bytes += lit_sz
            self.match_bytes += sum_ml

            # Approach 1: wave level for this compressed block
            if min_src >= blk_beg:
                w = 0
                self.b_wave0 += 1
            else:
                w = 1 + max(pw for pbeg, pend, pw in frame_blocks
                            if pend > min_src and pbeg < blk_beg)
            frame_blocks.append((blk_beg, blk_end, w))

            # Approach 2: batching B in {32, 64, 128, 256}
            for B in (32, 64, 128, 256):
                st = self.batches[B]
                for s0 in range(0, len(seq_records), B):
                    batch = seq_records[s0:s0 + B]
                    st["batches"] += 1
                    rounds = []
                    max_r = 0
                    for idx, (db, de, sb, sre, ll, ml, off) in enumerate(batch):
                        if ml == 0:
                            rounds.append(0)
                            continue
                        r = 0
                        for j in range(idx):
                            jdb, jde, _, _, _, jml, _ = batch[j]
                            if jml > 0 and jde > sb and jdb < sre:
                                if rounds[j] + 1 > r:
                                    r = rounds[j] + 1
                        rounds.append(r)
                        if r > max_r:
                            max_r = r
                        st["matches"] += 1
                        st["match_bytes"] += ml
                        if r == 0:
                            st["round0_matches"] += 1
                            st["round0_bytes"] += ml
                    st["rounds_sum"] += (max_r + 1)

            # Approach 3: sequence chunks C in {256, 512, 1024}
            for C in (256, 512, 1024):
                cst = self.chunks[C]
                cst["blocks"] += 1
                chunk_info = []  # (cbeg, cend, cwave)
                for s0 in range(0, max(1, len(seq_records)), C):
                    sub = seq_records[s0:s0 + C]
                    if not sub:
                        continue
                    cbeg = sub[0][0] - sub[0][4]  # seq_dst_beg of first seq
                    cend = sub[-1][1]
                    _srcs = [r[2] for r in sub if r[5] > 0]
                    cmin_src = min(_srcs) if _srcs else cbeg
                    if cmin_src >= cbeg:
                        cw = 0
                        cst["wave0"] += 1
                    else:
                        # Might read from earlier chunks in this block (or earlier block)
                        prev_w = [pw for pbeg, pend, pw in chunk_info
                                  if pend > cmin_src and pbeg < cbeg]
                        cw = (1 + max(prev_w)) if prev_w else 0
                        if cw == 0:
                            cst["wave0"] += 1
                    chunk_info.append((cbeg, cend, cw))
                    cst["chunks"] += 1
                if chunk_info:
                    cst["waves_sum"] += (max(x[2] for x in chunk_info) + 1)

        assert sc_idx == len(seqcounts)
        assert sq_idx == len(seqs_list)
        assert of_idx == len(offs_list)
        assert dst_pos == out_len, "%d != %d" % (dst_pos, out_len)

        self.frames += 1
        self.total_bytes += out_len
        self.blocks_per_frame.append(cmp_in_frame)
        if frame_blocks:
            mw = max(w for _, _, w in frame_blocks) + 1
            self.b_waves_per_frame.append(mw)
            if mw > self.b_max_wave:
                self.b_max_wave = mw


def med(xs):
    if not xs:
        return 0
    s = sorted(xs)
    return s[len(s) // 2]


def print_stats(st):
    print("\n=== %s ===" % st.name)
    print("  frames=%d  total_out=%d B  cmp_blocks=%d (all=%d)  seqs=%d  lit_share=%.1f%%" % (
        st.frames, st.total_bytes, st.blocks_cmp, st.blocks_all, st.total_seqs,
        100.0 * st.lit_bytes / max(1, st.lit_bytes + st.match_bytes)))
    if st.blocks_per_frame:
        print("  cmp_blocks/frame: min=%d med=%d max=%d" % (
            min(st.blocks_per_frame), med(st.blocks_per_frame), max(st.blocks_per_frame)))
    if st.seqs_per_cmp_block:
        print("  seqs/cmp_block:   min=%d med=%d max=%d" % (
            min(st.seqs_per_cmp_block), med(st.seqs_per_cmp_block), max(st.seqs_per_cmp_block)))
    # Approach 1
    avg_waves = sum(st.b_waves_per_frame) / max(1, len(st.b_waves_per_frame))
    print("  [A1 block-waves] wave0=%d/%d (%.1f%%)  avg_waves/frame=%.2f  max_waves=%d  par(blocks/waves)=%.2fx" % (
        st.b_wave0, st.blocks_cmp, 100.0 * st.b_wave0 / max(1, st.blocks_cmp),
        avg_waves, st.b_max_wave, st.blocks_all / max(1, sum(st.b_waves_per_frame))))
    # Approach 2
    for B in (32, 64, 128, 256):
        b = st.batches[B]
        if b["matches"] == 0:
            continue
        print("  [A2 batch=%3d]   round0_matches=%.1f%%  round0_bytes=%.1f%%  avg_rounds=%.2f  matches/round=%.1f" % (
            B,
            100.0 * b["round0_matches"] / b["matches"],
            100.0 * b["round0_bytes"] / max(1, b["match_bytes"]),
            b["rounds_sum"] / max(1, b["batches"]),
            b["matches"] / max(1, b["rounds_sum"])))
    # Approach 3
    for C in (256, 512, 1024):
        c = st.chunks[C]
        if c["chunks"] == 0:
            continue
        print("  [A3 chunk=%4d]  chunks=%d  wave0=%.1f%%  avg_waves/blk=%.2f  par(chunks/waves)=%.2fx" % (
            C, c["chunks"], 100.0 * c["wave0"] / c["chunks"],
            c["waves_sum"] / max(1, c["blocks"]),
            c["chunks"] / max(1, c["waves_sum"])))
    # Offsets
    tot_m = max(1, st.total_seqs)
    parts = ["%s:%.1f%%" % (k, 100.0 * st.off_hist[k] / tot_m) for k, _ in OFF_BUCKETS]
    print("  [offsets]        " + "  ".join(parts))


def collect_data_fixtures():
    st = Stats("data/*.chunk.bin")
    for p in sorted(glob.glob(os.path.join(ROOT, "data", "*.chunk.bin"))):
        if "tail3" in p:
            continue
        for fr in bshuf_block_frames(open(p, "rb").read()):
            st.add_frame(fr)
    return st


def collect_pac_fixtures():
    st = Stats("data/pac/*zstd*")
    for p in sorted(glob.glob(os.path.join(ROOT, "data", "pac", "*.json"))):
        meta = json.load(open(p))
        if meta["codec"] != "zstd":
            continue
        cbin = open(os.path.join(ROOT, "data", "pac", meta["case"] + ".chunk.bin"), "rb").read()
        idx = json.load(open(os.path.join(ROOT, "data", "pac", meta["case"] + ".index")))
        for e in idx:
            ch = cbin[e["offset"]:e["offset"] + e["length"]]
            for fr in bshuf_block_frames(ch):
                st.add_frame(fr)
    return st


def collect_features():
    st = Stats("T06 features")
    entries = rf.make_libzstd_corpus() + rf.make_handbuilt_corpus()
    for name, data, exp in entries:
        if exp != "decode":
            continue
        for fr in split_zst_frames(data):
            st.add_frame(fr)
    return st


def collect_compat():
    st = Stats("T07 compat (committed)")
    mpath = os.path.join(ROOT, "tests", "data", "compat", "manifest.json")
    manifest = json.load(open(mpath))
    cdir = os.path.dirname(mpath)
    for e in manifest["entries"]:
        if e["expectation"] != "decode":
            continue
        raw = open(os.path.join(cdir, e["file"]), "rb").read()
        if e["kind"] == "bshuf":
            for fr in bshuf_block_frames(raw):
                st.add_frame(fr)
        else:
            for fr in split_zst_frames(raw):
                st.add_frame(fr)
    return st


def collect_real(frames_per_case=2):
    import gate
    out = []
    cases = [
        ("silicon", "u16", "mask0", "zstd3"),
        ("silicon", "u16", "maskmax-1", "zstd3"),
        ("silicon", "u16", "mask0", "pac-zstd"),
        ("silicon", "u16", "maskmax-1", "pac-zstd"),
        ("ceo2", "u32", "mask0", "zstd3"),
        ("ceo2", "u32", "maskmax-1", "zstd3"),
        ("ceo2", "u32", "mask0", "pac-zstd"),
        ("ceo2", "u32", "maskmax-1", "pac-zstd"),
        ("thaumatin", "u16", "mask0", "zstd3"),
        ("thaumatin", "u16", "mask0", "pac-zstd"),
    ]
    pac_holder = [None]
    for data, dt, mask, codec in cases:
        st = Stats("real %s/%s_%s_%s" % (codec, data, dt, mask))
        fr = gate.cpu_frames_real(data, dt, mask, frames_per_case)
        chunks = gate.encode_real(codec, fr, pac_holder)
        for ch in chunks:
            for zfr in bshuf_block_frames(ch):
                st.add_frame(zfr)
        out.append(st)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-frames", type=int, default=2)
    ap.add_argument("--skip-real", action="store_true")
    a = ap.parse_args()

    all_st = [
        collect_data_fixtures(),
        collect_pac_fixtures(),
        collect_features(),
        collect_compat(),
    ]
    if not a.skip_real:
        all_st.extend(collect_real(a.real_frames))
    for st in all_st:
        assert st.frames > 0 and st.total_bytes > 0, "empty stats for %s" % st.name
        print_stats(st)


if __name__ == "__main__":
    main()
