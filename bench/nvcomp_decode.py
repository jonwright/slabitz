#!/usr/bin/env python3
"""nvCOMP vs slabitz decode on the 12-case matrix, for profiling under nsys.

Encodes each case with slabitz (LZ4 56 KiB blocks, ZSTD 248 KiB blocks, 16 frames), splits the
chunks into their bitshuffle blocks on the host, and times

  nvcomp  : one batched nvCOMP decode of all blocks (output = bitshuffled bytes, NO unshuffle)
  slabitz : decode_device of the same chunks (decode + unshuffle)

Every timed call is wrapped in an NVTX range  "<tool>|<case>|<codec>|<rep>"  with a stream
synchronise inside it, so nsys kernel rows can be assigned to calls (see nvcomp_decode_report.py).
nvCOMP output is checked block by block against CPU lz4 / libzstd before timing.

  nsys profile -o out python3 bench/nvcomp_decode.py --reps 5

T24 options: --codecs zstd (skip LZ4), --zstd-block N (zstd bitshuffle block bytes, default
253952), --dump-dir DIR (write each case's first chunk, after checking every frame's chunk is
the same bytes, for bench/t24_part1.py's sequence statistics).

Python 3 only: the nvCOMP bindings (nvidia.nvcomp) exist only for Python 3.
"""
from __future__ import print_function, division

import argparse
import ctypes
import glob
import os
import struct
import sys
import time

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "bench"))
sys.path.insert(0, os.path.join(_ROOT, "tests"))
# SBZ_T24_SLABITZ_ROOT: take the slabitz package (and its build) from another checkout, e.g. main/.
sys.path.insert(0, os.environ.get("SBZ_T24_SLABITZ_ROOT") or _ROOT)
from py23 import perf_counter, median, as_bytes  # noqa: E402
_NV = os.environ.get("SLABITZ_NVCOMP_PATH") or os.path.join(
    os.environ.get("SLABITZ_DEV_ROOT", ""), "shared", "nvcomp")
sys.path.insert(0, _NV)

from lz4_compat import lz4_block  # noqa: E402
from zstd_compat import zstd  # noqa: E402
import slabitz  # noqa: E402
from slabitz import _backend_drv as drv  # noqa: E402
from docs_matrix import load_matrix_cases  # noqa: E402
from nvidia import nvcomp  # noqa: E402

_nvtx = None
for p in glob.glob("/cvmfs/hpc.esrf.fr/software/packages/ubuntu24.04/x86_64/cuda/12.*/targets/"
                   "x86_64-linux/lib/libnvToolsExt.so.1"):
    try:
        _nvtx = ctypes.CDLL(p)
        _nvtx.nvtxRangePushA.argtypes = [ctypes.c_char_p]
        break
    except OSError:
        pass


class Range:
    def __init__(self, name):
        self.name = name.encode()

    def __enter__(self):
        if _nvtx:
            _nvtx.nvtxRangePushA(self.name)

    def __exit__(self, *a):
        if _nvtx:
            _nvtx.nvtxRangePop()


def split_blocks(chunk, elem):
    """(payload_offset, payload_len, out_len) per compressed block, and raw tail length."""
    total, bb = struct.unpack_from(">QI", chunk, 0)
    pos, done, blocks = 12, 0, []
    while done < total:
        n = min(bb, total - done)
        nn = n - n % (8 * elem)
        if nn == 0:
            break
        (cl,) = struct.unpack_from(">I", chunk, pos)
        blocks.append((pos + 4, cl, nn))
        pos += 4 + cl
        done += nn
        if nn != n:
            pos += n - nn
            done += n - nn
    return blocks


def best(ts):
    return median(ts)


def run_case(name, dt, mode, frame, nframes, reps, tools, dec, stream, lz4_bb=57344, bshuf=None,
             codecs=("lz4", "zstd"), zstd_bb=253952, dump_dir=None):
    esz = frame.dtype.itemsize
    frames = np.ascontiguousarray(np.broadcast_to(frame, (nframes,) + frame.shape).copy())
    raw = frames.nbytes
    d_src = drv.asarray(frames)
    for codec, cname, bb in ((slabitz.LZ4, "lz4", lz4_bb), (slabitz.ZSTD, "zstd", zstd_bb)):
        if cname not in codecs:
            continue
        bound = slabitz.encode_bound(esz, bb, nframes, frame.nbytes)
        d_dst = drv.empty((bound,), np.uint8)
        d_offs = drv.empty((nframes + 1,), np.uint64)
        dec.encode_device(d_src, d_dst, chunk_offs=d_offs, codec=codec, block_bytes=bb,
                          nframes=nframes, stream=stream)
        dec.wait()
        offs = d_offs.get(stream=stream)
        comp = d_dst.get(stream=stream)
        case = "%s_u%d_%s" % (name, esz * 8, mode)
        ratio = raw / int(offs[nframes])
        out = {"case": case, "codec": cname, "raw": raw, "nframes": nframes, "ratio": ratio}
        if dump_dir:
            c0 = comp[int(offs[0]):int(offs[1])].tobytes()
            for f in range(1, nframes):
                assert comp[int(offs[f]):int(offs[f + 1])].tobytes() == c0, (case, cname, f)
            with open(os.path.join(dump_dir, "%s_%s_%d.chunk" % (case, cname, bb)), "wb") as fh:
                fh.write(c0)
            with open(os.path.join(dump_dir, "%s_%s_%d.nframes" % (case, cname, bb)), "w") as fh:
                fh.write("%d\n" % nframes)

        if "nvcomp" in tools:
            # one block list for all frames, packed contiguously in one device buffer
            payloads, sizes_out, where = [], [], []
            for f in range(nframes):
                ch = comp[int(offs[f]):int(offs[f + 1])].tobytes()
                fo = 0
                for (o, l, n) in split_blocks(ch, esz):
                    payloads.append(ch[o:o + l])
                    sizes_out.append(n)
                    where.append((f, fo))
                    fo += n
            sizes_in = [len(p) for p in payloads]
            poffs = np.concatenate([[0], np.cumsum(sizes_in)[:-1]]).astype(np.int64)
            d_pay = drv.asarray(np.frombuffer(b"".join(payloads), np.uint8))
            maxo = max(sizes_out)
            if cname == "lz4":
                kw = {}
                if bshuf:
                    kw = dict(bitshuffle_mode=getattr(nvcomp.BitshuffleMode, bshuf),
                              data_type="<u%d" % esz)
                codec_nv = nvcomp.Codec(algorithm="LZ4", uncomp_chunk_size=maxo,
                                        bitstream_kind=nvcomp.BitstreamKind.RAW, **kw)
            else:
                codec_nv = nvcomp.Codec(algorithm="Zstd", bitstream_kind=nvcomp.BitstreamKind.RAW)
            batch = nvcomp.as_arrays(d_pay, [int(x) for x in poffs], sizes_in)
            res = codec_nv.decode(batch, data_type="|u1")
            res = codec_nv.decode(batch, data_type="|u1", out=res)
            drv.synchronize(drv.device_id())
            ok, nchk = 0, 0
            for i in range(0, len(payloads), max(1, len(payloads) // 200)):
                a = res[i]
                ci = a.__cuda_array_interface__
                nb = int(np.prod(ci["shape"]))
                got = drv_dtoh(ci["data"][0], nb)
                if cname == "lz4" and bshuf:
                    f, fo = where[i]
                    exp = frames[f].tobytes()[fo:fo + sizes_out[i]]
                elif cname == "lz4":
                    exp = lz4_block.decompress(payloads[i], uncompressed_size=sizes_out[i])
                else:
                    exp = zstd.decompress(payloads[i])
                nchk += 1
                ok += (got == exp)
            assert nchk > 0 and ok == nchk, "nvcomp mismatch %s %s %d/%d" % (case, cname, ok, nchk)
            out["nv_blocks"] = len(payloads)
            out["nv_ok"] = nchk
            walls = []
            for r in range(reps + 2):
                with Range("nvcomp|%s|%s|%d" % (case, cname, r)):
                    t0 = perf_counter()
                    codec_nv.decode(batch, data_type="|u1", out=res)
                    t1 = perf_counter()
                    drv.synchronize(drv.device_id())
                    t2 = perf_counter()
                if r >= 2:
                    walls.append((t1 - t0, t2 - t0))
            out["nv_enq"] = best([w[0] for w in walls])
            out["nv_wall"] = best([w[1] for w in walls])

        if "slabitz" in tools:
            c_offs = offs[:nframes].astype(np.uint64)
            c_lens = (offs[1:] - offs[:-1]).astype(np.uint64)
            geom = slabitz.geom_from_chunk(comp[:16].tobytes(), frame.dtype)
            d_out = drv.empty((nframes,) + frame.shape, frame.dtype)
            d_err = drv.empty((nframes,), np.int32)
            for _ in range(2):
                d_out.fill(0, stream=stream)
                dec.decode_device(d_dst, c_offs, c_lens, d_out, codec=codec, geom=geom,
                                  err=d_err, stream=stream)
                dec.wait()
            assert (d_err.get(stream=stream) == 0).all()
            got = d_out.get(stream=stream)
            if os.environ.get("SBZ_T24_NOVERIFY"):  # timing experiments with deliberately wrong output
                print("slabitz %s %s: NOT VERIFIED (SBZ_T24_NOVERIFY)" % (case, cname))
                if os.environ.get("SBZ_T24_DUMPOUT"):
                    np.save(os.path.join(os.environ["SBZ_T24_DUMPOUT"], case + ".npy"), got.reshape(-1)[:frame.nbytes].view(np.uint32))
            else:
                assert np.array_equal(got.reshape(frames.shape), frames), "slabitz mismatch %s %s" % (case, cname)
                print("slabitz %s %s: %d B compared" % (case, cname, got.nbytes))
            walls = []
            for r in range(reps + 2):
                with Range("slabitz|%s|%s|%d" % (case, cname, r)):
                    t0 = perf_counter()
                    dec.decode_device(d_dst, c_offs, c_lens, d_out, codec=codec, geom=geom,
                                      err=d_err, stream=stream)
                    dec.wait()
                    t1 = perf_counter()
                if r >= 2:
                    walls.append(t1 - t0)
            out["sb_wall"] = best(walls)
        yield out


def drv_dtoh(ptr, n):
    buf = (ctypes.c_uint8 * n)()
    cu = ctypes.CDLL("libcuda.so.1")
    assert cu.cuMemcpyDtoH_v2(buf, ctypes.c_uint64(ptr), ctypes.c_size_t(n)) == 0
    return as_bytes(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--tools", default="nvcomp,slabitz")
    ap.add_argument("--cases", default="", help="substring filter on case name")
    ap.add_argument("--max-batch-mb", type=int, default=1000)
    ap.add_argument("--lz4-block", type=int, default=57344)
    ap.add_argument("--bshuf", default="", help="NVCOMP_BITSHUFFLE_MSB_FIRST or _LSB_FIRST (LZ4 only)")
    ap.add_argument("--max-frames", type=int, default=16)
    ap.add_argument("--codecs", default="lz4,zstd")
    ap.add_argument("--zstd-block", type=int, default=253952)
    ap.add_argument("--dump-dir", default="")
    a = ap.parse_args()
    tools = a.tools.split(",")
    print("| case | codec | frames | ratio | nvcomp wall ms (GB/s) | nvcomp enqueue ms | "
          "slabitz wall ms (GB/s) |")
    sys.stdout.flush()
    with slabitz.Decoder(device=0) as dec:
        stream = drv.Stream()
        for name, dt, mode, frame in load_matrix_cases():
            tag = "%s_u%d_%s" % (name, dt.itemsize * 8, mode)
            if a.cases and a.cases not in tag:
                continue
            nf = min(a.max_frames, max(1, (a.max_batch_mb * 2**20) // frame.nbytes))
            for o in run_case(name, dt, mode, frame, nf, a.reps, tools, dec, stream, a.lz4_block, a.bshuf or None,
                              a.codecs.split(","), a.zstd_block, a.dump_dir or None):
                g = lambda k: ("%.3f (%.1f)" % (o[k] * 1e3, o["raw"] / o[k] / 1e9)) if k in o else "-"
                print("| %s | %s | %d | %.1f | %s | %s | %s |" % (
                    o["case"], o["codec"], o["nframes"], o["ratio"], g("nv_wall"),
                    ("%.3f" % (o["nv_enq"] * 1e3)) if "nv_enq" in o else "-", g("sb_wall")))
                sys.stdout.flush()


if __name__ == "__main__":
    main()
