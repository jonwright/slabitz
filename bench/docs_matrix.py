#!/usr/bin/env python3
"""12-case detector matrix benchmark (encode & decode, GB/s raw pixels + fps).

Loads silicon, ceo2, and thaumatin x {uint16, uint32} x {mask0, maskmax-1}
from $SLABITZ_EXAMPLES, runs device-resident GPU encode and decode for LZ4
(56 KiB blocks) and ZSTD (248 KiB blocks), verifies byte-exact round-trip,
and prints a Markdown table.
"""
from __future__ import print_function, division

import argparse
import os
import sys
import time

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tests"))
from py23 import median, perf_counter  # noqa: E402
from paths import examples as paths_examples  # noqa: E402

import slabitz  # noqa: E402
from slabitz import _backend_drv as drv  # noqa: E402


def load_matrix_cases():
    ex = paths_examples()
    needed = [
        "mask.h5",
        "silicon_u16_zstd2_256k.h5",
        "ceo2_u32_zstd2_256k.h5",
        "thaumatin_9_1_000001.h5",
    ]
    if not (ex and all(os.path.isfile(os.path.join(ex, fn)) for fn in needed)):
        raise RuntimeError("SLABITZ_EXAMPLES missing required files (%s)" % ex)

    with h5py.File(os.path.join(ex, "mask.h5"), "r") as f:
        mask4m = f["mask"][:].astype(bool)

    datasets = {}
    with h5py.File(os.path.join(ex, "silicon_u16_zstd2_256k.h5"), "r") as f:
        datasets["silicon"] = (f["entry_0000/ESRF-ID11/eiger/data"][0], mask4m)
    with h5py.File(os.path.join(ex, "ceo2_u32_zstd2_256k.h5"), "r") as f:
        datasets["ceo2"] = (f["entry_0000/ESRF-ID11/eiger/data"][0], mask4m)
    with h5py.File(os.path.join(ex, "thaumatin_9_1_000001.h5"), "r") as f:
        th = f["data"][0]
        datasets["thaumatin"] = (th, th == 65535)

    out = []
    for name in ("silicon", "ceo2", "thaumatin"):
        raw, m = datasets[name]
        for dt in (np.uint16, np.uint32):
            for mode in ("mask0", "maskmax-1"):
                a = raw.astype(dt, copy=True)
                a[m] = 0 if mode == "mask0" else np.iinfo(dt).max
                out.append((name, np.dtype(dt), mode, np.ascontiguousarray(a)))
    return out


def bench_one(dec, frame, nframes, codec, block_bytes, reps):
    frames = np.ascontiguousarray(np.broadcast_to(frame, (nframes,) + frame.shape).copy())
    raw_bytes = frames.nbytes
    dtype = frames.dtype

    d_src = drv.asarray(frames)
    bound = slabitz.encode_bound(dtype.itemsize, block_bytes, nframes, frame.nbytes)
    d_dst = drv.empty((bound,), np.uint8)
    d_offs = drv.empty((nframes + 1,), np.uint64)
    stream = drv.Stream()

    # Warmup encode
    for _ in range(2):
        dec.encode_device(
            d_src,
            d_dst,
            chunk_offs=d_offs,
            codec=codec,
            block_bytes=block_bytes,
            nframes=nframes,
            stream=stream,
        )
        dec.wait()

    offs = d_offs.get(stream=stream)
    comp_bytes = int(offs[nframes])
    ratio = raw_bytes / comp_bytes

    enc_times = []
    for _ in range(reps):
        t0 = perf_counter()
        dec.encode_device(
            d_src,
            d_dst,
            chunk_offs=d_offs,
            codec=codec,
            block_bytes=block_bytes,
            nframes=nframes,
            stream=stream,
        )
        dec.wait()
        enc_times.append(perf_counter() - t0)

    # Prepare device decode buffers from the encoded chunks
    c_offs = offs[:nframes].astype(np.uint64)
    c_lens = (offs[1:] - offs[:-1]).astype(np.uint64)
    first_hdr = d_dst.get(stream=stream)[:16].tobytes()
    geom = slabitz.geom_from_chunk(first_hdr, dtype)
    d_out = drv.empty((nframes,) + frame.shape, dtype)
    d_err = drv.empty((nframes,), np.int32)

    # Warmup + verify decode
    for _ in range(2):
        dec.decode_device(
            d_dst, c_offs, c_lens, d_out, codec=codec, geom=geom, err=d_err, stream=stream
        )
        dec.wait()

    assert (d_err.get(stream=stream) == 0).all()
    assert np.array_equal(d_out.get(stream=stream), frames)

    dec_times = []
    for _ in range(reps):
        t0 = perf_counter()
        dec.decode_device(
            d_dst, c_offs, c_lens, d_out, codec=codec, geom=geom, err=d_err, stream=stream
        )
        dec.wait()
        dec_times.append(perf_counter() - t0)

    enc_s = median(enc_times)
    dec_s = median(dec_times)
    enc_gbs = (raw_bytes / 1e9) / enc_s
    dec_gbs = (raw_bytes / 1e9) / dec_s
    enc_fps = nframes / enc_s
    dec_fps = nframes / dec_s
    return ratio, enc_gbs, enc_fps, dec_gbs, dec_fps, raw_bytes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=5, help="Timed repetitions (default: 5)")
    ap.add_argument("--max-frames", type=int, default=16, help="Max frames per batch (default: 16)")
    ap.add_argument(
        "--max-batch-mb",
        type=int,
        default=200,
        help="Cap raw batch size in MB to fit GPU VRAM (default: 200)",
    )
    args = ap.parse_args()

    cases = load_matrix_cases()
    total_compared = 0

    print(
        "| Dataset | Dtype | Mask | Batch | Ratio (LZ4 / ZSTD) | "
        "LZ4 Enc (GB/s, fps) | LZ4 Dec (GB/s, fps) | "
        "ZSTD Enc (GB/s, fps) | ZSTD Dec (GB/s, fps) |"
    )
    print("|---|---|---|---:|---:|---:|---:|---:|---:|")

    with slabitz.Decoder(device=0) as dec:
        for name, dt, mode, frame in cases:
            max_by_mem = max(1, (args.max_batch_mb * 1024 * 1024) // frame.nbytes)
            nframes = min(args.max_frames, max_by_mem)
            # Keep batch sizes power-of-two friendly where possible
            r_lz4, le_g, le_f, ld_g, ld_f, b1 = bench_one(
                dec, frame, nframes, slabitz.LZ4, 57344, args.reps
            )
            r_zst, ze_g, ze_f, zd_g, zd_f, b2 = bench_one(
                dec, frame, nframes, slabitz.ZSTD, 253952, args.reps
            )
            total_compared += b1 + b2
            dt_short = "u16" if dt == np.uint16 else "u32"
            print(
                "| `{}` | `{}` | `{}` | {} | "
                "{:.1f}x / {:.1f}x | "
                "{:.2f} GB/s ({:,.0f}) | {:.2f} GB/s ({:,.0f}) | "
                "{:.2f} GB/s ({:,.0f}) | {:.2f} GB/s ({:,.0f}) |".format(
                    name, dt_short, mode, nframes, r_lz4, r_zst, le_g, le_f, ld_g, ld_f,
                    ze_g, ze_f, zd_g, zd_f)
            )

    assert total_compared > 0
    print("\nVerified {:,} bytes byte-exact across {} cases.".format(
        total_compared, len(cases)))


if __name__ == "__main__":
    main()
