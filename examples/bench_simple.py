#!/usr/bin/env python3
"""Simple CPU (hdf5plugin) vs GPU (slabitz) encode & decode benchmark.

Builds inputs outside the timed loops, warms up once, and reports the median
of `--reps` repetitions. Always verifies GPU outputs byte-exact against CPU.
"""

from __future__ import print_function, division

import argparse
import os
import sys
import tempfile

try:
    from time import perf_counter
except ImportError:  # Python 2
    from time import time as perf_counter

import h5py
import hdf5plugin
import numpy as np


def _median(xs):
    """statistics.median on Python 2.7 and 3."""
    xs = sorted(xs)
    n = len(xs)
    if n % 2:
        return xs[n // 2]
    return (xs[n // 2 - 1] + xs[n // 2]) / 2


_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import slabitz  # noqa: E402
from slabitz import _backend_drv as drv  # noqa: E402


def make_detector_frames(nframes, shape, dtype, seed=7):
    rng = np.random.RandomState(seed)
    frames = rng.poisson(0.5, size=(nframes,) + tuple(shape)).astype(dtype)
    for i in range(nframes):
        for _ in range(30):
            y = int(rng.randint(4, shape[0] - 4))
            x = int(rng.randint(4, shape[1] - 4))
            frames[i, y - 2 : y + 3, x - 2 : x + 3] += 300
    return np.ascontiguousarray(frames)


def cpu_encode_hdf5(frames, codec_name, block_bytes):
    nelems = block_bytes // frames.dtype.itemsize
    with tempfile.NamedTemporaryFile(suffix=".h5", delete=True) as tmp:
        t0 = perf_counter()
        with h5py.File(tmp.name, "w") as f:
            ds = f.create_dataset(
                "d",
                data=frames,
                chunks=(1,) + frames.shape[1:],
                **hdf5plugin.Bitshuffle(nelems=nelems, cname=codec_name)
            )
            f.flush()
        t_enc = perf_counter() - t0

        with h5py.File(tmp.name, "r") as f:
            ds = f["d"]
            chunks = [ds.id.read_direct_chunk((i, 0, 0))[1].tobytes() for i in range(frames.shape[0])]
            t0 = perf_counter()
            decoded = ds[:]
            t_dec = perf_counter() - t0
            assert np.array_equal(decoded, frames)
    return chunks, t_enc, t_dec


def bench_codec(dec, frames, codec, codec_name, block_bytes, reps):
    nframes = frames.shape[0]
    frame_shape = frames.shape[1:]
    dtype = frames.dtype
    raw_bytes = frames.nbytes

    # CPU reference (single pass for chunks + baseline timing)
    cpu_chunks, cpu_enc_s, cpu_dec_s = cpu_encode_hdf5(frames, codec_name, block_bytes)
    cpu_comp_bytes = sum(len(c) for c in cpu_chunks)

    # Pre-stage device buffers for device-resident GPU encode/decode timing
    d_frames = drv.asarray(frames)
    bound = slabitz.encode_bound(dtype.itemsize, block_bytes, nframes, frames[0].nbytes)
    d_enc_dst = drv.empty((bound,), np.uint8)
    d_enc_offs = drv.empty((nframes + 1,), np.uint64)
    stream = drv.Stream()

    # Warmup + verify GPU encode
    dec.encode_device(
        d_frames,
        d_enc_dst,
        chunk_offs=d_enc_offs,
        codec=codec,
        block_bytes=block_bytes,
        nframes=nframes,
        stream=stream,
    )
    dec.wait()
    offs = d_enc_offs.get(stream=stream)
    gpu_comp_bytes = int(offs[nframes])
    gpu_blob = d_enc_dst.get(stream=stream)[:gpu_comp_bytes].tobytes()
    gpu_chunks = [gpu_blob[int(offs[i]) : int(offs[i + 1])] for i in range(nframes)]

    # Verify GPU-encoded chunks decode byte-exact via GPU decode
    out_chk, err_chk = dec.decode(gpu_chunks, codec, dtype, frame_shape)
    dec.wait()
    assert (err_chk.get() == 0).all()
    assert np.array_equal(out_chk.get(), frames), "{}: GPU encode->decode mismatch".format(codec_name)

    # Time GPU encode_device
    enc_times = []
    for _ in range(reps):
        t0 = perf_counter()
        dec.encode_device(
            d_frames,
            d_enc_dst,
            chunk_offs=d_enc_offs,
            codec=codec,
            block_bytes=block_bytes,
            nframes=nframes,
            stream=stream,
        )
        dec.wait()
        enc_times.append(perf_counter() - t0)

    # Pre-stage device buffers for decode_device
    lens = np.array([len(c) for c in gpu_chunks], dtype=np.uint64)
    c_offs = np.zeros(nframes, dtype=np.uint64)
    if nframes > 1:
        np.cumsum(lens[:-1], out=c_offs[1:])
    d_dec_src = drv.asarray(np.frombuffer(gpu_blob, dtype=np.uint8))
    d_dec_out = drv.empty((nframes,) + frame_shape, dtype)
    d_dec_err = drv.empty((nframes,), np.int32)
    geom = slabitz.geom_from_chunk(gpu_chunks[0], dtype)

    # Warmup + verify GPU decode_device
    for _ in range(2):
        dec.decode_device(d_dec_src, c_offs, lens, d_dec_out, codec=codec, geom=geom, err=d_dec_err, stream=stream)
        dec.wait()
    assert (d_dec_err.get(stream=stream) == 0).all()
    assert np.array_equal(d_dec_out.get(stream=stream), frames), "{}: decode_device mismatch".format(codec_name)

    dec_times = []
    for _ in range(reps):
        t0 = perf_counter()
        dec.decode_device(d_dec_src, c_offs, lens, d_dec_out, codec=codec, geom=geom, err=d_dec_err, stream=stream)
        dec.wait()
        dec_times.append(perf_counter() - t0)

    gpu_enc_s = _median(enc_times)
    gpu_dec_s = _median(dec_times)
    gb = raw_bytes / 1e9
    print(
        "{:4s} (block={}): "
        "GPU {:.2f} MB ({:.2f}x) vs "
        "CPU {:.2f} MB ({:.2f}x)".format(
            codec_name.upper(), block_bytes, gpu_comp_bytes / 1e6, raw_bytes / gpu_comp_bytes,
            cpu_comp_bytes / 1e6, raw_bytes / cpu_comp_bytes)
    )
    print(
        "  Encode: GPU {:6.2f} ms ({:6.2f} GB/s) | "
        "CPU hdf5plugin {:7.2f} ms ({:5.2f} GB/s)".format(
            gpu_enc_s * 1e3, gb / gpu_enc_s, cpu_enc_s * 1e3, gb / cpu_enc_s)
    )
    print(
        "  Decode: GPU {:6.2f} ms ({:6.2f} GB/s) | "
        "CPU hdf5plugin {:7.2f} ms ({:5.2f} GB/s)".format(
            gpu_dec_s * 1e3, gb / gpu_dec_s, cpu_dec_s * 1e3, gb / cpu_dec_s)
    )
    return raw_bytes * 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", type=int, default=8, help="Frames per batch (default: 8)")
    ap.add_argument("--shape", type=int, nargs=2, default=[1024, 1024], help="Frame H W (default: 1024 1024)")
    ap.add_argument("--dtype", default="uint16", choices=["uint8", "uint16", "uint32"], help="Pixel dtype")
    ap.add_argument("--reps", type=int, default=5, help="Timed repetitions (default: 5)")
    args = ap.parse_args()

    dt = np.dtype(args.dtype)
    frames = make_detector_frames(args.frames, tuple(args.shape), dt)
    print("Batch: {} x {} {} ({:.2f} MB raw)".format(
        args.frames, tuple(args.shape), dt.name, frames.nbytes / 1e6))

    compared = 0
    with slabitz.Decoder(device=0) as dec:
        compared += bench_codec(dec, frames, slabitz.LZ4, "lz4", 57344, args.reps)
        compared += bench_codec(dec, frames, slabitz.ZSTD, "zstd", 253952, args.reps)

    assert compared > 0
    print("PASS: {} bytes verified".format(compared))


if __name__ == "__main__":
    main()
