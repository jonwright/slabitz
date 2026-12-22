#!/usr/bin/env python3
"""Simple GPU (slabitz) vs CPU (h5py + hdf5plugin) encode & decode benchmark.

The two sides do not measure the same thing:
  GPU: encode_device and decode_device on frames already in GPU memory, outputs
       left there (device-resident, no host transfers);
  CPU: writing the frames to an HDF5 file through the hdf5plugin bitshuffle
       filter, and reading them back (compression plus file I/O).
Builds inputs outside the timed loops, warms up once, and reports the median
of `--reps` repetitions.

Checks: the GPU-encoded chunks decode on the GPU (decode and decode_device) to
the frames, and hdf5plugin decodes the same GPU chunks to the frames too; the CPU
round trip reproduces the frames.

With an installed slabitz wheel, run it as it is; from a built checkout, run it
with PYTHONPATH=. (the repository root).
Runs on Python 2.7 too. There hdf5plugin 2.3.2 has no bitshuffle-zstd, so only LZ4 runs.
"""

from __future__ import print_function, division

import argparse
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


import slabitz
import slabitz.cuda as cuda


def bitshuffle_filter(nelems, cname):
    """hdf5plugin.Bitshuffle keyword arguments, or None where this hdf5plugin cannot do
    `cname` (2.3.2, the last release for Python 2, has LZ4 only)."""
    try:
        return dict(hdf5plugin.Bitshuffle(nelems=nelems, cname=cname))
    except TypeError:
        return dict(hdf5plugin.Bitshuffle(nelems=nelems, lz4=True)) if cname == "lz4" else None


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
                **bitshuffle_filter(nelems, codec_name)
            )
            f.flush()
        t_enc = perf_counter() - t0

        with h5py.File(tmp.name, "r") as f:
            ds = f["d"]
            comp_bytes = ds.id.get_storage_size()   # the chunks' stored bytes
            t0 = perf_counter()
            decoded = ds[:]
            t_dec = perf_counter() - t0
            assert np.array_equal(decoded, frames)
    return comp_bytes, t_enc, t_dec


def hdf5plugin_decode(chunks, frames, codec_name, block_bytes):
    """The GPU chunks written as they are into an HDF5 dataset with the bitshuffle
    filter, read back through hdf5plugin (the CPU decoder)."""
    nelems = block_bytes // frames.dtype.itemsize
    with tempfile.NamedTemporaryFile(suffix=".h5", delete=True) as tmp:
        with h5py.File(tmp.name, "w") as f:
            ds = f.create_dataset("d", shape=frames.shape, dtype=frames.dtype,
                                  chunks=(1,) + frames.shape[1:],
                                  **bitshuffle_filter(nelems, codec_name))
            for i, c in enumerate(chunks):
                ds.id.write_direct_chunk((i,) + (0,) * (frames.ndim - 1), c)
        with h5py.File(tmp.name, "r") as f:
            return f["d"][:]


def bench_codec(gpu, frames, codec, codec_name, block_bytes, reps):
    nframes = frames.shape[0]
    frame_shape = frames.shape[1:]
    dtype = frames.dtype
    raw_bytes = frames.nbytes

    # CPU reference (single pass for chunks + baseline timing)
    cpu_comp_bytes, cpu_enc_s, cpu_dec_s = cpu_encode_hdf5(frames, codec_name, block_bytes)

    # Pre-stage device buffers for device-resident GPU encode/decode timing
    d_frames = cuda.asarray(frames)
    bound = slabitz.encode_bound(dtype.itemsize, block_bytes, nframes, frames[0].nbytes)
    d_enc_dst = cuda.empty((bound,), np.uint8)
    d_enc_offs = cuda.empty((nframes + 1,), np.uint64)
    stream = cuda.Stream()

    # Warmup + verify GPU encode
    gpu.encode_device(
        d_frames,
        d_enc_dst,
        chunk_offs=d_enc_offs,
        codec=codec,
        block_bytes=block_bytes,
        nframes=nframes,
        stream=stream,
    )
    gpu.wait()
    offs = d_enc_offs.get(stream=stream)
    gpu_comp_bytes = int(offs[nframes])
    gpu_blob = d_enc_dst.get(stream=stream)[:gpu_comp_bytes].tobytes()
    gpu_chunks = [gpu_blob[int(offs[i]) : int(offs[i + 1])] for i in range(nframes)]

    # Verify GPU-encoded chunks decode byte-exact via GPU decode
    out_chk, err_chk = gpu.decode(gpu_chunks, codec, dtype, frame_shape)
    gpu.wait()
    assert (err_chk.get() == 0).all()
    assert np.array_equal(out_chk.get(), frames), "{}: GPU encode->decode mismatch".format(codec_name)
    # ... and through hdf5plugin
    assert np.array_equal(hdf5plugin_decode(gpu_chunks, frames, codec_name, block_bytes), frames), \
        "{}: hdf5plugin decode of the GPU chunks mismatch".format(codec_name)

    # Time GPU encode_device
    enc_times = []
    for _ in range(reps):
        t0 = perf_counter()
        gpu.encode_device(
            d_frames,
            d_enc_dst,
            chunk_offs=d_enc_offs,
            codec=codec,
            block_bytes=block_bytes,
            nframes=nframes,
            stream=stream,
        )
        gpu.wait()
        enc_times.append(perf_counter() - t0)

    # Pre-stage device buffers for decode_device
    lens = np.array([len(c) for c in gpu_chunks], dtype=np.uint64)
    c_offs = np.zeros(nframes, dtype=np.uint64)
    if nframes > 1:
        np.cumsum(lens[:-1], out=c_offs[1:])
    # 64 zero bytes after the chunks: the zstd decoder may read that far ahead
    d_dec_src = cuda.asarray(np.frombuffer(gpu_blob + b"\0" * 64, dtype=np.uint8))
    d_dec_out = cuda.empty((nframes,) + frame_shape, dtype)
    d_dec_err = cuda.empty((nframes,), np.int32)
    geom = slabitz.geom_from_chunk(gpu_chunks[0], dtype)

    # Warmup + verify GPU decode_device
    for _ in range(2):
        gpu.decode_device(d_dec_src, c_offs, lens, d_dec_out, codec=codec, geom=geom, err=d_dec_err, stream=stream)
        gpu.wait()
    assert (d_dec_err.get(stream=stream) == 0).all()
    assert np.array_equal(d_dec_out.get(stream=stream), frames), "{}: decode_device mismatch".format(codec_name)

    dec_times = []
    for _ in range(reps):
        t0 = perf_counter()
        gpu.decode_device(d_dec_src, c_offs, lens, d_dec_out, codec=codec, geom=geom, err=d_dec_err, stream=stream)
        gpu.wait()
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
    print("          {:<40s} | {}".format("GPU, device-resident, no transfers",
                                          "HDF5 write+read (CPU, hdf5plugin)"))
    print(
        "  Encode: {:9.2f} ms ({:7.2f} GB/s){:13s} | "
        "write {:9.2f} ms ({:5.2f} GB/s)".format(
            gpu_enc_s * 1e3, gb / gpu_enc_s, "", cpu_enc_s * 1e3, gb / cpu_enc_s)
    )
    print(
        "  Decode: {:9.2f} ms ({:7.2f} GB/s){:13s} | "
        "read  {:9.2f} ms ({:5.2f} GB/s)".format(
            gpu_dec_s * 1e3, gb / gpu_dec_s, "", cpu_dec_s * 1e3, gb / cpu_dec_s)
    )
    return raw_bytes * 3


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
    with slabitz.Codec(device=0) as gpu:
        for codec, name in ((slabitz.LZ4, "lz4"), (slabitz.ZSTD, "zstd")):
            block_bytes = slabitz.ENCODE_BLOCK_BYTES[codec]
            if bitshuffle_filter(block_bytes // dt.itemsize, name) is None:
                print("{:4s}: not run (hdf5plugin {} has no bitshuffle-{})".format(
                    name.upper(), hdf5plugin.version, name))
                continue
            compared += bench_codec(gpu, frames, codec, name, block_bytes, args.reps)

    assert compared > 0
    print("PASS: {} bytes verified".format(compared))


if __name__ == "__main__":
    main()
