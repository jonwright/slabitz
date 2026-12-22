#!/usr/bin/env python3
"""Decoded frames in cupy, torch, jax, numba and pycuda, without a copy.

Each library that is installed (with GPU support) sums the frames slabitz decoded, and
the sum is compared with numpy's. A library that is not there is skipped, and named.

With an installed slabitz wheel, run it as it is; from a built checkout, run it with
PYTHONPATH=. (the repository root).
"""
from __future__ import print_function, division

import sys

import numpy as np

import slabitz
import slabitz.cuda as cuda


def with_cupy(gpu, chunks, frames):
    import cupy as cp

    # a decoded array is accepted as it is; reading it waits for the decode
    out, _err = gpu.decode(chunks, slabitz.ZSTD, frames.dtype, frames.shape[1:])
    total = int(cp.asarray(out).sum(dtype=cp.uint64))

    # no waiting: decode into a cupy array on a cupy stream, and queue the sum behind it
    blob = np.frombuffer(b"".join(chunks) + bytes(bytearray(64)), np.uint8)  # 64: read-ahead
    lengths = np.array([len(c) for c in chunks])
    offsets = np.cumsum(lengths) - lengths
    mine = cp.empty(frames.shape, frames.dtype)
    status = cp.empty(len(chunks), cp.int32)
    with cp.cuda.Stream() as stream:
        src = cp.asarray(blob)
        gpu.decode_device(src, offsets, lengths, mine, codec=slabitz.ZSTD,
                          geom=slabitz.geom_from_chunk(chunks[0], frames.dtype),
                          err=status, stream=stream)
        queued = mine.sum(dtype=cp.uint64)
        gpu.wait()  # raises if a chunk was corrupt
        assert int(queued) == total and not status.any()

        # and back: encode a cupy array
        block = slabitz.ENCODE_BLOCK_BYTES[slabitz.LZ4]
        bound = slabitz.encode_bound(frames.itemsize, block, len(frames), frames[0].nbytes)
        dst, offs = cp.empty(bound, cp.uint8), cp.empty(len(frames) + 1, cp.uint64)
        gpu.encode_device(mine, dst, chunk_offs=offs, codec=slabitz.LZ4, nframes=len(frames),
                          stream=stream)
        gpu.wait()
        o = offs.get()
        chunk1 = dst[int(o[1]):int(o[2])].get().tobytes()
    assert chunk1 == gpu.encode(frames[1], codec=slabitz.LZ4)
    return total


def with_torch(gpu, chunks, frames):
    import torch

    if not torch.cuda.is_available():
        raise ImportError("torch without CUDA")
    out, _err = gpu.decode(chunks, slabitz.ZSTD, frames.dtype, frames.shape[1:])
    t = torch.from_dlpack(out)  # uint16 needs torch 2.3 or later
    return int(t.to(torch.int64).sum())


def with_jax(gpu, chunks, frames):
    import jax

    if not any(d.platform in ("gpu", "cuda") for d in jax.devices()):
        raise ImportError("jax without CUDA")
    out, _err = gpu.decode(chunks, slabitz.ZSTD, frames.dtype, frames.shape[1:])
    a = jax.dlpack.from_dlpack(out)
    return sum(int(x) for x in a.astype("uint32").sum(axis=(1, 2)))  # 32 bits by default


def with_numba(gpu, chunks, frames):
    import numba
    import numba.cuda

    if not numba.cuda.is_available():
        raise ImportError("numba without CUDA")
    out, _err = gpu.decode(chunks, slabitz.ZSTD, frames.dtype, frames.shape[1:])
    a = numba.cuda.from_cuda_array_interface(out.__cuda_array_interface__, owner=out)

    @numba.cuda.reduce
    def add(x, y):
        return x + y

    wide = numba.cuda.device_array(a.size, np.uint64)

    @numba.cuda.jit
    def widen(x, y):
        i = numba.cuda.grid(1)
        if i < x.size:
            y[i] = x[i]

    widen.forall(a.size)(a.ravel(), wide)
    return int(add(wide))


def with_pycuda(gpu, chunks, frames):
    import pycuda.autoprimaryctx  # noqa: F401  (slabitz works in the primary context too)
    import pycuda.gpuarray

    out, _err = gpu.decode(chunks, slabitz.ZSTD, frames.dtype, frames.shape[1:])
    gpu.wait()  # .ptr is the bare address: nothing waits for it
    a = pycuda.gpuarray.GPUArray(out.shape, out.dtype, gpudata=out.ptr)
    return int(pycuda.gpuarray.sum(a, dtype=np.uint64).get())


LIBRARIES = (("cupy", with_cupy), ("torch", with_torch), ("jax", with_jax),
             ("numba", with_numba), ("pycuda", with_pycuda))


def main():
    names = sys.argv[1:] or [n for n, _ in LIBRARIES]
    rng = np.random.RandomState(1)
    frames = rng.poisson(3.0, size=(4, 512, 1024)).astype(np.uint16)
    want = int(frames.sum(dtype=np.uint64))
    print("slabitz %s on %s" % (slabitz.version(), cuda.device_name(0)))
    ran = 0
    for name, use in LIBRARIES:
        if name not in names:
            continue
        with slabitz.Codec(device=0) as gpu:
            chunks = gpu.encode(frames, codec=slabitz.ZSTD)
            try:
                got = use(gpu, chunks, frames)
            except ImportError as e:
                print("%-7s skipped: %s" % (name, e))
                continue
        assert got == want, "%s: sum %d, not %d" % (name, got, want)
        ran += 1
        print("%-7s ok: %d bytes, sum %d" % (name, frames.nbytes, got))
    print("%d of %d libraries tested" % (ran, len(names)))


if __name__ == "__main__":
    main()
