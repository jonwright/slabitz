#!/usr/bin/env python3
"""HDF5 filter-32008 round-trip: GPU encode -> h5py/hdf5plugin -> CPU & GPU decode.

Demonstrates writing GPU-compressed bitshuffle chunks directly into an HDF5
dataset with `write_direct_chunk`, reading them back on CPU via `hdf5plugin`,
and reading raw chunks back to decode on GPU via both `decode()` and
`decode_device()`.

With an installed slabitz wheel, run it as it is; from a built checkout, run it
with PYTHONPATH=. (the repository root). --input takes a 3-D dataset (frames,
rows, columns).

Runs on Python 2.7 too. There hdf5plugin 2.3.2 has no bitshuffle-zstd, so only the LZ4
part runs.
"""
from __future__ import print_function, division

import argparse
import sys
import tempfile

import h5py
import hdf5plugin
import numpy as np

import slabitz
import slabitz.cuda as cuda


def bitshuffle_filter(nelems, cname):
    """hdf5plugin.Bitshuffle keyword arguments, or None where this hdf5plugin cannot do
    `cname` (2.3.2, the last release for Python 2, has LZ4 only)."""
    try:
        return dict(hdf5plugin.Bitshuffle(nelems=nelems, cname=cname))
    except TypeError:
        return dict(hdf5plugin.Bitshuffle(nelems=nelems, lz4=True)) if cname == "lz4" else None


def read_raw_chunk(ds, offset):
    """ds.id.read_direct_chunk(offset)[1]: the stored chunk bytes. h5py 2.10 on Python 2
    returns the repr text of an array there instead (an h5py bug, fixed only in its Python 3
    releases), so on Python 2 this calls H5Dread_chunk in h5py's own libhdf5 through ctypes,
    under h5py's lock (as bslz4_to_sparse 0.0.23 does)."""
    if sys.version_info[0] >= 3:
        return ds.id.read_direct_chunk(offset)[1]
    import ctypes
    from h5py import h5d
    from h5py._objects import phil
    lib = ctypes.CDLL(h5d.__file__)        # its symbol search includes libhdf5
    u64p = ctypes.POINTER(ctypes.c_uint64)
    lib.H5Dget_chunk_storage_size.argtypes = [ctypes.c_int64, u64p, u64p]
    lib.H5Dread_chunk.argtypes = [ctypes.c_int64, ctypes.c_int64, u64p,
                                  ctypes.POINTER(ctypes.c_uint32), ctypes.c_char_p]
    off = (ctypes.c_uint64 * len(offset))(*offset)
    size, mask = ctypes.c_uint64(), ctypes.c_uint32()
    with phil:
        if lib.H5Dget_chunk_storage_size(ds.id.id, off, ctypes.byref(size)) < 0 or not size.value:
            raise ValueError("no chunk at {}".format(offset))
        buf = ctypes.create_string_buffer(size.value)
        if lib.H5Dread_chunk(ds.id.id, 0, off, ctypes.byref(mask), buf) < 0:  # 0: H5P_DEFAULT
            raise IOError("H5Dread_chunk failed at {}".format(offset))
    return buf.raw


def make_frames(nframes=4, shape=(512, 512), dtype=np.uint16, seed=123):
    rng = np.random.RandomState(seed)
    frames = rng.poisson(0.4, size=(nframes,) + shape).astype(dtype)
    for i in range(nframes):
        for _ in range(20):
            y = int(rng.randint(4, shape[0] - 4))
            x = int(rng.randint(4, shape[1] - 4))
            frames[i, y - 1 : y + 2, x - 1 : x + 2] += 200
    return frames


def load_frames_from_h5(path, max_frames):
    """The first frames of the first 3-D dataset (frames, rows, columns) at the top of
    the file: each frame is written back as one chunk (i, 0, 0)."""
    others = []
    with h5py.File(path, "r") as f:
        for name in f:
            obj = f[name]
            if isinstance(obj, h5py.Dataset):
                if obj.ndim == 3:
                    return np.asarray(obj[:max_frames])
                others.append("{} {}".format(name, obj.shape))
    raise SystemExit("{}: no 3-D dataset (frames, rows, columns) at the top level{}".format(
        path, "; found " + ", ".join(others) if others else ""))


def roundtrip_codec(gpu, frames, codec, codec_name, block_bytes):
    nframes = frames.shape[0]
    frame_shape = frames.shape[1:]
    dtype = frames.dtype
    nelems_per_block = block_bytes // dtype.itemsize

    # 1. Encode batch on GPU
    chunks = gpu.encode(frames, codec=codec, block_bytes=block_bytes)
    assert len(chunks) == nframes

    compared = 0
    with tempfile.NamedTemporaryFile(suffix=".h5", delete=True) as tmp:
        # 2. Write raw filter-32008 chunks into HDF5
        with h5py.File(tmp.name, "w") as f:
            ds = f.create_dataset(
                "data",
                shape=frames.shape,
                dtype=dtype,
                chunks=(1,) + frame_shape,
                **bitshuffle_filter(nelems_per_block, codec_name)
            )
            for i, chunk in enumerate(chunks):
                ds.id.write_direct_chunk((i, 0, 0), chunk)

        # 3. Verify CPU readback via hdf5plugin
        with h5py.File(tmp.name, "r") as f:
            cpu_frames = f["data"][:]
            assert np.array_equal(cpu_frames, frames), "{}: CPU hdf5plugin mismatch".format(codec_name)
            compared += frames.nbytes

            # 4. Read raw chunks back and decode on GPU (high-level decode)
            ds = f["data"]
            raw_chunks = [read_raw_chunk(ds, (i, 0, 0)) for i in range(nframes)]

        out, err = gpu.decode(raw_chunks, codec, dtype, frame_shape)
        gpu.wait()
        assert (err.get() == 0).all()
        assert np.array_equal(out.get(), frames), "{}: GPU decode() mismatch".format(codec_name)
        compared += frames.nbytes

        # 5. Also demonstrate device-resident decode_device() (zero hot-path allocs)
        lens = np.array([len(c) for c in raw_chunks], dtype=np.uint64)
        offs = np.zeros(nframes, dtype=np.uint64)
        if nframes > 1:
            np.cumsum(lens[:-1], out=offs[1:])
        # 64 zero bytes after the chunks: the zstd decoder may read that far ahead
        blob = np.frombuffer(b"".join(raw_chunks) + b"\0" * 64, dtype=np.uint8)

        geom = slabitz.geom_from_chunk(raw_chunks[0], dtype)
        d_src = cuda.asarray(blob)
        d_out = cuda.empty((nframes,) + frame_shape, dtype)
        d_err = cuda.empty((nframes,), np.int32)

        gpu.decode_device(d_src, offs, lens, d_out, codec=codec, geom=geom, err=d_err)
        gpu.wait()
        assert (d_err.get() == 0).all()
        assert np.array_equal(d_out.get(), frames), "{}: GPU decode_device() mismatch".format(codec_name)
        compared += frames.nbytes

    total_comp = sum(len(c) for c in chunks)
    print(
        "{:4s}: {} frames {:.2f} MB -> "
        "{:.2f} MB ({:.2f}x), "
        "verified {} B (CPU hdf5plugin + GPU decode + GPU decode_device)".format(
            codec_name.upper(), nframes, frames.nbytes / 1e6, total_comp / 1e6,
            frames.nbytes / total_comp, compared)
    )
    return compared


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", help="Optional HDF5 file to read frames from")
    ap.add_argument("--frames", type=int, default=4, help="Number of frames (default: 4)")
    args = ap.parse_args()

    if args.input:
        frames = load_frames_from_h5(args.input, args.frames)
    else:
        frames = make_frames(nframes=args.frames)

    total_compared = 0
    with slabitz.Codec(device=0) as gpu:
        for codec, name in ((slabitz.LZ4, "lz4"), (slabitz.ZSTD, "zstd")):
            block_bytes = slabitz.ENCODE_BLOCK_BYTES[codec]
            if bitshuffle_filter(block_bytes // frames.dtype.itemsize, name) is None:
                print("{:4s}: not run (hdf5plugin {} has no bitshuffle-{})".format(
                    name.upper(), hdf5plugin.version, name))
                continue
            total_compared += roundtrip_codec(gpu, frames, codec, name, block_bytes)

    assert total_compared > 0
    print("PASS: total verified {} bytes".format(total_compared))


if __name__ == "__main__":
    main()
