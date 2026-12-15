#!/usr/bin/env python3
"""T17-T19: nvCOMP batched LZ4 and ZSTD compression baseline on the L40S.

Compresses the same bitshuffle-transposed input that the slabitz encoders
compress (the BitShuffleEncode output), on an idle Slurm L40S via gpu-run:

  PYTHONPATH=shared/nvcomp gpu-run <srun -cpus-per-task=32 ...> \
      python3 tools/nvcomp_baseline.py

Usage:
  python3 tools/nvcomp_baseline.py            # full table (silicon_u16 + ceo2_u32)
  python3 tools/nvcomp_baseline.py --fast     # one dataset, fewer reps

The transposed input is produced two ways and checked byte-identical:
  * tools/pac_ref.py pac_transpose_block (exact CPU port of pac transpose, narrow=1);
  * the library's BitShuffleEncode output (read via sbz_ectx_read_buffer "Transposed").
nvCOMP input is device-resident on the card; timing is the median of N
repetitions of codec.encode() only (input already uploaded before the loop),
with the codec internal stream synchronised by the encode/decode wrappers.
"""
from __future__ import print_function, division

import argparse
import ctypes as ct
import os
import sys

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
# pac_ref, py23
from py23 import as_bytes, perf_counter  # noqa: E402

# nvCOMP may be importable only with PYTHONPATH=shared/nvcomp; add it if absent
_PY = os.environ.get("PYTHONPATH", "")
if "shared/nvcomp" not in _PY:
    sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "shared", "nvcomp"))

from nvidia import nvcomp as nvcomp  # noqa: E402
import pac_ref  # noqa: E402

KDIR = os.environ.get("SLABITZ_KERNEL_DIR", os.path.join(ROOT, "build"))
EX = os.environ.get("SLABITZ_EXAMPLES", "")
PAC_LZ4_BLOCK = 57344
PAC_ZSTD_BLOCK = 253952
NVCOMP_DEFAULT_CHUNK = 65536
NF = 16
SBZ_OK = 0

# needed by the library transpose byte-identity check (T17 ectx API)
class SbzEncBlockMeta(ct.Structure):
    _fields_ = [
        ("in_byte_off", ct.c_uint32), ("out_byte_off", ct.c_uint32),
        ("block_bytes", ct.c_uint32), ("zero_from", ct.c_uint32),
        ("seq_count", ct.c_uint32), ("total_lits", ct.c_uint32),
        ("num_zstd_blocks", ct.c_uint32), ("flags", ct.c_uint32),
    ]


class DevArray:
    """Wrap a cuMemAlloc'd device buffer as a __cuda_array_interface__ array."""

    def __init__(self, ptr, nbytes, typestr):
        self._ptr = ptr
        self._ts = typestr
        esz = np.dtype(typestr).itemsize
        self._shape = (nbytes // esz,)

    @property
    def __cuda_array_interface__(self):
        return {"shape": self._shape, "typestr": self._ts,
                "data": (self._ptr, False), "version": 3, "strides": None}


class PrimaryCtx:
    def __init__(self):
        cu = ct.CDLL(os.environ.get("CUDA_DRIVER", "libcuda.so.1"))
        self.cu = cu
        cu.cuInit(0)
        cu.cuDeviceGet.argtypes = [ct.POINTER(ct.c_int), ct.c_int]
        cu.cuDevicePrimaryCtxRetain.argtypes = [ct.POINTER(ct.c_void_p), ct.c_int]
        cu.cuCtxSetCurrent.argtypes = [ct.c_void_p]
        cu.cuMemAlloc_v2.argtypes = [ct.POINTER(ct.c_uint64), ct.c_size_t]
        cu.cuMemFree_v2.argtypes = [ct.c_uint64]
        cu.cuMemcpyHtoD_v2.argtypes = [ct.c_uint64, ct.c_void_p, ct.c_size_t]
        cu.cuMemcpyDtoH_v2.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_size_t]
        cu.cuCtxSynchronize.argtypes = []
        dev = ct.c_int(0)
        assert cu.cuDeviceGet(ct.byref(dev), 0) == 0
        p = ct.c_void_p()
        assert cu.cuDevicePrimaryCtxRetain(ct.byref(p), dev.value) == 0
        assert cu.cuCtxSetCurrent(p) == 0
        self.p = p

    def alloc(self, nbytes):
        p = ct.c_uint64(0)
        assert self.cu.cuMemAlloc_v2(ct.byref(p), max(nbytes, 4)) == 0
        return p.value

    def free(self, ptr):
        if ptr:
            self.cu.cuMemFree_v2(ptr)

    def htod(self, ptr, data_bytes):
        buf = (ct.c_uint8 * len(data_bytes)).from_buffer_copy(data_bytes)
        assert self.cu.cuMemcpyHtoD_v2(ptr, buf, len(data_bytes)) == 0

    def dtoh(self, ptr, nbytes):
        buf = (ct.c_uint8 * nbytes)()
        assert self.cu.cuMemcpyDtoH_v2(buf, ptr, nbytes) == 0
        return as_bytes(buf)


def load_sbz():
    lib = ct.CDLL(os.path.join(ROOT, "build", "libslabitz.so"))
    lib.sbz_ectx_create_cuda.restype = ct.c_void_p
    lib.sbz_ectx_create_cuda.argtypes = [ct.c_int, ct.c_char_p, ct.c_char_p, ct.c_size_t]
    lib.sbz_ectx_destroy.argtypes = [ct.c_void_p]
    lib.sbz_ectx_error.restype = ct.c_char_p
    lib.sbz_ectx_error.argtypes = [ct.c_void_p]
    lib.sbz_ectx_transpose_and_parse_device.argtypes = [
        ct.c_void_p, ct.c_uint64, ct.c_uint32, ct.c_uint64,
        ct.c_uint32, ct.c_uint32, ct.c_int, ct.c_int,
    ]
    lib.sbz_ectx_read_buffer.argtypes = [
        ct.c_void_p, ct.c_char_p, ct.c_void_p, ct.POINTER(ct.c_size_t),
    ]
    return lib


def read_buf(lib, ec, name):
    n = ct.c_size_t(0)
    assert lib.sbz_ectx_read_buffer(ec, name.encode(), None, ct.byref(n)) == 0
    buf = (ct.c_uint8 * max(n.value, 1))()
    assert lib.sbz_ectx_read_buffer(ec, name.encode(), buf, ct.byref(n)) == 0
    return as_bytes(buf)[: n.value]


def transpose_pacref(frame_u8, elem_size, block_bytes):
    """Concatenated pac_transpose_block output for one frame (narrow=1)."""
    out = bytearray()
    done = 0
    n = len(frame_u8)
    while done < n:
        b = min(n - done, block_bytes)
        tail = b % (8 * elem_size)
        nb = b - tail
        if nb > 0:
            t, _ = pac_ref.pac_transpose_block(
                np.frombuffer(frame_u8[done: done + nb], dtype=np.uint8), elem_size, narrow=True)
            out.extend(t.tobytes())
        if tail > 0:
            out.extend(frame_u8[done + nb: done + b])
        done += b
    return bytes(bytearray(out))


def transpose_lib(frame_u8, elem_size, block_bytes, nframes, drv, lib, ec):
    """Transposed output via the library's BitShuffleEncode (narrow=1)."""
    d_src = drv.alloc(len(frame_u8) * nframes)
    try:
        drv.htod(d_src, frame_u8 * nframes)
        rc = lib.sbz_ectx_transpose_and_parse_device(ec, d_src, nframes, len(frame_u8),
                                                     elem_size, block_bytes, pac_ref.PAC_ZSTD, 1)
        assert rc == SBZ_OK, lib.sbz_ectx_error(ec).decode()
        return read_buf(lib, ec, "Transposed")
    finally:
        drv.free(d_src)


def load_case(dataset):
    dt = np.uint16 if dataset == "silicon" else np.uint32
    fn = "silicon_u16_zstd2_256k.h5" if dataset == "silicon" else "ceo2_u32_zstd2_256k.h5"
    with h5py.File(os.path.join(EX, fn), "r") as f:
        return f["entry_0000/ESRF-ID11/eiger/data"][0].astype(dt, copy=False)


def encode_size(arr):
    ci = getattr(arr, "__cuda_array_interface__", None)
    if ci is not None:
        return int(np.prod(ci["shape"])) * np.dtype(ci["typestr"]).itemsize
    raise RuntimeError("no __cuda_array_interface__ on encoded Array")


def bench_codec(drv, trans_bytes, chunk_size, algorithm, reps=20, warmup=3):
    """Median sync time of codec.encode() over the transposed buffer, chunked.

    encode() is asynchronous on the codec's internal stream; a device->host copy
    of the first encoded chunk forces the stream to finish, so the measured
    interval includes the GPU encode (and one small copy, shared by every rep).
    """
    nchunks = (len(trans_bytes) + chunk_size - 1) // chunk_size
    sizes = [chunk_size] * (nchunks - 1) + [len(trans_bytes) - (nchunks - 1) * chunk_size]
    total = nchunks * chunk_size
    d_in = drv.alloc(total)
    scratch = drv.alloc(max(chunk_size, 16))
    try:
        buf = trans_bytes + b"\x00" * (total - len(trans_bytes))
        drv.htod(d_in, buf)
        offs = list(np.cumsum([0] + sizes))[:-1]
        arr = DevArray(d_in, total, "|u1")
        codec = nvcomp.Codec(algorithm=algorithm, uncomp_chunk_size=chunk_size)
        src_batch = nvcomp.as_arrays(arr, offs, sizes)
        cfg = codec.compression_config(sizes)
        for _ in range(warmup):
            enc = codec.encode(src_batch, compression_config=cfg)
            ci = enc[0].__cuda_array_interface__
            drv.dtoh(scratch, int(np.prod(ci["shape"])) * np.dtype(ci["typestr"]).itemsize)
        times = []
        for _ in range(reps):
            t0 = perf_counter()
            enc = codec.encode(src_batch, compression_config=cfg)
            ci = enc[0].__cuda_array_interface__
            drv.dtoh(scratch, int(np.prod(ci["shape"])) * np.dtype(ci["typestr"]).itemsize)
            times.append(perf_counter() - t0)
        med = float(np.median(times))
        total_comp = sum(encode_size(e) for e in enc)
        return med, total_comp, len(trans_bytes), nchunks
    finally:
        drv.free(d_in)
        drv.free(scratch)


def roundtrip_ok(drv, codec_alg, trans_bytes, chunk_size):
    """nvCOMP compress -> decompress returns the original transposed bytes."""
    nchunks = (len(trans_bytes) + chunk_size - 1) // chunk_size
    sizes = [chunk_size] * (nchunks - 1) + [len(trans_bytes) - (nchunks - 1) * chunk_size]
    total = nchunks * chunk_size
    buf = trans_bytes + b"\x00" * (total - len(trans_bytes))
    d_in = drv.alloc(total)
    try:
        drv.htod(d_in, buf)
        offs = list(np.cumsum([0] + sizes))[:-1]
        arr = DevArray(d_in, total, "|u1")
        codec = nvcomp.Codec(algorithm=codec_alg, uncomp_chunk_size=chunk_size)
        src_batch = nvcomp.as_arrays(arr, offs, sizes)
        cfg = codec.compression_config(sizes)
        enc = codec.encode(src_batch, compression_config=cfg)
        got = bytearray()
        for e in enc:
            d = codec.decode(e, data_type="|u1")
            ci = getattr(d, "__cuda_array_interface__", None)
            n = int(np.prod(ci["shape"])) * np.dtype(ci["typestr"]).itemsize
            got.extend(drv.dtoh(ci["data"][0], n))
        return bytes(bytearray(got[: len(trans_bytes)])) == trans_bytes
    finally:
        drv.free(d_in)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    datasets = ["silicon", "ceo2"] if not a.fast else ["silicon"]

    drv = PrimaryCtx()
    lib = load_sbz()
    err = ct.create_string_buffer(512)
    ec = lib.sbz_ectx_create_cuda(0, KDIR.encode(), err, len(err))
    assert ec, lib.sbz_ectx_error(ec).decode()

    print("nvCOMP baseline (bitshuffle-transposed input, narrow=1, %d frames/call):" % NF)
    for dataset in datasets:
        frame = load_case(dataset)
        e = frame.dtype.itemsize
        fb = frame.nbytes
        frame_u8 = np.ascontiguousarray(frame).tobytes()
        for codec, blk in (("lz4", PAC_LZ4_BLOCK), ("zstd", PAC_ZSTD_BLOCK)):
            # transposed input via pac_ref and via the library; must match
            t_pac = transpose_pacref(frame_u8, e, blk)
            t_lib = transpose_lib(frame_u8, e, blk, NF, drv, lib, ec)
            ident = (t_pac * NF) == t_lib
            print("%s %s: transpose pac_ref==library %s (%d bytes/frame)" % (
                dataset, codec, ident, fb))
            trans = t_pac * NF
            med, total_comp, ub, nchunks = bench_codec(drv, trans, blk, codec)
            gbps = (ub / 1e9) / med
            ratio = ub / max(1, total_comp)
            ht = roundtrip_ok(drv, codec, trans, blk)
            print(" nvCOMP %-4s chunk=%-6d : med %.3f ms  %6.2f GB/s  ratio %6.3f  "
                  "(%d chunks) roundtrip=%s" % (codec, blk, med * 1e3, gbps, ratio, nchunks, ht))
            # nvCOMP default chunk size (64 KiB)
            med2, total_comp2, ub2, nchunks2 = bench_codec(drv, trans, NVCOMP_DEFAULT_CHUNK, codec)
            gbps2 = (ub2 / 1e9) / med2
            ratio2 = ub2 / max(1, total_comp2)
            ht2 = roundtrip_ok(drv, codec, trans, NVCOMP_DEFAULT_CHUNK)
            print(" nvCOMP %-4s chunk=%-6d : med %.3f ms  %6.2f GB/s  ratio %6.3f  "
                  "(%d chunks) roundtrip=%s" % (codec, NVCOMP_DEFAULT_CHUNK, med2 * 1e3, gbps2, ratio2, nchunks2, ht2))

    lib.sbz_ectx_destroy(ec)


if __name__ == "__main__":
    main()
