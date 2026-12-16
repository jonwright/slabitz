#!/usr/bin/env python3
"""T18 tests: GPU bitshuffle-LZ4 encoder vs pac-zstd, lz4.block, bitshuffle/hdf5plugin, and slabitz decoder.

Usage:
  python3 tests/run_lz4_encode.py            # full correctness + independent decoders
  python3 tests/run_lz4_encode.py --fast     # small subset (for compute-sanitizer)
  python3 tests/run_lz4_encode.py --bench    # 16-frame throughput vs pac-zstd CPU
"""

from __future__ import print_function, division

import argparse
import ctypes as ct
import multiprocessing
import multiprocessing.pool
import os
import struct
import sys
import threading
import time

from bshuf_compat import bitshuffle  # the package, or its numpy backport (Python 2)
import h5py
import hdf5plugin  # noqa: F401
from lz4_compat import lz4_block  # lz4.block, or its ctypes backport
import numpy as np

from py23 import perf_counter, as_bytes, default_rng
from h5compat import hdf5plugin_decode, read_dataset
from outcome import finish, data_missing

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import pac_ref  # noqa: E402

LIB = os.path.join(ROOT, "build", "libslabitz.so")
KDIR = os.environ.get("SLABITZ_KERNEL_DIR", os.path.join(ROOT, "build"))

SBZ_OK = 0
SBZ_ERR_LIMIT = -6
SBZ_CODEC_LZ4 = 1


class SbzChunk(ct.Structure):
    _fields_ = [("offs", ct.c_uint64), ("size", ct.c_uint64)]


class SbzBshufGeom(ct.Structure):
    _fields_ = [
        ("elemSize", ct.c_uint32),
        ("chunkBytes", ct.c_uint64),
        ("blockBytes", ct.c_uint32),
    ]


class PrimaryCuda:
    """Tiny ctypes wrapper over device 0's context, made current before sbz_ctx_create."""

    def __init__(self):
        cu = ct.CDLL(os.environ.get("CUDA_DRIVER", "libcuda.so.1"))
        self.cu = cu
        cu.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
        cu.cuCtxSetCurrent.argtypes = [ct.c_void_p]
        self._pctx = ct.c_void_p()
        assert cu.cuInit(0) == 0, "cuInit failed"
        rc = cu.cuCtxGetCurrent(ct.byref(self._pctx))
        assert rc == 0, "cuCtxGetCurrent failed: %d" % rc
        if not self._pctx.value:
            # T26: the library leaves no context of its own current, so make device 0's
            # primary context (driver 340: one of our own) current before sbz_*_create,
            # which then uses it: our buffers and the library's share a context.
            d = ct.c_int()
            assert cu.cuDeviceGet(ct.byref(d), 0) == 0, "cuDeviceGet failed"
            retain = getattr(cu, "cuDevicePrimaryCtxRetain", None)
            if retain is not None:
                retain.argtypes = [ct.POINTER(ct.c_void_p), ct.c_int]
                rc = retain(ct.byref(self._pctx), d)
            else:
                cu.cuCtxCreate_v2.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int]
                rc = cu.cuCtxCreate_v2(ct.byref(self._pctx), 0, d)
            assert rc == 0 and self._pctx.value, "device 0 context: CUresult %d" % rc
            cu.cuCtxSetCurrent(self._pctx)
        self.mem_alloc = cu.cuMemAlloc_v2
        self.mem_alloc.argtypes = [ct.POINTER(ct.c_uint64), ct.c_size_t]
        self.mem_free = cu.cuMemFree_v2
        self.mem_free.argtypes = [ct.c_uint64]
        self.htod_fn = cu.cuMemcpyHtoD_v2
        self.htod_fn.argtypes = [ct.c_uint64, ct.c_void_p, ct.c_size_t]
        self.dtoh_fn = cu.cuMemcpyDtoH_v2
        self.dtoh_fn.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_size_t]

    def alloc(self, nbytes):
        self.cu.cuCtxSetCurrent(self._pctx)
        p = ct.c_uint64(0)
        rc = self.mem_alloc(ct.byref(p), max(nbytes, 4))
        assert rc == 0, "cuMemAlloc_v2 failed: %d" % rc
        return p.value

    def free(self, ptr):
        if ptr:
            self.cu.cuCtxSetCurrent(self._pctx)
            self.mem_free(ptr)

    def htod(self, ptr, data_bytes):
        self.cu.cuCtxSetCurrent(self._pctx)
        buf = (ct.c_uint8 * len(data_bytes)).from_buffer_copy(data_bytes)
        rc = self.htod_fn(ptr, buf, len(data_bytes))
        assert rc == 0, "cuMemcpyHtoD_v2 failed: %d" % rc

    def dtoh(self, ptr, nbytes):
        self.cu.cuCtxSetCurrent(self._pctx)
        buf = (ct.c_uint8 * nbytes)()
        rc = self.dtoh_fn(buf, ptr, nbytes)
        assert rc == 0, "cuMemcpyDtoH_v2 failed: %d" % rc
        return as_bytes(buf)


def load_lib():
    lib = ct.CDLL(LIB)
    lib.sbz_ctx_create.restype = ct.c_void_p
    lib.sbz_ctx_create.argtypes = [ct.c_int, ct.c_char_p, ct.c_char_p, ct.c_size_t]
    lib.sbz_ctx_destroy.argtypes = [ct.c_void_p]
    lib.sbz_ctx_error.restype = ct.c_char_p
    lib.sbz_ctx_error.argtypes = [ct.c_void_p]
    lib.sbz_ctx_wait.argtypes = [ct.c_void_p]
    lib.sbz_ctx_alloc_count.restype = ct.c_uint64
    lib.sbz_ctx_alloc_count.argtypes = [ct.c_void_p]
    lib.sbz_bshuf_encode_bound.restype = ct.c_uint64
    lib.sbz_bshuf_encode_bound.argtypes = [ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint64]
    lib.sbz_bshuf_encode_device.argtypes = [
        ct.c_void_p, ct.c_int, ct.c_uint32, ct.c_uint32,
        ct.c_uint64, ct.c_uint32, ct.c_uint64,
        ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_void_p,
    ]
    lib.sbz_bshuf_decode_device.argtypes = [
        ct.c_void_p, ct.c_int, ct.POINTER(SbzBshufGeom), ct.c_uint64,
        ct.POINTER(SbzChunk), ct.c_uint32, ct.c_uint64, ct.c_uint64,
        ct.c_uint64, ct.c_uint64, ct.c_void_p,
    ]
    return lib


def decode_chunk_lz4_hand(chunk_bytes, elem_size, dtype):
    """Split filter-32008 chunk by hand and decode each block with lz4.block + bitshuffle."""
    total, blk_bytes = struct.unpack(">QI", chunk_bytes[:12])
    pos = 12
    out = bytearray()
    done = 0
    while done < total:
        b = min(total - done, blk_bytes)
        tail = b % (8 * elem_size)
        nb = b - tail
        if nb > 0:
            (csize,) = struct.unpack(">I", chunk_bytes[pos : pos + 4])
            pos += 4
            raw_t = lz4_block.decompress(chunk_bytes[pos : pos + csize], uncompressed_size=nb)
            pos += csize
            t_arr = np.frombuffer(raw_t, dtype=dtype)
            out.extend(bitshuffle.bitunshuffle(t_arr, nb // elem_size).view(np.uint8).tobytes())
        if tail > 0:
            out.extend(chunk_bytes[pos : pos + tail])
            pos += tail
        done += b
    assert pos == len(chunk_bytes), "trailing bytes in chunk: %d != %d" % (pos, len(chunk_bytes))
    return as_bytes(out)


def decode_chunk_hdf5plugin(chunk_bytes, shape, dtype, block_bytes):
    """Decode filter-32008 chunk via h5py + hdf5plugin."""
    e = np.dtype(dtype).itemsize
    a = hdf5plugin_decode(chunk_bytes, shape, dtype, "lz4", block_bytes // e)
    return a.view(np.uint8).tobytes()


def gpu_encode_frames(lib, ctx, drv, frames_list, block_bytes):
    nframes = len(frames_list)
    arr = np.ascontiguousarray(np.stack(frames_list, axis=0))
    e = arr.dtype.itemsize
    fb = frames_list[0].nbytes
    cap = lib.sbz_bshuf_encode_bound(e, block_bytes, nframes, fb)
    assert cap > 0

    d_src = drv.alloc(arr.nbytes)
    d_dst = drv.alloc(cap)
    d_offs = drv.alloc((nframes + 1) * 8)
    try:
        drv.htod(d_src, arr.view(np.uint8).tobytes())
        rc = lib.sbz_bshuf_encode_device(
            ctx, SBZ_CODEC_LZ4, e, block_bytes, d_src, nframes, fb, d_dst, cap, d_offs, None
        )
        assert rc == SBZ_OK, "sbz_bshuf_encode_device failed: %d (%s)" % (rc, lib.sbz_ctx_error(ctx).decode())
        rc = lib.sbz_ctx_wait(ctx)
        assert rc == SBZ_OK, "sbz_ctx_wait failed: %d (%s)" % (rc, lib.sbz_ctx_error(ctx).decode())

        offs = np.frombuffer(drv.dtoh(d_offs, (nframes + 1) * 8), dtype=np.uint64)
        total_out = int(offs[nframes])
        assert total_out <= cap
        packed = drv.dtoh(d_dst, total_out)
        chunks = [packed[int(offs[i]) : int(offs[i + 1])] for i in range(nframes)]

        # Also test full device round-trip through slabitz decoder
        spans = (SbzChunk * nframes)(*[SbzChunk(int(offs[i]), int(offs[i + 1] - offs[i])) for i in range(nframes)])
        geom = SbzBshufGeom(e, fb, block_bytes)
        d_rt = drv.alloc(arr.nbytes)
        try:
            rc = lib.sbz_bshuf_decode_device(
                ctx, SBZ_CODEC_LZ4, ct.byref(geom), d_dst, spans, nframes, d_rt, fb, arr.nbytes, 0, None
            )
            assert rc == SBZ_OK, "sbz_bshuf_decode_device failed: %d" % rc
            rc = lib.sbz_ctx_wait(ctx)
            assert rc == SBZ_OK, "decode sbz_ctx_wait failed: %d" % rc
            rt_bytes = drv.dtoh(d_rt, arr.nbytes)
            assert rt_bytes == arr.view(np.uint8).tobytes(), "slabitz GPU decode roundtrip mismatch"
        finally:
            drv.free(d_rt)

        return chunks
    finally:
        drv.free(d_src)
        drv.free(d_dst)
        drv.free(d_offs)


def load_matrix_cases():
    """(cases, not_run_delta). The matrix dataset cases, or ([], 1) when SLABITZ_EXAMPLES
    is missing (reported through outcome.data_missing)."""
    ex = os.environ.get("SLABITZ_EXAMPLES", "")
    needed = ["silicon_u16_zstd2_256k.h5", "ceo2_u32_zstd2_256k.h5", "thaumatin_9_1_000001.h5", "mask.h5"]
    if not ex or not all(os.path.isfile(os.path.join(ex, fn)) for fn in needed):
        print("matrix: not run (SLABITZ_EXAMPLES unset or incomplete)")
        return [], data_missing("real data", ex or None)

    with h5py.File(os.path.join(ex, "mask.h5"), "r") as f:
        mask4m = f["mask"][:].astype(bool)
    datasets = {}
    with h5py.File(os.path.join(ex, "silicon_u16_zstd2_256k.h5"), "r") as f:
        datasets["silicon"] = (read_dataset(f["entry_0000/ESRF-ID11/eiger/data"], 0), mask4m)
    with h5py.File(os.path.join(ex, "ceo2_u32_zstd2_256k.h5"), "r") as f:
        datasets["ceo2"] = (read_dataset(f["entry_0000/ESRF-ID11/eiger/data"], 0), mask4m)
    with h5py.File(os.path.join(ex, "thaumatin_9_1_000001.h5"), "r") as f:
        th = read_dataset(f["data"], 0)
        datasets["thaumatin"] = (th, th == 65535)

    out = []
    for name, (raw, m) in datasets.items():
        for dt in (np.uint16, np.uint32):
            for mode in ("mask0", "maskmax-1"):
                a = raw.astype(dt, copy=True)
                a[m] = 0 if mode == "mask0" else np.iinfo(dt).max
                out.append(("%s_%s_%s" % (name, np.dtype(dt).name, mode), a))
    return out, 0


def run_tests(lib, ctx, drv, pac_path, fast=False):
    not_run = 0
    pac_ok = bool(pac_path) and os.path.isfile(pac_path)
    pac = enc = None
    if pac_ok:
        pac = pac_ref._load_pac(pac_path)
        enc = pac.pac_create(pac_ref.PAC_LZ4)
        pac.pac_set_narrow(enc, 1)
    else:
        not_run += data_missing("libpac.so", pac_path)

    cases = []
    rng = default_rng(1801)
    for dt in (np.uint8, np.uint16, np.uint32, np.uint64):
        e = np.dtype(dt).itemsize
        blks = [8192, pac_ref.PAC_LZ4_BLOCK] if fast else [8192, pac_ref.PAC_LZ4_BLOCK, 253952]
        for blk in blks:
            n_elems = (blk // e) + (blk // (2 * e)) + 5
            arr = rng.integers(0, 120, size=n_elems, dtype=dt)
            cases.append(("rand_%s_blk%d" % (np.dtype(dt).name, blk), [arr], blk))

    cases.append(("allzero_u16", [np.zeros(200003, dtype=np.uint16)], pac_ref.PAC_LZ4_BLOCK))
    # Explicit LZ4 last-12-byte rule test: match inside last plane starting at n - 10 of length 5
    t_pat = np.arange(256, dtype=np.uint8)
    t_pat[245:251] = 0xAA
    t_pat[251:256] = np.array([1, 2, 3, 4, 5], dtype=np.uint8)
    cases.append(("last12_rule_u8", [bitshuffle.bitunshuffle(t_pat, 256)], 8192))
    if not fast:
        cases.append(("multiframe_u16", [rng.integers(0, 50, size=70005, dtype=np.uint16) for _ in range(4)], pac_ref.PAC_LZ4_BLOCK))

    matrix, matrix_not_run = load_matrix_cases()
    not_run += matrix_not_run
    if fast and matrix:
        matrix = matrix[:2]
    for label, arr in matrix:
        cases.append((label, [arr], pac_ref.PAC_LZ4_BLOCK))
        if not fast and label in ("silicon_uint16_mask0", "ceo2_uint32_mask0"):
            cases.append((label + "_8k", [arr], 8192))
            cases.append((label + "_248k", [arr], 253952))

    total_chunks = 0
    total_bytes = 0
    for label, frs, blk in cases:
        e = frs[0].dtype.itemsize
        gpu_chunks = gpu_encode_frames(lib, ctx, drv, frs, blk)
        for fi, fr in enumerate(frs):
            got = gpu_chunks[fi]
            # pac byte-identical check (not run when libpac.so is missing, Part F1)
            if pac_ok:
                want = pac_ref._pac_c_lz4(pac, enc, fr, blk)
                if got != want:
                    raise AssertionError(
                        "%s frame %d: GPU chunk len=%d != pac_compress_chunk len=%d"
                        % (label, fi, len(got), len(want))
                    )
            # Independent decoders: lz4.block + bitshuffle, and h5py + hdf5plugin
            raw_want = fr.view(np.uint8).tobytes()
            dec_hand = decode_chunk_lz4_hand(got, e, fr.dtype)
            assert dec_hand == raw_want, "%s: hand lz4+bitshuffle decode mismatch" % label
            dec_h5 = decode_chunk_hdf5plugin(got, fr.shape, fr.dtype, blk)
            assert dec_h5 == raw_want, "%s: hdf5plugin decode mismatch" % label

            total_chunks += 1
            total_bytes += len(got)

    # Overflow check (dst_capacity too small -> SBZ_ERR_LIMIT)
    fr0 = cases[0][1][0]
    d_src = drv.alloc(fr0.nbytes)
    d_dst = drv.alloc(16)
    d_offs = drv.alloc(16)
    try:
        drv.htod(d_src, fr0.view(np.uint8).tobytes())
        rc = lib.sbz_bshuf_encode_device(
            ctx, SBZ_CODEC_LZ4, fr0.dtype.itemsize, cases[0][2],
            d_src, 1, fr0.nbytes, d_dst, 16, d_offs, None
        )
        assert rc == SBZ_OK
        rc = lib.sbz_ctx_wait(ctx)
        assert rc == SBZ_ERR_LIMIT, "expected SBZ_ERR_LIMIT on small dst_capacity, got %d" % rc
    finally:
        drv.free(d_src)
        drv.free(d_dst)
        drv.free(d_offs)

    # Zero-alloc check on repeated same-size encode calls
    fr_z = np.zeros(100003, dtype=np.uint16)
    _ = gpu_encode_frames(lib, ctx, drv, [fr_z], pac_ref.PAC_LZ4_BLOCK)
    allocs_before = lib.sbz_ctx_alloc_count(ctx)
    _ = gpu_encode_frames(lib, ctx, drv, [fr_z], pac_ref.PAC_LZ4_BLOCK)
    allocs_after = lib.sbz_ctx_alloc_count(ctx)
    # Note: gpu_encode_frames also runs sbz_bshuf_decode_device which already warmed up too
    assert allocs_after == allocs_before, "expected 0 new allocs on repeat call (%d -> %d)" % (
        allocs_before, allocs_after
    )

    if enc is not None:
        pac.pac_free(enc)
    assert total_chunks > 0 and total_bytes > 0
    print("T18 PASS: %d chunks, %d compressed bytes compared (%slz4+bitshuffle, hdf5plugin, slabitz RT, overflow, zero-alloc)" % (
        total_chunks, total_bytes, "byte-identical to pac, " if pac_ok else ""
    ))
    finish(total_chunks, 0, not_run, "libpac.so missing", unit="chunks")


def run_bench(lib, ctx, drv, pac_path):
    ex = os.environ.get("SLABITZ_EXAMPLES", "")
    pac_ok = bool(pac_path) and os.path.isfile(pac_path)
    if not pac_ok:
        finish(0, 0, data_missing("libpac.so", pac_path), "libpac.so missing", unit="chunks")
    pac = pac_ref._load_pac(pac_path)
    with h5py.File(os.path.join(ex, "mask.h5"), "r") as f:
        mask4m = f["mask"][:].astype(bool)
    with h5py.File(os.path.join(ex, "silicon_u16_zstd2_256k.h5"), "r") as f:
        si = read_dataset(f["entry_0000/ESRF-ID11/eiger/data"], 0).astype(np.uint16)
        si[mask4m] = 0
    with h5py.File(os.path.join(ex, "ceo2_u32_zstd2_256k.h5"), "r") as f:
        ce = read_dataset(f["entry_0000/ESRF-ID11/eiger/data"], 0).astype(np.uint32)
        ce[mask4m] = 0

    nframes = 16
    ncpu = multiprocessing.cpu_count() or 1
    blk = pac_ref.PAC_LZ4_BLOCK
    print("\n=== T18 LZ4 Encode Bench (16 frames, 56 kB blocks; ncpu=%d) ===" % ncpu)
    for name, fr in [("silicon_u16", si), ("ceo2_u32", ce)]:
        e = fr.dtype.itemsize
        fb = fr.nbytes
        batch = np.ascontiguousarray(np.repeat(fr[None, ...], nframes, axis=0))
        cap = lib.sbz_bshuf_encode_bound(e, blk, nframes, fb)
        d_src = drv.alloc(batch.nbytes)
        d_dst = drv.alloc(cap)
        d_offs = drv.alloc((nframes + 1) * 8)
        drv.htod(d_src, batch.view(np.uint8).tobytes())

        for _ in range(2):
            assert lib.sbz_bshuf_encode_device(ctx, SBZ_CODEC_LZ4, e, blk, d_src, nframes, fb, d_dst, cap, d_offs, None) == SBZ_OK
            assert lib.sbz_ctx_wait(ctx) == SBZ_OK
        times = []
        for _ in range(7):
            t0 = perf_counter()
            rc = lib.sbz_bshuf_encode_device(ctx, SBZ_CODEC_LZ4, e, blk, d_src, nframes, fb, d_dst, cap, d_offs, None)
            assert rc == SBZ_OK
            rc = lib.sbz_ctx_wait(ctx)
            t1 = perf_counter()
            assert rc == SBZ_OK
            times.append(t1 - t0)
        gpu_med = float(np.median(times))
        gpu_gbps = (batch.nbytes / 1e9) / gpu_med

        # CPU pac 1T
        enc = pac.pac_create(pac_ref.PAC_LZ4)
        ccap = pac.pac_bound(fb, e, blk)
        out = np.empty(ccap, dtype=np.uint8)
        pac.pac_compress_chunk(enc, out.ctypes.data, ccap, fr.ctypes.data, fb, e, blk)
        t0 = perf_counter()
        for _ in range(nframes):
            pac.pac_compress_chunk(enc, out.ctypes.data, ccap, fr.ctypes.data, fb, e, blk)
        cpu1_dt = perf_counter() - t0
        pac.pac_free(enc)
        cpu1_gbps = (batch.nbytes / 1e9) / cpu1_dt

        # CPU pac all cores
        tls = threading.local()
        created = []
        lock = threading.Lock()

        def _worker(_):
            en = getattr(tls, "enc", None)
            if en is None:
                en = pac.pac_create(pac_ref.PAC_LZ4)
                ob = np.empty(ccap, dtype=np.uint8)
                tls.enc = en
                tls.out = ob
                with lock:
                    created.append(en)
            pac.pac_compress_chunk(tls.enc, tls.out.ctypes.data, ccap, fr.ctypes.data, fb, e, blk)

        pool = multiprocessing.pool.ThreadPool(ncpu)
        try:
            list(pool.map(_worker, range(ncpu)))
            t0 = perf_counter()
            list(pool.map(_worker, range(nframes)))
            cpun_dt = perf_counter() - t0
        finally:
            pool.close()
            pool.join()
        for en in created:
            pac.pac_free(en)
        cpun_gbps = (batch.nbytes / 1e9) / cpun_dt

        print("%-14s GPU=%6.2f ms (%6.2f GB/s) | pac_1T=%6.2f ms (%5.2f GB/s) | pac_%dT=%6.2f ms (%5.2f GB/s)" % (
            name, gpu_med * 1e3, gpu_gbps, cpu1_dt * 1e3, cpu1_gbps, ncpu, cpun_dt * 1e3, cpun_gbps
        ))
        drv.free(d_src)
        drv.free(d_dst)
        drv.free(d_offs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument(
        "--pac-lib",
        default=os.environ.get("PAC_LIB", os.path.join(os.path.dirname(ROOT), "pac-zstd", "build", "libpac.so")),
    )
    a = ap.parse_args()

    err = ct.create_string_buffer(512)
    lib = load_lib()
    drv = PrimaryCuda()  # first: sbz_ctx_create uses its context
    ctx = lib.sbz_ctx_create(0, KDIR.encode(), err, len(err))
    if not ctx:
        raise SystemExit("sbz_ctx_create failed: %s" % err.value.decode())
    try:
        if a.bench:
            run_bench(lib, ctx, drv, a.pac_lib)
        else:
            run_tests(lib, ctx, drv, a.pac_lib, fast=a.fast)
    finally:
        lib.sbz_ctx_destroy(ctx)


if __name__ == "__main__":
    main()
