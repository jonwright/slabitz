#!/usr/bin/env python3
"""T19 tests: GPU bitshuffle-zstd encoder vs pac-zstd, check_rfc, zstd 1.5.2, Go, hdf5plugin, and slabitz decoder.

Usage:
  python3 tests/run_zstd_encode.py            # full matrix + random + errata + independent decoders + ratio
  python3 tests/run_zstd_encode.py --fast     # small subset (for compute-sanitizer)
  python3 tests/run_zstd_encode.py --bench    # 16-frame throughput vs pac-zstd CPU
"""
from __future__ import print_function, division

import argparse
import ctypes as ct
import multiprocessing
import multiprocessing.pool
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from py23 import perf_counter, default_rng, as_bytes, run, from_le  # noqa: E402
from h5compat import hdf5plugin_decode, read_dataset  # noqa: E402
from outcome import finish, data_missing  # noqa: E402
import pac_ref  # noqa: E402

LIB = os.path.join(ROOT, "build", "libslabitz.so")
KDIR = os.environ.get("SLABITZ_KERNEL_DIR", os.path.join(ROOT, "build"))
_PAC_LIB_ENV = os.environ.get("PAC_LIB", "")
PAC_ROOT = (
    os.path.dirname(os.path.dirname(os.path.abspath(_PAC_LIB_ENV)))
    if _PAC_LIB_ENV
    else os.path.join(os.path.dirname(ROOT), "pac-zstd")
)
CHECK_RFC = os.path.join(PAC_ROOT, "build", "check_rfc")
VERIFY_152 = os.path.join(PAC_ROOT, "build-compat", "verify_bshuf_zstd_1.5.2")
VERIFY_GO = os.path.join(PAC_ROOT, "build-compat", "verify_go")

SBZ_OK = 0
SBZ_ERR_LIMIT = -6
SBZ_CODEC_ZSTD = 2
PAC_ZSTD = 2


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


def load_sbz():
    lib = ct.CDLL(LIB)
    lib.sbz_ctx_create.argtypes = [ct.c_int, ct.c_char_p, ct.c_char_p, ct.c_size_t]
    lib.sbz_ctx_create.restype = ct.c_void_p
    lib.sbz_ctx_destroy.argtypes = [ct.c_void_p]
    lib.sbz_ctx_error.argtypes = [ct.c_void_p]
    lib.sbz_ctx_error.restype = ct.c_char_p
    lib.sbz_ctx_wait.argtypes = [ct.c_void_p]
    lib.sbz_ctx_wait.restype = ct.c_int
    lib.sbz_ctx_alloc_count.argtypes = [ct.c_void_p]
    lib.sbz_ctx_alloc_count.restype = ct.c_uint64
    lib.sbz_bshuf_encode_bound.argtypes = [ct.c_uint32, ct.c_uint32, ct.c_uint32, ct.c_uint64]
    lib.sbz_bshuf_encode_bound.restype = ct.c_uint64
    lib.sbz_bshuf_encode_device.argtypes = [
        ct.c_void_p, ct.c_int, ct.c_uint32, ct.c_uint32,
        ct.c_uint64, ct.c_uint32, ct.c_uint64, ct.c_uint64,
        ct.c_uint64, ct.c_uint64, ct.c_void_p,
    ]
    lib.sbz_bshuf_encode_device.restype = ct.c_int
    lib.sbz_bshuf_decode_device.argtypes = [
        ct.c_void_p, ct.c_int, ct.POINTER(SbzBshufGeom), ct.c_uint64,
        ct.POINTER(SbzChunk), ct.c_uint32, ct.c_uint64, ct.c_uint64,
        ct.c_uint64, ct.c_uint64, ct.c_void_p,
    ]
    lib.sbz_bshuf_decode_device.restype = ct.c_int
    return lib


def pac_lib():
    """The libpac.so to use, and whether it exists (Part F1: libpac.so is optional).

    $PAC_LIB wins when it points at a real file; when it is unset (or set to a path
    that does not exist) the default beside pac-zstd is tried. Returns (path, ok)."""
    p = os.environ.get("PAC_LIB", "")
    if p:
        return p, os.path.isfile(p)
    default = os.path.join(os.path.dirname(ROOT), "pac-zstd", "build", "libpac.so")
    return default, os.path.isfile(default)


def load_pac(pac_path):
    return pac_ref._load_pac(pac_path)


def pac_compress(pac, enc, arr, block_bytes, sbz_lib):
    e = arr.dtype.itemsize
    fb = arr.nbytes
    cap = pac.pac_bound(fb, e, block_bytes)
    buf = np.empty(cap, dtype=np.uint8)
    m = pac.pac_compress_chunk(enc, buf.ctypes.data, cap, np.ascontiguousarray(arr).ctypes.data, fb, e, block_bytes)
    assert m > 0, "pac_compress_chunk failed: %d" % m
    return buf[:m].tobytes()


def decode_hdf5plugin(chunk_bytes, shape, dtype):
    return hdf5plugin_decode(chunk_bytes, shape, dtype, "zstd")  # decode_chunk on Python 2


def write_pacc_corpus(path, records):
    with open(path, "wb") as f:
        f.write(b"PACC0001")
        f.write(struct.pack("<I", len(records)))
        for name, elem, blk, raw_bytes, chunk_bytes in records:
            nb = name.encode("ascii")
            f.write(struct.pack("<IIIIII", len(nb), PAC_ZSTD, elem, blk, len(raw_bytes), len(chunk_bytes)))
            f.write(nb)
            f.write(raw_bytes)
            f.write(chunk_bytes)


def load_matrix_cases():
    """(cases, not_run_delta). The matrix dataset cases, or ([], 1) when SLABITZ_EXAMPLES
    is missing (reported through outcome.data_missing)."""
    ex = os.environ.get("SLABITZ_EXAMPLES", "")
    needed = ["mask.h5", "silicon_u16_zstd2_256k.h5", "ceo2_u32_zstd2_256k.h5", "thaumatin_9_1_000001.h5"]
    if not (ex and all(os.path.isfile(os.path.join(ex, fn)) for fn in needed)):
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


def gpu_encode_batch(lib, ctx, cu, frames, elem_size, block_bytes, cap_override=None):
    nframes = len(frames)
    raw_list = [np.ascontiguousarray(fr).tobytes() for fr in frames]
    frame_bytes = len(raw_list[0])
    assert all(len(r) == frame_bytes for r in raw_list)
    bound = lib.sbz_bshuf_encode_bound(elem_size, block_bytes, nframes, frame_bytes)
    assert bound > 0
    cap = bound if cap_override is None else cap_override
    d_src = cu.alloc(nframes * frame_bytes)
    d_dst = cu.alloc(max(cap, 16))
    d_offs = cu.alloc((nframes + 1) * 8)
    try:
        cu.htod(d_src, b"".join(raw_list))
        rc = lib.sbz_bshuf_encode_device(
            ctx, SBZ_CODEC_ZSTD, elem_size, block_bytes,
            d_src, nframes, frame_bytes, d_dst, cap, d_offs, None,
        )
        if rc != SBZ_OK:
            return rc, None
        wrc = lib.sbz_ctx_wait(ctx)
        if wrc != SBZ_OK:
            return wrc, None
        offs = struct.unpack("<%dQ" % (nframes + 1), cu.dtoh(d_offs, (nframes + 1) * 8))
        total_out = offs[nframes]
        assert total_out <= cap
        blob = cu.dtoh(d_dst, total_out)
        chunks = [blob[offs[i]:offs[i + 1]] for i in range(nframes)]
        return SBZ_OK, chunks
    finally:
        cu.free(d_src)
        cu.free(d_dst)
        cu.free(d_offs)


def gpu_decode_verify(lib, ctx, cu, chunks, expected_frames, elem_size, block_bytes):
    nframes = len(chunks)
    frame_bytes = expected_frames[0].nbytes
    blob = b"".join(chunks)
    c_arr = (SbzChunk * nframes)()
    geom = SbzBshufGeom(elem_size, frame_bytes, block_bytes)
    off = 0
    for i, ch in enumerate(chunks):
        c_arr[i] = SbzChunk(off, len(ch))
        off += len(ch)
    d_in = cu.alloc(max((len(blob) + 15) & ~3, 16))
    d_out = cu.alloc(nframes * frame_bytes)
    try:
        cu.htod(d_in, blob)
        rc = lib.sbz_bshuf_decode_device(
            ctx, SBZ_CODEC_ZSTD, ct.byref(geom), d_in, c_arr, nframes,
            d_out, frame_bytes, nframes * frame_bytes, 0, None,
        )
        assert rc == SBZ_OK, "sbz_bshuf_decode_device rc=%d (%s)" % (rc, lib.sbz_ctx_error(ctx))
        wrc = lib.sbz_ctx_wait(ctx)
        assert wrc == SBZ_OK, "sbz_ctx_wait decode rc=%d (%s)" % (wrc, lib.sbz_ctx_error(ctx))
        got_all = cu.dtoh(d_out, nframes * frame_bytes)
        for i, exp in enumerate(expected_frames):
            exp_b = np.ascontiguousarray(exp).tobytes()
            got_b = got_all[i * frame_bytes:(i + 1) * frame_bytes]
            assert got_b == exp_b, "GPU roundtrip mismatch frame %d" % i
    finally:
        cu.free(d_in)
        cu.free(d_out)


def run_tests(fast=False):
    lib = load_sbz()
    pac_path, pac_ok = pac_lib()
    not_run = 0
    pac = enc = None
    if pac_ok:
        pac = load_pac(pac_path)
        enc = pac.pac_create(PAC_ZSTD)
    else:
        not_run += data_missing("libpac.so", pac_path)

    err = ct.create_string_buffer(512)
    cu = PrimaryCuda()  # first: sbz_ctx_create uses its context
    ctx = lib.sbz_ctx_create(0, KDIR.encode(), err, len(err))
    assert ctx, "sbz_ctx_create failed: %s" % err.value.decode()

    try:
        cases = []
        matrix, matrix_not_run = load_matrix_cases()
        not_run += matrix_not_run
        if fast:
            matrix = matrix[:2]
        for label, arr in matrix:
            blks = (253952,) if fast else (8192, 253952)
            for blk in blks:
                cases.append(("%s_b%d" % (label, blk), arr, blk, True))

        rng = default_rng(20261129)
        dtypes = (np.uint16, np.uint32) if fast else (np.uint8, np.uint16, np.uint32, np.uint64)
        blks = (8192,) if fast else (8192, 253952)
        for dt in dtypes:
            e = np.dtype(dt).itemsize
            for blk in blks:
                n_elems = (blk // e) + (blk // (2 * e)) + 5
                hi = 200 if e == 1 else 500
                arr = rng.integers(0, hi, size=n_elems, dtype=dt)
                cases.append(("rand_%s_b%d" % (np.dtype(dt).name, blk), arr, blk, False))

        # Edge + erratum cases
        cases.append(("allzero_u16", np.zeros(200003, dtype=np.uint16), 253952, False))
        cases.append(("const_u32", np.full(100007, 0x12345678, dtype=np.uint32), 253952, False))
        cases.append(("rle_131072", np.zeros(131072, dtype=np.uint8), 131072, False))
        cases.append(("incomp_131072", rng.integers(0, 256, size=131072, dtype=np.uint8), 131072, False))
        cases.append(("small_tail_u32", rng.integers(0, 1000, size=5, dtype=np.uint32), 8192, False))

        # CF-05 adversarial: dense 4-byte matches at plane offset P with 1-byte random literals
        from bshuf_compat import bitshuffle  # the package, or its numpy backport (Python 2)
        def make_adversarial_dense_match(dt, blk):
            e = np.dtype(dt).itemsize
            plane = blk // (8 * e)
            t = bytearray(rng.integers(0, 256, size=blk, dtype=np.uint8).tobytes())
            # Fill planes 1.. with alternating 4-byte match from -plane and 1-byte random literal
            for pos in range(plane, blk - 4, 5):
                t[pos : pos + 4] = t[pos - plane : pos - plane + 4]
            raw = np.frombuffer(bytes(bytearray(t)), dtype=dt)
            return bitshuffle.bitunshuffle(raw, blk // e)

        for dt, blk in ((np.uint16, 8192), (np.uint32, 57344)) + (() if fast else ((np.uint32, 253952),)):
            cases.append(("cf05_dense_match_%s_b%d" % (np.dtype(dt).name, blk),
                          make_adversarial_dense_match(dt, blk), blk, False))

        corpus_records = []
        total_chunks = 0
        total_gpu_bytes = 0
        matrix_gpu_total = 0
        matrix_pac_total = 0

        if matrix and pac_ok:
            print("%-32s %10s %10s %8s" % ("Matrix Case", "GPU (B)", "pac (B)", "Ratio"))

        for label, arr, blk, is_matrix in cases:
            elem = arr.dtype.itemsize
            rc, chunks = gpu_encode_batch(lib, ctx, cu, [arr], elem, blk)
            assert rc == SBZ_OK, "%s: gpu_encode_batch failed rc=%d (%s)" % (label, rc, lib.sbz_ctx_error(ctx))
            ch = chunks[0]

            # 1. GPU decode round-trip
            gpu_decode_verify(lib, ctx, cu, [ch], [arr], elem, blk)
            if label == "rle_131072":
                bh0 = from_le(ch[25:28])
                assert ((bh0 >> 1) & 3) == 1 and (bh0 >> 3) == 131071, (
                    "rle_131072 Guard 3 failed: btype=%d bsize=%d" % ((bh0 >> 1) & 3, bh0 >> 3)
                )

            # 2. hdf5plugin decode
            got_h5 = decode_hdf5plugin(ch, arr.shape, arr.dtype)
            assert np.array_equal(got_h5, arr), "%s: hdf5plugin mismatch" % label

            # 3. pac comparison (not run when libpac.so is missing, Part F1)
            if pac_ok:
                pac_ch = pac_compress(pac, enc, arr, blk, lib)
                if is_matrix:
                    ratio = (len(ch) - len(pac_ch)) / float(len(pac_ch)) * 100.0
                    print("%-32s %10d %10d %+7.2f%%" % (label, len(ch), len(pac_ch), ratio))
                    matrix_gpu_total += len(ch)
                    matrix_pac_total += len(pac_ch)
                    if not fast:
                        assert len(ch) <= len(pac_ch) * 1.10, "%s exceeded +10%% ratio target (%+.2f%%)" % (label, ratio)

            raw_bytes = np.ascontiguousarray(arr).tobytes()
            corpus_records.append((label, elem, blk, raw_bytes, ch))
            total_chunks += 1
            total_gpu_bytes += len(ch)

        if matrix_pac_total > 0:
            tot_ratio = (matrix_gpu_total - matrix_pac_total) / float(matrix_pac_total) * 100.0
            print("%-32s %10d %10d %+7.2f%%" % ("TOTAL (matrix)", matrix_gpu_total, matrix_pac_total, tot_ratio))
            if not fast:
                assert matrix_gpu_total <= matrix_pac_total * 1.05, "Matrix total exceeded +5%% (%+.2f%%)" % tot_ratio

        # 4. Erratum Guard 1 direct-kernel test: ub == 131072 with exact csize == 131072 (seqOverflow == 0)
        def run_erratum_csize_131072_check():
            if ROOT not in sys.path:
                sys.path.insert(0, ROOT)
            import kparams  # noqa: E402

            class BufArg(ct.Structure):
                _fields_ = [("data", ct.c_uint64), ("count", ct.c_uint64)]

            kinfo = kparams.info("ZstdEncodeBlocks")
            cubin_rel = kinfo["cubin"]
            fatbin_path = os.path.join(KDIR, os.path.splitext(cubin_rel)[0] + ".fatbin")
            cubin_path = os.path.join(KDIR, cubin_rel)
            kpath = fatbin_path if os.path.isfile(fatbin_path) else cubin_path
            assert os.path.isfile(kpath), "Missing ZstdEncodeBlocks kernel at %s" % kpath

            rng_e = default_rng(131072)
            t = bytearray(rng_e.integers(0, 256, size=131072, dtype=np.uint8).tobytes())
            # Single 9-byte match (pos=8, off=8, ml=9) -> litCount=131063, nbSeq=1:
            # Raw lits (3 + 131063 = 131066 B) + nbSeq=1 (1B) + modes (1B) + 3x RLE (3B) + 1B bitstream = 131072 B.
            t[8:17] = t[0:9]
            t_bytes = bytes(bytearray(t))
            raw_u8 = bitshuffle.bitunshuffle(np.frombuffer(t_bytes, dtype=np.uint8), 131072)

            meta_bytes = struct.pack("<8I", 0, 0, 131072, 131072, 2, 131063, 1, 0)
            sub_meta_bytes = struct.pack("<6I", 0, 131072, 0, 1, 131063, 1)

            def pack_seq(ll, ml, off):
                w0 = (ll & 0x3FFFF) | ((ml & 0x3FFF) << 18)
                w1 = ((ml >> 14) & 0xF) | (off << 4)
                return struct.pack("<2I", w0, w1)

            seq_bytes = pack_seq(8, 9, 8) + pack_seq(131055, 0, 0)
            slot_stride = 131072 + 512
            lit_stride = 131072
            seq_stride = 64

            d_trans = cu.alloc(131072)
            d_meta = cu.alloc(32)
            d_sub_meta = cu.alloc(24)
            d_seqs = cu.alloc(seq_stride * 8)
            d_lits = cu.alloc(lit_stride)
            d_slots = cu.alloc(slot_stride)
            d_sub_sizes = cu.alloc(4)
            d_blk_sizes = cu.alloc(4)
            d_rec_sizes = cu.alloc(4)
            mod = ct.c_void_p()
            try:
                cu.htod(d_trans, t_bytes)
                cu.htod(d_meta, meta_bytes)
                cu.htod(d_sub_meta, sub_meta_bytes)
                cu.htod(d_seqs, seq_bytes)

                args = [
                    BufArg(d_trans, 131072),
                    BufArg(d_meta, 1),
                    BufArg(d_sub_meta, 1),
                    BufArg(d_seqs, seq_stride),
                    BufArg(d_lits, lit_stride),
                    BufArg(d_slots, slot_stride),
                    BufArg(d_sub_sizes, 1),
                    BufArg(d_blk_sizes, 1),
                    BufArg(d_rec_sizes, 1),
                    ct.c_uint32(1),
                    ct.c_uint32(seq_stride),
                    ct.c_uint32(slot_stride),
                    ct.c_uint32(lit_stride),
                    ct.c_uint32(1),
                    ct.c_uint32(1),
                    ct.c_uint32(1),
                    ct.c_uint32(0),
                ]
                kparams.check_args("ZstdEncodeBlocks", args)

                cu.cu.cuCtxSetCurrent(cu._pctx)
                cu.cu.cuModuleLoad.argtypes = [ct.POINTER(ct.c_void_p), ct.c_char_p]
                cu.cu.cuModuleUnload.argtypes = [ct.c_void_p]
                cu.cu.cuModuleGetFunction.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p]
                cu.cu.cuLaunchKernel.argtypes = [
                    ct.c_void_p,
                    ct.c_uint, ct.c_uint, ct.c_uint,
                    ct.c_uint, ct.c_uint, ct.c_uint,
                    ct.c_uint, ct.c_void_p,
                    ct.POINTER(ct.c_void_p), ct.c_void_p,
                ]
                cu.cu.cuCtxSynchronize.argtypes = []

                assert cu.cu.cuModuleLoad(ct.byref(mod), kpath.encode()) == 0
                fn = ct.c_void_p()
                assert cu.cu.cuModuleGetFunction(ct.byref(fn), mod, kinfo["entry"].encode()) == 0
                ptrs = (ct.c_void_p * len(args))(*[ct.cast(ct.byref(a), ct.c_void_p) for a in args])
                rc_l = cu.cu.cuLaunchKernel(fn, 1, 1, 1, kinfo["block_x"], 1, 1, 0, None, ptrs, None)
                assert rc_l == 0, "cuLaunchKernel ZstdEncodeBlocks failed: %d" % rc_l
                assert cu.cu.cuCtxSynchronize() == 0

                fsize = struct.unpack("<I", cu.dtoh(d_sub_sizes, 4))[0]
                frame = cu.dtoh(d_slots, fsize)
            finally:
                if mod.value:
                    cu.cu.cuModuleUnload(mod)
                for ptr in (d_trans, d_meta, d_sub_meta, d_seqs, d_lits, d_slots, d_sub_sizes, d_blk_sizes, d_rec_sizes):
                    cu.free(ptr)

            # Frame header for 131072 bytes: 4B magic + 1B FHD (0xA0) + 4B FCS = 9B.
            bh0 = from_le(frame[9:12])
            assert ((bh0 >> 1) & 3) == 0 and (bh0 >> 3) == 131072, (
                "erratum_csize_131072 Guard 1 failed: btype=%d bsize=%d" % ((bh0 >> 1) & 3, bh0 >> 3)
            )
            ch = struct.pack(">QI", 131072, 131072) + struct.pack(">I", len(frame)) + frame
            gpu_decode_verify(lib, ctx, cu, [ch], [raw_u8], 1, 131072)
            got_h5 = decode_hdf5plugin(ch, raw_u8.shape, raw_u8.dtype)
            assert np.array_equal(got_h5, raw_u8), "erratum_csize_131072: hdf5plugin mismatch"
            corpus_records.append(("erratum_csize_131072", 1, 131072, np.ascontiguousarray(raw_u8).tobytes(), ch))
            return len(ch)

        total_chunks += 1
        total_gpu_bytes += run_erratum_csize_131072_check()

        # 5. External RFC 8878 + zstd 1.5.2 + Go validators
        skip_ext = os.environ.get("SLABITZ_SKIP_EXTERNAL") in ("1", "true", "TRUE", "yes")
        ran_validators = []
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
            cpath = tf.name
        try:
            write_pacc_corpus(cpath, corpus_records)
            for vname, tool in (("check_rfc", CHECK_RFC), ("zstd-1.5.2", VERIFY_152), ("Go", VERIFY_GO)):
                if os.path.isfile(tool):
                    res = run([tool, cpath], capture=True, text=True)
                    assert res.returncode == 0, "%s failed:\n%s\n%s" % (tool, res.stdout, res.stderr)
                    ran_validators.append(vname)
                elif not skip_ext and pac_ok:
                    raise RuntimeError("external validator missing: %s (set SLABITZ_SKIP_EXTERNAL=1 to skip)" % tool)
                else:
                    print("%s: not run (missing %s)" % (vname, tool))
        finally:
            if os.path.exists(cpath):
                os.unlink(cpath)

        # 5. Multi-frame batch + zero-alloc repeat + overflow
        batch = [rng.integers(0, 400, size=20005, dtype=np.uint16) for _ in range(4)]
        rc, bchunks = gpu_encode_batch(lib, ctx, cu, batch, 2, 8192)
        assert rc == SBZ_OK
        gpu_decode_verify(lib, ctx, cu, bchunks, batch, 2, 8192)
        total_chunks += 4
        total_gpu_bytes += sum(len(c) for c in bchunks)

        alloc_before = lib.sbz_ctx_alloc_count(ctx)
        rc, bchunks2 = gpu_encode_batch(lib, ctx, cu, batch, 2, 8192)
        assert rc == SBZ_OK and bchunks2 == bchunks
        alloc_after = lib.sbz_ctx_alloc_count(ctx)
        assert alloc_after == alloc_before, "Repeat encode allocated (%d -> %d)" % (alloc_before, alloc_after)

        rc_ov, _ = gpu_encode_batch(lib, ctx, cu, batch, 2, 8192, cap_override=16)
        assert rc_ov == SBZ_ERR_LIMIT, "Expected SBZ_ERR_LIMIT on overflow, got %d" % rc_ov

        # 6. Python API (slabitz.encode_bound / Decoder.encode / Decoder.encode_device)
        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)
        import slabitz  # noqa: E402
        with slabitz.Decoder(0, kernel_dir=KDIR) as dec:
            assert slabitz.encode_bound(np.uint16, 8192, 2, batch[0].nbytes) > 0
            for cname in ("lz4", "zstd"):
                c1 = dec.encode(batch[0], codec=cname, block_bytes=8192)
                out1, _ = dec.decode([c1], cname, batch[0].dtype, batch[0].shape)
                dec.wait()
                assert np.array_equal(out1.get()[0], batch[0])

                cs = dec.encode(batch[:2], codec=cname, block_bytes=8192)
                out2, _ = dec.decode(cs, cname, batch[0].dtype, batch[0].shape)
                dec.wait()
                got2 = out2.get()
                assert np.array_equal(got2[0], batch[0]) and np.array_equal(got2[1], batch[1])

        assert total_chunks > 0 and total_gpu_bytes > 0
        checks = ran_validators + ["hdf5plugin", "slabitz RT", "overflow", "zero-alloc"]
        print("T19 PASS: %d chunks, %d compressed bytes compared (%s)" % (total_chunks, total_gpu_bytes, ", ".join(checks)))
        finish(total_chunks, 0, not_run, "libpac.so missing", unit="chunks")
    finally:
        if enc is not None:
            pac.pac_free(enc)
        lib.sbz_ctx_destroy(ctx)


def run_bench():
    lib = load_sbz()
    pac_path, pac_ok = pac_lib()
    if not pac_ok:
        finish(0, 0, data_missing("libpac.so", pac_path), "libpac.so missing", unit="cases")
    pac = load_pac(pac_path)
    err = ct.create_string_buffer(512)
    cu = PrimaryCuda()  # first: sbz_ctx_create uses its context
    ctx = lib.sbz_ctx_create(0, KDIR.encode(), err, len(err))
    assert ctx, "sbz_ctx_create failed: %s" % err.value.decode()
    ex = os.environ.get("SLABITZ_EXAMPLES", "")
    ncpu = multiprocessing.cpu_count() or 4
    nframes = 16
    blk = 253952
    tls = threading.local()

    def pac_one(arr, elem):
        e = getattr(tls, "enc", None)
        if e is None:
            e = pac.pac_create(PAC_ZSTD)
            tls.enc = e
            tls.cap = pac.pac_bound(arr.nbytes, elem, blk)
            tls.buf = np.empty(tls.cap, dtype=np.uint8)
        n = pac.pac_compress_chunk(e, tls.buf.ctypes.data, tls.cap, arr.ctypes.data, arr.nbytes, elem, blk)
        assert n > 0
        return n

    try:
        print("=== T19 ZSTD Encode Bench (%d frames, 248 kB blocks; ncpu=%d) ===" % (nframes, ncpu))
        for label, fname, dt in (
            ("silicon_u16", "silicon_u16_zstd2_256k.h5", np.uint16),
            ("ceo2_u32", "ceo2_u32_zstd2_256k.h5", np.uint32),
        ):
            with h5py.File(os.path.join(ex, fname), "r") as f:
                arr = read_dataset(f["entry_0000/ESRF-ID11/eiger/data"], 0).astype(dt, copy=False)
            elem = arr.dtype.itemsize
            raw = np.ascontiguousarray(arr).tobytes()
            frame_bytes = len(raw)
            total_gb = (nframes * frame_bytes) / 1e9

            nf_try = nframes
            d_src = d_dst = d_offs = 0
            bound = 0
            while nf_try >= 4:
                bound = lib.sbz_bshuf_encode_bound(elem, blk, nf_try, frame_bytes)
                try:
                    d_src = cu.alloc(nf_try * frame_bytes)
                    d_dst = cu.alloc(bound)
                    d_offs = cu.alloc((nf_try + 1) * 8)
                except AssertionError:
                    cu.free(d_src); cu.free(d_dst); cu.free(d_offs)
                    d_src = d_dst = d_offs = 0
                    nf_try //= 2
                    continue
                cu.htod(d_src, raw * nf_try)
                rc = lib.sbz_bshuf_encode_device(
                    ctx, SBZ_CODEC_ZSTD, elem, blk,
                    d_src, nf_try, frame_bytes, d_dst, bound, d_offs, None,
                )
                if rc == SBZ_OK:
                    break
                cu.free(d_src); cu.free(d_dst); cu.free(d_offs)
                d_src = d_dst = d_offs = 0
                nf_try //= 2
            if d_src == 0:
                print("%-14s GPU=skipped (insufficient VRAM)" % label)
                continue
            assert lib.sbz_ctx_wait(ctx) == SBZ_OK
            total_gb_gpu = (nf_try * frame_bytes) / 1e9

            def one_gpu():
                rc2 = lib.sbz_bshuf_encode_device(
                    ctx, SBZ_CODEC_ZSTD, elem, blk,
                    d_src, nf_try, frame_bytes, d_dst, bound, d_offs, None,
                )
                assert rc2 == SBZ_OK
                assert lib.sbz_ctx_wait(ctx) == SBZ_OK

            one_gpu()
            gpu_times = []
            for _ in range(7):
                t0 = perf_counter()
                one_gpu()
                gpu_times.append(perf_counter() - t0)
            gpu_med = sorted(gpu_times)[len(gpu_times) // 2]

            cu.free(d_src)
            cu.free(d_dst)
            cu.free(d_offs)

            enc1 = pac.pac_create(PAC_ZSTD)
            cap1 = pac.pac_bound(frame_bytes, elem, blk)
            buf1 = np.empty(cap1, dtype=np.uint8)
            t1_list = []
            for _ in range(3):
                t0 = perf_counter()
                for _ in range(nframes):
                    assert pac.pac_compress_chunk(enc1, buf1.ctypes.data, cap1, arr.ctypes.data, frame_bytes, elem, blk) > 0
                t1_list.append(perf_counter() - t0)
            pac.pac_free(enc1)
            pac1_med = sorted(t1_list)[len(t1_list) // 2]

            pool = multiprocessing.pool.ThreadPool(ncpu)
            try:
                list(pool.map(lambda _: pac_one(arr, elem), range(ncpu)))
                tn_list = []
                for _ in range(3):
                    t0 = perf_counter()
                    list(pool.map(lambda _: pac_one(arr, elem), range(nframes)))
                    tn_list.append(perf_counter() - t0)
            finally:
                pool.close()
                pool.join()
            pacn_med = sorted(tn_list)[len(tn_list) // 2]

            print(
                "%-14s GPU(%2dfr)=%6.2f ms (%6.2f GB/s) | pac_1T=%6.2f ms (%5.2f GB/s) | pac_%dT=%6.2f ms (%5.2f GB/s)"
                % (label, nf_try, gpu_med * 1e3, total_gb_gpu / gpu_med, pac1_med * 1e3, total_gb / pac1_med, ncpu, pacn_med * 1e3, total_gb / pacn_med)
            )
    finally:
        lib.sbz_ctx_destroy(ctx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    if a.bench:
        run_bench()
    else:
        run_tests(fast=a.fast)


if __name__ == "__main__":
    main()
