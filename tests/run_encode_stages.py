#!/usr/bin/env python3
"""T17 tests: GPU bitshuffle transpose and plane-aware parse vs bitshuffle + pac_ref.

Usage:
  python3 tests/run_encode_stages.py            # correctness tests
  python3 tests/run_encode_stages.py --fast     # small subset (for compute-sanitizer)
  python3 tests/run_encode_stages.py --bench    # throughput vs pac-zstd CPU
"""

from __future__ import print_function, division

import argparse
import ctypes as ct
import multiprocessing
import multiprocessing.pool
import os
import sys
import time

from bshuf_compat import bitshuffle  # the package, or its numpy backport (Python 2)
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from py23 import perf_counter, as_bytes, default_rng  # noqa: E402
from slabitz import loader  # noqa: E402
import kparams  # noqa: E402
import pac_ref  # noqa: E402
from h5compat import read_dataset  # noqa: E402
from outcome import finish, data_missing  # noqa: E402

LIB = os.path.join(ROOT, "build", "libslabitz.so")
KDIR = os.environ.get("SLABITZ_KERNEL_DIR", os.path.join(ROOT, "build"))


class SbzEncSeq(ct.Structure):
    _fields_ = [
        ("w0", ct.c_uint32),
        ("w1", ct.c_uint32),
    ]


class SbzEncBlockMeta(ct.Structure):
    _fields_ = [
        ("in_byte_off", ct.c_uint32),
        ("out_byte_off", ct.c_uint32),
        ("block_bytes", ct.c_uint32),
        ("zero_from", ct.c_uint32),
        ("seq_count", ct.c_uint32),
        ("total_lits", ct.c_uint32),
        ("num_zstd_blocks", ct.c_uint32),
        ("flags", ct.c_uint32),
    ]


class Buf(ct.Structure):
    _fields_ = [("data", ct.c_uint64), ("count", ct.c_uint64)]


def load_lib():
    lib = ct.CDLL(LIB)
    lib.sbz_ectx_create_cuda.restype = ct.c_void_p
    lib.sbz_ectx_create_cuda.argtypes = [ct.c_int, ct.c_char_p, ct.c_char_p, ct.c_size_t]
    lib.sbz_ectx_destroy.argtypes = [ct.c_void_p]
    lib.sbz_ectx_error.restype = ct.c_char_p
    lib.sbz_ectx_error.argtypes = [ct.c_void_p]
    lib.sbz_ectx_transpose_and_parse.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.c_uint64,
        ct.c_uint32, ct.c_uint32, ct.c_int, ct.c_int,
    ]
    lib.sbz_ectx_transpose_and_parse_device.argtypes = [
        ct.c_void_p, ct.c_uint64, ct.c_uint32, ct.c_uint64,
        ct.c_uint32, ct.c_uint32, ct.c_int, ct.c_int,
    ]
    lib.sbz_ectx_read_buffer.argtypes = [
        ct.c_void_p, ct.c_char_p, ct.c_void_p, ct.POINTER(ct.c_size_t),
    ]
    lib.sbz_ectx_block_count.restype = ct.c_uint32
    lib.sbz_ectx_block_count.argtypes = [ct.c_void_p]
    lib.sbz_ectx_seq_stride.restype = ct.c_uint32
    lib.sbz_ectx_seq_stride.argtypes = [ct.c_void_p]
    return lib


def read_buf(lib, ec, name):
    n = ct.c_size_t(0)
    rc = lib.sbz_ectx_read_buffer(ec, name.encode(), None, ct.byref(n))
    assert rc == 0, "read_buffer(%s) size failed: %s" % (name, lib.sbz_ectx_error(ec).decode())
    buf = (ct.c_uint8 * max(n.value, 1))()
    rc = lib.sbz_ectx_read_buffer(ec, name.encode(), buf, ct.byref(n))
    assert rc == 0, "read_buffer(%s) failed: %s" % (name, lib.sbz_ectx_error(ec).decode())
    return as_bytes(buf[: n.value])


class PrimaryCuda:
    """Tiny ctypes wrapper over device 0's context, made current before sbz_ectx_create_cuda."""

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
        cu.cuModuleLoadData.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p]
        cu.cuModuleUnload.argtypes = [ct.c_void_p]
        cu.cuModuleGetFunction.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p]
        cu.cuLaunchKernel.argtypes = [
            ct.c_void_p,
            ct.c_uint, ct.c_uint, ct.c_uint,
            ct.c_uint, ct.c_uint, ct.c_uint,
            ct.c_uint, ct.c_void_p,
            ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p),
        ]
        cu.cuCtxSynchronize.argtypes = []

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

    def load_fn(self, cubin_path, name="main_0"):
        data = open(cubin_path, "rb").read()
        mod = ct.c_void_p()
        rc = self.cu.cuModuleLoadData(ct.byref(mod), data)
        assert rc == 0, "cuModuleLoadData failed: %d" % rc
        fn = ct.c_void_p()
        rc = self.cu.cuModuleGetFunction(ct.byref(fn), mod, name.encode())
        assert rc == 0, "cuModuleGetFunction failed: %d" % rc
        return mod, fn

    def launch(self, fn, grid, block, args):
        ptrs = (ct.c_void_p * len(args))(*[ct.cast(ct.byref(a), ct.c_void_p) for a in args])
        rc = self.cu.cuLaunchKernel(
            fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, None, ptrs, None
        )
        assert rc == 0, "cuLaunchKernel failed: %d" % rc

    def synchronize(self):
        rc = self.cu.cuCtxSynchronize()
        assert rc == 0, "cuCtxSynchronize failed: %d" % rc


def gpu_unshuffle_roundtrip(drv, fn_slow, transposed_bytes, frame_bytes, elem_size, block_bytes):
    """Unshuffle transposed_bytes on the GPU using BitUnshuffleSlow, keeping tail verbatim."""
    blocks = []
    done = 0
    while done < frame_bytes:
        b = min(frame_bytes - done, block_bytes)
        tail = b % (8 * elem_size)
        nb = b - tail
        if nb > 0:
            blocks.append((done, nb))
        done += b

    d_in = drv.alloc(len(transposed_bytes))
    d_out = drv.alloc(len(transposed_bytes))
    try:
        drv.htod(d_in, transposed_bytes)
        drv.htod(d_out, transposed_bytes)

        by_elems = {}
        for off, nb in blocks:
            by_elems.setdefault(nb // elem_size, []).append(off)

        for b_elems, offs in by_elems.items():
            tbl = np.array([(o, o) for o in offs], dtype=np.uint32).tobytes()
            d_tbl = drv.alloc(len(tbl))
            try:
                drv.htod(d_tbl, tbl)
                args = [
                    Buf(d_in, len(transposed_bytes)),
                    Buf(d_out, len(transposed_bytes)),
                    Buf(d_tbl, len(offs)),
                    ct.c_uint32(elem_size),
                    ct.c_uint32(b_elems),
                    ct.c_uint32(len(offs)),
                    ct.c_uint32(0),
                ]
                kparams.check_args("BitUnshuffleSlow", args)
                total_elems = len(offs) * b_elems
                drv.launch(fn_slow, (max(1, (total_elems + 255) // 256), 1, 1), (256, 1, 1), args)
            finally:
                drv.free(d_tbl)
        drv.synchronize()
        return drv.dtoh(d_out, len(transposed_bytes))
    finally:
        drv.free(d_in)
        drv.free(d_out)


def test_transpose(lib, ec, drv, fn_slow, fast=False):
    rng = default_rng(1701)
    dtypes = [np.uint8, np.uint16, np.uint32, np.uint64]
    total_blocks = 0
    total_bytes = 0
    cases = 0

    for dt in dtypes:
        e = np.dtype(dt).itemsize
        blk_sizes = [8192, 57344] if fast else [8 * e, 24 * e, 40 * e, 8192, 57344, 253952]
        for blk in blk_sizes:
            n_elems = (blk // e) + (21 if blk >= 8192 else 13)
            arr = rng.integers(0, 1 << min(8 * e, 30), size=n_elems, dtype=np.uint64).astype(dt)
            # Also test narrow values when e > 1
            for narrow in (0, 1):
                if narrow and e > 1:
                    arr_in = (arr & 0xff).astype(dt)
                else:
                    arr_in = arr
                fb = arr_in.nbytes
                rc = lib.sbz_ectx_transpose_and_parse(
                    ec, arr_in.ctypes.data, 1, fb, e, blk, pac_ref.PAC_LZ4, narrow
                )
                assert rc == 0, "transpose_and_parse failed: %s" % lib.sbz_ectx_error(ec).decode()
                got = read_buf(lib, ec, "Transposed")
                ref_t = bitshuffle.bitshuffle(arr_in, blk // e).view(np.uint8).tobytes()
                assert got == ref_t, "transpose mismatch dt=%s blk=%d narrow=%d" % (
                    np.dtype(dt).name, blk, narrow
                )
                unshuf = gpu_unshuffle_roundtrip(drv, fn_slow, got, fb, e, blk)
                assert unshuf == arr_in.view(np.uint8).tobytes(), (
                    "unshuffle roundtrip mismatch dt=%s blk=%d" % (np.dtype(dt).name, blk)
                )
                total_blocks += lib.sbz_ectx_block_count(ec)
                total_bytes += fb
                cases += 1

    assert total_blocks > 0 and total_bytes > 0
    print("Test 1 (GPU transpose + roundtrip) PASS: %d blocks, %d bytes compared" % (
        total_blocks, total_bytes
    ))
    return cases


def load_matrix_cases():
    """(cases, not_run_delta). The matrix dataset cases, or ([], 1) when SLABITZ_EXAMPLES
    is missing (reported through outcome.data_missing)."""
    ex = os.environ.get("SLABITZ_EXAMPLES", "")
    needed = ["silicon_u16_zstd2_256k.h5", "ceo2_u32_zstd2_256k.h5", "thaumatin_9_1_000001.h5", "mask.h5"]
    if not ex or not all(os.path.isfile(os.path.join(ex, fn)) for fn in needed):
        print("matrix: not run (SLABITZ_EXAMPLES unset or incomplete)")
        return [], data_missing("real data", ex or None)

    import h5py
    import hdf5plugin  # noqa: F401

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


def check_parse_case(lib, ec, label, frames_list, elem_size, block_bytes, codec, narrow):
    nframes = len(frames_list)
    arr = np.ascontiguousarray(np.stack(frames_list, axis=0))
    fb = frames_list[0].nbytes

    rc = lib.sbz_ectx_transpose_and_parse(
        ec, arr.ctypes.data, nframes, fb, elem_size, block_bytes, codec, narrow
    )
    assert rc == 0, "%s failed: %s" % (label, lib.sbz_ectx_error(ec).decode())

    nblocks = lib.sbz_ectx_block_count(ec)
    stride = lib.sbz_ectx_seq_stride(ec)
    meta_bytes = read_buf(lib, ec, "BlockMeta")
    seq_bytes = read_buf(lib, ec, "Sequences")
    trans_bytes = read_buf(lib, ec, "Transposed")

    metas = np.frombuffer(meta_bytes, dtype=np.uint32).reshape(nblocks, 8)
    raw_seqs = np.frombuffer(seq_bytes, dtype=np.uint32).reshape(nblocks * stride, 2)
    w0 = raw_seqs[:, 0]
    w1 = raw_seqs[:, 1]
    seqs_arr = np.column_stack([
        w0 & 0x3ffff,
        (w0 >> 18) | ((w1 & 0xf) << 14),
        w1 >> 4,
    ])

    total_seqs = 0
    b_idx = 0
    for f_idx, fr in enumerate(frames_list):
        fr_u8 = np.ascontiguousarray(fr).view(np.uint8).reshape(-1)
        done = 0
        while done < fb:
            b = min(fb - done, block_bytes)
            tail = b % (8 * elem_size)
            nb = b - tail
            m_in, m_out, m_bb, m_zf, m_sc, m_tl, m_nz, m_fl = [int(x) for x in metas[b_idx]]
            assert m_bb == nb, "%s blk %d: block_bytes %d != %d" % (label, b_idx, m_bb, nb)

            if nb > 0:
                ref_t, ref_zf = pac_ref.pac_transpose_block(fr_u8[done : done + nb], elem_size, narrow=bool(narrow))
                gpu_t = trans_bytes[m_out : m_out + nb]
                assert gpu_t == ref_t.tobytes(), "%s blk %d: transpose mismatch" % (label, b_idx)
                assert m_zf == ref_zf, "%s blk %d: zero_from %d != %d" % (label, b_idx, m_zf, ref_zf)

                plane = nb // (8 * elem_size)
                ref_seqs, ref_lits = pac_ref.pac_build(ref_t, nb, plane, ref_zf, codec, start_from=0)
                assert m_sc == len(ref_seqs), "%s blk %d: seq_count %d != %d" % (
                    label, b_idx, m_sc, len(ref_seqs)
                )
                assert m_tl == ref_lits, "%s blk %d: total_lits %d != %d" % (
                    label, b_idx, m_tl, ref_lits
                )
                ref_nzstd = sum(1 for s in ref_seqs if s[1] == 0 and s[2] == 0)
                assert m_nz == ref_nzstd, "%s blk %d: num_zstd_blocks %d != %d" % (
                    label, b_idx, m_nz, ref_nzstd
                )

                base = b_idx * stride
                gpu_s = seqs_arr[base : base + len(ref_seqs)]
                ref_s = np.asarray(ref_seqs, dtype=np.uint32)
                if not np.array_equal(gpu_s, ref_s):
                    diff = np.nonzero(np.any(gpu_s != ref_s, axis=1))[0]
                    q = int(diff[0])
                    raise AssertionError(
                        "%s blk %d seq %d: got %s != ref %s"
                        % (label, b_idx, q, tuple(int(x) for x in gpu_s[q]), ref_seqs[q])
                    )
                total_seqs += len(ref_seqs)
            else:
                assert m_sc == 0
            if tail > 0:
                assert trans_bytes[m_out + nb : m_out + nb + tail] == fr_u8[done + nb : done + b].tobytes()
            done += b
            b_idx += 1

    assert b_idx == nblocks
    return nblocks, total_seqs


def test_parse(lib, ec, fast=False):
    """(cases, not_run_delta)."""
    total_blocks = 0
    total_seqs = 0
    cases = 0

    rng = default_rng(1702)
    synth_cases = [
        ("allzero_u16", [np.zeros(200003, dtype=np.uint16)], pac_ref.PAC_ZSTD_BLOCK),
        ("const_u32", [np.full(100007, 0x12345678, dtype=np.uint32)], pac_ref.PAC_ZSTD_BLOCK),
        ("rand_u8_tail", [rng.integers(0, 64, 90005, dtype=np.uint8) for _ in range(3)], pac_ref.PAC_LZ4_BLOCK),
        ("rand_u64_tail", [rng.integers(0, 200, 15003, dtype=np.uint64) for _ in range(2)], pac_ref.PAC_LZ4_BLOCK),
        ("tiny_tail_only", [rng.integers(0, 255, 5, dtype=np.uint16)], 8192),
    ]
    for label, frs, blk in synth_cases:
        for codec in (pac_ref.PAC_LZ4, pac_ref.PAC_ZSTD):
            for narrow in ((1,) if fast else (0, 1)):
                nb, ns = check_parse_case(lib, ec, label, frs, frs[0].dtype.itemsize, blk, codec, narrow)
                total_blocks += nb
                total_seqs += ns
                cases += 1

    matrix, not_run = load_matrix_cases()
    if fast and matrix:
        matrix = matrix[:2]
    for label, arr in matrix:
        e = arr.dtype.itemsize
        for codec, blk in ((pac_ref.PAC_LZ4, pac_ref.PAC_LZ4_BLOCK), (pac_ref.PAC_ZSTD, pac_ref.PAC_ZSTD_BLOCK)):
            for narrow in ((1,) if fast else (0, 1)):
                nb, ns = check_parse_case(lib, ec, "%s_c%d_n%d" % (label, codec, narrow), [arr], e, blk, codec, narrow)
                total_blocks += nb
                total_seqs += ns
                cases += 1

    assert total_blocks > 0 and total_seqs > 0
    print("Test 2 (GPU sequence lists & block grouping) PASS: %d blocks, %d sequences compared" % (
        total_blocks, total_seqs
    ))
    return cases, not_run


def run_bench(lib, ec, drv):
    ex = os.environ.get("SLABITZ_EXAMPLES", "")
    pac_path = os.environ.get("PAC_LIB", os.path.join(os.path.dirname(ROOT), "pac-zstd", "build", "libpac.so"))
    pac = pac_ref._load_pac(pac_path)
    import h5py
    import hdf5plugin  # noqa: F401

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
    print("\n=== T17 Bench (16 frames, transpose + parse GPU vs pac CPU; ncpu=%d) ===" % ncpu)
    for name, fr, codec, blk in [
        ("silicon_u16_lz4_56k", si, pac_ref.PAC_LZ4, pac_ref.PAC_LZ4_BLOCK),
        ("silicon_u16_zstd_248k", si, pac_ref.PAC_ZSTD, pac_ref.PAC_ZSTD_BLOCK),
        ("ceo2_u32_lz4_56k", ce, pac_ref.PAC_LZ4, pac_ref.PAC_LZ4_BLOCK),
        ("ceo2_u32_zstd_248k", ce, pac_ref.PAC_ZSTD, pac_ref.PAC_ZSTD_BLOCK),
    ]:
        e = fr.dtype.itemsize
        fb = fr.nbytes
        batch = np.ascontiguousarray(np.repeat(fr[None, ...], nframes, axis=0))
        d_src = drv.alloc(batch.nbytes)
        drv.htod(d_src, batch.view(np.uint8).tobytes())

        # Warmup
        for _ in range(2):
            rc = lib.sbz_ectx_transpose_and_parse_device(ec, d_src, nframes, fb, e, blk, codec, 1)
            assert rc == 0
        times = []
        for _ in range(7):
            t0 = perf_counter()
            rc = lib.sbz_ectx_transpose_and_parse_device(ec, d_src, nframes, fb, e, blk, codec, 1)
            t1 = perf_counter()
            assert rc == 0
            times.append(t1 - t0)
        gpu_med = float(np.median(times))
        gpu_gbps = (batch.nbytes / 1e9) / gpu_med

        # CPU pac 1-thread
        enc = pac.pac_create(codec)
        cap = pac.pac_bound(fb, e, blk)
        out = np.empty(cap, dtype=np.uint8)
        pac.pac_compress_chunk(enc, out.ctypes.data, cap, fr.ctypes.data, fb, e, blk)
        t0 = perf_counter()
        for _ in range(nframes):
            pac.pac_compress_chunk(enc, out.ctypes.data, cap, fr.ctypes.data, fb, e, blk)
        cpu1_dt = perf_counter() - t0
        pac.pac_free(enc)
        cpu1_gbps = (batch.nbytes / 1e9) / cpu1_dt

        # CPU pac all-cores (full pac_compress_chunk), one encoder per thread
        import threading
        tls = threading.local()
        created_encs = []
        enc_lock = threading.Lock()

        def _worker(_):
            en = getattr(tls, "enc", None)
            if en is None:
                en = pac.pac_create(codec)
                ob = np.empty(cap, dtype=np.uint8)
                tls.enc = en
                tls.out = ob
                with enc_lock:
                    created_encs.append(en)
            pac.pac_compress_chunk(tls.enc, tls.out.ctypes.data, cap, fr.ctypes.data, fb, e, blk)

        pool = multiprocessing.pool.ThreadPool(ncpu)
        try:
            list(pool.map(_worker, range(ncpu)))
            t0 = perf_counter()
            list(pool.map(_worker, range(nframes)))
            cpun_dt = perf_counter() - t0
        finally:
            pool.close()
            pool.join()
        for en in created_encs:
            pac.pac_free(en)
        cpun_gbps = (batch.nbytes / 1e9) / cpun_dt

        print("%-24s GPU(t+p)=%6.2f ms (%6.2f GB/s) | pac_1T=%6.2f ms (%5.2f GB/s) | pac_%dT=%6.2f ms (%5.2f GB/s)" % (
            name, gpu_med * 1e3, gpu_gbps, cpu1_dt * 1e3, cpu1_gbps, ncpu, cpun_dt * 1e3, cpun_gbps
        ))
        drv.free(d_src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()

    err = ct.create_string_buffer(512)
    lib = load_lib()
    drv = PrimaryCuda()  # first: sbz_ectx_create_cuda uses its context
    ec = lib.sbz_ectx_create_cuda(0, KDIR.encode(), err, len(err))
    if not ec:
        raise SystemExit("sbz_ectx_create_cuda failed: %s" % err.value.decode())

    mod_slow, fn_slow = drv.load_fn(os.path.join(KDIR, "unshuf", "unshuf.cubin"), "main_0")

    try:
        if not a.bench:
            c1 = test_transpose(lib, ec, drv, fn_slow, fast=a.fast)
            c2, not_run = test_parse(lib, ec, fast=a.fast)
            finish(c1 + c2, 0, not_run, "real data missing", unit="cases")
        else:
            run_bench(lib, ec, drv)
    finally:
        drv.cu.cuModuleUnload(mod_slow)
        lib.sbz_ectx_destroy(ec)


if __name__ == "__main__":
    main()
