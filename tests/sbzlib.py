"""One copy of the ctypes helpers the tests, bench and tools share (T31 Part C).

This is the ONLY place in tests/, bench/ and tools/ that loads the library: the
internal build, build/libslabitz_internal.so, the same sources as libslabitz.so with
the sbz_dctx_* and sbz_ectx_* functions exported as well.  The slabitz package, and so
tests/test_python.py and the examples, loads the release build.

Every function the scripts use from the public API (sbz_ctx_*, sbz_bshuf_*,
sbz_zstd_*, sbz_version) and the internal API (sbz_dctx_*, sbz_ectx_*) is
declared once here, with a canonical argtype list. Data arguments are void
pointers (c_void_p takes bytes, a ctypes buffer or an integer address).  A script that passes a
different argtype for one function (e.g. it passes an integer device address
where others pass bytes, or a differently-named but same-layout span struct)
overrides that one function on the lib object right after load(), with a comment
saying why.

The span structs that the C API uses are all `struct sbz_chunk` (two uint64:
offs, size); `sbz_frame_span` is a typedef of it.  The copies in the scripts had
identical fields, so they are one struct here: `Span`, and `FrameSpan`/`Chunk`
are the same type (see the `FrameSpan = Span` and `Chunk = Span` aliases below,
kept as separate names so the scripts read naturally).  `Geom` and `Counters`
have their own layouts and are their own structs.

Runs unchanged on Python 2.7 and 3 (ASCII only).
"""

from __future__ import absolute_import, division, print_function

import ctypes as ct
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_P = ct.c_void_p
_SZ = ct.c_size_t
_U32 = ct.c_uint32
_U64 = ct.c_uint64
_I32 = ct.c_int


def lib_path(path=None):
    """Path to the library: the argument, else $SLABITZ_LIB, else the internal build.

    The scripts build the library with `make` before loading (a
    `run(["make", "-s", "-C", ROOT])` call), so ROOT/build/libslabitz_internal.so
    exists by the time load() runs.  SLABITZ_LIB overrides it (bench/gate.py uses it to
    measure another commit)."""
    if path is not None:
        return path
    env = os.environ.get("SLABITZ_LIB")
    if env:
        return env
    return os.path.join(ROOT, "build", "libslabitz_internal.so")


def kernel_dir():
    """Directory holding the precompiled kernels (the cubin cache).

    $SLABITZ_KERNEL_DIR wins, else ROOT/build (the default the scripts use; a
    per-arch set is given by path, e.g. build/sm_35)."""
    env = os.environ.get("SLABITZ_KERNEL_DIR")
    if env:
        return env
    return os.path.join(ROOT, "build")


class Span(ct.Structure):
    """struct sbz_chunk / sbz_frame_span: byte range [offs, offs + size)."""
    _fields_ = [("offs", _U64), ("size", _U64)]


# The C API typedefs sbz_frame_span to sbz_chunk and uses the same struct for
# every span list (frames, chunks); the test copies were identical, so they are
# one definition.  The names are kept so the scripts read naturally.
FrameSpan = Span
Chunk = Span


class Geom(ct.Structure):
    """struct sbz_bshuf_geom: uniform bitshuffle geometry."""
    _fields_ = [
        ("elemSize", _U32),
        ("chunkBytes", _U64),
        ("blockBytes", _U32),
    ]


ENC_WIDE = 1  # SBZ_ENC_WIDE (src/sbz_encode.h)


class Counters(ct.Structure):
    """struct sbz_counters: per-call stage counters, read back after a stage."""
    _fields_ = [(n, _U32) for n in (
        "FseHufW FseLLen FseOffs FseMLen DecompressLiteralsGroups HUF_WgtStreams "
        "Seq_Streams_DecodedItems HUF_Streams_DecodedBytes Seq_Streams HUF_Streams HufLit "
        "RAW_Streams RLE_Streams Blocks_RAW Blocks_RLE Blocks_CMP BlocksBytes_RAW "
        "BlocksBytes_RLE Frames Frames_UncompressedByteSize "
        "Frames_AcceptedUncompressedByteSize Frames_RequestTooLarge").split()]


_LIBS = {}


class _Absent(object):
    """Takes the declarations of a function this build of the library lacks."""


def _fn(lib, name):
    """lib.<name>, or a placeholder when the library has no such symbol: bench/gate.py
    and bench/slurm/t04_runs.sbatch load older commits' libraries (SLABITZ_LIB), which
    lack later functions. Calling a missing function still fails (AttributeError)."""
    try:
        return getattr(lib, name)
    except AttributeError:
        return _Absent()


def load(path=None):
    """Load libslabitz.so and declare every sbz_* function the scripts use.

    Returns a cached ctypes.CDLL per resolved path (the first load declares the
    argtypes; a later load of the same path returns the same object).  A script
    that needs a one-off different argtype overrides it on the returned object
    right after load()."""
    resolved = lib_path(path)
    if resolved in _LIBS:
        return _LIBS[resolved]

    lib = ct.CDLL(resolved)

    # ---- public API (include/slabitz.h) -------------------------------------
    _fn(lib, "sbz_version").restype = ct.c_char_p
    _fn(lib, "sbz_ctx_create").restype = _P
    _fn(lib, "sbz_ctx_create").argtypes = [_I32, ct.c_char_p, ct.c_char_p, _SZ]
    _fn(lib, "sbz_ctx_destroy").argtypes = [_P]
    _fn(lib, "sbz_ctx_error").restype = ct.c_char_p
    _fn(lib, "sbz_ctx_error").argtypes = [_P]
    _fn(lib, "sbz_ctx_wait").argtypes = [_P]
    _fn(lib, "sbz_ctx_query").argtypes = [_P]
    _fn(lib, "sbz_ctx_alloc_count").restype = _U64
    _fn(lib, "sbz_ctx_alloc_count").argtypes = [_P]
    _fn(lib, "sbz_ctx_device").restype = ct.c_int
    _fn(lib, "sbz_ctx_device").argtypes = [_P]
    _fn(lib, "sbz_bshuf_output_bytes").argtypes = [_P, ct.POINTER(Chunk), _U32,
                                           ct.POINTER(_U64)]
    _fn(lib, "sbz_zstd_frame_sizes").argtypes = [
        _P, _SZ, ct.POINTER(Chunk), _U32,
        ct.POINTER(_U64), ct.POINTER(_U32), ct.POINTER(_U64)]
    _fn(lib, "sbz_bshuf_decode_device").argtypes = [
        _P, _I32, ct.POINTER(Geom), _U64, ct.POINTER(Chunk), _U32,
        _U64, _U64, _U64, _U64, _P]
    _fn(lib, "sbz_bshuf_decode").argtypes = [
        _P, _I32, _U32, _P, _U64, ct.POINTER(Chunk),
        _U32, _U64, _U64, _U64, _U64, _P]
    _fn(lib, "sbz_zstd_decode").argtypes = [
        _P, _P, _SZ, _U64, ct.POINTER(Chunk), _U32,
        _U64, _U64, _U64, _P]
    _fn(lib, "sbz_bshuf_encode_bound").restype = _U64
    _fn(lib, "sbz_bshuf_encode_bound").argtypes = [_U32, _U32, _U32, _U64]
    _fn(lib, "sbz_bshuf_encode_device").argtypes = [
        _P, _I32, _U32, _U32, _U64, _U32, _U64, _U64, _U64, _U64, _P]
    _fn(lib, "sbz_bshuf_encode_zigzag").argtypes = [
        _P, _I32, _U32, _U32, _U64, _U32, _U64, _U64, _U64, _U64, _U64, _U64, _P]
    _fn(lib, "sbz_bshuf_decode_zigzag").argtypes = [
        _P, _I32, ct.POINTER(Geom), _U64, ct.POINTER(Chunk), _U32, _U64, _U64,
        _U64, _U64, _U64, _U64, _P]
    _fn(lib, "sbz_sparse_encode_device").argtypes = [
        _P, _U32, _U32, _U64, _U32, _U64, _U64, _U32, _U64, _U64, _U64, _U64, _P]
    _fn(lib, "sbz_sparse_decode_device").argtypes = [
        _P, ct.POINTER(Geom), _U64, _U64, _P, _U32, _U64, _U64, _U64, _U64, _P]
    _fn(lib, "sbz_bshuf_encode_scratch_bytes").restype = _U64
    _fn(lib, "sbz_bshuf_encode_scratch_bytes").argtypes = [_U32, _U32, _U32, _U64, _I32]

    # ---- internal decode API (src/sbz_chain.h) ------------------------------
    _fn(lib, "sbz_dctx_create_cuda").restype = _P
    _fn(lib, "sbz_dctx_create_cuda").argtypes = [_I32, ct.c_char_p, ct.c_char_p, _SZ]
    _fn(lib, "sbz_dctx_destroy").argtypes = [_P]
    _fn(lib, "sbz_dctx_error").restype = ct.c_char_p
    _fn(lib, "sbz_dctx_error").argtypes = [_P]
    _fn(lib, "sbz_dctx_parse").argtypes = [_P, _P, _SZ]
    _fn(lib, "sbz_dctx_decompress").argtypes = [_P, _P, _SZ]
    _fn(lib, "sbz_dctx_decompress_frames").argtypes = [_P, _P, _SZ,
                                              ct.POINTER(Span), _U32]
    _fn(lib, "sbz_dctx_bshuf_decompress").argtypes = [_P, _P, _SZ,
                                              ct.POINTER(Span), _U32, _U32]
    _fn(lib, "sbz_dctx_bslz4_decompress").argtypes = [_P, _P, _SZ,
                                              ct.POINTER(Span), _U32, _U32]
    _fn(lib, "sbz_dctx_bshuf_decompress_async").argtypes = [_P, _P, _SZ,
                                                    ct.POINTER(Span), _U32, _U32]
    _fn(lib, "sbz_dctx_bslz4_decompress_async").argtypes = [_P, _P, _SZ,
                                                    ct.POINTER(Span), _U32, _U32]
    _fn(lib, "sbz_dctx_bslz4_decompress_device").argtypes = [_P, _U64, _SZ,
                                                     ct.POINTER(Span), _U32,
                                                     ct.POINTER(Geom)]
    _fn(lib, "sbz_dctx_bshuf_decompress_device").argtypes = [_P, _U64, _SZ,
                                                     ct.POINTER(Span), _U32,
                                                     ct.POINTER(Geom)]
    _fn(lib, "sbz_dctx_wait").argtypes = [_P]
    _fn(lib, "sbz_dctx_counters").argtypes = [_P, ct.POINTER(Counters)]
    _fn(lib, "sbz_dctx_lz4_blocks").argtypes = [_P, ct.POINTER(_U32), ct.POINTER(_U32)]
    _fn(lib, "sbz_dctx_zstd_fused_frames").argtypes = [_P, ct.POINTER(_U32)]
    _fn(lib, "sbz_dctx_zstd_stats").argtypes = [_P, ct.POINTER(_U32), ct.POINTER(_U32),
                                        ct.POINTER(_U32), ct.POINTER(_U32)]
    _fn(lib, "sbz_dctx_read_buffer").argtypes = [_P, ct.c_char_p, _P, ct.POINTER(_SZ)]

    # ---- internal encode API (src/sbz_encode.h) -----------------------------
    _fn(lib, "sbz_ectx_create_cuda").restype = _P
    _fn(lib, "sbz_ectx_create_cuda").argtypes = [_I32, ct.c_char_p, ct.c_char_p, _SZ]
    _fn(lib, "sbz_ectx_destroy").argtypes = [_P]
    _fn(lib, "sbz_ectx_error").restype = ct.c_char_p
    _fn(lib, "sbz_ectx_error").argtypes = [_P]
    _fn(lib, "sbz_ectx_transpose_and_parse").argtypes = [_P, _P, _U32, _U64,
                                                 _U32, _U32, _I32, _I32]
    _fn(lib, "sbz_ectx_transpose_and_parse_device").argtypes = [_P, _U64, _U32, _U64,
                                                        _U32, _U32, _I32, _I32]
    _fn(lib, "sbz_ectx_encode_device_async").argtypes = [
        _P, _I32, _U32, _U32, _U64, _U32, _U64, _U64, _U64, _U64, _P, _U32, _P]
    _fn(lib, "sbz_ectx_wait_encode").argtypes = [_P]
    _fn(lib, "sbz_ectx_read_buffer").argtypes = [_P, ct.c_char_p, _P, ct.POINTER(_SZ)]
    _fn(lib, "sbz_ectx_block_count").restype = _U32
    _fn(lib, "sbz_ectx_block_count").argtypes = [_P]
    _fn(lib, "sbz_ectx_seq_stride").restype = _U32
    _fn(lib, "sbz_ectx_seq_stride").argtypes = [_P]

    _LIBS[resolved] = lib
    return lib


def read_buf(lib, dc, name, n_want=None):
    """Copy a named decode buffer back to the host (sbz_dctx_read_buffer).

    `n_want` (used by run_synth_decode.py) truncates the returned bytes to that
    many, so the tail comparison checks only the bytes the reference produced."""
    n = ct.c_size_t(0)
    assert lib.sbz_dctx_read_buffer(dc, name.encode(), None, ct.byref(n)) == 0
    b = ct.create_string_buffer(max(n.value, 1))
    assert lib.sbz_dctx_read_buffer(dc, name.encode(), b, ct.byref(n)) == 0, \
        lib.sbz_dctx_error(dc)
    if n_want is None:
        return b.raw[:n.value]
    return b.raw[:min(n.value, n_want)]


def make_dctx(lib, kdir=None, exc=None, errmsg=None):
    """Create a decode context on device 0 (sbz_dctx_create_cuda).

    `kdir` defaults to kernel_dir(); `exc` is the exception (class) raised on
    failure (default RuntimeError); `errmsg`, when given, overrides the message
    (run_synth_decode/run_pac_fixtures use their own wording)."""
    if exc is None:
        exc = RuntimeError
    err = ct.create_string_buffer(512)
    kd = kernel_dir() if kdir is None else kdir
    dc = lib.sbz_dctx_create_cuda(0, kd.encode(), err, len(err))
    if not dc:
        if errmsg is None:
            errmsg = "sbz_dctx_create_cuda: %s" % err.value.decode()
        raise exc(errmsg)
    return dc


def upload(cu, dst, src, nbytes):
    """cuMemcpyHtoD, landed: returns the CUresult. From pageable memory the copy may
    return with its last piece still on the way, and work on another stream does not wait
    for it: a decode queued right behind it read old bytes (the last chunks failed)."""
    rc = cu.cuMemcpyHtoD_v2(dst, src, nbytes)
    return rc or cu.cuStreamSynchronize(None)


def cuda_driver():
    """libcuda (ctypes) with device 0's primary context current (driver 340: a context
    of its own) and the argtypes the tests use declared. For tests that hand the
    library raw device pointers and streams (run_api, run_bshuf_device,
    run_bslz4_device); the slabitz package's pool would change their allocation
    counts."""
    cu = ct.CDLL(os.environ.get("CUDA_DRIVER", "libcuda.so.1"))
    assert cu.cuInit(0) == 0, "cuInit failed"
    dev = ct.c_int()
    assert cu.cuDeviceGet(ct.byref(dev), 0) == 0, "cuDeviceGet failed"
    ctx = ct.c_void_p()
    if hasattr(cu, "cuDevicePrimaryCtxRetain"):
        rc = cu.cuDevicePrimaryCtxRetain(ct.byref(ctx), dev)
    else:  # driver 340 (CUDA 6.5)
        rc = cu.cuCtxCreate_v2(ct.byref(ctx), 0, dev)
    assert rc == 0 and cu.cuCtxSetCurrent(ctx) == 0, "device 0 context: CUresult %d" % rc
    cu.cuMemAlloc_v2.argtypes = [ct.POINTER(_U64), _SZ]
    cu.cuMemFree_v2.argtypes = [_U64]
    cu.cuMemcpyHtoD_v2.argtypes = [_U64, _P, _SZ]
    cu.cuMemcpyHtoDAsync_v2.argtypes = [_U64, _P, _SZ, _P]
    cu.cuMemcpyDtoH_v2.argtypes = [_P, _U64, _SZ]
    cu.cuMemsetD8_v2.argtypes = [_U64, ct.c_ubyte, _SZ]
    cu.cuMemHostAlloc.argtypes = [ct.POINTER(_P), _SZ, ct.c_uint]
    cu.cuMemFreeHost.argtypes = [_P]
    cu.cuStreamCreate.argtypes = [ct.POINTER(_P), ct.c_uint]
    cu.cuStreamDestroy_v2.argtypes = [_P]
    cu.cuStreamSynchronize.argtypes = [_P]
    cu.cuStreamWaitEvent.argtypes = [_P, _P, ct.c_uint]
    cu.cuEventCreate.argtypes = [ct.POINTER(_P), ct.c_uint]
    cu.cuEventDestroy_v2.argtypes = [_P]
    cu.cuEventRecord.argtypes = [_P, _P]
    cu.cuEventSynchronize.argtypes = [_P]
    cu.cuEventElapsedTime.argtypes = [ct.POINTER(ct.c_float), _P, _P]
    return cu


class PrimaryCuda(object):
    """Device 0's context through libcuda (ctypes) for the encode tests: the current
    context if there is one, else device 0's primary context (driver 340: one of its
    own) made current before sbz_*_create, which then uses it, so the test's buffers
    and the library's share a context. Also loads and launches a cubin directly."""

    def __init__(self):
        cu = ct.CDLL(os.environ.get("CUDA_DRIVER", "libcuda.so.1"))
        self.cu = cu
        cu.cuCtxGetCurrent.argtypes = [ct.POINTER(_P)]
        cu.cuCtxSetCurrent.argtypes = [_P]
        self._pctx = ct.c_void_p()
        assert cu.cuInit(0) == 0, "cuInit failed"
        rc = cu.cuCtxGetCurrent(ct.byref(self._pctx))
        assert rc == 0, "cuCtxGetCurrent failed: %d" % rc
        if not self._pctx.value:
            d = ct.c_int()
            assert cu.cuDeviceGet(ct.byref(d), 0) == 0, "cuDeviceGet failed"
            retain = getattr(cu, "cuDevicePrimaryCtxRetain", None)
            if retain is not None:
                retain.argtypes = [ct.POINTER(_P), ct.c_int]
                rc = retain(ct.byref(self._pctx), d)
            else:
                cu.cuCtxCreate_v2.argtypes = [ct.POINTER(_P), ct.c_uint, ct.c_int]
                rc = cu.cuCtxCreate_v2(ct.byref(self._pctx), 0, d)
            assert rc == 0 and self._pctx.value, "device 0 context: CUresult %d" % rc
            cu.cuCtxSetCurrent(self._pctx)
        self.mem_alloc = cu.cuMemAlloc_v2
        self.mem_alloc.argtypes = [ct.POINTER(_U64), _SZ]
        self.mem_free = cu.cuMemFree_v2
        self.mem_free.argtypes = [_U64]
        self.htod_fn = cu.cuMemcpyHtoD_v2
        self.htod_fn.argtypes = [_U64, _P, _SZ]
        self.dtoh_fn = cu.cuMemcpyDtoH_v2
        self.dtoh_fn.argtypes = [_P, _U64, _SZ]
        cu.cuModuleLoadData.argtypes = [ct.POINTER(_P), _P]
        cu.cuModuleUnload.argtypes = [_P]
        cu.cuModuleGetFunction.argtypes = [ct.POINTER(_P), _P, ct.c_char_p]
        cu.cuLaunchKernel.argtypes = [
            _P, ct.c_uint, ct.c_uint, ct.c_uint, ct.c_uint, ct.c_uint, ct.c_uint,
            ct.c_uint, _P, ct.POINTER(_P), ct.POINTER(_P)]
        cu.cuCtxSynchronize.argtypes = []

    def alloc(self, nbytes):
        self.cu.cuCtxSetCurrent(self._pctx)
        p = _U64(0)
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
        return ct.string_at(buf, nbytes)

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
            fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, None, ptrs, None)
        assert rc == 0, "cuLaunchKernel failed: %d" % rc

    def synchronize(self):
        rc = self.cu.cuCtxSynchronize()
        assert rc == 0, "cuCtxSynchronize failed: %d" % rc
