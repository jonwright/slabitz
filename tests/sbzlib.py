"""One copy of the ctypes helpers the tests, bench and tools share (T31 Part C).

This is the ONLY place in tests/, bench/ and tools/ that loads libslabitz.so.  T33
will point the tests at an internal build of the library by changing `lib_path()`
(or the resolved path in `load()`).

Every function the scripts use from the public API (sbz_ctx_*, sbz_bshuf_*,
sbz_zstd_*, sbz_version) and the internal API (sbz_dctx_*, sbz_ectx_*) is
declared once here, with a canonical argtype list.  A script that passes a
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
    """Path to libslabitz.so: the argument, else $SLABITZ_LIB, else ROOT/build.

    The scripts build the library with `make` before loading (a
    `run(["make", "-s", "-C", ROOT])` call), so ROOT/build/libslabitz.so exists
    by the time load() runs.  SLABITZ_LIB overrides it (bench/gate.py uses it to
    measure another commit)."""
    if path is not None:
        return path
    env = os.environ.get("SLABITZ_LIB")
    if env:
        return env
    return os.path.join(ROOT, "build", "libslabitz.so")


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


class Counters(ct.Structure):
    """struct sbz_counters: per-call stage counters, read back after a stage."""
    _fields_ = [(n, _U32) for n in (
        "FseHufW FseLLen FseOffs FseMLen DecompressLiteralsGroups HUF_WgtStreams "
        "Seq_Streams_DecodedItems HUF_Streams_DecodedBytes Seq_Streams HUF_Streams HufLit "
        "RAW_Streams RLE_Streams Blocks_RAW Blocks_RLE Blocks_CMP BlocksBytes_RAW "
        "BlocksBytes_RLE Frames Frames_UncompressedByteSize "
        "Frames_AcceptedUncompressedByteSize Frames_RequestTooLarge").split()]


_LIBS = {}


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
    lib.sbz_version.restype = ct.c_char_p
    lib.sbz_ctx_create.restype = _P
    lib.sbz_ctx_create.argtypes = [_I32, ct.c_char_p, ct.c_char_p, _SZ]
    lib.sbz_ctx_destroy.argtypes = [_P]
    lib.sbz_ctx_error.restype = ct.c_char_p
    lib.sbz_ctx_error.argtypes = [_P]
    lib.sbz_ctx_wait.argtypes = [_P]
    lib.sbz_ctx_query.argtypes = [_P]
    lib.sbz_ctx_alloc_count.restype = _U64
    lib.sbz_ctx_alloc_count.argtypes = [_P]
    lib.sbz_ctx_device.restype = ct.c_int
    lib.sbz_ctx_device.argtypes = [_P]
    lib.sbz_bshuf_output_bytes.argtypes = [ct.c_char_p, ct.POINTER(Chunk), _U32,
                                           ct.POINTER(_U64)]
    lib.sbz_zstd_frame_sizes.argtypes = [
        ct.c_char_p, _SZ, ct.POINTER(Chunk), _U32,
        ct.POINTER(_U64), ct.POINTER(_U32), ct.POINTER(_U64)]
    lib.sbz_bshuf_decode_device.argtypes = [
        _P, _I32, ct.POINTER(Geom), _U64, ct.POINTER(Chunk), _U32,
        _U64, _U64, _U64, _U64, _P]
    lib.sbz_bshuf_decode.argtypes = [
        _P, _I32, _U32, ct.c_char_p, _U64, ct.POINTER(Chunk),
        _U32, _U64, _U64, _U64, _U64, _P]
    lib.sbz_zstd_decode.argtypes = [
        _P, ct.c_char_p, _SZ, _U64, ct.POINTER(Chunk), _U32,
        _U64, _U64, _U64, _P]
    lib.sbz_bshuf_encode_bound.restype = _U64
    lib.sbz_bshuf_encode_bound.argtypes = [_U32, _U32, _U32, _U64]
    lib.sbz_bshuf_encode_device.argtypes = [
        _P, _I32, _U32, _U32, _U64, _U32, _U64, _U64, _U64, _U64, _P]

    # ---- internal decode API (src/sbz_chain.h) ------------------------------
    lib.sbz_dctx_create_cuda.restype = _P
    lib.sbz_dctx_create_cuda.argtypes = [_I32, ct.c_char_p, ct.c_char_p, _SZ]
    lib.sbz_dctx_destroy.argtypes = [_P]
    lib.sbz_dctx_error.restype = ct.c_char_p
    lib.sbz_dctx_error.argtypes = [_P]
    lib.sbz_dctx_parse.argtypes = [_P, ct.c_char_p, _SZ]
    lib.sbz_dctx_decompress.argtypes = [_P, ct.c_char_p, _SZ]
    lib.sbz_dctx_decompress_frames.argtypes = [_P, ct.c_char_p, _SZ,
                                              ct.POINTER(Span), _U32]
    lib.sbz_dctx_bshuf_decompress.argtypes = [_P, ct.c_char_p, _SZ,
                                              ct.POINTER(Span), _U32, _U32]
    lib.sbz_dctx_bslz4_decompress.argtypes = [_P, ct.c_char_p, _SZ,
                                              ct.POINTER(Span), _U32, _U32]
    lib.sbz_dctx_bshuf_decompress_async.argtypes = [_P, ct.c_char_p, _SZ,
                                                    ct.POINTER(Span), _U32, _U32]
    lib.sbz_dctx_bslz4_decompress_async.argtypes = [_P, ct.c_char_p, _SZ,
                                                    ct.POINTER(Span), _U32, _U32]
    lib.sbz_dctx_bslz4_decompress_device.argtypes = [_P, _U64, _SZ,
                                                     ct.POINTER(Span), _U32,
                                                     ct.POINTER(Geom)]
    lib.sbz_dctx_bshuf_decompress_device.argtypes = [_P, _U64, _SZ,
                                                     ct.POINTER(Span), _U32,
                                                     ct.POINTER(Geom)]
    lib.sbz_dctx_wait.argtypes = [_P]
    lib.sbz_dctx_counters.argtypes = [_P, ct.POINTER(Counters)]
    lib.sbz_dctx_lz4_blocks.argtypes = [_P, ct.POINTER(_U32), ct.POINTER(_U32)]
    lib.sbz_dctx_zstd_fused_frames.argtypes = [_P, ct.POINTER(_U32)]
    lib.sbz_dctx_zstd_stats.argtypes = [_P, ct.POINTER(_U32), ct.POINTER(_U32),
                                        ct.POINTER(_U32), ct.POINTER(_U32)]
    lib.sbz_dctx_read_buffer.argtypes = [_P, ct.c_char_p, _P, ct.POINTER(_SZ)]

    # ---- internal encode API (src/sbz_encode.h) -----------------------------
    lib.sbz_ectx_create_cuda.restype = _P
    lib.sbz_ectx_create_cuda.argtypes = [_I32, ct.c_char_p, ct.c_char_p, _SZ]
    lib.sbz_ectx_destroy.argtypes = [_P]
    lib.sbz_ectx_error.restype = ct.c_char_p
    lib.sbz_ectx_error.argtypes = [_P]
    lib.sbz_ectx_transpose_and_parse.argtypes = [_P, _P, _U32, _U64,
                                                 _U32, _U32, _I32, _I32]
    lib.sbz_ectx_transpose_and_parse_device.argtypes = [_P, _U64, _U32, _U64,
                                                        _U32, _U32, _I32, _I32]
    lib.sbz_ectx_read_buffer.argtypes = [_P, ct.c_char_p, _P, ct.POINTER(_SZ)]
    lib.sbz_ectx_block_count.restype = _U32
    lib.sbz_ectx_block_count.argtypes = [_P]
    lib.sbz_ectx_seq_stride.restype = _U32
    lib.sbz_ectx_seq_stride.argtypes = [_P]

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
