"""ctypes binding of the slabitz public C API (include/slabitz.h)."""

from __future__ import absolute_import, division, print_function

import ctypes
import os

SBZ_OK = 0
SBZ_ERR_BACKEND = -1
SBZ_ERR_NOMEM = -2
SBZ_ERR_ARGS = -3
SBZ_ERR_KERNEL = -4
SBZ_ERR_CORRUPT = -5
SBZ_ERR_LIMIT = -6
SBZ_ERR_UNSUPPORTED = -7
SBZ_ERR_BUSY = -8
SBZ_ERR_RETRY = -9  # in err arrays only: not decoded yet; wait() decodes it again

SBZ_CODEC_LZ4 = 1
SBZ_CODEC_ZSTD = 2
SBZ_CODEC_BITSHUFFLE = 3


class Chunk(ctypes.Structure):
    """struct sbz_chunk: byte range [offs, offs + size) in a buffer."""

    _fields_ = [("offs", ctypes.c_uint64), ("size", ctypes.c_uint64)]


class Geom(ctypes.Structure):
    """struct sbz_bshuf_geom: uniform bitshuffle geometry."""

    _fields_ = [
        ("elemSize", ctypes.c_uint32),
        ("chunkBytes", ctypes.c_uint64),
        ("blockBytes", ctypes.c_uint32),
    ]


_P = ctypes.c_void_p
_SZ = ctypes.c_size_t
_U32 = ctypes.c_uint32
_U64 = ctypes.c_uint64
_I32 = ctypes.c_int

_LIBS = {}


def find_library(path=None):
    """Return the path to libslabitz.so, or 'libslabitz.so' as fallback."""
    if path is not None:
        return path
    env = os.environ.get("SLABITZ_LIB")
    if env:
        return env
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    pkg_lib = os.path.join(pkg_dir, "libslabitz.so")
    if os.path.isfile(pkg_lib):
        return pkg_lib
    repo_lib = os.path.join(os.path.dirname(pkg_dir), "build", "libslabitz.so")
    if os.path.isfile(repo_lib):
        return repo_lib
    return "libslabitz.so"


def _sig(lib, name, restype, *argtypes):
    f = getattr(lib, name)
    f.argtypes = list(argtypes)
    f.restype = restype
    return f


def load_library(path=None):
    """Load libslabitz.so and bind all symbols from include/slabitz.h."""
    resolved = find_library(path)
    if resolved in _LIBS:
        return _LIBS[resolved]

    lib = ctypes.CDLL(resolved)
    lib.path = resolved

    _sig(lib, "sbz_version", ctypes.c_char_p)
    _sig(lib, "sbz_ctx_create", _P, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, _SZ)
    _sig(lib, "sbz_ctx_destroy", None, _P)
    _sig(lib, "sbz_ctx_error", ctypes.c_char_p, _P)
    _sig(
        lib,
        "sbz_bshuf_output_bytes",
        _I32,
        _P,
        ctypes.POINTER(Chunk),
        _U32,
        ctypes.POINTER(_U64),
    )
    _sig(
        lib,
        "sbz_zstd_frame_sizes",
        _I32,
        _P,
        _SZ,
        ctypes.POINTER(Chunk),
        _U32,
        ctypes.POINTER(_U64),
        ctypes.POINTER(_U32),
        ctypes.POINTER(_U64),
    )
    _sig(
        lib,
        "sbz_bshuf_decode_device",
        _I32,
        _P,
        _I32,
        ctypes.POINTER(Geom),
        _U64,
        ctypes.POINTER(Chunk),
        _U32,
        _U64,
        _U64,
        _U64,
        _U64,
        _P,
    )
    _sig(
        lib,
        "sbz_bshuf_decode",
        _I32,
        _P,
        _I32,
        _U32,
        _P,
        _U64,
        ctypes.POINTER(Chunk),
        _U32,
        _U64,
        _U64,
        _U64,
        _U64,
        _P,
    )
    _sig(
        lib,
        "sbz_zstd_decode",
        _I32,
        _P,
        _P,
        _SZ,
        _U64,
        ctypes.POINTER(Chunk),
        _U32,
        _U64,
        _U64,
        _U64,
        _P,
    )
    _sig(
        lib,
        "sbz_bshuf_encode_bound",
        _U64,
        _U32,
        _U32,
        _U32,
        _U64,
    )
    _sig(
        lib,
        "sbz_bshuf_encode_device",
        _I32,
        _P,
        _I32,
        _U32,
        _U32,
        _U64,
        _U32,
        _U64,
        _U64,
        _U64,
        _U64,
        _P,
    )
    _sig(lib, "sbz_bshuf_decode_zigzag", _I32, _P, _I32, ctypes.POINTER(Geom), _U64,
         ctypes.POINTER(Chunk), _U32, _U64, _U64, _U64, _U64, _U64, _U64, _P)
    _sig(lib, "sbz_bshuf_encode_zigzag", _I32, _P, _I32, _U32, _U32, _U64, _U32, _U64, _U64, _U64,
         _U64, _U64, _U64, _P)
    _sig(lib, "sbz_sparse_encode_device", _I32, _P, _U32, _U32, _U64, _U32, _U64, _U64, _U32, _U64,
         _U64, _U64, _U64, _P)
    _sig(lib, "sbz_sparse_decode_device", _I32, _P, ctypes.POINTER(Geom), _U64, _U64, _P, _U32, _U64,
         _U64, _U64, _U64, _P)
    _sig(lib, "sbz_bshuf_encode_scratch_bytes", _U64, _U32, _U32, _U32, _U64, _I32)
    _sig(lib, "sbz_ctx_wait", _I32, _P)
    _sig(lib, "sbz_ctx_query", _I32, _P)
    _sig(lib, "sbz_ctx_alloc_count", _U64, _P)
    _sig(lib, "sbz_ctx_device", ctypes.c_int, _P)

    _LIBS[resolved] = lib
    return lib
