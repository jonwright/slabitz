"""The `compression.zstd` API (Python 3.14, PEP 784) on any Python, for slabitz's tests,
benches and tools.

    from zstd_compat import zstd
    comp = zstd.compress(data, 5)
    comp = zstd.compress(data, options={zstd.CompressionParameter.compression_level: 5,
                                        zstd.CompressionParameter.content_size_flag: 0})
    data = zstd.decompress(comp)          # every frame, skippable frames skipped

`zstd` is, in this order:
  1. the standard library's `compression.zstd` (Python 3.14+);
  2. `backports.zstd` (the same API for Python 3.9-3.13, from PyPI) if installed;
  3. `Backport`, below: the subset slabitz uses, over libzstd with ctypes, for any Python
     from 2.7 on. libzstd is found by SLABITZ_LIBZSTD (a path), else next to the Python
     (sys.prefix/lib, e.g. a conda env), else ctypes.util.find_library("zstd").
SLABITZ_ZSTD_BACKPORT=1 forces 3 (to test it where 1 exists). BACKEND says which one.

The backport has: compress, decompress, ZstdCompressor (compress/flush, CONTINUE /
FLUSH_BLOCK / FLUSH_FRAME), get_frame_info, get_frame_size, CompressionParameter,
DecompressionParameter, ZstdError, zstd_version, zstd_version_info,
COMPRESSION_LEVEL_DEFAULT. No dictionaries, ZstdDecompressor or ZstdFile. Needs libzstd
1.4.0 or newer (ZSTD_compress2). tests/test_zstd_compat.py checks it against 1 or 2.
"""
from __future__ import print_function

import collections
import ctypes as ct
import ctypes.util
import numbers
import os
import sys

__all__ = ["zstd", "BACKEND", "Backport", "load_backport"]


class _CParam(int):
    """A CompressionParameter value (an int, as the IntEnum members of compression.zstd)."""


class _DParam(int):
    """A DecompressionParameter value."""


class _Namespace(object):
    """Integer constants with names, as the IntEnums of compression.zstd."""

    def __init__(self, kind, **kw):
        for k, v in kw.items():
            setattr(self, k, kind(v))


class ZstdError(Exception):
    pass


_FrameInfo = collections.namedtuple("FrameInfo", "decompressed_size dictionary_id")


class _InBuffer(ct.Structure):
    _fields_ = [("src", ct.c_void_p), ("size", ct.c_size_t), ("pos", ct.c_size_t)]


class _OutBuffer(ct.Structure):
    _fields_ = [("dst", ct.c_void_p), ("size", ct.c_size_t), ("pos", ct.c_size_t)]


def _find_libzstd():
    env = os.environ.get("SLABITZ_LIBZSTD")
    if env:
        return env
    for d in ("lib", "lib64"):
        for name in ("libzstd.so.1", "libzstd.dylib"):
            p = os.path.join(sys.prefix, d, name)
            if os.path.exists(p):
                return p
    return ctypes.util.find_library("zstd") or "libzstd.so.1"


def _as_bytes(data):
    if isinstance(data, bytes):
        return data
    if isinstance(data, memoryview):
        return data.tobytes()
    return bytes(bytearray(data))


class Backport(object):
    """compression.zstd's API (the subset above) over the libzstd at `path`."""

    COMPRESSION_LEVEL_DEFAULT = 3
    ZstdError = ZstdError
    FrameInfo = _FrameInfo
    CompressionParameter = _Namespace(
        _CParam, compression_level=100, window_log=101, hash_log=102, chain_log=103,
        search_log=104, min_match=105, target_length=106, strategy=107,
        enable_long_distance_matching=160, ldm_hash_log=161, ldm_min_match=162,
        ldm_bucket_size_log=163, ldm_hash_rate_log=164, content_size_flag=200,
        checksum_flag=201, dict_id_flag=202, nb_workers=400, job_size=401,
        overlap_log=402)
    DecompressionParameter = _Namespace(_DParam, window_log_max=100)

    def __init__(self, path=None):
        self.path = path or _find_libzstd()
        L = self._lib = ct.CDLL(self.path)   # CDLL: the GIL is released during calls
        L.ZSTD_versionNumber.restype, L.ZSTD_versionNumber.argtypes = ct.c_uint, []
        v = L.ZSTD_versionNumber()
        self.zstd_version_info = (v // 10000, v // 100 % 100, v % 100)
        self.zstd_version = "%d.%d.%d" % self.zstd_version_info
        if self.zstd_version_info < (1, 4, 0):
            raise ImportError("zstd_compat: %s is libzstd %s, need 1.4.0 or newer "
                              "(set SLABITZ_LIBZSTD to a newer libzstd.so)"
                              % (self.path, self.zstd_version))
        sz, vp = ct.c_size_t, ct.c_void_p
        for name, res, args in (
                ("ZSTD_isError", ct.c_uint, [sz]),
                ("ZSTD_getErrorName", ct.c_char_p, [sz]),
                ("ZSTD_compressBound", sz, [sz]),
                ("ZSTD_minCLevel", ct.c_int, []),
                ("ZSTD_maxCLevel", ct.c_int, []),
                ("ZSTD_createCCtx", vp, []),
                ("ZSTD_freeCCtx", sz, [vp]),
                ("ZSTD_CCtx_setParameter", sz, [vp, ct.c_int, ct.c_int]),
                ("ZSTD_compress2", sz, [vp, vp, sz, ct.c_char_p, sz]),
                ("ZSTD_compressStream2", sz, [vp, ct.POINTER(_OutBuffer),
                                              ct.POINTER(_InBuffer), ct.c_int]),
                ("ZSTD_CStreamOutSize", sz, []),
                ("ZSTD_createDCtx", vp, []),
                ("ZSTD_freeDCtx", sz, [vp]),
                ("ZSTD_DCtx_setParameter", sz, [vp, ct.c_int, ct.c_int]),
                ("ZSTD_decompressStream", sz, [vp, ct.POINTER(_OutBuffer),
                                               ct.POINTER(_InBuffer)]),
                ("ZSTD_DStreamOutSize", sz, []),
                ("ZSTD_getFrameContentSize", ct.c_ulonglong, [ct.c_char_p, sz]),
                ("ZSTD_findFrameCompressedSize", sz, [ct.c_char_p, sz]),
                ("ZSTD_getDictID_fromFrame", ct.c_uint, [ct.c_char_p, sz])):
            f = getattr(L, name)
            f.restype, f.argtypes = res, args
        backport = self

        class ZstdCompressor(object):
            """Streaming compressor: compress() then flush(); with no pledged size the
            frame carries no Frame_Content_Size (as compression.zstd)."""
            CONTINUE, FLUSH_BLOCK, FLUSH_FRAME = 0, 1, 2

            def __init__(self, level=None, options=None, zstd_dict=None):
                if zstd_dict is not None:
                    raise TypeError("zstd_compat backport: no dictionaries")
                self._cctx = backport._cctx(level, options)
                self.last_mode = self.FLUSH_FRAME

            def compress(self, data, mode=0):
                if mode not in (0, 1, 2):
                    raise ValueError("mode argument wrong value, it should be one of "
                                     "ZstdCompressor.CONTINUE, ZstdCompressor.FLUSH_BLOCK, "
                                     "ZstdCompressor.FLUSH_FRAME.")
                out = backport._stream(self._cctx, _as_bytes(data), mode)
                self.last_mode = mode
                return out

            def flush(self, mode=2):
                if mode not in (1, 2):
                    raise ValueError("mode argument wrong value, it should be "
                                     "ZstdCompressor.FLUSH_FRAME or ZstdCompressor.FLUSH_BLOCK.")
                return self.compress(b"", mode)

            def __del__(self):
                if getattr(self, "_cctx", None):
                    backport._lib.ZSTD_freeCCtx(self._cctx)
                    self._cctx = None

        self.ZstdCompressor = ZstdCompressor

    # -- helpers --------------------------------------------------------------------
    def _check(self, rc, what):
        if self._lib.ZSTD_isError(rc):
            raise ZstdError("%s: %s" % (what, self._lib.ZSTD_getErrorName(rc).decode()))
        return rc

    def _cctx(self, level, options):
        # as strict as compression.zstd: callers that pass here must pass there too
        if level is not None and options is not None:
            raise TypeError("Only one of level or options should be used.")
        if level is not None:
            if not isinstance(level, numbers.Integral):
                raise TypeError("invalid type for level, expected int")
            lo, hi = self._lib.ZSTD_minCLevel(), self._lib.ZSTD_maxCLevel()
            if not lo <= level <= hi:
                raise ValueError("illegal compression level %d; the valid range is [%d, %d]"
                                 % (level, lo, hi))
        for k in (options or {}):
            if isinstance(k, _DParam):
                raise TypeError("compression options dictionary key must not be a "
                                "DecompressionParameter attribute")
        cctx = self._lib.ZSTD_createCCtx()
        if not cctx:
            raise MemoryError("ZSTD_createCCtx")
        try:
            if level is not None:
                self._set(self._lib.ZSTD_CCtx_setParameter, cctx, 100, level, "compression")
            for k, v in (options or {}).items():
                self._set(self._lib.ZSTD_CCtx_setParameter, cctx, k, v, "compression")
        except Exception:
            self._lib.ZSTD_freeCCtx(cctx)
            raise
        return cctx

    def _set(self, fn, ctx, key, value, kind):
        """One parameter; a key or value libzstd refuses is a ValueError (as the stdlib)."""
        rc = fn(ctx, int(key), int(value))
        if self._lib.ZSTD_isError(rc):
            raise ValueError("%s parameter %r received an illegal value %r (%s)"
                             % (kind, int(key), value,
                                self._lib.ZSTD_getErrorName(rc).decode()))

    def _stream(self, cctx, src, mode):
        L = self._lib
        inb = _InBuffer(ct.cast(ct.c_char_p(src), ct.c_void_p), len(src), 0)
        cap = L.ZSTD_CStreamOutSize()
        buf = ct.create_string_buffer(cap)
        out = []
        while True:
            outb = _OutBuffer(ct.cast(buf, ct.c_void_p), cap, 0)
            rem = self._check(L.ZSTD_compressStream2(cctx, ct.byref(outb), ct.byref(inb),
                                                     mode), "compress")
            out.append(buf.raw[:outb.pos])
            if mode == 0:
                if inb.pos == inb.size:
                    break
            elif rem == 0:
                break
        return b"".join(out)

    # -- the API ----------------------------------------------------------------------
    def compress(self, data, level=None, options=None, zstd_dict=None):
        """One frame; the content size is written (content_size_flag defaults to 1)."""
        if zstd_dict is not None:
            raise TypeError("zstd_compat backport: no dictionaries")
        src = _as_bytes(data)
        L = self._lib
        cctx = self._cctx(level, options)
        try:
            cap = L.ZSTD_compressBound(len(src))
            buf = ct.create_string_buffer(cap)
            n = self._check(L.ZSTD_compress2(cctx, buf, cap, src, len(src)), "compress")
            return buf.raw[:n]
        finally:
            L.ZSTD_freeCCtx(cctx)

    def decompress(self, data, zstd_dict=None, options=None):
        """Every frame of `data` (skippable frames give nothing). Raises ZstdError on
        corrupt or truncated input."""
        if zstd_dict is not None:
            raise TypeError("zstd_compat backport: no dictionaries")
        src = _as_bytes(data)
        L = self._lib
        dctx = L.ZSTD_createDCtx()
        if not dctx:
            raise MemoryError("ZSTD_createDCtx")
        try:
            for k, v in (options or {}).items():
                if isinstance(k, _CParam):
                    raise TypeError("decompression options dictionary key must not be a "
                                    "CompressionParameter attribute")
                self._set(L.ZSTD_DCtx_setParameter, dctx, k, v, "decompression")
            inb = _InBuffer(ct.cast(ct.c_char_p(src), ct.c_void_p), len(src), 0)
            cap = max(L.ZSTD_DStreamOutSize(), 1 << 20)
            buf = ct.create_string_buffer(cap)
            out = []
            while True:
                outb = _OutBuffer(ct.cast(buf, ct.c_void_p), cap, 0)
                rem = self._check(L.ZSTD_decompressStream(dctx, ct.byref(outb),
                                                          ct.byref(inb)), "decompress")
                out.append(buf.raw[:outb.pos])
                if inb.pos < inb.size:
                    continue
                if rem == 0:
                    break   # all input read, the last frame decoded and flushed
                if outb.pos < cap:
                    # all input read, output not full, frame unfinished. (Never call
                    # again after rem == 0: with no input left, libzstd then asks for
                    # the next frame's header, which is not an error.)
                    raise ZstdError("Compressed data ended before the end-of-stream "
                                    "marker was reached")
            return b"".join(out)
        finally:
            L.ZSTD_freeDCtx(dctx)

    def get_frame_size(self, frame_buffer):
        """Compressed size of the first frame (skippable frames included)."""
        src = _as_bytes(frame_buffer)
        return self._check(self._lib.ZSTD_findFrameCompressedSize(src, len(src)),
                           "get_frame_size")

    def get_frame_info(self, frame_buffer):
        """FrameInfo(decompressed_size or None if not written, dictionary_id)."""
        src = _as_bytes(frame_buffer)
        n = self._lib.ZSTD_getFrameContentSize(src, len(src))
        if n == (1 << 64) - 2:
            raise ZstdError("get_frame_info: not a valid zstd frame header")
        return _FrameInfo(None if n == (1 << 64) - 1 else n,
                          self._lib.ZSTD_getDictID_fromFrame(src, len(src)))


def load_backport(path=None):
    """The ctypes backport over libzstd at `path` (default: see the module doc)."""
    return Backport(path)


def _select():
    if os.environ.get("SLABITZ_ZSTD_BACKPORT") != "1":
        try:
            from compression import zstd as z
            return z, "compression.zstd (libzstd %s)" % z.zstd_version
        except ImportError:
            pass
        try:
            from backports import zstd as z
            return z, "backports.zstd (libzstd %s)" % z.zstd_version
        except ImportError:
            pass
    b = Backport()
    return b, "zstd_compat ctypes backport (libzstd %s, %s)" % (b.zstd_version, b.path)


zstd, BACKEND = _select()

if __name__ == "__main__":
    print(BACKEND)
