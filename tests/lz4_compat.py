"""LZ4 block decode (and encode, for tests) on any Python, for slabitz's tests and benches.

    from lz4_compat import lz4_block
    raw = lz4_block.decompress(block, uncompressed_size=n)
    blk = lz4_block.compress(raw, store_size=False)

`lz4_block` is the `lz4.block` module (python-lz4) if installed, else `Backport`: the same
two calls over liblz4 with ctypes, for any Python from 2.7 on. liblz4 is found by
SLABITZ_LIBLZ4 (a path), else next to the Python (sys.prefix/lib), else
ctypes.util.find_library("lz4"). SLABITZ_LZ4_BACKPORT=1 forces the backport. BACKEND says
which one. tests/test_lz4_compat.py checks the backport.
"""
from __future__ import print_function

import ctypes as ct
import ctypes.util
import os
import struct
import sys

__all__ = ["lz4_block", "BACKEND", "Backport", "load_backport"]


def _find_liblz4():
    env = os.environ.get("SLABITZ_LIBLZ4")
    if env:
        return env
    for d in ("lib", "lib64"):
        for name in ("liblz4.so.1", "liblz4.dylib"):
            p = os.path.join(sys.prefix, d, name)
            if os.path.exists(p):
                return p
    return ctypes.util.find_library("lz4") or "liblz4.so.1"


def _as_bytes(data):
    if isinstance(data, bytes):
        return data
    if isinstance(data, memoryview):
        return data.tobytes()
    return bytes(bytearray(data))


class LZ4BlockError(Exception):
    pass


class Backport(object):
    """lz4.block's decompress/compress (raw blocks) over liblz4 at `path`."""
    LZ4BlockError = LZ4BlockError

    def __init__(self, path=None):
        self.path = path or _find_liblz4()
        L = self._lib = ct.CDLL(self.path)
        for name, res, args in (
                ("LZ4_versionNumber", ct.c_int, []),
                ("LZ4_compressBound", ct.c_int, [ct.c_int]),
                ("LZ4_compress_default", ct.c_int, [ct.c_char_p, ct.c_char_p, ct.c_int,
                                                    ct.c_int]),
                ("LZ4_decompress_safe", ct.c_int, [ct.c_char_p, ct.c_char_p, ct.c_int,
                                                   ct.c_int])):
            f = getattr(L, name)
            f.restype, f.argtypes = res, args
        v = L.LZ4_versionNumber()
        self.version = "%d.%d.%d" % (v // 10000, v // 100 % 100, v % 100)

    def decompress(self, source, uncompressed_size=-1):
        """Decode one raw LZ4 block. Without uncompressed_size, the block starts with
        its size as a little-endian uint32 (lz4.block's store_size format)."""
        src = _as_bytes(source)
        if uncompressed_size < 0:
            if len(src) < 4:
                raise LZ4BlockError("Input source data size too small")
            uncompressed_size = struct.unpack_from("<I", src, 0)[0]
            src = src[4:]
        out = ct.create_string_buffer(max(1, uncompressed_size))
        n = self._lib.LZ4_decompress_safe(src, out, len(src), uncompressed_size)
        if n < 0:
            raise LZ4BlockError("Decompression failed: corrupt input or insufficient "
                                "space in destination buffer. Error code: %d" % -n)
        if n != uncompressed_size:
            raise LZ4BlockError("Decompressor wrote %d bytes, but %d bytes expected"
                                % (n, uncompressed_size))
        return out.raw[:n]

    def compress(self, source, store_size=True):
        src = _as_bytes(source)
        cap = self._lib.LZ4_compressBound(len(src))
        out = ct.create_string_buffer(max(1, cap))
        n = self._lib.LZ4_compress_default(src, out, len(src), cap)
        if n <= 0:
            raise LZ4BlockError("Compression failed")
        return (struct.pack("<I", len(src)) if store_size else b"") + out.raw[:n]


def load_backport(path=None):
    return Backport(path)


def _select():
    if os.environ.get("SLABITZ_LZ4_BACKPORT") != "1":
        try:
            import lz4.block as b
            import lz4
            return b, "lz4.block (python-lz4 %s)" % getattr(lz4, "__version__", "?")
        except ImportError:
            pass
    b = Backport()
    return b, "lz4_compat ctypes backport (liblz4 %s, %s)" % (b.version, b.path)


lz4_block, BACKEND = _select()

if __name__ == "__main__":
    print(BACKEND)
