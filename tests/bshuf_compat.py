"""The calls the tests make on the `bitshuffle` package, on any Python (T29b).

    from bshuf_compat import bitshuffle
    t = bitshuffle.bitshuffle(a, block_size)      # same dtype and shape as a
    a = bitshuffle.bitunshuffle(t, block_size)
    c = bitshuffle.compress_lz4(a, block_size)    # uint8: per block a big-endian uint32
                                                  # size and an LZ4 block; then the raw tail

`bitshuffle` is the package where it imports, else `Backport`: numpy over
tools/synth/metrics.py's bit helpers, and liblz4 through tests/lz4_compat.py. The package
has no Python 2 build. Block sizes are in elements: 0 is the package's default
(8192 bytes / element size, rounded down to a multiple of 8, at least 128); any other
size must be a multiple of 8 (RuntimeError, as the package's error -81). Each full block is
transposed; the last partial block is transposed over its largest multiple of 8 elements,
and the remaining elements (fewer than 8) are copied unchanged.
SLABITZ_BSHUF_BACKPORT=1 forces the backport. tests/test_py23_compat.py checks it against
the package under Python 3. BACKEND says which one is in use.
"""
from __future__ import print_function, division

import os
import struct
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tools.synth import metrics  # noqa: E402  (after the sys.path line)

__all__ = ["bitshuffle", "BACKEND", "Backport", "default_block_size"]

TARGET_BLOCK_BYTES = 8192    # BSHUF_TARGET_BLOCK_SIZE_B
BLOCKED_MULT = 8             # BSHUF_BLOCKED_MULT
MIN_RECOMMEND_BLOCK = 128    # BSHUF_MIN_RECOMMEND_BLOCK


def default_block_size(elem_size):
    """bshuf_default_block_size: the block size (elements) used for block_size=0."""
    b = TARGET_BLOCK_BYTES // elem_size
    b = (b // BLOCKED_MULT) * BLOCKED_MULT
    return max(b, MIN_RECOMMEND_BLOCK)


def _block_size(block_size, elem_size):
    if block_size == 0:
        return default_block_size(elem_size)
    if block_size < 0 or block_size % BLOCKED_MULT:
        raise RuntimeError("Failed. Error code -81.", -81)
    return int(block_size)


def _shuffle_rows(rows):
    """Bitshuffle of one block given as (n, elem_size) uint8 rows, n % 8 == 0: the
    8 * elem_size bit planes, each n / 8 bytes, as a flat uint8 array."""
    bits = metrics._unpackbits_le(rows)            # (n, 8 * elem_size)
    return metrics._packbits_le(np.ascontiguousarray(bits.T)).reshape(-1)


def _unshuffle_block(stream, n, elem_size):
    """Inverse of _shuffle_rows: (n, elem_size) uint8 rows from n * elem_size bytes."""
    planes = np.asarray(stream, dtype=np.uint8).reshape(8 * elem_size, n // 8)
    bits = metrics._unpackbits_le(planes)          # (8 * elem_size, n)
    return metrics._packbits_le(np.ascontiguousarray(bits.T))  # (n, elem_size)


def _blocks(nelem, bs):
    """(start, count) of each transposed block, and the start of the raw tail."""
    out = []
    full = nelem // bs
    for i in range(full):
        out.append((i * bs, bs))
    last = nelem - full * bs
    last -= last % BLOCKED_MULT
    if last:
        out.append((full * bs, last))
    return out, full * bs + last


class Backport(object):
    """bitshuffle's bitshuffle / bitunshuffle / compress_lz4 in numpy (any Python)."""

    @staticmethod
    def _rows(arr):
        a = np.ascontiguousarray(arr)
        return a, a.reshape(-1).view(np.uint8).reshape(a.size, a.itemsize)

    def bitshuffle(self, arr, block_size=0):
        a, rows = self._rows(arr)
        bs = _block_size(block_size, a.itemsize)
        out = np.empty(a.size * a.itemsize, dtype=np.uint8)
        blocks, tail = _blocks(a.size, bs)
        e = a.itemsize
        for s, n in blocks:
            out[s * e:(s + n) * e] = _shuffle_rows(rows[s:s + n])
        out[tail * e:] = rows[tail:].reshape(-1)
        return out.view(a.dtype).reshape(a.shape)

    def bitunshuffle(self, arr, block_size=0):
        a, rows = self._rows(arr)
        bs = _block_size(block_size, a.itemsize)
        flat = rows.reshape(-1)
        out = np.empty(a.size * a.itemsize, dtype=np.uint8)
        blocks, tail = _blocks(a.size, bs)
        e = a.itemsize
        for s, n in blocks:
            out[s * e:(s + n) * e] = _unshuffle_block(flat[s * e:(s + n) * e], n, e).reshape(-1)
        out[tail * e:] = flat[tail * e:]
        return out.view(a.dtype).reshape(a.shape)

    def compress_lz4(self, arr, block_size=0):
        from lz4_compat import lz4_block
        a, rows = self._rows(arr)
        bs = _block_size(block_size, a.itemsize)
        parts = []
        blocks, tail = _blocks(a.size, bs)
        for s, n in blocks:
            c = lz4_block.compress(_shuffle_rows(rows[s:s + n]).tobytes(), store_size=False)
            parts.append(struct.pack(">I", len(c)))
            parts.append(c)
        parts.append(rows[tail:].tobytes())
        return np.frombuffer(b"".join(parts), dtype=np.uint8)


def _select():
    if os.environ.get("SLABITZ_BSHUF_BACKPORT") != "1":
        try:
            import bitshuffle as b
            return b, "bitshuffle %s" % getattr(b, "__version__", "?")
        except ImportError:
            pass
    return Backport(), "bshuf_compat numpy backport"


bitshuffle, BACKEND = _select()

if __name__ == "__main__":
    print(BACKEND)
