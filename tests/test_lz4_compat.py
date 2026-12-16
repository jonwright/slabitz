"""tests/lz4_compat.py: the ctypes backport of lz4.block, alone and, where installed,
against python-lz4.

    python tests/test_lz4_compat.py           (any Python from 2.7; also run by pytest)
"""
from __future__ import print_function

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lz4_compat  # noqa: E402

B = lz4_compat.load_backport()


def _datasets():
    rng = random.Random(4)
    text = b"The quick brown fox jumps over the lazy dog. " * 3000
    rnd = bytes(bytearray(rng.getrandbits(8) for _ in range(70000)))
    return [("empty", b""), ("byte", b"x"), ("text", text), ("random", rnd),
            ("zeros", bytes(bytearray(1 << 20))), ("mixed", text[:9000] + rnd[:5000])]


def check_lz4_compat():
    """The checks; returns the bytes compared."""
    print("selected: %s" % lz4_compat.BACKEND)
    print("backport: liblz4 %s from %s" % (B.version, B.path))
    compared = 0
    try:
        import lz4.block as other
    except ImportError:
        other = None
    for name, d in _datasets():
        blk = B.compress(d, store_size=False)
        assert B.decompress(blk, uncompressed_size=len(d)) == d, name
        assert B.decompress(B.compress(d)) == d, name          # size-prefixed form
        compared += 2 * len(d)
        if other is not None:
            assert other.decompress(blk, uncompressed_size=len(d)) == d, name
            theirs = other.compress(d, store_size=False)
            assert B.decompress(theirs, uncompressed_size=len(d)) == d, name
            compared += 2 * len(d)
        if d:
            for bad, why in ((blk[:-1], "truncated"),):
                try:
                    B.decompress(bad, uncompressed_size=len(d))
                except B.LZ4BlockError:
                    pass
                else:
                    raise AssertionError("%s: accepted %s block" % (name, why))
            try:   # a wrong size is an error, not a short result
                B.decompress(blk, uncompressed_size=len(d) + 1)
            except B.LZ4BlockError:
                pass
            else:
                raise AssertionError("%s: accepted a wrong uncompressed_size" % name)
    print("  %d B compared%s" % (compared, " (also vs python-lz4)" if other else ""))
    assert compared > 0
    return compared


def test_lz4_compat():
    check_lz4_compat()     # pytest wants None back


if __name__ == "__main__":
    print("PASS: %d B compared" % check_lz4_compat())
