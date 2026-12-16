"""tests/zstd_compat.py: the ctypes backport of compression.zstd, checked on its own and,
where present, against compression.zstd / backports.zstd and python-zstandard.

    python tests/test_zstd_compat.py          (any Python from 2.7; also run by pytest)
"""
from __future__ import print_function

import os
import random
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zstd_compat  # noqa: E402

B = zstd_compat.load_backport()
P = B.CompressionParameter


def _native():
    """compression.zstd or backports.zstd, if this Python has one, else None."""
    for mod in ("compression", "backports"):
        try:
            return __import__(mod, fromlist=["zstd"]).zstd
        except (ImportError, AttributeError):   # py2: a `backports` without zstd
            pass
    return None


def _datasets():
    rng = random.Random(26)
    text = b"The quick brown fox jumps over the lazy dog. " * 3000
    rnd = bytes(bytearray(rng.getrandbits(8) for _ in range(70000)))
    runs = b"".join(bytes(bytearray(bytearray([i % 7]) * (i % 300 + 1))) for i in range(800))
    # exact multiples of the backport's 1 MiB output buffer (a decompress bug once)
    mib = (text * 8)[:1 << 20]
    return [("empty", b""), ("byte", b"x"), ("text", text), ("random", rnd),
            ("runs", runs), ("mixed", text[:50000] + rnd[:30000] + runs),
            ("1MiB", mib), ("2MiB", mib + mib[::-1])]


def _fhd(frame):
    """Frame_Header_Descriptor byte of a zstd frame."""
    assert struct.unpack_from("<I", frame, 0)[0] == 0xFD2FB528
    return bytearray(frame)[4]


def _skippable(payload):
    return struct.pack("<II", 0x184D2A50, len(payload)) + payload


def check_backport():
    """The backport alone: flags, streaming, frames, errors. Returns bytes compared."""
    compared = 0
    for name, d in _datasets():
        for level in (1, 3, 9, 19):
            c = B.compress(d, level)
            assert B.decompress(c) == d, (name, level)
            info = B.get_frame_info(c)
            assert info.decompressed_size == len(d), (name, level, info)
            assert B.get_frame_size(c + b"trailing") == len(c)
            compared += len(d)
        # no content size, checksum, window_log
        c = B.compress(d, options={P.compression_level: 5, P.content_size_flag: 0})
        assert _fhd(c) & 0xE0 == 0 and B.get_frame_info(c).decompressed_size is None, name
        assert B.decompress(c) == d
        c = B.compress(d, options={P.compression_level: 5, P.checksum_flag: 1})
        assert _fhd(c) & 0x04, name
        assert B.decompress(c) == d
        c = B.compress(d, options={P.compression_level: 9, P.window_log: 26})
        assert B.decompress(c) == d
        # streaming: no pledged size, so no content size; pieces and block flushes
        co = B.ZstdCompressor(5)
        s = co.compress(d[:len(d) // 2]) + co.compress(d[len(d) // 2:], co.FLUSH_BLOCK)
        s += co.flush()
        assert B.get_frame_info(s).decompressed_size is None, name
        assert B.decompress(s) == d
        compared += 4 * len(d)
    # several frames and skippable frames: everything but the skippable payloads
    a, b = B.compress(b"first " * 500, 3), B.compress(b"second " * 700, 9)
    got = B.decompress(_skippable(b"meta") + a + _skippable(b"") + b + _skippable(b"end"))
    assert got == b"first " * 500 + b"second " * 700
    compared += len(got)
    # errors
    for bad, why in ((a[:-3], "truncated"), (a[:4] + b"\xff" * 20, "corrupt header"),
                     (b"not a zstd frame", "no magic")):
        try:
            B.decompress(bad)
        except B.ZstdError:
            pass
        else:
            raise AssertionError("decompress accepted %s input" % why)
    return compared


def strict_cases(z):
    """(name, call, exception type) that compression.zstd raises (probed on 3.14.8): the
    backport must refuse the same calls, or code tested on it fails on the stdlib."""
    P, D = z.CompressionParameter, z.DecompressionParameter
    f = z.compress(b"abc" * 100)
    return [
        ("level and options", lambda: z.compress(b"x", 3, options={P.checksum_flag: 1}),
         TypeError),
        ("ZstdCompressor level and options",
         lambda: z.ZstdCompressor(3, {P.checksum_flag: 1}), TypeError),
        ("level not an int", lambda: z.compress(b"x", "3"), TypeError),
        ("level out of range", lambda: z.compress(b"x", 99), ValueError),
        ("unknown parameter", lambda: z.compress(b"x", options={9999: 1}), ValueError),
        ("window_log 99", lambda: z.compress(b"x", options={P.window_log: 99}), ValueError),
        ("decompression key in compress",
         lambda: z.compress(b"x", options={D.window_log_max: 27}), TypeError),
        ("compression key in decompress",
         lambda: z.decompress(f, options={P.window_log: 20}), TypeError),
        ("window_log_max 99", lambda: z.decompress(f, options={D.window_log_max: 99}),
         ValueError),
        ("compress mode 7", lambda: z.ZstdCompressor(3).compress(b"x", 7), ValueError),
        ("flush CONTINUE", lambda: z.ZstdCompressor(3).flush(0), ValueError),
        ("frame info of junk", lambda: z.get_frame_info(b"junkjunkjunk"), z.ZstdError),
        ("frame size of junk", lambda: z.get_frame_size(b"junkjunkjunk"), z.ZstdError),
    ]


def check_strict(z, label):
    for name, call, exc in strict_cases(z):
        try:
            call()
        except exc:
            continue
        except Exception as e:
            raise AssertionError("%s, %s: %s, want %s" % (label, name, type(e).__name__,
                                                         exc.__name__))
        raise AssertionError("%s, %s: accepted, want %s" % (label, name, exc.__name__))
    print("  %s: %d invalid calls refused as compression.zstd does"
          % (label, len(strict_cases(z))))


def check_against(other, label):
    """Cross-decode with another implementation of the API; with the same libzstd the
    compressed bytes must be identical. Returns bytes compared."""
    same_lib = getattr(other, "zstd_version", None) == B.zstd_version
    compared = 0
    for name, d in _datasets():
        for opts in ({P.compression_level: 3},
                     {P.compression_level: 7, P.content_size_flag: 0},
                     {P.compression_level: 12, P.checksum_flag: 1}):
            mine = B.compress(d, options=opts)
            theirs = other.compress(d, options=dict(
                (getattr(other.CompressionParameter, k), v) for k, v in
                ((_name(k), v) for k, v in opts.items())))
            assert other.decompress(mine) == d, (label, name, opts)
            assert B.decompress(theirs) == d, (label, name, opts)
            if same_lib:
                assert mine == theirs, (label, name, opts, "same libzstd, different bytes")
            compared += 2 * len(d)
    print("  vs %s: %d B compared%s" % (label, compared,
                                        ", compressed bytes identical" if same_lib else
                                        " (libzstd %s vs %s: decode only)"
                                        % (getattr(other, "zstd_version", "?"),
                                           B.zstd_version)))
    return compared


def _name(param):
    for k, v in vars(P).items():
        if v == param:
            return k
    raise KeyError(param)


def check_against_zstandard():
    try:
        import zstandard
    except ImportError:
        return 0
    compared = 0
    for name, d in _datasets():
        mine = B.compress(d, 5)
        theirs = zstandard.ZstdCompressor(level=5).compress(d)
        assert zstandard.ZstdDecompressor().decompress(mine) == d, name
        assert B.decompress(theirs) == d, name
        compared += 2 * len(d)
    print("  vs python-zstandard %s: %d B compared" % (zstandard.__version__, compared))
    return compared


def check_zstd_compat():
    """The checks; returns the bytes compared."""
    print("selected: %s" % zstd_compat.BACKEND)
    print("backport: libzstd %s from %s" % (B.zstd_version, B.path))
    n = check_backport()
    print("  backport alone: %d B compared" % n)
    check_strict(B, "backport")
    native = _native()
    if native is not None:
        check_strict(native, "native " + native.__name__)
        n += check_against(native, "native " + native.__name__)
    n += check_against_zstandard()
    assert n > 0
    return n


def test_zstd_compat():
    check_zstd_compat()    # pytest wants None back


if __name__ == "__main__":
    n = check_zstd_compat()
    print("PASS: %d B compared" % n)
