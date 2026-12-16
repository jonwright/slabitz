"""slabitz/zstd_frame.py (the Python frame/block splitter the chain tests use) against
libzstd: frame ends equal libzstd's frame sizes, block contents add up, RLE blocks and
Dictionary_ID fields are skipped correctly (both were wrong until T26).

    python tests/test_zstd_frame.py           (also run by pytest)
"""
from __future__ import print_function

import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from zstd_compat import zstd  # noqa: E402
from py23 import as_bytes  # noqa: E402
from slabitz.zstd_frame import parse_frame  # noqa: E402

P = zstd.CompressionParameter


def _cases():
    rnd = bytes(bytearray((i * 2654435761 >> 13) & 0xFF for i in range(50000)))
    return [
        ("rle", zstd.compress(b"\xab" * 300000, 3)),
        ("raw", zstd.compress(rnd, 3)),
        ("compressed", zstd.compress(b"hello world " * 20000, 3)),
        ("mixed", zstd.compress(b"\x07" * 200000 + rnd + b"abc" * 10000, 3)),
        ("checksum", zstd.compress(b"abc" * 50000, options={P.compression_level: 5,
                                                            P.checksum_flag: 1})),
        ("no fcs", zstd.compress(b"abc" * 50000, options={P.compression_level: 5,
                                                          P.content_size_flag: 0})),
        ("empty", zstd.compress(b"", 3)),
    ]


def _with_dict_id(frame, nbytes):
    """The same frame with a Dictionary_ID field of nbytes (1, 2 or 4) added."""
    fhd = bytearray(frame)[4]
    assert fhd & 0x3 == 0
    flag = {1: 1, 2: 2, 4: 3}[nbytes]
    did = struct.pack("<I", 0x01020304)[:nbytes]
    pos = 5 if fhd & 0x20 else 6            # after the Window_Descriptor, if any
    return frame[:4] + bytes(bytearray([fhd | flag])) + frame[5:pos] + did + frame[pos:]


def _blocks_signature(blocks):
    return [(b.type, b.last, as_bytes(b.data)) for b in blocks]


def test_zstd_frame():
    checked = 0
    stream = b""
    for name, f in _cases():
        frames, blocks = parse_frame(f)
        assert len(frames) == 1 and frames[0][1] == zstd.get_frame_size(f) == len(f), \
            (name, frames, zstd.get_frame_size(f))
        assert blocks and blocks[-1].last, name
        for b in blocks:
            if b.type == 1:
                assert len(b.data) == 1, (name, "RLE content is one byte")
        for nbytes in (1, 2, 4):
            g = _with_dict_id(f, nbytes)
            fr2, bl2 = parse_frame(g)
            assert fr2[0][1] == len(g), (name, nbytes, fr2)
            assert _blocks_signature(bl2) == _blocks_signature(blocks), (name, nbytes)
            checked += 1
        stream += f
        checked += 1
    frames, blocks = parse_frame(stream)          # all frames in one buffer
    assert len(frames) == len(_cases()) and frames[-1][1] == len(stream), frames
    print("zstd_frame: %d frame checks, %d frames in one stream, %d blocks"
          % (checked, len(frames), len(blocks)))
    assert checked > 0


if __name__ == "__main__":
    test_zstd_frame()
    print("PASS")
