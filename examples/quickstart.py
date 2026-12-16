#!/usr/bin/env python3
"""Minimal quickstart: GPU bitshuffle-ZSTD and bitshuffle-LZ4 encode + decode."""
from __future__ import print_function, division

import os
import sys

import numpy as np

# Allow running directly from a source checkout before pip-installing a wheel.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import slabitz  # noqa: E402


def make_synthetic_detector_frame(shape=(512, 512), dtype=np.uint16, seed=42):
    """Generate a sparse X-ray detector-like frame with a few bright spots."""
    rng = np.random.RandomState(seed)
    frame = rng.poisson(0.5, size=shape).astype(dtype)
    # Add a few synthetic Bragg-like spots
    for _ in range(25):
        y = int(rng.randint(8, shape[0] - 8))
        x = int(rng.randint(8, shape[1] - 8))
        frame[y - 2 : y + 3, x - 2 : x + 3] += rng.randint(50, 500, size=(5, 5), dtype=dtype)
    return frame


def main():
    frame = make_synthetic_detector_frame()
    compared_bytes = 0

    with slabitz.Decoder(device=0) as dec:
        for name, codec in (("ZSTD", slabitz.ZSTD), ("LZ4", slabitz.LZ4)):
            # 1. Encode on GPU
            chunk = dec.encode(frame, codec=codec)

            # 2. Inspect filter-32008 chunk header
            detected = slabitz.codec_of_chunk(chunk)
            geom = slabitz.geom_from_chunk(chunk, frame.dtype)
            assert detected == codec
            assert geom.chunk_bytes == frame.nbytes

            # 3. Decode back on GPU
            out, err = dec.decode([chunk], detected, frame.dtype, frame.shape)
            dec.wait()
            assert (err.get() == 0).all()

            decoded = out.get()[0]
            assert np.array_equal(decoded, frame), "{} round-trip mismatch".format(name)
            compared_bytes += frame.nbytes

            ratio = frame.nbytes / len(chunk)
            print(
                "{:4s}: {} B -> {} B "
                "(ratio {:.2f}x, block_bytes={}) OK".format(
                    name, frame.nbytes, len(chunk), ratio, geom.block_bytes)
            )

    assert compared_bytes > 0
    print("PASS: {} bytes verified byte-exact".format(compared_bytes))


if __name__ == "__main__":
    main()
