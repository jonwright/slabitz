#!/usr/bin/env python3
"""Sizes and speeds of the experimental encodings next to plain bitshuffle-zstd.

For each data set: `Codec.encode_device` with ZSTD as it is, the same with a `center` (the
median of every block, zigzag), and `encode_sparse_device` (background 0, up to 100 events
in 1000); then the decode of each. Frames are on the GPU before and after. Speeds are bytes of
frames over the time from the call to the end of `wait`, the median of REPEATS calls after
two to warm up. Every decode is compared with the frames.

  python3 bench/experimental.py            (real data: $SLABITZ_EXAMPLES, tests/paths.py)
"""
from __future__ import print_function, division

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))
sys.path.insert(0, os.path.join(HERE, ".."))
from py23 import default_rng, median, perf_counter  # noqa: E402
import outcome  # noqa: E402
import paths  # noqa: E402
import slabitz  # noqa: E402
import slabitz.cuda  # noqa: E402

REPEATS = 9
BLOCK = 253952
EIGER = "entry_0000/ESRF-ID11/eiger/data"
REAL = [  # name, file, dataset, first frame, frames, dtype to store as (None: the file's)
    ("silicon u16", "silicon_u16_zstd2_256k.h5", EIGER, 0, 16, None),
    ("CeO2 u32", "ceo2_u32_zstd2_256k.h5", EIGER, 0, 16, None),
    ("thaumatin u16", "thaumatin_9_1_000001.h5", "data", 0, 6, None),
    ("big_eiger u16", "big_eiger_0000.h5", EIGER, 9000, 16, None),
    ("Al2O3 u32", "Calibration_Al2O3.h5", "data", 0, 10, None),
]


def pedestal(rng, center, sigma, n=8):
    """A CCD's dark frames: a normal distribution around an offset, with some spots."""
    a = np.rint(rng.normal(center, sigma, size=(n, 2048, 2048)))
    hit = rng.random(a.shape) < 0.001
    a[hit] += rng.integers(50, 3000, size=int(hit.sum()))
    return np.clip(a, 0, 65535).astype(np.uint16)


def centers_of(frames, block):
    """The median of every block"""
    be = block // frames.itemsize
    out = []
    for f in frames.reshape(frames.shape[0], -1):
        for o in range(0, f.size, be):
            x = f[o:o + be]
            out.append(np.partition(x, x.size // 2)[x.size // 2])
    return np.array(out, frames.dtype)


def timed(codec, call):
    ts = []
    for _ in range(REPEATS + 2):
        t = perf_counter()
        call()
        codec.wait()
        ts.append(perf_counter() - t)
    return median(ts[2:])


def measure(codec, frames):
    cu = slabitz.cuda
    n, fb, e = frames.shape[0], frames[0].nbytes, frames.itemsize
    src, out = cu.asarray(frames), cu.empty(frames.shape, frames.dtype)
    dst = cu.empty(slabitz.encode_bound(e, BLOCK, n, fb) + 64, np.uint8)
    pos = cu.empty(n + 1, np.uint64)
    geom = slabitz.Geom(e, fb, BLOCK)
    rows = []
    for name, center in (("zstd", None), ("zigzag", centers_of(frames, BLOCK))):
        if center is not None:
            t = np.zeros(center.size, slabitz.BLOCK_CENTER)
            t["center"], t["zigzag"] = center, 1
            center = cu.asarray(t.view(np.uint8))
        te = timed(codec, lambda: codec.encode_device(src, dst, pos, slabitz.ZSTD, block_bytes=BLOCK,
                                                      nframes=n, center=center))
        p = pos.get().astype(np.int64)
        td = timed(codec, lambda: codec.decode_device(dst, p[:-1], np.diff(p), out, slabitz.ZSTD, geom,
                                                      center=center))
        assert (out.get() == frames).all(), name
        rows.append((name, int(p[-1]), te, td))
    per = -(-fb // BLOCK)
    tab = cu.empty(n * per * slabitz.SPARSE_BLOCK.itemsize, np.uint8)
    te = timed(codec, lambda: codec.encode_sparse_device(src, dst, tab, block_bytes=BLOCK, nframes=n))
    blocks = tab.get().view(slabitz.SPARSE_BLOCK)
    out = cu.empty(frames.shape, frames.dtype)
    td = timed(codec, lambda: codec.decode_sparse_device(dst, blocks, out, geom))
    assert (out.get() == frames).all(), "sparse"
    size = int(blocks["offs"][-1]) + int(blocks["bytes"][-1]) + blocks.nbytes
    share = float(((blocks["mode"] & slabitz.BLOCK_SPARSE) != 0).mean())
    rows.append(("sparse", size, te, td))
    return rows, share


def main():
    rng = default_rng(1)
    sets = []
    for name, fname, dset, first, n, dtype in REAL:
        path = paths.example(fname)
        if not os.path.exists(path):
            outcome.data_missing(name, path)
            continue
        import h5py
        import hdf5plugin  # noqa: F401
        with h5py.File(path, "r") as h:
            a = h[dset][first:first + n]
        sets.append((name, a if dtype is None else a.astype(dtype)))
    sets.append(("pedestal 1000 +- 4", pedestal(rng, 1000, 4)))
    sets.append(("pedestal 1024 +- 4", pedestal(rng, 1024, 4)))
    print("%-20s %-7s %8s %9s %8s %8s" % ("data", "", "ratio", "vs zstd", "enc GB/s", "dec GB/s"))
    compared = 0
    with slabitz.Codec(device=0) as codec:
        for name, a in sets:
            rows, share = measure(codec, a)
            for k, size, te, td in rows:
                note = "  %.0f%% of blocks sparse" % (100 * share) if k == "sparse" else ""
                print("%-20s %-7s %8.3f %+8.1f%% %8.1f %8.1f%s" % (
                    name, k, a.nbytes / size, 100 * (rows[0][1] / size - 1), a.nbytes / te / 1e9,
                    a.nbytes / td / 1e9, note))
                compared += a.nbytes
            sys.stdout.flush()
    outcome.finish(compared)


if __name__ == "__main__":
    main()
