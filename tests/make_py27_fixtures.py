"""Write the bitshuffle-zstd inputs the Python 2.7 test run reads (T29b).

    python3 tests/make_py27_fixtures.py [DIR]       (default: build/py27_fixtures)

hdf5plugin 2.3.2, the last release for Python 2, cannot write bitshuffle-zstd. Every test
input written that way goes through tests/h5compat.py bshuf_zstd_chunks; this script calls
each test script's py27_fixtures() with recording on, so the chunks and the data are
stored in DIR, one HDF5 file per key (plain datasets: no filter is needed to read them).
Under Python 2 the same calls read them back. Needs Python 3 with hdf5plugin-zstd; no GPU.
`sbz test`, `sbz pytest` and `sbz test-kernels` run it first when SBZ_PYTHON is a Python 2.
"""
from __future__ import print_function, division

import importlib
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

# the scripts whose bitshuffle-zstd inputs come from the fixture under Python 2
SCRIPTS = ["run_bshuf_chain", "run_zstd_async", "run_bshuf_device", "run_chain_frames"]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "py27_fixtures")
    os.environ["SLABITZ_PY27_FIXTURES"] = os.path.abspath(out)
    os.environ["SLABITZ_PY27_FIXTURES_WRITE"] = "1"
    import h5compat
    if sys.version_info[0] < 3 or not h5compat.h5_zstd_ok():
        print("make_py27_fixtures: needs Python 3 with hdf5plugin-zstd")
        return 2
    t0 = time.time()
    for name in SCRIPTS:
        mod = importlib.import_module(name)
        mod.py27_fixtures()
    files = sorted(f for f in os.listdir(out) if f.endswith(".h5"))
    size = sum(os.path.getsize(os.path.join(out, f)) for f in files)
    print("make_py27_fixtures: %d fixtures, %.1f MB in %s (%.1f s)"
          % (len(files), size / 1e6, out, time.time() - t0))
    return 0 if files else 1


if __name__ == "__main__":
    sys.exit(main())
