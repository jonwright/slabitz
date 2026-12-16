"""HDF5 helpers that work with the Python 3 stack and with the Python 2.7 test image (T29b).

    from h5compat import bitshuffle_filter, h5_zstd_ok, chunk_coords, read_chunk, NOT_RUN

The 2.7 image (tools/py27.def) has h5py 2.10 on HDF5 1.10.4 and hdf5plugin 2.3.2, the
last releases for Python 2. Three things differ from the Python 3 stack:

- hdf5plugin 2.3.2's Bitshuffle takes (nelems, lz4) and has no zstd. bitshuffle_filter()
  gives the keyword arguments either way; h5_zstd_ok() says whether zstd is there.
- h5py 2.10 has no DatasetID.get_num_chunks / get_chunk_info. chunk_coords() falls back
  to the chunk grid.
- h5py 2.10's read_direct_chunk on Python 2 returns the repr text of an array('B', ...)
  (an h5py bug, fixed only in Python 3 releases). read_chunk() parses it back to bytes.

A case that needs bitshuffle-zstd in HDF5 while h5_zstd_ok() is False is "not run", and
only on Python 2 (not_run_allowed()): a script prints `not run: <n> (<reason>)` and, if it
compared nothing, exits NOT_RUN. Under Python 3 a missing zstd filter stays a failure.
"""
from __future__ import print_function, division

import itertools
import re
import sys

import numpy as np

__all__ = ["NOT_RUN", "ZSTD_REASON", "bitshuffle_filter", "h5_zstd_ok", "not_run_allowed",
           "chunk_coords", "read_chunk", "parse_array_repr", "finish"]

NOT_RUN = 3          # exit code: nothing compared, some cases not run (Python 2 only)
ZSTD_REASON = "hdf5plugin-zstd: this hdf5plugin has no bitshuffle-zstd"

_ARRAY_HEAD = "array('B', ["
_ARRAY_EMPTY = "array('B')"
_ARRAY_BODY = re.compile(r"[0-9]+(, [0-9]+)*\Z")


def _hdf5plugin():
    import hdf5plugin
    return hdf5plugin


def h5_zstd_ok():
    """True when the installed hdf5plugin can write (and so read) bitshuffle-zstd."""
    try:
        _hdf5plugin().Bitshuffle(nelems=0, cname="zstd")
    except TypeError:
        return False
    return True


def not_run_allowed():
    """Cases may be counted as not run (rather than failed) only on Python 2."""
    return sys.version_info[0] == 2


def bitshuffle_filter(nelems=0, cname="lz4", clevel=None):
    """Keyword arguments for create_dataset: hdf5plugin.Bitshuffle(nelems, cname[, clevel]).

    On an hdf5plugin without `cname` (2.3.2), "lz4" and "none" map to its `lz4` flag and
    "zstd" raises RuntimeError (check h5_zstd_ok() first)."""
    hp = _hdf5plugin()
    kw = {"nelems": nelems, "cname": cname}
    if clevel is not None:
        kw["clevel"] = clevel
    try:
        return dict(hp.Bitshuffle(**kw))
    except TypeError:
        pass
    if cname == "zstd":
        raise RuntimeError(ZSTD_REASON)
    if cname not in ("lz4", "none"):
        raise ValueError("bitshuffle_filter: unknown cname %r" % (cname,))
    return dict(hp.Bitshuffle(nelems=nelems, lz4=(cname == "lz4")))


def chunk_coords(ds):
    """The offset of every chunk of dataset `ds`, in storage order where h5py can list
    them (get_chunk_info), else in C order over the chunk grid (h5py 2.10: every chunk
    of the grid, so the dataset must have them all written)."""
    dsid = ds.id
    if hasattr(dsid, "get_num_chunks"):
        return [tuple(int(v) for v in dsid.get_chunk_info(k).chunk_offset)
                for k in range(dsid.get_num_chunks())]
    return _grid_coords(ds)


def _grid_coords(ds):
    if ds.chunks is None:
        raise ValueError("chunk_coords: dataset is not chunked")
    axes = [range(0, n, c) for n, c in zip(ds.shape, ds.chunks)]
    return [tuple(int(v) for v in t) for t in itertools.product(*axes)]


def parse_array_repr(text):
    """bytes from the repr text of an array('B', [...]) (h5py 2.10's read_direct_chunk on
    Python 2). Anything else raises ValueError."""
    if text == _ARRAY_EMPTY:
        return b""
    if not (text.startswith(_ARRAY_HEAD) and text.endswith("])")):
        raise ValueError("not an array('B') repr: %r" % (text[:40],))
    body = text[len(_ARRAY_HEAD):-2]
    if not _ARRAY_BODY.match(body):    # numpy 1.16's fromstring takes junk without an error
        raise ValueError("array('B') repr with a value that is not an integer")
    vals = np.fromstring(body, dtype=np.int64, sep=",")
    if vals.size != body.count(",") + 1:
        raise ValueError("array('B') repr: parsed %d of %d values" % (vals.size, body.count(",") + 1))
    if vals.min() < 0 or vals.max() > 255:
        raise ValueError("array('B') repr with a value outside 0..255")
    return vals.astype(np.uint8).tobytes()


def read_chunk(dsid, offsets):
    """The stored (filtered) bytes of the chunk at `offsets`: read_direct_chunk(...)[1] as
    bytes, on any h5py. `dsid` is a DatasetID (ds.id) or a Dataset."""
    if not hasattr(dsid, "read_direct_chunk"):     # a Dataset (a DatasetID has .id too: an int)
        dsid = dsid.id
    raw = dsid.read_direct_chunk(tuple(offsets))[1]
    if sys.version_info[0] == 2 and isinstance(raw, str) and \
            (raw.startswith(_ARRAY_HEAD) or raw == _ARRAY_EMPTY):
        return parse_array_repr(raw)
    if isinstance(raw, bytes):
        return raw
    return bytes(bytearray(raw))


def finish(compared, failed, not_run=0, reason=ZSTD_REASON, what="compared"):
    """End a test script: print the counts and exit 0 (pass), 1 (fail) or NOT_RUN.

    NOT_RUN only when nothing was compared, nothing failed, some cases were not run, and
    not_run_allowed(). A script that compared nothing and skipped nothing fails."""
    print("%s: %d" % (what, compared))
    if not_run:
        print("not run: %d (%s)" % (not_run, reason))
    if failed:
        print("FAIL: %d case(s) failed" % failed)
        sys.exit(1)
    if not_run and not not_run_allowed():
        print("FAIL: %d case(s) not run under Python 3" % not_run)
        sys.exit(1)
    if compared == 0:
        if not_run:
            print("NOT RUN")
            sys.exit(NOT_RUN)
        print("FAIL: nothing compared")
        sys.exit(1)
    print("PASS")
    sys.exit(0)
