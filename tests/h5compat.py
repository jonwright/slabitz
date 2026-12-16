"""HDF5 helpers that work with the Python 3 stack and with the Python 2.7 test image (T29b).

    from h5compat import bitshuffle_filter, h5_zstd_ok, chunk_coords, read_chunk, NOT_RUN

The 2.7 image (tools/py27.def) has h5py 2.10 on HDF5 1.10.4 and hdf5plugin 2.3.2, the
last releases for Python 2. Three things differ from the Python 3 stack:

- hdf5plugin 2.3.2's Bitshuffle takes (nelems, lz4) and has no zstd. bitshuffle_filter()
  gives the keyword arguments either way; h5_zstd_ok() says whether zstd is there.
- h5py 2.10 has no DatasetID.get_num_chunks / get_chunk_info. chunk_coords() falls back
  to the chunk grid.
- h5py 2.10's read_direct_chunk on Python 2 returns the repr text of an array('B', ...)
  (an h5py bug, fixed only in Python 3 releases). read_chunk() calls H5Dread_chunk through
  ctypes there instead (the way bslz4_to_sparse 0.0.23 does).

A case that needs bitshuffle-zstd in HDF5 while h5_zstd_ok() is False is "not run", and
only on Python 2 (not_run_allowed()): a script prints `not run: <n> (<reason>)` and, if it
compared nothing, exits NOT_RUN. Under Python 3 a missing zstd filter stays a failure.
"""
from __future__ import print_function, division

import itertools
import sys


__all__ = ["NOT_RUN", "ZSTD_REASON", "bitshuffle_filter", "h5_zstd_ok", "not_run_allowed",
           "chunk_coords", "read_chunk", "finish"]

NOT_RUN = 3          # exit code: nothing compared, some cases not run (Python 2 only)
ZSTD_REASON = "hdf5plugin-zstd: this hdf5plugin has no bitshuffle-zstd"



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


_hdf5 = []  # ctypes handle on h5py's own libhdf5, loaded on first use (Python 2 only)


def _hdf5_lib():
    """The libhdf5 h5py is linked to (so dataset ids are shared), through ctypes.
    From bslz4_to_sparse 0.0.23 (read_direct_chunk / _hdf5_lib)."""
    if not _hdf5:
        import ctypes
        import glob
        import os
        import h5py
        from h5py import h5d
        here = os.path.dirname(h5py.__file__)
        # dlsym on the h5d module's handle also searches the libraries it links to;
        # a wheel also has its own copy in .libs (Linux) or .dylibs (macOS)
        names = [h5d.__file__] + sorted(glob.glob(os.path.join(here, ".*libs", "libhdf5*")))
        for name in names:
            try:
                lib = ctypes.CDLL(name)
                lib.H5Dread_chunk
            except (OSError, AttributeError):
                continue
            u64p = ctypes.POINTER(ctypes.c_uint64)
            lib.H5Dget_chunk_storage_size.argtypes = [ctypes.c_int64, u64p, u64p]
            lib.H5Dread_chunk.argtypes = [ctypes.c_int64, ctypes.c_int64, u64p,
                                          ctypes.POINTER(ctypes.c_uint32), ctypes.c_char_p]
            _hdf5.append((ctypes, lib))
            break
        else:
            raise RuntimeError("read_chunk: no libhdf5 >= 1.10.2 (H5Dread_chunk) beside h5py %s"
                               % h5py.version.version)
    return _hdf5[0]


def read_chunk(dsid, offsets):
    """The stored (filtered) bytes of the chunk at `offsets`: read_direct_chunk(...)[1] as
    bytes, on any h5py. `dsid` is a DatasetID (ds.id) or a Dataset.

    On Python 2, h5py 2.10's read_direct_chunk returns the repr text of an array, so this
    calls H5Dread_chunk in h5py's libhdf5 through ctypes, under h5py's lock (as
    bslz4_to_sparse 0.0.23's read_direct_chunk does)."""
    if not hasattr(dsid, "read_direct_chunk"):     # a Dataset (a DatasetID has .id too: an int)
        dsid = dsid.id
    if sys.version_info[0] >= 3:   # the bug is Python 2's alone, and there a str is bytes,
        raw = dsid.read_direct_chunk(tuple(offsets))[1]   # so no capability test shows it
        return raw if isinstance(raw, bytes) else bytes(bytearray(raw))
    from h5py._objects import phil  # h5py's lock around every HDF5 call: ctypes drops the GIL
    ctypes, lib = _hdf5_lib()
    off = (ctypes.c_uint64 * len(offsets))(*offsets)
    nbytes = ctypes.c_uint64()
    mask = ctypes.c_uint32()
    with phil:
        if lib.H5Dget_chunk_storage_size(dsid.id, off, ctypes.byref(nbytes)) < 0 or not nbytes.value:
            raise ValueError("read_chunk: no chunk at %r" % (tuple(offsets),))
        buf = ctypes.create_string_buffer(nbytes.value)
        if lib.H5Dread_chunk(dsid.id, 0, off, ctypes.byref(mask), buf) < 0:  # 0: H5P_DEFAULT
            raise IOError("read_chunk: H5Dread_chunk failed at %r" % (tuple(offsets),))
    return buf.raw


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
