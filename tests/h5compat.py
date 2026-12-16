"""HDF5 helpers that work with the Python 3 stack and with the Python 2.7 test image (T29b).

    from h5compat import bitshuffle_filter, h5_zstd_ok, chunk_coords, read_chunk, NOT_RUN

The 2.7 image (tools/py27.def) has h5py 2.10 on HDF5 1.10.4 and hdf5plugin 2.3.2, the
last releases for Python 2. Four things differ from the Python 3 stack:

- hdf5plugin 2.3.2's Bitshuffle takes (nelems, lz4) and has no zstd. bitshuffle_filter()
  gives the keyword arguments either way; h5_zstd_ok() says whether zstd is there.
- h5py 2.10 has no DatasetID.get_num_chunks / get_chunk_info. chunk_coords() falls back
  to the chunk grid.
- h5py 2.10's read_direct_chunk on Python 2 returns the repr text of an array('B', ...)
  (an h5py bug, fixed only in Python 3 releases). read_chunk() calls H5Dread_chunk through
  ctypes there instead (the way bslz4_to_sparse 0.0.23 does).
- With HDF5 1.10.4 a chunk written by write_direct_chunk is seen by reads of the same
  open file only after it is closed and opened again. hdf5plugin_decode() does that;
  decode_chunk() decodes a chunk without HDF5.

A case that needs bitshuffle-zstd in HDF5 while h5_zstd_ok() is False is "not run", and
only on Python 2 (not_run_allowed()): a script prints `not run: <n> (<reason>)` and, if it
compared nothing, exits NOT_RUN. Under Python 3 a missing zstd filter stays a failure.
"""
from __future__ import print_function, division

import itertools
import os
import sys


__all__ = ["NOT_RUN", "ZSTD_REASON", "bitshuffle_filter", "h5_zstd_ok", "not_run_allowed",
           "zstd_fallback", "chunk_coords", "read_chunk", "write_chunk", "hdf5plugin_decode", "decode_chunk",
           "bshuf_zstd_chunks", "fixture_dir", "recording", "read_dataset", "chunk_slices",
           "decoded_chunk_part", "finish"]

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


def zstd_fallback():
    """Whether to use the Python 2 stand-ins for hdf5plugin-zstd (the py27 fixture,
    decode_chunk as the reference): False where hdf5plugin has zstd, True on Python 2
    without it. On Python 3 without it, RuntimeError: there it is a failure, and no test
    passes by a fallback."""
    if h5_zstd_ok():
        return False
    if not_run_allowed():
        return True
    raise RuntimeError(ZSTD_REASON + " (Python 3: a failure, no fallback)")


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


def write_chunk(dsid, offsets, data, filter_mask=0):
    """ds.id.write_direct_chunk(offsets, data, filter_mask) for any bytes-like `data`;
    `dsid` is a DatasetID or a Dataset.

    With HDF5 1.10.4 (h5py 2.10 in the 2.7 image) a chunk written so is not seen by reads
    of the same open file, through h5py or H5Dread_chunk, until the file is closed and
    opened again (checked 2026-12-16, filtered and unfiltered). hdf5plugin_decode does
    that."""
    if not hasattr(dsid, "write_direct_chunk"):    # a Dataset
        dsid = dsid.id
    data = data if isinstance(data, bytes) else bytes(bytearray(data))
    dsid.write_direct_chunk(tuple(offsets), data, filter_mask)


def hdf5plugin_decode(chunk, shape, dtype, cname, nelems=0):
    """One filter-32008 chunk decoded by h5py + hdf5plugin, as an array of `shape`: the
    chunk is written to a temporary file, which is closed and opened again (see
    write_chunk). Where hdf5plugin has no zstd (Python 2), zstd chunks go through
    decode_chunk instead."""
    import numpy as np
    if cname == "zstd" and zstd_fallback():
        n = int(np.prod(shape))
        return np.frombuffer(decode_chunk(chunk, dtype), dtype)[:n].reshape(shape)
    import shutil
    import tempfile
    import h5py
    d = tempfile.mkdtemp(prefix="sbz_h5dec_")
    try:
        path = os.path.join(d, "chunk.h5")
        with h5py.File(path, "w") as f:
            ds = f.create_dataset("d", shape=shape, dtype=dtype, chunks=shape,
                                  **bitshuffle_filter(nelems, cname))
            write_chunk(ds, (0,) * len(shape), chunk)
        with h5py.File(path, "r") as f:
            return f["d"][()]
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ------------------------------------------------------------------ decode_chunk
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def _decode_chunk_py(chunk, dtype):
    """One bitshuffle-LZ4 or -zstd chunk (filter 32008: BE uint64 total bytes, BE uint32
    block bytes, per block a BE uint32 size and an LZ4 block or a zstd frame, then the
    raw tail) to its bytes, with lz4_compat / zstd_compat and bshuf_compat."""
    import struct
    import numpy as np
    from bshuf_compat import bitshuffle, _blocks
    e = np.dtype(dtype).itemsize
    total, block_bytes = struct.unpack_from(">QI", chunk, 0)
    if total % e or block_bytes % e:
        raise ValueError("decode_chunk: %d / %d bytes are not whole %d-byte elements"
                         % (total, block_bytes, e))
    bs = block_bytes // e
    blocks, tail = _blocks(total // e, bs)
    out, pos = [], 12
    for _, n in blocks:
        c = struct.unpack_from(">I", chunk, pos)[0]
        blk = chunk[pos + 4:pos + 4 + c]
        if len(blk) != c:
            raise ValueError("decode_chunk: block record past the end of the chunk")
        if blk[:4] == ZSTD_MAGIC:
            from zstd_compat import zstd
            d = zstd.decompress(blk)
        else:
            from lz4_compat import lz4_block
            d = lz4_block.decompress(blk, uncompressed_size=n * e)
        if len(d) != n * e:
            raise ValueError("decode_chunk: a block decoded to %d bytes, not %d" % (len(d), n * e))
        out.append(d)
        pos += 4 + c
    rest = chunk[pos:]
    if len(rest) != total - tail * e:
        raise ValueError("decode_chunk: raw tail of %d bytes, want %d" % (len(rest), total - tail * e))
    t = np.frombuffer(b"".join(out) + rest, dtype=np.dtype(dtype).newbyteorder("="))
    return bitshuffle.bitunshuffle(t, bs).tobytes()


def decode_chunk(chunk, dtype):
    """The decoded bytes of one bitshuffle-LZ4/-zstd HDF5 chunk, on the CPU and on any
    Python: bslz4_to_sparse.decompress where it imports (0.0.23 decodes zstd on Python 2
    too), else lz4_compat / zstd_compat with bshuf_compat. The reference decoder for
    chunks a test did not write itself, where hdf5plugin has no zstd (Python 2).
    SLABITZ_DECODE_BACKPORT=1 forces the second."""
    import os
    import numpy as np
    chunk = chunk if isinstance(chunk, bytes) else bytes(bytearray(chunk))
    if os.environ.get("SLABITZ_DECODE_BACKPORT") != "1":
        try:
            import bslz4_to_sparse
        except ImportError:
            bslz4_to_sparse = None
        if bslz4_to_sparse is not None and hasattr(bslz4_to_sparse, "decompress"):
            return bslz4_to_sparse.decompress([chunk], np.dtype(dtype)).tobytes()
    return _decode_chunk_py(chunk, dtype)


def read_dataset(ds, frames=None):
    """ds[()], or ds[frames] for an int or a step-1 slice on the first axis; where
    hdf5plugin cannot decode it (bitshuffle-zstd on Python 2) the same array assembled from
    decode_chunk of the chunks it covers."""
    if 32008 not in _filter_ids(ds) or not zstd_fallback():
        return ds[()] if frames is None else ds[frames]
    import numpy as np
    if frames is None:
        lo, hi = 0, ds.shape[0]
    elif isinstance(frames, slice):
        lo, hi, step = frames.indices(ds.shape[0])
        if step != 1:
            raise ValueError("read_dataset: only step-1 slices")
        hi = max(hi, lo)
    else:
        lo = int(frames) + (ds.shape[0] if int(frames) < 0 else 0)
        if not 0 <= lo < ds.shape[0]:
            raise IndexError("read_dataset: frame %d of %d" % (frames, ds.shape[0]))
        hi = lo + 1
    out = np.empty((hi - lo,) + tuple(ds.shape[1:]), dtype=ds.dtype)
    c0 = ds.chunks[0]
    for off in chunk_coords(ds):
        if off[0] + c0 <= lo or off[0] >= hi:
            continue
        part = decoded_chunk_part(ds, off, decode_chunk(read_chunk(ds, off), ds.dtype))
        sl = chunk_slices(ds, off)
        a, b = max(sl[0].start, lo), min(sl[0].stop, hi)
        out[(slice(a - lo, b - lo),) + sl[1:]] = part[a - sl[0].start:b - sl[0].start]
    if frames is not None and not isinstance(frames, slice):
        return out[0]
    return out


def _filter_ids(ds):
    plist = ds.id.get_create_plist()
    return [plist.get_filter(i)[0] for i in range(plist.get_nfilters())]


def chunk_slices(ds, off):
    """The part of the dataset the chunk at `off` covers (edge chunks are clipped)."""
    return tuple(slice(o, min(o + c, s)) for o, c, s in zip(off, ds.chunks, ds.shape))


def decoded_chunk_part(ds, off, decoded):
    """The decoded bytes of a whole (padded) chunk, as the array of the part of the
    dataset it covers."""
    import numpy as np
    a = np.frombuffer(decoded, dtype=ds.dtype).reshape(ds.chunks)
    return a[tuple(slice(0, s.stop - s.start) for s in chunk_slices(ds, off))]


# ------------------------------------------------------------ the py27 fixture
def fixture_dir():
    """Where the Python 3 fixture for Python 2 runs lives: SLABITZ_PY27_FIXTURES, else
    build/py27_fixtures in this checkout."""
    import os
    d = os.environ.get("SLABITZ_PY27_FIXTURES")
    if d:
        return d
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "build", "py27_fixtures")


def _fixture_path(key):
    import os
    import re
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", key)
    return os.path.join(fixture_dir(), safe + ".h5")


def recording():
    """True while tests/make_py27_fixtures.py writes the fixture (Python 3)."""
    import os
    return os.environ.get("SLABITZ_PY27_FIXTURES_WRITE") == "1"


def bshuf_zstd_chunks(key, data, chunks, nelems=0, clevel=None):
    """Write `data` as a bitshuffle-zstd dataset (chunk shape `chunks`, `nelems` per
    block, hdf5plugin's clevel if given) and return (raw chunks in C order over the chunk
    grid, the data as an array).

    With hdf5plugin-zstd (Python 3) it writes with hdf5plugin, in memory; while the
    fixture is recorded it also stores both under `key`. Without it (Python 2) it reads
    them back from the fixture, `data` unused: a test takes the returned array as its
    reference (Python 2's random numbers differ). A missing fixture raises IOError: a
    failure, never a skip."""
    import h5py
    import numpy as np
    if not zstd_fallback():
        import hdf5plugin  # noqa: F401  (registers the filters)
        a = np.ascontiguousarray(data)
        with h5py.File("bshuf_zstd_%d.h5" % id(a), "w", driver="core", backing_store=False) as f:
            ds = f.create_dataset("d", data=a, chunks=tuple(chunks),
                                  **bitshuffle_filter(nelems, "zstd", clevel))
            coords = _grid_coords(ds)
            raws = [read_chunk(ds.id, c) for c in coords]
        if recording():
            _write_fixture(key, a, raws, coords, chunks, nelems, clevel)
        return raws, a
    path = _fixture_path(key)
    try:
        f = h5py.File(path, "r")
    except (IOError, OSError):
        raise IOError("py27 fixture %s missing (%s): run python3 tests/make_py27_fixtures.py"
                      % (key, path))
    with f:
        a = f["data"][()]
        blob = f["blob"][()].tobytes()
        lengths = f["lengths"][()]
        if tuple(f.attrs["chunks"]) != tuple(chunks) or int(f.attrs["nelems"]) != nelems:
            raise IOError("py27 fixture %s was written for other parameters: rerun "
                          "tests/make_py27_fixtures.py" % key)
    if data is not None:
        d = np.asarray(data)
        if d.shape != a.shape or d.dtype != a.dtype:
            raise IOError("py27 fixture %s holds %s %s, the test asks for %s %s: rerun "
                          "tests/make_py27_fixtures.py" % (key, a.shape, a.dtype, d.shape, d.dtype))
    raws, pos = [], 0
    for n in lengths:
        raws.append(blob[pos:pos + int(n)])
        pos += int(n)
    return raws, a


def _write_fixture(key, a, raws, coords, chunks, nelems, clevel):
    import os
    import h5py
    import numpy as np
    path = _fixture_path(key)
    d = os.path.dirname(path)
    if not os.path.isdir(d):
        os.makedirs(d)
    with h5py.File(path, "w", libver=("earliest", "v108")) as f:
        f["data"] = a                                    # plain (unfiltered) datasets only
        f["blob"] = np.frombuffer(b"".join(raws), dtype=np.uint8)
        f["lengths"] = np.array([len(r) for r in raws], dtype=np.int64)
        f["coords"] = np.array(coords, dtype=np.int64)
        f.attrs["chunks"] = np.array(chunks, dtype=np.int64)
        f.attrs["nelems"] = nelems
        f.attrs["clevel"] = -1 if clevel is None else clevel
        f.attrs["key"] = key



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
