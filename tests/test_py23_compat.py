"""tests/bshuf_compat.py and tests/h5compat.py (T29b), on any Python from 2.7.

    python tests/test_py23_compat.py                  (also run by pytest)
    python3 tests/test_py23_compat.py --write-fixture (Python 3 stack: rewrites
                                                       tests/data/h5compat/)

- The bshuf_compat backport against the bitshuffle package (where it imports: Python 3),
  else against its own inverse and the LZ4 round trip.
- read_chunk / chunk_coords on a committed file, against the chunk bytes Python 3 read
  (tests/data/h5compat/chunks.txt): on Python 2.7 this is H5Dread_chunk through ctypes
  (h5py 2.10's read_direct_chunk returns the repr text of an array there).
"""
from __future__ import print_function, division

import hashlib
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bshuf_compat  # noqa: E402
import h5compat  # noqa: E402
from lz4_compat import lz4_block  # noqa: E402

FIXTURE = os.path.join(HERE, "data", "h5compat")
B = bshuf_compat.Backport()

DTYPES = (np.uint8, np.uint16, np.uint32, np.uint64)
# lengths: with and without a raw tail (n % 8), and with a partial last block
LENGTHS = (0, 5, 8, 64, 1000, 1003, 4096, 8192 + 13, 40000 + 7)
BLOCKS = (0, 4096, 8, 1000, 1024 + 8)          # 1000 and 1032: not powers of two


def _data(n, dt, seed):
    rng = np.random.RandomState(seed)
    # small values (high bit planes empty, as in detector data) mixed with full range
    a = rng.randint(0, 50, size=n).astype(dt)
    full = rng.randint(0, 256, size=n * np.dtype(dt).itemsize).astype(np.uint8).view(dt)
    a[::7] = full[::7]
    return a


def _lz4_blocks(c, nelem, elem_size, bs):
    """Decode compress_lz4 output (per block: BE uint32 size + LZ4 block; then the raw
    tail) back to the transposed bytes."""
    if not isinstance(c, bytes):
        c = np.asarray(c, dtype=np.uint8).tobytes()
    blocks, tail = bshuf_compat._blocks(nelem, bshuf_compat._block_size(bs, elem_size))
    out, pos = [], 0
    for _, n in blocks:
        k = struct.unpack_from(">I", c, pos)[0]
        out.append(lz4_block.decompress(c[pos + 4:pos + 4 + k], uncompressed_size=n * elem_size))
        pos += 4 + k
    rest = c[pos:]
    assert len(rest) == (nelem - tail) * elem_size, (len(rest), nelem, tail)
    return b"".join(out), rest


def test_bshuf_backport():
    try:
        import bitshuffle as pkg
    except ImportError:
        pkg = None
    print("bshuf_compat selected: %s; package: %s" % (
        bshuf_compat.BACKEND, "yes" if pkg is not None else "no (round trips only)"))
    compared = cases = 0
    for dt in DTYPES:
        for n in LENGTHS:
            for bs in BLOCKS:
                a = _data(n, dt, n * 7 + bs)
                t = B.bitshuffle(a, bs)
                assert t.dtype == a.dtype and t.shape == a.shape
                u = B.bitunshuffle(t, bs)
                assert u.tobytes() == a.tobytes(), (dt, n, bs)
                c = B.compress_lz4(a, bs)
                assert c.dtype == np.uint8
                shuf, rest = _lz4_blocks(c, n, a.itemsize, bs)
                assert shuf + rest == t.tobytes(), (dt, n, bs)
                compared += 2 * a.nbytes + c.size
                if pkg is not None:
                    pt = pkg.bitshuffle(a, bs)
                    assert pt.tobytes() == t.tobytes(), ("bitshuffle", dt, n, bs)
                    assert pkg.bitunshuffle(pt, bs).tobytes() == a.tobytes()
                    assert B.bitunshuffle(pt, bs).tobytes() == a.tobytes()
                    pc = np.asarray(pkg.compress_lz4(a, bs)).tobytes()
                    # LZ4 blocks may differ between liblz4 versions: compare what they decode to
                    assert _lz4_blocks(pc, n, a.itemsize, bs) == (shuf, rest), ("lz4", dt, n, bs)
                    compared += 2 * t.nbytes + len(pc)
                cases += 1
    a = _data(64, np.uint16, 1).reshape(4, 16)
    assert B.bitshuffle(a, 8).shape == (4, 16)
    for bad in (4, 12, -8):
        try:
            B.bitshuffle(_data(64, np.uint16, 2), bad)
        except RuntimeError:
            pass
        else:
            raise AssertionError("block size %d accepted" % bad)
    if pkg is not None:
        try:
            pkg.bitshuffle(_data(64, np.uint16, 2), 12)
        except RuntimeError:
            pass
        else:
            raise AssertionError("package accepted block size 12")
    assert bshuf_compat.default_block_size(1) == 8192
    assert bshuf_compat.default_block_size(2) == 4096
    assert bshuf_compat.default_block_size(8) == 1024
    assert bshuf_compat.default_block_size(128) == 128
    print("bshuf_compat: %d cases, compared bytes: %d" % (cases, compared))
    assert cases > 0 and compared > 0


def _fixture_datasets():
    rng = np.random.RandomState(29)
    lz4 = (rng.poisson(3.0, size=(5, 40, 24)) + (rng.rand(5, 40, 24) < 0.01) * 4000).astype(np.uint16)
    zstd = (rng.poisson(1.0, size=(3, 32, 16)) * 1000).astype(np.uint32)
    raw = rng.randint(0, 256, size=(3, 100)).astype(np.uint8)
    return [("lz4_u16", lz4, (1, 20, 24), "lz4"),
            ("zstd_u32", zstd, (1, 32, 16), "zstd"),
            ("none_u8", raw, (1, 100), None)]


def write_fixture():
    import h5py
    if not os.path.isdir(FIXTURE):
        os.makedirs(FIXTURE)
    lines = []
    with h5py.File(os.path.join(FIXTURE, "chunks.h5"), "w", libver=("earliest", "v108")) as f:
        for name, data, chunks, cname in _fixture_datasets():
            kw = h5compat.bitshuffle_filter(0, cname) if cname else {}
            ds = f.create_dataset(name, data=data, chunks=chunks, **kw)
            if cname:
                f[name + "_plain"] = data   # unfiltered copy: the reference on any stack
            for off in h5compat.chunk_coords(ds):
                raw = h5compat.read_chunk(ds.id, off)
                lines.append("%s %s %d %s" % (name, ",".join(str(v) for v in off), len(raw),
                                               hashlib.sha256(raw).hexdigest()))
    with open(os.path.join(FIXTURE, "chunks.txt"), "w") as f:
        f.write("# written by tests/test_py23_compat.py --write-fixture under Python 3\n")
        f.write("# dataset chunk_offset nbytes sha256 (read_direct_chunk bytes)\n")
        f.write("\n".join(lines) + "\n")
    print("wrote %d chunks to %s" % (len(lines), FIXTURE))


def _decode_bslz4(chunk, dtype):
    """A bitshuffle-LZ4 HDF5 chunk (BE uint64 total bytes, BE uint32 block bytes, then
    compress_lz4's blocks) to its bytes, with lz4_compat and the backport."""
    total, block_bytes = struct.unpack_from(">QI", chunk, 0)
    e = np.dtype(dtype).itemsize
    shuf, rest = _lz4_blocks(np.frombuffer(chunk[12:], np.uint8), total // e, e, block_bytes // e)
    t = np.frombuffer(shuf + rest, dtype=dtype)
    return B.bitunshuffle(t, block_bytes // e).tobytes()


def test_read_chunk_fixture():
    import h5py
    want = {}
    with open(os.path.join(FIXTURE, "chunks.txt")) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            name, off, n, digest = line.split()
            want[(name, tuple(int(v) for v in off.split(",")))] = (int(n), digest)
    got = {}
    decoded = [0]
    with h5py.File(os.path.join(FIXTURE, "chunks.h5"), "r") as f:
        for name in f:
            if name.endswith("_plain"):
                continue
            ds = f[name]
            coords = h5compat.chunk_coords(ds)
            grid = sorted(h5compat._grid_coords(ds))
            assert sorted(coords) == grid, (name, coords, grid)
            for off in coords:
                raw = h5compat.read_chunk(ds.id, off)
                assert isinstance(raw, bytes)
                got[(name, off)] = (len(raw), hashlib.sha256(raw).hexdigest())
            if name == "none_u8":     # unfiltered: the chunk is the data
                assert h5compat.read_chunk(ds, (1, 0)) == ds[1:2].tobytes()
            if name == "lz4_u16":     # decode one chunk here; the filter decodes on every stack
                assert _decode_bslz4(h5compat.read_chunk(ds, (4, 20, 0)), ds.dtype) == \
                    ds[4:5, 20:40, :].tobytes()
            if name + "_plain" in f:  # decode_chunk on every chunk, zstd too, any Python
                plain = f[name + "_plain"][()]
                for off in coords:
                    sl = tuple(slice(o, o + c) for o, c in zip(off, ds.chunks))
                    dec = h5compat.decode_chunk(h5compat.read_chunk(ds, off), ds.dtype)
                    assert dec == np.ascontiguousarray(plain[sl]).tobytes(), (name, off)
                    decoded[0] += len(dec)
    assert got == want, sorted(set(got.items()) ^ set(want.items()))[:4]
    print("read_chunk: %d chunks, %d bytes compared (sha256); decode_chunk: %d bytes compared"
          % (len(got), sum(n for n, _ in got.values()), decoded[0]))
    assert len(got) > 0 and decoded[0] > 0


def test_decode_chunk_vs_hdf5plugin():
    """decode_chunk (each backend) against hdf5plugin, where hdf5plugin has zstd."""
    import h5py
    if not h5compat.h5_zstd_ok():
        print("decode_chunk vs hdf5plugin: no hdf5plugin-zstd here (the fixture test covers it)")
        return
    rng = np.random.RandomState(3)
    compared = 0
    old = os.environ.get("SLABITZ_DECODE_BACKPORT")
    try:
        for backport in ("1", "0"):
            os.environ["SLABITZ_DECODE_BACKPORT"] = backport
            for dt in DTYPES:
                for n, nel in ((1, 0), (7, 0), (5000, 0), (40003, 1000), (70000, 2048 + 8)):
                    a = (rng.poisson(4, n) + (rng.rand(n) < 0.02) * 120).astype(dt)
                    for cname in ("lz4", "zstd"):
                        with h5py.File("dc.h5", "w", driver="core", backing_store=False) as f:
                            ds = f.create_dataset("d", data=a, chunks=(n,),
                                                  **h5compat.bitshuffle_filter(nel, cname))
                            got = h5compat.decode_chunk(h5compat.read_chunk(ds, (0,)), dt)
                            assert got == a.tobytes(), (backport, dt, n, nel, cname)
                            compared += len(got)
    finally:
        if old is None:
            os.environ.pop("SLABITZ_DECODE_BACKPORT", None)
        else:
            os.environ["SLABITZ_DECODE_BACKPORT"] = old
    print("decode_chunk vs hdf5plugin: %d bytes compared" % compared)
    assert compared > 0


def test_bshuf_zstd_fixture_roundtrip():
    """bshuf_zstd_chunks: record (Python 3, hdf5plugin-zstd), then replay as Python 2 does."""
    if not h5compat.h5_zstd_ok():
        print("bshuf_zstd_chunks: no hdf5plugin-zstd here: replay only (the suite covers it)")
        return
    import tempfile
    import shutil
    d = tempfile.mkdtemp(prefix="sbz_fixture_")
    env = dict(os.environ)
    ok_fn = h5compat.h5_zstd_ok
    try:
        os.environ["SLABITZ_PY27_FIXTURES"] = d
        os.environ["SLABITZ_PY27_FIXTURES_WRITE"] = "1"
        a = (np.arange(30011) % 251).astype(np.uint16)
        raws, ref = h5compat.bshuf_zstd_chunks("t/case 1", a, (10000,), 0)
        assert len(raws) == 4 and ref.tobytes() == a.tobytes()
        os.environ.pop("SLABITZ_PY27_FIXTURES_WRITE")
        h5compat.h5_zstd_ok = lambda: False         # as on Python 2
        raws2, ref2 = h5compat.bshuf_zstd_chunks("t/case 1", None, (10000,), 0)
        assert raws2 == raws and ref2.tobytes() == a.tobytes() and ref2.dtype == a.dtype
        for k, r in enumerate(raws2):
            want = a[k * 10000:(k + 1) * 10000].tobytes()   # HDF5 pads the last chunk
            assert h5compat.decode_chunk(r, ref2.dtype)[:len(want)] == want, k
        try:
            h5compat.bshuf_zstd_chunks("t/absent", None, (10000,), 0)
        except IOError:
            pass
        else:
            raise AssertionError("a missing fixture did not fail")
        try:
            h5compat.bshuf_zstd_chunks("t/case 1", None, (5000,), 0)
        except IOError:
            pass
        else:
            raise AssertionError("a fixture for other parameters was accepted")
    finally:
        h5compat.h5_zstd_ok = ok_fn
        os.environ.clear()
        os.environ.update(env)
        shutil.rmtree(d, ignore_errors=True)
    print("bshuf_zstd_chunks: recorded, replayed, %d chunks compared" % len(raws))


def test_write_chunk():
    """write_chunk then read_chunk and h5py's own read of LZ4 chunks, on any Python
    (h5py 2.10's write_direct_chunk stores nothing on 2.7)."""
    import h5py
    a = (np.arange(3000) % 300).astype(np.uint16)
    with h5py.File("wc.h5", "w", driver="core", backing_store=False) as f:
        src = f.create_dataset("src", data=a, chunks=(3000,), **h5compat.bitshuffle_filter(0, "lz4"))
        lz4 = h5compat.read_chunk(src, (0,))
        ds = f.create_dataset("d", shape=(2, 3000), dtype=np.uint16, chunks=(1, 3000),
                              **h5compat.bitshuffle_filter(0, "lz4"))
        h5compat.write_chunk(ds, (1, 0), lz4)
        h5compat.write_chunk(ds.id, (0, 0), lz4)
        assert h5compat.read_chunk(ds, (1, 0)) == lz4
        assert ds[1].tobytes() == a.tobytes() and ds[0].tobytes() == a.tobytes()
        h5compat.write_chunk(ds, (0, 0), bytearray(lz4))       # any bytes-like
        assert ds[0].tobytes() == a.tobytes()
    print("write_chunk: %d bytes compared" % (3 * a.nbytes))


def test_bitshuffle_filter():
    kw = h5compat.bitshuffle_filter(0, "lz4")
    assert kw["compression"] == 32008, kw
    if h5compat.h5_zstd_ok():
        assert h5compat.bitshuffle_filter(0, "zstd")["compression"] == 32008
    else:
        try:
            h5compat.bitshuffle_filter(0, "zstd")
        except RuntimeError:
            pass
        else:
            raise AssertionError("zstd filter given without zstd support")
        assert h5compat.not_run_allowed(), "no hdf5plugin-zstd under Python 3"


if __name__ == "__main__":
    if "--write-fixture" in sys.argv:
        write_fixture()
        sys.exit(0)
    test_bshuf_backport()
    test_read_chunk_fixture()
    test_decode_chunk_vs_hdf5plugin()
    test_bshuf_zstd_fixture_roundtrip()
    test_write_chunk()
    test_bitshuffle_filter()
    print("PASS")
