#!/usr/bin/env python3
"""T14: Python package `slabitz` test suite."""
from __future__ import print_function, division

import ctypes
import glob
import hashlib
import json
import os
import struct
import sys
import time

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# SLABITZ_TEST_INSTALLED=1: test the installed package, not the checkout's ./slabitz
INSTALLED = os.environ.get("SLABITZ_TEST_INSTALLED") == "1"
if INSTALLED:
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != ROOT]
elif ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from py23 import perf_counter, default_rng, as_bytes, run  # noqa: E402
from h5compat import read_chunk, zstd_fallback, decode_chunk, hdf5plugin_decode  # noqa: E402
from paths import examples as paths_examples  # noqa: E402

import slabitz  # noqa: E402
try:
    from slabitz import _backend_drv as drv  # noqa: E402
except ImportError:
    drv = None
from run_bshuf_chain import find_chunked  # noqa: E402
from outcome import require_data  # noqa: E402

PAC_DIR = os.path.join(ROOT, "data", "pac")
# zeros behind chunks uploaded for decode_device: the zstd decoder may read 64 bytes
# past the last chunk, and decode_device checks src has them
ZSTD_SLACK = b"\0" * 64
_DTYPE_BY_ELEM = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}

REAL_FILES = [
    ("silicon_lz4.h5", slabitz.LZ4, 16),
    ("ceo2_lz4.h5", slabitz.LZ4, 16),
    ("silicon_u16_zstd2_256k.h5", slabitz.ZSTD, 16),
    ("ceo2_u32_zstd2_256k.h5", slabitz.ZSTD, 16),
]


def _load_pac_fixtures():
    cases = []
    for jpath in sorted(glob.glob(os.path.join(PAC_DIR, "*.json"))):
        with open(jpath) as fh:
            meta = json.load(fh)
        stem = jpath[:-5]
        with open(stem + ".index") as fh:
            idx = json.load(fh)
        with open(stem + ".chunk.bin", "rb") as fh:
            blob = fh.read()
        chunks = [blob[e["offset"] : e["offset"] + e["length"]] for e in idx]
        cases.append((meta, idx, blob, chunks))
    assert len(cases) >= 7, "expected >= 7 pac fixtures in %s" % PAC_DIR
    return cases


def _read_real_chunks(fname, limit):
    examples = paths_examples()
    path = os.path.join(examples, fname) if examples else ""
    if not path or not os.path.isfile(path):
        if require_data():
            pytest.fail("required example file missing: %s" % (path or fname))
        print("skip %s: missing (set SLABITZ_EXAMPLES)" % fname)
        pytest.skip("missing example data %s" % fname)

    with h5py.File(path, "r") as f:
        ds = find_chunked(f)
        n = min(limit, ds.shape[0])
        frame_shape = ds.shape[1:]
        dtype = ds.dtype
        raw_chunks = []
        for i in range(n):
            buf = read_chunk(ds.id, (i,) + (0,) * (ds.ndim - 1))
            raw_chunks.append(as_bytes(buf))
        if not zstd_fallback():
            ref = np.asarray(ds[:n])
        else:  # T29b: Python 2 (no hdf5plugin-zstd): the CPU reference decoder
            ref = np.frombuffer(b"".join(decode_chunk(c, dtype) for c in raw_chunks),
                                dtype).reshape((n,) + tuple(frame_shape))
    return raw_chunks, dtype, frame_shape, ref


def _pack_chunks(chunks):
    lens = np.array([len(c) for c in chunks], dtype=np.uint64)
    offs = np.zeros(len(chunks), dtype=np.uint64)
    if len(chunks) > 1:
        np.cumsum(lens[:-1], out=offs[1:])
    buf = b"".join(chunks)
    return buf, offs, lens


def _make_zstd_dict_chunk(frame_bytes, block_bytes=8192):
    """Build a bitshuffle-zstd chunk whose first block has Dictionary_ID_flag=1."""
    # ZSTD magic + FHD (Single_Segment=1, FCS=1 -> 2 bytes, Dictionary_ID_flag=1 -> 1 byte DID)
    # FHD byte: FCS_flag=1 (bits 6-7 = 0x40), Single_Segment=1 (0x20), DictID=1 (0x01) -> 0x61
    # DID = 1 byte (0x01), FCS = 2 bytes (block_bytes - 256), raw block header (3 bytes)
    zframe = b"\x28\xb5\x2f\xfd\x61\x01\x00\x00\x00\x00\x00"
    hdr = struct.pack(">QI", frame_bytes, block_bytes)
    blk = struct.pack(">I", len(zframe)) + zframe
    return hdr + blk


def test_which_package():
    """The package under test: the installed one under SLABITZ_TEST_INSTALLED=1."""
    here = os.path.realpath(slabitz.__file__)
    in_checkout = here.startswith(os.path.realpath(os.path.join(ROOT, "slabitz")) + os.sep)
    assert in_checkout != INSTALLED, here
    if INSTALLED:
        assert not os.path.exists(os.path.join(os.path.dirname(here), "loader.py"))
    print("testing %s" % here)


def test_codec_and_geom():
    assert slabitz.version() == slabitz.__version__
    cases = _load_pac_fixtures()
    for meta, _idx, _blob, chunks in cases:
        want_codec = slabitz.ZSTD if meta["codec"] == "zstd" else slabitz.LZ4
        dt = _DTYPE_BY_ELEM[meta["elem_size"]]
        for c in chunks:
            assert slabitz.codec_of_chunk(c) == want_codec
            g = slabitz.geom_from_chunk(c, dt)
            assert g.elem_size == meta["elem_size"]
            assert g.chunk_bytes > 0
            assert g.block_bytes % (8 * g.elem_size) == 0

    with pytest.raises(ValueError):
        slabitz.codec_of_chunk(b"\x00" * 10)
    with pytest.raises(ValueError):
        slabitz.geom_from_chunk(b"\x00" * 8, np.uint16)


@pytest.mark.gpu
def test_pac_fixtures_decode_and_device():
    cases = _load_pac_fixtures()
    total_compared = 0
    with slabitz.Decoder(device=0) as dec:
        for meta, idx, blob, chunks in cases:
            want_codec = slabitz.ZSTD if meta["codec"] == "zstd" else slabitz.LZ4
            dt = np.dtype(_DTYPE_BY_ELEM[meta["elem_size"]])
            geom = slabitz.geom_from_chunk(chunks[0], dt)
            n = len(chunks)
            npix = geom.chunk_bytes // geom.elem_size

            # 1) decode() from list of chunks
            out, err = dec.decode(chunks, want_codec, dt, (npix,))
            dec.wait()
            assert (err.get() == 0).all()
            arr = out.get()
            assert arr.shape == (n, npix)
            assert arr.dtype == dt
            for i, fmeta in enumerate(meta["frames"]):
                got_sha = hashlib.sha256(arr[i].tobytes()).hexdigest()
                assert got_sha == fmeta["sha256"], "%s frame %d sha mismatch" % (meta["case"], i)
                total_compared += arr[i].nbytes

            # 2) decode() from (buf, offsets, lengths)
            offs = [e["offset"] for e in idx]
            lens = [e["length"] for e in idx]
            out2, err2 = dec.decode(blob, want_codec, dt, (npix,), offsets=offs, lengths=lens)
            dec.wait()
            assert (err2.get() == 0).all()
            assert np.array_equal(out2.get(), arr)
            total_compared += arr.nbytes

            # 3) decode_device()
            d_src = drv.asarray(np.frombuffer(blob + ZSTD_SLACK, dtype=np.uint8))
            d_out = drv.empty((n, npix), dt)
            d_err = drv.empty((n,), np.int32)
            dec.decode_device(d_src, offs, lens, d_out, codec=want_codec, geom=geom, err=d_err)
            dec.wait()
            assert (d_err.get() == 0).all()
            assert np.array_equal(d_out.get(), arr)
            total_compared += arr.nbytes

    assert total_compared > 0
    print("pac_fixtures compared=%d bytes" % total_compared)


@pytest.mark.gpu
@pytest.mark.parametrize("fname,want_codec,limit", REAL_FILES)
def test_real_files_decode_and_device(fname, want_codec, limit):
    chunks, dt, frame_shape, ref = _read_real_chunks(fname, limit)
    n = len(chunks)
    assert slabitz.codec_of_chunk(chunks[0]) == want_codec
    geom = slabitz.geom_from_chunk(chunks[0], dt)
    compared = 0

    with slabitz.Decoder(device=0) as dec:
        # 1) decode() with allocated output
        out, err = dec.decode(chunks, want_codec, dt, frame_shape)
        dec.wait()
        assert (err.get() == 0).all()
        got = out.get()
        assert np.array_equal(got, ref)
        compared += ref.nbytes

        # 2) decode() with caller-owned out
        out_user = drv.empty((n,) + frame_shape, dt)
        out_ret, err2 = dec.decode(chunks, want_codec, dt, frame_shape, out=out_user)
        dec.wait()
        assert out_ret is out_user
        assert (err2.get() == 0).all()
        assert np.array_equal(out_user.get(), ref)
        compared += ref.nbytes

        # 3) decode_device() packed & strided
        blob, offs, lens = _pack_chunks(chunks)
        d_src = drv.asarray(np.frombuffer(blob + ZSTD_SLACK, dtype=np.uint8))
        d_out = drv.empty((n,) + frame_shape, dt)
        d_err = drv.empty((n,), np.int32)
        dec.decode_device(d_src, offs, lens, d_out, codec=want_codec, geom=geom, err=d_err)
        dec.wait()
        assert (d_err.get() == 0).all()
        assert np.array_equal(d_out.get(), ref)
        compared += ref.nbytes

        # Strided output (frame_bytes + 4096)
        stride_bytes = geom.chunk_bytes + 4096
        stride_elems = stride_bytes // dt.itemsize
        d_strided = drv.empty((n, stride_elems), dt)
        dec.decode_device(
            d_src, offs, lens, d_strided, codec=want_codec, geom=geom, stride=stride_bytes, err=d_err
        )
        dec.wait()
        assert (d_err.get() == 0).all()
        got_s = d_strided.get()[:, : ref[0].size].reshape(ref.shape)
        assert np.array_equal(got_s, ref)
        compared += ref.nbytes

    assert compared > 0
    print("%s compared=%d bytes" % (fname, compared))


@pytest.mark.gpu
def test_corrupt_and_unsupported():
    cases = _load_pac_fixtures()
    zstd_case = [c for c in cases if c[0]["case"] == "silicon_u16_zstd_mask0"][0]
    meta, _idx, _blob, chunks = zstd_case
    dt = np.uint16
    geom = slabitz.geom_from_chunk(chunks[0], dt)
    npix = geom.chunk_bytes // geom.elem_size

    # Corrupt middle chunk (index 1) while keeping 0 and 2 intact
    bad_chunk = bytearray(chunks[1])
    bad_chunk[16:] = b"\xff" * (len(bad_chunk) - 16)
    mixed = [chunks[0], bytes(bytearray(bad_chunk)), chunks[2]]

    with slabitz.Decoder(device=0) as dec:
        out, err = dec.decode(mixed, slabitz.ZSTD, dt, (npix,))
        with pytest.raises(slabitz.CorruptChunk) as exc_info:
            dec.wait()
        assert 1 in exc_info.value.indices
        err_arr = err.get()
        assert err_arr[0] == 0 and err_arr[1] != 0 and err_arr[2] == 0
        arr = out.get()
        assert hashlib.sha256(arr[0].tobytes()).hexdigest() == meta["frames"][0]["sha256"]
        assert hashlib.sha256(arr[2].tobytes()).hexdigest() == meta["frames"][2]["sha256"]

        # Unsupported zstd feature (dictionary ID)
        unsup_chunk = _make_zstd_dict_chunk(geom.block_bytes, geom.block_bytes)
        _out2, _err2 = dec.decode([unsup_chunk], slabitz.ZSTD, dt, (geom.block_bytes // geom.elem_size,))
        with pytest.raises(slabitz.Unsupported) as exc_u:
            dec.wait()
        assert 0 in exc_u.value.indices


@pytest.mark.gpu
def test_hot_path_zero_allocs():
    cases = _load_pac_fixtures()
    by_name = {m["case"]: (m, c) for m, _i, _b, c in cases}

    with slabitz.Decoder(device=0) as dec:
        for case_name, codec in [
            ("silicon_u16_lz4", slabitz.LZ4),
            ("silicon_u16_zstd_mask0", slabitz.ZSTD),
        ]:
            meta, chunks = by_name[case_name]
            dt = np.dtype(_DTYPE_BY_ELEM[meta["elem_size"]])
            geom = slabitz.geom_from_chunk(chunks[0], dt)
            npix = geom.chunk_bytes // geom.elem_size
            blob, offs, lens = _pack_chunks(chunks)
            d_src = drv.asarray(np.frombuffer(blob + ZSTD_SLACK, dtype=np.uint8))
            d_out = drv.empty((len(chunks), npix), dt)
            d_err = drv.empty((len(chunks),), np.int32)
            stream = drv.Stream()

            # Warmup calls (initial scratch + zstd capacity adjustment on first wait)
            for _ in range(2):
                dec.decode_device(
                    d_src, offs, lens, d_out, codec=codec, geom=geom, err=d_err, stream=stream
                )
                dec.wait()
            allocs_after_warmup = dec.alloc_count

            for _ in range(100):
                dec.decode_device(
                    d_src, offs, lens, d_out, codec=codec, geom=geom, err=d_err, stream=stream
                )
            dec.wait()
            assert dec.alloc_count == allocs_after_warmup, (
                "%s alloc_count grew: %d -> %d" % (case_name, allocs_after_warmup, dec.alloc_count)
            )
            print("%s 100 calls alloc_count=%d (0 new)" % (case_name, allocs_after_warmup))


@pytest.mark.gpu
def test_non_blocking_driver():
    chunks, dt, frame_shape, ref = _read_real_chunks("silicon_u16_zstd2_256k.h5", 16)
    geom = slabitz.geom_from_chunk(chunks[0], dt)
    blob, offs, lens = _pack_chunks(chunks)
    d_src = drv.asarray(np.frombuffer(blob + ZSTD_SLACK, dtype=np.uint8))
    d_out = drv.empty((len(chunks),) + frame_shape, dt)
    d_err = drv.empty((len(chunks),), np.int32)
    stream = drv.Stream()
    cuStreamQuery = drv._sig("cuStreamQuery", drv._P)

    with slabitz.Decoder(device=0) as dec:
        # Warmup
        dec.decode_device(d_src, offs, lens, d_out, codec=slabitz.ZSTD, geom=geom, err=d_err, stream=stream)
        dec.wait()

        t0 = perf_counter()
        dec.decode_device(d_src, offs, lens, d_out, codec=slabitz.ZSTD, geom=geom, err=d_err, stream=stream)
        q_rc = cuStreamQuery(stream.handle)
        t_host = perf_counter() - t0
        dec.wait()
        t_total = perf_counter() - t0

        assert q_rc == 600, "expected CUDA_ERROR_NOT_READY (600) after 16-frame decode_device, got %d" % q_rc
        assert t_host < 0.25 * t_total, "host %.3f ms not << total %.3f ms" % (t_host * 1e3, t_total * 1e3)
        assert np.array_equal(d_out.get(), ref)
        print("driver non-blocking: host=%.3f ms total=%.3f ms (cuStreamQuery=%d)" % (t_host * 1e3, t_total * 1e3, q_rc))


@pytest.mark.gpu
def test_cupy_interop_and_non_blocking():
    try:
        import cupy as cp
    except ImportError:
        print("skip cupy interop/non-blocking test: cupy not installed")
        pytest.skip("cupy not installed")

    chunks, dt, frame_shape, ref = _read_real_chunks("silicon_u16_zstd2_256k.h5", 16)
    geom = slabitz.geom_from_chunk(chunks[0], dt)
    blob, offs, lens = _pack_chunks(chunks)

    with slabitz.Decoder(device=0) as dec:
        # __cuda_array_interface__ & __dlpack__ from decode()
        out, err = dec.decode(chunks, slabitz.ZSTD, dt, frame_shape)
        dec.wait()
        assert (err.get() == 0).all()
        cp_cai = cp.asarray(out)
        assert np.array_equal(cp.asnumpy(cp_cai), ref)
        cp_dlp = cp.from_dlpack(out)
        assert np.array_equal(cp.asnumpy(cp_dlp), ref)

        # decode_device on cupy stream: must return before GPU finishes
        d_src = cp.asarray(np.frombuffer(blob + ZSTD_SLACK, dtype=np.uint8))
        d_out = cp.empty((len(chunks),) + frame_shape, dtype=dt)
        d_err = cp.empty((len(chunks),), dtype=cp.int32)
        stream = cp.cuda.Stream(non_blocking=True)

        dec.decode_device(d_src, offs, lens, d_out, codec=slabitz.ZSTD, geom=geom, err=d_err, stream=stream)
        dec.wait()

        dec.decode_device(d_src, offs, lens, d_out, codec=slabitz.ZSTD, geom=geom, err=d_err, stream=stream)
        assert not stream.done, "cupy stream finished synchronously before wait()"
        dec.wait()
        assert (cp.asnumpy(d_err) == 0).all()
        assert np.array_equal(cp.asnumpy(d_out), ref)


@pytest.mark.gpu
def test_torch_interop():
    try:
        import torch
    except ImportError:
        print("skip torch interop test: torch not installed")
        pytest.skip("torch not installed")

    if not torch.cuda.is_available():
        print("skip torch interop test: torch CUDA unavailable")
        pytest.skip("torch CUDA unavailable")

    cases = _load_pac_fixtures()
    meta, _idx, _blob, chunks = cases[0]
    want_codec = slabitz.ZSTD if meta["codec"] == "zstd" else slabitz.LZ4
    dt = np.dtype(_DTYPE_BY_ELEM[meta["elem_size"]])
    geom = slabitz.geom_from_chunk(chunks[0], dt)
    npix = geom.chunk_bytes // geom.elem_size

    with slabitz.Decoder(device=0) as dec:
        out, err = dec.decode(chunks, want_codec, dt, (npix,))
        dec.wait()
        assert (err.get() == 0).all()
        t = torch.from_dlpack(out)
        assert np.array_equal(t.cpu().numpy(), out.get())


@pytest.mark.gpu
def test_corrupt_zstd_256k_batch_preserves_last_chunk():
    """Corrupt chunk in a multi-frame-per-chunk (256 kB) zstd batch must not drop trailing chunks."""
    for fname in ("silicon_u16_zstd2_256k.h5", "ceo2_u32_zstd2_256k.h5"):
        chunks, dt, frame_shape, ref = _read_real_chunks(fname, 4)
        geom = slabitz.geom_from_chunk(chunks[0], dt)
        for mode in ("magic", "len"):
            bad = bytearray(chunks[1])
            if mode == "magic":
                bad[16:20] = b"\x00\x00\x00\x00"
            else:
                bad[12:16] = struct.pack(">I", len(bad))
            mixed = [chunks[0], bytes(bytearray(bad)), chunks[2], chunks[3]]
            blob, offs, lens = _pack_chunks(mixed)

            with slabitz.Decoder(device=0) as dec:
                stream = drv.Stream()
                d_src = drv.asarray(np.frombuffer(blob + ZSTD_SLACK, dtype=np.uint8))
                d_out = drv.zeros((4,) + frame_shape, dt)
                d_err = drv.empty((4,), np.int32)
                dec.decode_device(
                    d_src, offs, lens, d_out, codec=slabitz.ZSTD, geom=geom, err=d_err, stream=stream
                )
                with pytest.raises(slabitz.CorruptChunk):
                    dec.wait()
                err = d_err.get()
                got = d_out.get()
            assert err.tolist() == [0, -5, 0, 0], (fname, mode, err.tolist())
            for idx in (0, 2, 3):
                assert np.array_equal(got[idx], ref[idx]), (fname, mode, idx)
        print("%s corrupt-batch regression (magic + len): d_err=[0, -5, 0, 0], frames 0/2/3 exact" % fname)


def _h5_decode_chunk(chunk_bytes, shape, dtype, codec, block_bytes):
    e = np.dtype(dtype).itemsize
    cname = "lz4" if codec == slabitz.LZ4 else "zstd"
    return hdf5plugin_decode(chunk_bytes, shape, dtype, cname, block_bytes // e)


@pytest.mark.gpu
def test_encode_python_api():
    rng = default_rng(1902)
    with slabitz.Decoder(device=0) as dec:
        # Independent hdf5plugin decode for single/batch, tails, constant, incompressible
        for cname, blk in ((slabitz.LZ4, 8192), (slabitz.ZSTD, 8192)):
            fr_tail = rng.integers(0, 200, size=(20005,), dtype=np.uint16)
            fr_const = np.full((16384,), 42, dtype=np.uint16)
            fr_incomp = rng.integers(0, 65536, size=(16384,), dtype=np.uint16)

            c_single = dec.encode(fr_tail, codec=cname, block_bytes=blk)
            got_single = _h5_decode_chunk(c_single, fr_tail.shape, fr_tail.dtype, cname, blk)
            assert np.array_equal(got_single, fr_tail)

            batch = [fr_const, fr_incomp]
            chunks = dec.encode(batch, codec=cname, block_bytes=blk)
            assert len(chunks) == 2
            for want, ch in zip(batch, chunks):
                got = _h5_decode_chunk(ch, want.shape, want.dtype, cname, blk)
                assert np.array_equal(got, want)

        # CF-06.1: reject bytes / bytearray / memoryview / str / non-ndarray items
        for bad in (b"1234", bytearray(b"1234"), memoryview(b"1234"), "1234", [b"1234"]):
            with pytest.raises(TypeError):
                dec.encode(bad)

        # CF-06.10: encode_bound raises ValueError on invalid args
        for args in ((3, 8192, 1, 16384), (2, 8192, 0, 16384), (2, 8192, -1, 16384), (2, 8192, 1, 0)):
            with pytest.raises(ValueError):
                slabitz.encode_bound(*args)

        # CF-06.2 & CF-06.3: encode_device raw dst without dst_capacity & short src
        d_src = drv.empty((1024,), np.uint16)
        d_dst = drv.empty((65536,), np.uint8)
        with pytest.raises(ValueError):
            dec.encode_device(d_src, d_dst.ptr, nframes=1, block_bytes=8192)
        with pytest.raises(ValueError):
            dec.encode_device(d_src, d_dst, nframes=2, frame_bytes=2048, block_bytes=8192)

        # CF-06.3: decode_device chunk span exceeding src
        d_csrc = drv.empty((64,), np.uint8)
        d_cout = drv.empty((1024,), np.uint16)
        geom = slabitz.Geom(2, 2048, 8192)
        with pytest.raises(ValueError):
            dec.decode_device(d_csrc, [0], [128], d_cout, codec=slabitz.ZSTD, geom=geom)


@pytest.mark.gpu
def test_python_stream_and_validation():
    cases = _load_pac_fixtures()
    meta, _idx, _blob, chunks = cases[0]
    want_codec = slabitz.ZSTD if meta["codec"] == "zstd" else slabitz.LZ4
    dt = np.dtype(_DTYPE_BY_ELEM[meta["elem_size"]])
    geom = slabitz.geom_from_chunk(chunks[0], dt)
    npix = geom.chunk_bytes // geom.elem_size

    with slabitz.Decoder(device=0) as dec:
        # CF-06.4: decode(stream=...) with non-default stream and growing batch (_d_slab grows)
        s1 = drv.Stream()
        growing = [chunks[:1], chunks[:4], chunks * 2]
        expected_hashes = (
            [f["sha256"] for f in meta["frames"][:1]],
            [f["sha256"] for f in meta["frames"][:4]],
            [f["sha256"] for f in meta["frames"]] * 2,
        )
        for batch, want_shas in zip(growing, expected_hashes):
            out, err = dec.decode(batch, want_codec, dt, (npix,), stream=s1)
            dec.wait()
            assert (err.get(stream=s1) == 0).all()
            arr = out.get(stream=s1)
            for i, want_sha in enumerate(want_shas):
                assert hashlib.sha256(arr[i].tobytes()).hexdigest() == want_sha

        # CF-06.5: CAI v3 stream sync across distinct streams
        rng = default_rng(1906)
        fr = rng.integers(0, 500, size=(8192,), dtype=np.uint16)
        s_prod = drv.Stream()
        s_cons = drv.Stream()
        d_in = drv.empty(fr.shape, fr.dtype)
        d_in.set(fr, stream=s_prod)

        class _CaiProxy(object):
            def __init__(self, arr, stream_obj):
                cai = dict(arr.__cuda_array_interface__)
                cai["stream"] = int(stream_obj.handle.value)
                self.__cuda_array_interface__ = cai

        bound = slabitz.encode_bound(2, 8192, 1, fr.nbytes)
        d_dst = drv.empty((bound,), np.uint8)
        d_offs = drv.empty((2,), np.uint64)
        dec.encode_device(
            _CaiProxy(d_in, s_prod), d_dst, chunk_offs=d_offs,
            codec=slabitz.ZSTD, block_bytes=8192, nframes=1, stream=s_cons,
        )
        # CF-06.9: query() returns bool cleanly
        q = dec.query()
        assert isinstance(q, bool)
        dec.wait()
        assert dec.query() is True
        offs = d_offs.get(stream=s_cons)
        cbytes = d_dst.get(stream=s_cons)[: int(offs[1])].tobytes()
        assert np.array_equal(_h5_decode_chunk(cbytes, fr.shape, fr.dtype, slabitz.ZSTD, 8192), fr)

        # CF-06.6: encode() with Stream.use() active
        s_use = drv.Stream()
        s_use.use()
        try:
            c_use = dec.encode(fr, codec=slabitz.ZSTD, block_bytes=8192)
            assert np.array_equal(_h5_decode_chunk(c_use, fr.shape, fr.dtype, slabitz.ZSTD, 8192), fr)
        finally:
            drv._tls.stream = None

        # CF-06.10: dtype checks on err and chunk_offs
        d_bad_err = drv.empty((1,), np.int64)
        d_csrc = drv.empty((128,), np.uint8)
        d_cout = drv.empty((1024,), np.uint16)
        with pytest.raises(ValueError, match="err must have dtype int32"):
            dec.decode_device(d_csrc, [0], [16], d_cout, codec=slabitz.ZSTD, geom=geom, err=d_bad_err)
        d_bad_offs = drv.empty((2,), np.int32)
        with pytest.raises(ValueError, match="chunk_offs must have dtype uint64"):
            dec.encode_device(d_in, d_dst, chunk_offs=d_bad_offs, codec=slabitz.ZSTD, block_bytes=8192, nframes=1)


def _zstd_case(min_chunks=3):
    """A pac zstd fixture with at least `min_chunks` chunks: (dtype, geom, npix, chunks,
    frame sha256s)."""
    for meta, _idx, _blob, chunks in _load_pac_fixtures():
        if meta["codec"] == "zstd" and len(chunks) >= min_chunks:
            dt = np.dtype(_DTYPE_BY_ELEM[meta["elem_size"]])
            geom = slabitz.geom_from_chunk(chunks[0], dt)
            shas = [f["sha256"] for f in meta["frames"]]
            return dt, geom, geom.chunk_bytes // geom.elem_size, chunks, shas
    raise AssertionError("no zstd pac fixture with %d chunks" % min_chunks)


def _check_frames(arr, shas):
    for i, want in enumerate(shas):
        assert hashlib.sha256(arr[i].tobytes()).hexdigest() == want, "frame %d differs" % i
    return arr[:len(shas)].nbytes


@pytest.mark.gpu
def test_t32_decode_forms_and_wait_errors():
    """T32: B1 (a 3-tuple is three chunks), B3 (zstd slack check), B12 (the failing
    call's position and indices), B18 (buffers of a failed decode held until wait)."""
    dt, geom, npix, chunks, shas = _zstd_case()
    compared = 0
    with slabitz.Decoder(device=0) as dec:
        # B1
        out, err = dec.decode(tuple(chunks[:3]), slabitz.ZSTD, dt, (npix,))
        dec.wait()
        assert out.shape == (3, npix) and (err.get() == 0).all()
        compared += _check_frames(out.get(), shas[:3])

        # B3: chunks packed with no slack behind the last one
        blob, offs, lens = _pack_chunks(chunks[:3])
        d_out = drv.empty((3, npix), dt)
        d_tight = drv.asarray(np.frombuffer(blob, dtype=np.uint8))
        with pytest.raises(ValueError, match="64 bytes past the last zstd chunk"):
            dec.decode_device(d_tight, offs, lens, d_out, codec=slabitz.ZSTD, geom=geom)
        d_src = drv.asarray(np.frombuffer(blob + ZSTD_SLACK, dtype=np.uint8))
        dec.decode_device(d_src, offs, lens, d_out, codec=slabitz.ZSTD, geom=geom)
        dec.wait()
        compared += _check_frames(d_out.get(), shas[:3])

        # B12: two queued calls, chunk 1 of the second corrupt
        bad = bytearray(chunks[1])
        bad[12:16] = struct.pack(">I", len(bad))  # first block record past the chunk's end
        out0, _e0 = dec.decode(chunks[:3], slabitz.ZSTD, dt, (npix,))
        dec.decode([chunks[0], as_bytes(bad), chunks[2]], slabitz.ZSTD, dt, (npix,))
        with pytest.raises(slabitz.CorruptChunk) as ei:
            dec.wait()
        assert ei.value.call == 1, ei.value.call
        assert ei.value.indices == (1,), ei.value.indices
        assert ei.value.codes is not None and int(ei.value.codes[1]) == -5
        compared += _check_frames(out0.get(), shas[:3])

        # B18: the C call fails after the upload was queued: the pinned buffer is
        # held (not freed, not reused) until the next wait
        class _FailingLib(object):
            def __init__(self, lib):
                self._real = lib

            def __getattr__(self, name):
                return getattr(self._real, name)

            def sbz_bshuf_decode_device(self, *args):
                return -1  # SBZ_ERR_BACKEND

        real_lib = dec._lib
        dec._lib = _FailingLib(real_lib)
        try:
            with pytest.raises(slabitz.SlabitzError):
                dec.decode(chunks[:3], slabitz.ZSTD, dt, (npix,))
        finally:
            dec._lib = real_lib
        assert len(dec._held) == 1
        held = dec._held[0][0]
        assert all(b is not held for b in dec._pinned_free)
        dec.wait()
        assert dec._held == [] and any(b is held for b in dec._pinned_free)
    print("t32 decode forms compared=%d bytes" % compared)
    assert compared > 0


def _codec_forcing_retry():
    """A Codec whose first call overflows its scratch: decoded only inside wait()."""
    os.environ["SLABITZ_FORCE_OVERFLOW"] = "1@0"
    try:
        return slabitz.Codec(device=0)
    finally:
        os.environ.pop("SLABITZ_FORCE_OVERFLOW")


@pytest.mark.gpu
def test_arrays_wait_for_their_call():
    """Reading an array decode() returned before wait() gives the final data, also when
    the wait has to decode the call again; every way of reading it."""
    dt, _geom, npix, chunks, shas = _zstd_case()
    reads = {
        "get": lambda a: a.get(),
        "numpy": np.asarray,
        "slice": lambda a: np.concatenate([a[:1].get(), a[1:].get()]),
        "cai": lambda a: drv.ndarray(a.shape, a.dtype, a._alloc,
                                     a.__cuda_array_interface__["data"][0] - a._alloc.ptr).get(),
        "dlpack": lambda a: (a.__dlpack__(), a.get())[1],
    }
    compared = 0
    for name, read in sorted(reads.items()):
        with _codec_forcing_retry() as dec:
            out, err = dec.decode(chunks[:3], slabitz.ZSTD, dt, (npix,))
            assert dec._pending and out._call is not None
            compared += _check_frames(read(out), shas[:3])
            assert not dec._pending, "%s did not wait" % name
            assert (np.asarray(err) == 0).all()
        # and an array read only after its Codec is closed
        with _codec_forcing_retry() as dec:
            out, err = dec.decode(chunks[:3], slabitz.ZSTD, dt, (npix,))
        compared += _check_frames(read(out), shas[:3])
    # `ptr` is the bare address: no wait
    with slabitz.Codec(device=0) as dec:
        out, err = dec.decode(chunks[:3], slabitz.ZSTD, dt, (npix,))
        assert out.ptr and dec._pending
        assert "shape=(3, %d)" % npix in repr(out) and len(out) == 3 and dec._pending
    print("implicit waits compared=%d bytes" % compared)
    assert compared > 0


@pytest.mark.gpu
def test_errors_are_not_lost():
    """An unread error of a corrupt call: raised at the end of a with block, by the array
    after close(), and left for wait() by an encode() in between."""
    dt, _geom, npix, chunks, _shas = _zstd_case()
    bad = bytearray(chunks[1])
    bad[12:16] = struct.pack(">I", len(bad))
    args = ([chunks[0], as_bytes(bad), chunks[2]], slabitz.ZSTD, dt, (npix,))
    frame = np.arange(512 * 64, dtype=np.uint16).reshape(512, 64)

    with pytest.raises(slabitz.CorruptChunk):
        with slabitz.Codec(device=0) as dec:
            dec.decode(*args)
    # the block's own exception is not replaced
    with pytest.raises(KeyError):
        with slabitz.Codec(device=0) as dec:
            dec.decode(*args)
            raise KeyError("mine")
    dec = slabitz.Codec(device=0)
    out, _err = dec.decode(*args)
    dec.close()
    with pytest.raises(slabitz.CorruptChunk):
        out.get()

    with slabitz.Codec(device=0) as dec:
        want = dec.encode(frame)
        dec.decode(chunks[:3], slabitz.ZSTD, dt, (npix,))
        dec.decode(*args)
        assert dec.encode(frame) == want  # does not raise the decode's error
        with pytest.raises(slabitz.CorruptChunk) as ei:
            dec.wait()
        assert ei.value.call == 1 and ei.value.indices == (1,)
        dec.wait()


@pytest.mark.gpu
def test_encode_shapes_and_streams():
    """encode(): a 3-D array is a chunk per frame; stream=; any codec."""
    rng = default_rng(33)
    stack = rng.integers(0, 300, size=(3, 200, 131), dtype=np.uint16)
    compared = 0
    with slabitz.Codec(device=0) as dec:
        for codec in ("lz4", "zstd", "bitshuffle"):
            chunks = dec.encode(stack, codec=codec)
            assert isinstance(chunks, list) and len(chunks) == 3
            assert chunks == dec.encode(list(stack), codec=codec)
            assert chunks[1] == dec.encode(stack[1], codec=codec)
            assert chunks == dec.encode(stack, codec=codec, stream=drv.Stream())
            out, err = dec.decode(chunks, codec, stack.dtype, stack.shape[1:])
            assert np.array_equal(out.get(), stack) and (err.get() == 0).all()
            compared += stack.nbytes
        with pytest.raises(ValueError, match="4 dimensions"):
            dec.encode(stack[None])

        # uncompressed: the block size is an argument, the chunk size must be the frame's
        raw = dec.encode(stack, codec=slabitz.BITSHUFFLE, block_bytes=4096)
        out, err = dec.decode(raw, slabitz.BITSHUFFLE, stack.dtype, stack.shape[1:],
                              block_bytes=4096)
        assert np.array_equal(out.get(), stack)
        assert [len(c) for c in raw] == [stack[0].nbytes] * 3
        with pytest.raises(ValueError, match="chunk 1 decodes to"):
            dec.decode([raw[0], raw[1][:-2]], slabitz.BITSHUFFLE, stack.dtype, stack.shape[1:])
        with pytest.raises(ValueError, match="block_bytes is for BITSHUFFLE"):
            dec.decode(chunks, slabitz.ZSTD, stack.dtype, stack.shape[1:], block_bytes=8192)
        blob, offs, lens = _pack_chunks(raw)
        d_out = drv.empty(stack.shape, stack.dtype)
        dec.decode_device(drv.asarray(np.frombuffer(blob, np.uint8)), offs, lens, d_out,
                          codec="bitshuffle", geom=(2, stack[0].nbytes, 4096))
        dec.wait()
        assert np.array_equal(d_out.get(), stack)
        compared += 2 * stack.nbytes
    print("encode shapes compared=%d bytes" % compared)
    assert compared > 0


@pytest.mark.gpu
def test_sparse():
    """encode_sparse and decode_sparse, host and device, signed and unsigned, against the
    reference of tests/run_sparse.py."""
    import slabitz.cuda
    from run_sparse import expand_all, frames_with
    rng = default_rng(6)
    compared = 0
    with slabitz.Codec(device=0) as codec:
        for dtype, bg in ((np.uint8, 0), (np.int16, -1), (np.uint32, 7), (np.int64, -300)):
            e = np.dtype(dtype).itemsize
            u = frames_with(rng, "u%d" % e, 101 * 303, 0.03, bg % (1 << (8 * e)), 3)
            u[1] = frames_with(rng, "u%d" % e, 101 * 303, 0.8, 5, 1)[0]
            a = u.view(dtype).reshape(3, 101, 303)
            for bb, center in ((8192, None), (slabitz.SPARSE_BLOCK_BYTES, 9)):
                data, blocks = codec.encode_sparse(a, bg, block_bytes=bb, center=center)
                assert blocks.shape == (3, -(-a[0].nbytes // bb)) and data.size < a.nbytes
                sparse = (blocks["mode"] & slabitz.BLOCK_SPARSE) != 0
                assert sparse[0].all() and not sparse[1].any()
                assert ((blocks["mode"][1] & slabitz.BLOCK_ZIGZAG) != 0).all() == (center is not None)
                assert (expand_all(data.tobytes(), blocks.ravel(), u.dtype, 3) == u).all()
                out, err = codec.decode_sparse(data.tobytes(), blocks, a.dtype, a.shape[1:], bb)
                assert (out.get() == a).all() and (err.get() == 0).all()  # reading waits
                # one frame of the three, and a frame alone
                out, _err = codec.decode_sparse(data, blocks[2:], a.dtype, a.shape[1:], bb)
                codec.wait()
                assert (out.get()[0] == a[2]).all()
                d1, b1 = codec.encode_sparse(a[0], bg, block_bytes=bb, center=center)
                assert (b1[0] == blocks[0]).all() and (d1 == data[:d1.size]).all()
                # the device calls
                src = slabitz.cuda.asarray(np.concatenate([data, np.zeros(64, np.uint8)]))
                back = slabitz.cuda.empty(a.shape, a.dtype)
                st = slabitz.cuda.empty(3, np.int32)
                codec.decode_sparse_device(src, blocks, back, (e, a[0].nbytes, bb), err=st)
                dst = slabitz.cuda.empty(a.nbytes, np.uint8)
                tab = slabitz.cuda.empty(blocks.nbytes, np.uint8)
                codec.encode_sparse_device(slabitz.cuda.asarray(a), dst, tab, bg, nframes=3,
                                           block_bytes=bb, center=center)
                codec.wait()
                assert (back.get() == a).all() and (st.get() == 0).all()
                assert tab.get().tobytes() == blocks.tobytes()
                assert (dst.get()[:data.size] == data).all()
                compared += 5 * a.nbytes
        # behind a queued decode, which is left alone
        z = np.zeros((300, 300), np.uint16)
        z[5, 7] = 3
        data, blocks = codec.encode_sparse(z)
        out, _err = codec.decode_sparse(data, blocks, z.dtype, z.shape)
        d2, b2 = codec.encode_sparse(z)
        assert (d2 == data).all() and (b2 == blocks).all()
        codec.wait()
        assert (out.get()[0] == z).all()
        none, empty = codec.encode_sparse(np.zeros((300, 300), np.uint16))
        assert none.size == 0
        out, _err = codec.decode_sparse(none, empty, z.dtype, z.shape)
        assert (out.get() == 0).all()
        # a gap past the end of the block
        assert blocks["mode"][0, 0] == slabitz.BLOCK_SPARSE and data.size == 6
        bad = data.copy()
        bad[3] = 0xff  # the upper byte of the one offset
        out, _err = codec.decode_sparse(bad, blocks, z.dtype, z.shape)
        with pytest.raises(slabitz.CorruptChunk) as ei:
            codec.wait()
        assert list(ei.value.indices) == [0]
        blocks["elems"] = 1
        with pytest.raises(slabitz.CorruptChunk):
            codec.decode_sparse(bad, blocks, z.dtype, z.shape)
        for kw, exc in ((dict(background=1 << 16), ValueError), (dict(max_events=1001), ValueError),
                        (dict(max_events=0.5), TypeError), (dict(block_bytes=8190), ValueError),
                        (dict(block_bytes=2 << 20), slabitz.LimitError)):
            with pytest.raises(exc):
                codec.encode_sparse(z, **kw)
        with pytest.raises(TypeError):
            codec.decode_sparse(data, np.zeros(3), z.dtype, z.shape)
        with pytest.raises(ValueError):
            codec.decode_sparse(data, blocks, z.dtype, (3000, 300))
        codec.wait()
    assert compared > 0


def test_center():
    """`center` (zigzag): host and device calls, every kind of centre, against numpy."""
    import slabitz.cuda
    from run_zigzag import mapped
    rng = default_rng(5)
    compared = 0
    with slabitz.Codec(device=0) as codec:
        for dtype in (np.uint8, np.int16, np.uint32, np.int64):
            a = (rng.integers(-9, 9, size=(3, 101, 103)) + (100 if dtype != np.int16 else -300)
                 ).astype(dtype)
            u = a.reshape(3, -1).view("u%d" % a.itemsize)
            bits = 8 * a.itemsize
            for c in (slabitz.LZ4, slabitz.ZSTD, slabitz.BITSHUFFLE):
                bb = 8192
                per = -(-a[0].nbytes // bb)
                ints = rng.integers(90, 110, size=3 * per)
                table = np.zeros(3 * per, slabitz.BLOCK_CENTER)
                table["center"], table["zigzag"] = ints, ints % 3 != 0
                ones = table.copy()
                ones["zigzag"] = 1
                one = -300 if dtype == np.int16 else 100
                for center, t in ((one, None), (ints, ones), (table, table)):
                    want = codec.encode(list(mapped(u, bb, one % (1 << bits), t)), c, block_bytes=bb)
                    got = codec.encode(a, c, block_bytes=bb, center=center)
                    assert got == want
                    kw = {"block_bytes": bb} if c == slabitz.BITSHUFFLE else {}
                    out, _err = codec.decode(got, c, a.dtype, a.shape[1:], center=center, **kw)
                    plain, _err = codec.decode(got, c, a.dtype, a.shape[1:], **kw)
                    codec.wait()
                    assert (out.get() == a).all()
                    assert (plain.get() != a).any()  # not told: wrong values
                    compared += a.nbytes
                # tables on the GPU, and the device calls
                buf, offs, lens = _pack_chunks(got)
                src = slabitz.cuda.asarray(np.frombuffer(buf + ZSTD_SLACK, np.uint8))
                dev = slabitz.cuda.asarray(table.view(np.uint8))
                out = slabitz.cuda.empty(a.shape, a.dtype)
                codec.decode_device(src, offs, lens, out, c, (a.itemsize, a[0].nbytes, bb),
                                    center=dev)
                codec.wait()
                assert (out.get() == a).all()
                dst = slabitz.cuda.empty(slabitz.encode_bound(a.itemsize, bb, 3, a[0].nbytes), np.uint8)
                pos = slabitz.cuda.empty(4, np.uint64)
                codec.encode_device(slabitz.cuda.asarray(a), dst, pos, c, block_bytes=bb, nframes=3,
                                    center=dev)
                codec.wait()
                assert dst.get()[:int(pos.get()[3])].tobytes() == buf
        a = np.zeros((64, 64), np.uint16)
        chunk = codec.encode(a, slabitz.LZ4, center=0)
        for bad, exc in ((1 << 16, ValueError), (-(1 << 15) - 1, ValueError), (1.5, TypeError),
                         (np.zeros(2, np.uint16), ValueError), (np.zeros(1), TypeError),
                         (np.array([1 << 16]), ValueError)):
            with pytest.raises(exc):
                codec.encode(a, slabitz.LZ4, center=bad)
            with pytest.raises(exc):
                codec.decode([chunk], slabitz.LZ4, a.dtype, a.shape, center=bad)
        with pytest.raises(ValueError):  # two block sizes in one call
            codec.decode([chunk, codec.encode(a, slabitz.LZ4, block_bytes=4096)], slabitz.LZ4,
                         a.dtype, a.shape, center=0)
    assert compared > 0


def test_scratch_bytes():
    """encode_scratch_bytes is what an encode makes the context allocate."""
    frames = np.zeros((4, 512, 512), np.uint16)
    fb = frames[0].nbytes
    src = drv.asarray(frames)
    for codec, block in sorted(slabitz.ENCODE_BLOCK_BYTES.items()):
        want = slabitz.encode_scratch_bytes(2, block, 4, fb, codec)
        dst = drv.empty((slabitz.encode_bound(2, block, 4, fb, codec=codec),), np.uint8)
        with slabitz.Codec(device=0) as dec:
            n0 = dec.alloc_count
            dec.encode_device(src, dst, codec=codec, nframes=4)
            dec.wait()
            n1 = dec.alloc_count
            assert n1 > n0
            dec.encode_device(src, dst, codec=codec, nframes=4)
            dec.wait()
            assert dec.alloc_count == n1
        print("codec %d: %d allocations, %d bytes for %d of frames" % (codec, n1 - n0, want, 4 * fb))
        assert want > 0
    with pytest.raises(ValueError):
        slabitz.encode_scratch_bytes(2, 8192, 64, 1 << 28, slabitz.ZSTD)


def test_public_names():
    assert slabitz.Decoder is slabitz.Codec
    for name in slabitz.__all__:
        assert getattr(slabitz, name) is not None
    for name in ("CudaError", "NoDevice", "OutOfMemory", "CorruptChunk", "Unsupported", "LimitError"):
        assert issubclass(getattr(slabitz, name), slabitz.SlabitzError)
    assert issubclass(slabitz.OutOfMemory, MemoryError) and issubclass(slabitz.NoDevice, ImportError)
    assert slabitz.encode_bound(2, 8192, 3, 1000, codec=slabitz.BITSHUFFLE) == 3000


def test_no_device():
    """Without a driver `import slabitz` works and Codec() raises NoDevice (in a process
    of its own: the driver is loaded once)."""
    code = (
        "import slabitz\n"
        "assert slabitz.version() == slabitz.__version__\n"
        "for f in (slabitz.Codec, lambda: __import__('slabitz.cuda')):\n"
        "    try:\n"
        "        f()\n"
        "    except slabitz.NoDevice as e:\n"
        "        print('NoDevice: %s' % e)\n"
        "    else:\n"
        "        raise SystemExit('no NoDevice')\n")
    # no such driver, and none under the usual names either
    code = ("import ctypes\nreal = ctypes.CDLL\n"
            "def no_cuda(name, *a, **k):\n"
            "    if name and 'cuda' in str(name) and 'slabitz' not in str(name):\n"
            "        raise OSError(name)\n"
            "    return real(name, *a, **k)\n"
            "ctypes.CDLL = no_cuda\n") + code
    env = dict(os.environ, CUDA_DRIVER="/nonexistent/libcuda.so.1")
    r = run([sys.executable, "-c", code], capture=True, text=True, timeout=120, env=env)
    assert r.returncode == 0 and r.stdout.count("NoDevice: ") == 2, r.stdout + r.stderr


@pytest.mark.gpu
def test_cuda_module():
    import slabitz.cuda as cuda
    a = np.arange(24, dtype=np.float32).reshape(4, 6)
    d = cuda.asarray(a)
    assert np.array_equal(np.asarray(d), a) and np.asarray(d, dtype=np.int32).dtype == np.int32
    assert "float32" in repr(d) and len(d) == 4
    z = cuda.zeros((2, 3), "uint16")
    assert not z.get().any()
    s = cuda.Stream()
    e = cuda.empty((4, 6), np.float32)
    e.set(a + 1, stream=s)
    s.synchronize()
    cuda.synchronize()
    assert np.array_equal(e.get(), a + 1)
    with pytest.raises(slabitz.NoDevice):
        slabitz.Codec(device=cuda.device_count() + 7)
    with pytest.raises(slabitz.OutOfMemory):
        cuda.empty((1 << 50,), np.uint8)


@pytest.mark.gpu
def test_t32_encode_and_argument_checks():
    """T32: B4 (encode copies back only the chunk bytes), T27-B8 (block_bytes None and
    0), B13 (geom range checks), T27-B7 (element sizes), A2 (NOMEM from the encoder)."""
    rng = default_rng(32)
    frame = rng.integers(0, 400, size=(256, 256), dtype=np.uint16)
    with slabitz.Decoder(device=0) as dec:
        # B4: count the bytes of every device-to-host copy
        copied = [0]
        real_copy = drv.cuMemcpyDtoHAsync

        def counting_copy(dst, src, nbytes, stream):
            copied[0] += int(nbytes)
            return real_copy(dst, src, nbytes, stream)

        drv.cuMemcpyDtoHAsync = counting_copy
        try:
            chunk = dec.encode(frame, codec=slabitz.ZSTD)
        finally:
            drv.cuMemcpyDtoHAsync = real_copy
        bound = slabitz.encode_bound(2, 253952, 1, frame.nbytes)
        print("encode: %d chunk bytes, %d bytes copied back, bound %d" % (
            len(chunk), copied[0], bound))
        assert 0 < copied[0] <= len(chunk) + 64
        assert np.array_equal(_h5_decode_chunk(chunk, frame.shape, frame.dtype, slabitz.ZSTD,
                                               253952), frame)

        # T27-B8
        assert dec.encode(frame, codec=slabitz.LZ4, block_bytes=None) == \
            dec.encode(frame, codec=slabitz.LZ4, block_bytes=57344)
        with pytest.raises(ValueError):
            dec.encode(frame, codec=slabitz.ZSTD, block_bytes=0)
        d_in = drv.asarray(frame)
        d_dst = drv.empty((bound,), np.uint8)
        with pytest.raises(ValueError):
            dec.encode_device(d_in, d_dst, codec=slabitz.ZSTD, block_bytes=0)

        # B13: values ctypes would wrap
        d_src = drv.empty((1024,), np.uint8)
        d_out = drv.empty((1024,), np.uint16)
        for g in ((-1, 2048, 8192), (2, -2048, 8192), (2, 2048, 0), (2, 2 ** 33, 8192),
                  (3, 2048, 8192)):
            with pytest.raises(ValueError, match="geom"):
                dec.decode_device(d_src, [0], [16], d_out, codec=slabitz.LZ4, geom=g)

    # T27-B7: a 3-byte element (a header that is otherwise valid for it)
    hdr = struct.pack(">QI", 3 * 8 * 1000, 3 * 8 * 100) + b"\0" * 8
    with pytest.raises(ValueError, match="1, 2, 4 or 8"):
        slabitz.geom_from_chunk(hdr, np.dtype("V3"))

    # A2: the C context's first device allocation (the encoder's) fails
    os.environ["SLABITZ_FAIL_ALLOC"] = "1"
    try:
        dec = slabitz.Decoder(device=0)
    finally:
        os.environ.pop("SLABITZ_FAIL_ALLOC")
    with dec:
        with pytest.raises(slabitz.SlabitzError, match=r"rc=-2\)"):
            dec.encode(frame, codec=slabitz.ZSTD)
        assert dec.encode(frame, codec=slabitz.ZSTD) == chunk  # the next one works
