#!/usr/bin/env python3
"""P3: sbz_dctx_bshuf_decompress() on real bitshuffle-zstd HDF5 chunks.

Default mode writes datasets with hdf5plugin.Bitshuffle(cname="zstd"), reads each
chunk raw with read_direct_chunk, decodes with sbz_dctx_bshuf_decompress (one chunk
per call and several chunks per call), and compares BshufOutput byte-exactly with
h5py reading the dataset. Covers u8/u16/u32/u64, 8 kB/248 kB/256 kB blocks, a raw
tail, a last block with N%32 != 0, a 1-element and an all-tail (< 8 elements)
dataset, and a multi-chunk dataset. Corrupt cases (truncated chunk, flipped size
record, wrong elemSize) must give a SBZ_ERR_* code, never a crash or a hang.

--h5 FILE [--frames N] decodes the first N (default 4) chunks of the first chunked
bitshuffle-zstd dataset in FILE and compares with h5py; prints GB/s of the decode
call (wall clock, after a warm-up).

Each GPU case runs in a subprocess under a timeout, as the other tests do.

Usage: python3 tests/run_bshuf_chain.py
"""

from __future__ import print_function, division

import ctypes as ct
import os
import struct
import subprocess
import sys
import tempfile
import time
import math

from py23 import run, TimeoutExpired, temp_dir, monotonic, as_bytes, default_rng
from h5compat import read_chunk, bshuf_zstd_chunks, zstd_fallback, decode_chunk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(ROOT, "build", "libslabitz.so")
KDIR = os.environ.get("SLABITZ_KERNEL_DIR", os.path.join(ROOT, "build"))  # e.g. build/sm_35
TIMEOUT = 180
SBZ_ERR_ARGS, SBZ_ERR_CORRUPT, SBZ_ERR_LIMIT = -3, -5, -6


class Span(ct.Structure):
    _fields_ = [("offs", ct.c_uint64), ("size", ct.c_uint64)]


def load():
    lib = ct.CDLL(LIB)
    lib.sbz_dctx_create_cuda.restype = ct.c_void_p
    lib.sbz_dctx_create_cuda.argtypes = [ct.c_int, ct.c_char_p, ct.c_char_p, ct.c_size_t]
    lib.sbz_dctx_destroy.argtypes = [ct.c_void_p]
    lib.sbz_dctx_error.restype = ct.c_char_p
    lib.sbz_dctx_error.argtypes = [ct.c_void_p]
    lib.sbz_dctx_bshuf_decompress.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_size_t,
                                             ct.POINTER(Span), ct.c_uint32, ct.c_uint32]
    lib.sbz_dctx_zstd_fused_frames.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint32)]
    lib.sbz_dctx_read_buffer.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_void_p,
                                        ct.POINTER(ct.c_size_t)]
    lib.sbz_dctx_bshuf_decompress_async.argtypes = lib.sbz_dctx_bshuf_decompress.argtypes
    lib.sbz_dctx_wait.argtypes = [ct.c_void_p]
    return lib


def read_buf(lib, dc, name):
    n = ct.c_size_t(0)
    assert lib.sbz_dctx_read_buffer(dc, name.encode(), None, ct.byref(n)) == 0
    b = ct.create_string_buffer(max(n.value, 1))
    assert lib.sbz_dctx_read_buffer(dc, name.encode(), b, ct.byref(n)) == 0
    return b.raw[:n.value]


def decode(lib, dc, raw_chunks, elem_size):
    """Decode a list of raw chunk byte-strings (concatenated) with one call."""
    src = b"".join(raw_chunks)
    arr = (Span * len(raw_chunks))(*[
        Span(sum(map(len, raw_chunks[:i])), len(c)) for i, c in enumerate(raw_chunks)])
    rc = lib.sbz_dctx_bshuf_decompress(dc, src, len(src), arr, len(raw_chunks), elem_size)
    return rc


def make_h5(specs, dirpath, key="run_bshuf_chain"):
    """Bitshuffle-zstd datasets of the given specs (hdf5plugin-written; on Python 2 from
    the Python 3 fixture, tests/h5compat.py bshuf_zstd_chunks); return per spec
    (name, dtype, raw_chunks, ref, chunk elements, n). `dirpath` is unused (kept for the
    callers); `key` names the fixture entries."""
    import numpy as np
    out = []
    for name, dt, n, nel, ces, seed in specs:
        rng = default_rng(seed)
        a = (rng.poisson(3, n) + (np.arange(n) % 97 == 0) * 500).astype(dt)
        csz = ces or n
        raw, ref = bshuf_zstd_chunks("%s/%s" % (key, name), a, (csz,), nel)
        assert len(raw) == int(math.ceil(n / csz))
        out.append((name, dt, raw, ref.tobytes(), csz, n))
    return out


def py27_fixtures():
    """Every bitshuffle-zstd input of this script (tests/make_py27_fixtures.py)."""
    make_h5([s for s in SPECS], None)
    _, specs, dtype, seed = MULTI
    make_h5([("%s-%d" % (MULTI[0], i), dtype, s, nel, 0, seed + i)
             for i, (s, nel) in enumerate(specs[0])], None)


SPECS = [
    ("u16-default", "uint16", 300000, 0, 0, 7),
    ("u32-tail", "uint32", 200003, 0, 0, 9),
    ("u16-248k", "uint16", 400000, 248 * 1024 // 2, 0, 11),
    ("u8-248k-odd", "uint8", 600011, 248 * 1024, 0, 13),
    ("u32-248k", "uint32", 150000, 248 * 1024 // 4, 0, 17),
    ("u64-256k", "uint64", 100000, 256 * 1024 // 8, 0, 19),
    ("u8-256k", "uint8", 700000, 256 * 1024, 0, 23),
    ("u16-one", "uint16", 1, 0, 0, 29),
    ("u32-tail3", "uint32", 3, 0, 0, 31),
]
# The multi-chunk case uses several single-chunk datasets (read_direct_chunk only
# returns raw bytes for a dataset's first chunk), bundled into one decode call.
MULTI = ("u16-multi", (((300000, 0), (250003, 0), (100000, 0)),), "uint16", 37)
MULTI_DTYPES = {"uint8": ct.c_uint8, "uint16": ct.c_uint16, "uint32": ct.c_uint32,
                "uint64": ct.c_uint64}


ZSTD_FUSED_MAX_BLOCK = 32768  # src/sbz_chain.c SBZ_ZSTD_FUSED_MAX_BLOCK


def fused_mode():
    """T24: SLABITZ_ZSTD_FUSED as this process runs it: 1 (default) unshuffle inside
    ExecuteSequences for blocks up to 32 KiB, 2 for every eligible block, 0 never."""
    v = os.environ.get("SLABITZ_ZSTD_FUSED", "1")
    return 0 if v == "0" else (2 if v == "2" else 1)


def expect_fused(raw_chunks, e):
    """T24: how many zstd frames of these chunks the fused path unshuffles inside
    ExecuteSequences: blocks (full or last) with e in {1,2,4} and a nonzero element
    count divisible by 32, at most 32 KiB unless SLABITZ_ZSTD_FUSED=2. With
    SLABITZ_ZSTD_FUSED=0 the answer is 0."""
    mode = fused_mode()
    if not mode or e not in (1, 2, 4):
        return 0

    def ok(elems):
        return elems > 0 and elems % 32 == 0 and (mode == 2 or elems * e <= ZSTD_FUSED_MAX_BLOCK)
    n = 0
    for r in raw_chunks:
        total = struct.unpack(">Q", r[0:8])[0] // e
        bs = struct.unpack(">I", r[8:12])[0] // e
        if bs == 0:
            continue
        rem = total % bs
        last = rem - rem % 8
        n += (total // bs) * (1 if ok(bs) else 0)
        n += 1 if ok(last) else 0
    return n


def check_fused(lib, dc, raw_chunks, e, label):
    """T24: the last call unshuffled exactly the expected frames inside ExecuteSequences."""
    got = ct.c_uint32()
    lib.sbz_dctx_zstd_fused_frames(dc, ct.byref(got))
    want = expect_fused(raw_chunks, e)
    if got.value != want:
        print("FAIL %s: fused frames %d, want %d (SLABITZ_ZSTD_FUSED=%d)"
              % (label, got.value, want, fused_mode()))
        return False
    return True


def buf_eq(got, want):
    """BshufOutput is a raw buffer padded to 4 bytes; compare the real bytes."""
    return len(got) >= len(want) and got[:len(want)] == want


def run_one(name):
    import numpy as np
    spec = next((s for s in SPECS if s[0] == name), None)
    if spec is None:
        print("FAIL %s: unknown spec" % name)
        return 0, 1
    with temp_dir(dir=os.path.join(ROOT, "build")) as td:
        (entry,) = make_h5([spec], td)
        _, dt, raw, ref, csz, n = entry
        e = np.dtype(dt).itemsize

        lib = load()
        err = ct.create_string_buffer(512)
        dc = lib.sbz_dctx_create_cuda(0, KDIR.encode(), err, len(err))
        if not dc:
            print("FAIL %s: create: %s" % (name, err.value.decode()))
            return 0, 1
        try:
            rc = decode(lib, dc, raw, e)
            if rc != 0:
                print("FAIL %s: rc=%d: %s" % (name, rc, lib.sbz_dctx_error(dc).decode()))
                return 0, 1
            got = read_buf(lib, dc, "BshufOutput")
            if not buf_eq(got, ref):
                print("FAIL %s: mismatch (got %d want %d bytes)" % (name, len(got), len(ref)))
                return len(ref), 1
            if not check_fused(lib, dc, raw, e, name):
                return len(ref), 1
            # corrupt: wrong elemSize on the same context (must stay usable)
            rc1 = decode(lib, dc, raw, 3 if e != 3 else 5)
            rc2 = decode(lib, dc, raw, e)
            if rc1 == 0 or rc2 != 0:
                print("FAIL %s: corrupt/wrong-elem rc=%d,%d (want !=0, 0)" % (name, rc1, rc2))
                return len(ref), 1
            print("ok   %s (e=%d, chunks=%d, out %d B, matches h5py; zstd fused=%d, %d fused "
                  "frames)" % (name, e, len(raw), len(ref), fused_mode(), expect_fused(raw, e)))
            return len(ref), 0
        finally:
            lib.sbz_dctx_destroy(dc)


def run_multi(name):
    import numpy as np
    if name != MULTI[0]:
        print("FAIL %s: unknown multi spec" % name)
        return 0, 1
    _, specs, dtype, seed = MULTI
    with temp_dir(dir=os.path.join(ROOT, "build")) as td:
        entries = make_h5([("%s-%d" % (name, i), dtype, s, nel, 0, seed + i)
                           for i, (s, nel) in enumerate(specs[0])], td)
        e = np.dtype(dtype).itemsize
        raws = [x[2][0] for x in entries]          # first (only) chunk of each dataset
        refs = [x[3] for x in entries]

        lib = load()
        err = ct.create_string_buffer(512)
        dc = lib.sbz_dctx_create_cuda(0, KDIR.encode(), err, len(err))
        if not dc:
            print("FAIL %s: create: %s" % (name, err.value.decode()))
            return 0, 1
        try:
            # several chunks in ONE call
            rc = decode(lib, dc, raws, e)
            if rc != 0:
                print("FAIL %s: multi rc=%d: %s" % (name, rc, lib.sbz_dctx_error(dc).decode()))
                return 0, 1
            got = read_buf(lib, dc, "BshufOutput")
            want = b"".join(refs)
            if not buf_eq(got, want):
                print("FAIL %s: multi mismatch (got %d want %d bytes)" % (name, len(got), len(want)))
                return len(want), 1
            if not check_fused(lib, dc, raws, e, name):
                return len(want), 1
            # one chunk per call, each must match its own dataset
            for i, (r, ref) in enumerate(zip(raws, refs)):
                rc = decode(lib, dc, [r], e)
                if rc != 0 or not buf_eq(read_buf(lib, dc, "BshufOutput"), ref):
                    print("FAIL %s: single chunk %d rc=%d" % (name, i, rc))
                    return len(want), 1
            print("ok   %s (e=%d, %d chunks in one call, out %d B, matches h5py; zstd fused=%d, "
                  "%d fused frames)" % (name, e, len(raws), len(want), fused_mode(),
                                        expect_fused(raws, e)))
            return len(want), 0
        finally:
            lib.sbz_dctx_destroy(dc)


def run_corrupt(case):
    """Tamper a valid u16-default chunk and check a SBZ_ERR_* code, no crash/hang."""
    import numpy as np
    spec = SPECS[0]
    with temp_dir(dir=os.path.join(ROOT, "build")) as td:
        (entry,) = make_h5([spec], td)
        _, dt, raw, ref, csz, n = entry
        e = np.dtype(dt).itemsize
        chunk = bytearray(raw[0])
        if case == "trunc":
            data = as_bytes(chunk[:-5])
        elif case == "flip":
            # corrupt the first block size record (u32 BE at offset 12)
            cs = struct.unpack_from(">I", chunk, 12)[0]
            chunk[12] ^= 0xFF  # make the size huge -> record past the end
            data = as_bytes(chunk)
        elif case == "badblock0":
            cs = struct.unpack_from(">I", chunk, 12)[0]
            struct.pack_into(">I", chunk, 12, max(1, cs - 1))  # frame too small overall
            data = as_bytes(chunk)
        else:
            print("FAIL corrupt %s: unknown case" % case)
            return 1
        lib = load()
        err = ct.create_string_buffer(512)
        dc = lib.sbz_dctx_create_cuda(0, KDIR.encode(), err, len(err))
        if not dc:
            print("FAIL corrupt %s: create: %s" % (case, err.value.decode()))
            return 1
        try:
            arr = (Span * 1)(Span(0, len(data)))
            rc = lib.sbz_dctx_bshuf_decompress(dc, data, len(data), arr, 1, e)
            # must be an error, not 0; a success on corrupt input is also a failure
            if rc == 0 or rc not in (SBZ_ERR_CORRUPT, SBZ_ERR_ARGS, SBZ_ERR_LIMIT):
                print("FAIL corrupt %s: rc=%d (want a SBZ_ERR_*): %s"
                      % (case, rc, lib.sbz_dctx_error(dc).decode()))
                return 1
            # the context must stay usable
            arr2 = (Span * 1)(Span(0, len(raw[0])))
            rc2 = lib.sbz_dctx_bshuf_decompress(dc, raw[0], len(raw[0]), arr2, 1, e)
            if rc2 != 0:
                print("FAIL corrupt %s: context broken after error: rc=%d" % (case, rc2))
                return 1
            print("ok   corrupt %s (rc=%d %s)" % (case, rc, lib.sbz_dctx_error(dc).decode()))
            return 0
        finally:
            lib.sbz_dctx_destroy(dc)


def find_chunked(node):
    """Return the first chunked dataset in a (possibly nested) h5 file."""
    import h5py
    if isinstance(node, h5py.Dataset):
        return node if node.chunks is not None else None
    for k in node:
        found = find_chunked(node[k])
        if found is not None:
            return found
    return None


def run_h5(path, frames):
    import h5py
    import hdf5plugin  # noqa: F401  (registers the bitshuffle filter for the h5py read)
    import numpy as np
    with h5py.File(path, "r") as f:
        ds = find_chunked(f)
        if ds is None:
            print("FAIL h5: no chunked dataset in %s" % path)
            return 0, 1
        e = ds.dtype.itemsize
        nframes = min(frames, ds.shape[0])
        nchunks = int(np.ceil(ds.shape[0] / ds.chunks[0]))
        raw = []
        for i in range(min(nframes, nchunks)):
            chunk = read_chunk(ds.id, tuple([i] + [0] * (ds.ndim - 1)))
            raw.append(as_bytes(chunk))
        nout = sum(struct.unpack(">Q", r[0:8])[0] for r in raw)
        if nout == 0:
            print("FAIL h5 %s: zero bytes compared" % path)
            return 0, 1
        if not zstd_fallback():
            want = ds[0:nframes].reshape(-1).tobytes()[:nout]
        else:  # T29b: Python 2 (no hdf5plugin-zstd): the CPU reference decoder
            want = b"".join(decode_chunk(r, ds.dtype) for r in raw)[:nout]

        lib = load()
        err = ct.create_string_buffer(512)
        dc = lib.sbz_dctx_create_cuda(0, KDIR.encode(), err, len(err))
        if not dc:
            print("FAIL h5: create: %s" % err.value.decode())
            return 0, 1
        try:
            rc = decode(lib, dc, raw, e)  # warm-up
            if rc != 0:
                print("FAIL h5 %s: rc=%d: %s" % (path, rc, lib.sbz_dctx_error(dc).decode()))
                return 0, 1
            if not buf_eq(read_buf(lib, dc, "BshufOutput"), want):
                print("FAIL h5 %s: mismatch in first %d chunks" % (path, len(raw)))
                return nout, 1
            if not check_fused(lib, dc, raw, e, "h5 " + os.path.basename(path)):
                return nout, 1
            t0 = monotonic()
            rc = decode(lib, dc, raw, e)
            dt = monotonic() - t0
            if rc != 0:
                print("FAIL h5 %s: timed rc=%d: %s" % (path, rc, lib.sbz_dctx_error(dc).decode()))
                return nout, 1
            gbs = (nout / dt) / 1e9
            print("ok   h5 %s: %d chunks (%d B compared) decoded in %.4f s (%.2f GB/s); zstd "
                  "fused=%d, %d fused frames" % (os.path.basename(path), len(raw), nout, dt, gbs,
                                                fused_mode(), expect_fused(raw, e)))
            return nout, 0
        finally:
            lib.sbz_dctx_destroy(dc)


def recompress_chunk(chunk, e, how):
    """T10: rewrite a bitshuffle-zstd chunk's frames without Frame_Content_Size.

    how(i, content) returns (content to compress, drop the FCS?) for frame i.
    The chunk header, the frame count and the raw tail are kept."""
    from zstd_compat import zstd
    total = struct.unpack_from(">Q", chunk, 0)[0]
    bbytes = struct.unpack_from(">I", chunk, 8)[0]
    nelem, belem = total // e, bbytes // e
    left = nelem % belem
    nframes = nelem // belem + (1 if left - left % 8 else 0)
    P = zstd.CompressionParameter
    out, pos = [chunk[:12]], 12
    for i in range(nframes):
        cs = struct.unpack_from(">I", chunk, pos)[0]
        frame = chunk[pos + 4:pos + 4 + cs]
        pos += 4 + cs
        content = zstd.decompress(frame)
        content, drop = how(i, content)
        fr = zstd.compress(content, options={P.compression_level: 3,
                                             P.content_size_flag: 0 if drop else 1})
        if drop:
            assert bytearray(fr)[4] & 0xE0 == 0, "frame %d still has a content size" % i
        out.append(struct.pack(">I", len(fr)) + fr)
    out.append(chunk[pos:])
    return b"".join(out), nframes


NOFCS_CASES = {
    # case: (how, expect success)
    "all": (lambda i, c: (c, True), True),
    "mixed": (lambda i, c: (c, i % 2 == 1), True),
    "longer": (lambda i, c: (c + c[:16] if i == 1 else c, i == 1), False),
    "shorter": (lambda i, c: (c[:-16] if i == 1 else c, i == 1), False),
}


def run_nofcs(case):
    """T10: frames without Frame_Content_Size inside bitshuffle chunks. Valid ones
    decode byte-exact (sync on a fresh context, which runs exact, then async, which
    does not); a frame decoding longer or shorter than its block is CORRUPT."""
    import numpy as np
    how, good = NOFCS_CASES[case]
    spec = SPECS[0]  # u16-default: 8 kB blocks, many frames per chunk
    with temp_dir(dir=os.path.join(ROOT, "build")) as td:
        (entry,) = make_h5([spec], td)
        _, dt, raw, ref, csz, n = entry
        e = np.dtype(dt).itemsize
        data, nframes = recompress_chunk(raw[0], e, how)
        lib = load()
        err = ct.create_string_buffer(512)
        dc = lib.sbz_dctx_create_cuda(0, KDIR.encode(), err, len(err))
        if not dc:
            print("FAIL nofcs %s: create: %s" % (case, err.value.decode()))
            return 1
        try:
            arr = (Span * 1)(Span(0, len(data)))
            if not good:
                rc = lib.sbz_dctx_bshuf_decompress(dc, data, len(data), arr, 1, e)
                msg = lib.sbz_dctx_error(dc).decode()
                if rc != SBZ_ERR_CORRUPT:
                    print("FAIL nofcs %s: rc=%d (want CORRUPT): %s" % (case, rc, msg))
                    return 1
                if decode(lib, dc, raw, e) != 0 or not buf_eq(read_buf(lib, dc, "BshufOutput"), ref):
                    print("FAIL nofcs %s: context broken after the error" % case)
                    return 1
                print("ok   nofcs %s (rc=%d %s)" % (case, rc, msg))
                return 0
            for mode in ("sync", "async"):
                fn = (lib.sbz_dctx_bshuf_decompress if mode == "sync"
                      else lib.sbz_dctx_bshuf_decompress_async)
                rc = fn(dc, data, len(data), arr, 1, e)
                if rc == 0 and mode == "async":
                    rc = lib.sbz_dctx_wait(dc)
                if rc != 0:
                    print("FAIL nofcs %s %s: rc=%d: %s"
                          % (case, mode, rc, lib.sbz_dctx_error(dc).decode()))
                    return 1
                got = read_buf(lib, dc, "BshufOutput")
                if not buf_eq(got, ref) or not any(ref):
                    print("FAIL nofcs %s %s: mismatch" % (case, mode))
                    return 1
            print("ok   nofcs %s (%d frames, chunk %d -> %d B, sync and async match h5py)"
                  % (case, nframes, len(raw[0]), len(data)))
            return 0
        finally:
            lib.sbz_dctx_destroy(dc)


def _in_mode(mode, fn, *args):
    """Run one decode at SLABITZ_ZSTD_FUSED=mode in this process (T30 G2)."""
    old = os.environ.get("SLABITZ_ZSTD_FUSED")
    os.environ["SLABITZ_ZSTD_FUSED"] = str(mode)
    try:
        return fn(*args)
    finally:
        if old is None:
            del os.environ["SLABITZ_ZSTD_FUSED"]
        else:
            os.environ["SLABITZ_ZSTD_FUSED"] = old


def main():
    from outcome import finish, data_missing
    argv = sys.argv[1:]
    if argv and argv[0] == "--h5":
        path = argv[1]
        frames = 4
        if len(argv) >= 4 and argv[2] == "--frames":
            frames = int(argv[3])
        run(["make", "-s", "-C", ROOT], check=True)
        compared, failed = run_h5(path, frames)
        finish(compared, failed, 0, unit="bytes")
    if len(argv) == 2 and argv[0] == "--one":
        compared, failed = run_one(argv[1])
        finish(compared, failed, 0, unit="bytes")
    if len(argv) == 2 and argv[0] == "--multi":
        compared, failed = run_multi(argv[1])
        finish(compared, failed, 0, unit="bytes")
    if len(argv) == 2 and argv[0] == "--corrupt":
        return run_corrupt(argv[1])   # internal subprocess (hang guard); not in the suite
    if len(argv) == 2 and argv[0] == "--nofcs":
        return run_nofcs(argv[1])     # internal subprocess (hang guard); not in the suite

    run(["make", "-s", "-C", ROOT], check=True)
    compared = 0
    bad = 0
    not_run = 0
    # T24: every decode case runs with the unshuffle fused into ExecuteSequences (=1, the
    # default: blocks up to 32 KiB; =2: every eligible block, so the fused code also runs on
    # 248/256 KiB blocks) and with the separate unshuffle kernels (=0, the oracle); all must
    # match h5py. T30 G2: one process for all the decode cases (the per-case subprocess
    # start-up was the 168 s). The corrupt-input and nofcs cases stay in a child subprocess
    # under a timeout as a hang guard: a GPU hang on corrupt input is a known failure mode
    # (a hang would otherwise stall the whole run).
    for mode in (1, 2, 0):
        for name, _a, _b, _c, _d, _e in SPECS:
            c, f = _in_mode(mode, run_one, name)
            compared += c
            bad += f
        c, f = _in_mode(mode, run_multi, MULTI[0])
        compared += c
        bad += f
    for case in ("trunc", "flip", "badblock0"):
        try:
            r = run([sys.executable, __file__, "--corrupt", case], timeout=TIMEOUT,
                    capture=True, text=True)
            if r.stdout:
                sys.stdout.write(r.stdout)
            if r.stderr:
                sys.stderr.write(r.stderr)
            bad += r.returncode != 0
        except TimeoutExpired:
            print("FAIL corrupt %s: timeout (%ds) -- GPU hang?" % (case, TIMEOUT))
            bad += 1
    for case in NOFCS_CASES:
        try:
            r = run([sys.executable, __file__, "--nofcs", case], timeout=TIMEOUT,
                    capture=True, text=True)
            if r.stdout:
                sys.stdout.write(r.stdout)
            if r.stderr:
                sys.stderr.write(r.stderr)
            bad += r.returncode != 0
        except TimeoutExpired:
            print("FAIL nofcs %s: timeout (%ds) -- GPU hang?" % (case, TIMEOUT))
            bad += 1
    examples = os.environ.get("SLABITZ_EXAMPLES") or os.path.join(ROOT, "workspace", "examples")
    paths = []
    for name in ("silicon_u16_zstd2_256k.h5", "ceo2_u32_zstd2_256k.h5"):
        path = os.path.join(examples, name)
        if os.path.exists(path):
            paths.append(path)
        else:
            not_run += data_missing("real data", path)
    for path in paths:
        for mode in (1, 2, 0):
            c, f = _in_mode(mode, run_h5, path, 16)
            compared += c
            bad += f
    finish(compared, bad, not_run, unit="bytes")


if __name__ == "__main__":
    sys.exit(main())
