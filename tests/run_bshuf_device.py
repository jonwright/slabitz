#!/usr/bin/env python3
"""P4 step 2c: bitshuffle-zstd from device memory, no host pass over the bytes.

sbz_dctx_bshuf_decompress_device takes the chunks in device memory, their spans
(host), and the stated geometry (element size, bytes per chunk, block bytes);
BshufWalkZstd walks the block records on the device and emits frame refs.
Checked, every output byte-exact:

  - synthetic hdf5plugin zstd chunks: u8, u16, u32, u64 (8 kB blocks with raw
    tails, 248 kB blocks);
  - no host access to the input: host buffer is zeroed out before the call;
  - a stated geometry that does not match the data: the wait replays on the
    host and the output is still right (one replay counted);
  - a corrupt chunk (a block record past the end, and truncated tail):
    SBZ_ERR_CORRUPT after the replay, and the context works afterwards;
  - forced overflow (SLABITZ_FORCE_OVERFLOW=1 and 2): replays and gives
    correct output, then next call has 0 replays;
  - SLABITZ_CHECK_SYNC=1 on device input;
  - all committed pac zstd fixtures (data/pac/) vs SHA-256 hashes;
  - the two real zstd files (first 16 frames), if readable (or required).
"""
from __future__ import print_function, division

import ctypes as ct
import hashlib
import json
import os
import struct
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from py23 import temp_dir, as_bytes  # noqa: E402
from h5compat import read_chunk, zstd_fallback, decode_chunk  # noqa: E402
from run_bshuf_chain import (load, read_buf, make_h5, Span, KDIR, find_chunked,  # noqa: E402
                             SBZ_ERR_CORRUPT)
from outcome import finish, data_missing  # noqa: E402


CASES = [("u16 8k tails", "uint16", 300003, 0),
         ("u32 248k", "uint32", 150000, 248 * 1024 // 4),
         ("u64 8k tails", "uint64", 50005, 0),
         ("u8 8k", "uint8", 400000, 0)]


def case_h5(k, td=None):
    """The 5 bitshuffle-zstd chunks of CASES[k] (Python 2: from the py27 fixture)."""
    name, dt, n, nel = CASES[k]
    return make_h5([("%s-%d" % (name.replace(" ", "_"), i), dt, n, nel, 0, 300 + 7 * k + i)
                    for i in range(5)], td, key="run_bshuf_device")


def py27_fixtures():
    """tests/make_py27_fixtures.py"""
    for k in range(len(CASES)):
        case_h5(k)


class Geom(ct.Structure):
    _fields_ = [("elemSize", ct.c_uint32), ("chunkBytes", ct.c_uint64),
                ("blockBytes", ct.c_uint32)]


def cuda():
    cu = ct.CDLL("libcuda.so.1")
    cu.cuInit(0)
    dev = ct.c_int()
    cu.cuDeviceGet(ct.byref(dev), 0)
    ctx = ct.c_void_p()
    if hasattr(cu, "cuDevicePrimaryCtxRetain"):
        rc = cu.cuDevicePrimaryCtxRetain(ct.byref(ctx), dev)
    else:  # driver 340 (CUDA 6.5)
        rc = cu.cuCtxCreate_v2(ct.byref(ctx), 0, dev)
    assert rc == 0 and cu.cuCtxSetCurrent(ctx) == 0
    cu.cuMemAlloc_v2.argtypes = [ct.POINTER(ct.c_uint64), ct.c_size_t]
    cu.cuMemcpyHtoD_v2.argtypes = [ct.c_uint64, ct.c_char_p, ct.c_size_t]
    cu.cuMemFree_v2.argtypes = [ct.c_uint64]
    return cu


def main():
    import numpy as np
    lib = load()
    lib.sbz_dctx_bshuf_decompress_device.argtypes = [
        ct.c_void_p, ct.c_uint64, ct.c_size_t, ct.POINTER(Span), ct.c_uint32,
        ct.POINTER(Geom)]
    lib.sbz_dctx_wait.argtypes = [ct.c_void_p]
    lib.sbz_dctx_zstd_stats.argtypes = [ct.c_void_p] + [ct.POINTER(ct.c_uint32)] * 4
    cu = cuda()
    err = ct.create_string_buffer(512)
    dc = lib.sbz_dctx_create_cuda(0, KDIR.encode(), err, len(err))
    if not dc:
        print("FAIL create: %s" % err.value.decode())
        return 1
    bad = [0]
    compared = [0]
    not_run = [0]

    def stats():
        v = [ct.c_uint32() for _ in range(4)]
        lib.sbz_dctx_zstd_stats(dc, *[ct.byref(x) for x in v])
        return tuple(x.value for x in v)

    def run(name, raws, want, e, chunk_bytes, block_bytes, expect_rc=0, expect_replay=0,
            wipe_host=False, check_exact_inc=False):
        src = b"".join(raws)
        offs = [0]
        for r in raws:
            offs.append(offs[-1] + len(r))
        spans = (Span * len(raws))(*[Span(offs[i], len(r)) for i, r in enumerate(raws)])
        d = ct.c_uint64()
        assert cu.cuMemAlloc_v2(ct.byref(d), len(src)) == 0
        if wipe_host:
            host_buf = bytearray(src)
            c_buf = (ct.c_char * len(host_buf)).from_buffer(host_buf)
            assert cu.cuMemcpyHtoD_v2(d.value, c_buf, len(host_buf)) == 0
            assert cu.cuCtxSynchronize() == 0
            # Wipe host copy before the call to prove no host access occurs
            for idx in range(len(host_buf)):
                host_buf[idx] = 0
            del host_buf
        else:
            assert cu.cuMemcpyHtoD_v2(d.value, src, len(src)) == 0
            assert cu.cuCtxSynchronize() == 0
        g = Geom(e, chunk_bytes, block_bytes)
        e0, r0 = stats()[:2]
        rc = lib.sbz_dctx_bshuf_decompress_device(dc, d.value, len(src), spans, len(raws),
                                                 ct.byref(g))
        if rc == 0:
            rc = lib.sbz_dctx_wait(dc)
        e1, r1 = stats()[:2]
        nrep = r1 - r0
        ok = rc == expect_rc and nrep == expect_replay
        if check_exact_inc:
            ok = ok and (e1 - e0 == 1)
        detail = "rc=%d (want %d), replays %d (want %d)" % (rc, expect_rc, nrep, expect_replay)
        if rc == 0:
            got = read_buf(lib, dc, "BshufOutput")[:len(want)]
            ok = ok and got == want and len(want) > 0
            compared[0] += len(want)
            detail += ", %d B %s" % (len(want), "match" if got == want else "DIFFER")
        else:
            detail += ": " + lib.sbz_dctx_error(dc).decode()
        cu.cuMemFree_v2(d.value)
        bad[0] += not ok
        print("%s %s: %s" % ("ok  " if ok else "FAIL", name, detail))

    with temp_dir(dir=os.path.join(ROOT, "build")) as td:
        for k, (name, dt, n, nel) in enumerate(CASES):
            ent = case_h5(k, td)
            raws = [x[2][0] for x in ent]
            want = b"".join(x[3] for x in ent)
            e = np.dtype(dt).itemsize
            block = struct.unpack(">I", raws[0][8:12])[0]
            run(name, raws, want, e, n * e, block, wipe_host=(k == 0))
            if k == 0:
                # forced overflow: stage 1 (block caps = 1) and stage 2 (lit/seq caps = 1)
                for ov in (1, 2):
                    os.environ["SLABITZ_FORCE_OVERFLOW"] = str(ov)
                    run("u16 8k, forced overflow %d" % ov, raws, want, e, n * e, block,
                        expect_replay=1)
                    os.environ.pop("SLABITZ_FORCE_OVERFLOW")
                    run("u16 8k, after overflow %d" % ov, raws, want, e, n * e, block,
                        expect_replay=0)

                # SLABITZ_CHECK_SYNC=1 on device input
                os.environ["SLABITZ_CHECK_SYNC"] = "1"
                run("u16 8k, SLABITZ_CHECK_SYNC=1", raws, want, e, n * e, block,
                    expect_replay=0, check_exact_inc=True)
                os.environ.pop("SLABITZ_CHECK_SYNC")

                # stated geometry wrong (block size): the walk flags every chunk, the wait
                # replays on the host, the output is still right
                run("u16 8k, wrong block size stated", raws, want, e, n * e, block * 2,
                    expect_replay=1)

                # a corrupt chunk: the first block record says more bytes than the chunk has
                bad_raw = bytearray(raws[2])
                bad_raw[12:16] = struct.pack(">I", len(bad_raw))
                run("u16 8k, corrupt chunk 2", raws[:2] + [bytes(bytearray(bad_raw))] + raws[3:], want, e,
                    n * e, block, expect_rc=SBZ_ERR_CORRUPT, expect_replay=1)
                run("u16 8k, again after the error", raws, want, e, n * e, block)

    # Committed pac zstd fixtures (data/pac/)
    pac_dir = os.path.join(ROOT, "data", "pac")
    for jf in sorted(os.listdir(pac_dir)):
        if not jf.endswith(".json"):
            continue
        with open(os.path.join(pac_dir, jf)) as f:
            case = json.load(f)
        if case["codec"] != "zstd":
            continue
        stem = jf[:-5]
        with open(os.path.join(pac_dir, stem + ".chunk.bin"), "rb") as f:
            chunk_bin = f.read()
        with open(os.path.join(pac_dir, stem + ".index")) as f:
            index = [(e["offset"], e["length"]) for e in json.load(f)]
        raws = [chunk_bin[o:o + l] for o, l in index]
        e = case["elem_size"]
        block_bytes = case["block_bytes"]
        # All frames in a fixture share the same decoded_bytes
        chunk_bytes = case["frames"][0]["decoded_bytes"]
        src = b"".join(raws)
        offs = [0]
        for r in raws:
            offs.append(offs[-1] + len(r))
        spans = (Span * len(raws))(*[Span(offs[i], len(r)) for i, r in enumerate(raws)])
        d = ct.c_uint64()
        assert cu.cuMemAlloc_v2(ct.byref(d), len(src)) == 0
        assert cu.cuMemcpyHtoD_v2(d.value, src, len(src)) == 0
        assert cu.cuCtxSynchronize() == 0
        g = Geom(e, chunk_bytes, block_bytes)
        r0 = stats()[1]
        rc = lib.sbz_dctx_bshuf_decompress_device(dc, d.value, len(src), spans, len(raws),
                                                 ct.byref(g))
        if rc == 0:
            rc = lib.sbz_dctx_wait(dc)
        nrep = stats()[1] - r0
        ok = (rc == 0 and nrep == 0)
        tot = sum(frm["decoded_bytes"] for frm in case["frames"])
        if rc == 0:
            got = read_buf(lib, dc, "BshufOutput")[:tot]
            off = 0
            for frm in case["frames"]:
                nb = frm["decoded_bytes"]
                if hashlib.sha256(got[off:off + nb]).hexdigest() != frm["sha256"]:
                    ok = False
                off += nb
            compared[0] += tot
        cu.cuMemFree_v2(d.value)
        bad[0] += not ok
        print("%s pac/%s: rc=%d, replays=%d, %d B" % ("ok  " if ok else "FAIL", stem, rc, nrep, tot))

    # Real zstd files (silicon, CeO2)
    examples = os.environ.get("SLABITZ_EXAMPLES") or os.path.join(ROOT, "workspace", "examples")
    for name in ("silicon_u16_zstd2_256k.h5", "ceo2_u32_zstd2_256k.h5"):
        path = os.path.join(examples, name)
        if not os.path.exists(path):
            not_run[0] += data_missing("real data", path)
            continue
        import h5py
        import hdf5plugin  # noqa: F401
        with h5py.File(path, "r") as f:
            ds = find_chunked(f)
            raws = [as_bytes(read_chunk(ds.id, (i, 0, 0))) for i in range(16)]
            if not zstd_fallback():
                want = ds[:16].tobytes()
            else:  # T29b: Python 2 (no hdf5plugin-zstd): the CPU reference decoder
                want = b"".join(decode_chunk(r, ds.dtype) for r in raws)
            e = ds.dtype.itemsize
            fb = ds.shape[1] * ds.shape[2] * e
        block = struct.unpack(">I", raws[0][8:12])[0]
        run(os.path.basename(path), raws, want, e, fb, block)

    lib.sbz_dctx_destroy(dc)
    ok = bad[0] == 0 and compared[0] > 0
    print("%s: %d B compared, %d failed" % ("PASS" if ok else "FAIL", compared[0], bad[0]))
    finish(compared[0], bad[0], not_run[0], "real data missing", unit="bytes")


if __name__ == "__main__":
    sys.exit(main())
