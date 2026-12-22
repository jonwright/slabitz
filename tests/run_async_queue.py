#!/usr/bin/env python3
"""T25: several public API calls in flight before one sbz_ctx_wait.

Each case reproduces one finding of the 2026-12-03 review
(docs/archive/dev/T25_async_api_correctness.md):
  1.1  host-path zstd call whose scratch overflows: the wait must re-decode it
       into the caller's dev_dst, not into an internal buffer
  1.2  overflow in a call that is not the last one queued: dev_err says
       SBZ_ERR_RETRY on the device, the wait re-decodes it
  1.3  encoder overflow followed by another queued encode: the wait reports it
  1.4  more than 4 device-walk calls queued while the GPU is behind: each call
       keeps its own block tables
  1.6  (--small, under compute-sanitizer) caller dev_src sized exactly
  1.7  a corrupt LZ4 call, then a valid zstd call: no stale CORRUPT
  2.1  Python Decoder.decode with chunks of different sizes: ValueError
Every case prints the bytes it compared; the total must be nonzero.
py2/py3 subset.
"""
from __future__ import print_function, division

import ctypes as ct
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from run_api import (load_lib, cuda, d_alloc, d_to_bytes, d_to_int32s, make_spans,  # noqa: E402
                     geom_from_chunk, read_h5_frames, Chunk, SBZ_OK, SBZ_ERR_CORRUPT,
                     SBZ_ERR_LIMIT, SBZ_CODEC_LZ4, SBZ_CODEC_ZSTD)
from run_bshuf_chain import KDIR  # noqa: E402
from outcome import finish, data_missing  # noqa: E402
from paths import example  # noqa: E402

SBZ_ERR_RETRY = -9
SMALL = "--small" in sys.argv
COMPARED = [0]
FAILED = []
NOT_RUN = [0]
_REPORTED_MISSING = set()


def path(name):
    """The data file's path, or None if it is missing (a case to not run)."""
    p = example(name)
    if not os.path.exists(p):
        return None
    return p


def _report_missing(fname):
    """Emit a data_missing() line once per missing file; returns its count."""
    p = example(fname)
    if p in _REPORTED_MISSING:
        return 0
    _REPORTED_MISSING.add(p)
    return data_missing("real data", p)


def check(name, ok, msg=""):
    if ok:
        print("ok   %s" % name)
    else:
        print("FAIL %s %s" % (name, msg))
        FAILED.append(name)


def compare(cu, name, d_dst, wants, stride=None):
    """compare frames in d_dst with wants; count the bytes compared"""
    bad = []
    off = 0
    for i, w in enumerate(wants):
        o = i * stride if stride else off
        got = d_to_bytes(cu, d_dst + o, len(w))
        if got != w:
            bad.append(i)
        COMPARED[0] += len(w)
        off += len(w)
    check(name, not bad, "frames differ: %s" % bad[:8])
    return not bad


def ctx_forced(lib, force):
    """A context whose call `force` = "<mode>@<k>" overflows (SLABITZ_FORCE_OVERFLOW,
    read by the library at create)."""
    os.environ["SLABITZ_FORCE_OVERFLOW"] = force
    try:
        return lib.sbz_ctx_create(0, KDIR.encode(), None, 0)
    finally:
        os.environ.pop("SLABITZ_FORCE_OVERFLOW")


class Data(object):
    def __init__(self, fname, n):
        self.fname = fname
        p = path(fname)
        self.missing = p is None
        if self.missing:
            return
        self.raws, self.wants, self.elem = read_h5_frames(p, n)
        self.src, self.spans = make_spans(self.raws)
        self.geom = geom_from_chunk(self.raws[0], self.elem)
        self.out = sum(len(w) for w in self.wants)
        self.n = len(self.raws)


def upload(cu, data, slack=0):
    """an allocation of len(data) + slack bytes holding data"""
    p = d_alloc(cu, len(data) + slack)
    assert cu.cuMemcpyHtoD_v2(p, data, len(data)) == 0
    assert cu.cuStreamSynchronize(None) == 0  # landed: sbzlib.upload says why
    return p


def case_host_overflow(lib, cu, si, ce):
    """1.1: host path, a call that needs more scratch than learned so far"""
    ctx = ctx_forced(lib, "2@1")  # literal/sequence capacity 1 in the second call
    d_dst = d_alloc(cu, ce.out)
    d_err = d_alloc(cu, 4 * ce.n)
    try:
        one_src, one_sp = make_spans(si.raws[:1])
        rc = lib.sbz_bshuf_decode(ctx, SBZ_CODEC_ZSTD, si.elem, one_src, 0, one_sp, 1,
                                  d_dst, 0, ce.out, d_err, None)
        check("1.1 warm-up call", rc == SBZ_OK and lib.sbz_ctx_wait(ctx) == SBZ_OK)
        rc = lib.sbz_bshuf_decode(ctx, SBZ_CODEC_ZSTD, ce.elem, ce.src, 0, ce.spans, ce.n,
                                  d_dst, 0, ce.out, d_err, None)
        check("1.1 queue", rc == SBZ_OK, lib.sbz_ctx_error(ctx))
        rc = lib.sbz_ctx_wait(ctx)
        check("1.1 wait", rc == SBZ_OK, "rc %d %s" % (rc, lib.sbz_ctx_error(ctx)))
        compare(cu, "1.1 output after the re-decode", d_dst, ce.wants)
        errs = d_to_int32s(cu, d_err, ce.n)
        check("1.1 dev_err all 0", errs == [0] * ce.n, str(errs))
    finally:
        cu.cuMemFree_v2(d_dst)
        cu.cuMemFree_v2(d_err)
        lib.sbz_ctx_destroy(ctx)


def case_queued_overflow(lib, cu, si, ce, device):
    """1.2: three calls queued, the first overflows; one wait"""
    tag = "1.2 %s" % ("device" if device else "host")
    ctx = ctx_forced(lib, "2@0")
    stream = ct.c_void_p()
    assert cu.cuStreamCreate(ct.byref(stream), 1) == 0
    jobs = [ce, si, ce]
    d_srcs = [upload(cu, j.src, 64) for j in jobs]
    d_dsts = [d_alloc(cu, j.out) for j in jobs]
    d_errs = [d_alloc(cu, 4 * j.n) for j in jobs]
    try:
        for k, j in enumerate(jobs):
            if device:
                rc = lib.sbz_bshuf_decode_device(ctx, SBZ_CODEC_ZSTD, ct.byref(j.geom), d_srcs[k],
                                                 j.spans, j.n, d_dsts[k], 0, j.out, d_errs[k],
                                                 stream)
            else:
                rc = lib.sbz_bshuf_decode(ctx, SBZ_CODEC_ZSTD, j.elem, j.src, d_srcs[k], j.spans,
                                          j.n, d_dsts[k], 0, j.out, d_errs[k], stream)
            check("%s queue %d" % (tag, k), rc == SBZ_OK, lib.sbz_ctx_error(ctx))
        assert cu.cuStreamSynchronize(stream) == 0
        errs0 = d_to_int32s(cu, d_errs[0], jobs[0].n)
        check("%s dev_err of the overflowed call before the wait" % tag,
              errs0 == [SBZ_ERR_RETRY] * jobs[0].n, str(errs0[:4]))
        rc = lib.sbz_ctx_wait(ctx)
        check("%s wait" % tag, rc == SBZ_OK, "rc %d %s" % (rc, lib.sbz_ctx_error(ctx)))
        for k, j in enumerate(jobs):
            compare(cu, "%s output %d" % (tag, k), d_dsts[k], j.wants)
            errs = d_to_int32s(cu, d_errs[k], j.n)
            check("%s dev_err %d all 0 after the wait" % (tag, k), errs == [0] * j.n,
                  str(errs[:4]))
    finally:
        for p in d_srcs + d_dsts + d_errs:
            cu.cuMemFree_v2(p)
        cu.cuStreamDestroy_v2(stream)
        lib.sbz_ctx_destroy(ctx)


def case_encode_overflow(lib, cu):
    """1.3: encode k overflows dst_capacity, encode k+1 is queued before the wait"""
    import numpy as np
    ctx = lib.sbz_ctx_create(0, KDIR.encode(), None, 0)
    fb, blk = 65536, 8192
    cap = lib.sbz_bshuf_encode_bound(2, blk, 1, fb)
    frame = np.random.RandomState(7).randint(0, 60000, size=fb // 2).astype(np.uint16)
    d_src = upload(cu, frame.tobytes())
    d_dst = [d_alloc(cu, cap) for _ in range(3)]
    d_offs = [d_alloc(cu, 16) for _ in range(3)]
    try:
        for codec in (SBZ_CODEC_ZSTD, SBZ_CODEC_LZ4):
            caps = [64, cap, cap]
            for k in range(3):
                rc = lib.sbz_bshuf_encode_device(ctx, codec, 2, blk, d_src, 1, fb, d_dst[k],
                                                 caps[k], d_offs[k], None)
                assert rc == SBZ_OK
            rc = lib.sbz_ctx_wait(ctx)
            check("1.3 codec %d: wait reports the overflow of call 0" % codec,
                  rc == SBZ_ERR_LIMIT, "rc %d" % rc)
            rc = lib.sbz_ctx_wait(ctx)
            check("1.3 codec %d: a second wait is clean" % codec, rc == SBZ_OK, "rc %d" % rc)
            COMPARED[0] += 4
    finally:
        for p in [d_src] + d_dst + d_offs:
            cu.cuMemFree_v2(p)
        lib.sbz_ctx_destroy(ctx)


def case_staging_ring(lib, cu, si, codec, ncalls=8):
    """1.4: ncalls device-walk calls with different chunk tables queued behind a long
    memset (the GPU is behind); then one wait"""
    tag = "1.4 codec %d" % codec
    ctx = lib.sbz_ctx_create(0, KDIR.encode(), None, 0)
    stream = ct.c_void_p()
    assert cu.cuStreamCreate(ct.byref(stream), 1) == 0
    n = si.n
    d_src = upload(cu, si.src, 64)
    d_dsts = [d_alloc(cu, si.out) for _ in range(ncalls)]
    big_n = 1 << 26  # 256 MiB, set 64 times: 16 GiB of work that fits on a 4 GB card
    d_big = d_alloc(cu, 4 * big_n)
    cu.cuMemsetD32Async.argtypes = [ct.c_uint64, ct.c_uint, ct.c_size_t, ct.c_void_p]
    try:
        # warm-up: allocations happen here, not while the ring is under test
        sp = si.spans
        assert lib.sbz_bshuf_decode_device(ctx, codec, ct.byref(si.geom), d_src, sp, n,
                                           d_dsts[0], 0, si.out, 0, stream) == SBZ_OK
        assert lib.sbz_ctx_wait(ctx) == SBZ_OK
        for _ in range(64):
            assert cu.cuMemsetD32Async(d_big, 0x12345678, big_n, stream) == 0
        orders = []
        keep = []
        for k in range(ncalls):
            order = [(i + k) % n for i in range(n)]
            spk = (Chunk * n)()
            for i, c in enumerate(order):
                spk[i] = Chunk(sp[c].offs, sp[c].size)
            keep.append(spk)
            orders.append(order)
            rc = lib.sbz_bshuf_decode_device(ctx, codec, ct.byref(si.geom), d_src, spk, n,
                                             d_dsts[k], 0, si.out, 0, stream)
            check("%s queue %d" % (tag, k), rc == SBZ_OK, lib.sbz_ctx_error(ctx))
        print("%s: the GPU was %s when the last call was queued"
              % (tag, "behind" if cu.cuStreamQuery(stream) == 600 else "NOT behind"))
        rc = lib.sbz_ctx_wait(ctx)
        check("%s wait" % tag, rc == SBZ_OK, "rc %d %s" % (rc, lib.sbz_ctx_error(ctx)))
        for k in range(ncalls):
            compare(cu, "%s output %d" % (tag, k), d_dsts[k], [si.wants[c] for c in orders[k]])
    finally:
        for p in [d_src, d_big] + d_dsts:
            cu.cuMemFree_v2(p)
        cu.cuStreamDestroy_v2(stream)
        lib.sbz_ctx_destroy(ctx)


def case_stale_lz4_status(lib, cu, lz):
    """1.7: corrupt LZ4 call, then a context's first plain zstd call"""
    from zstd_compat import zstd
    ctx = lib.sbz_ctx_create(0, KDIR.encode(), None, 0)
    raws = list(lz.raws)
    bad = bytearray(raws[1])
    for i in range(40, min(len(bad), 4000)):
        bad[i] = 0xFF
    raws[1] = bytes(bytearray(bad))
    src, spans = make_spans(raws)
    d_dst = d_alloc(cu, lz.out)
    d_err = d_alloc(cu, 4 * lz.n)
    try:
        rc = lib.sbz_bshuf_decode(ctx, SBZ_CODEC_LZ4, lz.elem, src, 0, spans, lz.n, d_dst, 0,
                                  lz.out, d_err, None)
        if rc == SBZ_OK:
            rc = lib.sbz_ctx_wait(ctx)
        check("1.7 corrupt LZ4 call fails", rc == SBZ_ERR_CORRUPT, "rc %d" % rc)
        plain = bytes(bytearray(range(256))) * 4096
        frame = zstd.compress(plain, 3)
        rc = lib.sbz_zstd_decode(ctx, frame, len(frame), 0, None, 1, d_dst, lz.out, d_err, None)
        check("1.7 zstd queue", rc == SBZ_OK, lib.sbz_ctx_error(ctx))
        rc = lib.sbz_ctx_wait(ctx)
        check("1.7 zstd wait after a corrupt LZ4 call", rc == SBZ_OK,
              "rc %d %s" % (rc, lib.sbz_ctx_error(ctx)))
        compare(cu, "1.7 zstd output", d_dst, [plain])
    finally:
        cu.cuMemFree_v2(d_dst)
        cu.cuMemFree_v2(d_err)
        lib.sbz_ctx_destroy(ctx)


def case_tight_dev_src(lib, cu, ce):
    """1.6: dev_src with exactly the 64 bytes of slack include/slabitz.h requires
    (run under compute-sanitizer: any read further out is reported). Without the
    slack, ParseFrames reads the last partial 32-bit word (1-3 bytes past the input)
    and ExecuteSequences reads literals ahead (memcheck, 2026-12-05)."""
    ctx = lib.sbz_ctx_create(0, KDIR.encode(), None, 0)
    d_src = upload(cu, ce.src, 64)
    d_dst = d_alloc(cu, ce.out)
    try:
        for device in (True, False):
            if device:
                rc = lib.sbz_bshuf_decode_device(ctx, SBZ_CODEC_ZSTD, ct.byref(ce.geom), d_src,
                                                 ce.spans, ce.n, d_dst, 0, ce.out, 0, None)
            else:
                rc = lib.sbz_bshuf_decode(ctx, SBZ_CODEC_ZSTD, ce.elem, ce.src, d_src, ce.spans,
                                          ce.n, d_dst, 0, ce.out, 0, None)
            if rc == SBZ_OK:
                rc = lib.sbz_ctx_wait(ctx)
            check("1.6 dev_src + 64 B slack (%s)" % ("device" if device else "host"), rc == SBZ_OK,
                  "rc %d" % rc)
            compare(cu, "1.6 output (%s)" % ("device" if device else "host"), d_dst, ce.wants)
    finally:
        for p in (d_src, d_dst):
            cu.cuMemFree_v2(p)
        lib.sbz_ctx_destroy(ctx)


def case_python_mixed_sizes(si):
    """2.1: Decoder.decode with one chunk of another frame size"""
    import numpy as np
    import slabitz
    raws_a = si.raws[:2]
    h, w = 2162, 2068
    small = np.zeros((h // 2, w), np.uint16)
    small[::7, ::5] = 3
    dec = slabitz.Decoder()
    raw_b = bytes(bytearray(dec.encode(small, codec=slabitz.ZSTD)))
    try:
        dec.decode([raws_a[0], raw_b], codec=slabitz.ZSTD, dtype=np.uint16, shape=(h, w))
        dec.wait()
        check("2.1 mixed frame sizes raise ValueError", False, "no exception")
    except ValueError as e:
        check("2.1 mixed frame sizes raise ValueError", True)
        print("     (%s)" % e)
    COMPARED[0] += 1


def main():
    lib = load_lib()
    lib.sbz_ctx_error.restype = ct.c_char_p
    cu = cuda()
    nfr = 2 if SMALL else 16
    si = Data("silicon_u16_zstd2_256k.h5", nfr)
    ce = Data("ceo2_u32_zstd2_256k.h5", nfr)
    needed = [si, ce]
    if not SMALL:
        lz = Data("silicon_lz4.h5", 4)
        lz16 = Data("silicon_lz4.h5", 16)
        needed += [lz, lz16]
    # Every case depends on the real data; if any of it is missing the whole
    # script is NOT RUN (nothing compared), not a partial pass.
    missing = [d for d in needed if d.missing]
    for d in missing:
        NOT_RUN[0] += _report_missing(d.fname)
    if not missing:
        if SMALL:
            case_tight_dev_src(lib, cu, ce)
            case_queued_overflow(lib, cu, si, ce, True)
        else:
            case_host_overflow(lib, cu, si, ce)
            case_queued_overflow(lib, cu, si, ce, True)
            case_queued_overflow(lib, cu, si, ce, False)
            case_encode_overflow(lib, cu)
            case_staging_ring(lib, cu, si, SBZ_CODEC_ZSTD)
            case_staging_ring(lib, cu, lz16, SBZ_CODEC_LZ4)
            case_stale_lz4_status(lib, cu, lz)
            case_tight_dev_src(lib, cu, ce)
            case_python_mixed_sizes(si)
    print("compared %d bytes, %d failed checks" % (COMPARED[0], len(FAILED)))
    finish(COMPARED[0], len(FAILED), NOT_RUN[0], unit="bytes")


if __name__ == "__main__":
    raise SystemExit(main())
