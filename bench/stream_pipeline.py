#!/usr/bin/env python3
"""T21e: Upload/decode overlap benchmark using the public C API (include/slabitz.h).

Alternates 2 contexts across 2 decode streams and 1 dedicated upload stream with
CUDA events so H2D upload of batch n+1 overlaps GPU decode of batch n.

Reports upload_only, device_only, and pipelined times (ms/call, ms/frame) and
the ratio pipelined / max(upload_only, device_only), plus byte-exactness and
zero-allocation checks.

Usage:
  SLABITZ_EXAMPLES=/path/to/examples python3 bench/stream_pipeline.py [--frames 16]
"""
from __future__ import print_function, division

import argparse
import ctypes as ct
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import run_api as ra  # noqa: E402
from py23 import perf_counter, median  # noqa: E402
from paths import examples as paths_examples  # noqa: E402

SBZ_CODEC_LZ4 = 1
SBZ_CODEC_ZSTD = 2

DEFAULT_FILES = [
    ("silicon_lz4", "silicon_lz4.h5", SBZ_CODEC_LZ4),
    ("silicon_zstd", "silicon_u16_zstd2_256k.h5", SBZ_CODEC_ZSTD),
    ("ceo2_lz4", "ceo2_lz4.h5", SBZ_CODEC_LZ4),
    ("ceo2_zstd", "ceo2_u32_zstd2_256k.h5", SBZ_CODEC_ZSTD),
]


def bench_case(lib, cu, cu_ctx, label, path, codec, nframes, reps, pipeline_calls):
    assert cu.cuCtxSetCurrent(cu_ctx) == 0
    raws, wants, elem_size = ra.read_h5_frames(path, max_frames=nframes)
    assert len(raws) == nframes, "%s: only %d frames" % (label, len(raws))
    src_bytes, spans = ra.make_spans(raws)
    geom = ra.geom_from_chunk(raws[0], elem_size)
    frame_bytes = geom.chunkBytes
    total_out = nframes * frame_bytes
    want_concat = b"".join(wants)
    assert len(want_concat) == total_out and total_out > 0

    kdir = os.environ.get("SLABITZ_KERNEL_DIR", os.path.join(ROOT, "build")).encode()
    ctxs = []
    streams = []
    up_stream = ct.c_void_p()
    assert cu.cuStreamCreate(ct.byref(up_stream), 1) == 0

    h_in = []
    d_in = []
    d_out = []
    d_err = []
    up_ev = []
    dec_ev = []
    for _ in range(2):
        err = ct.create_string_buffer(512)
        c = lib.sbz_ctx_create(0, kdir, err, len(err))
        assert c, err.value.decode()
        ctxs.append(c)
        s = ct.c_void_p()
        assert cu.cuStreamCreate(ct.byref(s), 1) == 0
        streams.append(s)
        h_in.append(ra.h_alloc_pinned(cu, src_bytes))
        d_in.append(ra.d_alloc(cu, len(src_bytes)))
        d_out.append(ra.d_alloc(cu, total_out))
        d_err.append(ra.d_alloc(cu, nframes * 4))
        e1, e2 = ct.c_void_p(), ct.c_void_p()
        assert cu.cuEventCreate(ct.byref(e1), 2) == 0
        assert cu.cuEventCreate(ct.byref(e2), 2) == 0
        up_ev.append(e1)
        dec_ev.append(e2)

    try:
        # Warmup both contexts and verify byte-exactness
        for slot in range(2):
            assert cu.cuMemcpyHtoDAsync_v2(d_in[slot], h_in[slot].value, len(src_bytes), up_stream) == 0
            assert cu.cuStreamSynchronize(up_stream) == 0
            rc = lib.sbz_bshuf_decode_device(
                ctxs[slot], codec, ct.byref(geom), d_in[slot], spans, nframes,
                d_out[slot], 0, total_out, d_err[slot], streams[slot])
            assert rc == 0, lib.sbz_ctx_error(ctxs[slot]).decode()
            assert lib.sbz_ctx_wait(ctxs[slot]) == 0
            got = ra.d_to_bytes(cu, d_out[slot], total_out)
            assert got == want_concat, "%s slot %d mismatch" % (label, slot)
            errs = ra.d_to_int32s(cu, d_err[slot], nframes)
            assert all(x == 0 for x in errs), "%s dev_err=%r" % (label, errs)

        allocs_before = [lib.sbz_ctx_alloc_count(c) for c in ctxs]

        # 1. Upload only
        up_times = []
        for _ in range(reps):
            t0 = perf_counter()
            assert cu.cuMemcpyHtoDAsync_v2(d_in[0], h_in[0].value, len(src_bytes), up_stream) == 0
            assert cu.cuStreamSynchronize(up_stream) == 0
            up_times.append((perf_counter() - t0) * 1e3)
        up_med = median(up_times)

        # 2. Device decode only (input already on device)
        dev_times = []
        for _ in range(reps):
            t0 = perf_counter()
            rc = lib.sbz_bshuf_decode_device(
                ctxs[0], codec, ct.byref(geom), d_in[0], spans, nframes,
                d_out[0], 0, total_out, d_err[0], streams[0])
            assert rc == 0
            assert lib.sbz_ctx_wait(ctxs[0]) == 0
            dev_times.append((perf_counter() - t0) * 1e3)
        dev_med = median(dev_times)

        # 3. Pipelined upload + decode (2 contexts, 2 decode streams, 1 upload stream)
        pipe_times = []
        for _ in range(reps):
            assert cu.cuEventRecord(dec_ev[0], streams[0]) == 0
            assert cu.cuEventRecord(dec_ev[1], streams[1]) == 0
            t0 = perf_counter()
            for it in range(pipeline_calls):
                slot = it & 1
                if it >= 2:
                    assert lib.sbz_ctx_wait(ctxs[slot]) == 0
                assert cu.cuStreamWaitEvent(up_stream, dec_ev[slot], 0) == 0
                assert cu.cuMemcpyHtoDAsync_v2(
                    d_in[slot], h_in[slot].value, len(src_bytes), up_stream) == 0
                assert cu.cuEventRecord(up_ev[slot], up_stream) == 0
                assert cu.cuStreamWaitEvent(streams[slot], up_ev[slot], 0) == 0
                rc = lib.sbz_bshuf_decode_device(
                    ctxs[slot], codec, ct.byref(geom), d_in[slot], spans, nframes,
                    d_out[slot], 0, total_out, d_err[slot], streams[slot])
                assert rc == 0
                assert cu.cuEventRecord(dec_ev[slot], streams[slot]) == 0
            for slot in range(2):
                assert lib.sbz_ctx_wait(ctxs[slot]) == 0
            pipe_times.append(((perf_counter() - t0) * 1e3) / pipeline_calls)
        pipe_med = median(pipe_times)

        allocs_after = [lib.sbz_ctx_alloc_count(c) for c in ctxs]
        assert allocs_after == allocs_before, "allocs grew: %r -> %r" % (allocs_before, allocs_after)

        bound = max(up_med, dev_med)
        ratio = pipe_med / bound
        print("%-14s up=%.3f ms (%.3f/fr)  dev=%.3f ms (%.3f/fr)  pipe=%.3f ms (%.3f/fr)  "
              "ratio=%.3f  compared=%d B  allocs=0" % (
                  label, up_med, up_med / nframes, dev_med, dev_med / nframes,
                  pipe_med, pipe_med / nframes, ratio, total_out))
        return ratio, total_out
    finally:
        for i in range(2):
            cu.cuEventDestroy_v2(up_ev[i])
            cu.cuEventDestroy_v2(dec_ev[i])
            cu.cuStreamDestroy_v2(streams[i])
            cu.cuMemFree_v2(d_in[i])
            cu.cuMemFree_v2(d_out[i])
            cu.cuMemFree_v2(d_err[i])
            cu.cuMemFreeHost(h_in[i])
            lib.sbz_ctx_destroy(ctxs[i])
        cu.cuStreamDestroy_v2(up_stream)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--calls", type=int, default=12)
    a = ap.parse_args()

    ex_dir = paths_examples()
    lib = ra.load_lib()
    cu = ra.cuda()
    cu_ctx = ct.c_void_p()
    cu.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
    cu.cuCtxSetCurrent.argtypes = [ct.c_void_p]
    assert cu.cuCtxGetCurrent(ct.byref(cu_ctx)) == 0

    total_compared = 0
    for label, fn, codec in DEFAULT_FILES:
        path = os.path.join(ex_dir, fn)
        if not os.path.exists(path):
            raise SystemExit("missing example file: %s" % path)
        _, cmp_b = bench_case(lib, cu, cu_ctx, label, path, codec, a.frames, a.reps, a.calls)
        total_compared += cmp_b
    print("PASS: total compared=%d B" % total_compared)


if __name__ == "__main__":
    main()
