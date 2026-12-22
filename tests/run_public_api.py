#!/usr/bin/env python3
"""The public C API beyond plain decode and encode, on the GPU:

  - SBZ_CODEC_BITSHUFFLE (no compression): encode and decode against bitshuffle itself
    (tests/bshuf_compat.py) for u8 to u64, block sizes 0 to 248 KiB, partial last blocks
    and leftover elements; chunks written by hdf5plugin (cname 'none') decoded, and
    encoded ones read back by it;
  - chunks of fewer than 8 elements, all codecs;
  - any alignment of dev_src and dev_dst, all codecs, with guard bytes around the
    output, also for a zstd call that is decoded again in the wait;
  - the wide transpose (internal) gives the same chunks; wrong arguments;
  - sbz_bshuf_encode_scratch_bytes;
  - encode calls return while earlier ones still run.
"""
from __future__ import print_function, division

import ctypes as ct
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from py23 import as_bytes, run, perf_counter, default_rng  # noqa: E402
from bshuf_compat import bitshuffle, BACKEND  # noqa: E402
import h5compat  # noqa: E402
import sbzlib  # noqa: E402

LZ4, ZSTD, RAW = 1, 2, 3
NAME = {LZ4: "lz4", ZSTD: "zstd", RAW: "bitshuffle"}
OK, ARGS, CORRUPT, LIMIT, BUSY = 0, -3, -5, -6, -8
GUARD = 0xA5
SLACK = 64  # the zstd decoder reads this far past the input


class Gpu(object):
    def __init__(self, env=None):
        self.lib = sbzlib.load()
        self.cu = sbzlib.PrimaryCuda()
        err = ct.create_string_buffer(512)
        for k, v in (env or {}).items():
            os.environ[k] = v
        self.ctx = self.lib.sbz_ctx_create(0, sbzlib.kernel_dir().encode(), err, len(err))
        for k in (env or {}):
            os.environ.pop(k)
        assert self.ctx, err.value

    def close(self):
        self.lib.sbz_ctx_destroy(self.ctx)

    def error(self):
        return self.lib.sbz_ctx_error(self.ctx).decode()

    def ok(self, rc):
        assert rc == OK, "rc %d: %s" % (rc, self.error())

    def put(self, data, off=0, slack=SLACK):
        """(address to free, address of the data) with the data `off` bytes in."""
        p = self.cu.alloc(off + len(data) + slack)
        self.cu.htod(p, b"\x5a" * off + data + b"\x5a" * slack)
        return p, p + off

    def encode(self, codec, elem, block, frames, src_off=0, dst_off=0):
        """The chunks of `frames` (nframes, n), encoded in one call."""
        lib, cu = self.lib, self.cu
        nf, fb = frames.shape[0], frames[0].nbytes
        cap = nf * fb if codec == RAW else lib.sbz_bshuf_encode_bound(elem, block, nf, fb)
        assert cap
        ps, src = self.put(frames.tobytes(), src_off, 0)
        pd = cu.alloc(dst_off + cap + 32)
        cu.htod(pd, np.full(dst_off + cap + 32, GUARD, np.uint8).tobytes())
        po = cu.alloc(8 * (nf + 1))
        self.ok(lib.sbz_bshuf_encode_device(self.ctx, codec, elem, block, src, nf, fb, pd + dst_off,
                                            cap, po, None))
        self.ok(lib.sbz_ctx_wait(self.ctx))
        offs = np.frombuffer(cu.dtoh(po, 8 * (nf + 1)), np.uint64).astype(np.int64)
        host = np.frombuffer(cu.dtoh(pd, dst_off + cap + 32), np.uint8)
        assert (host[:dst_off] == GUARD).all() and (host[dst_off + offs[-1]:] == GUARD).all(), \
            "encode wrote outside its output"
        for p in (ps, pd, po):
            cu.free(p)
        blob = host[dst_off:].tobytes()
        return [blob[offs[i]:offs[i + 1]] for i in range(nf)]

    def decode(self, codec, elem, block, chunks, frame_bytes, how="device", src_off=0, dst_off=0,
               stride=0, gap=0):
        """The decoded chunks, one row each. how: 'device' (sbz_bshuf_decode_device),
        'host' (sbz_bshuf_decode uploads) or 'both' (host_src and dev_src). Uncompressed
        chunks do not say their block size: only 'device' takes one other than the default."""
        if codec == RAW and block not in (0, 8192):
            how = "device"
        lib, cu = self.lib, self.cu
        n = len(chunks)
        spans, blob = (sbzlib.Chunk * n)(), b""
        for i, c in enumerate(chunks):
            blob += b"\x77" * gap  # chunks at any byte offset
            spans[i].offs, spans[i].size = len(blob), len(c)
            blob += c
        step = stride or frame_bytes
        cap = (n - 1) * step + frame_bytes
        ps, src = self.put(blob, src_off)
        pd = cu.alloc(dst_off + cap + 32)
        cu.htod(pd, np.full(dst_off + cap + 32, GUARD, np.uint8).tobytes())
        pe = cu.alloc(4 * n)
        cu.htod(pe, b"\xff" * (4 * n))
        if how == "device":
            g = sbzlib.Geom(elem, frame_bytes, block)
            self.ok(lib.sbz_bshuf_decode_device(self.ctx, codec, ct.byref(g), src, spans, n,
                                                pd + dst_off, stride, cap, pe, None))
        else:
            self.ok(lib.sbz_bshuf_decode(self.ctx, codec, elem, blob, src if how == "both" else 0,
                                         spans, n, pd + dst_off, stride, cap, pe, None))
        self.ok(lib.sbz_ctx_wait(self.ctx))
        err = np.frombuffer(cu.dtoh(pe, 4 * n), np.int32)
        assert (err == 0).all(), err
        host = np.frombuffer(cu.dtoh(pd, dst_off + cap + 32), np.uint8)
        for p in (ps, pd, pe):
            cu.free(p)
        out = np.empty((n, frame_bytes), np.uint8)
        keep = np.ones(host.size, bool)
        for i in range(n):
            a = dst_off + i * step
            out[i] = host[a:a + frame_bytes]
            keep[a:a + frame_bytes] = False
        assert (host[keep] == GUARD).all(), "decode wrote outside its chunks"
        return out


def frames_of(rng, dtype, n, count=3):
    a = rng.integers(0, 200, size=(count, n)).astype(dtype)
    a[:, ::97] = np.iinfo(dtype).max - 3  # every bit plane in use
    return a


def check_raw(gpu, rng):
    compared = cases = 0
    for dtype in (np.uint8, np.uint16, np.uint32, np.uint64):
        e = np.dtype(dtype).itemsize
        for block in (0, 8192, 57344, 253952):
            be = (block or 8192) // e
            for n in (2 * be, 2 * be + 8 * 5, 2 * be + be // 2 + 3, be // 2 + 8 + 7, 5):
                a = frames_of(rng, dtype, n)
                want = [bitshuffle.bitshuffle(f, block // e).tobytes() for f in a]
                got = gpu.encode(RAW, e, block, a)
                assert got == want, "encode %s block %d n %d" % (dtype.__name__, block, n)
                for how, stride, gap in (("device", 0, 0), ("device", 0, 3), ("host", 0, 1),
                                         ("both", a[0].nbytes + 24, 0)):
                    d = gpu.decode(RAW, e, block, want, a[0].nbytes, how, stride=stride, gap=gap)
                    assert d.tobytes() == a.tobytes(), \
                        "decode %s block %d n %d %s" % (dtype.__name__, block, n, how)
                    compared += a.nbytes
                compared += a.nbytes
                cases += 1
    print("raw bitshuffle vs %s: %d cases, compared %d bytes" % (BACKEND, cases, compared))
    return compared


def check_tiny(gpu, rng):
    """Chunks of fewer than 8 elements: a header and the elements, no block."""
    compared = 0
    for codec in (LZ4, ZSTD, RAW):
        for dtype in (np.uint8, np.uint16, np.uint32, np.uint64):
            for n in (1, 5, 7):
                a = frames_of(rng, dtype, n)
                chunks = gpu.encode(codec, a.itemsize, 8192, a)
                for how in ("device", "host", "both"):
                    d = gpu.decode(codec, a.itemsize, 8192, chunks, a[0].nbytes, how)
                    assert d.tobytes() == a.tobytes(), (NAME[codec], dtype, n, how)
                    compared += a.nbytes
    print("chunks without a block: compared %d bytes" % compared)
    return compared


def check_raw_hdf5(gpu, rng):
    """Against the HDF5 filter: chunks hdf5plugin wrote, and ours read by hdf5plugin."""
    import h5py
    import tempfile
    compared = 0
    for dtype, nelems in ((np.uint16, 0), (np.uint32, 2048), (np.uint8, 0)):
        a = frames_of(rng, dtype, 100 * 131, 3).reshape(3, 100, 131)
        e = a.itemsize
        kw = h5compat.bitshuffle_filter(nelems, "none")
        path = os.path.join(tempfile.gettempdir(), "sbz_raw_%d.h5" % os.getpid())
        try:
            with h5py.File(path, "w") as f:
                ds = f.create_dataset("a", data=a, chunks=(1,) + a.shape[1:], **kw)
                opts = ds.id.get_create_plist().get_filter(0)[2]
                assert opts[4] == 0, opts  # cd_values[4]: no compression
                f.create_dataset("b", shape=a.shape, dtype=a.dtype, chunks=(1,) + a.shape[1:], **kw)
            with h5py.File(path, "r+") as f:
                raw = [as_bytes(h5compat.read_chunk(f["a"].id, (i, 0, 0))) for i in range(3)]
                d = gpu.decode(RAW, e, opts[3] * e, raw, a[0].nbytes)
                assert d.tobytes() == a.tobytes(), "GPU decode of hdf5plugin chunks"
                ours = gpu.encode(RAW, e, opts[3] * e, a.reshape(3, -1))
                assert ours == raw, "GPU chunks differ from hdf5plugin's"
                for i in range(3):
                    h5compat.write_chunk(f["b"].id, (i, 0, 0), ours[i])
            with h5py.File(path, "r") as f:
                assert (f["b"][()] == a).all(), "hdf5plugin read of GPU chunks"
        finally:
            if os.path.exists(path):
                os.remove(path)
        compared += 3 * a.nbytes
    print("raw bitshuffle vs hdf5plugin: compared %d bytes" % compared)
    return compared


def check_alignment(gpu, rng):
    compared = 0
    for codec in (LZ4, ZSTD, RAW):
        for dtype, block, n in ((np.uint16, 8192, 3 * 4096 + 8 * 7 + 5), (np.uint32, 57344, 40003),
                                (np.uint8, 8192, 20001), (np.uint64, 65536, 20001)):
            e = np.dtype(dtype).itemsize
            a = frames_of(rng, dtype, n, 2)
            fb = a[0].nbytes
            chunks = gpu.encode(codec, e, block, a)
            for off in (1, 2, 3, 4, 8, 13):
                assert gpu.encode(codec, e, block, a, src_off=off) == chunks, (codec, off, "src")
                assert gpu.encode(codec, e, block, a, dst_off=off) == chunks, (codec, off, "dst")
                for how, so, do, stride in (("device", off, 0, 0), ("device", 0, off, fb + 8),
                                            ("both", off, 17 - off, 0), ("host", 0, off, 0)):
                    d = gpu.decode(codec, e, block, chunks, fb, how, so, do, stride)
                    assert d.tobytes() == a.tobytes(), (NAME[codec], dtype, how, so, do)
                    compared += a.nbytes
    # a zstd call whose scratch overflows is decoded again in the wait: also into an
    # unaligned dev_dst from an unaligned dev_src
    a = frames_of(rng, np.uint16, 40000, 3)
    chunks = gpu.encode(ZSTD, 2, 8192, a)
    for mode in ("1@0", "2@0"):
        g2 = Gpu({"SLABITZ_FORCE_OVERFLOW": mode})
        d = g2.decode(ZSTD, 2, 8192, chunks, a[0].nbytes, "device", 1, 5)
        assert d.tobytes() == a.tobytes(), "retry %s" % mode
        g2.close()
        compared += a.nbytes
    print("alignment: compared %d bytes" % compared)
    return compared


def check_zstd_frames(gpu, rng):
    """sbz_zstd_decode with unaligned addresses."""
    from zstd_compat import zstd
    lib, cu = gpu.lib, gpu.cu
    parts = [frames_of(rng, np.uint16, n, 1).tobytes() for n in (30000, 7, 90001)]
    blob = b"".join(zstd.compress(p) for p in parts)
    want = b"".join(parts)
    compared = 0
    for so, do in ((0, 0), (1, 0), (0, 1), (3, 9)):
        ps, src = gpu.put(blob, so)
        pd = cu.alloc(do + len(want) + 32)
        cu.htod(pd, np.full(do + len(want) + 32, GUARD, np.uint8).tobytes())
        gpu.ok(lib.sbz_zstd_decode(gpu.ctx, blob, len(blob), src, None, 0, pd + do, len(want), 0,
                                   None))
        gpu.ok(lib.sbz_ctx_wait(gpu.ctx))
        got = cu.dtoh(pd, do + len(want) + 32)
        assert got[do:do + len(want)] == want, (so, do)
        assert set(bytearray(got[:do] + got[do + len(want):])) == {GUARD}
        cu.free(ps)
        cu.free(pd)
        compared += len(want)
    print("plain zstd frames, any alignment: compared %d bytes" % compared)
    return compared


def wide_encode(gpu, codec, elem, block, a):
    """The chunks from an encoder with SBZ_ENC_WIDE (src/sbz_encode.h), as one string."""
    lib, cu = gpu.lib, gpu.cu
    err = ct.create_string_buffer(512)
    ec = lib.sbz_ectx_create_cuda(0, sbzlib.kernel_dir().encode(), err, len(err))
    assert ec, err.value
    nf, fb = a.shape[0], a[0].nbytes
    cap = max(nf * fb, lib.sbz_bshuf_encode_bound(elem, block, nf, fb))
    ps, src = gpu.put(a.tobytes(), 0, 0)
    pd, po = cu.alloc(cap), cu.alloc(8 * (nf + 1))
    rc = lib.sbz_ectx_encode_device_async(ec, codec, elem, block, src, nf, fb, pd, cap, po, None,
                                          sbzlib.ENC_WIDE, None)
    assert rc == OK and lib.sbz_ectx_wait_encode(ec) == OK, lib.sbz_ectx_error(ec)
    end = int(np.frombuffer(cu.dtoh(po, 8 * (nf + 1)), np.uint64)[-1])
    out = cu.dtoh(pd, end)
    lib.sbz_ectx_destroy(ec)
    for p in (ps, pd, po):
        cu.free(p)
    return out


def check_arguments(gpu, rng):
    lib, cu = gpu.lib, gpu.cu
    a = frames_of(rng, np.uint16, 20000, 2)
    a[:, ::97] = 7  # upper bytes zero: the narrow transpose applies
    fb = a[0].nbytes
    n = 0
    for codec in (LZ4, ZSTD, RAW):
        assert wide_encode(gpu, codec, 2, 8192, a) == b"".join(gpu.encode(codec, 2, 8192, a))
        n += 1
    want = gpu.encode(LZ4, 2, 8192, a)
    ps, src = gpu.put(want[0])
    pd = cu.alloc(fb)
    sp = (sbzlib.Chunk * 1)(sbzlib.Chunk(0, len(want[0])))
    g = sbzlib.Geom(2, fb, 8192)
    # misaligned dev_err and dev_chunk_offs
    rc = lib.sbz_bshuf_decode_device(gpu.ctx, LZ4, ct.byref(g), src, sp, 1, pd, 0, fb, pd + 2, None)
    assert rc == ARGS and "dev_err" in gpu.error(), gpu.error()
    rc = lib.sbz_bshuf_encode_device(gpu.ctx, LZ4, 2, 8192, src, 1, 64, pd, fb, pd + 4, None)
    assert rc == ARGS and "dev_chunk_offs" in gpu.error(), gpu.error()
    # uncompressed chunks of a wrong size: refused at once, nothing queued
    sp[0].size = fb - 2
    rc = lib.sbz_bshuf_decode_device(gpu.ctx, RAW, ct.byref(g), src, sp, 1, pd, 0, fb, 0, None)
    assert rc == CORRUPT and "chunk 0" in gpu.error(), (rc, gpu.error())
    rc = lib.sbz_bshuf_encode_device(gpu.ctx, RAW, 2, 0, src, 1, 64, pd, 63, 0, None)
    assert rc == LIMIT, (rc, gpu.error())
    gpu.ok(lib.sbz_ctx_wait(gpu.ctx))
    cu.free(ps)
    cu.free(pd)
    scratch = [lib.sbz_bshuf_encode_scratch_bytes(2, 8192, 4, fb, c) for c in (LZ4, ZSTD, RAW)]
    assert 0 < scratch[2] < fb < scratch[0] < scratch[1], scratch
    assert lib.sbz_bshuf_encode_scratch_bytes(3, 8192, 4, fb, LZ4) == 0
    assert lib.sbz_bshuf_encode_scratch_bytes(2, 8192, 4, fb, 99) == 0
    print("arguments: compared %d cases" % (n + 4))
    return n + 4


def check_encode_returns(gpu, rng):
    """16 queued encodes: the calls return while the GPU works through them."""
    lib, cu = gpu.lib, gpu.cu
    nf, n = 8, 2000 * 2000
    a = np.tile(frames_of(rng, np.uint16, n, 1), (nf, 1))
    fb = a[0].nbytes
    for codec in (LZ4, ZSTD):
        cap = lib.sbz_bshuf_encode_bound(2, 65536, nf, fb)
        ps, src = gpu.put(a.tobytes(), 0, 0)
        pd = cu.alloc(cap)

        def queue(k):
            ts = []
            for _ in range(k):
                t0 = perf_counter()
                gpu.ok(lib.sbz_bshuf_encode_device(gpu.ctx, codec, 2, 65536, src, nf, fb, pd, cap, 0,
                                                   None))
                ts.append(perf_counter() - t0)
            return ts

        queue(16)  # allocates the device buffers and 16 staging slots
        gpu.ok(lib.sbz_ctx_wait(gpu.ctx))
        t0 = perf_counter()
        ts = queue(16)
        t1 = perf_counter()
        busy = lib.sbz_ctx_query(gpu.ctx)
        gpu.ok(lib.sbz_ctx_wait(gpu.ctx))
        t2 = perf_counter()
        print("%s: 16 encodes queued in %.2f ms (longest call %.2f ms), done after %.1f ms" % (
            NAME[codec], 1e3 * (t1 - t0), 1e3 * max(ts), 1e3 * (t2 - t0)))
        assert busy == BUSY, "the queue was empty when the last call returned (%d)" % busy
        assert t1 - t0 < 0.25 * (t2 - t0), "encode calls waited for the GPU"
        cu.free(ps)
        cu.free(pd)


def main():
    run(["make", "-s", "-C", ROOT], check=True)
    rng = default_rng(33)
    gpu = Gpu()
    compared = check_tiny(gpu, rng)
    compared += check_raw(gpu, rng)
    compared += check_raw_hdf5(gpu, rng)
    compared += check_alignment(gpu, rng)
    compared += check_zstd_frames(gpu, rng)
    assert check_arguments(gpu, rng) > 0
    check_encode_returns(gpu, rng)
    gpu.close()
    from outcome import finish
    finish(compared)


if __name__ == "__main__":
    main()
