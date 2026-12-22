#!/usr/bin/env python3
"""sbz_bshuf_encode_zigzag and sbz_bshuf_decode_zigzag against numpy.

A zigzag chunk is the plain chunk of the mapped frame, so each encode must give the bytes
that sbz_bshuf_encode_device gives for frames mapped by numpy, and each decode of those
must give the frames back:

  - LZ4, zstd and uncompressed chunks; elements of 1, 2, 4 and 8 bytes; block sizes that
    reach every unshuffle kernel; partial last blocks and up to 7 last elements;
  - centres 0, 1, the largest, both sides of the sign bit and a pedestal, for all blocks
    or from a table with some blocks left as they are;
  - the separate LZ4 decode and unshuffle kernels, a zstd call that is decoded again in
    the wait, unaligned addresses, a stride, and calls with different centres queued
    before one wait;
  - the plain decode of such a chunk gives other values; wrong arguments are refused;
  - with NEOSHUF_LIB (a shared library of neoshuf), its zigzag encoder gives the bytes of the
    uncompressed chunks.
"""
from __future__ import print_function, division

import ctypes as ct
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from py23 import default_rng  # noqa: E402
import outcome  # noqa: E402
import sbzlib  # noqa: E402
from run_public_api import Gpu, LZ4, ZSTD, RAW, NAME, OK, ARGS, CORRUPT, GUARD  # noqa: E402

ENTRY = np.dtype([("center", "<u8"), ("zigzag", "<u4"), ("reserved", "<u4")])


def zigzag(x, center):
    """The map of kernels/lib/zigzag.slangh, by numpy: x unsigned, center its scalar type."""
    t = x.dtype.type
    bits = 8 * x.itemsize
    d = x - center  # modulo 2^bits
    return (d << t(1)) ^ (t(0) - (d >> t(bits - 1)))


def unzigzag(z, center):
    t = z.dtype.type
    return ((z >> t(1)) ^ (t(0) - (z & t(1)))) + center


def mapped(frames, block, center, table):
    """The frames as the plain encoder must see them."""
    t = frames.dtype.type
    if table is None:
        return zigzag(frames, t(center))
    out = frames.copy()
    be = block // frames.itemsize
    per = -(-frames.shape[1] // be)
    mask = np.uint64((1 << (8 * frames.itemsize)) - 1)
    for i, e in enumerate(table):
        f, k = divmod(i, per)
        if e["zigzag"]:
            part = frames[f, k * be:(k + 1) * be]
            out[f, k * be:(k + 1) * be] = zigzag(part, t(e["center"] & mask))
    return out


class Zz(Gpu):
    def table_ptr(self, table):
        if table is None:
            return 0
        p = self.cu.alloc(table.nbytes)
        self.cu.htod(p, table.tobytes())
        return p

    def encode_zz(self, codec, elem, block, frames, center=0, table=None, src_off=0, dst_off=0):
        lib, cu = self.lib, self.cu
        nf, fb = frames.shape[0], frames[0].nbytes
        cap = max(nf * fb, lib.sbz_bshuf_encode_bound(elem, block, nf, fb))
        ps, src = self.put(frames.tobytes(), src_off, 0)
        pd, po, pt = cu.alloc(dst_off + cap + 32), cu.alloc(8 * (nf + 1)), self.table_ptr(table)
        cu.htod(pd, np.full(dst_off + cap + 32, GUARD, np.uint8).tobytes())
        self.ok(lib.sbz_bshuf_encode_zigzag(self.ctx, codec, elem, block, src, nf, fb, center, pt,
                                            pd + dst_off, cap, po, None))
        self.ok(lib.sbz_ctx_wait(self.ctx))
        offs = np.frombuffer(cu.dtoh(po, 8 * (nf + 1)), np.uint64).astype(np.int64)
        host = np.frombuffer(cu.dtoh(pd, dst_off + cap + 32), np.uint8)
        assert (host[:dst_off] == GUARD).all() and (host[dst_off + offs[-1]:] == GUARD).all()
        for p in (ps, pd, po, pt):
            if p:
                cu.free(p)
        blob = host[dst_off:].tobytes()
        return [blob[offs[i]:offs[i + 1]] for i in range(nf)]

    def queue_decode(self, codec, elem, block, chunks, frame_bytes, center=0, table=None, src_off=0,
                     dst_off=0, stride=0):
        cu = self.cu
        n = len(chunks)
        spans, blob = (sbzlib.Chunk * n)(), b""
        for i, c in enumerate(chunks):
            blob += b"\x77" * 5
            spans[i].offs, spans[i].size = len(blob), len(c)
            blob += c
        step = stride or frame_bytes
        cap = (n - 1) * step + frame_bytes
        ps, src = self.put(blob, src_off)
        pd, pe, pt = cu.alloc(dst_off + cap + 32), cu.alloc(4 * n), self.table_ptr(table)
        cu.htod(pd, np.full(dst_off + cap + 32, GUARD, np.uint8).tobytes())
        cu.htod(pe, b"\xff" * (4 * n))
        g = sbzlib.Geom(elem, frame_bytes, block)
        rc = self.lib.sbz_bshuf_decode_zigzag(self.ctx, codec, ct.byref(g), src, spans, n, center, pt,
                                              pd + dst_off, stride, cap, pe, None)
        return rc, (ps, pd, pe, pt), n, step, cap, dst_off, frame_bytes

    def result(self, queued):
        """(chunks as rows of bytes, dev_err) of a queued decode, after the wait"""
        cu = self.cu
        _rc, ptrs, n, step, cap, dst_off, fb = queued
        host = np.frombuffer(cu.dtoh(ptrs[1], dst_off + cap + 32), np.uint8)
        err = np.frombuffer(cu.dtoh(ptrs[2], 4 * n), np.int32)
        keep = np.ones(host.size, bool)
        rows = []
        for i in range(n):
            a = dst_off + i * step
            rows.append(host[a:a + fb])
            keep[a:a + fb] = False
        assert (host[keep] == GUARD).all(), "decode wrote outside its chunks"
        for p in ptrs:
            if p:
                cu.free(p)
        return np.array(rows), err

    def decode_zz(self, *args, **kw):
        q = self.queue_decode(*args, **kw)
        self.ok(q[0])
        self.ok(self.lib.sbz_ctx_wait(self.ctx))
        rows, err = self.result(q)
        assert (err == 0).all(), err
        return rows


def frames_near(rng, dtype, n, center, count=2):
    """Small distances around the centre, some anything: every bit plane in use."""
    t = np.dtype(dtype).type
    d = rng.integers(0, 40, size=(count, n)).astype(dtype) - t(20)
    a = d + t(center)
    a[:, ::89] = rng.integers(0, 1 << 62, size=a[:, ::89].shape).astype(np.uint64).astype(dtype)
    bits = 8 * a.itemsize
    a[:, 1::97] = t((center + (1 << (bits - 1))) % (1 << bits))
    return a


def centers_of(dtype):
    top = (1 << (8 * np.dtype(dtype).itemsize)) - 1
    return [0, 1, top, top // 2, top // 2 + 1, 100]


def random_table(rng, frames, block):
    be = block // frames.itemsize
    n = frames.shape[0] * -(-frames.shape[1] // be)
    t = np.zeros(n, ENTRY)
    t["center"] = rng.integers(0, 1 << 62, size=n).astype(np.uint64)  # the upper bytes are ignored
    t["zigzag"] = rng.integers(0, 4, size=n) != 0
    return t


def check_reference():
    """The numpy map itself: every 8 and 16 bit value, by Python integers."""
    n = 0
    for dtype, step in ((np.uint8, 1), (np.uint16, 7)):
        bits = 8 * np.dtype(dtype).itemsize
        x = np.arange(1 << bits, dtype=np.uint32).astype(dtype)
        for c in centers_of(dtype):
            z = zigzag(x, np.dtype(dtype).type(c))
            assert (unzigzag(z, np.dtype(dtype).type(c)) == x).all()
            for v in range(0, 1 << bits, step):
                d = (v - c) % (1 << bits)
                d -= (d >> (bits - 1)) << bits  # signed
                assert int(z[v]) == (2 * d if d >= 0 else -2 * d - 1)
                n += 1
    print("the map: %d values" % n)
    return n


def check_all(gpu, rng, codecs, blocks, label):
    compared = cases = 0
    for codec in codecs:
        for dtype in (np.uint8, np.uint16, np.uint32, np.uint64):
            e = np.dtype(dtype).itemsize
            for block in blocks:
                be = block // e
                for k, n in enumerate((2 * be, 2 * be + be // 2 + 8 + 5, be + 3, 5, be // 2 + 24)):
                    cs = centers_of(dtype)
                    for c in (cs if n == 2 * be + be // 2 + 13 else [cs[k], cs[-1]]) + [None]:
                        a = frames_near(rng, dtype, n, c or 0)
                        table = random_table(rng, a, block) if c is None else None
                        want = gpu.encode(codec, e, block, mapped(a, block, c, table))
                        what = "%s %s block %d n %d center %s" % (NAME[codec], dtype.__name__, block,
                                                                 n, c)
                        assert gpu.encode_zz(codec, e, block, a, c or 0, table) == want, what
                        d = gpu.decode_zz(codec, e, block, want, a[0].nbytes, c or 0, table)
                        assert d.tobytes() == a.tobytes(), "decode " + what
                        compared += 2 * a.nbytes
                        cases += 1
    print("%s: %d cases, compared %d bytes" % (label, cases, compared))
    return compared


def check_placement(gpu, rng):
    compared = 0
    for codec in (LZ4, ZSTD, RAW):
        for dtype, block, n in ((np.uint16, 8192, 3 * 4096 + 61), (np.uint64, 65536, 20001),
                                (np.uint32, 57344, 40003)):
            e = np.dtype(dtype).itemsize
            a = frames_near(rng, dtype, n, 1000, 3)
            table = random_table(rng, a, block)
            chunks = gpu.encode_zz(codec, e, block, a, 0, table)
            for off in (1, 2, 4, 13):
                assert gpu.encode_zz(codec, e, block, a, 0, table, src_off=off) == chunks
                assert gpu.encode_zz(codec, e, block, a, 0, table, dst_off=off) == chunks
                for stride in (0, a[0].nbytes + 24):
                    d = gpu.decode_zz(codec, e, block, chunks, a[0].nbytes, 0, table, off, 17 - off,
                                      stride)
                    assert d.tobytes() == a.tobytes(), (NAME[codec], dtype, off, stride)
                    compared += a.nbytes
    print("any alignment and stride: compared %d bytes" % compared)
    return compared


def check_retry(rng):
    """Scratch overflow, and a chunk for the host walk: decoded again in the wait."""
    compared = 0
    a = frames_near(rng, np.uint16, 40005, 300, 3)
    fb = a[0].nbytes
    for mode in ("1@0", "2@0"):
        g = Zz({"SLABITZ_FORCE_OVERFLOW": mode})
        table = random_table(rng, a, 8192)
        chunks = g.encode_zz(ZSTD, 2, 8192, a, 0, table)
        d = g.decode_zz(ZSTD, 2, 8192, chunks, fb, 0, table, 1, 5)
        assert d.tobytes() == a.tobytes(), mode
        compared += a.nbytes
        g.close()
    g = Zz()
    for codec in (LZ4, ZSTD):
        # one chunk with another block size than geom says: refused, the others are right
        good, other = g.encode_zz(codec, 2, 8192, a, 300), g.encode_zz(codec, 2, 16384, a, 300)
        q = g.queue_decode(codec, 2, 8192, [good[0], other[1], good[2]], fb, 300)
        g.ok(q[0])
        rc = g.lib.sbz_ctx_wait(g.ctx)
        rows, err = g.result(q)
        assert rc == CORRUPT and err[1] == CORRUPT, (NAME[codec], rc, err, g.error())
        for i in (0, 2):
            assert err[i] != 0 or rows[i].tobytes() == a[i].tobytes(), (NAME[codec], i)
            compared += fb if err[i] == 0 else 0
    g.close()
    print("decoded again: compared %d bytes" % compared)
    return compared


def check_queued(gpu, rng):
    """Several calls before one wait: zigzag with two centres, a table, and plain ones."""
    compared = 0
    n = 100005
    for codec in (LZ4, ZSTD, RAW):
        calls = []
        for c in (7, 60000, None, "plain", 7):
            a = frames_near(rng, np.uint16, n, 60000 if c == 60000 else 7)
            table = random_table(rng, a, 8192) if c is None else None
            if c == "plain":
                chunks = gpu.encode(codec, 2, 8192, a)
            else:
                chunks = gpu.encode_zz(codec, 2, 8192, a, c or 0, table)
            calls.append((c, a, table, chunks))
        qs = []
        for c, a, table, chunks in calls:
            if c == "plain":
                t = np.zeros(a.shape[0] * -(-n // 4096), ENTRY)  # zigzag off in every block
                qs.append(gpu.queue_decode(codec, 2, 8192, chunks, a[0].nbytes, 0, t))
            else:
                qs.append(gpu.queue_decode(codec, 2, 8192, chunks, a[0].nbytes, c or 0, table))
            gpu.ok(qs[-1][0])
        gpu.ok(gpu.lib.sbz_ctx_wait(gpu.ctx))
        for (c, a, _t, chunks), q in zip(calls, qs):
            rows, err = gpu.result(q)
            assert (err == 0).all() and rows.tobytes() == a.tobytes(), (NAME[codec], c)
            compared += a.nbytes
            if c not in ("plain", None):
                plain = gpu.decode(codec, 2, 8192, chunks, a[0].nbytes)
                assert plain.tobytes() != a.tobytes(), "a plain decode cannot know the centre"
                assert plain.tobytes() == zigzag(a, np.uint16(c)).tobytes()
    print("queued with different centres: compared %d bytes" % compared)
    return compared


def check_arguments(gpu, rng):
    lib = gpu.lib
    a = frames_near(rng, np.uint16, 8192, 5)
    fb = a[0].nbytes
    p = gpu.cu.alloc(4 * fb)
    sp = (sbzlib.Chunk * 1)(sbzlib.Chunk(0, fb))

    def enc(elem=2, center=0, table=0, codec=LZ4):
        return lib.sbz_bshuf_encode_zigzag(gpu.ctx, codec, elem, 8192, p, 1, fb, center, table,
                                           p + 2 * fb, 2 * fb, 0, None)

    def dec(elem=2, center=0, table=0, chunk=fb, block=8192, geom=True, codec=RAW):
        g = sbzlib.Geom(elem, chunk, block)
        return lib.sbz_bshuf_decode_zigzag(gpu.ctx, codec, ct.byref(g) if geom else None, p, sp, 1,
                                           center, table, p + 2 * fb, 0, fb, 0, None)

    bad = [(enc, dict(center=1 << 16), "center"), (enc, dict(table=p + 4), "dev_centers"),
           (enc, dict(elem=3), "elem_size"), (enc, dict(codec=9), "codec"),
           (dec, dict(center=1 << 16), "center"), (dec, dict(table=p + 4), "dev_centers"),
           (dec, dict(elem=3, chunk=fb - fb % 3, block=8184), "elemSize"),
           (dec, dict(chunk=0), "geom"), (dec, dict(block=0, codec=LZ4), "geom"), (dec, dict(geom=False), "geom")]
    for f, kw, word in bad:
        rc = f(**kw)
        assert rc == ARGS and word in gpu.error(), (kw, rc, gpu.error())
    assert enc(center=65535) == OK and dec(center=65535) == OK
    gpu.ok(lib.sbz_ctx_wait(gpu.ctx))
    gpu.cu.free(p)
    print("arguments: compared %d cases" % len(bad))
    return len(bad)


def check_neoshuf(gpu, rng):
    path = os.environ.get("NEOSHUF_LIB")
    if not path:
        print("neoshuf: not run (NEOSHUF_LIB is not set)")
        return 0
    nz = ct.CDLL(path).neoshuf_encode_block_zz
    nz.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_uint64]
    compared = 0
    for dtype in (np.uint8, np.uint16, np.uint32, np.uint64):
        e = np.dtype(dtype).itemsize
        for block in (8192, 57344, 253952):
            be = block // e
            for c in centers_of(dtype):
                a = frames_near(rng, dtype, 2 * be + be // 2 + 8, c, 1)
                a = a[:, :a.shape[1] // 8 * 8]
                got = gpu.encode_zz(RAW, e, block, a, c)[0]
                out, tmp = np.empty(block, np.uint8), np.empty(block, np.uint8)
                want = b""
                for o in range(0, a.shape[1], be):
                    x = a[0, o:o + be].copy()
                    assert nz(out.ctypes.data, x.ctypes.data, tmp.ctypes.data, x.size, e, c) == 0
                    want += out[:x.nbytes].tobytes()
                assert got == want, (np.dtype(dtype).name, block, c)
                compared += len(want)
    print("neoshuf gives the same bytes: compared %d bytes" % compared)
    return compared


def main():
    rng = default_rng(34)
    compared = check_reference()
    gpu = Zz()
    if "--quick" in sys.argv[1:]:  # for compute-sanitizer: every kernel, less data
        compared += check_placement(gpu, rng)
        gpu.close()
        outcome.finish(compared)
        return
    compared += check_all(gpu, rng, (LZ4, ZSTD, RAW), (8192, 57344), "encode and decode")
    compared += check_all(gpu, rng, (LZ4, ZSTD), (1088, 253952), "small and large blocks")
    compared += check_placement(gpu, rng)
    compared += check_queued(gpu, rng)
    compared += check_arguments(gpu, rng)
    compared += check_neoshuf(gpu, rng)
    gpu.close()
    gpu = Zz({"SLABITZ_LZ4_FUSED": "0"})
    compared += check_all(gpu, rng, (LZ4,), (8192,), "separate LZ4 kernels")
    gpu.close()
    compared += check_retry(rng)
    outcome.finish(compared)


if __name__ == "__main__":
    main()
