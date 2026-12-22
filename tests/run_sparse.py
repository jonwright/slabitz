#!/usr/bin/env python3
"""sbz_sparse_encode_device and sbz_sparse_decode_device against a numpy reference.

The reference (ref_block, ref_expand) is written from the description in slabitz.h:

  - encode: the reference expands every block to the frame it came from, and each block is
    stored as its number of events says (sparse, dense or raw); the library's own decode
    gives the frames back;
  - decode: blocks made by the reference with all 16 combinations of the mode bits, with 2
    and 4-byte offsets, up to 2^23 elements, and block sizes that are not a multiple of 8;
  - any alignment and stride, several calls before one wait, a call that is decoded again;
  - changed bytes in a sparse block: the status and the elements are the reference's, and
    nothing outside the frame is written;
  - wrong arguments and wrong table entries are refused.
With SLABITZ_BSSZSTD_LIB (libbsszstd.so, wire format v2) also: chunks assembled from the
library's blocks are read by bsszstd, and bsszstd's chunks are read by the library.
"""
from __future__ import print_function, division

import ctypes as ct
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from py23 import default_rng  # noqa: E402
import outcome  # noqa: E402
import sbzlib  # noqa: E402
from run_public_api import Gpu, OK, ARGS, CORRUPT, GUARD  # noqa: E402
from run_zigzag import ENTRY, zigzag, unzigzag  # noqa: E402
from zstd_compat import zstd  # noqa: E402

LIMIT = -6
Z, B, ZZ, S = 1, 2, 4, 8  # ZSTD, BITSHUFFLE, ZIGZAG, SPARSE
BLOCK = np.dtype([("offs", "<u8"), ("background", "<u8"), ("bytes", "<u4"), ("mode", "<u4"),
                  ("events", "<u4"), ("elems", "<u4")])
TYPES = (np.uint8, np.uint16, np.uint32, np.uint64)


# ---- the reference ----

def shuffle(x):
    """bitshuffle of a 1-D array, the last len % 8 elements as they are; bytes"""
    w, m = x.itemsize, x.size // 8 * 8
    raw = np.frombuffer(x.tobytes(), np.uint8)
    bits = np.unpackbits(raw[:m * w].reshape(m, w, 1), axis=2)[:, :, ::-1].reshape(m, 8 * w)
    planes = np.packbits(bits.T.reshape(8 * w, m // 8, 8)[:, :, ::-1], axis=2)
    return planes.tobytes() + raw[m * w:].tobytes()


def unshuffle(data, dtype, n):
    w, m = np.dtype(dtype).itemsize, n // 8 * 8
    raw = np.frombuffer(data, np.uint8)
    bits = np.unpackbits(raw[:m * w].reshape(8 * w, m // 8, 1), axis=2)[:, :, ::-1].reshape(8 * w, m)
    x = np.packbits(bits.T.reshape(m, w, 8)[:, :, ::-1], axis=2)
    return np.frombuffer(x.tobytes() + raw[m * w:].tobytes(), dtype)


def off_type(elems):
    return np.uint16 if elems <= 65536 else np.uint32


def ref_block(x, mode, background, level=3):
    """(payload, events) of one block stored with `mode`"""
    t = x.dtype.type
    put = shuffle if mode & B else (lambda a: a.tobytes())
    if mode & S:
        at = np.nonzero(x != t(background))[0]
        gaps = np.diff(np.concatenate([[-1], at])) - 1
        v = x[at]
        data = put(gaps.astype(off_type(x.size))) + put(zigzag(v, t(background)) if mode & ZZ else v)
        n = at.size
    else:
        data, n = put(zigzag(x, t(background)) if mode & ZZ else x), 0
    return (zstd.compress(data, level) if mode & Z else data), n


def ref_expand(e, payload, dtype):
    """The elements of block `e`, or None if an event lies outside it"""
    t = np.dtype(dtype).type
    mode, n, elems, bg = int(e["mode"]), int(e["events"]), int(e["elems"]), t(e["background"])
    data = zstd.decompress(payload) if mode & Z else payload
    get = unshuffle if mode & B else (lambda d, ty, m: np.frombuffer(d, ty, m))
    if not mode & S:
        assert len(data) == elems * bg.itemsize
        x = get(data, dtype, elems)
        return unzigzag(x, bg) if mode & ZZ else x
    ot = np.dtype(off_type(elems))
    assert len(data) == n * (ot.itemsize + bg.itemsize)
    gaps = get(data[:n * ot.itemsize], ot, n).astype(np.int64)
    v = get(data[n * ot.itemsize:], dtype, n)
    out = np.empty(elems, dtype)
    out[:] = bg
    at = np.cumsum(gaps + 1) - 1
    if n and at[-1] >= elems:
        return None
    out[at] = unzigzag(v, bg) if mode & ZZ else v
    return out


def pack(blocks, elems_of):
    """(bytes, table) of [(mode, background, payload, events)] with elems_of(i) elements"""
    table = np.zeros(len(blocks), BLOCK)
    blob, at = [], 0
    for i, (mode, bg, payload, n) in enumerate(blocks):
        table[i] = (at, bg, len(payload), mode, n, elems_of(i))
        blob.append(payload)
        at += len(payload)
    return b"".join(blob), table


# ---- the library ----

class Sp(Gpu):
    def encode_sp(self, elem, block, frames, background=0, max_events=100, centers=None, src_off=0,
                  dst_off=0):
        lib, cu = self.lib, self.cu
        nf, fb = frames.shape[0], frames[0].nbytes
        nb = nf * -(-fb // block)
        cap = nf * fb
        ps, src = self.put(frames.tobytes(), src_off, 0)
        pd, pb = cu.alloc(dst_off + cap + 32), cu.alloc(nb * BLOCK.itemsize + 32)
        pc = 0
        if centers is not None:
            pc = cu.alloc(centers.nbytes)
            cu.htod(pc, centers.tobytes())
        cu.htod(pd, np.full(dst_off + cap + 32, GUARD, np.uint8).tobytes())
        cu.htod(pb, np.full(nb * BLOCK.itemsize + 32, GUARD, np.uint8).tobytes())
        self.ok(lib.sbz_sparse_encode_device(self.ctx, elem, block, src, nf, fb, background, max_events,
                                             pc, pd + dst_off, cap, pb, None))
        self.ok(lib.sbz_ctx_wait(self.ctx))
        raw = np.frombuffer(cu.dtoh(pb, nb * BLOCK.itemsize + 32), np.uint8)
        assert (raw[-32:] == GUARD).all()
        table = np.frombuffer(raw[:-32].tobytes(), BLOCK)
        size = int(table["offs"][-1]) + int(table["bytes"][-1])
        host = np.frombuffer(cu.dtoh(pd, dst_off + cap + 32), np.uint8)
        assert (host[:dst_off] == GUARD).all() and (host[dst_off + size:] == GUARD).all()
        for p in (ps, pd, pb, pc):
            if p:
                cu.free(p)
        return host[dst_off:dst_off + size].tobytes(), table

    def queue(self, dtype, block, blob, table, n, fb, src_off=0, dst_off=0, stride=0, stream=None):
        cu = self.cu
        step = stride or fb
        cap = (n - 1) * step + fb
        ps, src = self.put(blob, src_off)
        pd, pe = cu.alloc(dst_off + cap + 32), cu.alloc(4 * n)
        cu.htod(pd, np.full(dst_off + cap + 32, GUARD, np.uint8).tobytes())
        cu.htod(pe, b"\xff" * (4 * n))
        g = sbzlib.Geom(np.dtype(dtype).itemsize, fb, block)
        table = table.copy()
        rc = self.lib.sbz_sparse_decode_device(self.ctx, ct.byref(g), src, len(blob),
                                               table.ctypes.data, n, pd + dst_off, stride, cap, pe,
                                               stream)
        table[:] = 0  # it is copied by the call
        return rc, (ps, pd, pe), n, step, cap, dst_off, fb, dtype

    def result(self, q):
        """(frames, dev_err) after the wait"""
        cu = self.cu
        _rc, ptrs, n, step, cap, dst_off, fb, dtype = q
        host = np.frombuffer(cu.dtoh(ptrs[1], dst_off + cap + 32), np.uint8)
        err = np.frombuffer(cu.dtoh(ptrs[2], 4 * n), np.int32)
        keep = np.ones(host.size, bool)
        out = []
        for i in range(n):
            a = dst_off + i * step
            out.append(np.frombuffer(host[a:a + fb].tobytes(), dtype))
            keep[a:a + fb] = False
        assert (host[keep] == GUARD).all(), "decode wrote outside its frames"
        for p in ptrs:
            cu.free(p)
        return out, err

    def decode_sp(self, *args, **kw):
        q = self.queue(*args, **kw)
        self.ok(q[0])
        self.ok(self.lib.sbz_ctx_wait(self.ctx))
        out, err = self.result(q)
        assert (err == 0).all(), err
        return np.array(out)


def frames_with(rng, dtype, n, share, background=0, count=2):
    """`share` of the elements are events: small values, some anything, one at each end."""
    t = np.dtype(dtype).type
    a = np.empty((count, n), dtype)
    a[:] = t(background)
    hit = rng.random((count, n)) < share
    v = rng.integers(1, 40, size=(count, n)).astype(dtype)
    v[:, ::17] = rng.integers(0, 1 << 62, size=v[:, ::17].shape).astype(np.uint64).astype(dtype)
    a[hit] = (v + t(background))[hit]
    if share > 0:
        a[0, 0] = a[-1, -1] = t((background + 1) % (1 << (8 * a.itemsize)))
    return a


def expand_all(blob, table, dtype, nf):
    out = []
    for e in table:
        o, b = int(e["offs"]), int(e["bytes"])
        out.append(ref_expand(e, blob[o:o + b], dtype))
        assert out[-1] is not None
    return np.concatenate(out).reshape(nf, -1)


def check_blocks(frames, block, table, background, max_events):
    """The blocks are back to back and each is stored as its events say. Counts by kind."""
    e = frames.itemsize
    be = block // e
    per = -(-frames.shape[1] // be)
    at = 0
    kinds = [0, 0, 0, 0]  # sparse, dense, stored raw (of both), zstd
    for i, t in enumerate(table):
        x = frames[i // per][(i % per) * be:(i % per + 1) * be]
        n = int((x != x.dtype.type(background)).sum())
        rest = n * (np.dtype(off_type(x.size)).itemsize + e)
        sparse = n < x.size and rest <= x.nbytes and n * 1000 <= x.size * max_events
        mode = int(t["mode"])
        assert int(t["offs"]) == at and int(t["elems"]) == x.size
        assert bool(mode & S) == sparse and int(t["events"]) == (n if sparse else 0)
        stored = rest if sparse else x.nbytes
        assert int(t["bytes"]) < stored if mode & Z else int(t["bytes"]) == stored
        if (n if sparse else x.size) < 64:
            assert not mode & (Z | B)
        else:
            assert mode & B
        at += int(t["bytes"])
        kinds[0 if sparse else 1] += 1
        kinds[2] += not mode & B
        kinds[3] += mode & Z
    return kinds


def check_encode(gpu, rng):
    compared, kinds = 0, np.zeros(4, int)
    for dtype in TYPES:
        e = np.dtype(dtype).itemsize
        top = (1 << (8 * e)) - 1
        for block in (8192, 253952, 1 << 20, 32 * e, 24 * 1000):
            be = block // e
            sizes = [2 * be + be // 2 + 5] if be > 60000 else [2 * be, 2 * be + be // 2 + 5, 5, be + 1]
            for n in sizes:
                for k, share in enumerate((0, 0.0005, 0.02, 0.095, 0.3, 1)):
                    bg = (0, 7, top)[k % 3]
                    a = frames_with(rng, dtype, n, share, bg)
                    a[0, :be] = frames_with(rng, dtype, min(be, n), 0.05, bg, 1)[0]  # a mixed frame
                    me = (100, 100, 100, 100, 1000, 0)[k]
                    blob, table = gpu.encode_sp(e, block, a, bg, me)
                    what = "%s block %d n %d share %g" % (np.dtype(dtype).name, block, n, share)
                    kinds += check_blocks(a, block, table, bg, me)
                    assert (expand_all(blob, table, dtype, 2) == a).all(), what
                    d = gpu.decode_sp(dtype, block, blob, table, 2, a[0].nbytes)
                    assert (d == a).all(), "decode " + what
                    compared += 2 * a.nbytes
    assert (kinds > 0).all(), kinds
    print("encode and decode: %d sparse and %d dense blocks (%d not shuffled, %d zstd), compared %d bytes"
          % (tuple(kinds) + (compared,)))
    return compared


def check_centers(gpu, rng):
    compared = dense = 0
    for dtype in TYPES:
        e = np.dtype(dtype).itemsize
        for block in (8192, 65536):
            n = 3 * (block // e) + 1003
            a = frames_with(rng, dtype, n, 0.05, 0)
            t = np.dtype(dtype).type
            a[1] = t(1000 % 256) + rng.integers(0, 9, size=n).astype(dtype)  # a pedestal: dense
            per = -(-n * e // block)
            c = np.zeros(2 * per, ENTRY)
            c["center"], c["zigzag"] = (1000 % 256) + 4, np.arange(2 * per) % 3 != 1
            blob, table = gpu.encode_sp(e, block, a, 0, 100, c)
            for i, b in enumerate(table):
                want = i >= per and c["zigzag"][i] and int(b["mode"]) & B
                assert bool(int(b["mode"]) & ZZ) == bool(want)
                dense += bool(want)
            assert (expand_all(blob, table, dtype, 2) == a).all()
            assert (gpu.decode_sp(dtype, block, blob, table, 2, a[0].nbytes) == a).all()
            compared += 2 * a.nbytes
    assert dense
    print("dense blocks with a centre: %d, compared %d bytes" % (dense, compared))
    return compared


def ref_frames(rng, dtype, be, n, count, modes, share=0.06, background=3):
    """`count` frames of n elements in blocks of be, stored with `modes` in turn."""
    a = frames_with(rng, dtype, n, share, background, count)
    per = -(-n // be)
    blocks, sizes = [], []
    for i in range(count * per):
        x = a[i // per][(i % per) * be:(i % per + 1) * be]
        mode = modes[i % len(modes)]
        bg = background if mode & (S | ZZ) else 0
        p, k = ref_block(x, mode, bg)
        if mode & S and k == 0:
            mode &= ~Z
            p = b""
        blocks.append((mode, bg, p, k))
        sizes.append(x.size)
    return a, pack(blocks, lambda i: sizes[i])


def check_modes(gpu, rng):
    compared = 0
    modes = [5 * i % 16 for i in range(16)]  # every one, in a mixed order
    for dtype in TYPES:
        e = np.dtype(dtype).itemsize
        for be, n in ((1024, 9 * 1024 + 100), (1000, 5003), (1001, 5003), (61, 61 * 9 + 5), (1, 40),
                      (65536, 4 * 65536 + 9), (70001, 5 * 70001 - 3), (1 << 23, (1 << 23) - 5)):
            if be == 1 << 23:
                if e != 2:
                    continue
                todo = [(1, [S | B | Z]), (1, [B | Z])]
            else:
                todo = [(4, modes), (4, modes[7:] + modes[:7])]
            for count, ms in todo:
                a, (blob, table) = ref_frames(rng, dtype, be, n, count, ms)
                d = gpu.decode_sp(dtype, be * e, blob, table, count, a[0].nbytes)
                assert (d == a).all(), (np.dtype(dtype).name, be, n)
                compared += a.nbytes
    print("all 16 modes: compared %d bytes" % compared)
    return compared


def check_placement(gpu, rng):
    compared = 0
    for dtype, be in ((np.uint8, 8192), (np.uint16, 1000), (np.uint32, 2048), (np.uint64, 4096)):
        e = np.dtype(dtype).itemsize
        n = 5 * be + 13
        a = frames_with(rng, dtype, n, 0.04, 1, 3)
        a[1] = frames_with(rng, dtype, n, 0.5, 1, 1)[0]
        blob, table = gpu.encode_sp(e, be * e, a, 1)
        for off in (1, 2, 4, 13):
            for so, do in ((off, 0), (0, off)):
                b2, t2 = gpu.encode_sp(e, be * e, a, 1, src_off=so, dst_off=do)
                assert b2 == blob and (t2 == table).all()
            for stride in (0, a[0].nbytes + 24, a[0].nbytes + 1):
                d = gpu.decode_sp(dtype, be * e, blob, table, 3, a[0].nbytes, off, 17 - off, stride)
                assert (d == a).all(), (dtype, off, stride)
                compared += a.nbytes
    # frames of nothing but background: no input at all
    a = np.zeros((2, 10000), np.uint16)
    blob, table = gpu.encode_sp(2, 8192, a)
    assert blob == b""
    d = gpu.decode_sp(np.uint16, 8192, blob, table, 2, a[0].nbytes)
    assert (d == a).all()
    compared += a.nbytes
    print("any alignment and stride: compared %d bytes" % compared)
    return compared


def check_queued(gpu, rng):
    compared = 0
    calls = []
    for k in range(6):
        dtype = TYPES[k % 4]
        e = np.dtype(dtype).itemsize
        a = frames_with(rng, dtype, 50003 * (k + 1), (0.01, 0.5)[k % 2], k, 2)
        blob, table = gpu.encode_sp(e, 65536, a, k)
        calls.append((a, gpu.queue(dtype, 65536, blob, table, 2, a[0].nbytes)))
        gpu.ok(calls[-1][1][0])
    gpu.ok(gpu.lib.sbz_ctx_wait(gpu.ctx))
    for a, q in calls:
        out, err = gpu.result(q)
        assert (err == 0).all() and (np.array(out) == a).all()
        compared += a.nbytes
    for env in ({"SLABITZ_FORCE_OVERFLOW": "1@0"}, {"SLABITZ_FORCE_OVERFLOW": "2@0"},
                {"SLABITZ_CHECK_SYNC": "1"}):
        g = Sp(env)
        a = frames_with(rng, np.uint16, 300005, 0.05, 2, 3)
        a[2] = frames_with(rng, np.uint16, 300005, 0.7, 2, 1)[0]
        blob, table = g.encode_sp(2, 253952, a, 2)
        for off in (0, 3):
            d = g.decode_sp(np.uint16, 253952, blob, table, 3, a[0].nbytes, off, off)
            assert (d == a).all(), env
            compared += a.nbytes
        g.close()
    print("queued and decoded again: compared %d bytes" % compared)
    return compared


def check_corrupt(gpu, rng, rounds=12):
    """Changed bytes in sparse blocks without zstd: the reference says what they decode to."""
    compared = bad = 0
    nf = 48
    for r in range(rounds):
        dtype = TYPES[r % 4]
        be = (300, 5000, 70000)[r % 3]
        a, (blob, table) = ref_frames(rng, dtype, be, be - r % 9, nf, [S, S | B, S | ZZ, S | B | ZZ])
        blob = bytearray(blob)
        for i in range(0, nf, 2):
            o, w = int(table["offs"][i]), int(table["events"][i]) * (2 if be <= 65536 else 4)
            for _k in range(1 + i % 3):
                blob[o + int(rng.integers(0, w))] ^= 1 << int(rng.integers(0, 8))
        blob = bytes(bytearray(blob))
        q = gpu.queue(dtype, be * np.dtype(dtype).itemsize, blob, table, nf, a[0].nbytes,
                      stride=a[0].nbytes + 40)
        gpu.ok(q[0])
        rc = gpu.lib.sbz_ctx_wait(gpu.ctx)
        out, err = gpu.result(q)
        nbad = 0
        for i in range(nf):
            o, n = int(table["offs"][i]), int(table["bytes"][i])
            want = ref_expand(table[i], blob[o:o + n], dtype)
            assert err[i] == (CORRUPT if want is None else OK), (r, i, err[i])
            if want is None:
                nbad += 1
            else:
                assert (out[i] == want).all(), (r, i)
                compared += want.nbytes
        assert rc == (CORRUPT if nbad else OK)
        bad += nbad
    assert bad
    # changed zstd frames: refused, or what libzstd makes of them
    for r in range(rounds):
        a, (blob, table) = ref_frames(rng, np.uint16, 6000, 6000, 8, [S | B | Z, B | Z])
        blob = bytearray(blob)
        blob[int(rng.integers(0, len(blob)))] ^= 1 << int(rng.integers(0, 8))
        blob = bytes(bytearray(blob))
        q = gpu.queue(np.uint16, 12000, blob, table, 8, a[0].nbytes, stride=a[0].nbytes + 40)
        gpu.ok(q[0])
        rc = gpu.lib.sbz_ctx_wait(gpu.ctx)
        out, err = gpu.result(q)
        assert (rc == OK) == (err == 0).all()
        for i in range(8):
            if err[i] == 0:
                o, n = int(table["offs"][i]), int(table["bytes"][i])
                assert (out[i] == ref_expand(table[i], blob[o:o + n], np.uint16)).all()
                compared += out[i].nbytes
            else:
                bad += 1
    a = frames_with(rng, np.uint16, 9000, 0.05)
    blob, table = gpu.encode_sp(2, 8192, a)
    assert (gpu.decode_sp(np.uint16, 8192, blob, table, 2, a[0].nbytes) == a).all()
    print("changed bytes: %d frames refused, compared %d bytes" % (bad, compared))
    return compared


def check_arguments(gpu, rng):
    lib = gpu.lib
    a = frames_with(rng, np.uint16, 10000, 0.05, 1)
    fb = a[0].nbytes
    blob, good = gpu.encode_sp(2, 8192, a, 1)
    p = gpu.cu.alloc(8 * fb)

    def enc(elem=2, block=8192, bg=0, me=100, centers=0, src=p, dst=p + 4 * fb, blocks=p + 7 * fb,
            cap=2 * fb):
        return lib.sbz_sparse_encode_device(gpu.ctx, elem, block, src, 2, fb, bg, me, centers, dst, cap,
                                            blocks, None)

    def dec(field=None, value=0, at=0, elem=2, chunk=fb, block=8192, src=p, nbytes=len(blob), n=2,
            cap=2 * fb, stride=0, dst=p + 4 * fb, err=0, table=True):
        t = good.copy()
        if field:
            t[field][at] = value
        g = sbzlib.Geom(elem, chunk, block)
        return lib.sbz_sparse_decode_device(gpu.ctx, ct.byref(g), src, nbytes,
                                            t.ctypes.data if table else None, n, dst, stride, cap, err,
                                            None)

    cases = [
        (enc, dict(elem=3), ARGS, "elem_size"), (enc, dict(block=8190), ARGS, "block_bytes"),
        (enc, dict(block=2 << 20), LIMIT, "block_bytes"), (enc, dict(bg=1 << 16), ARGS, "background"),
        (enc, dict(me=1001), ARGS, "max_events"), (enc, dict(centers=p + 4), ARGS, "dev_centers"),
        (enc, dict(blocks=p + 4), ARGS, "dev_blocks"), (enc, dict(src=0), ARGS, "dev_src"),
        (enc, dict(dst=0), ARGS, "dev_dst"), (enc, dict(blocks=0), ARGS, "dev_blocks"),
        (dec, dict(elem=3), ARGS, "elemSize"), (dec, dict(chunk=0), ARGS, "chunkBytes"),
        (dec, dict(chunk=fb - 1), ARGS, "chunkBytes"), (dec, dict(block=0), ARGS, "blockBytes"),
        (dec, dict(block=8191), ARGS, "blockBytes"), (dec, dict(block=1 << 25), LIMIT, "elements"),
        (dec, dict(src=0), ARGS, "dev_src"), (dec, dict(n=0), ARGS, "n is 0"),
        (dec, dict(cap=2 * fb - 1), ARGS, "dst_capacity"), (dec, dict(stride=fb - 1), ARGS, "dst_stride"),
        (dec, dict(dst=0), ARGS, "dev_dst"), (dec, dict(err=p + 2), ARGS, "dev_err"),
        (dec, dict(table=False), ARGS, "blocks"), (dec, dict(nbytes=1 << 33), LIMIT, "input"),
        (dec, dict(nbytes=len(blob) - 1), CORRUPT, "outside"),
        (dec, dict(field="offs", value=(1 << 64) - 8), CORRUPT, "outside"),
        (dec, dict(field="bytes", value=0), CORRUPT, "bytes"),
        (dec, dict(field="mode", value=16), CORRUPT, "mode"),
        (dec, dict(field="mode", value=B | S), CORRUPT, "bytes"),
        (dec, dict(field="mode", value=B), CORRUPT, "events"),
        (dec, dict(field="events", value=4097), CORRUPT, "events"),
        (dec, dict(field="elems", value=4095, at=1), CORRUPT, "block 1: elems"),
        (dec, dict(field="background", value=1 << 16, at=3), CORRUPT, "frame 1, block 0: background")]
    for f, kw, code, word in cases:
        rc = f(**kw)
        assert rc == code and word in gpu.error(), (kw, rc, gpu.error())
    # an output buffer that is too small is found by the wait, and the next call is right
    gpu.cu.htod(p, a.tobytes())
    gpu.ok(enc(bg=1, cap=len(blob) - 1))
    rc = lib.sbz_ctx_wait(gpu.ctx)
    assert rc == LIMIT, (rc, gpu.error())
    gpu.ok(enc(bg=1, cap=len(blob)))
    gpu.ok(lib.sbz_ctx_wait(gpu.ctx))
    assert gpu.cu.dtoh(p + 4 * fb, len(blob)) == blob
    gpu.cu.free(p)
    print("arguments: compared %d cases" % (len(cases) + 2))
    return len(cases) + 2


# ---- bsszstd wire format v2 ----

def to_bsszstd(blob, table, elem, block_elems):
    """A chunk from one frame's blocks"""
    parts = []
    for e in table:
        o, n = int(e["offs"]), int(e["bytes"])
        head = struct.pack("<Q", int(e["background"]))[:elem]
        if int(e["mode"]) & S:
            head += struct.pack("<H" if e["elems"] <= 65536 else "<I", int(e["events"]))
        parts.append(head + blob[o:o + n])
    total = int(table["elems"].sum())
    code = {1: 0, 2: 1, 4: 2, 8: 3}[elem]
    return (struct.pack("<II", total, min(block_elems, total)) +
            struct.pack("<%dI" % len(parts), *[len(p) for p in parts]) + struct.pack("<B", code) +
            struct.pack("<%dB" % len(parts), *[int(m) for m in table["mode"]]) + b"".join(parts))


def from_bsszstd(chunk):
    """(block_elems, table with offsets into the chunk)"""
    total, be = struct.unpack_from("<II", chunk, 0)
    nb = (total - 1) // be + 1
    sizes = struct.unpack_from("<%dI" % nb, chunk, 8)
    flags = struct.unpack_from("<B", chunk, 8 + 4 * nb)[0]
    elem, at = 1 << (flags & 3), 9 + 4 * nb
    if flags & 4:
        modes = [flags >> 3 & 15] * nb
    else:
        modes = struct.unpack_from("<%dB" % nb, chunk, at)
        at += nb
    table = np.zeros(nb, BLOCK)
    for i in range(nb):
        elems = min(be, total - i * be)
        head, n = elem, 0
        bg = struct.unpack("<Q", chunk[at:at + elem].ljust(8, b"\0"))[0]
        if modes[i] & S:
            w = 2 if elems <= 65536 else 4
            n = struct.unpack("<I", chunk[at + elem:at + elem + w].ljust(4, b"\0"))[0]
            head += w
        table[i] = (at + head, bg, sizes[i] - head, modes[i], n, elems)
        at += sizes[i]
    return be, table


def check_bsszstd(gpu, rng):
    path = os.environ.get("SLABITZ_BSSZSTD_LIB")
    if not path:
        print("bsszstd chunks: not run (SLABITZ_BSSZSTD_LIB is not set)")
        return 0
    lib = ct.CDLL(path)
    P, SZ = ct.c_void_p, ct.c_size_t
    lib.bsszstd_cctx_create.restype = lib.bsszstd_dctx_create.restype = P
    lib.bsszstd_compress_bound.restype = SZ
    lib.bsszstd_compress_bound.argtypes = [ct.c_uint32, SZ]
    lib.bsszstd_compress.argtypes = [P, P, ct.c_uint32, SZ, P, SZ, ct.POINTER(SZ)]
    lib.bsszstd_decompress.argtypes = [P, P, SZ, P, SZ]
    cc, dc = lib.bsszstd_cctx_create(), lib.bsszstd_dctx_create()
    compared, seen = 0, set()
    for dtype in TYPES:
        e = np.dtype(dtype).itemsize
        for n in (100, 70001, 3000003 // e):
            for share, bg, c in ((0, 0, 0), (0.01, 0, 0), (0.6, 0, 1), (1, 100, 104)):
                a = frames_with(rng, dtype, n, share, bg, 1)
                for block in (8192, 253952):
                    cs = None
                    if c:
                        cs = np.zeros(-(-n * e // block), ENTRY)
                        cs["center"], cs["zigzag"] = c, 1
                    blob, table = gpu.encode_sp(e, block, a, 0, 100, cs)
                    chunk = to_bsszstd(blob, table, e, block // e)
                    out = np.zeros(n, dtype)
                    rc = lib.bsszstd_decompress(dc, chunk, len(chunk), out.ctypes.data, out.nbytes)
                    assert rc == 0 and (out == a[0]).all(), (dtype, n, share, block, rc)
                    compared += a.nbytes
                buf = ct.create_string_buffer(lib.bsszstd_compress_bound(n, e))
                size = SZ()
                rc = lib.bsszstd_compress(cc, a.ctypes.data, n, e, buf, len(buf), ct.byref(size))
                assert rc == 0
                chunk = buf.raw[:size.value]
                be, table = from_bsszstd(chunk)
                seen.update(int(m) for m in table["mode"])
                d = gpu.decode_sp(dtype, be * e, chunk, table, 1, a.nbytes)
                assert (d == a).all(), (dtype, n, share)
                compared += a.nbytes
    lib.bsszstd_cctx_free.argtypes = lib.bsszstd_dctx_free.argtypes = [P]
    lib.bsszstd_cctx_free(cc)
    lib.bsszstd_dctx_free(dc)
    print("bsszstd chunks (its encoder used modes %s): compared %d bytes" % (sorted(seen), compared))
    return compared


def main():
    rng = default_rng(34)
    if "--quick" in sys.argv[1:]:  # for compute-sanitizer: few and small blocks, every kernel
        gpu = Sp()
        compared = check_placement(gpu, rng) + check_centers(gpu, rng) + check_corrupt(gpu, rng, 6)
        gpu.close()
        outcome.finish(compared)
        return
    gpu = Sp()
    compared = 0
    for check in (check_modes, check_encode, check_centers, check_placement, check_queued,
                  check_corrupt, check_arguments, check_bsszstd):
        compared += check(gpu, rng)
    gpu.close()
    outcome.finish(compared)


if __name__ == "__main__":
    main()
