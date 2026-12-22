#!/usr/bin/env python3
"""T13: Public C API (include/slabitz.h) test suite via ctypes.

Covers:
  - sbz_version, sbz_ctx_create (explicit dir & dladdr fallback), sbz_bshuf_output_bytes,
    sbz_zstd_frame_sizes;
  - invalid arguments (dst_stride < frame_bytes -> SBZ_ERR_ARGS, small dst_capacity);
  - sbz_bshuf_decode_device on both pac zstd files, both LZ4 files, and data/pac fixtures:
    2 contexts on 2 non-blocking streams in alternation + 1 upload stream with events,
    strided output (frame_bytes + 4096) with 0xA5 canary gaps, byte-exact vs h5py/oracle;
  - unaligned stride (frame_bytes + elem_size);
  - corrupt & unsupported chunks in dev_err (LZ4 & zstd) with intact neighbours;
  - sbz_bshuf_decode (host-copy mode, dev_src==0 and dev_src!=0) and sbz_zstd_decode;
  - non-blocking check: host call time < 25% of device time at 16 frames/call;
  - zero new allocations after warmup (sbz_ctx_alloc_count);
  - same-context two-stream event ordering (distinct payloads on 2 streams without wait).
"""

from __future__ import print_function, division

import ctypes as ct
import hashlib
import json
import os
import struct
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from py23 import perf_counter, run, as_bytes, default_rng  # noqa: E402
from h5compat import read_chunk, zstd_fallback, decode_chunk, decoded_chunk_part  # noqa: E402
from run_bshuf_chain import (KDIR, find_chunked)  # noqa: E402
from sbzlib import load as load_lib, Chunk, Geom  # noqa: E402
from sbzlib import cuda_driver as cuda  # noqa: E402
from paths import example  # noqa: E402
from outcome import finish, data_missing  # noqa: E402

SBZ_OK = 0
SBZ_ERR_ARGS = -3
SBZ_ERR_CORRUPT = -5
SBZ_ERR_LIMIT = -6
SBZ_ERR_UNSUPPORTED = -7
SBZ_ERR_BUSY = -8
SBZ_CODEC_LZ4 = 1
SBZ_CODEC_ZSTD = 2
# dev_src must hold 64 bytes behind the last chunk (include/slabitz.h): the decoder
# reads ahead; compute-sanitizer reports any upload allocated without them
SLACK = 64


def d_alloc(cu, nbytes):
    p = ct.c_uint64()
    assert cu.cuMemAlloc_v2(ct.byref(p), max(1, nbytes)) == 0
    return p.value


def h_alloc_pinned(cu, data):
    p = ct.c_void_p()
    assert cu.cuMemHostAlloc(ct.byref(p), max(1, len(data)), 0) == 0
    if data:
        ct.memmove(p.value, data, len(data))
    return p


def d_to_bytes(cu, ptr, nbytes):
    buf = ct.create_string_buffer(nbytes)
    assert cu.cuMemcpyDtoH_v2(buf, ptr, nbytes) == 0
    return buf.raw


def d_to_int32s(cu, ptr, n):
    buf = (ct.c_int32 * n)()
    assert cu.cuMemcpyDtoH_v2(buf, ptr, n * 4) == 0
    return list(buf)


def make_spans(raws):
    offs = 0
    spans = (Chunk * len(raws))()
    for i, r in enumerate(raws):
        spans[i] = Chunk(offs, len(r))
        offs += len(r)
    return b"".join(raws), spans


def geom_from_chunk(chunk, elem_size):
    total, bsz = struct.unpack(">QI", chunk[:12])
    return Geom(elem_size, total, bsz)


def read_h5_frames(path, max_frames=16):
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(path, "r") as f:
        ds = find_chunked(f)
        n = min(max_frames, ds.shape[0])
        elem_size = ds.dtype.itemsize
        raws = []
        wants = []
        for i in range(n):
            idx = (i,) + (0,) * (ds.ndim - 1)
            raw = read_chunk(ds.id, idx)
            raws.append(raw)
            if not zstd_fallback():
                wants.append(ds[i].tobytes())
            else:  # T29b: Python 2 (no hdf5plugin-zstd): the CPU reference decoder
                wants.append(decoded_chunk_part(ds, idx, decode_chunk(raw, ds.dtype)).tobytes())
    return raws, wants, elem_size


def main():
    import numpy as np
    from zstd_compat import zstd

    lib = load_lib()
    cu = cuda()
    ver = lib.sbz_version().decode()
    print("sbz_version:", ver)
    import slabitz
    assert ver == slabitz.__version__

    # Check dladdr fallback when SLABITZ_KERNEL_DIR is unset and build/kernels exists
    k_fat = os.path.join(ROOT, "build", "kernels")
    errbuf = ct.create_string_buffer(512)
    if os.path.isfile(os.path.join(k_fat, "sbz_kernels.id")):
        saved_kdir = os.environ.pop("SLABITZ_KERNEL_DIR", None)
        try:
            c_dl = lib.sbz_ctx_create(0, None, errbuf, len(errbuf))
            assert c_dl, "dladdr ctx_create failed: {}".format(errbuf.value.decode())
            lib.sbz_ctx_destroy(c_dl)
        finally:
            if saved_kdir is not None:
                os.environ["SLABITZ_KERNEL_DIR"] = saved_kdir

    c0 = lib.sbz_ctx_create(0, KDIR.encode(), errbuf, len(errbuf))
    c1 = lib.sbz_ctx_create(0, KDIR.encode(), errbuf, len(errbuf))
    assert c0 and c1, errbuf.value.decode()

    s_up = ct.c_void_p()
    s_a = ct.c_void_p()
    s_b = ct.c_void_p()
    assert cu.cuStreamCreate(ct.byref(s_up), 1) == 0
    assert cu.cuStreamCreate(ct.byref(s_a), 1) == 0
    assert cu.cuStreamCreate(ct.byref(s_b), 1) == 0

    compared = 0
    not_run = 0

    # 1. Argument validation (Reviewer check 1: dst_stride = frame_bytes - 1 -> SBZ_ERR_ARGS)
    pac_dir = os.path.join(ROOT, "data", "pac")
    pac_cases = sorted(f[:-5] for f in os.listdir(pac_dir) if f.endswith(".json"))
    manifest = []
    for cname in pac_cases:
        with open(os.path.join(pac_dir, cname + ".json")) as f:
            manifest.append(json.load(f))
    e0 = manifest[0]
    with open(os.path.join(pac_dir, e0["case"] + ".chunk.bin"), "rb") as f:
        blob0 = f.read()
    with open(os.path.join(pac_dir, e0["case"] + ".index")) as f:
        idx0 = json.load(f)
    raw0 = [blob0[x["offset"]:x["offset"] + x["length"]] for x in idx0]
    src0, sp0 = make_spans(raw0)
    g0 = geom_from_chunk(raw0[0], e0["elem_size"])
    out_bytes = ct.c_uint64()
    assert lib.sbz_bshuf_output_bytes(src0, sp0, len(raw0), ct.byref(out_bytes)) == SBZ_OK
    assert out_bytes.value == len(raw0) * g0.chunkBytes
    d_src0 = d_alloc(cu, len(src0) + SLACK)
    d_dst0 = d_alloc(cu, g0.chunkBytes * len(raw0))
    assert cu.cuMemcpyHtoD_v2(d_src0, src0, len(src0)) == 0
    rc = lib.sbz_bshuf_decode_device(c0, SBZ_CODEC_ZSTD, ct.byref(g0), d_src0, sp0, len(raw0),
                                     d_dst0, g0.chunkBytes - 1, g0.chunkBytes * len(raw0), 0, s_a, None)
    assert rc == SBZ_ERR_ARGS, "expected SBZ_ERR_ARGS for stride=frame-1, got {}".format(rc)
    rc = lib.sbz_bshuf_decode_device(c0, SBZ_CODEC_ZSTD, ct.byref(g0), d_src0, sp0, len(raw0),
                                     d_dst0, g0.chunkBytes, g0.chunkBytes * len(raw0) - 1, 0, s_a, None)
    assert rc == SBZ_ERR_ARGS, "expected SBZ_ERR_ARGS for small dst_capacity, got {}".format(rc)
    rc = lib.sbz_bshuf_decode_device(c0, 99, ct.byref(g0), d_src0, sp0, len(raw0),
                                     d_dst0, g0.chunkBytes, g0.chunkBytes * len(raw0), 0, s_a, None)
    assert rc == SBZ_ERR_ARGS
    cu.cuMemFree_v2(d_src0)
    cu.cuMemFree_v2(d_dst0)

    # 2. All committed data/pac fixtures (zstd & lz4) with strided output + canary bytes
    for ent in manifest:
        with open(os.path.join(pac_dir, ent["case"] + ".chunk.bin"), "rb") as f:
            blob = f.read()
        with open(os.path.join(pac_dir, ent["case"] + ".index")) as f:
            idx = json.load(f)
        raws = [blob[x["offset"]:x["offset"] + x["length"]] for x in idx]
        src, sp = make_spans(raws)
        g = geom_from_chunk(raws[0], ent["elem_size"])
        codec = SBZ_CODEC_LZ4 if ent["codec"] == "lz4" else SBZ_CODEC_ZSTD
        stride = g.chunkBytes + 4096
        cap = (len(raws) - 1) * stride + g.chunkBytes
        d_src = d_alloc(cu, len(src) + SLACK)
        d_dst = d_alloc(cu, cap)
        d_err = d_alloc(cu, len(raws) * 4)
        assert cu.cuMemcpyHtoD_v2(d_src, src, len(src)) == 0
        assert cu.cuMemsetD8_v2(d_dst, 0xA5, cap) == 0
        rc = lib.sbz_bshuf_decode_device(c0, codec, ct.byref(g), d_src, sp, len(raws),
                                         d_dst, stride, cap, d_err, s_a, None)
        assert rc == SBZ_OK, lib.sbz_ctx_error(c0).decode()
        assert lib.sbz_ctx_wait(c0) == SBZ_OK, lib.sbz_ctx_error(c0).decode()
        assert cu.cuStreamSynchronize(s_a) == 0
        assert d_to_int32s(cu, d_err, len(raws)) == [0] * len(raws)
        got = d_to_bytes(cu, d_dst, cap)
        for i in range(len(raws)):
            off = i * stride
            fhash = hashlib.sha256(got[off:off + g.chunkBytes]).hexdigest()
            assert fhash == ent["frames"][i]["sha256"], "{} frame {} sha256 mismatch".format(ent["case"], i)
            if i + 1 < len(raws):
                gap = got[off + g.chunkBytes:off + stride]
                assert gap == b"\xA5" * 4096, "{} canary modified!".format(ent["case"])
        compared += len(raws) * g.chunkBytes
        cu.cuMemFree_v2(d_src)
        cu.cuMemFree_v2(d_dst)
        cu.cuMemFree_v2(d_err)
    print("pac fixtures ({}/{}): PASS".format(len(manifest), len(manifest)))

    # 3. Real HDF5 files: 2 contexts, 2 decode streams in alternation, 1 upload stream + events
    real_files = [
        ("silicon_u16_zstd2_256k.h5", SBZ_CODEC_ZSTD),
        ("ceo2_u32_zstd2_256k.h5", SBZ_CODEC_ZSTD),
        ("silicon_lz4.h5", SBZ_CODEC_LZ4),
        ("ceo2_lz4.h5", SBZ_CODEC_LZ4),
    ]
    timing_samples = {}
    for fname, codec in real_files:
        fpath = example(fname)
        if not os.path.isfile(fpath) or not os.access(fpath, os.R_OK):
            not_run += data_missing("real data", fpath)
            continue
        raws, wants, elem_size = read_h5_frames(fpath, 16)
        n = len(raws)
        mid = n // 2
        batches = [(c0, s_a, raws[:mid], wants[:mid]), (c1, s_b, raws[mid:], wants[mid:])]
        g = geom_from_chunk(raws[0], elem_size)
        stride = g.chunkBytes + 4096
        evs = []
        allocs = []
        for ctx_h, st, b_raws, b_wants in batches:
            src, sp = make_spans(b_raws)
            hp = h_alloc_pinned(cu, src)
            d_src = d_alloc(cu, len(src) + SLACK)
            cap = (len(b_raws) - 1) * stride + g.chunkBytes
            d_dst = d_alloc(cu, cap)
            d_err = d_alloc(cu, len(b_raws) * 4)
            assert cu.cuMemsetD8_v2(d_dst, 0xA5, cap) == 0
            ev = ct.c_void_p()
            assert cu.cuEventCreate(ct.byref(ev), 2) == 0
            assert cu.cuMemcpyHtoDAsync_v2(d_src, hp.value, len(src), s_up) == 0
            assert cu.cuEventRecord(ev, s_up) == 0
            assert cu.cuStreamWaitEvent(st, ev, 0) == 0
            rc = lib.sbz_bshuf_decode_device(ctx_h, codec, ct.byref(g), d_src, sp, len(b_raws),
                                             d_dst, stride, cap, d_err, st, None)
            assert rc == SBZ_OK, lib.sbz_ctx_error(ctx_h).decode()
            evs.append((ctx_h, st, ev, hp, d_src, d_dst, d_err, cap, sp, b_wants))
            allocs.extend([d_src, d_dst, d_err])
        for ctx_h, st, ev, hp, d_src, d_dst, d_err, cap, sp, b_wants in evs:
            assert lib.sbz_ctx_wait(ctx_h) == SBZ_OK, lib.sbz_ctx_error(ctx_h).decode()
            assert cu.cuStreamSynchronize(st) == 0
            assert d_to_int32s(cu, d_err, len(b_wants)) == [0] * len(b_wants)
            got = d_to_bytes(cu, d_dst, cap)
            for i, w in enumerate(b_wants):
                off = i * stride
                assert got[off:off + g.chunkBytes] == w, "{} frame {} mismatch".format(fname, i)
                if i + 1 < len(b_wants):
                    assert got[off + g.chunkBytes:off + stride] == b"\xA5" * 4096
                compared += g.chunkBytes
            cu.cuEventDestroy_v2(ev)
            cu.cuMemFreeHost(hp)
        for p in allocs:
            cu.cuMemFree_v2(p)
        print("real {} ({} frames, 2-ctx + upload stream): PASS".format(fname, n))
        if fname in ("silicon_u16_zstd2_256k.h5", "silicon_lz4.h5"):
            timing_samples[codec] = (raws, g, wants)

    # 4. Unaligned stride (frame_bytes + elem_size)
    from bshuf_compat import bitshuffle  # the package, or its numpy backport (Python 2)
    arr = (np.arange(10000, dtype=np.uint16) * 13 + 7).reshape(1, 100, 100)
    c_lz4 = bitshuffle.compress_lz4(arr[0], block_size=0).tobytes()
    raw_u = struct.pack(">QI", arr[0].nbytes, 8192) + c_lz4
    src_u, sp_u = make_spans([raw_u, raw_u])
    g_u = Geom(2, arr[0].nbytes, 8192)
    stride_u = g_u.chunkBytes + 2  # not 4-byte or 16-byte aligned!
    cap_u = stride_u + g_u.chunkBytes
    d_src_u = d_alloc(cu, len(src_u) + SLACK)
    d_dst_u = d_alloc(cu, cap_u)
    assert cu.cuMemcpyHtoD_v2(d_src_u, src_u, len(src_u)) == 0
    assert cu.cuMemsetD8_v2(d_dst_u, 0xA5, cap_u) == 0
    assert lib.sbz_bshuf_decode_device(c0, SBZ_CODEC_LZ4, ct.byref(g_u), d_src_u, sp_u, 2,
                                       d_dst_u, stride_u, cap_u, 0, s_a, None) == SBZ_OK
    assert lib.sbz_ctx_wait(c0) == SBZ_OK
    assert cu.cuStreamSynchronize(s_a) == 0
    got_u = d_to_bytes(cu, d_dst_u, cap_u)
    want_u = arr[0].tobytes()
    assert got_u[:g_u.chunkBytes] == want_u
    assert got_u[g_u.chunkBytes:stride_u] == b"\xA5\xA5"
    assert got_u[stride_u:] == want_u
    compared += 2 * g_u.chunkBytes
    cu.cuMemFree_v2(d_src_u)
    cu.cuMemFree_v2(d_dst_u)

    # 5. Corrupt & unsupported chunks in dev_err (LZ4 and zstd) with neighbours intact
    # 5a. LZ4 corrupt block
    bad_lz4 = raw_u[:16] + b"\xff\xff\x00\x00" + raw_u[20:]
    src_bl, sp_bl = make_spans([raw_u, bad_lz4, raw_u])
    d_src_bl = d_alloc(cu, len(src_bl) + SLACK)
    d_dst_bl = d_alloc(cu, 3 * g_u.chunkBytes)
    d_err_bl = d_alloc(cu, 12)
    assert cu.cuMemcpyHtoD_v2(d_src_bl, src_bl, len(src_bl)) == 0
    assert lib.sbz_bshuf_decode_device(c0, SBZ_CODEC_LZ4, ct.byref(g_u), d_src_bl, sp_bl, 3,
                                       d_dst_bl, 0, 3 * g_u.chunkBytes, d_err_bl, s_a, None) == SBZ_OK
    rc = lib.sbz_ctx_wait(c0)
    assert rc == SBZ_ERR_CORRUPT, "expected SBZ_ERR_CORRUPT, got {}".format(rc)
    assert cu.cuStreamSynchronize(s_a) == 0
    errs_bl = d_to_int32s(cu, d_err_bl, 3)
    assert errs_bl == [0, SBZ_ERR_CORRUPT, 0], "bad LZ4 dev_err: {}".format(errs_bl)
    got_bl = d_to_bytes(cu, d_dst_bl, 3 * g_u.chunkBytes)
    assert got_bl[:g_u.chunkBytes] == want_u
    assert got_bl[2 * g_u.chunkBytes:] == want_u
    cu.cuMemFree_v2(d_src_bl)
    cu.cuMemFree_v2(d_dst_bl)
    cu.cuMemFree_v2(d_err_bl)

    # 5b. zstd corrupt magic & unsupported dictionary ID in dev_err
    raw_z_ok = raw0[0]
    g_z = geom_from_chunk(raw_z_ok, e0["elem_size"])
    # corrupt magic in first frame of chunk 1
    bad_z_magic = bytearray(raw_z_ok)
    bad_z_magic[16:20] = b"\x00\x00\x00\x00"
    # dictionary ID flag (0x03 in FHD byte at offset 20) in chunk 2
    bad_z_dict = bytearray(raw_z_ok)
    bad_z_dict[20] = (bad_z_dict[20] & ~0x03) | 0x01
    src_bz, sp_bz = make_spans([raw_z_ok, as_bytes(bad_z_magic), as_bytes(bad_z_dict), raw_z_ok])
    d_src_bz = d_alloc(cu, len(src_bz) + SLACK)
    d_dst_bz = d_alloc(cu, 4 * g_z.chunkBytes)
    d_err_bz = d_alloc(cu, 16)
    assert cu.cuMemcpyHtoD_v2(d_src_bz, src_bz, len(src_bz)) == 0
    assert lib.sbz_bshuf_decode_device(c0, SBZ_CODEC_ZSTD, ct.byref(g_z), d_src_bz, sp_bz, 4,
                                       d_dst_bz, 0, 4 * g_z.chunkBytes, d_err_bz, s_a, None) == SBZ_OK
    rc = lib.sbz_ctx_wait(c0)
    assert rc in (SBZ_ERR_CORRUPT, SBZ_ERR_UNSUPPORTED), "unexpected rc {}".format(rc)
    assert cu.cuStreamSynchronize(s_a) == 0
    errs_bz = d_to_int32s(cu, d_err_bz, 4)
    assert errs_bz == [0, SBZ_ERR_CORRUPT, SBZ_ERR_UNSUPPORTED, 0], "bad zstd dev_err: {}".format(errs_bz)
    got_bz = d_to_bytes(cu, d_dst_bz, 4 * g_z.chunkBytes)
    assert got_bz[:g_z.chunkBytes] == got_bz[3 * g_z.chunkBytes:]
    cu.cuMemFree_v2(d_src_bz)
    cu.cuMemFree_v2(d_dst_bz)
    cu.cuMemFree_v2(d_err_bz)
    print("dev_err corrupt/unsupported (LZ4 & zstd): PASS")

    # 6. sbz_bshuf_decode (host-copy mode) & sbz_zstd_decode + sbz_zstd_frame_sizes
    d_dst_hc = d_alloc(cu, 2 * g_u.chunkBytes)
    d_err_hc = d_alloc(cu, 8)
    assert lib.sbz_bshuf_decode(c0, SBZ_CODEC_LZ4, 2, src_u, 0, sp_u, 2,
                                d_dst_hc, 0, 2 * g_u.chunkBytes, d_err_hc, s_a, None) == SBZ_OK
    assert lib.sbz_ctx_wait(c0) == SBZ_OK
    assert cu.cuStreamSynchronize(s_a) == 0
    assert d_to_int32s(cu, d_err_hc, 2) == [0, 0]
    assert d_to_bytes(cu, d_dst_hc, 2 * g_u.chunkBytes) == want_u * 2
    compared += 2 * g_u.chunkBytes
    cu.cuMemFree_v2(d_dst_hc)
    cu.cuMemFree_v2(d_err_hc)

    p0 = b"hello " * 1000
    p1 = b"slabitz " * 1500
    zf = zstd.compress(p0) + zstd.compress(p1)
    zs_arr = (ct.c_uint64 * 2)()
    zf_cnt = ct.c_uint32()
    zf_tot = ct.c_uint64()
    assert lib.sbz_zstd_frame_sizes(zf, len(zf), None, 2, zs_arr, ct.byref(zf_cnt),
                                    ct.byref(zf_tot)) == SBZ_OK
    assert zf_cnt.value == 2 and list(zs_arr) == [len(p0), len(p1)] and zf_tot.value == len(p0) + len(p1)
    d_zout = d_alloc(cu, zf_tot.value)
    d_zerr = d_alloc(cu, 8)
    assert lib.sbz_zstd_decode(c0, zf, len(zf), 0, None, 0, d_zout, zf_tot.value,
                               d_zerr, s_a) == SBZ_OK
    assert lib.sbz_ctx_wait(c0) == SBZ_OK
    assert cu.cuStreamSynchronize(s_a) == 0
    assert d_to_int32s(cu, d_zerr, 2) == [0, 0]
    assert d_to_bytes(cu, d_zout, zf_tot.value) == p0 + p1
    compared += zf_tot.value
    cu.cuMemFree_v2(d_zout)
    cu.cuMemFree_v2(d_zerr)
    print("sbz_bshuf_decode + sbz_zstd_decode: PASS")

    # 7. Non-blocking timing check (host time < 25% of device time at 16 frames/call)
    #    and zero new allocations after warmup
    if not timing_samples:
        # fallback (no real data): 16 synthetic frames of 2M u16 (4 MiB, about a real
        # frame: smaller frames are too little device work for the 25% check), 8 KiB blocks.
        # bitshuffle-zstd chunk: 12-byte header, then per block a big-endian u32
        # compressed size and one zstd frame of that block, bitshuffled on its own
        # (bitshuffle.bitshuffle shuffles each 4096-element block separately).
        a16 = np.random.RandomState(26).poisson(20.0, (16, 1 << 21)).astype(np.uint16)

        def zstd_chunk(a):
            shuf = bitshuffle.bitshuffle(a, block_size=4096).tobytes()
            blocks = [zstd.compress(shuf[o:o + 8192]) for o in range(0, len(shuf), 8192)]
            return struct.pack(">QI", a.nbytes, 8192) + b"".join(
                struct.pack(">I", len(f)) + f for f in blocks)
        r16_z = [zstd_chunk(a16[i]) for i in range(16)]
        # compress_lz4 writes the per-block sizes but not the 12-byte chunk header
        r16_l = [struct.pack(">QI", a16[i].nbytes, 8192) + bitshuffle.compress_lz4(a16[i], block_size=0).tobytes()
                 for i in range(16)]
        w16 = [a16[i].tobytes() for i in range(16)]
        timing_samples[SBZ_CODEC_ZSTD] = (r16_z, Geom(2, a16[0].nbytes, 8192), w16)
        timing_samples[SBZ_CODEC_LZ4] = (r16_l, Geom(2, a16[0].nbytes, 8192), w16)
        print("non-blocking timing: no real data, synthetic frames")

    for codec, (t_raws, t_g, t_wants) in timing_samples.items():
        t_src, t_sp = make_spans(t_raws)
        d_tsrc = d_alloc(cu, len(t_src) + SLACK)
        d_tdst = d_alloc(cu, len(t_raws) * t_g.chunkBytes)
        d_terr = d_alloc(cu, len(t_raws) * 4)
        assert cu.cuMemcpyHtoD_v2(d_tsrc, t_src, len(t_src)) == 0
        # warmup
        for _ in range(2):
            assert lib.sbz_bshuf_decode_device(c0, codec, ct.byref(t_g), d_tsrc, t_sp, len(t_raws),
                                               d_tdst, 0, len(t_raws) * t_g.chunkBytes, d_terr, s_a, None) == SBZ_OK
            assert lib.sbz_ctx_wait(c0) == SBZ_OK
        assert cu.cuStreamSynchronize(s_a) == 0
        # the timed frames decode correctly (the fallback frames were never checked)
        assert d_to_int32s(cu, d_terr, len(t_raws)) == [0] * len(t_raws)
        assert d_to_bytes(cu, d_tdst, len(t_raws) * t_g.chunkBytes) == b"".join(t_wants)
        compared += len(t_raws) * t_g.chunkBytes
        alloc_before = lib.sbz_ctx_alloc_count(c0)

        ev0, ev1 = ct.c_void_p(), ct.c_void_p()
        assert cu.cuEventCreate(ct.byref(ev0), 0) == 0
        assert cu.cuEventCreate(ct.byref(ev1), 0) == 0
        host_ms_list = []
        dev_ms_list = []
        for _ in range(10):
            assert cu.cuEventRecord(ev0, s_a) == 0
            t0 = perf_counter()
            rc = lib.sbz_bshuf_decode_device(c0, codec, ct.byref(t_g), d_tsrc, t_sp, len(t_raws),
                                             d_tdst, 0, len(t_raws) * t_g.chunkBytes, d_terr, s_a, None)
            t1 = perf_counter()
            assert rc == SBZ_OK
            assert cu.cuEventRecord(ev1, s_a) == 0
            q = lib.sbz_ctx_query(c0)
            assert q in (SBZ_OK, SBZ_ERR_BUSY), "unexpected query rc {}".format(q)
            assert lib.sbz_ctx_wait(c0) == SBZ_OK
            assert cu.cuEventSynchronize(ev1) == 0
            ms = ct.c_float()
            assert cu.cuEventElapsedTime(ct.byref(ms), ev0, ev1) == 0
            host_ms_list.append((t1 - t0) * 1e3)
            dev_ms_list.append(ms.value)
        alloc_after = lib.sbz_ctx_alloc_count(c0)
        assert alloc_after == alloc_before, "hot-path allocs: {} -> {}".format(alloc_before, alloc_after)
        h_med = sorted(host_ms_list)[len(host_ms_list) // 2]
        d_med = sorted(dev_ms_list)[len(dev_ms_list) // 2]
        cname = "lz4" if codec == SBZ_CODEC_LZ4 else "zstd"
        print("non-blocking {} (16 frames): host {:.3f} ms, device {:.3f} ms "
              "({:.1f}%), allocs={}".format(cname, h_med, d_med,
                                            100.0 * h_med / d_med, alloc_after - alloc_before))
        assert h_med < 0.25 * d_med, "{}: host {:.3f} ms >= 25% of device {:.3f} ms".format(
            cname, h_med, d_med)
        cu.cuEventDestroy_v2(ev0)
        cu.cuEventDestroy_v2(ev1)
        cu.cuMemFree_v2(d_tsrc)
        cu.cuMemFree_v2(d_tdst)
        cu.cuMemFree_v2(d_terr)

    # 8. Same-context two-stream event ordering (Reviewer check 2)
    #    Queue alternating decodes on ONE context (c0) across s_a and s_b without wait() between
    #    them, using distinct payloads and separate output buffers.
    r_a, g_oa = timing_samples[SBZ_CODEC_ZSTD][:2]
    r_b = list(reversed(r_a))
    src_oa, sp_oa = make_spans(r_a)
    src_ob, sp_ob = make_spans(r_b)
    d_ina = d_alloc(cu, len(src_oa) + SLACK)
    d_inb = d_alloc(cu, len(src_ob) + SLACK)
    out_sz = len(r_a) * g_oa.chunkBytes
    d_outa = d_alloc(cu, out_sz)
    d_outb = d_alloc(cu, out_sz)
    assert cu.cuMemcpyHtoD_v2(d_ina, src_oa, len(src_oa)) == 0
    assert cu.cuMemcpyHtoD_v2(d_inb, src_ob, len(src_ob)) == 0
    # Warmup c0 so zstd capacities are learned and capture expected outputs
    assert lib.sbz_bshuf_decode_device(c0, SBZ_CODEC_ZSTD, ct.byref(g_oa), d_ina, sp_oa, len(r_a),
                                       d_outa, 0, out_sz, 0, s_a, None) == SBZ_OK
    assert lib.sbz_ctx_wait(c0) == SBZ_OK
    assert lib.sbz_bshuf_decode_device(c0, SBZ_CODEC_ZSTD, ct.byref(g_oa), d_inb, sp_ob, len(r_b),
                                       d_outb, 0, out_sz, 0, s_b, None) == SBZ_OK
    assert lib.sbz_ctx_wait(c0) == SBZ_OK
    want_oa = d_to_bytes(cu, d_outa, out_sz)
    want_ob = d_to_bytes(cu, d_outb, out_sz)
    assert want_oa != want_ob
    for _ in range(6):
        assert lib.sbz_bshuf_decode_device(c0, SBZ_CODEC_ZSTD, ct.byref(g_oa), d_ina, sp_oa, len(r_a),
                                           d_outa, 0, out_sz, 0, s_a, None) == SBZ_OK
        assert lib.sbz_bshuf_decode_device(c0, SBZ_CODEC_ZSTD, ct.byref(g_oa), d_inb, sp_ob, len(r_b),
                                           d_outb, 0, out_sz, 0, s_b, None) == SBZ_OK
    assert lib.sbz_ctx_wait(c0) == SBZ_OK
    assert cu.cuStreamSynchronize(s_a) == 0
    assert cu.cuStreamSynchronize(s_b) == 0
    assert d_to_bytes(cu, d_outa, out_sz) == want_oa, "two-stream same-ctx stream A corrupted!"
    assert d_to_bytes(cu, d_outb, out_sz) == want_ob, "two-stream same-ctx stream B corrupted!"
    compared += 2 * out_sz
    cu.cuMemFree_v2(d_ina)
    cu.cuMemFree_v2(d_inb)
    cu.cuMemFree_v2(d_outa)
    cu.cuMemFree_v2(d_outb)
    print("same-context two-stream ordering: PASS")

    cu.cuStreamDestroy_v2(s_up)
    cu.cuStreamDestroy_v2(s_a)
    cu.cuStreamDestroy_v2(s_b)
    lib.sbz_ctx_destroy(c0)
    lib.sbz_ctx_destroy(c1)

    assert compared > 0
    test_encode_api(lib, cu)
    test_error_reports(lib, cu)
    print("PASS: {} B compared, 0 failed".format(compared))
    finish(compared, 0, not_run, "real data missing", unit="bytes")


def test_encode_api(lib, cu):
    import numpy as np
    ctx = lib.sbz_ctx_create(0, KDIR.encode(), None, 0)
    assert ctx
    try:
        # sbz_bshuf_encode_bound valid & invalid args
        assert lib.sbz_bshuf_encode_bound(2, 8192, 1, 16384) > 16384
        assert lib.sbz_bshuf_encode_bound(2, 8192, 1, 0) == 0
        assert lib.sbz_bshuf_encode_bound(3, 8192, 1, 16384) == 0
        assert lib.sbz_bshuf_encode_bound(2, 8192, 0, 16384) == 0
        assert lib.sbz_bshuf_encode_bound(2, 8192, 0xFFFFFFFF, 1 << 40) == 0

        # Argument / overflow rejections
        assert lib.sbz_bshuf_encode_device(ctx, SBZ_CODEC_ZSTD, 2, 8192, 1, 0, 16384, 1, 32768, 0, None, None) == SBZ_ERR_ARGS
        assert lib.sbz_bshuf_encode_device(ctx, SBZ_CODEC_ZSTD, 2, 8192, 1, 1, 0, 1, 32768, 0, None, None) == SBZ_ERR_ARGS
        assert lib.sbz_bshuf_encode_device(ctx, SBZ_CODEC_ZSTD, 2, 8192, 0, 1, 16384, 1, 32768, 0, None, None) == SBZ_ERR_ARGS
        assert lib.sbz_bshuf_encode_device(ctx, SBZ_CODEC_ZSTD, 2, 8192, 1, 1, 16384, 0, 32768, 0, None, None) == SBZ_ERR_ARGS
        # CF-04a: wrapped 64-bit product (2^31 * 2^33 == 0 mod 2^64)
        assert lib.sbz_bshuf_encode_device(ctx, SBZ_CODEC_ZSTD, 1, 8192, 1, 1 << 31, 1 << 33, 1, 1 << 30, 0, None, None) == SBZ_ERR_LIMIT
        # CF-04b: input <= 4 GiB whose encoded output bound exceeds 4 GiB
        assert lib.sbz_bshuf_encode_device(ctx, SBZ_CODEC_ZSTD, 2, 8192, 1, 16, 256 * 1024 * 1024, 1, 1 << 32, 0, None, None) == SBZ_ERR_LIMIT

        # CF-04c: 5 queued encodes without wait(), then one wait()
        rng = default_rng(1901)
        fb = 32768
        blk = 8192
        cap = lib.sbz_bshuf_encode_bound(2, blk, 1, fb)
        frames = [rng.integers(0, 500, size=fb // 2, dtype=np.uint16) for _ in range(5)]
        d_srcs = [d_alloc(cu, fb) for _ in range(5)]
        d_dsts = [d_alloc(cu, cap) for _ in range(5)]
        d_offs = [d_alloc(cu, 16) for _ in range(5)]
        d_dec = d_alloc(cu, fb)
        try:
            for i in range(5):
                assert cu.cuMemcpyHtoD_v2(d_srcs[i], frames[i].ctypes.data, fb) == 0
                assert lib.sbz_bshuf_encode_device(
                    ctx, SBZ_CODEC_ZSTD, 2, blk, d_srcs[i], 1, fb, d_dsts[i], cap, d_offs[i], None, None
                ) == SBZ_OK
            assert lib.sbz_ctx_wait(ctx) == SBZ_OK
            csizes = []
            for i in range(5):
                offs = (ct.c_uint64 * 2)()
                assert cu.cuMemcpyDtoH_v2(offs, d_offs[i], 16) == 0
                csize = offs[1] - offs[0]
                assert 12 < csize <= cap
                csizes.append(csize)
                sp = Chunk(0, csize)
                g = Geom(2, fb, blk)
                assert lib.sbz_bshuf_decode_device(
                    ctx, SBZ_CODEC_ZSTD, ct.byref(g), d_dsts[i], ct.byref(sp), 1, d_dec, 0, fb, 0, None, None
                ) == SBZ_OK
                assert lib.sbz_ctx_wait(ctx) == SBZ_OK
                got = d_to_bytes(cu, d_dec, fb)
                assert got == frames[i].tobytes(), "5-queued encode frame {} mismatch".format(i)

            # CF-06.7: encode_device + decode_device + single sbz_ctx_wait()
            assert lib.sbz_bshuf_encode_device(
                ctx, SBZ_CODEC_LZ4, 2, blk, d_srcs[0], 1, fb, d_dsts[0], cap, d_offs[0], None, None
            ) == SBZ_OK
            g = Geom(2, fb, blk)
            sp0 = Chunk(0, csizes[1])
            assert lib.sbz_bshuf_decode_device(
                ctx, SBZ_CODEC_ZSTD, ct.byref(g), d_dsts[1], ct.byref(sp0), 1, d_dec, 0, fb, 0, None, None
            ) == SBZ_OK
            assert lib.sbz_ctx_wait(ctx) == SBZ_OK
            assert d_to_bytes(cu, d_dec, fb) == frames[1].tobytes()

            # CF-06.8: encode error then decode error -> sbz_ctx_error reflects decode error
            assert lib.sbz_bshuf_encode_device(
                ctx, SBZ_CODEC_ZSTD, 2, blk, d_srcs[0], 1, fb, d_dsts[0], 8, d_offs[0], None, None
            ) == SBZ_OK
            assert lib.sbz_ctx_wait(ctx) == SBZ_ERR_LIMIT
            assert len(lib.sbz_ctx_error(ctx)) > 0
            assert lib.sbz_bshuf_decode_device(
                ctx, 99, ct.byref(g), d_dsts[1], ct.byref(sp0), 1, d_dec, 0, fb, 0, None, None
            ) == SBZ_ERR_ARGS
            err_msg = lib.sbz_ctx_error(ctx).decode()
            assert "unknown codec" in err_msg, "unexpected error msg: {!r}".format(err_msg)
        finally:
            for p in d_srcs + d_dsts + d_offs + [d_dec]:
                cu.cuMemFree_v2(p)
        print("encode C API (bounds, overflow, 5-queued, mixed wait, error attr): PASS")
    finally:
        lib.sbz_ctx_destroy(ctx)

    import platform
    run(["make", "-s", "build/fuzz_encode"], cwd=ROOT, check=True)
    fuzz_bin = os.path.join(ROOT, "build", "fuzz_encode")
    fuzz_cmd = ["setarch", platform.machine(), "-R", fuzz_bin]
    r = run(fuzz_cmd, cwd=ROOT, timeout=60, capture=True, text=True)
    assert r.returncode == 0, "fuzz_encode failed (rc={}):\n{}\n{}".format(
        r.returncode, r.stdout, r.stderr)
    print(r.stdout.strip())


def ctx_with_env(lib, env):
    """An sbz_ctx created with the environment switches `env` set (read at create)."""
    saved = dict((k, os.environ.get(k)) for k in env)
    os.environ.update(env)
    try:
        errbuf = ct.create_string_buffer(512)
        ctx = lib.sbz_ctx_create(0, KDIR.encode(), errbuf, len(errbuf))
        assert ctx, errbuf.value.decode()
        return ctx
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_error_reports(lib, cu):
    """Error codes and messages of the public calls (T32 Part A): every argument
    error names its argument (A1), an encoder allocation failure is SBZ_ERR_NOMEM
    (A2), zstd frame-list and size checks and a wait where both chains fail (A9),
    a chunk claiming more than 4 GiB (A11)."""
    import numpy as np
    from zstd_compat import zstd
    SBZ_ERR_NOMEM = -2
    ctx = lib.sbz_ctx_create(0, KDIR.encode(), None, 0)
    assert ctx
    n_checks = [0]

    def expect(name, rc, want_rc, *words):
        msg = lib.sbz_ctx_error(ctx).decode()
        assert rc == want_rc, "{}: rc {} (want {}): {}".format(name, rc, want_rc, msg)
        for w in words:
            assert w in msg, "{}: message {!r} lacks {!r}".format(name, msg, w)
        n_checks[0] += 1
        print("  ok  {}: rc {}, {!r}".format(name, rc, msg))

    rng = np.random.RandomState(32)
    frame = rng.randint(0, 300, size=4096).astype(np.uint16)
    fb, blk = frame.nbytes, 8192
    cap = lib.sbz_bshuf_encode_bound(2, blk, 1, fb)
    d_src = d_alloc(cu, fb)
    d_dst = d_alloc(cu, cap)
    d_offs = d_alloc(cu, 16)
    d_out = d_alloc(cu, fb)
    d_err = d_alloc(cu, 8)
    try:
        assert cu.cuMemcpyHtoD_v2(d_src, frame.tobytes(), fb) == 0
        assert lib.sbz_bshuf_encode_device(ctx, SBZ_CODEC_ZSTD, 2, blk, d_src, 1, fb, d_dst,
                                           cap, d_offs, None, None) == SBZ_OK
        assert lib.sbz_ctx_wait(ctx) == SBZ_OK
        offs = struct.unpack("<2Q", d_to_bytes(cu, d_offs, 16))
        chunk = d_to_bytes(cu, d_dst, offs[1])
        g = Geom(2, fb, blk)
        sp = Chunk(0, len(chunk))

        # A1: an argument error after a failing call names the new argument
        rc = lib.sbz_bshuf_decode_device(ctx, 99, ct.byref(g), d_dst, ct.byref(sp), 1, d_out,
                                         0, fb, 0, None, None)
        expect("A1 unknown codec", rc, SBZ_ERR_ARGS, "unknown codec 99")
        rc = lib.sbz_bshuf_decode_device(ctx, SBZ_CODEC_ZSTD, None, d_dst, ct.byref(sp), 1,
                                         d_out, 0, fb, 0, None, None)
        expect("A1 decode_device geom NULL", rc, SBZ_ERR_ARGS, "geom")
        rc = lib.sbz_bshuf_decode_device(ctx, SBZ_CODEC_ZSTD, ct.byref(g), d_dst, ct.byref(sp),
                                         0, d_out, 0, fb, 0, None, None)
        expect("A1 decode_device n 0", rc, SBZ_ERR_ARGS, "n is 0")
        rc = lib.sbz_bshuf_decode(ctx, SBZ_CODEC_ZSTD, 2, None, 0, ct.byref(sp), 1, d_out, 0, fb,
                                  0, None, None)
        expect("A1 decode host_src NULL", rc, SBZ_ERR_ARGS, "host_src")
        rc = lib.sbz_bshuf_decode(ctx, SBZ_CODEC_ZSTD, 2, chunk, 0, ct.byref(sp), 1, 0, 0, fb,
                                  0, None, None)
        expect("A1 decode dev_dst 0", rc, SBZ_ERR_ARGS, "dev_dst")
        zf = zstd.compress(b"slabitz " * 1000)
        rc = lib.sbz_zstd_decode(ctx, zf, len(zf), 0, None, 0, 0, 8000, 0, None)
        expect("A1 zstd_decode dev_dst 0", rc, SBZ_ERR_ARGS, "dev_dst")

        # A9: a frame list of length 0 is an argument error (as in sbz_zstd_frame_sizes)
        zsp = Chunk(0, len(zf))
        rc = lib.sbz_zstd_decode(ctx, zf, len(zf), 0, ct.byref(zsp), 0, d_out, fb, 0, None)
        expect("A9 zstd_decode frames, n 0", rc, SBZ_ERR_ARGS, "n is 0")
        cnt, tot = ct.c_uint32(), ct.c_uint64()
        assert lib.sbz_zstd_frame_sizes(zf, len(zf), ct.byref(zsp), 0, None, ct.byref(cnt),
                                        ct.byref(tot)) == SBZ_ERR_ARGS
        # A9: over 4 GiB of input is SBZ_ERR_LIMIT for both (the size is checked first:
        # nothing past the 8000 bytes is read)
        big = (5 << 30)
        rc = lib.sbz_zstd_frame_sizes(zf, big, None, 0, None, ct.byref(cnt), ct.byref(tot))
        assert rc == SBZ_ERR_LIMIT, "A9 frame_sizes 5 GiB: rc {}".format(rc)
        print("  ok  A9 zstd_frame_sizes 5 GiB: rc {}".format(rc))
        n_checks[0] += 1
        rc = lib.sbz_zstd_decode(ctx, zf, big, 0, None, 0, d_out, fb, 0, None)
        expect("A9 zstd_decode 5 GiB", rc, SBZ_ERR_LIMIT, "4 GiB")

        # A11: a chunk whose header claims more than 4 GiB
        huge = struct.pack(">QI", 5 << 30, blk) + struct.pack(">I", 4) + b"\0" * 48
        hsp = Chunk(0, len(huge))
        nb = ct.c_uint64()
        rc = lib.sbz_bshuf_output_bytes(huge, ct.byref(hsp), 1, ct.byref(nb))
        assert rc == SBZ_ERR_LIMIT, "A11 output_bytes: rc {} ({} bytes)".format(rc, nb.value)
        print("  ok  A11 bshuf_output_bytes 5 GiB chunk: rc {}".format(rc))
        n_checks[0] += 1
        rc = lib.sbz_bshuf_decode(ctx, SBZ_CODEC_ZSTD, 2, huge, 0, ct.byref(hsp), 1, d_out, 0, fb,
                                  d_err, None, None)
        expect("A11 decode 5 GiB chunk", rc, SBZ_ERR_LIMIT, "chunk 0", "4 GiB")

        # A9: encode overflow and corrupt decode in one wait: the encode's code, both messages
        bad = bytearray(chunk)
        bad[12:16] = struct.pack(">I", len(bad))  # first block record past the chunk's end
        d_bad = d_alloc(cu, len(bad) + 64)
        try:
            assert cu.cuMemcpyHtoD_v2(d_bad, as_bytes(bad), len(bad)) == 0
            assert lib.sbz_bshuf_encode_device(ctx, SBZ_CODEC_ZSTD, 2, blk, d_src, 1, fb, d_dst,
                                               8, d_offs, None, None) == SBZ_OK
            bsp = Chunk(0, len(bad))
            assert lib.sbz_bshuf_decode_device(ctx, SBZ_CODEC_ZSTD, ct.byref(g), d_bad,
                                               ct.byref(bsp), 1, d_out, 0, fb, d_err,
                                               None, None) == SBZ_OK
            rc = lib.sbz_ctx_wait(ctx)
            expect("A9 wait, encode and decode failed", rc, SBZ_ERR_LIMIT, "encode: ",
                   "dst_capacity", "; decode: ")
            # the next call reports its own message again
            rc = lib.sbz_bshuf_decode_device(ctx, SBZ_CODEC_ZSTD, None, d_dst, ct.byref(sp), 1,
                                             d_out, 0, fb, 0, None, None)
            expect("A1 after the double error", rc, SBZ_ERR_ARGS, "geom")
        finally:
            cu.cuMemFree_v2(d_bad)
    finally:
        for p in (d_src, d_dst, d_offs, d_out, d_err):
            cu.cuMemFree_v2(p)
        lib.sbz_ctx_destroy(ctx)

    # A2: an encoder allocation failure is SBZ_ERR_NOMEM (SLABITZ_FAIL_ALLOC=1: the
    # context's first device allocation, the encoder's first buffer, fails); the context
    # still encodes afterwards
    ctx = ctx_with_env(lib, {"SLABITZ_FAIL_ALLOC": "1"})
    d_src = d_alloc(cu, fb)
    d_dst = d_alloc(cu, cap)
    try:
        assert cu.cuMemcpyHtoD_v2(d_src, frame.tobytes(), fb) == 0
        rc = lib.sbz_bshuf_encode_device(ctx, SBZ_CODEC_ZSTD, 2, blk, d_src, 1, fb, d_dst, cap,
                                         0, None, None)
        expect("A2 encoder allocation failure", rc, SBZ_ERR_NOMEM, "SLABITZ_FAIL_ALLOC")
        rc = lib.sbz_bshuf_encode_device(ctx, SBZ_CODEC_ZSTD, 2, blk, d_src, 1, fb, d_dst, cap,
                                         0, None, None)
        assert rc == SBZ_OK and lib.sbz_ctx_wait(ctx) == SBZ_OK, lib.sbz_ctx_error(ctx)
        print("  ok  A2 the next encode on the context: rc 0")
        n_checks[0] += 1
    finally:
        cu.cuMemFree_v2(d_src)
        cu.cuMemFree_v2(d_dst)
        lib.sbz_ctx_destroy(ctx)
    assert n_checks[0] == 15, n_checks[0]
    print("error codes and messages ({} checks): PASS".format(n_checks[0]))


if __name__ == "__main__":
    raise SystemExit(main())
