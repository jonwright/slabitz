#!/usr/bin/env python3
"""Pure Python + numpy reference oracle for pac-zstd's transpose, parse, and LZ4 emitter.

Reproduces src/pac.c and src/pac_parse.inl from ../pac-zstd byte for byte.
"""
from __future__ import print_function, division

import argparse
import ctypes as ct
import math
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
from py23 import default_rng  # noqa: E402

PAC_LZ4 = 1
PAC_ZSTD = 2
PAC_MULT = 8
ZSTD_BLOCKSIZE_MAX = 131072
PAC_LZ4_BLOCK = 57344
PAC_ZSTD_BLOCK = 253952


def _unpackbits_le(mat):
    """np.unpackbits(mat, axis=1, bitorder='little') on numpy 1.16 (no bitorder)."""
    b = np.unpackbits(mat, axis=1).reshape(mat.shape[0], mat.shape[1], 8)
    return b[:, :, ::-1].reshape(mat.shape[0], mat.shape[1] * 8)


def _packbits_le(bits):
    """np.packbits(bits, axis=1, bitorder='little') on numpy 1.16 (no bitorder)."""
    pad = (-bits.shape[1]) % 8
    if pad:
        bits = np.concatenate([bits, np.zeros((bits.shape[0], pad), dtype=bits.dtype)],
                              axis=1)
    g = bits.reshape(bits.shape[0], -1, 8)
    return np.packbits(g[:, :, ::-1].reshape(bits.shape[0], -1), axis=1)


def pac_transpose_block(block_u8, elem_size, narrow=True):
    """Bit-transpose one full block (nb bytes, nb % (8*elem_size) == 0).

    Returns (transposed_u8, zero_from).
    """
    arr = np.asarray(block_u8, dtype=np.uint8)
    nb = arr.size
    n_elems = nb // elem_size
    assert nb == n_elems * elem_size and (n_elems % PAC_MULT) == 0

    keep = elem_size
    if narrow and elem_size > 1:
        dt = {2: "<u2", 4: "<u4", 8: "<u8"}[elem_size]
        v = int(np.bitwise_or.reduce(arr.view(dt)))
        keep = 8 if (v >> 32) else (4 if (v >> 16) else (2 if (v >> 8) else 1))

    mat = arr.reshape(n_elems, elem_size)[:, :keep]
    bits = _unpackbits_le(mat)  # (n_elems, 8*keep)
    packed = _packbits_le(bits.T).reshape(-1)
    if keep < elem_size:
        out = np.empty(nb, dtype=np.uint8)
        nz = n_elems * keep
        out[:nz] = packed
        out[nz:] = 0
        return out, nz
    return packed, nb


def pac_probe_plane(p_u8, prev_u8=None):
    """Exact port of pac.c:pac_probe_plane(). Returns (saving_pct, by_prev)."""
    p = np.asarray(p_u8, dtype=np.uint8)
    n = int(p.size)
    if n < 256:
        return 100.0, False
    nsamples = 64 if n < 512 else 128
    step = n // nsamples
    if step > 4 and (step & 1) == 0:
        step -= 1

    idx = np.arange(nsamples, dtype=np.int64) * step
    w = (
        p[idx].astype(np.uint32)
        | (p[idx + 1].astype(np.uint32) << 8)
        | (p[idx + 2].astype(np.uint32) << 16)
        | (p[idx + 3].astype(np.uint32) << 24)
    )
    ones = int(np.unpackbits(w.view(np.uint8)).sum())
    b0 = w & 0xFF
    run4 = int(np.sum(w == (b0 * 0x01010101)))

    nib = np.zeros(16, dtype=np.int64)
    for sh in range(0, 32, 4):
        nib += np.bincount((w >> sh) & 0xF, minlength=16)

    def _bin_ent(prob):
        if prob <= 1e-6 or prob >= 1.0 - 1e-6:
            return 0.0
        return (-prob * math.log2(prob)) - ((1.0 - prob) * math.log2(1.0 - prob))

    match_frac = run4 / float(nsamples)
    h_p1 = _bin_ent(ones / float(nsamples * 32))
    h_pxor = 1.0
    if prev_u8 is not None:
        pr = np.asarray(prev_u8, dtype=np.uint8)
        wp = (
            pr[idx].astype(np.uint32)
            | (pr[idx + 1].astype(np.uint32) << 8)
            | (pr[idx + 2].astype(np.uint32) << 16)
            | (pr[idx + 3].astype(np.uint32) << 24)
        )
        xor_ones = int(np.unpackbits((w ^ wp).view(np.uint8)).sum())
        h_pxor = _bin_ent(xor_ones / float(nsamples * 32))

    total_nib = nsamples * 8
    nz = nib[nib > 0].astype(np.float64)
    k_obs = int(nz.size)
    sum_clogc = float(np.sum(nz * np.log(nz)))
    h0 = (math.log(total_nib) - sum_clogc / total_nib) / math.log(2.0)
    if k_obs > 1:
        h0 += (k_obs - 1) / (2.0 * total_nib * math.log(2.0))
        if h0 > 4.0:
            h0 = 4.0
    h_nib = h0 / 4.0
    h_min = min(h_p1, h_nib)
    by_prev = False
    if h_pxor < h_min:
        h_min = h_pxor
        by_prev = True
    return 100.0 * (1.0 - (1.0 - match_frac) * h_min), by_prev


def pac_parse_stretch(s, from_, to, plane, lit_in):
    """Exact port of pac_parse.inl:parse() on uint8 array s[from_..to)."""
    i = 1 if from_ == 0 else from_
    lit_start = from_ - lit_in
    if i >= to:
        return [], to - lit_start

    eq1 = s[i:to] == s[i - 1 : to - 1]
    n_rem = to - i
    c1 = np.zeros(n_rem, dtype=bool)
    if n_rem >= 4:
        c1[:-3] = eq1[:-3] & eq1[1:-2] & eq1[2:-1] & eq1[3:]

    if plane > 0:
        eqp = s[i:to] == s[i - plane : to - plane]
        cp = np.zeros(n_rem, dtype=bool)
        if n_rem >= 4:
            cp[:-3] = eqp[:-3] & eqp[1:-2] & eqp[2:-1] & eqp[3:]
    else:
        eqp = None
        cp = None

    c = c1 | cp if cp is not None else c1
    seqs = []
    idx = 0
    while idx < n_rem:
        rem = c[idx:]
        if not rem.any():
            break
        j = int(np.argmax(rem))
        pos = i + idx + j

        if c1[idx + j]:
            tail1 = eq1[idx + j :]
            l1 = (to - pos) if tail1.all() else int(np.argmin(tail1))
        else:
            l1 = 0

        if cp is not None and cp[idx + j]:
            tailp = eqp[idx + j :]
            lp = (to - pos) if tailp.all() else int(np.argmin(tailp))
        else:
            lp = 0

        if l1 >= lp:
            offset = 1
            mlen = l1
        else:
            offset = plane
            mlen = lp

        seqs.append((pos - lit_start, mlen, offset))
        next_pos = pos + mlen
        lit_start = next_pos
        idx = next_pos - i

    return seqs, to - lit_start


def pac_build(s, n, plane, zero_from, codec, start_from=0):
    """Exact port of pac.c:pac_build().

    Returns (seqs, total_lits), where seqs is a list of (litLen, matchLen, offset).
    Delimiters have (litLen, 0, 0).
    """
    seqs = []
    block_seq_start = 0
    lit = 0
    zblock = 0
    total = 0
    alone = False
    piece = plane if plane < ZSTD_BLOCKSIZE_MAX else ZSTD_BLOCKSIZE_MAX
    use_plane = not (codec == PAC_LZ4 and plane > 65535)

    s_view = s[start_from:n]
    from_ = start_from
    while from_ < n:
        to = from_ + piece if from_ + piece < n else n
        lit0 = lit
        l = lit
        if from_ > zero_from and to - from_ >= 4:
            piece_seqs = [(lit, to - from_, 1)]
            l = 0
        else:
            dist = plane if (use_plane and from_ - start_from >= plane) else 0
            piece_seqs, l = pac_parse_stretch(
                s_view, from_ - start_from, to - start_from, dist, l
            )

        k = len(piece_seqs)
        lits = sum(sq[0] for sq in piece_seqs) + (l - lit0)
        dense = (to - from_ >= 1024) and (lits * 20 > to - from_)

        if zblock > 0 and (alone or dense or zblock + (to - from_) > ZSTD_BLOCKSIZE_MAX):
            seqs.append((lit0, 0, 0))
            if k > 0:
                ll0, ml0, off0 = piece_seqs[0]
                piece_seqs[0] = (ll0 - lit0, ml0, off0)
            else:
                l -= lit0
            block_seq_start = len(seqs)
            zblock = 0
        elif (
            len(seqs) > block_seq_start
            and k > 0
            and piece_seqs[0][0] == 0
            and piece_seqs[0][1] > 0
            and piece_seqs[0][2] == seqs[-1][2]
        ):
            prev_ll, prev_ml, prev_off = seqs[-1]
            seqs[-1] = (prev_ll, prev_ml + piece_seqs[0][1], prev_off)
            piece_seqs = piece_seqs[1:]

        seqs.extend(piece_seqs)
        lit = l
        zblock += to - from_
        alone = dense
        total += lits
        from_ += piece

    seqs.append((lit, 0, 0))
    return seqs, total


def _lz4_write_len(out, length):
    while length >= 255:
        out.append(255)
        length -= 255
    out.append(length)


def pac_emit_lz4(seqs, s_bytes, n):
    """Exact port of pac.c:pac_emit_lz4()."""
    out = bytearray()
    anchor = 0
    ip = 0
    for lit_len, match_len, offset in seqs:
        orig = match_len
        m = orig
        ip += lit_len
        if orig == 0:
            continue
        if ip + m + 5 > n:
            m = (n - 5 - ip) if (ip + 5 < n) else 0
        if m < 4 or ip + 12 > n:
            ip += orig
            continue
        lit = ip - anchor
        ml = m - 4
        out.append(((lit if lit < 15 else 15) << 4) | (ml if ml < 15 else 15))
        if lit >= 15:
            _lz4_write_len(out, lit - 15)
        out.extend(s_bytes[anchor : anchor + lit])
        out.append(offset & 255)
        out.append((offset >> 8) & 255)
        if ml >= 15:
            _lz4_write_len(out, ml - 15)
        anchor = ip + m
        ip += orig

    lit = n - anchor
    out.append((lit if lit < 15 else 15) << 4)
    if lit >= 15:
        _lz4_write_len(out, lit - 15)
    out.extend(s_bytes[anchor : anchor + lit])
    return bytes(bytearray(out))


def pac_compress_chunk_lz4(src_arr, elem_size, block_size, narrow=True):
    """Produce a complete filter-32008 bitshuffle-LZ4 chunk matching pac_compress_chunk(PAC_LZ4)."""
    src_u8 = np.ascontiguousarray(src_arr).view(np.uint8).reshape(-1)
    size = src_u8.size
    out = bytearray()
    out.extend(struct.pack(">Q", int(size)))
    out.extend(struct.pack(">I", int(block_size)))

    done = 0
    while done < size:
        b = min(size - done, block_size)
        left = b % (PAC_MULT * elem_size)
        nb = b - left
        if nb > 0:
            t_u8, zero_from = pac_transpose_block(src_u8[done : done + nb], elem_size, narrow=narrow)
            plane = nb // (8 * elem_size)
            seqs, _ = pac_build(t_u8, nb, plane, zero_from, PAC_LZ4, start_from=0)
            lz4_blk = pac_emit_lz4(seqs, t_u8.tobytes(), nb)
            out.extend(struct.pack(">I", len(lz4_blk)))
            out.extend(lz4_blk)
        if left > 0:
            out.extend(src_u8[done + nb : done + b].tobytes())
        done += b
    return bytes(bytearray(out))


def _load_pac(pac_path):
    if not pac_path or not os.path.isfile(pac_path):
        raise SystemExit("libpac.so not found at %s (set PAC_LIB)" % pac_path)
    pac = ct.CDLL(pac_path)
    vp, sz, ci = ct.c_void_p, ct.c_size_t, ct.c_int
    pac.pac_create.restype = vp
    pac.pac_create.argtypes = [ci]
    pac.pac_free.argtypes = [vp]
    pac.pac_set_narrow.argtypes = [vp, ci]
    pac.pac_bound.restype = sz
    pac.pac_bound.argtypes = [sz, sz, sz]
    pac.pac_compress_chunk.restype = sz
    pac.pac_compress_chunk.argtypes = [vp, vp, sz, vp, sz, sz, sz]
    return pac


def _pac_c_lz4(pac, enc, arr, block_size):
    e = arr.dtype.itemsize
    fb = arr.nbytes
    cap = pac.pac_bound(fb, e, block_size)
    buf = np.empty(cap, dtype=np.uint8)
    m = pac.pac_compress_chunk(enc, buf.ctypes.data, cap, arr.ctypes.data, fb, e, block_size)
    if m <= 0:
        raise RuntimeError("pac_compress_chunk failed: %d" % m)
    return buf[:m].tobytes()


def selftest(pac_path):
    pac = _load_pac(pac_path)
    enc = pac.pac_create(PAC_LZ4)
    assert enc

    cases = []

    # 12-case matrix if SLABITZ_EXAMPLES is available
    ex = os.environ.get("SLABITZ_EXAMPLES", "")
    needed = ["silicon_u16_zstd2_256k.h5", "ceo2_u32_zstd2_256k.h5", "thaumatin_9_1_000001.h5", "mask.h5"]
    if ex and all(os.path.isfile(os.path.join(ex, fn)) for fn in needed):
        import h5py
        import hdf5plugin  # noqa: F401

        with h5py.File(os.path.join(ex, "mask.h5"), "r") as f:
            mask4m = f["mask"][:].astype(bool)
        datasets = {}
        with h5py.File(os.path.join(ex, "silicon_u16_zstd2_256k.h5"), "r") as f:
            datasets["silicon"] = (f["entry_0000/ESRF-ID11/eiger/data"][0], mask4m)
        with h5py.File(os.path.join(ex, "ceo2_u32_zstd2_256k.h5"), "r") as f:
            datasets["ceo2"] = (f["entry_0000/ESRF-ID11/eiger/data"][0], mask4m)
        with h5py.File(os.path.join(ex, "thaumatin_9_1_000001.h5"), "r") as f:
            th = f["data"][0]
            datasets["thaumatin"] = (th, th == 65535)

        for name, (raw, m) in datasets.items():
            for dt in (np.uint16, np.uint32):
                for mode in ("mask0", "maskmax-1"):
                    a = raw.astype(dt, copy=True)
                    a[m] = 0 if mode == "mask0" else np.iinfo(dt).max
                    cases.append(("%s_%s_%s" % (name, np.dtype(dt).name, mode), a, PAC_LZ4_BLOCK))
    else:
        print("note: SLABITZ_EXAMPLES not set/complete; skipping 12-case matrix")

    # Random u8..u64 with tails, edge cases, and multiple block sizes
    rng = default_rng(20261129)
    for dt in (np.uint8, np.uint16, np.uint32, np.uint64):
        e = np.dtype(dt).itemsize
        for blk in (8192, PAC_LZ4_BLOCK, 253952):
            # Include a tail (< 8 elements)
            n_elems = (blk // e) + (blk // (2 * e)) + 5
            # Keep random sparse/patterned so both matches and literals appear
            hi = 200 if e == 1 else 500
            arr = rng.integers(0, hi, size=n_elems, dtype=dt)
            cases.append(("rand_%s_blk%d" % (np.dtype(dt).name, blk), arr, blk))
        # Small array with tail
        cases.append(("small_%s" % np.dtype(dt).name, rng.integers(0, 100, size=29, dtype=dt), 8192))

    cases.append(("allzero_u16", np.zeros(200003, dtype=np.uint16), PAC_LZ4_BLOCK))
    cases.append(("const_u32", np.full(100007, 0x12345678, dtype=np.uint32), PAC_LZ4_BLOCK))

    total_cases = 0
    total_bytes = 0
    for narrow in (False, True):
        pac.pac_set_narrow(enc, 1 if narrow else 0)
        for label, arr, blk in cases:
            ref = pac_compress_chunk_lz4(arr, arr.dtype.itemsize, blk, narrow=narrow)
            c_out = _pac_c_lz4(pac, enc, arr, blk)
            if ref != c_out:
                raise AssertionError(
                    "mismatch on %s (narrow=%s): ref len=%d, c len=%d"
                    % (label, narrow, len(ref), len(c_out))
                )
            total_cases += 1
            total_bytes += len(ref)

    pac.pac_free(enc)
    assert total_cases > 0 and total_bytes > 0
    print("pac_ref selftest PASS: %d cases, %d bytes compared" % (total_cases, total_bytes))


def main():
    ap = argparse.ArgumentParser(description="Reference oracle for pac-zstd")
    ap.add_argument("--selftest", action="store_true", help="Compare LZ4 output byte-for-byte against libpac.so")
    ap.add_argument(
        "--pac-lib",
        default=os.environ.get("PAC_LIB", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "pac-zstd", "build", "libpac.so")),
    )
    a = ap.parse_args()
    if a.selftest:
        selftest(a.pac_lib)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
