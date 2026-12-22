#!/usr/bin/env python3
"""Benchmark regression gate: the whole decode and encode matrix against a stored baseline.

  python3 bench/gate.py --list                 the cells
  python3 bench/gate.py                        measure, write bench/results/<gpu>-<commit>-<date>.json
  python3 bench/gate.py --compare              measure, compare with bench/baselines/<gpu>.json
  python3 bench/gate.py --compare --now F.json compare a saved result (no measuring)
  python3 bench/gate.py --write-baseline       measure, write bench/baselines/<gpu>.json
  python3 bench/gate.py --noise                measure twice, report the run-to-run ratios
  python3 bench/gate.py --burn 30              keep the GPU busy for 30 s (to test the guard)

Each cell is codec x data x dtype x mask x mode at 16 frames per call (see CELLS below and
docs/archive/dev/T03_bench_gate.md). The input of a cell is built once, outside the timed loop. Per
cell: wall time per call (median and IQR of REPS calls after WARMUP), device time per kernel
from one extra context with SLABITZ_PROFILE=1, and the decoded bytes compared with the CPU
decode (must be nonzero). Encode cells (enc-*, T19b) time sbz_bshuf_encode_device on raw frames
already on the device, decode their output with slabitz and compare it with the frames, and
record the compressed size, which --compare checks too (SIZE_LARGER). Time only on an idle GPU (gpu-run, or bench/slurm/gate.sbatch); the
idle guard refuses a busy GPU unless --force-busy, and the output is then not a baseline.

SLABITZ_GATE_SELFTEST=slow[:CELL] adds a sleep of 10% of the call time inside the timed
loop of one cell (default SELFTEST_CELL), to check that --compare catches it; for an encode
cell: slow:enc-zstd/ceo2_u32_maskmax-1/sync.
"""
from __future__ import print_function, division

import argparse
import ctypes as ct
import datetime
import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

# Before any CUDA call: with lazy module loading (the CUDA 12 default) the first launch of a
# kernel in a new context loads it, and the synced profile of a fresh context then shows
# ParseCompressedBlocks at about 450 us instead of 45 us, in some runs only. Eager loading
# moves that cost into context creation, outside every measurement.
os.environ.setdefault("CUDA_MODULE_LOADING", "EAGER")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import pac_matrix as pm  # noqa: E402
from py23 import perf_counter, makedirs, median  # noqa: E402
from h5compat import read_chunk  # noqa: E402
from sbzlib import lib_path, load, Span, Geom  # noqa: E402
from paths import examples as paths_examples, pac_lib as paths_pac_lib, synth as paths_synth  # noqa: E402

# SLABITZ_LIB=<checkout>/build/libslabitz_internal.so (libslabitz.so in commits before there
# were two) measures another commit's library and kernels
# with this harness (T04: commits from before the gate; the C API is unchanged since the root
# commit). The kernel dir then defaults to the library's directory, and the result's "commit"
# is that checkout's HEAD ("harness_commit" is this one). Not for baselines.
LIB = os.environ.get("SLABITZ_LIB") or lib_path()
LIB_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(LIB)))
KDIR = os.environ.get("SLABITZ_KERNEL_DIR", os.path.dirname(os.path.realpath(LIB)))

# ---- thresholds (docs/archive/dev/T03_bench_gate.md, "Compare") ----
WALL_SLOWER = 1.05        # wall median more than 5% slower ...
WALL_IQR_FACTOR = 3.0     # ... and the difference above 3x the larger IQR
KERNEL_SLOWER = 1.20      # a kernel more than 20% slower ... (the task said 10%: on one node
                          # and commit, DecompressSequencesMultiStream ran 195 us in one
                          # process and 219 us in another, +12%, steady within each process)
KERNEL_MIN_US = 20.0      # ... and more than 20 us per call slower (the noise run on the L40S
                          # showed 10-15% jitter on 20-30 us kernels: about 3 us, the
                          # resolution of the synced profile)
# profile rows recorded but not gated: they are not kernels. alloc/free happen on a context's
# first calls only (the profile contexts are fresh), sync is a host wait, and
# upload/download/fill32 are memory operations timed from the host (in the noise run they
# varied by up to 7x between identical runs)
KERNEL_NOT_GATED = ("alloc", "free", "sync", "total", "upload", "download", "fill32")
FASTER = 0.95             # improvements listed (refresh the baseline in the same PR)
# encode cells: the encoder is deterministic for a kernel ID, so its output size is gated
SIZE_LARGER = 1.001       # compressed bytes more than 0.1% above the baseline's: a failure
SIZE_SMALLER = 0.999      # ... more than 0.1% below: listed (refresh the baseline in the same PR)
# A run on another L40S node than the baseline's (any L40S may run the gate, 2026-11-28): nodes
# differ by 5-16% in many cells (frcrg-gpu5l40s-01 vs gpbm18-34), so the wall check uses the
# kernel limit instead of WALL_SLOWER, and "faster" is not reported
CROSS_NODE_WALL_SLOWER = 1.20
# Host memory (T19b): the hpc7 L40S nodes copy 21.8-22.1 GB/s on one thread, except
# gpu5l40s-04 at 16.5-16.7, where the cells whose host walk is most of the call ran x1.38. A run
# whose host copy is below this share of the baseline's is not comparable (as another CPU model)
HOST_COPY_SLOWER = 0.85
HOST_COPY_BYTES = 256 << 20
# A cell over a limit is measured again (--compare); it fails only if the re-run is also over
RERUN_SLOW = True
# ---- measurement ----
FRAMES = 16               # frames (chunks) per call
# zstd output per call is capped by the decoder (kzstdgpu_MaxRequestUncompressedByteSize,
# 30-bit block offsets): a zstd cell whose 16 frames exceed it (thaumatin u32, 16 x 72 MB) runs
# with as many whole frames as fit; the cell records its frame count
ZSTD_MAX_CALL_BYTES = 0x3FFFFFFF
IDLE_SETTLE_S = 3.0       # before the closing idle check: nvidia-smi utilisation lags
WARMUP = 2                # warmup repetitions at least ...
WARMUP_MAX = 10           # ... and more, up to this many, until two in a row agree within
WARMUP_STABLE = 0.03      # 3% (the largest cells, 1 GB per call, kept getting faster for
                          # 5-6 calls: lz4/thaumatin_u32_maskmax-1/sync 18.8 -> 8.5 ms)
REPS = 9
ASYNC_CALLS = 4           # one async/device repetition: this many calls, two contexts alternated
PROFILE_CTXS = 5          # fresh SLABITZ_PROFILE=1 contexts per cell; kernel us = median ...
PROFILE_CALLS = 2         # ... over the contexts of (total / calls) in each
# encode cells: a call encodes FRAMES frames, or as many whole frames as keep
# sbz_bshuf_encode_bound within this, so the decode that checks the output (one
# sbz_bshuf_decode_device call) stays under the zstd decoder's per-call limit too
ENC_MAX_CALL_BYTES = ZSTD_MAX_CALL_BYTES
DEV_SLACK = 64            # device input slack past the last chunk (include/slabitz.h)
# ---- idle guard ----
IDLE_MAX_UTIL = 5         # percent
IDLE_MAX_FOREIGN_MB = 1024
SELFTEST_CELL = "pac-zstd/silicon_u32_maskmax-1/sync"
SELFTEST_FRACTION = 0.10

# ---- block sizes (bytes) ----
PAC_ZSTD_BLOCK = 253952   # PAC_ZSTD_BLOCK (pac.h)
PAC_LZ4_BLOCK = 57344     # PAC_LZ4_BLOCK (pac.h)
STOCK_ZSTD_BLOCK = 262144  # 256 kB, as the ESRF zstd files
STOCK_LZ4_BLOCK = 0       # bitshuffle default (8 kB), as the detector writes

REAL_FILES = {
    "silicon": ("silicon_u16_zstd2_256k.h5", "entry_0000/ESRF-ID11/eiger/data"),
    "ceo2": ("ceo2_u32_zstd2_256k.h5", "entry_0000/ESRF-ID11/eiger/data"),
    "thaumatin": ("thaumatin_9_1_000001.h5", "data"),
}
MASK_FILE = "mask.h5"
CODECS = {  # name: (family, encoder)
    "pac-zstd": ("zstd", "pac"),
    "zstd3": ("zstd", "stock"),
    "zstd19": ("zstd", "stock"),
    "pac-lz4": ("lz4", "pac"),
    "lz4": ("lz4", "stock"),
}
MODES = {"zstd": ("sync", "async"), "lz4": ("sync", "async", "device")}
ENC_CODECS = {  # name: (SBZ_CODEC_*, block bytes: the defaults of Decoder.encode)
    "enc-lz4": (1, PAC_LZ4_BLOCK),
    "enc-zstd": (2, PAC_ZSTD_BLOCK),
}
ENC_MODES = ("sync", "async")
ENC_WORST = ("random_u16", "all_max_u16", "all_max_u32")  # raw.bin of $SLABITZ_SYNTH/worst
TWINS = [  # (twin dir, file), from $SLABITZ_SYNTH/twins
    ("silicon", "zstd2_256k.mask0.h5"), ("silicon", "zstd2_256k.maskmax.h5"),
    ("silicon", "lz4_8k.mask0.h5"), ("silicon", "lz4_8k.maskmax.h5"),
    ("ceo2", "zstd2_256k.mask0.h5"), ("ceo2", "zstd2_256k.maskmax.h5"),
    ("ceo2", "lz4_8k.mask0.h5"), ("ceo2", "lz4_8k.maskmax.h5"),
    ("thaumatin", "lz4_8k.h5"),
]
WORST = [  # (case dir, file), from $SLABITZ_SYNTH/worst; small inputs, repeated FRAMES times
    ("min_matches", "data.zst"), ("short_offsets_1_31", "data.zst"),
    ("random_u16", "data.zst"), ("random_u16", "zstd2_256k.h5"), ("random_u16", "lz4_8k.h5"),
    ("all_max_u16", "data.zst"), ("all_max_u16", "zstd2_256k.h5"), ("all_max_u16", "lz4_8k.h5"),
    ("all_max_u32", "data.zst"), ("all_max_u32", "zstd2_256k.h5"), ("all_max_u32", "lz4_8k.h5"),
]


# ------------------------------------------------------------------ the matrix

def real_groups():
    """(data, dtype, mask) groups of the real cells, in order."""
    for data in ("silicon", "ceo2", "thaumatin"):
        for dt in ("u16", "u32"):
            for mask in ("mask0", "maskmax-1"):
                yield data, dt, mask


def all_cells():
    """[(name, spec)] in run order. spec is a dict describing how to build and run the cell."""
    cells = []
    for data, dt, mask in real_groups():
        for codec, (fam, _) in CODECS.items():
            for mode in MODES[fam]:
                name = "%s/%s_%s_%s/%s" % (codec, data, dt, mask, mode)
                cells.append((name, dict(kind="real", codec=codec, fam=fam, data=data,
                                         dtype=dt, mask=mask, mode=mode)))
    for twin, fn in TWINS:
        fam = "lz4" if fn.startswith("lz4") else "zstd"
        name = "twin/%s_%s/sync" % (twin, fn[:-3])
        cells.append((name, dict(kind="h5", fam=fam, path=("twins", twin, fn), mode="sync")))
    for case, fn in WORST:
        if fn.endswith(".zst"):
            name = "worst/%s_zst/sync" % case
            cells.append((name, dict(kind="zst", fam="zst", path=("worst", case, fn),
                                     mode="sync")))
        else:
            fam = "lz4" if fn.startswith("lz4") else "zstd"
            name = "worst/%s_%s/sync" % (case, fn[:-3])
            cells.append((name, dict(kind="h5", fam=fam, path=("worst", case, fn), mode="sync")))
    # The encode cells come after every decode cell (T19b): run between the decode cells
    # they changed them (twin/silicon_zstd2_256k.mask0/sync ran 4.24 ms instead of 2.4 after
    # the thaumatin u32 encode cells, in every such run); here the decode cells run as they
    # did before encode cells existed. Their frames are read again, per group.
    for data, dt, mask in real_groups():
        for codec in sorted(ENC_CODECS):
            for mode in ENC_MODES:
                name = "%s/%s_%s_%s/%s" % (codec, data, dt, mask, mode)
                cells.append((name, dict(kind="real", codec=codec, fam="enc", data=data,
                                         dtype=dt, mask=mask, mode=mode)))
    for case in ENC_WORST:
        for codec in sorted(ENC_CODECS):
            name = "%s/worst_%s/sync" % (codec, case)
            cells.append((name, dict(kind="raw", codec=codec, fam="enc", dtype=case[-3:],
                                     path=("worst", case, "raw.bin"), mode="sync")))
    return cells


# ------------------------------------------------------------------ the library

def load_lib():
    return load()  # tests/sbzlib.py: the one place that declares the library's functions


class Cuda:
    """The few driver calls the gate needs (device input, device facts)."""

    def __init__(self):
        cu = ct.CDLL("libcuda.so.1")
        cu.cuInit(0)
        self.cu = cu
        self.dev = ct.c_int()
        assert cu.cuDeviceGet(ct.byref(self.dev), 0) == 0
        cu.cuMemAlloc_v2.argtypes = [ct.POINTER(ct.c_uint64), ct.c_size_t]
        cu.cuMemFree_v2.argtypes = [ct.c_uint64]
        cu.cuMemcpyHtoD_v2.argtypes = [ct.c_uint64, ct.c_void_p, ct.c_size_t]
        cu.cuMemcpyDtoH_v2.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_size_t]
        cu.cuStreamCreate.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint]
        cu.cuStreamDestroy_v2.argtypes = [ct.c_void_p]
        self.prim = None

    def _cur(self):
        if self.prim is not None:
            self.prim.make_current()

    def alloc(self, nbytes):
        self._cur()
        d = ct.c_uint64()
        rc = self.cu.cuMemAlloc_v2(ct.byref(d), max(int(nbytes), 4))
        if rc != 0:
            raise RuntimeError("cuMemAlloc_v2(%d) failed: CUresult %d" % (nbytes, rc))
        return d.value

    def free(self, ptr):
        if ptr:
            self._cur()
            self.cu.cuMemFree_v2(ptr)

    def htod(self, ptr, arr):
        self._cur()
        assert self.cu.cuMemcpyHtoD_v2(ptr, arr.ctypes.data, arr.nbytes) == 0
        assert self.cu.cuCtxSynchronize() == 0

    def dtoh(self, ptr, nbytes):
        self._cur()
        out = np.empty(int(nbytes), dtype=np.uint8)
        rc = self.cu.cuMemcpyDtoH_v2(out.ctypes.data, ptr, out.nbytes)
        if rc != 0:
            raise RuntimeError("cuMemcpyDtoH_v2 failed: CUresult %d" % rc)
        return out

    def stream(self):
        """A non-blocking stream in the primary context (the library's context)."""
        self._cur()
        st = ct.c_void_p()
        assert self.cu.cuStreamCreate(ct.byref(st), 1) == 0  # CU_STREAM_NON_BLOCKING
        return st.value

    def stream_destroy(self, st):
        self._cur()
        self.cu.cuStreamDestroy_v2(st)

    def facts(self):
        cu = self.cu
        name = ct.create_string_buffer(256)
        cu.cuDeviceGetName(name, 256, self.dev)
        drv = ct.c_int()
        cu.cuDriverGetVersion(ct.byref(drv))
        sms, major, minor = ct.c_int(), ct.c_int(), ct.c_int()
        cu.cuDeviceGetAttribute(ct.byref(sms), 16, self.dev)    # MULTIPROCESSOR_COUNT
        cu.cuDeviceGetAttribute(ct.byref(major), 75, self.dev)  # COMPUTE_CAPABILITY_MAJOR
        cu.cuDeviceGetAttribute(ct.byref(minor), 76, self.dev)
        bus = ct.create_string_buffer(64)
        cu.cuDeviceGetPCIBusId(bus, 64, self.dev)
        return dict(name=name.value.decode(), cuda_driver_api=drv.value, sm_count=sms.value,
                    sm="sm_%d%d" % (major.value, minor.value), pci_bus_id=bus.value.decode())


class Prim:
    """The primary context current on this thread while device memory is used."""

    def __init__(self, cuda):
        self.cuda = cuda
        self.ctx = ct.c_void_p()
        assert cuda.cu.cuDevicePrimaryCtxRetain(ct.byref(self.ctx), cuda.dev) == 0
        cuda.prim = self
        self.make_current()

    def make_current(self):
        # a destroyed sbz_dctx that retained the primary context sets the current context
        # to NULL, so make it current again before every driver call of the gate
        assert self.cuda.cu.cuCtxSetCurrent(self.ctx) == 0

    def release(self):
        self.cuda.cu.cuDevicePrimaryCtxRelease(self.cuda.dev)


def new_dctx(lib):
    err = ct.create_string_buffer(512)
    dc = lib.sbz_dctx_create_cuda(0, KDIR.encode(), err, len(err))
    if not dc:
        raise RuntimeError("sbz_dctx_create_cuda: %s" % err.value.decode())
    return dc


def read_out(lib, dc, name, nbytes):
    n = ct.c_size_t(0)
    assert lib.sbz_dctx_read_buffer(dc, name.encode(), None, ct.byref(n)) == 0
    if n.value < nbytes:
        raise RuntimeError("%s holds %d bytes, expected at least %d" % (name, n.value, nbytes))
    out = np.empty(n.value, dtype=np.uint8)
    assert lib.sbz_dctx_read_buffer(dc, name.encode(), out.ctypes.data, ct.byref(n)) == 0
    return out[:nbytes]


# ------------------------------------------------------------------ inputs

class Missing(Exception):
    pass


def cpu_frames_real(data, dt, mask, nframes):
    """The pixels of one real group: (nframes, ny, nx) of dtype dt, mask applied."""
    import h5py
    import hdf5plugin  # noqa: F401
    ex = paths_examples() or ""
    fn, dsname = REAL_FILES[data]
    need = [os.path.join(ex, fn)] + ([os.path.join(ex, MASK_FILE)] if data != "thaumatin" else [])
    for p in need:
        if not ex or not os.path.isfile(p):
            raise Missing("example file %s (SLABITZ_EXAMPLES=%s)" % (p, ex or "<unset>"))
    npt = {"u16": np.uint16, "u32": np.uint32}[dt]
    dmax = int(np.iinfo(npt).max)
    msk2d = None
    if data != "thaumatin":
        with h5py.File(need[1], "r") as f:
            msk2d = f["mask"][:].astype(bool)
    with h5py.File(need[0], "r") as f:
        ds = f[dsname]
        idx = np.linspace(0, ds.shape[0] - 1, nframes).round().astype(int)
        fr = np.empty((nframes,) + ds.shape[1:], dtype=npt)
        for j, i in enumerate(idx):  # frame by frame: the host memory is one output array
            raw = ds[int(i)]
            msk = raw == 65535 if data == "thaumatin" else msk2d
            if raw.dtype.itemsize > np.dtype(npt).itemsize:
                raw = np.minimum(raw, dmax)
            fr[j] = raw
            fr[j][msk] = 0 if mask == "mask0" else dmax - 1
    return fr


class Pac:
    def __init__(self):
        path = paths_pac_lib() or ""
        self.lib = pm.load_pac(path)
        if self.lib is None:
            raise Missing("libpac.so (PAC_LIB=%s)" % (path or "<unset>"))
        self.enc = {}

    def encoder(self, codec):
        if codec not in self.enc:
            self.enc[codec] = self.lib.pac_create({"lz4": 1, "zstd": 2}[codec])
        return self.enc[codec]


def encode_real(codec, frames, pac_holder):
    fam, who = CODECS[codec]
    out = []
    for fr in frames:
        if who == "pac":
            if pac_holder[0] is None:
                pac_holder[0] = Pac()
            pac = pac_holder[0]
            blk = PAC_ZSTD_BLOCK if fam == "zstd" else PAC_LZ4_BLOCK
            out.append(pm.encode_pac_zstd(pac.lib, pac.encoder(fam), fr, blk))
        elif fam == "zstd":
            out.append(pm.encode_stock(fr, STOCK_ZSTD_BLOCK, "zstd", int(codec[4:])))
        else:
            out.append(pm.encode_stock(fr, STOCK_LZ4_BLOCK, "lz4", 0))
    return out


def synth_path(parts):
    s = paths_synth() or ""
    p = os.path.join(s, *parts)
    if not s or not os.path.isfile(p):
        raise Missing("synthetic file %s (SLABITZ_SYNTH=%s)" % (p, s or "<unset>"))
    return p


def h5_input(parts, nframes):
    """Raw chunks of a synthetic .h5 (first chunk dataset), repeated up to nframes chunks,
    and the expected decoded bytes."""
    import h5py
    import hdf5plugin  # noqa: F401
    path = synth_path(parts)
    with h5py.File(path, "r") as f:
        ds = f["data"]
        plist = ds.id.get_create_plist()
        if plist.get_nfilters() < 1 or plist.get_filter(0)[0] != 32008:
            raise RuntimeError("%s: data is not a bitshuffle dataset" % path)
        nch = ds.shape[0] // ds.chunks[0]
        chunks, want = [], []
        for i in range(nframes):
            k = i % nch
            off = (k * ds.chunks[0],) + (0,) * (ds.ndim - 1)
            chunks.append(read_chunk(ds.id, off))
            want.append(np.ascontiguousarray(ds[k * ds.chunks[0]:(k + 1) * ds.chunks[0]]))
        return chunks, ds.dtype.itemsize, want


class Input:
    """One built input: the bytes as the call takes them, and the expected output."""

    def __init__(self, fam, chunks, elem, want):
        self.fam = fam
        self.elem = elem
        self.chunks = chunks
        self.src = np.frombuffer(b"".join(chunks), dtype=np.uint8)
        offs = np.cumsum([0] + [len(c) for c in chunks])
        self.spans = (Span * len(chunks))(*[Span(int(offs[i]), len(c))
                                            for i, c in enumerate(chunks)])
        if isinstance(want, np.ndarray):  # (frames, ...) array: a view, no copy
            self.want = np.ascontiguousarray(want).reshape(-1).view(np.uint8)
        elif all(w is want[0] for w in want):  # one input repeated
            one = np.ascontiguousarray(want[0]).reshape(-1).view(np.uint8)
            self.want = np.tile(one, len(want))
        else:
            self.want = np.concatenate([np.ascontiguousarray(w).reshape(-1).view(np.uint8)
                                        for w in want])
        self.outbuf = "UnCompressedFramesData" if fam == "zst" else "BshufOutput"

    def record(self, r):
        r["frames"] = len(self.chunks)
        r["input_bytes"] = int(len(self.src))
        r["output_bytes"] = int(len(self.want))
        r["raw_bytes"] = int(len(self.want))


def zst_input(parts, nframes):
    path = synth_path(parts)
    raw = open(os.path.join(os.path.dirname(path), "raw.bin"), "rb").read()
    frame = open(path, "rb").read()
    return Input("zst", [frame] * nframes, 1, [np.frombuffer(raw, np.uint8)] * nframes)


# ------------------------------------------------------------------ running one cell

def time_reps(rep, selftest, verify):
    """The timing of one cell: warmup until two repetitions agree, verify(res) once on the
    warm output (it records compared_bytes), then REPS timed repetitions. rep() does one
    repetition and returns the number of calls it made; times are per call."""
    res = dict(status="ok")
    prev, warm = None, 0
    while warm < WARMUP_MAX:
        t = perf_counter()
        k = rep()
        cur = (perf_counter() - t) / k
        warm += 1
        if warm >= WARMUP and prev and abs(cur - prev) <= WARMUP_STABLE * prev:
            break
        prev = cur
    res["warmup"] = warm
    verify(res)
    extra = 0.0
    if selftest:
        t = perf_counter()
        k = rep()
        extra = SELFTEST_FRACTION * (perf_counter() - t) / k
        res["selftest_sleep_s"] = extra
    ts = []
    for _ in range(REPS):
        t = perf_counter()
        k = rep()
        if extra:
            time.sleep(extra * k)  # inside the timed interval (selftest only)
        ts.append((perf_counter() - t) / k)
    q1, med, q3 = np.percentile(ts, [25, 50, 75])
    res.update(wall_ms=1e3 * med, iqr_ms=1e3 * (q3 - q1), reps=REPS,
               wall_all_ms=[round(1e3 * x, 4) for x in ts])
    return res


class Runner:
    def __init__(self, lib, cuda, frames):
        self.lib, self.cuda, self.frames = lib, cuda, frames
        self.sync_dc = None
        self.async_dc = None

    def close(self):
        for dc in [self.sync_dc] + list(self.async_dc or []):
            if dc:
                self.lib.sbz_dctx_destroy(dc)
        self.sync_dc = self.async_dc = None

    def fns(self, inp):
        lib = self.lib
        if inp.fam == "zst":
            return lib.sbz_dctx_decompress, None
        if inp.fam == "lz4":
            return lib.sbz_dctx_bslz4_decompress, lib.sbz_dctx_bslz4_decompress_async
        return lib.sbz_dctx_bshuf_decompress, lib.sbz_dctx_bshuf_decompress_async

    def check(self, dc, rc):
        if rc != 0:
            raise RuntimeError("decode rc=%d: %s" % (rc, self.lib.sbz_dctx_error(dc).decode()))

    def make_call(self, inp, mode, dcs, dev_src=None):
        """A function doing one repetition; returns the calls it made."""
        lib = self.lib
        sync_fn, async_fn = self.fns(inp)
        src = inp.src.ctypes.data
        n, nch = len(inp.src), len(inp.chunks)
        if mode == "sync":
            dc = dcs[0]
            if inp.fam == "zst":
                return lambda: (self.check(dc, sync_fn(dc, src, n)), 1)[1]
            return lambda: (self.check(dc, sync_fn(dc, src, n, inp.spans, nch, inp.elem)), 1)[1]
        if mode == "device":
            g = Geom(inp.elem, len(inp.want) // nch,
                     struct.unpack(">I", inp.chunks[0][8:12])[0])

            def go(dc):
                return lib.sbz_dctx_bslz4_decompress_device(dc, dev_src, n, inp.spans, nch,
                                                            ct.byref(g))
        else:
            def go(dc):
                return async_fn(dc, src, n, inp.spans, nch, inp.elem)

        def rep():
            # ASYNC_CALLS calls alternated over two contexts: the call to one context is
            # queued before the other is waited for, as a pipelining caller does.
            for i in range(ASYNC_CALLS):
                dc = dcs[i % 2]
                if i >= 2:
                    self.check(dc, lib.sbz_dctx_wait(dc))
                self.check(dc, go(dc))
            for i in range(ASYNC_CALLS, ASYNC_CALLS + 2):
                dc = dcs[i % 2]
                self.check(dc, lib.sbz_dctx_wait(dc))
            return ASYNC_CALLS
        return rep

    def compare(self, inp, dcs):
        compared = 0
        for dc in dcs:
            got = read_out(self.lib, dc, inp.outbuf, len(inp.want))
            if not np.array_equal(got, inp.want):
                bad = int(np.argmax(got != inp.want))
                raise RuntimeError("decoded bytes differ from the CPU decode at byte %d" % bad)
            compared += len(inp.want)
        return compared

    def contexts(self, mode):
        if mode == "sync":
            if not self.sync_dc:
                self.sync_dc = new_dctx(self.lib)
            return [self.sync_dc]
        if not self.async_dc:
            self.async_dc = [new_dctx(self.lib), new_dctx(self.lib)]
        return self.async_dc

    def run(self, name, inp, mode, selftest):
        dev_src = None
        if mode == "device":
            d = ct.c_uint64()
            self.cuda.prim.make_current()
            assert self.cuda.cu.cuMemAlloc_v2(ct.byref(d), len(inp.src)) == 0
            assert self.cuda.cu.cuMemcpyHtoD_v2(d.value, inp.src.ctypes.data, len(inp.src)) == 0
            assert self.cuda.cu.cuCtxSynchronize() == 0
            dev_src = d.value
        try:
            dcs = self.contexts(mode)
            rep = self.make_call(inp, mode, dcs, dev_src)

            def verify(res):
                # compared bytes: the output of the warm contexts, against the CPU decode
                res["compared_bytes"] = self.compare(inp, dcs if mode != "sync" else dcs[:1])
            res = time_reps(rep, selftest, verify)
            res["kernels_us"] = self.profile(inp, mode, dev_src)
        finally:
            if dev_src is not None:
                self.cuda.prim.make_current()
                self.cuda.cu.cuMemFree_v2(dev_src)
        return res

    def profile(self, inp, mode, dev_src):
        """Device time per kernel and op, us per call: the median over PROFILE_CTXS fresh
        contexts with SLABITZ_PROFILE=1 (it syncs after every op, so it is kept apart from
        the wall time) of each context's mean over PROFILE_CALLS calls."""
        runs = [self.profile_one(inp, mode, dev_src) for _ in range(PROFILE_CTXS)]
        keys = sorted(set().union(*runs))
        return {k: round(float(np.median([r.get(k, 0.0) for r in runs])), 2) for k in keys}

    def profile_one(self, inp, mode, dev_src):
        """One profiled context. Its table is printed to stderr when it is destroyed: fd 2
        is redirected to read it."""
        os.environ["SLABITZ_PROFILE"] = "1"
        try:
            dc = new_dctx(self.lib)
        finally:
            del os.environ["SLABITZ_PROFILE"]
        sync_fn, async_fn = self.fns(inp)
        src, n, nch = inp.src.ctypes.data, len(inp.src), len(inp.chunks)
        try:
            for _ in range(PROFILE_CALLS):
                if inp.fam == "zst":
                    self.check(dc, sync_fn(dc, src, n))
                elif mode == "device":
                    g = Geom(inp.elem, len(inp.want) // nch,
                             struct.unpack(">I", inp.chunks[0][8:12])[0])
                    self.check(dc, self.lib.sbz_dctx_bslz4_decompress_device(
                        dc, dev_src, n, inp.spans, nch, ct.byref(g)))
                    self.check(dc, self.lib.sbz_dctx_wait(dc))
                elif mode == "async":
                    self.check(dc, async_fn(dc, src, n, inp.spans, nch, inp.elem))
                    self.check(dc, self.lib.sbz_dctx_wait(dc))
                else:
                    self.check(dc, sync_fn(dc, src, n, inp.spans, nch, inp.elem))
        finally:
            text = capture_stderr(lambda: self.lib.sbz_dctx_destroy(dc))
        return parse_profile(text, PROFILE_CALLS)


def capture_stderr(fn):
    sys.stderr.flush()
    with tempfile.TemporaryFile(mode="w+b") as tf:
        saved = os.dup(2)
        os.dup2(tf.fileno(), 2)
        try:
            fn()
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        tf.seek(0)
        return tf.read().decode(errors="replace")


PROF_LINE = re.compile(r"^\s+(\S+)\s+([0-9.]+)\s+(\d+)\s+([0-9.]+)\s*$")


def parse_profile(text, calls):
    if "slabitz profile" not in text:
        raise RuntimeError("no SLABITZ_PROFILE table on stderr:\n%s" % text)
    out = {}
    for line in text.splitlines():
        m = PROF_LINE.match(line)
        if m:
            out[m.group(1)] = round(1e3 * float(m.group(2)) / calls, 2)
    return out


# ------------------------------------------------------------------ encode cells

class DevFrames(object):
    """Raw frames (n, ...) uploaded once to the device, outside every timing."""

    def __init__(self, cuda, frames):
        self.cuda = cuda
        self.frames = np.ascontiguousarray(frames)
        self.ptr = cuda.alloc(self.frames.nbytes)
        cuda.htod(self.ptr, self.frames)

    def free(self):
        self.cuda.free(self.ptr)
        self.ptr = 0


class EncInput(object):
    """One encode cell's input: the first n frames of a DevFrames, n = FRAMES or as many as
    keep the call's output bound within ENC_MAX_CALL_BYTES."""
    fam = "enc"

    def __init__(self, lib, codec, dev):
        self.codec_id, self.block = ENC_CODECS[codec]
        fr = dev.frames
        self.elem = fr.dtype.itemsize
        self.frame_bytes = fr[0].nbytes
        n = len(fr)
        while n > 1 and lib.sbz_bshuf_encode_bound(self.elem, self.block, n,
                                                   self.frame_bytes) > ENC_MAX_CALL_BYTES:
            n -= 1
        self.n = n
        self.bound = lib.sbz_bshuf_encode_bound(self.elem, self.block, n, self.frame_bytes)
        if not self.bound or self.bound > ENC_MAX_CALL_BYTES:
            raise RuntimeError("encode bound %d for one frame of %d bytes" % (
                self.bound, self.frame_bytes))
        self.dev_src = dev.ptr
        self.raw_bytes = n * self.frame_bytes
        self.want = fr[:n].reshape(-1).view(np.uint8)  # a view of the uploaded frames

    def record(self, r):
        r["frames"] = self.n
        r["input_bytes"] = int(self.raw_bytes)
        r["raw_bytes"] = int(self.raw_bytes)


def raw_frames(parts, dtype, nframes):
    """A raw synthetic frame (raw.bin) repeated nframes times."""
    path = synth_path(parts)
    one = np.fromfile(path, dtype={"u16": np.uint16, "u32": np.uint32}[dtype])
    return np.tile(one, (nframes, 1))


class EncBuf(object):
    """One context's output: dst (the call's bound, plus slack for the checking decode) and
    the chunk offsets."""

    def __init__(self, cuda, inp):
        self.cuda = cuda
        self.cap = inp.bound
        self.dst = cuda.alloc(inp.bound + DEV_SLACK)
        self.offs = cuda.alloc(8 * (inp.n + 1))

    def free(self):
        self.cuda.free(self.dst)
        self.cuda.free(self.offs)


class EncRunner(object):
    """Encode cells through the public entry point, sbz_bshuf_encode_device, with one
    stream of the gate's per context (sync: one context; async: two, alternated as the
    decode async cells do). A call is the encode and its sbz_ctx_wait."""

    def __init__(self, lib, cuda):
        self.lib, self.cuda = lib, cuda
        self.ctxs = {}  # mode -> [(sbz_ctx, stream)]

    def close(self):
        for pairs in self.ctxs.values():
            for ctx, st in pairs:
                self.lib.sbz_ctx_destroy(ctx)
                self.cuda.stream_destroy(st)
        self.ctxs = {}

    def new_ctx(self):
        err = ct.create_string_buffer(512)
        ctx = self.lib.sbz_ctx_create(0, KDIR.encode(), err, len(err))
        if not ctx:
            raise RuntimeError("sbz_ctx_create: %s" % err.value.decode())
        return ctx

    def contexts(self, mode):
        if mode not in self.ctxs:
            self.ctxs[mode] = [(self.new_ctx(), self.cuda.stream())
                               for _ in range(1 if mode == "sync" else 2)]
        return self.ctxs[mode]

    def check(self, ctx, rc, what="encode"):
        if rc != 0:
            raise RuntimeError("%s rc=%d: %s" % (what, rc,
                                                 self.lib.sbz_ctx_error(ctx).decode()))

    def encode(self, inp, ctx, st, buf):
        return self.lib.sbz_bshuf_encode_device(
            ctx, inp.codec_id, inp.elem, inp.block, inp.dev_src, inp.n, inp.frame_bytes,
            buf.dst, buf.cap, buf.offs, st, None)

    def make_call(self, inp, mode, pairs, bufs):
        lib = self.lib
        if mode == "sync":
            (ctx, st), buf = pairs[0], bufs[0]

            def one():
                self.check(ctx, self.encode(inp, ctx, st, buf))
                self.check(ctx, lib.sbz_ctx_wait(ctx), "wait")
                return 1
            return one

        def rep():
            # as Runner.make_call: the call to one context is queued before the other
            # context's previous call is waited for
            for i in range(ASYNC_CALLS):
                ctx, st = pairs[i % 2]
                if i >= 2:
                    self.check(ctx, lib.sbz_ctx_wait(ctx), "wait")
                self.check(ctx, self.encode(inp, ctx, st, bufs[i % 2]))
            for i in range(ASYNC_CALLS, ASYNC_CALLS + 2):
                ctx = pairs[i % 2][0]
                self.check(ctx, lib.sbz_ctx_wait(ctx), "wait")
            return ASYNC_CALLS
        return rep

    def verify(self, inp, pairs, bufs, res):
        """Each context's last output: its chunk offsets, decoded by slabitz
        (sbz_bshuf_decode_device, same context and stream) and compared with the frames.
        Records compared_bytes and compressed_bytes (equal in every context)."""
        cuda, lib = self.cuda, self.lib
        compared, sizes = 0, []
        out = cuda.alloc(inp.raw_bytes)
        err = cuda.alloc(4 * inp.n)
        try:
            for (ctx, st), buf in zip(pairs, bufs):
                offs = cuda.dtoh(buf.offs, 8 * (inp.n + 1)).view(np.uint64).astype(np.int64)
                lens = np.diff(offs)
                if offs[0] != 0 or (lens <= 0).any() or offs[-1] > buf.cap:
                    raise RuntimeError("chunk offsets %s (capacity %d)" % (
                        offs.tolist(), buf.cap))
                sizes.append(int(offs[-1]))
                spans = (Span * inp.n)(*[Span(int(offs[i]), int(lens[i]))
                                         for i in range(inp.n)])
                g = Geom(inp.elem, inp.frame_bytes, inp.block)
                self.check(ctx, lib.sbz_bshuf_decode_device(
                    ctx, inp.codec_id, ct.byref(g), buf.dst, spans, inp.n, out, 0,
                    inp.raw_bytes, err, st, None), "decode")
                self.check(ctx, lib.sbz_ctx_wait(ctx), "decode wait")
                codes = cuda.dtoh(err, 4 * inp.n).view(np.int32)
                if codes.any():
                    raise RuntimeError("decode of the encoded chunks: dev_err %s" %
                                       codes.tolist())
                got = cuda.dtoh(out, inp.raw_bytes)
                if not np.array_equal(got, inp.want):
                    bad = int(np.argmax(got != inp.want))
                    raise RuntimeError("encoded then decoded bytes differ from the frames at "
                                       "byte %d" % bad)
                compared += inp.raw_bytes
        finally:
            cuda.free(out)
            cuda.free(err)
        if len(set(sizes)) != 1:
            raise RuntimeError("the contexts' outputs differ in size: %s" % sizes)
        res["compared_bytes"] = compared
        res["compressed_bytes"] = sizes[0]

    def run(self, name, inp, mode, selftest):
        pairs = self.contexts(mode)
        bufs = []
        try:
            for _ in pairs:
                bufs.append(EncBuf(self.cuda, inp))
            rep = self.make_call(inp, mode, pairs, bufs)
            res = time_reps(rep, selftest, lambda r: self.verify(inp, pairs, bufs, r))
            res["kernels_us"] = self.profile(inp, bufs[0])
        finally:
            for b in bufs:
                b.free()
        return res

    def profile(self, inp, buf):
        """As Runner.profile: the median over PROFILE_CTXS fresh SLABITZ_PROFILE=1 contexts
        (each with a stream of its own) of the mean over PROFILE_CALLS encodes."""
        runs = []
        for _ in range(PROFILE_CTXS):
            os.environ["SLABITZ_PROFILE"] = "1"
            try:
                ctx = self.new_ctx()
            finally:
                del os.environ["SLABITZ_PROFILE"]
            st = self.cuda.stream()
            try:
                for _ in range(PROFILE_CALLS):
                    self.check(ctx, self.encode(inp, ctx, st, buf))
                    self.check(ctx, self.lib.sbz_ctx_wait(ctx), "wait")
            finally:
                text = capture_stderr(lambda: self.lib.sbz_ctx_destroy(ctx))
                self.cuda.stream_destroy(st)
            runs.append(parse_profile(text, PROFILE_CALLS))
        keys = sorted(set().union(*runs))
        return {k: round(float(np.median([r.get(k, 0.0) for r in runs])), 2) for k in keys}


# ------------------------------------------------------------------ GPU state

def git(*args, **kw):
    root = kw.pop("root", ROOT)
    if kw:
        raise TypeError("git() got unexpected keyword arguments: %s" % ", ".join(sorted(kw)))
    try:
        return subprocess.check_output(["git", "-C", root] + list(args),
                                       stderr=open(os.devnull, "wb")).decode().strip()
    except Exception:
        return ""


def norm_bus(b):
    dom, rest = b.lower().split(":", 1)
    return "%04x:%s" % (int(dom, 16) & 0xffff, rest)


def gpu_state(bus_id):
    """(utilisation %, memory used MB, [(pid, MB)] of compute apps) of our GPU, sampled 3 times
    over about 1 s (maxima)."""
    util, mem, apps = 0, 0, {}
    for i in range(3):
        if i:
            time.sleep(0.5)
        q = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=pci.bus_id,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"]).decode()
        for line in q.strip().splitlines():
            b, u, m = [x.strip() for x in line.split(",")]
            if norm_bus(b) == norm_bus(bus_id):
                util, mem = max(util, int(u)), max(mem, int(m))
        q = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,used_memory",
             "--format=csv,noheader,nounits"]).decode()
        for line in q.strip().splitlines():
            if not line.strip():
                continue
            b, pid, m = [x.strip() for x in line.split(",")]
            if norm_bus(b) == norm_bus(bus_id) and int(pid) != os.getpid():
                apps[int(pid)] = max(apps.get(int(pid), 0), int(m) if m.isdigit() else 0)
    return util, mem, sorted(apps.items())


def idle_problems(bus_id):
    util, mem, apps = gpu_state(bus_id)
    why = []
    if util > IDLE_MAX_UTIL:
        why.append("utilisation %d%% > %d%%" % (util, IDLE_MAX_UTIL))
    for pid, mb in apps:
        if mb > IDLE_MAX_FOREIGN_MB:
            why.append("process %d holds %d MB > %d MB" % (pid, mb, IDLE_MAX_FOREIGN_MB))
    return dict(util=util, mem_mb=mem, apps=apps), why


def gpu_slug(name):
    s = name.lower()
    for w in ("nvidia", "geforce", "tesla"):
        s = s.replace(w, " ")
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def kernels_id():
    try:
        return open(os.path.join(KDIR, "sbz_kernels.id")).read().strip()
    except OSError:
        return ""


def results_dir():
    r = os.environ.get("SLABITZ_GATE_RESULTS")
    if not r and os.environ.get("SLABITZ_DEV_ROOT"):
        r = os.path.join(os.environ["SLABITZ_DEV_ROOT"], "results")
    return r or os.path.join(HERE, "results")


# ------------------------------------------------------------------ the whole matrix

def run_matrix(args, cuda, only, passes=1):
    """Measure the selected cells `passes` times (inputs built once). Returns a list of
    {cell: result} dicts, one per pass."""
    lib = load_lib()
    sel = [(n, s) for n, s in all_cells() if not only or any(o in n for o in only)]
    st = os.environ.get("SLABITZ_GATE_SELFTEST", "")
    st_cell = None
    if st:
        kind, _, c = st.partition(":")
        if kind != "slow":
            raise SystemExit("SLABITZ_GATE_SELFTEST=%s: only 'slow[:CELL]' exists" % st)
        st_cell = c or SELFTEST_CELL
        print("SELFTEST: 10%% sleep inside the timed loop of %s" % st_cell)
        sys.stdout.flush()
    out = [dict() for _ in range(passes)]
    prim = Prim(cuda)
    runner = Runner(lib, cuda, args.frames)
    enc_runner = EncRunner(lib, cuda)
    pac_holder = [None]
    try:
        groups, order = {}, []  # in run order (a dict does not keep it on Python 2.7)
        for name, spec in sel:  # build inputs grouped, so each real group is read once
            key = ((spec["fam"] == "enc", spec["data"], spec["dtype"], spec["mask"])
                   if spec["kind"] == "real" else name)
            if key not in groups:
                order.append(key)
            groups.setdefault(key, []).append((name, spec))
        for key in order:
            members = groups[key]
            frames, inputs, dev = None, {}, []
            if members[0][1]["fam"] == "enc":
                runner.close()  # the encode cells run alone: no decode context beside them
            for name, spec in members:
                try:
                    if spec["kind"] == "raw":
                        dev.append(DevFrames(cuda, raw_frames(spec["path"], spec["dtype"],
                                                              args.frames)))
                        inp = EncInput(lib, spec["codec"], dev[-1])
                    elif spec["kind"] == "real":
                        if frames is None:
                            t = perf_counter()
                            frames = cpu_frames_real(spec["data"], spec["dtype"], spec["mask"],
                                                     args.frames)
                            print("# %s_%s_%s: %d frames read in %.1f s" % (
                                spec["data"], spec["dtype"], spec["mask"], len(frames),
                                perf_counter() - t))
                            sys.stdout.flush()
                        if spec["fam"] == "enc" and spec["codec"] not in inputs:
                            if not dev:  # one upload of the group's frames, for both codecs
                                dev.append(DevFrames(cuda, frames))
                            inputs[spec["codec"]] = EncInput(lib, spec["codec"], dev[0])
                        if spec["codec"] not in inputs:
                            t = perf_counter()
                            fit = frames
                            if spec["fam"] == "zstd" and frames.nbytes > ZSTD_MAX_CALL_BYTES:
                                fit = frames[:ZSTD_MAX_CALL_BYTES // frames[0].nbytes]
                            chunks = encode_real(spec["codec"], fit, pac_holder)
                            inputs[spec["codec"]] = Input(spec["fam"], chunks,
                                                          frames.dtype.itemsize, fit)
                            print("#   %s encoded in %.1f s" % (spec["codec"],
                                                               perf_counter() - t))
                            sys.stdout.flush()
                        inp = inputs[spec["codec"]]
                    elif spec["kind"] == "h5":
                        inp = Input(spec["fam"], *h5_input(spec["path"], args.frames))
                    else:
                        inp = zst_input(spec["path"], args.frames)
                except Missing as e:
                    for p in range(passes):
                        out[p][name] = dict(status="missing", why=str(e))
                    print("%-48s missing: %s" % (name, e))
                    sys.stdout.flush()
                    continue
                run = enc_runner if spec["fam"] == "enc" else runner
                for p in range(passes):
                    try:
                        r = run.run(name, inp, spec["mode"], selftest=(name == st_cell))
                    except Exception as e:  # a failing cell is recorded, the matrix goes on
                        run.close()
                        r = dict(status="fail", why="%s: %s" % (type(e).__name__, e))
                        if os.environ.get("SLABITZ_GATE_DEBUG"):
                            import traceback
                            traceback.print_exc()
                    inp.record(r)
                    out[p][name] = r
                    if r["status"] == "ok":
                        size = r.get("compressed_bytes")
                        print("%-48s %9.3f ms  iqr %7.3f  %8.2f GB/s  compared %d%s" % (
                            name, r["wall_ms"], r["iqr_ms"],
                            r["raw_bytes"] / r["wall_ms"] / 1e6, r["compared_bytes"],
                            ("" if size is None else "  size %d (x%.2f)" % (
                                size, r["raw_bytes"] / float(size)))
                            + ("" if r["frames"] == args.frames else "  (%d frames)" % r["frames"])
                            + ("" if passes == 1 else "  (pass %d)" % (p + 1))))
                        sys.stdout.flush()
                    else:
                        print("%-48s FAIL: %s" % (name, r["why"]))
                        sys.stdout.flush()
            enc_runner.close()  # an encode group's contexts end with it (buffers up to 1 GB)
            for d in dev:
                d.free()
            del frames, inputs, dev
    finally:
        runner.close()
        enc_runner.close()
        if pac_holder[0] is not None:
            for enc in pac_holder[0].enc.values():
                pac_holder[0].lib.pac_free(enc)
        prim.release()
    return out


def header(cuda, args):
    f = cuda.facts()
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=pci.bus_id,driver_version", "--format=csv,noheader"]
        ).decode()
        drv = [x.split(",")[1].strip() for x in smi.strip().splitlines()
               if norm_bus(x.split(",")[0].strip()) == norm_bus(f["pci_bus_id"])][0]
    except Exception:
        drv = ""
    f["driver"] = drv
    return dict(
        gpu=f, gpu_slug=gpu_slug(f["name"]),
        commit=git("rev-parse", "HEAD", root=LIB_ROOT),
        commit_dirty=bool(git("status", "--porcelain", "--untracked-files=no", root=LIB_ROOT)),
        harness_commit=git("rev-parse", "HEAD"), lib=os.path.realpath(LIB),
        kernels_id=kernels_id(), kernel_dir=os.path.realpath(KDIR),
        host=socket.gethostname(), cpu=cpu_model(), host_copy_gbs=host_copy_gbs(),
        slurm_node=os.environ.get("SLURMD_NODENAME", ""),
        slurm_job=os.environ.get("SLURM_JOB_ID", ""),
        date=datetime.datetime.now().replace(microsecond=0).isoformat(),
        frames_per_call=args.frames, warmup=WARMUP, warmup_max=WARMUP_MAX, reps=REPS, async_calls=ASYNC_CALLS,
        profile_calls=PROFILE_CALLS, profile_contexts=PROFILE_CTXS, pac=pac_version(),
        selftest=os.environ.get("SLABITZ_GATE_SELFTEST", ""),
        cuda_module_loading=os.environ.get("CUDA_MODULE_LOADING", ""),
    )


def cpu_model():
    """The host CPU's model name (/proc/cpuinfo; "" elsewhere)."""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (IOError, OSError):
        pass
    return ""


def host_copy_gbs():
    """One thread's host memcpy bandwidth in GB/s: median of 7 copies of 256 MB (the CPU side
    of the host walk and of a pageable upload; T19b)."""
    a = np.ones(HOST_COPY_BYTES, np.uint8)
    b = np.zeros_like(a)
    ts = []
    for _ in range(9):
        t = perf_counter()
        np.copyto(b, a)
        ts.append(perf_counter() - t)
    return round(HOST_COPY_BYTES / median(ts[2:]) / 1e9, 2)


def pac_version():
    p = paths_pac_lib() or ""
    if not p:
        return ""
    src = os.path.dirname(os.path.dirname(p))
    try:
        return subprocess.check_output(["git", "-C", src, "describe", "--always", "--dirty"],
                                       stderr=open(os.devnull, "wb")).decode().strip()
    except Exception:
        return ""


# ------------------------------------------------------------------ compare

def compare(base, now, allow_missing=False, out=sys.stdout, slow=None, any_host=False):
    """Prints the table; returns the list of failures (strings). Cells that failed only on
    a time limit (wall or kernel) are also appended to `slow` (a list), for a re-run.
    A baseline from another CPU model, or a run whose host memcpy is below HOST_COPY_SLOWER
    of the baseline's, is a failure unless any_host (T19b: the cells whose host walk is most
    of the call, stock LZ4 with 8 kB blocks, ran x1.30-1.55 on EPYC 9454 nodes against an
    EPYC 9355 baseline, and x1.38 on the one EPYC 9454 node with slow host memory, with the
    same GPU, PCIe link and kernel times)."""
    fails, faster, smaller = [], [], []
    bcpu, ncpu = base.get("cpu"), now.get("cpu")
    if bcpu and ncpu and bcpu != ncpu:
        print("%s: baseline CPU %s, this run's CPU %s: host-bound cells are not comparable "
              "(bench/slurm/gate.sbatch selects the baseline's CPU class)" % (
                  "NOTE" if any_host else "FAIL", bcpu, ncpu), file=out)
        if not any_host:
            fails.append("cpu: baseline %s, now %s (--any-host to compare anyway)" % (bcpu, ncpu))
    bcopy, ncopy = base.get("host_copy_gbs"), now.get("host_copy_gbs")
    if bcopy and ncopy and ncopy < HOST_COPY_SLOWER * bcopy:
        print("%s: host memcpy %.1f GB/s, baseline %.1f: host-bound cells are not comparable "
              "(a node with slow host memory?)" % ("NOTE" if any_host else "FAIL", ncopy, bcopy),
              file=out)
        if not any_host:
            fails.append("host memcpy: baseline %.1f GB/s, now %.1f (--any-host to compare "
                         "anyway)" % (bcopy, ncopy))
    elif bcopy and ncopy and HOST_COPY_SLOWER * ncopy > bcopy:
        print("NOTE: host memcpy %.1f GB/s, baseline %.1f: host-bound cells may hide a "
              "regression" % (ncopy, bcopy), file=out)
    bnode = base.get("slurm_node") or base.get("host")
    nnode = now.get("slurm_node") or now.get("host")
    cross = bnode != nnode
    wall_slower = CROSS_NODE_WALL_SLOWER if cross else WALL_SLOWER
    if cross:
        print("NOTE: baseline from node %s, this run on node %s: wall limit +%d%% (same node: "
              "+%d%% and 3 IQR), faster cells not listed" % (
                  bnode, nnode, round(100 * (CROSS_NODE_WALL_SLOWER - 1)),
                  round(100 * (WALL_SLOWER - 1))), file=out)
    bc, nc = base["cells"], now["cells"]
    names = list(bc) + [n for n in nc if n not in bc]
    print("%-48s %10s %10s %7s  %s" % ("cell", "base ms", "now ms", "ratio", "note"), file=out)
    for name in names:
        b, n = bc.get(name), nc.get(name)
        if b is None:
            print("%-48s %10s %10s %7s  new cell (not in the baseline)" % (name, "-", "-", "-"),
                  file=out)
            continue
        if n is None or n["status"] == "missing" or b["status"] != "ok":
            why = ("not run" if n is None else n.get("why", "")) if b["status"] == "ok" \
                else "baseline cell is %s" % b["status"]
            print("%-48s %10s %10s %7s  MISSING %s" % (name, "-", "-", "-", why), file=out)
            if not allow_missing:
                fails.append("%s: missing (%s)" % (name, why))
            continue
        if n["status"] != "ok":
            print("%-48s %10.3f %10s %7s  FAIL %s" % (name, b["wall_ms"], "-", "-", n["why"]),
                  file=out)
            fails.append("%s: %s" % (name, n["why"]))
            continue
        ratio = n["wall_ms"] / b["wall_ms"]
        notes = []
        if not n.get("compared_bytes"):
            notes.append("COMPARED 0 BYTES")
            fails.append("%s: compared 0 bytes" % name)
        diff = n["wall_ms"] - b["wall_ms"]
        lim = WALL_IQR_FACTOR * max(b["iqr_ms"], n["iqr_ms"])
        timed_out = False
        if ratio > wall_slower and diff > lim:
            notes.append("SLOWER (wall +%.1f%%, %.3f ms > 3 IQR %.3f)" % (
                100 * (ratio - 1), diff, lim))
            fails.append("%s: wall %.3f -> %.3f ms (x%.3f)" % (name, b["wall_ms"],
                                                               n["wall_ms"], ratio))
            timed_out = True
        elif ratio < FASTER and not cross:
            notes.append("faster")
            faster.append(name)
        for k, bus in sorted(b.get("kernels_us", {}).items()):
            nus = n.get("kernels_us", {}).get(k)
            if nus is None or k in KERNEL_NOT_GATED:
                continue
            if nus > KERNEL_SLOWER * bus and nus - bus > KERNEL_MIN_US:
                notes.append("SLOWER kernel %s %.1f -> %.1f us" % (k, bus, nus))
                fails.append("%s: kernel %s %.1f -> %.1f us (x%.2f)" % (name, k, bus, nus,
                                                                       nus / bus))
                timed_out = True
        bs, ns = b.get("compressed_bytes"), n.get("compressed_bytes")
        if bs:  # an encode cell: its output size (not a time limit: no re-run)
            if not ns:
                notes.append("NO SIZE")
                fails.append("%s: no compressed size recorded" % name)
            elif ns > SIZE_LARGER * bs:
                notes.append("LARGER (size %d -> %d bytes, +%.2f%%)" % (
                    bs, ns, 100.0 * (ns - bs) / bs))
                fails.append("%s: size %d -> %d bytes (x%.4f)" % (name, bs, ns, ns / float(bs)))
            elif ns < SIZE_SMALLER * bs:
                notes.append("smaller (size %.2f%%)" % (100.0 * (ns - bs) / bs))
                smaller.append(name)
        if timed_out and slow is not None:
            slow.append(name)
        print("%-48s %10.3f %10.3f %7.3f  %s" % (name, b["wall_ms"], n["wall_ms"], ratio,
                                                 "; ".join(notes)), file=out)
    if faster:
        print("\n%d cells more than %d%% faster: refresh the baseline in the same PR "
              "(--write-baseline):" % (len(faster), round(100 * (1 - FASTER))), file=out)
        for name in faster:
            print("  " + name, file=out)
    if smaller:
        print("\n%d encode cells more than %.1f%% smaller: refresh the baseline in the same PR "
              "(--write-baseline):" % (len(smaller), 100 * (1 - SIZE_SMALLER)), file=out)
        for name in smaller:
            print("  " + name, file=out)
    return fails


# ------------------------------------------------------------------ burn

def burn(seconds):
    """Keeps the GPU busy (decodes of a synthetic chunk in a loop) for `seconds`."""
    lib = load_lib()
    chunks, elem, want = h5_input(("worst", "random_u16", "zstd2_256k.h5"), 64)
    inp = Input("zstd", chunks, elem, want)
    dc = new_dctx(lib)
    n = 0
    t0 = time.time()
    while time.time() - t0 < seconds:
        rc = lib.sbz_dctx_bshuf_decompress(dc, inp.src.ctypes.data, len(inp.src), inp.spans,
                                           len(chunks), elem)
        assert rc == 0, lib.sbz_dctx_error(dc)
        n += 1
    lib.sbz_dctx_destroy(dc)
    print("burn: %d calls in %.0f s" % (n, seconds))


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="print the cells and exit")
    ap.add_argument("--compare", action="store_true", help="compare with the baseline")
    ap.add_argument("--baseline", help="baseline file (default bench/baselines/<gpu>.json)")
    ap.add_argument("--now", help="with --compare: a saved result instead of measuring")
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--noise", action="store_true", help="run twice, report run-to-run ratios")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--any-host", action="store_true",
                    help="compare with a baseline from another CPU model or a host with "
                         "slower memory (not a pass/fail check: host-bound cells depend on "
                         "them)")
    ap.add_argument("--any-node", action="store_true",
                    help="accepted for old command lines; any L40S node may compare now")
    ap.add_argument("--baseline-node", action="store_true",
                    help="print the node of the baseline (for sbatch -w) and exit")
    ap.add_argument("--force-busy", action="store_true",
                    help="run on a busy GPU (the result is marked 'not a baseline')")
    ap.add_argument("--only", action="append", default=[],
                    help="substring filter on cell names (repeatable; not for baselines)")
    ap.add_argument("--frames", type=int, default=FRAMES)
    ap.add_argument("--burn", type=float, metavar="SECONDS")
    ap.add_argument("-o", "--output", help="result file (default %s/<gpu>-<commit>-<date>.json)"
                    % "results dir")
    a = ap.parse_args()

    if a.baseline_node:
        cuda_slug = None
        bpath = a.baseline
        if not bpath:
            cuda_slug = gpu_slug(Cuda().facts()["name"]) if not os.environ.get(
                "SLABITZ_GATE_GPU") else os.environ["SLABITZ_GATE_GPU"]
            bpath = os.path.join(HERE, "baselines", cuda_slug + ".json")
        b = json.load(open(bpath))
        print(b.get("slurm_node") or b.get("host"))
        return 0
    if a.list:
        cells = all_cells()
        for name, _ in cells:
            print(name)
        print("%d cells" % len(cells))
        return 0
    if a.burn:
        burn(a.burn)
        return 0

    if a.compare and a.now:
        now = json.load(open(a.now))
        bpath = a.baseline or os.path.join(HERE, "baselines", now["gpu_slug"] + ".json")
        base = json.load(open(bpath))
        print("baseline %s (commit %s), now %s (commit %s)" % (
            bpath, base["commit"][:10], a.now, now["commit"][:10]))
        fails = compare(base, now, a.allow_missing, any_host=a.any_host)
        return report_fails(fails)

    if a.write_baseline and (a.only or a.frames != FRAMES):
        raise SystemExit("--write-baseline needs the whole matrix at %d frames" % FRAMES)
    if a.write_baseline and os.environ.get("SLABITZ_LIB"):
        raise SystemExit("--write-baseline measures this checkout's library, not SLABITZ_LIB")

    cuda = Cuda()
    hdr = header(cuda, a)
    bus = hdr["gpu"]["pci_bus_id"]
    st0, why0 = idle_problems(bus)
    if why0 and not a.force_busy:
        print("gate: refusing to time on a busy GPU (%s %s): %s.\n"
              "Use gpu-run or bench/slurm/gate.sbatch for an idle GPU, or --force-busy (then the "
              "result is not a baseline)." % (hdr["gpu"]["name"], bus, "; ".join(why0)))
        return 3
    if a.write_baseline and a.force_busy:
        raise SystemExit("--write-baseline cannot be combined with --force-busy")

    print("gate: %s (%s, %d SMs, driver %s), commit %s%s, kernels %s, %d frames/call, %s" % (
        hdr["gpu"]["name"], hdr["gpu"]["sm"], hdr["gpu"]["sm_count"], hdr["gpu"]["driver"],
        hdr["commit"][:10], " (dirty)" if hdr["commit_dirty"] else "", hdr["kernels_id"],
        a.frames, hdr["slurm_node"] or hdr["host"]))
    sys.stdout.flush()
    t0 = time.time()
    passes = run_matrix(a, cuda, a.only, passes=2 if a.noise else 1)
    time.sleep(IDLE_SETTLE_S)
    st1, why1 = idle_problems(bus)
    hdr["gpu_state_before"], hdr["gpu_state_after"] = st0, st1
    hdr["elapsed_s"] = round(time.time() - t0, 1)
    baseline_ok = not why0 and not why1 and not a.only and a.frames == FRAMES \
        and not hdr["selftest"]
    hdr["baseline_ok"] = baseline_ok
    if not baseline_ok:
        hdr["not_a_baseline"] = "; ".join(
            ["before: " + w for w in why0] + ["after: " + w for w in why1] + (["subset of cells"] if a.only else []) +
            (["frames %d" % a.frames] if a.frames != FRAMES else []) +
            (["selftest"] if hdr["selftest"] else []))
        print("NOTE: not a baseline: %s" % hdr["not_a_baseline"])

    results = [dict(hdr, cells=p) for p in passes]
    now = results[0]
    d = results_dir()
    makedirs(d)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = a.output or os.path.join(d, "%s-%s-%s.json" % (hdr["gpu_slug"], hdr["commit"][:10],
                                                          stamp))
    with open(path, "w") as f:
        json.dump(results if a.noise else now, f, indent=1)
    print("wrote %s (%.0f s)" % (path, hdr["elapsed_s"]))

    rc = 0
    bad = [n for n, r in now["cells"].items() if r["status"] != "ok"]
    if a.noise:
        rc = noise_report(results[0], results[1])
    if a.write_baseline:
        if not baseline_ok or bad:
            print("NOT writing the baseline: %s" % (
                hdr.get("not_a_baseline") or "cells not ok: " + ", ".join(bad)))
            return 1
        bpath = os.path.join(HERE, "baselines", hdr["gpu_slug"] + ".json")
        makedirs(os.path.dirname(bpath))
        with open(bpath, "w") as f:
            json.dump(now, f, indent=1)
        print("wrote baseline %s" % bpath)
    if a.compare:
        bpath = a.baseline or os.path.join(HERE, "baselines", hdr["gpu_slug"] + ".json")
        base = json.load(open(bpath))
        print("\nbaseline %s (commit %s, %s), now commit %s" % (
            bpath, base["commit"][:10], base["date"], hdr["commit"][:10]))
        slow = []
        fails = compare(base, now, a.allow_missing, slow=slow, any_host=a.any_host)
        if slow and RERUN_SLOW:
            rc = rerun_slow(a, cuda, base, now, slow, path) or rc
        else:
            rc = report_fails(fails) or rc
    elif bad and not (a.allow_missing and all(now["cells"][n]["status"] == "missing"
                                              for n in bad)):
        print("cells not ok: %s" % ", ".join(bad))
        rc = rc or 1
    return rc


def rerun_slow(a, cuda, base, now, slow, path):
    """Measures the cells that were over a time limit once more; the gate fails only on
    cells still over a limit in the re-run (plus every non-time failure of the first run)."""
    print("\nre-run of %d cell(s) over a time limit: %s" % (len(slow), ", ".join(slow)))
    sys.stdout.flush()
    names = set(slow)
    again = run_matrix(a, cuda, list(names), passes=1)[0]
    again = {n: r for n, r in again.items() if n in names}
    second = dict(now, cells=dict(now["cells"], **again))
    now["rerun"] = again
    with open(path, "w") as f:
        json.dump(now, f, indent=1)
    import io
    buf = io.StringIO()
    fails = compare(base, second, a.allow_missing, out=buf, any_host=a.any_host)
    print("\nre-run cells (they replace their first result):")
    for line in buf.getvalue().splitlines():
        if line.startswith("cell ") or line.split(" ", 1)[0] in names:
            print(line)
    passed = [n for n in slow if not any(f.startswith(n + ":") for f in fails)]
    if passed:
        print("\nwithin the limits on the re-run (noise): %s" % ", ".join(passed))
    return report_fails(fails)


def report_fails(fails):
    if fails:
        print("\nGATE FAILED, %d problem(s):" % len(fails))
        for f in fails:
            print("  " + f)
        return 1
    print("\ngate: pass")
    return 0


def noise_report(r1, r2):
    """Largest run-to-run wall ratio (and kernel ratio) per cell."""
    print("\nnoise: run-to-run ratio max(a/b, b/a) per cell")
    print("%-48s %8s %8s %8s  %s" % ("cell", "run1 ms", "run2 ms", "wall", "worst kernel (diff >20us)"))
    ratios = []
    for name, a in r1["cells"].items():
        b = r2["cells"].get(name)
        if a["status"] != "ok" or not b or b["status"] != "ok":
            continue
        w = max(a["wall_ms"], b["wall_ms"]) / min(a["wall_ms"], b["wall_ms"])
        ratios.append((w, name))
        kr, kn = 1.0, ""
        for k, ua in a["kernels_us"].items():
            ub = b["kernels_us"].get(k)
            if ub and k not in KERNEL_NOT_GATED and abs(ua - ub) > KERNEL_MIN_US:
                r = max(ua, ub) / min(ua, ub)
                if r > kr:
                    kr, kn = r, k
        print("%-48s %8.3f %8.3f %8.3f  %s" % (name, a["wall_ms"], b["wall_ms"], w,
                                               "%s %.3f" % (kn, kr) if kn else "-"))
    if not ratios:
        return 1
    within = sum(1 for w, _ in ratios if w <= 1.03)
    worst_w, worst_name = max(ratios)
    print("\nnoise: %d of %d cells within 1.03 (%.0f%%); largest %.3f (%s)" % (
        within, len(ratios), 100.0 * within / len(ratios), worst_w, worst_name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
