"""T26: CUDA context restore and the `device` argument, through the C API (ctypes)
and the Python Decoder.

Every public call must leave the calling thread's current CUDA context as it found
it (or none), sbz_ctx_create(device >= 0) must use `device` (borrowing the current
context only when it is on that device), device -1 borrows the current context, and
a caller stream of another context is refused with SBZ_ERR_ARGS.

With 2+ GPUs (the low-p9gpu V100 node) every check runs. With one GPU (L40S, Kepler)
the single-GPU checks run on two contexts of device 0, then the multi-GPU checks are
skipped with a message; SLABITZ_REQUIRE_MULTI_GPU=1 makes that skip a failure.
Without cuStreamGetCtx (driver 340) the foreign-stream check reports "not available".

Environment: SLABITZ_LIB, SLABITZ_KERNEL_DIR as for the other tests.
Python 2.7 and 3.
"""
from __future__ import absolute_import, division, print_function

import ctypes
import os
import sys
import threading

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import slabitz  # noqa: E402
from slabitz import _lib  # noqa: E402
from outcome import finish  # noqa: E402

SBZ_OK = 0
SBZ_ERR_ARGS = -3
LZ4, ZSTD = slabitz.LZ4, slabitz.ZSTD
CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL = 9

_P = ctypes.c_void_p
_cu = ctypes.CDLL(os.environ.get("CUDA_DRIVER") or "libcuda.so.1")


def _fn(name, *argtypes):
    f = getattr(_cu, name, None)
    if f is not None:
        f.argtypes = list(argtypes)
        f.restype = ctypes.c_int
    return f


cuInit = _fn("cuInit", ctypes.c_uint)
cuDeviceGetCount = _fn("cuDeviceGetCount", ctypes.POINTER(ctypes.c_int))
cuDeviceGet = _fn("cuDeviceGet", ctypes.POINTER(ctypes.c_int), ctypes.c_int)
cuCtxGetCurrent = _fn("cuCtxGetCurrent", ctypes.POINTER(_P))
cuCtxSetCurrent = _fn("cuCtxSetCurrent", _P)
cuCtxCreate = _fn("cuCtxCreate_v2", ctypes.POINTER(_P), ctypes.c_uint, ctypes.c_int)
cuCtxDestroy = _fn("cuCtxDestroy_v2", _P)
cuCtxPopCurrent = _fn("cuCtxPopCurrent_v2", ctypes.POINTER(_P))
cuCtxSynchronize = _fn("cuCtxSynchronize")
cuDevicePrimaryCtxRetain = _fn("cuDevicePrimaryCtxRetain", ctypes.POINTER(_P), ctypes.c_int)
cuMemAlloc = _fn("cuMemAlloc_v2", ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
cuMemFree = _fn("cuMemFree_v2", ctypes.c_uint64)
cuMemcpyHtoD = _fn("cuMemcpyHtoD_v2", ctypes.c_uint64, _P, ctypes.c_size_t)
cuMemcpyDtoH = _fn("cuMemcpyDtoH_v2", _P, ctypes.c_uint64, ctypes.c_size_t)
cuMemsetD8 = _fn("cuMemsetD8_v2", ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t)
cuPointerGetAttribute = _fn("cuPointerGetAttribute", _P, ctypes.c_int, ctypes.c_uint64)
cuStreamCreate = _fn("cuStreamCreate", ctypes.POINTER(_P), ctypes.c_uint)
cuStreamDestroy = _fn("cuStreamDestroy_v2", _P)
cuStreamSynchronize = _fn("cuStreamSynchronize", _P)
HAVE_STREAM_GET_CTX = getattr(_cu, "cuStreamGetCtx", None) is not None
HAVE_PRIMARY = cuDevicePrimaryCtxRetain is not None


def ck(r, what):
    if r != 0:
        raise RuntimeError("%s failed: CUresult %d" % (what, r))


def current():
    c = _P()
    ck(cuCtxGetCurrent(ctypes.byref(c)), "cuCtxGetCurrent")
    return c.value


def set_current(ctx):
    ck(cuCtxSetCurrent(ctx), "cuCtxSetCurrent")


def clear_current():
    while current():
        ck(cuCtxPopCurrent(ctypes.byref(_P())), "cuCtxPopCurrent")


def make_ctx(dev):
    """A caller-created context on dev (cuCtxCreate), left not current."""
    d, c = ctypes.c_int(), _P()
    ck(cuDeviceGet(ctypes.byref(d), dev), "cuDeviceGet")
    ck(cuCtxCreate(ctypes.byref(c), 0, d), "cuCtxCreate")
    ck(cuCtxPopCurrent(ctypes.byref(_P())), "cuCtxPopCurrent")
    return c.value


def primary(dev):
    d, c = ctypes.c_int(), _P()
    ck(cuDeviceGet(ctypes.byref(d), dev), "cuDeviceGet")
    ck(cuDevicePrimaryCtxRetain(ctypes.byref(c), d), "cuDevicePrimaryCtxRetain")
    return c.value


class InCtx(object):
    """`ctx` current inside the block, the previous one after."""

    def __init__(self, ctx):
        self.ctx = ctx

    def __enter__(self):
        self.prev = current()
        set_current(self.ctx)

    def __exit__(self, *exc):
        set_current(self.prev)


def dalloc(nbytes):
    p = ctypes.c_uint64()
    ck(cuMemAlloc(ctypes.byref(p), max(int(nbytes), 4)), "cuMemAlloc")
    return p.value


def htod(ptr, host):
    host = np.ascontiguousarray(host)
    ck(cuMemcpyHtoD(ptr, host.ctypes.data, host.nbytes), "cuMemcpyHtoD")
    ck(cuStreamSynchronize(None), "cuStreamSynchronize")  # sbzlib.upload says why


def dtoh(ptr, nbytes, dtype=np.uint8):
    out = np.empty(nbytes // np.dtype(dtype).itemsize, dtype=dtype)
    ck(cuMemcpyDtoH(out.ctypes.data, ptr, out.nbytes), "cuMemcpyDtoH")
    return out


def ptr_device(ptr):
    """The device of a device pointer; None when the driver cannot tell (the attribute
    is CUDA 9.2+: not on driver 340)."""
    v = ctypes.c_int(-1)
    if cuPointerGetAttribute(ctypes.byref(v), CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, ptr) != 0:
        return None
    return v.value


def check_ptr_device(ptr, dev, what):
    got = ptr_device(ptr)
    if got is None:
        print("%s: pointer device check not available (no DEVICE_ORDINAL attribute)" % what)
        return
    F.check(got == dev, "%s: on device %d, want %d" % (what, got, dev))


# ---- test data: frames encoded by the GPU encoder, decoded back ----

H, W = 128, 256
ELEM = 2
FRAME_BYTES = H * W * ELEM
NFR = 4
BLOCK = 8192


def make_frames(seed):
    rs = np.random.RandomState(seed)
    base = (np.arange(W)[None, :] // 8 + np.arange(H)[:, None] // 8) % 50
    return [(base + rs.poisson(3.0, size=(H, W))).astype(np.uint16) for _ in range(NFR)]


class Failures(object):
    def __init__(self):
        self.fails = []
        self.restored = 0
        self.compared = 0

    def check(self, cond, what):
        if not cond:
            self.fails.append(what)
            print("FAIL: " + what)
        return cond


F = Failures()
lib = _lib.load_library()


def _kernel_dir():
    """As the Decoder picks it: $SLABITZ_KERNEL_DIR, <libdir>/kernels, or <libdir>."""
    env = os.environ.get("SLABITZ_KERNEL_DIR")
    if env:
        return env
    libdir = os.path.dirname(os.path.abspath(lib.path))
    sub = os.path.join(libdir, "kernels")
    return sub if os.path.isfile(os.path.join(sub, "sbz_kernels.id")) else libdir


KDIR = _kernel_dir().encode("utf-8")


def errstr(ctx):
    return lib.sbz_ctx_error(ctx).decode("utf-8", "replace") if ctx else ""


def expect_ctx(want, what):
    """After a call: the context the caller had must be current again."""
    got = current()
    F.restored += 1
    return F.check(got == want, "%s: current context %s, want %s" % (
        what, hex(got or 0), hex(want or 0)))


class Bufs(object):
    """Device buffers for one encode/decode round trip, allocated in `ctx`."""

    def __init__(self, ctx, frames):
        self.ctx = ctx
        self.raw = np.ascontiguousarray(np.stack(frames)).view(np.uint8).ravel()
        self.bound = int(lib.sbz_bshuf_encode_bound(ELEM, BLOCK, NFR, FRAME_BYTES))
        with InCtx(ctx):
            self.src = dalloc(self.raw.nbytes)
            htod(self.src, self.raw)
            self.comp = dalloc(self.bound + 64)  # 64 bytes of read slack
            self.offs = dalloc(8 * (NFR + 1))
            self.out = dalloc(self.raw.nbytes)
            self.err = dalloc(4 * NFR)

    def chunks(self):
        with InCtx(self.ctx):
            offs = dtoh(self.offs, 8 * (NFR + 1), np.uint64)
            comp = dtoh(self.comp, int(offs[-1]))
        ch = (_lib.Chunk * NFR)()
        for i in range(NFR):
            ch[i].offs, ch[i].size = int(offs[i]), int(offs[i + 1] - offs[i])
        return ch, comp

    def clear_out(self):
        with InCtx(self.ctx):
            ck(cuMemsetD8(self.out, 0xAB, self.raw.nbytes), "cuMemsetD8")
            ck(cuMemsetD8(self.err, 0x7F, 4 * NFR), "cuMemsetD8")

    def compare(self, what):
        with InCtx(self.ctx):
            got = dtoh(self.out, self.raw.nbytes)
            err = dtoh(self.err, 4 * NFR, np.int32)
        ok = F.check((err == 0).all(), "%s: dev_err %s" % (what, err.tolist()))
        ok = F.check(np.array_equal(got, self.raw), "%s: output differs" % what) and ok
        if ok:
            F.compared += got.nbytes
        return ok

    def free(self):
        with InCtx(self.ctx):
            for p in (self.src, self.comp, self.offs, self.out, self.err):
                cuMemFree(p)


def geom():
    g = _lib.Geom()
    g.elemSize, g.chunkBytes, g.blockBytes = ELEM, FRAME_BYTES, BLOCK
    return g


def call_sequence(ctx, bufs, other, label, stream=None):
    """Every public call on ctx with `other` current (or None): `other` must be current
    after each one. Round trips are byte-exact."""
    set_current(other)
    for codec in (LZ4, ZSTD):
        name = "%s %s" % (label, "lz4" if codec == LZ4 else "zstd")
        rc = lib.sbz_bshuf_encode_device(ctx, codec, ELEM, BLOCK, bufs.src, NFR, FRAME_BYTES,
                                         bufs.comp, bufs.bound, bufs.offs, stream)
        F.check(rc == SBZ_OK, "%s: encode rc %d %s" % (name, rc, errstr(ctx)))
        expect_ctx(other, name + " encode_device")
        rc = lib.sbz_ctx_wait(ctx)
        F.check(rc == SBZ_OK, "%s: wait after encode rc %d %s" % (name, rc, errstr(ctx)))
        expect_ctx(other, name + " wait (encode)")
        ch, comp = bufs.chunks()
        set_current(other)

        bufs.clear_out()
        set_current(other)
        g = geom()
        rc = lib.sbz_bshuf_decode_device(ctx, codec, ctypes.byref(g), bufs.comp, ch, NFR,
                                         bufs.out, 0, bufs.raw.nbytes, bufs.err, stream)
        F.check(rc == SBZ_OK, "%s: decode_device rc %d %s" % (name, rc, errstr(ctx)))
        expect_ctx(other, name + " decode_device")
        rc = lib.sbz_ctx_query(ctx)
        F.check(rc in (SBZ_OK, -8), "%s: query rc %d" % (name, rc))
        expect_ctx(other, name + " query")
        rc = lib.sbz_ctx_wait(ctx)
        F.check(rc == SBZ_OK, "%s: wait rc %d %s" % (name, rc, errstr(ctx)))
        expect_ctx(other, name + " wait (decode_device)")
        bufs.compare(name + " decode_device")
        set_current(other)

        bufs.clear_out()
        set_current(other)
        rc = lib.sbz_bshuf_decode(ctx, codec, ELEM, comp.ctypes.data, 0, ch, NFR, bufs.out, 0,
                                  bufs.raw.nbytes, bufs.err, stream)
        F.check(rc == SBZ_OK, "%s: decode (host) rc %d %s" % (name, rc, errstr(ctx)))
        expect_ctx(other, name + " decode (host path)")
        rc = lib.sbz_ctx_wait(ctx)
        F.check(rc == SBZ_OK, "%s: wait rc %d %s" % (name, rc, errstr(ctx)))
        expect_ctx(other, name + " wait (decode)")
        bufs.compare(name + " decode (host path)")
        set_current(other)

        if codec == ZSTD:
            # plain zstd: the first block's frame of chunk 0 (12-byte chunk header,
            # 4-byte block size); only the status is checked
            o = int(ch[0].offs) + 12
            fsize = int(comp[o:o + 4].view(">u4")[0])
            frame = np.ascontiguousarray(comp[o + 4:o + 4 + fsize])
            rc = lib.sbz_zstd_decode(ctx, frame.ctypes.data, frame.nbytes, 0, None, 0, bufs.out,
                                     bufs.raw.nbytes, bufs.err, stream)
            F.check(rc == SBZ_OK, "%s: zstd_decode rc %d %s" % (name, rc, errstr(ctx)))
            expect_ctx(other, name + " zstd_decode")
            rc = lib.sbz_ctx_wait(ctx)
            F.check(rc == SBZ_OK, "%s: wait rc %d %s" % (name, rc, errstr(ctx)))
            expect_ctx(other, name + " wait (zstd_decode)")

    # argument errors returned after the switch (by the implementation)
    g = geom()
    ch = (_lib.Chunk * 1)()
    ch[0].offs, ch[0].size = 0, 64
    rc = lib.sbz_bshuf_decode_device(ctx, 99, ctypes.byref(g), bufs.comp, ch, 1, bufs.out, 0,
                                     bufs.raw.nbytes, bufs.err, stream)
    F.check(rc == SBZ_ERR_ARGS, "%s: decode_device codec 99 rc %d" % (label, rc))
    expect_ctx(other, label + " decode_device bad codec")
    rc = lib.sbz_bshuf_decode(ctx, 99, ELEM, bufs.raw.ctypes.data, 0, ch, 1, bufs.out, 0,
                              bufs.raw.nbytes, bufs.err, stream)
    F.check(rc == SBZ_ERR_ARGS, "%s: decode codec 99 rc %d" % (label, rc))
    expect_ctx(other, label + " decode bad codec")
    rc = lib.sbz_bshuf_encode_device(ctx, ZSTD, 3, BLOCK, bufs.src, NFR, FRAME_BYTES, bufs.comp,
                                     bufs.bound, bufs.offs, stream)
    F.check(rc == SBZ_ERR_ARGS, "%s: encode elem_size 3 rc %d" % (label, rc))
    expect_ctx(other, label + " encode bad elem_size")
    rc = lib.sbz_bshuf_encode_device(ctx, 99, ELEM, BLOCK, bufs.src, NFR, FRAME_BYTES, bufs.comp,
                                     bufs.bound, bufs.offs, stream)
    F.check(rc == SBZ_ERR_ARGS, "%s: encode codec 99 rc %d" % (label, rc))
    expect_ctx(other, label + " encode bad codec")
    # ... and before it (NULL context)
    rc = lib.sbz_ctx_wait(None)
    F.check(rc == SBZ_ERR_ARGS, "%s: wait(NULL) rc %d" % (label, rc))
    expect_ctx(other, label + " wait(NULL)")
    F.check(lib.sbz_ctx_device(ctx) >= 0, "%s: sbz_ctx_device" % label)
    expect_ctx(other, label + " sbz_ctx_device")
    lib.sbz_ctx_alloc_count(ctx)
    expect_ctx(other, label + " alloc_count")
    rc = lib.sbz_ctx_wait(ctx)
    F.check(rc == SBZ_OK, "%s: final wait rc %d %s" % (label, rc, errstr(ctx)))
    expect_ctx(other, label + " final wait")


def create(device, other, label):
    """sbz_ctx_create(device) with `other` current: `other` must be current after."""
    set_current(other)
    err = ctypes.create_string_buffer(512)
    ctx = lib.sbz_ctx_create(device, KDIR, err, 512)
    expect_ctx(other, label + " create")
    return ctx, err.value.decode("utf-8", "replace")


def destroy(ctx, other, label):
    set_current(other)
    lib.sbz_ctx_destroy(ctx)
    expect_ctx(other, label + " destroy")


def stream_in(ctx):
    s = _P()
    with InCtx(ctx):
        ck(cuStreamCreate(ctypes.byref(s), 1), "cuStreamCreate")
    return s.value


def foreign_stream_check(ctx, bufs, foreign_ctx, label):
    """A stream of foreign_ctx passed to ctx: SBZ_ERR_ARGS, nothing queued; a valid
    call follows and succeeds."""
    if not HAVE_STREAM_GET_CTX:
        print("%s: foreign-stream check not available (no cuStreamGetCtx)" % label)
        return
    other = current()
    s = stream_in(foreign_ctx)
    g = geom()
    ch, _comp = bufs.chunks()
    set_current(other)
    for codec in (LZ4, ZSTD):
        rc = lib.sbz_bshuf_decode_device(ctx, codec, ctypes.byref(g), bufs.comp, ch, NFR,
                                         bufs.out, 0, bufs.raw.nbytes, bufs.err, s)
        F.check(rc == SBZ_ERR_ARGS, "%s: foreign stream decode_device rc %d" % (label, rc))
        F.check("another CUDA context" in errstr(ctx), "%s: message %r" % (label, errstr(ctx)))
        expect_ctx(other, label + " foreign stream decode_device")
    rc = lib.sbz_bshuf_encode_device(ctx, ZSTD, ELEM, BLOCK, bufs.src, NFR, FRAME_BYTES, bufs.comp,
                                     bufs.bound, bufs.offs, s)
    F.check(rc == SBZ_ERR_ARGS, "%s: foreign stream encode rc %d" % (label, rc))
    expect_ctx(other, label + " foreign stream encode")
    rc = lib.sbz_bshuf_decode(ctx, ZSTD, ELEM, _comp.ctypes.data, 0, ch, NFR, bufs.out, 0,
                              bufs.raw.nbytes, bufs.err, s)
    F.check(rc == SBZ_ERR_ARGS, "%s: foreign stream decode rc %d" % (label, rc))
    expect_ctx(other, label + " foreign stream decode")
    # nothing was queued: a valid call on the same context works
    bufs.clear_out()
    set_current(other)
    rc = lib.sbz_bshuf_decode_device(ctx, ZSTD, ctypes.byref(g), bufs.comp, ch, NFR, bufs.out, 0,
                                     bufs.raw.nbytes, bufs.err, None)
    F.check(rc == SBZ_OK, "%s: valid call after foreign stream rc %d %s" % (label, rc,
                                                                            errstr(ctx)))
    rc = lib.sbz_ctx_wait(ctx)
    F.check(rc == SBZ_OK, "%s: wait after foreign stream rc %d %s" % (label, rc, errstr(ctx)))
    expect_ctx(other, label + " valid call after foreign stream")
    bufs.compare(label + " valid call after foreign stream")
    with InCtx(foreign_ctx):
        cuStreamDestroy(s)
    set_current(other)
    print("%s: foreign stream refused with SBZ_ERR_ARGS, next call ok: PASS" % label)


def own_stream_accepted(ctx, bufs, label):
    """A stream of the sbz context's own CUDA context is accepted (a borrowed context:
    the caller's stream)."""
    other = current()
    s = stream_in(bufs.ctx)
    rc = lib.sbz_bshuf_encode_device(ctx, ZSTD, ELEM, BLOCK, bufs.src, NFR, FRAME_BYTES, bufs.comp,
                                     bufs.bound, bufs.offs, s)
    ok = F.check(rc == SBZ_OK, "%s: encode on the borrowed context's stream refused, rc %d %s"
                 % (label, rc, errstr(ctx)))
    if ok:
        rc = lib.sbz_ctx_wait(ctx)
        ok = F.check(rc == SBZ_OK, "%s: wait rc %d %s" % (label, rc, errstr(ctx)))
    ch, _comp = bufs.chunks()
    bufs.clear_out()
    set_current(other)
    g = geom()
    if ok:
        rc = lib.sbz_bshuf_decode_device(ctx, ZSTD, ctypes.byref(g), bufs.comp, ch, NFR,
                                         bufs.out, 0, bufs.raw.nbytes, bufs.err, s)
        ok = F.check(rc == SBZ_OK, "%s: decode on the borrowed context's stream refused, "
                     "rc %d %s" % (label, rc, errstr(ctx)))
    if ok:
        rc = lib.sbz_ctx_wait(ctx)
        F.check(rc == SBZ_OK, "%s: wait rc %d %s" % (label, rc, errstr(ctx)))
        bufs.compare(label + " decode on the caller's stream")
    with InCtx(bufs.ctx):
        cuStreamDestroy(s)
    set_current(other)
    return ok


# ---- the checks ----

def single_gpu_checks():
    """Device 0 only: two caller contexts C and D on it (cuCtxCreate)."""
    frames = make_frames(1)
    c_ctx, d_ctx = make_ctx(0), make_ctx(0)

    # own / primary context path: none current at create
    clear_current()
    s, msg = create(0, None, "device 0, none current")
    F.check(bool(s), "create(0) with none current failed: %s" % msg)
    F.check(lib.sbz_ctx_device(s) == 0, "create(0): sbz_ctx_device %d" % lib.sbz_ctx_device(s))
    for other, tag in ((None, "none current"), (d_ctx, "context D current")):
        set_current(other)
        rc = lib.sbz_ctx_wait(s)
        F.check(rc == SBZ_OK, "own path wait rc %d" % rc)
        expect_ctx(other, "own path wait, " + tag)
        rc = lib.sbz_ctx_query(s)
        F.check(rc == SBZ_OK, "own path query rc %d" % rc)
        expect_ctx(other, "own path query, " + tag)
        g = geom()
        ch = (_lib.Chunk * 1)()
        ch[0].offs, ch[0].size = 0, 64
        rc = lib.sbz_bshuf_decode_device(s, 99, ctypes.byref(g), 1, ch, 1, 1, 0, 64, 0, None)
        F.check(rc == SBZ_ERR_ARGS, "own path bad codec rc %d" % rc)
        expect_ctx(other, "own path bad codec, " + tag)
    destroy(s, d_ctx, "own path (D current)")
    clear_current()
    s, msg = create(0, None, "device 0, none current (2)")
    destroy(s, None, "own path (none current)")
    print("own/primary context path (device 0, none current at create): PASS"
          if not F.fails else "own/primary context path: FAIL")

    # a caller-created context C current at create: borrowed
    s, msg = create(0, c_ctx, "device 0, C current")
    F.check(bool(s), "create(0) with C current failed: %s" % msg)
    F.check(lib.sbz_ctx_device(s) == 0, "borrowed: sbz_ctx_device %d" % lib.sbz_ctx_device(s))
    bufs = Bufs(c_ctx, frames)
    set_current(c_ctx)
    if own_stream_accepted(s, bufs, "device 0, C borrowed") or not HAVE_STREAM_GET_CTX:
        call_sequence(s, bufs, d_ctx, "C borrowed, D current")
        call_sequence(s, bufs, None, "C borrowed, none current")
        set_current(d_ctx)
        foreign_stream_check(s, bufs, d_ctx, "single GPU")
    destroy(s, d_ctx, "C borrowed (D current)")
    bufs.free()

    # device -1
    s, msg = create(-1, c_ctx, "device -1, C current")
    F.check(bool(s), "create(-1) with C current failed: %s" % msg)
    if s:
        F.check(lib.sbz_ctx_device(s) == 0, "device -1: sbz_ctx_device %d" % lib.sbz_ctx_device(s))
        bufs = Bufs(c_ctx, frames)
        set_current(None)
        if HAVE_STREAM_GET_CTX:
            own_stream_accepted(s, bufs, "device -1 (C borrowed)")
        call_sequence(s, bufs, None, "device -1, none current")
        destroy(s, None, "device -1")
        bufs.free()
    clear_current()
    s, msg = create(-1, None, "device -1, none current")
    F.check(not s, "create(-1) with none current gave a context")
    F.check(len(msg) > 0, "create(-1) with none current: no message")
    print("device -1: borrows the current context; none current: NULL (%s)" % msg)
    if s:
        lib.sbz_ctx_destroy(s)

    clear_current()
    for c in (c_ctx, d_ctx):
        cuCtxDestroy(c)
    clear_current()


def multi_gpu_checks():
    frames = make_frames(2)
    p0, p1 = primary(0), primary(1)

    # device 0's primary context current; sbz context on device 1
    s, msg = create(1, p0, "device 1, device 0 current")
    F.check(bool(s), "create(1) failed: %s" % msg)
    F.check(lib.sbz_ctx_device(s) == 1, "create(1) with device 0 current: sbz_ctx_device %d"
            % lib.sbz_ctx_device(s))
    bufs = Bufs(p1, frames)
    with InCtx(p1):
        check_ptr_device(bufs.out, 1, "device-1 output buffer")
    if lib.sbz_ctx_device(s) == 1:  # else the decodes would fault: already failed
        call_sequence(s, bufs, p0, "device 1, device 0 current")
        call_sequence(s, bufs, None, "device 1, none current")
        set_current(p0)
        foreign_stream_check(s, bufs, p0, "device-0 stream to a device-1 context")
    destroy(s, p0, "device 1 (device 0 current)")
    bufs.free()

    # a caller-created context on device 1 current: borrowed
    c1 = make_ctx(1)
    s, msg = create(1, c1, "device 1, own cuCtxCreate context current")
    F.check(bool(s), "create(1) with a device-1 context current failed: %s" % msg)
    F.check(lib.sbz_ctx_device(s) == 1, "borrowed device 1: sbz_ctx_device %d"
            % lib.sbz_ctx_device(s))
    bufs = Bufs(c1, frames)
    set_current(c1)
    if own_stream_accepted(s, bufs, "device 1, caller context borrowed"):
        call_sequence(s, bufs, p0, "caller context on device 1 borrowed, device 0 current")
    destroy(s, p0, "borrowed device 1")
    bufs.free()
    clear_current()
    cuCtxDestroy(c1)
    clear_current()


def python_checks(dev, other, label):
    """Decoder(device=dev) with `other` current: `other` current after each method."""
    cu = slabitz._cu()
    frames = make_frames(3)
    set_current(other)
    dec = slabitz.Decoder(device=dev)
    expect_ctx(other, label + " Decoder()")
    F.check(dec.device == dev, "%s: Decoder.device %d" % (label, dec.device))
    chunks = dec.encode(frames, codec=ZSTD, block_bytes=BLOCK)
    expect_ctx(other, label + " encode")
    want = np.stack(frames)
    out, err = dec.decode(chunks, ZSTD, np.uint16, (H, W))
    expect_ctx(other, label + " decode")
    dec.wait()
    expect_ctx(other, label + " wait")
    with cu.device(dev):
        check_ptr_device(out.ptr, dev, label + " decode output")
        ok = F.check((err.get() == 0).all() and np.array_equal(out.get(), want),
                     label + " decode output differs")
    if ok:
        F.compared += want.nbytes
    blob = b"".join(chunks)
    offs = np.cumsum([0] + [len(c) for c in chunks[:-1]]).tolist()
    lens = [len(c) for c in chunks]
    with cu.device(dev):
        d_src = cu.asarray(np.frombuffer(blob + b"\0" * 64, dtype=np.uint8))
        d_out = cu.empty((NFR, H, W), np.uint16)
        d_err = cu.empty((NFR,), np.int32)
    set_current(other)
    dec.decode_device(d_src, offs, lens, d_out, codec=ZSTD,
                      geom=slabitz.Geom(ELEM, FRAME_BYTES, BLOCK), err=d_err)
    expect_ctx(other, label + " decode_device")
    F.check(dec.query() in (True, False), label + " query")
    expect_ctx(other, label + " query")
    dec.wait()
    expect_ctx(other, label + " wait (decode_device)")
    with cu.device(dev):
        ok = F.check((d_err.get() == 0).all() and np.array_equal(d_out.get(), want),
                     label + " decode_device output differs")
    if ok:
        F.compared += want.nbytes
    set_current(other)
    try:
        dec.decode([b"\0" * 16], ZSTD, np.uint16, (H, W))
        dec.wait()
    except Exception:
        pass  # corrupt chunk: the error path must restore too
    expect_ctx(other, label + " decode error path")
    dec.close()
    expect_ctx(other, label + " close")
    set_current(None)


def thread_checks(devs, batches):
    """One Decoder per device, one thread each, `batches` batches of queued calls."""
    cu = slabitz._cu()
    data = {}
    for codec in (LZ4, ZSTD):
        frames = make_frames(10 + codec)
        with slabitz.Decoder(device=devs[0]) as d:
            data[codec] = (np.stack(frames), d.encode(frames, codec=codec, block_bytes=BLOCK))
    results = {}

    def work(i, dev):
        n = 0
        bad = []
        try:
            cu.use_device(dev)  # this thread's own default: the Decoder must not change it
            mine = cu.current_device()
            with slabitz.Decoder(device=dev) as dec:
                for b in range(batches):
                    outs = []
                    for codec in (LZ4, ZSTD):
                        want, chunks = data[codec]
                        out, err = dec.decode(chunks, codec, np.uint16, (H, W))
                        outs.append((want, out, err))
                    dec.wait()
                    for want, out, err in outs:
                        with cu.device(dev):
                            if not ((err.get() == 0).all() and np.array_equal(out.get(), want)):
                                bad.append(b)
                            else:
                                n += want.nbytes
                    if cu.current_device() != mine:
                        bad.append("context changed")
        except Exception as e:  # reported by the main thread
            bad.append(repr(e))
        results[i] = (n, bad)

    th = [threading.Thread(target=work, args=(i, d)) for i, d in enumerate(devs)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    total = 0
    for i, dev in enumerate(devs):
        n, bad = results.get(i, (0, ["no result"]))
        F.check(not bad, "thread %d (device %d): %s" % (i, dev, bad[:5]))
        total += n
    F.compared += total
    F.check(total > 0, "threads compared nothing")
    print("threads: devices %s, %d batches each, %d B compared byte-exact" % (devs, batches, total))


def main():
    ck(cuInit(0), "cuInit")
    n = ctypes.c_int()
    ck(cuDeviceGetCount(ctypes.byref(n)), "cuDeviceGetCount")
    ngpu = n.value
    print("GPUs: %d; primary-context API: %s; cuStreamGetCtx: %s"
          % (ngpu, "yes" if HAVE_PRIMARY else "no", "yes" if HAVE_STREAM_GET_CTX else "no"))

    single_gpu_checks()
    if not HAVE_PRIMARY:
        print("Python checks: driver without the primary-context API: Python Decoder on its own "
              "context")
    other = make_ctx(0)
    python_checks(0, other, "python device 0, other device-0 context current")
    python_checks(0, None, "python device 0, none current")
    clear_current()
    cuCtxDestroy(other)
    clear_current()

    skipped = False
    if ngpu >= 2:
        multi_gpu_checks()
        p0 = primary(0) if HAVE_PRIMARY else None
        python_checks(1, p0, "python device 1, device 0 current")
        clear_current()
        thread_checks([0, 1], 50)
    else:
        skipped = True
        print("SKIP multi-GPU checks: %d GPU (need 2)" % ngpu)
        thread_checks([0, 0], 5)

    print("context restored: %d calls checked; %d B compared" % (F.restored, F.compared))
    F.check(F.restored > 0, "no call checked")
    F.check(F.compared > 0, "nothing compared")
    if F.fails:
        print("FAIL: %d checks failed" % len(F.fails))
        return 1
    if skipped and os.environ.get("SLABITZ_REQUIRE_MULTI_GPU") == "1":
        print("FAIL: SLABITZ_REQUIRE_MULTI_GPU=1 and fewer than 2 GPUs")
        return 1
    if skipped:
        print("single-GPU checks only")
    finish(F.compared)


if __name__ == "__main__":
    sys.exit(main())
