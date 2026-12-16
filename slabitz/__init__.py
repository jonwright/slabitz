"""GPU decoders and encoders for bitshuffle-zstd and bitshuffle-LZ4 HDF5 chunks.

Standalone usage::

    with slabitz.Decoder(device=0) as dec:
        chunk = dec.encode(frame, codec=slabitz.ZSTD)
        out, err = dec.decode([chunk], slabitz.ZSTD, frame.dtype, frame.shape)
        dec.wait()
        decoded = out.get()[0]

Backend usage (caller-owned device buffers and CUDA stream, zero hot-path
allocations, no stream synchronization)::

    dec.decode_device(src, offsets, lengths, out, codec=slabitz.ZSTD,
                      geom=geom, err=err, stream=stream)
    dec.encode_device(frames_dev, dst_dev, chunk_offs=offs_dev,
                      codec=slabitz.ZSTD, nframes=n, stream=stream)
"""

from __future__ import absolute_import, division, print_function

import collections
import ctypes
import functools
import numbers
import os
import struct

import numpy as np

from . import _lib

__version__ = "v0.0.2dev0"

LZ4 = _lib.SBZ_CODEC_LZ4
ZSTD = _lib.SBZ_CODEC_ZSTD
DEFAULT_BLOCK_BYTES = 8192

_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_ZSTD_READ_SLACK = 64  # bytes the zstd decoder may read past the input (include/slabitz.h)
_CHUNK_DTYPE = np.dtype([("offs", "<u8"), ("size", "<u8")])

Geom = collections.namedtuple("Geom", ("elem_size", "chunk_bytes", "block_bytes"))

_cu_mod = None


def _cu():
    """Import the CUDA driver backend lazily so CPU-only helpers need no GPU."""
    global _cu_mod
    if _cu_mod is None:
        from . import _backend_drv

        _cu_mod = _backend_drv
    return _cu_mod


class SlabitzError(RuntimeError):
    """Base exception for slabitz errors.

    `call`: raised by wait() or query(), the failing call's position among the
    calls queued on the Decoder since the last wait (decode, decode_device and
    encode_device each count), from 0; None when the error came from no single
    call's per-chunk status."""

    call = None


class _ChunkError(SlabitzError):
    """An error with per-chunk status: `indices` of the chunks that failed in the
    call, `codes` the call's whole int32 status array (None if not read)."""

    def __init__(self, message, indices=(), codes=None):
        super(_ChunkError, self).__init__(message)
        self.indices = tuple(int(i) for i in indices)
        self.codes = codes


class CorruptChunk(_ChunkError):
    """One or more compressed chunks are corrupt or truncated."""


class Unsupported(_ChunkError):
    """Valid compressed data uses a feature not supported by slabitz."""


class LimitError(_ChunkError):
    """Input or output exceeds decoder limits."""


def _decode_str(s):
    if s is None:
        return ""
    if isinstance(s, bytes):
        return s.decode("utf-8", "replace")
    return s


def version():
    """Return the slabitz C library version string."""
    return _decode_str(_lib.load_library().sbz_version())


def encode_bound(elem_size, block_bytes, nframes, frame_bytes):
    """Return worst-case compressed output buffer size in bytes for `nframes`."""
    if not isinstance(elem_size, (numbers.Integral, np.integer)):
        elem_size = np.dtype(elem_size).itemsize
    elem_i = int(elem_size)
    blk_i = int(block_bytes)
    nf_i = int(nframes)
    fb_i = int(frame_bytes)
    if elem_i not in (1, 2, 4, 8):
        raise ValueError("elem_size must be 1, 2, 4, or 8, got %d" % elem_i)
    if blk_i <= 0 or blk_i > 0xFFFFFFFF:
        raise ValueError("block_bytes out of range: %d" % blk_i)
    if nf_i <= 0 or nf_i > 0xFFFFFFFF:
        raise ValueError("nframes out of range: %d" % nf_i)
    if fb_i <= 0:
        raise ValueError("frame_bytes must be > 0, got %d" % fb_i)
    lib = _lib.load_library()
    res = int(lib.sbz_bshuf_encode_bound(elem_i, blk_i, nf_i, fb_i))
    if res == 0:
        raise ValueError("invalid encode_bound arguments (elem_size=%d, block_bytes=%d, nframes=%d, frame_bytes=%d)" % (elem_i, blk_i, nf_i, fb_i))
    return res


def _as_u8_view(buf):
    """Return a flat uint8 memoryview/ndarray without copying."""
    if isinstance(buf, np.ndarray):
        arr = np.ascontiguousarray(buf).reshape(-1).view(np.uint8)
        return arr
    return np.frombuffer(buf, np.uint8)


def codec_of_chunk(buf):
    """Detect LZ4 or ZSTD from a bitshuffle chunk's first block payload magic."""
    mv = memoryview(_as_u8_view(buf))
    if len(mv) < 16:
        raise ValueError("chunk shorter than 16 bytes (%d)" % len(mv))
    cs = struct.unpack_from(">I", mv, 12)[0]
    if cs == 0 or 16 + cs > len(mv):
        raise ValueError("invalid first block length %d in %d-byte chunk" % (cs, len(mv)))
    if len(mv) >= 20 and mv[16:20].tobytes() == _ZSTD_MAGIC:  # bytes(mv) is str(mv) on 2.7
        return ZSTD
    return LZ4


def geom_from_chunk(buf, dtype):
    """Read uniform bitshuffle geometry (elem_size, chunk_bytes, block_bytes) from a chunk."""
    mv = memoryview(_as_u8_view(buf))
    if len(mv) < 12:
        raise ValueError("chunk shorter than 12-byte header (%d)" % len(mv))
    total, block_bytes = struct.unpack_from(">QI", mv, 0)
    if block_bytes == 0:
        block_bytes = DEFAULT_BLOCK_BYTES
    elem_size = int(np.dtype(dtype).itemsize)
    if elem_size not in (1, 2, 4, 8):
        raise ValueError("element size must be 1, 2, 4 or 8 bytes, got %d" % elem_size)
    if total % elem_size:
        raise ValueError("chunk bytes %d not a multiple of elem_size %d" % (total, elem_size))
    if block_bytes % elem_size or (block_bytes // elem_size) % 8:
        raise ValueError(
            "block_bytes %d not a multiple of 8 * elem_size (%d)" % (block_bytes, elem_size)
        )
    return Geom(elem_size, int(total), int(block_bytes))


def _default_block_bytes(codec):
    """encode's block size when block_bytes is None (pac's defaults)."""
    return 57344 if codec == LZ4 else 253952


def _coerce_codec(codec):
    if codec == LZ4 or codec == "lz4":
        return LZ4
    if codec == ZSTD or codec == "zstd":
        return ZSTD
    raise ValueError("codec must be slabitz.LZ4, slabitz.ZSTD, 'lz4', or 'zstd' (got %r)" % (codec,))


def _coerce_geom(geom):
    """A ctypes sbz_bshuf_geom, range-checked first (ctypes would wrap a negative or
    oversized value silently)."""
    if isinstance(geom, _lib.Geom):
        vals = (geom.elemSize, geom.chunkBytes, geom.blockBytes)
    elif isinstance(geom, Geom) or len(geom) == 3:
        vals = tuple(int(v) for v in geom)
    else:
        raise TypeError("geom must be a Geom or (elem_size, chunk_bytes, block_bytes) tuple")
    elem, chunk, block = vals
    if elem not in (1, 2, 4, 8):
        raise ValueError("geom elem_size must be 1, 2, 4 or 8, got %d" % elem)
    if chunk < 0 or chunk > 0xFFFFFFFF:
        raise ValueError("geom chunk_bytes must be in 0..2**32-1, got %d" % chunk)
    if block <= 0 or block > 0xFFFFFFFF:
        raise ValueError("geom block_bytes must be in 1..2**32-1, got %d" % block)
    return _lib.Geom(elem, chunk, block)


def _alloc_on_stream(cu, shape, dtype, c_stream, stream_obj=None):
    """Allocate a device ndarray on `c_stream`, retaining `stream_obj` if recorded."""
    shape_t = tuple(int(s) for s in (shape if isinstance(shape, (tuple, list)) else (shape,)))
    dt = np.dtype(dtype)
    n = int(np.prod(shape_t, dtype=np.int64)) * dt.itemsize
    arr = cu.ndarray(shape_t, dt, cu._Alloc(n, c_stream))
    if c_stream is not None:
        # also for a raw handle: with several calls in flight, the block must not go
        # back to the pool before the work queued on this stream is done
        arr.record_stream(c_stream)
        if stream_obj is not None:
            arr._alloc._stream_ref = stream_obj
    return arr


def _check_dev_ordinal(cu, dev, ptr, name):
    """Verify a non-null device pointer belongs to `dev` (when driver supports it)."""
    if not ptr:
        return
    d = ctypes.c_int()
    if cu.cuPointerGetAttribute(ctypes.byref(d), cu.CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, int(ptr)) == 0:
        if d.value != dev:
            raise ValueError("%s is on GPU %d, this Decoder is on GPU %d" % (name, d.value, dev))


def _cai_ptr_nbytes(obj, name, writable=False, cu=None, dev=None, c_stream=None):
    """Extract (device_ptr, nbytes) from __cuda_array_interface__, checking device and stream."""
    cai = getattr(obj, "__cuda_array_interface__", None)
    if cai is None:
        raise TypeError("%s must implement __cuda_array_interface__" % name)
    shape = tuple(int(s) for s in cai["shape"])
    dt = np.dtype(cai["typestr"])
    strides = cai.get("strides")
    if strides is not None:
        expected = tuple(
            int(np.prod(shape[k + 1 :], dtype=np.int64)) * dt.itemsize
            for k in range(len(shape))
        )
        if tuple(int(s) for s in strides) != expected:
            raise ValueError("%s must be C-contiguous" % name)
    data = cai["data"]
    if writable and data[1]:
        raise ValueError("%s is read-only" % name)
    ptr = int(data[0])
    if cu is not None and dev is not None and ptr != 0:
        _check_dev_ordinal(cu, dev, ptr, name)
    cai_stream = cai.get("stream")
    if cu is not None and cai_stream is not None and int(cai_stream) != 0:
        s_val = int(cai_stream)
        prod_stream = None if s_val == 1 else cu._P(s_val)
        cons_h = c_stream.value if hasattr(c_stream, "value") else int(c_stream or 0)
        prod_h = 0 if prod_stream is None else s_val
        if prod_h != cons_h:
            cu._wait(c_stream, prod_stream)
    nbytes = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
    return ptr, nbytes


def _raise_rc(rc, msg, indices=(), codes=None, call=None):
    if rc == _lib.SBZ_ERR_ARGS:
        raise ValueError(msg)
    cls = {_lib.SBZ_ERR_CORRUPT: CorruptChunk, _lib.SBZ_ERR_UNSUPPORTED: Unsupported,
           _lib.SBZ_ERR_LIMIT: LimitError}.get(rc)
    if cls is not None:
        exc = cls(msg, indices=indices, codes=codes)
    else:
        exc = SlabitzError("%s (rc=%d)" % (msg, rc))
    exc.call = call
    raise exc


def _on_device(method):
    """Run a Decoder method with the Decoder's device current; the caller's current
    context (or none) is current again afterwards, also on an exception."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._cu.device(self._dev):
            return method(self, *args, **kwargs)

    return wrapper


class Decoder(object):
    """Non-blocking GPU decoder and encoder for bitshuffle-LZ4 and bitshuffle-zstd chunks.

    `device` is a CUDA device ordinal (None: the current context's device, or 0).
    Every method runs with that device's primary context current and leaves the
    calling thread's current context as it found it."""

    def __init__(self, device=0, kernel_dir=None):
        cu = _cu()
        self._cu = cu
        self._ctx = None
        self._dev = cu.current_device() if device is None else int(device)
        with cu.device(self._dev):
            self._init(kernel_dir)

    def _init(self, kernel_dir):
        self._lib = _lib.load_library()

        kdir = kernel_dir
        if kdir is None and not os.environ.get("SLABITZ_KERNEL_DIR"):
            libdir = os.path.dirname(os.path.abspath(self._lib.path))
            if os.path.isfile(os.path.join(libdir, "kernels", "sbz_kernels.id")):
                kdir = None
            elif os.path.isfile(os.path.join(libdir, "sbz_kernels.id")):
                kdir = libdir

        kdir_arg = None
        if kdir is not None:
            kdir_arg = kdir if isinstance(kdir, bytes) else str(kdir).encode("utf-8")

        errbuf = ctypes.create_string_buffer(512)
        self._ctx = self._lib.sbz_ctx_create(self._dev, kdir_arg, errbuf, ctypes.sizeof(errbuf))
        if not self._ctx:
            raise SlabitzError(
                "sbz_ctx_create(device=%d) failed: %s"
                % (self._dev, _decode_str(errbuf.value))
            )
        ctx_dev = int(self._lib.sbz_ctx_device(self._ctx))
        if ctx_dev != self._dev:  # the primary context of self._dev is current here
            self._lib.sbz_ctx_destroy(self._ctx)
            self._ctx = None
            raise SlabitzError("sbz_ctx_create(device=%d) gave a context on device %d"
                               % (self._dev, ctx_dev))

        self._chunks_buf = None
        self._chunks_cap = 0

        # Several calls may be in flight: every call queued since the last wait keeps
        # its inputs, outputs and err array here until the wait (the C library may decode a call again from
        # its inputs inside sbz_ctx_wait). Entries: (objects to keep, err_ptr, n).
        self._pending = []
        self._pinned_free = []  # page-locked upload buffers, reused after a wait
        # (pinned, device) input buffers of decode() calls that failed after their
        # upload was queued: kept, not reused, until the next wait
        self._held = []

    @property
    def device(self):
        """The CUDA device ordinal of the C context (sbz_ctx_device)."""
        return self._dev

    @property
    def alloc_count(self):
        """Total device memory allocations performed by the underlying C context."""
        if not self._ctx:
            return 0
        return int(self._lib.sbz_ctx_alloc_count(self._ctx))

    def _ensure_chunks(self, n):
        if n > self._chunks_cap:
            cap = max(n, self._chunks_cap * 2 if self._chunks_cap else 16)
            self._chunks_buf = np.empty(cap, dtype=_CHUNK_DTYPE)
            self._chunks_cap = cap
        return self._chunks_buf

    def _ctx_err(self):
        return _decode_str(self._lib.sbz_ctx_error(self._ctx))

    @_on_device
    def decode_device(
        self,
        src,
        offsets,
        lengths,
        out,
        codec=None,
        geom=None,
        stride=None,
        err=None,
        stream=None,
    ):
        """Queue decode of chunks already in GPU memory without syncing or hot-path allocs.

        `src` is a device array (__cuda_array_interface__) holding the chunks at
        `offsets` (bytes) with `lengths`. For ZSTD the decoder may read up to 64
        bytes past the last chunk: `src` must hold at least
        max(offsets + lengths) + 64 bytes, else ValueError."""
        if not self._ctx:
            raise SlabitzError("Decoder is closed")
        if codec is None:
            raise ValueError("codec is required for decode_device")
        if geom is None:
            raise ValueError("geom is required for decode_device")

        c_codec = _coerce_codec(codec)
        c_geom = _coerce_geom(geom)

        cu = self._cu

        stream_h = cu._stream_handle(stream)
        c_stream = ctypes.c_void_p(stream_h) if stream_h else None

        src_ptr, _src_bytes = _cai_ptr_nbytes(
            src, "src", writable=False, cu=cu, dev=self._dev, c_stream=c_stream
        )
        dst_ptr, dst_cap = _cai_ptr_nbytes(
            out, "out", writable=True, cu=cu, dev=self._dev, c_stream=c_stream
        )

        offs_raw = np.asarray(offsets)
        lens_raw = np.asarray(lengths)
        if np.any(offs_raw < 0) or np.any(lens_raw < 0):
            raise ValueError("offsets and lengths must be non-negative")
        offs = np.asarray(offs_raw, dtype=np.uint64).ravel()
        lens = np.asarray(lens_raw, dtype=np.uint64).ravel()
        if offs.shape[0] != lens.shape[0]:
            raise ValueError(
                "offsets (%d) and lengths (%d) must have the same length"
                % (offs.shape[0], lens.shape[0])
            )
        n = int(offs.shape[0])
        if n > 0 and (np.any(offs > _src_bytes) or np.any(lens > _src_bytes - offs)):
            raise ValueError("chunk span exceeds src buffer (%d bytes)" % _src_bytes)
        if n > 0 and c_codec == ZSTD:
            need = int((offs + lens).max()) + _ZSTD_READ_SLACK
            if _src_bytes < need:
                raise ValueError(
                    "src (%d bytes) must extend %d bytes past the last zstd chunk (%d bytes "
                    "needed): the decoder reads up to %d bytes ahead"
                    % (_src_bytes, _ZSTD_READ_SLACK, need, _ZSTD_READ_SLACK))

        err_ptr = 0
        if err is not None:
            err_ptr, err_bytes = _cai_ptr_nbytes(
                err, "err", writable=True, cu=cu, dev=self._dev, c_stream=c_stream
            )
            err_dt = np.dtype(err.__cuda_array_interface__["typestr"])
            if err_dt != np.int32:
                raise ValueError("err must have dtype int32, got %s" % err_dt)
            if err_bytes < n * 4:
                raise ValueError("err buffer (%d bytes) smaller than %d int32s" % (err_bytes, n))

        if n == 0:
            return err

        cbuf = self._ensure_chunks(n)
        cbuf["offs"][:n] = offs
        cbuf["size"][:n] = lens
        c_chunks = cbuf.ctypes.data_as(ctypes.POINTER(_lib.Chunk))

        stride_bytes = 0 if stride is None else int(stride)

        rc = self._lib.sbz_bshuf_decode_device(
            self._ctx,
            c_codec,
            ctypes.byref(c_geom),
            src_ptr,
            c_chunks,
            n,
            dst_ptr,
            stride_bytes,
            dst_cap,
            err_ptr,
            c_stream,
        )
        if rc != _lib.SBZ_OK:
            _raise_rc(rc, self._ctx_err() or "sbz_bshuf_decode_device failed")

        self._pending.append(((src, out, err), err_ptr, n))
        return err

    @_on_device
    def decode(
        self,
        chunks,
        codec,
        dtype,
        shape,
        stream=None,
        out=None,
        offsets=None,
        lengths=None,
    ):
        """Upload host chunks via pinned staging and queue GPU decode onto `stream`.

        `chunks` is a sequence (list or tuple) of bytes-like chunks, or a single
        buffer with the `offsets` and `lengths` arguments. Returns `(out, err)`
        device arrays without synchronizing.

        Changed in v0.0.2: a 3-tuple `(buf, offsets, lengths)` is no longer read as
        a buffer and its spans: like any tuple, it is three chunks.
        """
        if not self._ctx:
            raise SlabitzError("Decoder is closed")

        cu = self._cu

        if offsets is not None or lengths is not None:
            if offsets is None or lengths is None:
                raise ValueError("both offsets and lengths must be provided together")
            buf_view = _as_u8_view(chunks)
            offs_arr = np.asarray(offsets, dtype=np.int64).ravel()
            lens_arr = np.asarray(lengths, dtype=np.int64).ravel()
            if offs_arr.shape[0] != lens_arr.shape[0]:
                raise ValueError("offsets and lengths must have the same length")
            views = []
            for o, l in zip(offs_arr, lens_arr):
                o_i, l_i = int(o), int(l)
                if o_i < 0 or l_i < 0 or o_i + l_i > buf_view.size:
                    raise ValueError("chunk slice [%d:%d] out of range (%d)" % (o_i, o_i + l_i, buf_view.size))
                views.append(buf_view[o_i : o_i + l_i])
        else:
            views = [_as_u8_view(c) for c in chunks]

        n = len(views)
        if n == 0:
            raise ValueError("chunks must not be empty")

        dt = np.dtype(dtype)
        frame_shape = tuple(int(s) for s in shape)
        frame_elems = int(np.prod(frame_shape, dtype=np.int64))
        frame_bytes = frame_elems * dt.itemsize

        if codec is None:
            for v in views:
                if v.size >= 20:
                    try:
                        codec = codec_of_chunk(v)
                        break
                    except ValueError:
                        pass
            if codec is None:
                raise ValueError("cannot infer codec from chunks")
        c_codec = _coerce_codec(codec)

        if stream is None:
            stream_obj = getattr(cu._tls, "stream", None)
            stream_h = cu._stream_handle(stream_obj)
        else:
            stream_obj = None if isinstance(stream, (numbers.Integral, np.integer, ctypes.c_void_p)) else stream
            stream_h = cu._stream_handle(stream)
        c_stream = ctypes.c_void_p(stream_h) if stream_h else None

        lens = np.array([int(v.size) for v in views], dtype=np.uint64)
        ends = np.cumsum(lens)
        offs = ends - lens
        total_bytes = int(ends[-1])

        # every chunk must decode to one frame of `shape`; the output is laid out
        # with that stride
        for i, v in enumerate(views):
            if v.size < 12:
                continue
            tot_i = struct.unpack_from(">Q", memoryview(v), 0)[0]
            if tot_i != frame_bytes:
                raise ValueError(
                    "chunk %d decodes to %d bytes, not one frame of shape %s %s (%d bytes)"
                    % (i, tot_i, frame_shape, dt.name, frame_bytes))

        # every check of the caller's arguments comes before the upload is queued
        if out is None:
            out = _alloc_on_stream(cu, (n,) + frame_shape, dt, c_stream, stream_obj=stream_obj)
            dst_ptr, dst_cap = out.ptr, out.nbytes
        else:
            dst_ptr, dst_cap = _cai_ptr_nbytes(
                out, "out", writable=True, cu=cu, dev=self._dev, c_stream=c_stream
            )
            need = n * frame_bytes
            if dst_cap < need:
                raise ValueError("out (%d bytes) smaller than %d frames (%d bytes)" % (dst_cap, n, need))

        err = _alloc_on_stream(cu, (n,), np.int32, c_stream, stream_obj=stream_obj)
        err_ptr = err.ptr

        h_slab = self._take_pinned(total_bytes)
        if total_bytes > 0:
            dst_arr = np.frombuffer(h_slab, np.uint8, total_bytes)
            for v, o, l in zip(views, offs, lens):
                o_i, l_i = int(o), int(l)
                if l_i:
                    dst_arr[o_i : o_i + l_i] = v

        # this call's own device copy of the input, kept until the wait; 64 bytes of
        # read slack behind it (include/slabitz.h)
        d_slab = _alloc_on_stream(cu, (total_bytes + _ZSTD_READ_SLACK,), np.uint8, c_stream)
        if total_bytes > 0:
            cu._check(
                cu.cuMemcpyHtoDAsync(
                    d_slab.ptr, ctypes.addressof(h_slab), total_bytes, c_stream
                )
            )
        try:
            self._queue_decode(c_codec, dt, frame_bytes, views, offs, lens, n, d_slab, h_slab,
                               total_bytes, dst_ptr, dst_cap, err_ptr, c_stream)
        except Exception:
            # the queued upload may still read h_slab: it is not freed (nor reused)
            # before the next wait
            self._held.append((h_slab, d_slab))
            raise
        self._pending.append(((h_slab, d_slab, out, err, views), err_ptr, n))
        return out, err

    def _queue_decode(self, c_codec, dt, frame_bytes, views, offs, lens, n, d_slab, h_slab,
                      total_bytes, dst_ptr, dst_cap, err_ptr, c_stream):
        """decode(): the C call, once the upload is queued."""
        cbuf = self._ensure_chunks(n)
        cbuf["offs"][:n] = offs
        cbuf["size"][:n] = lens
        c_chunks = cbuf.ctypes.data_as(ctypes.POINTER(_lib.Chunk))

        # Inspect 12-byte headers: if all valid headers match frame_bytes and share
        # a single block_bytes, use the device-walk path so corrupt chunks flag
        # err[i] without aborting valid neighbours in the batch.
        block_bytes_set = set()
        walk_on_device = True
        for v in views:
            if v.size < 12:
                continue
            tot_i, bb_i = struct.unpack_from(">QI", memoryview(v), 0)
            if bb_i == 0:
                bb_i = DEFAULT_BLOCK_BYTES
            block_bytes_set.add(int(bb_i))
            if len(block_bytes_set) > 1:
                walk_on_device = False
                break

        if walk_on_device and len(block_bytes_set) == 1:
            bb = next(iter(block_bytes_set))
            c_geom = _lib.Geom(dt.itemsize, frame_bytes, bb)
            rc = self._lib.sbz_bshuf_decode_device(
                self._ctx,
                c_codec,
                ctypes.byref(c_geom),
                d_slab.ptr,
                c_chunks,
                n,
                dst_ptr,
                0,
                dst_cap,
                err_ptr,
                c_stream,
            )
            if rc != _lib.SBZ_OK:
                _raise_rc(rc, self._ctx_err() or "sbz_bshuf_decode_device failed")
        else:
            h_ptr = ctypes.addressof(h_slab) if total_bytes > 0 else 0
            rc = self._lib.sbz_bshuf_decode(
                self._ctx,
                c_codec,
                dt.itemsize,
                h_ptr,
                d_slab.ptr,
                c_chunks,
                n,
                dst_ptr,
                frame_bytes,
                dst_cap,
                err_ptr,
                c_stream,
            )
            if rc != _lib.SBZ_OK:
                _raise_rc(rc, self._ctx_err() or "sbz_bshuf_decode failed")

    @_on_device
    def encode_device(
        self,
        src,
        dst,
        chunk_offs=None,
        codec=ZSTD,
        elem_size=None,
        block_bytes=None,
        nframes=1,
        frame_bytes=None,
        stream=None,
        dst_capacity=None,
    ):
        """Queue GPU bitshuffle-LZ4 or -ZSTD encode of `nframes` device frames without syncing.

        `elem_size` is the size in bytes of one element of the data being
        compressed, the unit bitshuffle transposes. By default it is the itemsize
        of `src`'s dtype, which is right only if that dtype is the data's: for a
        uint8 view of uint16 frames, pass elem_size=2. It is required when `src`
        is a raw pointer. `block_bytes=None` takes the default (57344 for LZ4,
        253952 for ZSTD); 0 or a negative value is a ValueError."""
        if not self._ctx:
            raise SlabitzError("Decoder is closed")

        c_codec = _coerce_codec(codec)
        if block_bytes is None:
            block_bytes = _default_block_bytes(c_codec)
        blk_i = int(block_bytes)
        if blk_i <= 0 or blk_i > 0xFFFFFFFF:
            raise ValueError("block_bytes out of range: %d" % blk_i)

        nframes_i = int(nframes)
        if nframes_i <= 0 or nframes_i > 0xFFFFFFFF:
            raise ValueError("nframes out of range: %d" % nframes_i)

        cu = self._cu
        stream_h = cu._stream_handle(stream)
        c_stream = ctypes.c_void_p(stream_h) if stream_h else None

        if isinstance(src, (numbers.Integral, np.integer)):
            src_ptr = int(src)
            _check_dev_ordinal(cu, self._dev, src_ptr, "src")
            if elem_size is None or frame_bytes is None:
                raise ValueError("elem_size and frame_bytes are required when src is a raw pointer")
            fb_i = int(frame_bytes)
            if fb_i <= 0:
                raise ValueError("frame_bytes must be > 0, got %d" % fb_i)
        else:
            src_ptr, src_bytes = _cai_ptr_nbytes(
                src, "src", writable=False, cu=cu, dev=self._dev, c_stream=c_stream
            )
            if elem_size is None:
                elem_size = np.dtype(src.__cuda_array_interface__["typestr"]).itemsize
            if frame_bytes is None:
                if (src_bytes % nframes_i) != 0:
                    raise ValueError("src bytes (%d) not divisible by nframes (%d)" % (src_bytes, nframes_i))
                fb_i = src_bytes // nframes_i
            else:
                fb_i = int(frame_bytes)
            if fb_i <= 0:
                raise ValueError("frame_bytes must be > 0, got %d" % fb_i)
            if src_bytes < nframes_i * fb_i:
                raise ValueError("src (%d bytes) smaller than %d frames * %d bytes" % (src_bytes, nframes_i, fb_i))

        if isinstance(dst, (numbers.Integral, np.integer)):
            dst_ptr = int(dst)
            _check_dev_ordinal(cu, self._dev, dst_ptr, "dst")
            if dst_capacity is None or int(dst_capacity) <= 0:
                raise ValueError("dst_capacity > 0 is required when dst is a raw pointer")
            dst_cap = int(dst_capacity)
        else:
            dst_ptr, dst_cap = _cai_ptr_nbytes(
                dst, "dst", writable=True, cu=cu, dev=self._dev, c_stream=c_stream
            )
            if dst_capacity is not None:
                req_cap = int(dst_capacity)
                if req_cap <= 0 or req_cap > dst_cap:
                    raise ValueError("dst_capacity (%d) out of range for dst (%d bytes)" % (req_cap, dst_cap))
                dst_cap = req_cap

        if chunk_offs is None:
            offs_ptr = 0
        elif isinstance(chunk_offs, (numbers.Integral, np.integer)):
            offs_ptr = int(chunk_offs)
            _check_dev_ordinal(cu, self._dev, offs_ptr, "chunk_offs")
        else:
            offs_ptr, offs_bytes = _cai_ptr_nbytes(
                chunk_offs, "chunk_offs", writable=True, cu=cu, dev=self._dev, c_stream=c_stream
            )
            offs_dt = np.dtype(chunk_offs.__cuda_array_interface__["typestr"])
            if offs_dt != np.uint64:
                raise ValueError("chunk_offs must have dtype uint64, got %s" % offs_dt)
            if offs_bytes < (nframes_i + 1) * 8:
                raise ValueError("chunk_offs (%d bytes) smaller than %d uint64s" % (offs_bytes, nframes_i + 1))

        rc = self._lib.sbz_bshuf_encode_device(
            self._ctx,
            c_codec,
            int(elem_size),
            blk_i,
            src_ptr,
            nframes_i,
            fb_i,
            dst_ptr,
            int(dst_cap),
            offs_ptr,
            c_stream,
        )
        if rc != _lib.SBZ_OK:
            _raise_rc(rc, self._ctx_err() or "sbz_bshuf_encode_device failed")

        self._pending.append(((src, dst, chunk_offs), 0, 0))

    @_on_device
    def encode(self, frames, codec=ZSTD, block_bytes=None):
        """Encode a numpy array (or sequence of same-shape/dtype arrays) into bitshuffle chunk bytes.

        `block_bytes=None` takes the default (57344 for LZ4, 253952 for ZSTD)."""
        if not self._ctx:
            raise SlabitzError("Decoder is closed")

        if isinstance(frames, (bytes, bytearray, memoryview, str)):
            raise TypeError("frames must be an ndarray or a sequence of ndarrays, not %s" % type(frames).__name__)

        single = isinstance(frames, np.ndarray)
        if single:
            arrs = [np.ascontiguousarray(frames)]
        else:
            items = list(frames)
            if not items:
                raise ValueError("frames must not be empty")
            for f in items:
                if not isinstance(f, np.ndarray):
                    raise TypeError("each frame must be a numpy.ndarray, got %s" % type(f).__name__)
            arrs = [np.ascontiguousarray(f) for f in items]
        dt = arrs[0].dtype
        fb = arrs[0].nbytes
        if any(a.dtype != dt or a.nbytes != fb for a in arrs):
            raise ValueError("all frames in a batch must have the same dtype and byte size")

        c_codec = _coerce_codec(codec)
        if block_bytes is None:
            block_bytes = _default_block_bytes(c_codec)

        nframes = len(arrs)
        bound = encode_bound(dt.itemsize, block_bytes, nframes, fb)
        cu = self._cu
        c_stream = cu._current_stream()

        d_src = _alloc_on_stream(cu, (max(nframes * fb, 4),), np.uint8, c_stream)
        d_dst = _alloc_on_stream(cu, (max(bound, 16),), np.uint8, c_stream)
        d_offs = _alloc_on_stream(cu, (nframes + 1,), np.uint64, c_stream)
        raw = np.frombuffer(b"".join(a.tobytes() for a in arrs), dtype=np.uint8)
        cu._check(cu.cuMemcpyHtoDAsync(d_src.ptr, raw.ctypes.data, raw.nbytes, c_stream))
        self.encode_device(
            d_src.ptr,
            d_dst.ptr,
            chunk_offs=d_offs.ptr,
            codec=c_codec,
            elem_size=dt.itemsize,
            block_bytes=block_bytes,
            nframes=nframes,
            frame_bytes=fb,
            stream=c_stream,
            dst_capacity=bound,
        )
        self.wait()

        offs = [int(x) for x in d_offs.get()]
        total_out = offs[nframes]
        # only the bytes written come back, not the worst-case bound
        blob = d_dst[:total_out].get().tobytes() if total_out > 0 else b""
        chunks = [blob[offs[i] : offs[i + 1]] for i in range(nframes)]
        return chunks[0] if single else chunks

    def _take_pinned(self, nbytes):
        """A page-locked upload buffer of at least nbytes, not used by a pending call."""
        best = None
        for i, b in enumerate(self._pinned_free):
            if len(b) >= nbytes and (best is None or len(b) < len(self._pinned_free[best])):
                best = i
        if best is not None:
            return self._pinned_free.pop(best)
        return self._cu.pinned(max(int(nbytes), 4096))

    def _release_pending(self):
        """After a wait: every queued call is done; reuse the upload buffers."""
        for keep in [p[0] for p in self._pending] + self._held:
            if keep and isinstance(keep[0], ctypes.Array):
                self._pinned_free.append(keep[0])
        self._pending = []
        self._held = []
        self._pinned_free.sort(key=len)
        del self._pinned_free[:-4]  # keep the 4 largest

    @_on_device
    def _raise_wait_error(self, rc):
        msg = self._ctx_err() or ("slabitz wait failed (rc=%d)" % rc)
        if rc in (_lib.SBZ_ERR_CORRUPT, _lib.SBZ_ERR_UNSUPPORTED, _lib.SBZ_ERR_LIMIT):
            cu = self._cu
            for call, (_keep, err_ptr, n) in enumerate(self._pending):
                if not err_ptr or n <= 0:
                    continue
                host_err = np.empty(n, dtype=np.int32)
                cu._check(cu.cuMemcpyDtoHAsync(host_err.ctypes.data, err_ptr, n * 4, None))
                cu._check(cu.cuStreamSynchronize(None))
                bad = [int(i) for i in np.flatnonzero(host_err != 0)]
                if bad:
                    _raise_rc(rc, msg, indices=bad, codes=host_err, call=call)
        _raise_rc(rc, msg)

    @_on_device
    def wait(self):
        """Wait for every call queued on this Decoder since the last wait; raise on error.

        Until it returns, the inputs of the queued calls are kept alive by the
        Decoder; the arrays it returned (out, err) are complete only after it."""
        if not self._ctx:
            raise SlabitzError("Decoder is closed")
        rc = self._lib.sbz_ctx_wait(self._ctx)
        try:
            if rc != _lib.SBZ_OK:
                self._raise_wait_error(rc)
        finally:
            self._release_pending()

    @_on_device
    def query(self):
        """Non-blocking check: True if complete, False if busy; raises on error."""
        if not self._ctx:
            raise SlabitzError("Decoder is closed")
        rc = self._lib.sbz_ctx_query(self._ctx)
        if rc == _lib.SBZ_ERR_BUSY:
            return False
        try:
            if rc != _lib.SBZ_OK:
                self._raise_wait_error(rc)
        finally:
            self._release_pending()
        return True

    def close(self):
        """Release the underlying C context and pinned staging events."""
        if getattr(self, "_ctx", None):
            lib = getattr(self, "_lib", None)
            if lib is not None:
                try:
                    with self._cu.device(self._dev):
                        lib.sbz_ctx_destroy(self._ctx)
                except Exception:
                    try:  # interpreter shutdown: the driver bindings may be gone
                        lib.sbz_ctx_destroy(self._ctx)
                    except Exception:
                        pass
            self._ctx = None
        # sbz_ctx_destroy waited for the queued work: the inputs may go
        self._pending = []
        self._held = []
        self._pinned_free = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "__version__",
    "LZ4",
    "ZSTD",
    "DEFAULT_BLOCK_BYTES",
    "Geom",
    "SlabitzError",
    "CorruptChunk",
    "Unsupported",
    "LimitError",
    "Decoder",
    "version",
    "encode_bound",
    "codec_of_chunk",
    "geom_from_chunk",
]
