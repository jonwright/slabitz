"""GPU decoder and encoder for bitshuffle HDF5 chunks (filter 32008).

Bitshuffle-LZ4, bitshuffle-zstd and bitshuffle alone, on NVIDIA GPUs.

From and to host memory::

    with slabitz.Codec(device=0) as codec:
        chunk = codec.encode(frame, codec=slabitz.ZSTD)
        out, err = codec.decode([chunk], slabitz.ZSTD, frame.dtype, frame.shape)
        codec.wait()
        frame2 = out.get()[0]

Between buffers already on the GPU, on the caller's CUDA stream, with no wait and no
allocation once warm::

    codec.decode_device(src, offsets, lengths, out, codec=slabitz.ZSTD,
                        geom=geom, err=err, stream=stream)
    codec.encode_device(frames_dev, dst_dev, chunk_offs=offs_dev,
                        codec=slabitz.ZSTD, nframes=n, stream=stream)

`slabitz.cuda` has device arrays and streams for programs without cupy or torch.
"""

from __future__ import absolute_import, division, print_function

import collections
import ctypes
import functools
import numbers
import operator
import os
import struct
import weakref

import numpy as np

from . import _lib
from ._errors import (
    CorruptChunk,
    CudaError,
    LimitError,
    NoDevice,
    OutOfMemory,
    SlabitzError,
    Unsupported,
)

__version__ = "0.0.2.dev0"

LZ4 = _lib.SBZ_CODEC_LZ4
ZSTD = _lib.SBZ_CODEC_ZSTD
BITSHUFFLE = _lib.SBZ_CODEC_BITSHUFFLE  # not compressed: filter 32008 with cd_values[4] = 0

# bitshuffle's block size when the filter parameters say 0 (elements of 1, 2, 4 or 8 bytes)
DEFAULT_BLOCK_BYTES = 8192
# what encode() and encode_device() use for block_bytes=None
ENCODE_BLOCK_BYTES = {LZ4: 57344, ZSTD: 253952, BITSHUFFLE: DEFAULT_BLOCK_BYTES}
_CODEC_NAMES = {"lz4": LZ4, "zstd": ZSTD, "bitshuffle": BITSHUFFLE}

_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_ZSTD_READ_SLACK = 64  # bytes the zstd decoder may read past the input (include/slabitz.h)
_CHUNK_DTYPE = np.dtype([("offs", "<u8"), ("size", "<u8")])

Geom = collections.namedtuple("Geom", ("elem_size", "chunk_bytes", "block_bytes"))

# One bitshuffle block of a zigzag chunk (experimental): its centre, and 1 to map its
# elements or 0 to leave them (sbz_block_center in include/slabitz.h)
BLOCK_CENTER = np.dtype([("center", "<u8"), ("zigzag", "<u4"), ("reserved", "<u4")])
# one block of encode_sparse (sbz_sparse_block in include/slabitz.h); `mode` is a sum of
# BLOCK_ZSTD, BLOCK_BITSHUFFLE, BLOCK_ZIGZAG and BLOCK_SPARSE
SPARSE_BLOCK = np.dtype([("offs", "<u8"), ("background", "<u8"), ("bytes", "<u4"), ("mode", "<u4"),
                         ("events", "<u4"), ("elems", "<u4")])
BLOCK_ZSTD, BLOCK_BITSHUFFLE, BLOCK_ZIGZAG, BLOCK_SPARSE = 1, 2, 4, 8
SPARSE_BLOCK_BYTES = 253952  # what encode_sparse uses for block_bytes=None

_cu_mod = None


def _cu():
    """Import the CUDA driver backend lazily so CPU-only helpers need no GPU."""
    global _cu_mod
    if _cu_mod is None:
        from . import _backend_drv

        _cu_mod = _backend_drv
    return _cu_mod


def _decode_str(s):
    if s is None:
        return ""
    if isinstance(s, bytes):
        return s.decode("utf-8", "replace")
    return s


def version():
    """Return the slabitz C library version string."""
    return _decode_str(_lib.load_library().sbz_version())


def _encode_shape(elem_size, block_bytes, nframes, frame_bytes):
    """The four sizes as checked ints (elem_size may be a dtype)."""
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
    return elem_i, blk_i, nf_i, fb_i


def encode_bound(elem_size, block_bytes, nframes, frame_bytes, codec=None):
    """The most bytes `nframes` encoded chunks can take: the size of an encode buffer.

    Parameters
    ----------
    elem_size : int or dtype
        Bytes of one element (1, 2, 4 or 8).
    block_bytes : int
        Bytes of one bitshuffle block, a multiple of ``8 * elem_size``.
    nframes, frame_bytes : int
        Number of frames and the bytes of each, before compression.
    codec : optional
        `BITSHUFFLE`: the exact size, as nothing is compressed. Default: a bound for
        LZ4 and ZSTD.

    Returns
    -------
    int
    """
    elem_i, blk_i, nf_i, fb_i = _encode_shape(elem_size, block_bytes, nframes, frame_bytes)
    if codec is not None and _coerce_codec(codec) == BITSHUFFLE:
        return nf_i * fb_i
    res = int(_lib.load_library().sbz_bshuf_encode_bound(elem_i, blk_i, nf_i, fb_i))
    if res == 0:
        raise ValueError("invalid encode_bound arguments (elem_size=%d, block_bytes=%d, nframes=%d, "
                         "frame_bytes=%d)" % (elem_i, blk_i, nf_i, fb_i))
    return res


def encode_scratch_bytes(elem_size, block_bytes, nframes, frame_bytes, codec=ZSTD):
    """Device memory a `Codec` allocates for its largest encode of this shape.

    It is kept until ``close()``. The caller's ``src`` and ``dst`` are not included.
    Parameters as for `encode_bound`.

    Returns
    -------
    int

    Raises
    ------
    ValueError
        If the arguments are invalid or over the encoder's limits (4 GiB per call).
    """
    elem_i, blk_i, nf_i, fb_i = _encode_shape(elem_size, block_bytes, nframes, frame_bytes)
    c_codec = _coerce_codec(codec)
    res = int(_lib.load_library().sbz_bshuf_encode_scratch_bytes(elem_i, blk_i, nf_i, fb_i, c_codec))
    if res == 0:
        raise ValueError("invalid arguments, or more than 4 GiB in one encode (elem_size=%d, "
                         "block_bytes=%d, nframes=%d, frame_bytes=%d)" % (elem_i, blk_i, nf_i, fb_i))
    return res


def _as_u8_view(buf):
    """Return a flat uint8 memoryview/ndarray without copying."""
    if isinstance(buf, np.ndarray):
        arr = np.ascontiguousarray(buf).reshape(-1).view(np.uint8)
        return arr
    return np.frombuffer(buf, np.uint8)


def codec_of_chunk(buf):
    """`LZ4` or `ZSTD`, from the first block of a compressed chunk.

    An uncompressed bitshuffle chunk has no header to tell it by: it gives a
    ValueError, or a wrong answer. The dataset's filter parameters say which it is
    (``cd_values[4]``: 0 none, 2 LZ4, 3 zstd)."""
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
    """`Geom(elem_size, chunk_bytes, block_bytes)` from the header of an LZ4 or zstd chunk."""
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


def _coerce_codec(codec):
    if codec in (LZ4, ZSTD, BITSHUFFLE):
        return int(codec)
    try:
        return _CODEC_NAMES[codec]
    except (KeyError, TypeError):
        raise ValueError("codec must be slabitz.LZ4, slabitz.ZSTD, slabitz.BITSHUFFLE, 'lz4', "
                         "'zstd' or 'bitshuffle' (got %r)" % (codec,))


def _coerce_geom(geom, codec):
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
    if codec == BITSHUFFLE and block == 0:
        block = DEFAULT_BLOCK_BYTES
    if block <= 0 or block > 0xFFFFFFFF:
        raise ValueError("geom block_bytes must be in 1..2**32-1, got %d" % block)
    return _lib.Geom(elem, chunk, block)


def _int_center(center, elem_size, name="center"):
    """A centre as the unsigned value of its bits; negative ones are for signed elements."""
    bits = 8 * elem_size
    c = operator.index(center)
    if c < -(1 << (bits - 1)) or c >= 1 << bits:
        raise ValueError("%s %d does not fit an element of %d bytes" % (name, c, elem_size))
    return c & ((1 << bits) - 1)


def _host_centers(center, elem_size, nblocks):
    """A host array of centres as a BLOCK_CENTER table of nblocks entries."""
    arr = np.ascontiguousarray(center)
    if arr.size != nblocks:
        raise ValueError("center has %d entries, the call has %d blocks" % (arr.size, nblocks))
    if arr.dtype == BLOCK_CENTER:
        return arr.reshape(-1)
    if arr.dtype.kind not in "iu":
        raise TypeError("center must be integers or slabitz.BLOCK_CENTER, not %s" % arr.dtype)
    table = np.zeros(nblocks, BLOCK_CENTER)
    table["center"] = arr.reshape(-1).astype(np.uint64)  # negative ones wrap to their bits
    table["zigzag"] = 1
    if nblocks:
        _int_center(int(arr.min()), elem_size)
        _int_center(int(arr.max()), elem_size)
    return table


def _sparse_table(blocks, c_geom):
    """(the table as one contiguous row, number of frames)"""
    arr = np.asarray(blocks)
    if arr.dtype != SPARSE_BLOCK:
        raise TypeError("blocks must be an array of slabitz.SPARSE_BLOCK, not %s" % arr.dtype)
    if c_geom.chunkBytes == 0:
        raise ValueError("frames of 0 bytes")
    per = -(-c_geom.chunkBytes // c_geom.blockBytes)
    if arr.size == 0 or arr.size % per:
        raise ValueError("blocks has %d entries, a frame has %d" % (arr.size, per))
    return np.ascontiguousarray(arr).reshape(-1), arr.size // per


def _frame_list(frames):
    """(is one frame, the frames as contiguous arrays) of encode()'s argument."""
    if isinstance(frames, (bytes, bytearray, memoryview, str)):
        raise TypeError("frames must be an ndarray or a sequence of ndarrays, not %s" % type(frames).__name__)

    single = isinstance(frames, np.ndarray) and frames.ndim < 3
    if isinstance(frames, np.ndarray) and frames.ndim > 3:
        raise ValueError("frames has %d dimensions: pass a (nframes, rows, columns) stack, or a "
                         "sequence with one array per chunk" % frames.ndim)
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
    return single, arrs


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
            raise ValueError("%s is on GPU %d, this Codec is on GPU %d" % (name, d.value, dev))


def _cai_ptr_nbytes(obj, name, writable=False, cu=None, dev=None, c_stream=None):
    """Extract (device_ptr, nbytes) from __cuda_array_interface__, checking device and stream."""
    if cu is not None and isinstance(obj, cu.ndarray):
        cai = obj._interface()  # ours: this call is queued behind the one that fills it
    else:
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
    elif rc == _lib.SBZ_ERR_NOMEM:
        exc = OutOfMemory("%s (rc=%d)" % (msg, rc))
    else:
        exc = SlabitzError("%s (rc=%d)" % (msg, rc))
    exc.call = call
    raise exc


class _Call(object):
    """A queued decode() call, held by the arrays it fills: reading one of them before
    wait() waits first (slabitz.cuda.ndarray._complete)."""

    def __init__(self, codec):
        self._codec = weakref.ref(codec)
        self.done = False
        self.exc = None  # the error, when the Codec was closed with nobody to raise it to

    def finish(self):
        if not self.done:
            codec = self._codec()
            if codec is None:  # its __del__ waited, or could not
                raise SlabitzError("the Codec that decodes this array is gone")
            codec.wait()
        if self.exc is not None:
            raise self.exc


def _on_device(method):
    """Run a Codec method with the Codec's device current; the caller's current
    context (or none) is current again afterwards, also on an exception."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._cu.device(self._dev):
            return method(self, *args, **kwargs)

    return wrapper


class Codec(object):
    """Decoder and encoder for bitshuffle chunks on one GPU.

    `decode_device` and `encode_device` queue work on a CUDA stream and return; `wait`
    raises what went wrong. `decode` and `encode` do the same from and to host memory.
    Calls of one Codec run on the GPU in the order they were made.

    Parameters
    ----------
    device : int or None
        CUDA device number. None: the device of the calling thread's current context,
        or 0.
    kernel_dir : str, optional
        Directory of the GPU kernels. Default: ``$SLABITZ_KERNEL_DIR``, else the ones
        installed with the library.

    Raises
    ------
    NoDevice
        No CUDA driver, or no such GPU.
    SlabitzError
        The kernels do not fit the library, or do not load.

    Notes
    -----
    A context manager: leaving the block waits for the queued calls, raises their
    errors, and frees the GPU memory.

    Every method runs with the device's primary context current and leaves the calling
    thread's current context as it found it. A Codec has no lock: use it, and the arrays
    of a `decode` that has not been waited for, from one thread at a time. Several
    Codecs may work in several threads.
    """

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
            elif os.path.isfile(os.path.join(libdir, "slabitz", "kernels", "sbz_kernels.id")):
                kdir = None
            elif os.path.isfile(os.path.join(libdir, "sbz_kernels.id")):
                kdir = libdir  # a build directory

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
        # its inputs inside sbz_ctx_wait). Entries: (objects to keep, err_ptr, n, _Call or None).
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
        center=None,
    ):
        """Queue the decode of chunks that are in GPU memory. Does not wait.

        Parameters
        ----------
        src : device array
            The chunks, at the byte positions `offsets` with `lengths`. For ZSTD it must
            reach 64 bytes past the last chunk: the decoder reads ahead.
        offsets, lengths : array of int
            Host arrays, one entry per chunk.
        out : device array
            Chunk i is written at byte ``i * stride``.
        codec : `LZ4`, `ZSTD`, `BITSHUFFLE` or their names in lower case
        geom : Geom or (elem_size, chunk_bytes, block_bytes)
            As from `geom_from_chunk`; the same for all chunks.
        stride : int, optional
            Default: ``geom.chunk_bytes``.
        err : int32 device array, optional
            One status per chunk, 0 = decoded, for work queued behind this call.
        stream : optional
            A cupy, torch or `slabitz.cuda` stream, or a CUstream handle. Default: the
            legacy default stream.
        center : optional
            For chunks encoded with one: the same `center`, see `encode_device`.

        Returns
        -------
        err

        Notes
        -----
        `src` must not change before `wait` returns. Device arrays are anything with
        ``__cuda_array_interface__``. An `out` that does not start at a multiple of 16
        bytes works, with one more copy on the GPU.
        """
        if not self._ctx:
            raise SlabitzError("Codec is closed")
        if codec is None:
            raise ValueError("codec is required for decode_device")
        if geom is None:
            raise ValueError("geom is required for decode_device")

        c_codec = _coerce_codec(codec)
        c_geom = _coerce_geom(geom, c_codec)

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

        err_ptr = self._err_arg(err, n, c_stream)

        if n == 0:
            return err

        cbuf = self._ensure_chunks(n)
        cbuf["offs"][:n] = offs
        cbuf["size"][:n] = lens
        c_chunks = cbuf.ctypes.data_as(ctypes.POINTER(_lib.Chunk))

        stride_bytes = 0 if stride is None else int(stride)

        keep = self._call_decode(c_codec, c_geom, src_ptr, c_chunks, n, dst_ptr, stride_bytes,
                                 dst_cap, err_ptr, c_stream, center)
        self._pending.append(((src, out, err, keep), err_ptr, n, None))
        return err

    def _err_arg(self, err, n, c_stream):
        """The address of an int32 device array of n statuses, 0 for None."""
        if err is None:
            return 0
        err_ptr, err_bytes = _cai_ptr_nbytes(err, "err", writable=True, cu=self._cu, dev=self._dev,
                                             c_stream=c_stream)
        err_dt = np.dtype(err.__cuda_array_interface__["typestr"])
        if err_dt != np.int32:
            raise ValueError("err must have dtype int32, got %s" % err_dt)
        if err_bytes < n * 4:
            raise ValueError("err buffer (%d bytes) smaller than %d int32s" % (err_bytes, n))
        return err_ptr

    def _frames_arg(self, src, elem_size, nframes_i, frame_bytes, c_stream):
        """(address, elem_size, frame_bytes) of the frames to encode, a device array or int."""
        cu = self._cu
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
        return src_ptr, int(elem_size), fb_i

    def _dst_arg(self, dst, dst_capacity, c_stream):
        """(address, bytes) of an encode's output, a device array or int."""
        cu = self._cu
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
        return dst_ptr, dst_cap

    def _centers(self, center, elem_size, nblocks, c_stream):
        """(center, address of the table or 0, objects to keep until the wait)"""
        if getattr(center, "__cuda_array_interface__", None) is not None:
            ptr, nbytes = _cai_ptr_nbytes(center, "center", cu=self._cu, dev=self._dev,
                                          c_stream=c_stream)
            if nbytes < nblocks * BLOCK_CENTER.itemsize:
                raise ValueError("center has %d bytes, %d blocks need %d of 16"
                                 % (nbytes, nblocks, nblocks))
            return 0, ptr, center
        if not isinstance(center, np.ndarray) or center.ndim == 0:
            return _int_center(center, elem_size), 0, None
        table = _host_centers(center, elem_size, nblocks)
        d_table = _alloc_on_stream(self._cu, (table.nbytes,), np.uint8, c_stream)
        self._cu._check(self._cu.cuMemcpyHtoDAsync(d_table.ptr, table.ctypes.data, table.nbytes,
                                                   c_stream))
        return 0, d_table.ptr, (table, d_table)

    def _call_decode(self, c_codec, c_geom, src_ptr, c_chunks, n, dst_ptr, stride, dst_cap, err_ptr,
                     c_stream, center):
        """sbz_bshuf_decode_device, or sbz_bshuf_decode_zigzag when there is a center.
        Returns what must be kept until the wait."""
        name, keep = "sbz_bshuf_decode_device", None
        if center is None:
            rc = self._lib.sbz_bshuf_decode_device(
                self._ctx, c_codec, ctypes.byref(c_geom), src_ptr, c_chunks, n, dst_ptr, stride,
                dst_cap, err_ptr, c_stream)
        else:
            name = "sbz_bshuf_decode_zigzag"
            nblocks = n * -(-c_geom.chunkBytes // c_geom.blockBytes)
            c, table, keep = self._centers(center, c_geom.elemSize, nblocks, c_stream)
            rc = self._lib.sbz_bshuf_decode_zigzag(
                self._ctx, c_codec, ctypes.byref(c_geom), src_ptr, c_chunks, n, c, table, dst_ptr,
                stride, dst_cap, err_ptr, c_stream)
        if rc != _lib.SBZ_OK:
            _raise_rc(rc, self._ctx_err() or name + " failed")
        return keep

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
        block_bytes=None,
        center=None,
    ):
        """Upload chunks and queue their decode. Does not wait.

        Parameters
        ----------
        chunks : sequence of bytes-like, or one buffer
            With one buffer, `offsets` and `lengths` say where the chunks are. A tuple is
            always a sequence of chunks.
        codec : `LZ4`, `ZSTD`, `BITSHUFFLE`, their names in lower case, or None
            None: found from the chunks (LZ4 or ZSTD).
        dtype, shape
            Of one decoded chunk. A chunk of another size is a ValueError.
        stream : optional
            As in `decode_device`. Default: the calling thread's current
            `slabitz.cuda.Stream`, else the legacy default stream.
        out : device array, optional
            Where to decode to. Default: a new array.
        block_bytes : int, optional
            For BITSHUFFLE only, whose chunks do not say it: the bitshuffle block size in
            bytes, ``cd_values[3] * dtype.itemsize``. Default (also for 0): bitshuffle's
            own.
        center : optional
            For chunks encoded with one: the same `center`, see `encode`. Every chunk must
            have the same block size.

        Returns
        -------
        out : slabitz.cuda.ndarray of shape ``(nchunks,) + shape``, or the `out` given
        err : slabitz.cuda.ndarray of int32, one status per chunk, 0 = decoded

        Notes
        -----
        `out` and `err` are complete after `wait`. Reading a returned array earlier
        (``.get()``, ``numpy.asarray``, cupy, torch) runs that wait first. To queue GPU
        work behind the decode without waiting, use its address ``out.ptr`` on the same
        stream, or `decode_device`.
        """
        if not self._ctx:
            raise SlabitzError("Codec is closed")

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
        if c_codec == BITSHUFFLE:
            block_bytes = int(block_bytes or DEFAULT_BLOCK_BYTES)
        elif block_bytes is not None:
            raise ValueError("block_bytes is for BITSHUFFLE: LZ4 and ZSTD chunks hold theirs")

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
            if c_codec == BITSHUFFLE:
                tot_i = v.size
            elif v.size < 12:
                continue
            else:
                tot_i = struct.unpack_from(">Q", memoryview(v), 0)[0]
            if tot_i != frame_bytes:
                raise ValueError(
                    "chunk %d decodes to %d bytes, not one frame of shape %s %s (%d bytes)"
                    % (i, tot_i, frame_shape, dt.name, frame_bytes))

        # every check of the caller's arguments comes before the upload is queued
        ours = out is None
        if ours:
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
            keep = self._queue_decode(c_codec, dt, frame_bytes, views, offs, lens, n, d_slab,
                                      h_slab, total_bytes, dst_ptr, dst_cap, err_ptr, c_stream,
                                      block_bytes, center)
        except Exception:
            # the queued upload may still read h_slab: it is not freed (nor reused)
            # before the next wait
            self._held.append((h_slab, d_slab))
            raise
        call = err._call = _Call(self)
        if ours:
            out._call = call
        self._pending.append(((h_slab, d_slab, out, err, views, keep), err_ptr, n, call))
        return out, err

    def _queue_decode(self, c_codec, dt, frame_bytes, views, offs, lens, n, d_slab, h_slab,
                      total_bytes, dst_ptr, dst_cap, err_ptr, c_stream, block_bytes, center):
        """decode(): the C call, once the upload is queued. Returns what to keep."""
        cbuf = self._ensure_chunks(n)
        cbuf["offs"][:n] = offs
        cbuf["size"][:n] = lens
        c_chunks = cbuf.ctypes.data_as(ctypes.POINTER(_lib.Chunk))

        # Inspect 12-byte headers: if all valid headers match frame_bytes and share
        # a single block_bytes, use the device-walk path so corrupt chunks flag
        # err[i] without aborting valid neighbours in the batch.
        block_bytes_set = set()
        walk_on_device = True
        if c_codec == BITSHUFFLE:
            block_bytes_set.add(block_bytes)
        for v in views:
            if c_codec == BITSHUFFLE or v.size < 12:
                continue
            tot_i, bb_i = struct.unpack_from(">QI", memoryview(v), 0)
            if bb_i == 0:
                bb_i = DEFAULT_BLOCK_BYTES
            block_bytes_set.add(int(bb_i))
            if len(block_bytes_set) > 1:
                walk_on_device = False
                break

        if center is not None:
            if not walk_on_device:
                raise ValueError("chunks with a center must all have the same block size")
            block_bytes_set = block_bytes_set or {DEFAULT_BLOCK_BYTES}
        if walk_on_device and len(block_bytes_set) == 1:
            c_geom = _lib.Geom(dt.itemsize, frame_bytes, next(iter(block_bytes_set)))
            return self._call_decode(c_codec, c_geom, d_slab.ptr, c_chunks, n, dst_ptr, 0, dst_cap,
                                     err_ptr, c_stream, center)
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
        center=None,
    ):
        """Queue the encode of frames that are in GPU memory. Does not wait.

        Parameters
        ----------
        src : device array or int
            `nframes` frames back to back. An int is a device address; `elem_size` and
            `frame_bytes` are then required.
        dst : device array or int
            Receives the chunks back to back. `encode_bound` says how large it must be;
            if it is too small `wait` raises `LimitError`. An int needs `dst_capacity`.
        chunk_offs : uint64 device array or int, optional
            Receives ``nframes + 1`` byte positions: chunk i is
            ``dst[chunk_offs[i]:chunk_offs[i + 1]]``.
        codec : `LZ4`, `ZSTD`, `BITSHUFFLE` or their names in lower case
        elem_size : int, optional
            Bytes of one element of the data, the unit bitshuffle works on. Default: the
            itemsize of `src`. For a uint8 view of uint16 frames, pass 2.
        block_bytes : int, optional
            Default: ``ENCODE_BLOCK_BYTES[codec]``.
        nframes, frame_bytes : int
            `frame_bytes` defaults to the size of `src` over `nframes`.
        stream : optional
            As in `decode_device`.
        dst_capacity : int, optional
            Bytes of `dst` that may be used.
        center : int, array or device array, optional
            Experimental. Store each element as its distance from this value, small ones
            of either sign with zero upper bits (zigzag), for data on both sides of a
            pedestal. An array gives each bitshuffle block its own: ``nframes *
            ceil(frame_bytes / block_bytes)`` integers, or `BLOCK_CENTER` entries, which
            can also leave a block as it is; on the GPU, `BLOCK_CENTER` entries only.

            **The chunks do not say that they were made this way: every reader that is not
            given the same `center`, hdf5plugin and this one included, returns wrong values
            without an error.** There is no file format for them yet.
        """
        if not self._ctx:
            raise SlabitzError("Codec is closed")

        c_codec = _coerce_codec(codec)
        if block_bytes is None:
            block_bytes = ENCODE_BLOCK_BYTES[c_codec]
        blk_i = int(block_bytes)
        if blk_i <= 0 or blk_i > 0xFFFFFFFF:
            raise ValueError("block_bytes out of range: %d" % blk_i)

        nframes_i = int(nframes)
        if nframes_i <= 0 or nframes_i > 0xFFFFFFFF:
            raise ValueError("nframes out of range: %d" % nframes_i)

        cu = self._cu
        stream_h = cu._stream_handle(stream)
        c_stream = ctypes.c_void_p(stream_h) if stream_h else None

        src_ptr, elem_size, fb_i = self._frames_arg(src, elem_size, nframes_i, frame_bytes, c_stream)
        dst_ptr, dst_cap = self._dst_arg(dst, dst_capacity, c_stream)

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

        keep = None
        if center is None:
            name = "sbz_bshuf_encode_device"
            rc = self._lib.sbz_bshuf_encode_device(
                self._ctx, c_codec, int(elem_size), blk_i, src_ptr, nframes_i, fb_i, dst_ptr,
                int(dst_cap), offs_ptr, c_stream)
        else:
            name = "sbz_bshuf_encode_zigzag"
            if int(elem_size) not in (1, 2, 4, 8):
                raise ValueError("elem_size must be 1, 2, 4, or 8, got %d" % int(elem_size))
            c, table, keep = self._centers(center, int(elem_size), nframes_i * -(-fb_i // blk_i),
                                           c_stream)
            rc = self._lib.sbz_bshuf_encode_zigzag(
                self._ctx, c_codec, int(elem_size), blk_i, src_ptr, nframes_i, fb_i, c, table,
                dst_ptr, int(dst_cap), offs_ptr, c_stream)
        if rc != _lib.SBZ_OK:
            _raise_rc(rc, self._ctx_err() or name + " failed")

        self._pending.append(((src, dst, chunk_offs, keep), 0, 0, None))

    @_on_device
    def encode(self, frames, codec=ZSTD, block_bytes=None, stream=None, center=None):
        """Encode numpy arrays into chunks. Waits for the result.

        Parameters
        ----------
        frames : ndarray, or sequence of ndarrays of one dtype and size
        codec : `LZ4`, `ZSTD`, `BITSHUFFLE` or their names in lower case
        block_bytes : int, optional
            Default: ``ENCODE_BLOCK_BYTES[codec]``.
        stream : optional
            As in `decode`.
        center : int or array, optional
            Experimental: see `encode_device`. The chunks can only be read with the same
            `center`.

        Returns
        -------
        bytes
            For an array of one or two dimensions, which is one chunk.
        list of bytes
            For a sequence (a chunk per array) and for an array of three dimensions (a
            chunk per frame, along the first axis).

        Notes
        -----
        Calls queued before are not disturbed: their errors are left for `wait`.
        """
        if not self._ctx:
            raise SlabitzError("Codec is closed")

        single, arrs = _frame_list(frames)
        dt, fb = arrs[0].dtype, arrs[0].nbytes
        c_codec = _coerce_codec(codec)
        if block_bytes is None:
            block_bytes = ENCODE_BLOCK_BYTES[c_codec]

        nframes = len(arrs)
        bound = encode_bound(dt.itemsize, block_bytes, nframes, fb, codec=c_codec)
        cu = self._cu
        stream_h = cu._stream_handle(cu._current_stream() if stream is None else stream)
        c_stream = ctypes.c_void_p(stream_h) if stream_h else None
        alone = not self._pending and not self._held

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
            center=center,
        )
        if alone:
            self.wait()
        else:
            # earlier calls are left to the caller's wait(): the copy back below waits for
            # this one, which cannot run out of room (dst holds the bound). Its entry stays,
            # without the buffers, so that the calls keep their numbers.
            self._pending[-1] = ((), 0, 0, None)  # the read-back also ends the table's use

        offs = [int(x) for x in self._read(d_offs, c_stream)]
        total_out = offs[nframes]
        # only the bytes written come back, not the worst-case bound
        blob = self._read(d_dst[:total_out], c_stream).tobytes() if total_out > 0 else b""
        chunks = [blob[offs[i] : offs[i + 1]] for i in range(nframes)]
        return chunks[0] if single else chunks

    @_on_device
    def encode_sparse_device(self, src, dst, blocks, background=0, max_events=100, elem_size=None,
                             block_bytes=SPARSE_BLOCK_BYTES, nframes=1, frame_bytes=None, center=None,
                             stream=None, dst_capacity=None):
        """Queue the sparse encode of frames that are in GPU memory. Does not wait.

        Experimental. For frames where most elements have one value, the `background`:
        a block holds the places and values of the others (the events), bitshuffled and
        compressed with zstd. Blocks with too many events are stored as zstd-compressed
        bitshuffle blocks. There is no file format: `blocks` says what is where, and
        `decode_sparse_device` takes the two.

        Parameters
        ----------
        src, elem_size, nframes, frame_bytes, stream, dst_capacity
            As in `encode_device`.
        dst : device array or int
            Receives the blocks of all frames back to back: never more than `src` has. If
            it is too small `wait` raises `LimitError`.
        blocks : device array or int
            Receives a `SPARSE_BLOCK` entry (32 bytes) per block, ``ceil(frame_bytes /
            block_bytes)`` for each frame in turn; aligned to 8 bytes. The size of the
            result is ``offs + bytes`` of the last one.
        background : int
        max_events : int
            A block with more events than this in 1000 elements is stored dense.
        block_bytes : int
            A multiple of ``8 * elem_size``, up to 1 MiB.
        center : optional
            For the dense blocks, as in `encode_device`; `blocks` records it.
        """
        if not self._ctx:
            raise SlabitzError("Codec is closed")
        cu = self._cu
        stream_h = cu._stream_handle(stream)
        c_stream = ctypes.c_void_p(stream_h) if stream_h else None
        nframes_i = int(nframes)
        if nframes_i <= 0 or nframes_i > 0xFFFFFFFF:
            raise ValueError("nframes out of range: %d" % nframes_i)
        src_ptr, elem, fb = self._frames_arg(src, elem_size, nframes_i, frame_bytes, c_stream)
        elem, blk, nframes_i, fb = _encode_shape(elem, block_bytes, nframes_i, fb)
        dst_ptr, dst_cap = self._dst_arg(dst, dst_capacity, c_stream)
        nblocks = nframes_i * -(-fb // blk)
        if isinstance(blocks, (numbers.Integral, np.integer)):
            blk_ptr = int(blocks)
            _check_dev_ordinal(cu, self._dev, blk_ptr, "blocks")
        else:
            blk_ptr, nbytes = _cai_ptr_nbytes(blocks, "blocks", writable=True, cu=cu, dev=self._dev,
                                              c_stream=c_stream)
            if nbytes < nblocks * SPARSE_BLOCK.itemsize:
                raise ValueError("blocks has %d bytes, %d blocks need %d" %
                                 (nbytes, nblocks, nblocks * SPARSE_BLOCK.itemsize))
        bg = _int_center(background, elem, "background")
        max_i = operator.index(max_events)
        if not 0 <= max_i <= 1000:
            raise ValueError("max_events must be in 0..1000, got %d" % max_i)
        table, keep = 0, None
        if center is not None:
            if getattr(center, "__cuda_array_interface__", None) is None and np.ndim(center) == 0:
                one = np.zeros(nblocks, BLOCK_CENTER)
                one["center"], one["zigzag"] = _int_center(center, elem), 1
                center = one
            _c, table, keep = self._centers(center, elem, nblocks, c_stream)
        rc = self._lib.sbz_sparse_encode_device(
            self._ctx, elem, blk, src_ptr, nframes_i, fb, bg, max_i, table, dst_ptr, int(dst_cap),
            blk_ptr, c_stream)
        if rc != _lib.SBZ_OK:
            _raise_rc(rc, self._ctx_err() or "sbz_sparse_encode_device failed")
        self._pending.append(((src, dst, blocks, keep), 0, 0, None))

    @_on_device
    def encode_sparse(self, frames, background=0, max_events=100, block_bytes=SPARSE_BLOCK_BYTES,
                      center=None, stream=None):
        """Encode numpy arrays with mostly one value. Waits for the result.

        Experimental, see `encode_sparse_device`.

        Parameters
        ----------
        frames
            As in `encode`.
        background, max_events, block_bytes, center
            As in `encode_sparse_device`.

        Returns
        -------
        data : uint8 ndarray
            The blocks of all frames.
        blocks : ndarray of `SPARSE_BLOCK`, shape (number of frames, blocks per frame)
            What `decode_sparse` needs to read `data`. To store them, write both; block k
            of frame i is ``data[offs:offs + bytes]`` of ``blocks[i, k]``.
        """
        if not self._ctx:
            raise SlabitzError("Codec is closed")
        _single, arrs = _frame_list(frames)
        dt, fb, n = arrs[0].dtype, arrs[0].nbytes, len(arrs)
        elem, blk, n, fb = _encode_shape(dt.itemsize, block_bytes, n, fb)
        cu = self._cu
        stream_h = cu._stream_handle(cu._current_stream() if stream is None else stream)
        c_stream = ctypes.c_void_p(stream_h) if stream_h else None
        alone = not self._pending and not self._held
        per = -(-fb // blk)
        d_src = _alloc_on_stream(cu, (n * fb,), np.uint8, c_stream)
        d_dst = _alloc_on_stream(cu, (n * fb,), np.uint8, c_stream)
        d_blocks = _alloc_on_stream(cu, (n * per * SPARSE_BLOCK.itemsize,), np.uint8, c_stream)
        raw = np.frombuffer(b"".join(a.tobytes() for a in arrs), dtype=np.uint8)
        cu._check(cu.cuMemcpyHtoDAsync(d_src.ptr, raw.ctypes.data, raw.nbytes, c_stream))
        self.encode_sparse_device(d_src.ptr, d_dst.ptr, d_blocks.ptr, background, max_events, elem, blk,
                                  n, fb, center, c_stream, n * fb)
        if alone:
            self.wait()
        else:
            self._pending[-1] = ((), 0, 0, None)  # as in encode()
        blocks = self._read(d_blocks, c_stream).view(SPARSE_BLOCK).reshape(n, per)
        size = int(blocks["offs"][-1, -1]) + int(blocks["bytes"][-1, -1])
        return (self._read(d_dst[:size], c_stream) if size else np.zeros(0, np.uint8)), blocks

    @_on_device
    def decode_sparse_device(self, src, blocks, out, geom, stride=None, err=None, stream=None):
        """Queue the decode of sparse blocks that are in GPU memory. Does not wait.

        Experimental, see `encode_sparse_device`.

        Parameters
        ----------
        src : device array
            The blocks' bytes. With zstd blocks it must reach 64 bytes past the last one.
        blocks : ndarray of `SPARSE_BLOCK`
            On the host: every block of every frame, in order. It may come from another
            encoder: every combination of the mode bits is read. An entry that does not fit
            `geom` or `src` is a `CorruptChunk` here, with nothing queued.
        out : device array
            Frame i is written at byte ``i * stride``.
        geom : Geom or (elem_size, frame_bytes, block_bytes)
        stride, err, stream
            As in `decode_device`; `err` has one status per frame.

        Returns
        -------
        err
        """
        if not self._ctx:
            raise SlabitzError("Codec is closed")
        cu = self._cu
        stream_h = cu._stream_handle(stream)
        c_stream = ctypes.c_void_p(stream_h) if stream_h else None
        c_geom = _coerce_geom(geom, None)
        src_ptr, src_bytes = _cai_ptr_nbytes(src, "src", cu=cu, dev=self._dev, c_stream=c_stream)
        dst_ptr, dst_cap = _cai_ptr_nbytes(out, "out", writable=True, cu=cu, dev=self._dev,
                                           c_stream=c_stream)
        table, n = _sparse_table(blocks, c_geom)
        if (table["mode"] & BLOCK_ZSTD).any():
            end = max(int(o) + int(b) for o, b in zip(table["offs"], table["bytes"]))
            if end <= src_bytes < end + _ZSTD_READ_SLACK:
                raise ValueError("src (%d bytes) must extend %d bytes past the last zstd block (%d "
                                 "bytes needed)" % (src_bytes, _ZSTD_READ_SLACK, end + _ZSTD_READ_SLACK))
            src_bytes = min(src_bytes, end)
        err_ptr = self._err_arg(err, n, c_stream)
        self._call_decode_sparse(c_geom, src_ptr, src_bytes, table, n, dst_ptr,
                                 0 if stride is None else int(stride), dst_cap, err_ptr, c_stream)
        self._pending.append(((src, out, err), err_ptr, n, None))
        return err

    def _call_decode_sparse(self, c_geom, src_ptr, src_bytes, table, n, dst_ptr, stride, dst_cap,
                            err_ptr, c_stream):
        rc = self._lib.sbz_sparse_decode_device(
            self._ctx, ctypes.byref(c_geom), src_ptr, src_bytes, table.ctypes.data, n, dst_ptr, stride,
            dst_cap, err_ptr, c_stream)
        if rc != _lib.SBZ_OK:
            _raise_rc(rc, self._ctx_err() or "sbz_sparse_decode_device failed")

    @_on_device
    def decode_sparse(self, data, blocks, dtype, shape, block_bytes=SPARSE_BLOCK_BYTES, stream=None,
                      out=None):
        """Upload sparse blocks and queue their decode. Does not wait.

        Experimental, see `encode_sparse_device`.

        Parameters
        ----------
        data : bytes-like
        blocks : ndarray of `SPARSE_BLOCK`
            The two from `encode_sparse`.
        dtype, shape
            Of one frame.
        block_bytes : int
            What the frames were encoded with.
        stream, out
            As in `decode`.

        Returns
        -------
        out : slabitz.cuda.ndarray of shape ``(nframes,) + shape``, or the `out` given
        err : slabitz.cuda.ndarray of int32, one status per frame, 0 = decoded
            Complete after `wait`, as in `decode`.
        """
        if not self._ctx:
            raise SlabitzError("Codec is closed")
        cu = self._cu
        dt = np.dtype(dtype)
        frame_shape = tuple(int(k) for k in shape)
        fb = int(np.prod(frame_shape, dtype=np.int64)) * dt.itemsize
        view = _as_u8_view(data) if len(data) else np.zeros(0, np.uint8)
        c_geom = _coerce_geom((dt.itemsize, fb, int(block_bytes)), None)
        table, n = _sparse_table(blocks, c_geom)
        stream_obj = getattr(cu._tls, "stream", None) if stream is None else stream
        stream_h = cu._stream_handle(stream_obj)
        c_stream = ctypes.c_void_p(stream_h) if stream_h else None
        if isinstance(stream_obj, (numbers.Integral, np.integer, ctypes.c_void_p)):
            stream_obj = None
        ours = out is None
        if ours:
            out = _alloc_on_stream(cu, (n,) + frame_shape, dt, c_stream, stream_obj=stream_obj)
            dst_ptr, dst_cap = out.ptr, out.nbytes
        else:
            dst_ptr, dst_cap = _cai_ptr_nbytes(out, "out", writable=True, cu=cu, dev=self._dev,
                                               c_stream=c_stream)
        err = _alloc_on_stream(cu, (n,), np.int32, c_stream, stream_obj=stream_obj)
        h_slab = self._take_pinned(view.size)
        d_slab = _alloc_on_stream(cu, (view.size + _ZSTD_READ_SLACK,), np.uint8, c_stream)
        if view.size:
            np.frombuffer(h_slab, np.uint8, view.size)[:] = view
            cu._check(cu.cuMemcpyHtoDAsync(d_slab.ptr, ctypes.addressof(h_slab), view.size, c_stream))
        try:
            self._call_decode_sparse(c_geom, d_slab.ptr, view.size, table, n, dst_ptr, 0, dst_cap,
                                     err.ptr, c_stream)
        except Exception:
            self._held.append((h_slab, d_slab))  # as in decode()
            raise
        call = err._call = _Call(self)
        if ours:
            out._call = call
        self._pending.append(((h_slab, d_slab, out, err), err.ptr, n, call))
        return out, err

    def _read(self, arr, c_stream):
        """A host copy of a device array, behind the work queued on `c_stream`."""
        cu = self._cu
        host = np.empty(arr.shape, arr.dtype)
        cu._check(cu.cuMemcpyDtoHAsync(host.ctypes.data, arr.ptr, arr.nbytes, c_stream))
        cu._check(cu.cuStreamSynchronize(c_stream))
        return host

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
        for p in self._pending:
            if p[3] is not None:
                p[3].done = True
        self._pending = []
        self._held = []
        self._pinned_free.sort(key=len)
        del self._pinned_free[:-4]  # keep the 4 largest

    @_on_device
    def _raise_wait_error(self, rc):
        msg = self._ctx_err() or ("slabitz wait failed (rc=%d)" % rc)
        if rc in (_lib.SBZ_ERR_CORRUPT, _lib.SBZ_ERR_UNSUPPORTED, _lib.SBZ_ERR_LIMIT):
            cu = self._cu
            for call, (_keep, err_ptr, n, _tok) in enumerate(self._pending):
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
        """Wait for every call queued since the last wait.

        Raises
        ------
        CorruptChunk, Unsupported, LimitError
            The first call that failed: its position in ``.call``, the chunks in
            ``.indices``. The other calls, and the other chunks of an LZ4 call, are
            decoded.
        SlabitzError
            Anything else, `CudaError` and `OutOfMemory` included.
        """
        if not self._ctx:
            raise SlabitzError("Codec is closed")
        rc = self._lib.sbz_ctx_wait(self._ctx)
        try:
            if rc != _lib.SBZ_OK:
                self._raise_wait_error(rc)
        finally:
            self._release_pending()

    @_on_device
    def query(self):
        """False while queued work is running; else as `wait`, and True."""
        if not self._ctx:
            raise SlabitzError("Codec is closed")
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
        """Wait for the queued calls and free the GPU memory.

        Does not raise. An error of a call that was not waited for is raised by the
        arrays of `decode` when they are read."""
        if getattr(self, "_ctx", None):
            if any(p[3] is not None for p in self._pending):
                calls = [p[3] for p in self._pending if p[3] is not None]
                try:
                    self.wait()
                except Exception as e:
                    for c in calls:
                        c.exc = e
                for c in calls:
                    c.done = True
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

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None and self._ctx and self._pending:
                self.wait()
        finally:
            self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


Decoder = Codec  # its name up to v0.0.1


__all__ = [
    "__version__",
    "LZ4",
    "ZSTD",
    "BITSHUFFLE",
    "DEFAULT_BLOCK_BYTES",
    "BLOCK_CENTER",
    "SPARSE_BLOCK",
    "SPARSE_BLOCK_BYTES",
    "BLOCK_ZSTD",
    "BLOCK_BITSHUFFLE",
    "BLOCK_ZIGZAG",
    "BLOCK_SPARSE",
    "ENCODE_BLOCK_BYTES",
    "Geom",
    "SlabitzError",
    "CorruptChunk",
    "CudaError",
    "LimitError",
    "NoDevice",
    "OutOfMemory",
    "Unsupported",
    "Codec",
    "Decoder",
    "version",
    "encode_bound",
    "encode_scratch_bytes",
    "codec_of_chunk",
    "geom_from_chunk",
]
