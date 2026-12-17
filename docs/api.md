# API Reference

## Python Package (`slabitz`)

### Constants & Helpers

- `slabitz.LZ4`, `slabitz.ZSTD`: codec constants (`1`, `2`; `'lz4'` and `'zstd'` strings are also accepted).
- `slabitz.DEFAULT_BLOCK_BYTES`: default bitshuffle block size (`8192`).
- `slabitz.version() -> str`: C library version string (`"v0.0.2dev0"`).
- `slabitz.codec_of_chunk(buf) -> int`: detect `LZ4` or `ZSTD` from a bitshuffle chunk header.
- `slabitz.geom_from_chunk(buf, dtype) -> Geom`: extract `Geom(elem_size, chunk_bytes, block_bytes)` from a chunk header (element sizes 1, 2, 4 or 8 bytes; `ValueError` otherwise).
- `slabitz.encode_bound(elem_size, block_bytes, nframes, frame_bytes) -> int`: worst-case compressed buffer size in bytes.

### `slabitz.Decoder(device=0, kernel_dir=None)`

Context manager (`with slabitz.Decoder(device=0) as dec:`) holding a CUDA driver
context and reusable scratch buffers. `device` is a CUDA device ordinal (`None`:
the device of the current context, or 0); `dec.device` reports the device the C
context uses. Every method runs with that device's primary context current and
leaves the calling thread's current context as it found it (or none current).
Device arrays from `decode()` read back (`.get()`) on their own device, whatever
is current.

- `dec.decode(chunks, codec, dtype, shape, stream=None, out=None, offsets=None, lengths=None) -> (out, err)`
  Uploads host chunks via pinned staging and queues GPU decode onto `stream`.
  `chunks` can be a list or tuple of bytes-like objects (a tuple is always a
  sequence of chunks), or `buf` with `offsets`/`lengths` keyword arguments. Every chunk must decode to
  one frame of `shape` and `dtype` (`ValueError` otherwise). The Decoder keeps the
  call's staging buffers until the next `dec.wait()`.
- `dec.decode_device(src, offsets, lengths, out, codec=..., geom=..., stride=None, err=None, stream=None)`
  Non-blocking decode from caller-owned device buffers (`__cuda_array_interface__`).
  Zero hot-path allocations after warmup. `src` must not be changed before
  `dec.wait()` returns. For ZSTD, `src` must hold 64 bytes past the last chunk
  (the decoder reads ahead): `ValueError` if it is shorter than
  `max(offsets + lengths) + 64` bytes. `geom` values are range-checked
  (`ValueError`).
- `dec.encode(frames, codec=slabitz.ZSTD, block_bytes=None) -> bytes | list[bytes]`
  Encodes a `numpy.ndarray` (or sequence of same-shape/dtype `ndarray`s) into
  filter-32008 chunks. `block_bytes=None` is `57344` for LZ4 and `253952` for
  ZSTD; `0` raises `ValueError`. Copies back only the compressed bytes.
- `dec.encode_device(src, dst, chunk_offs=None, codec=slabitz.ZSTD, elem_size=None, block_bytes=None, nframes=1, frame_bytes=None, stream=None, dst_capacity=None)`
  Non-blocking encode from device memory `src` into back-to-back chunks in `dst`.
  `chunk_offs` (if provided) receives `uint64[nframes + 1]` byte offsets.
  `elem_size` defaults to the itemsize of `src`'s dtype: pass it when that is not
  the data's (a `uint8` view of `uint16` frames needs `elem_size=2`).
- `dec.wait()`
  Waits for every call queued on `dec` since the last wait and raises
  `CorruptChunk`, `Unsupported`, `LimitError`, or `SlabitzError` on failure. The
  exception's `call` is the failing call's position among the calls queued since
  the last wait (decode, decode_device and encode_device each count, from 0).
  Several calls may be queued before one wait. A zstd call whose scratch was too
  small is skipped on the GPU, with every `err` entry set to `-9`
  (`SBZ_ERR_RETRY`); `wait()` decodes it again and rewrites `out` and `err`.
- `dec.query() -> bool`
  Non-blocking completion check (`True` if complete, `False` if busy; raises on error).
- `dec.alloc_count -> int`
  Total device allocations performed by the underlying C context.
- `dec.close()`
  Releases the C context and staging resources.

### Exceptions

- `SlabitzError`: base exception; `call` as described under `wait()` (None if
  not known).
- `CorruptChunk(message, indices=(), codes=None)`: corrupt/truncated chunk(s), with failing indices.
- `Unsupported(message, indices=(), codes=None)`: valid zstd feature outside v1 scope (dictionaries, window `>= 2^29`).
- `LimitError(message, indices=(), codes=None)`: capacity or 1 GiB/4 GiB limit exceeded.

`indices` are the chunks of the failing call with a nonzero status; `codes` is
that call's whole `int32` status array.

### Encoder Scratch Memory

The encoder context allocates reusable device scratch buffers proportional to
`nframes * frame_bytes`. For example, 16 frames of `CeO2` (`uint32`, 248 KiB
blocks, 286 MB raw) uses ~1.5 GB of device scratch in addition to caller
`src`/`dst` buffers. Use smaller batches (e.g., 4–8 frames) on 4 GB GPUs.

## Public C API (`include/slabitz.h`)

The C header `include/slabitz.h` exposes `sbz_ctx_create`, `sbz_ctx_destroy`,
`sbz_bshuf_decode_device`, `sbz_bshuf_decode`, `sbz_zstd_decode`,
`sbz_bshuf_encode_bound`, `sbz_bshuf_encode_device`, `sbz_ctx_wait`,
`sbz_ctx_query`, `sbz_ctx_alloc_count`, and `sbz_ctx_device`.

CUDA contexts and devices: `sbz_ctx_create(device, ...)` with `device >= 0` uses
the calling thread's current CUDA context if it is on `device` (so a caller's own
`cuCtxCreate` context works), otherwise the device's primary context;
`device == -1` uses the current context and fails if none is current.
`sbz_ctx_device` returns the device ordinal. Every call makes the context's CUDA
context current while it runs and restores the caller's current context (or
none) before returning, on every path. Buffers and streams passed to a context
must belong to its CUDA context: a stream of another context is refused with
`SBZ_ERR_ARGS` before anything is queued (drivers with `cuStreamGetCtx`, CUDA
9.2+). Use one context from one thread at a time.

Several calls may be queued on one context before one `sbz_ctx_wait`; it checks
all of them. Until it returns, the inputs of every queued decode call
(`host_src`, `dev_src`) must stay valid and unchanged; the chunk lists are copied
during the call. `dev_err` entries read `SBZ_ERR_RETRY` (`-9`) for a call the
wait will decode again. A zstd call with a corrupt compressed block (a size,
FSE or Huffman table header out of range) stops on the GPU: every `dev_err`
entry of that call reads `SBZ_ERR_CORRUPT` (`-5`), not only the corrupt frame's,
and the call's output is undefined. See the comment at the top of the header for
the full contract.
