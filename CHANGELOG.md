# Changelog

## v0.0.2 (unreleased)

### Changed

- `sbz_ctx_create(device, ...)` always honours `device` (T26). It uses the
  calling thread's current CUDA context only when that context is on `device`,
  otherwise the device's primary context. Before, any current context was used,
  so asking for device 1 while a device-0 context was current silently gave a
  device-0 context. `device = -1` now means "the current context" (an error if
  none is current).
- Every C API call, and every `slabitz.Decoder` method, leaves the calling
  thread's current CUDA context as it found it (T26). Before, the library's
  context stayed current after a call: code that relied on that (driver calls
  right after `sbz_ctx_create` with no context of its own) must make a context
  current itself, before `sbz_ctx_create` so the library uses the same one.
- A caller stream of another CUDA context is refused with `SBZ_ERR_ARGS` before
  anything is queued (drivers with `cuStreamGetCtx`, CUDA 9.2+) (T26).
- **Break:** `Decoder.decode` no longer takes a `(buf, offsets, lengths)`
  3-tuple; use `decode(buf, ..., offsets=..., lengths=...)`. A tuple of chunks
  is now a list of chunks whatever its length: before, a tuple of exactly three
  chunks was taken for the 3-tuple form (T32).
- `Decoder.decode_device` with ZSTD raises `ValueError` when `src` holds fewer
  than `max(offsets + lengths) + 64` bytes: the decoder may read 64 bytes past
  the last chunk (T32).
- `encode`/`encode_device`: `block_bytes=None` takes the default, `0` raises
  `ValueError` (before, 0 also meant the default). Element sizes other than 1,
  2, 4 and 8 bytes raise `ValueError` in `geom_from_chunk` and in a `geom`
  argument (T32).
- The library reads its environment variables once, when a context is
  created; `SLABITZ_DEBUG_SYNC=0` no longer turns the syncs on (T32).
- Error codes: an encoder allocation failure is `SBZ_ERR_NOMEM` (was
  `SBZ_ERR_BACKEND`); `sbz_zstd_decode` with `frames != NULL` and `n == 0` is
  `SBZ_ERR_ARGS` (it walked the input as back-to-back frames);
  `sbz_zstd_frame_sizes` over 4 GiB is `SBZ_ERR_LIMIT` (was `SBZ_ERR_ARGS`); a
  bitshuffle chunk claiming more than 4 GiB is `SBZ_ERR_LIMIT` (T32).

### Added

- `sbz_ctx_device(ctx)`: the device ordinal of a context's CUDA context;
  `Decoder.device` reports it (T26).
- Exceptions raised by `wait()`/`query()` carry `call`, the failing call's
  position since the last wait; `Unsupported` and `LimitError` carry `indices`
  and `codes` as `CorruptChunk` does (T32).

### Fixed

- Every argument error of a C call sets a message naming the argument;
  `sbz_ctx_error` no longer shows an earlier call's message. When an encode and
  a decode both fail, `sbz_ctx_wait` reports both messages (T32).
- `encode()` copies back only the compressed bytes, not the worst-case bound
  (T32).
- The encoder waits for queued work before freeing or growing its buffers, and
  `decode()` keeps its pinned upload buffer until the next `wait()` when it
  fails after queuing the upload (T32).
