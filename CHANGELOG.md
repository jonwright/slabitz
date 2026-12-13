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

### Added

- `sbz_ctx_device(ctx)`: the device ordinal of a context's CUDA context;
  `Decoder.device` reports it (T26).
