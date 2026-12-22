# Changelog

## 0.0.2 (unreleased)

### Breaking changes

- C: `sbz_bshuf_decode`, `sbz_bshuf_decode_device` and `sbz_bshuf_encode_device` have a
  last argument `const sbz_options *`; pass `NULL`. The library now has the soname
  `libslabitz.so.0` and exports only the functions in `slabitz.h`.
- Python: `encode` takes a 3-D array as a stack of frames and returns a list with one
  chunk per frame. It used to return one chunk with all of it. Pass
  `array.reshape(array.shape[0], -1)` for that.
- Python: `decode` no longer takes a `(buf, offsets, lengths)` tuple: use
  `decode(buf, ..., offsets=..., lengths=...)`. A tuple is now always a sequence of
  chunks; one of exactly three used to be misunderstood.
- Python: `decode_device` raises `ValueError` if `src` does not reach 64 bytes past the
  last zstd chunk, which the decoder may read.
- Python: `block_bytes=0` in an encode is an error (`None` is the default), and so are
  elements that are not of 1, 2, 4 or 8 bytes.
- `sbz_ctx_create(device, ...)` always uses `device`. A current CUDA context on another
  device used to win, silently. `device = -1` means the current context.
- Every call leaves the thread's current CUDA context as it was. The library's own used
  to stay current, so a program without a context now has to make one current for its own
  driver calls.
- The versions are `0.0.2` without a `v`, in Python and in C.
- Error codes: out of memory in an encoder is `SBZ_ERR_NOMEM` (was `SBZ_ERR_BACKEND`), too
  large inputs are `SBZ_ERR_LIMIT`, and an empty frame list is `SBZ_ERR_ARGS`. A CUDA
  stream of another context is refused.
- The variable `SLABITZ_ENC_NARROW` is gone (`SBZ_OPT_ENC_WIDE` for tests). The others are
  read once, when a context is created.

### New

- `slabitz.Codec`, the new name of `Decoder`, which still works.
- Uncompressed bitshuffle chunks: `slabitz.BITSHUFFLE`, `SBZ_CODEC_BITSHUFFLE`.
- Several calls can be in flight before one `wait`, which checks them all. Exceptions say
  which call failed (`.call`) and which chunks (`.indices`, `.codes`).
- Encodes no longer wait for earlier work: a warm `Codec` never blocks in
  `encode_device`. `encode` has a `stream`.
- Reading an array from `decode` before `wait` waits first. It used to give unfinished
  data.
- `slabitz.cuda`: GPU arrays and streams for programs without cupy or torch.
- `NoDevice`, `OutOfMemory` and `CudaError`, all `SlabitzError`. The end of a `with` block
  raises errors that nobody asked for.
- `encode_scratch_bytes` and `sbz_bshuf_encode_scratch_bytes`: the GPU memory an encode
  needs. `sbz_ctx_device`.
- `make install`, and a C example.
- Python 2.7 works, and is tested.

### Faster

- zstd decoding: the slowest kernel by 1.2 to 2.2 times on large blocks; whole calls by
  7 to 16 % on 8 KiB blocks.

### Fixed

- Corrupt zstd blocks could make the GPU fault, which ends the process's use of it. They
  are now found on the GPU and give `CorruptChunk`.
- An output buffer that is not 16-byte aligned, or a zstd input that is not 4-byte
  aligned, made the GPU fault. Any address works now.
- Two GPUs in one process, from one or several threads.
- Encoder buffers were freed or grown while the GPU could still be using them.
- `encode` copied the worst case back from the GPU; it now copies the compressed bytes.
- Argument errors in C always set a message that names the argument.

## 0.0.1 (2026-11-29)

First release: bitshuffle-LZ4 and bitshuffle-zstd decoders and encoders for GPUs from
Kepler to Hopper, with a C and a Python API.
