# API reference

The docstrings (`help(slabitz.Codec)`) and the header `include/slabitz.h` say the same
with more detail.

## `slabitz`

| Name | |
|---|---|
| `LZ4`, `ZSTD`, `BITSHUFFLE` | The codecs: 1, 2, 3. Wherever a codec is expected, `"lz4"`, `"zstd"` and `"bitshuffle"` work too. `BITSHUFFLE` is filter 32008 without compression. |
| `ENCODE_BLOCK_BYTES` | The block size encoders use by default, per codec: 57344 for LZ4, 253952 for ZSTD, 8192 for BITSHUFFLE. |
| `DEFAULT_BLOCK_BYTES` | 8192, what bitshuffle takes for "0" in the filter parameters. |
| `Codec` | The decoder and encoder, below. `Decoder` is its old name. |
| `Geom` | A named tuple `(elem_size, chunk_bytes, block_bytes)`. |
| `geom_from_chunk(buf, dtype)` | The `Geom` in the header of an LZ4 or zstd chunk. |
| `codec_of_chunk(buf)` | `LZ4` or `ZSTD`, from the chunk. The filter parameters of the dataset are the better source: an uncompressed chunk cannot be told. |
| `encode_bound(elem_size, block_bytes, nframes, frame_bytes, codec=None)` | The most bytes an encode can write: the size of its output buffer. |
| `encode_scratch_bytes(elem_size, block_bytes, nframes, frame_bytes, codec=ZSTD)` | The GPU memory a `Codec` allocates for an encode of this shape, and keeps. |
| `version()` | The version of the C library, the same as `__version__`. |

## `Codec(device=0, kernel_dir=None)`

One GPU's decoder and encoder. `device=None` is the device of the current CUDA context,
or 0. Use it as a context manager: the end of the block waits for queued calls, raises
their errors and frees the GPU memory.

Calls run on the GPU in the order they were made. A `Codec` has no lock: use it from one
thread at a time. Different ones can be used from different threads. Every method leaves
the calling thread's current CUDA context as it was.

### `decode(chunks, codec, dtype, shape, stream=None, out=None, offsets=None, lengths=None, block_bytes=None, center=None)`

Uploads the chunks and queues their decode. Returns `(out, err)`, two
`slabitz.cuda.ndarray`: the frames, `(nchunks,) + shape`, and an `int32` status per
chunk.

- `chunks`: a sequence of bytes-like objects, or one buffer with `offsets` and `lengths`.
- `codec`: `None` finds LZ4 or ZSTD from the chunks.
- `dtype`, `shape`: of one decoded chunk; a chunk of another size is a `ValueError`.
- `out`: an array on the GPU to decode to, instead of a new one.
- `block_bytes`: for `BITSHUFFLE` only.
- `center`: only for chunks encoded with one, see [Experimental](#experimental).

Reading a returned array before `wait` waits first. `out.ptr` is the address, without a
wait.

### `decode_device(src, offsets, lengths, out, codec, geom, stride=None, err=None, stream=None, center=None)`

Queues the decode of chunks that are on the GPU.

- `src`, `out`, `err` (`int32`): any arrays with `__cuda_array_interface__`.
- `offsets`, `lengths`: host arrays, in bytes. For zstd, `src` must reach 64 bytes past
  the last chunk.
- `geom`: a `Geom`, the same for all chunks.
- `stride`: bytes from one decoded chunk to the next in `out`; default, back to back.
- `stream`: a cupy, torch or `slabitz.cuda` stream, or a `CUstream` as an integer.
  Default: the legacy default stream.

### `encode(frames, codec=ZSTD, block_bytes=None, stream=None, center=None)`

Encodes host arrays and waits for the result: `bytes` for an array of one or two
dimensions, a list with one chunk per frame for a 3-D stack or a sequence of arrays. The
errors of calls queued before are left for `wait`.

### `encode_device(src, dst, chunk_offs=None, codec=ZSTD, elem_size=None, block_bytes=None, nframes=1, frame_bytes=None, stream=None, dst_capacity=None, center=None)`

Queues the encode of `nframes` frames, back to back in `src`, into chunks back to back in
`dst`. `chunk_offs` (`uint64[nframes + 1]`) receives where each chunk starts. `src`, `dst`
and `chunk_offs` may be addresses; `elem_size`, `frame_bytes` and `dst_capacity` are then
required. The element size is that of the dtype of `src` unless `elem_size` says otherwise.

### `wait()`, `query()`, `close()`

`wait` waits for every call since the last one and raises the error of the first that
failed. The other calls are complete. `query` returns `False` while work is running, and
otherwise does what `wait` does and returns `True`. `close` frees the memory and does not
raise.

### `device`, `alloc_count`

The CUDA device number, and how many device allocations the library has made: constant
once warm.

## Experimental

Two ways to make smaller chunks. Neither has a file format yet: what they write can only
be read by slabitz, given the same arguments, and these calls may change until there is
one. The calls above write and read the ordinary filter 32008 chunks and do not depend on
any of this.

### `center`: data around an offset

`encode`, `encode_device`, `decode` and `decode_device` take a `center`. Each element is
stored as its distance from it, small ones of either sign as small numbers (zigzag). For
frames with a pedestal, noise around the offset then leaves the upper bits zero.

- An integer: for every block. Negative ones are for signed data.
- An array: one for each bitshuffle block, `ceil(frame_bytes / block_bytes)` per frame. As
  integers, or as `BLOCK_CENTER` entries, whose `zigzag = 0` leaves a block as it is. On
  the GPU, `BLOCK_CENTER` entries only.

The median of the block is a good centre. Data around 0 gains little, and some gets
larger.

!!! warning "The chunks do not say that they were made this way"
    hdf5plugin, and every other reader that is not given the same `center`, returns
    wrong values **without an error**. Keep the centre next to the data, for instance as
    an attribute of the dataset.

### Sparse blocks: data with a background

For frames where most elements have one value. A block holds the places and values of the
others (the events), bitshuffled and compressed with zstd. A block with too many events is
stored as a zstd-compressed bitshuffle block, so any data can be given.

```python
data, blocks = codec.encode_sparse(frames, background=0)
out, err = codec.decode_sparse(data, blocks, frames.dtype, frames.shape[1:])
```

`data` holds the bytes of all blocks, and `blocks` (`SPARSE_BLOCK`, 32 bytes for each
block) says what they are. How the two are stored is up to the program. The header
describes the bytes, for those who write a container for them.

| Method | |
|---|---|
| `encode_sparse(frames, background=0, max_events=100, block_bytes=253952, center=None, stream=None)` | Encodes host arrays and waits. Returns `(data, blocks)`, `blocks` with one row per frame. A block with more than `max_events` events in 1000 elements is stored dense; `center` is for those. |
| `decode_sparse(data, blocks, dtype, shape, block_bytes=253952, stream=None, out=None)` | Returns `(out, err)`, as `decode`. |
| `encode_sparse_device(src, dst, blocks, background=0, max_events=100, elem_size=None, block_bytes=253952, nframes=1, frame_bytes=None, center=None, stream=None, dst_capacity=None)` | The same between buffers on the GPU. The output is never larger than the frames. |
| `decode_sparse_device(src, blocks, out, geom, stride=None, err=None, stream=None)` | `blocks` is a host array: it says how much there is to do. |

## Exceptions

All are `slabitz.SlabitzError`. Wrong arguments are a `ValueError` or `TypeError`.

| Exception | |
|---|---|
| `CorruptChunk` | A chunk is damaged. |
| `Unsupported` | Valid zstd that slabitz does not decode: a dictionary, a window of 512 MiB or more. |
| `LimitError` | Too much for one call, or `dst` was too small for the encoded chunks. |
| `NoDevice` | No CUDA driver, or no such GPU. Also an `ImportError`. |
| `OutOfMemory` | Of the GPU, or of page-locked host memory. Also a `MemoryError`. |
| `CudaError` | Another error of the CUDA driver. |

The first three have `indices` (the chunks that failed) and `codes` (the status of all
chunks of the call). `call` is the position of the failing call since the last `wait`,
from 0.

One corrupt compressed block stops the whole zstd call it is in: every chunk of that call
is then marked. In an LZ4 call only the bad chunks are.

## `slabitz.cuda`

GPU arrays and streams for programs without cupy or torch: `empty`, `zeros`, `asarray`,
`ndarray` (`.get()`, `.set()`, `.ptr`, slices of the first axis), `Stream`, `device`,
`device_count`, `device_name`, `current_device`, `synchronize`.

## C API

`#include <slabitz.h>`, link with `-lslabitz`. The first comment of the header is the
contract. Every function returns `SBZ_OK` or a negative `SBZ_ERR_*` code unless noted.

| Function | |
|---|---|
| `sbz_ctx_create`, `sbz_ctx_destroy` | A context on one GPU. `NULL` on failure, with a message. |
| `sbz_ctx_device` | The number of that GPU. |
| `sbz_ctx_error` | The message of the last failed call. |
| `sbz_bshuf_decode_device` | Decode chunks in GPU memory. |
| `sbz_bshuf_decode` | The same from host memory, for chunks of any mix of sizes. |
| `sbz_zstd_decode` | Decode plain zstd frames. |
| `sbz_bshuf_encode_device` | Encode frames in GPU memory. |
| `sbz_ctx_wait`, `sbz_ctx_query` | Wait for the queued calls, or ask whether they are done, and get their errors. |
| `sbz_bshuf_output_bytes`, `sbz_zstd_frame_sizes` | What host chunks or frames decode to. |
| `sbz_bshuf_encode_bound`, `sbz_bshuf_encode_scratch_bytes` | The sizes of an encode's output buffer and of the library's scratch memory (0: invalid arguments). |
| `sbz_ctx_alloc_count` | How many device allocations the context has made. |
| `sbz_version` | The version, as `SBZ_VERSION_STRING`. |

Experimental, see [above](#experimental) and the end of the header:

| Function | |
|---|---|
| `sbz_bshuf_encode_zigzag`, `sbz_bshuf_decode_zigzag` | `sbz_bshuf_encode_device` and `sbz_bshuf_decode_device` with a centre, for all blocks or in a table on the GPU. |
| `sbz_sparse_encode_device`, `sbz_sparse_decode_device` | Sparse blocks and their table. |

The library is `libslabitz.so.0`. The number changes when a program built against an
older header would no longer work. New features come as new functions: the ones of
version 0.0.1 keep their arguments.

## Environment variables

Read when a `Codec` or `sbz_ctx` is created, except `SLABITZ_LIB`, read when the library
is first loaded, and `CUDA_DRIVER`, when the driver is.

| Variable | |
|---|---|
| `SLABITZ_KERNEL_DIR` | Directory of the GPU kernels, instead of the ones installed with the library. |
| `SLABITZ_LIB` | The `libslabitz.so` the Python package loads. |
| `CUDA_DRIVER` | The driver library to open, before `libcuda.so.1`. |
| `SLABITZ_PROFILE=1` | Print the time of every kernel when the context is destroyed. Slower: it waits after each one. |
| `SLABITZ_TRACE=1` | Print a time line of uploads and kernels when the context is destroyed. |

For debugging and tests only: `SLABITZ_DEBUG_SYNC=1` (wait after each zstd kernel and
check it), `SLABITZ_CHECK_SYNC=1` (read the sizes back in the middle of each zstd call), `SLABITZ_LZ4_FUSED=0` and
`SLABITZ_ZSTD_FUSED=0` (use the separate decode and unshuffle kernels),
`SLABITZ_FORCE_OVERFLOW` and `SLABITZ_FAIL_ALLOC` (make a call run out of scratch, or an
allocation fail).
