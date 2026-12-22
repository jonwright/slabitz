# Quickstart

## Encode and decode

```python
import numpy as np
import slabitz

frames = np.random.poisson(1.0, size=(8, 2162, 2068)).astype(np.uint16)

with slabitz.Codec(device=0) as gpu:
    chunks = gpu.encode(frames, codec=slabitz.ZSTD)
    out, err = gpu.decode(chunks, slabitz.ZSTD, frames.dtype, frames.shape[1:])
    gpu.wait()
    assert np.array_equal(out.get(), frames)
```

- `encode` takes a stack of frames, a list of arrays, or one 2-D array, and returns the
  chunks as `bytes`: a list for the first two, one chunk for the last.
- `decode` uploads the chunks, queues the work and returns at once. `out` is an array on
  the GPU, `err` one status per chunk (0: decoded).
- `wait` waits for everything queued and raises what went wrong, for example
  `CorruptChunk` with the numbers of the bad chunks in `.indices`.

Reading `out` or `err` before `wait` is safe: it waits first.

Keep one `Codec` for the life of the program. Creating one loads the kernels and the
first calls allocate GPU memory; later calls of the same size allocate nothing.

## HDF5 files

h5py reads and writes stored chunks as they are, so the CPU never decompresses:

```python
import h5py
import hdf5plugin

block = slabitz.ENCODE_BLOCK_BYTES[slabitz.ZSTD]
with h5py.File("out.h5", "w") as f:
    ds = f.create_dataset(
        "data", shape=frames.shape, dtype=frames.dtype, chunks=(1,) + frames.shape[1:],
        **hdf5plugin.Bitshuffle(nelems=block // frames.itemsize, cname="zstd"))
    for i, chunk in enumerate(chunks):
        ds.id.write_direct_chunk((i, 0, 0), chunk)

with h5py.File("out.h5", "r") as f, slabitz.Codec() as gpu:
    ds = f["data"]
    chunks = [ds.id.read_direct_chunk((i, 0, 0))[1] for i in range(len(ds))]
    out, err = gpu.decode(chunks, slabitz.ZSTD, ds.dtype, ds.chunks[1:])
    gpu.wait()
```

`nelems`, the block size in elements, must be the one the chunks were encoded with.
Which compression a dataset has is in its filter parameters:

```python
params = ds.id.get_create_plist().get_filter_by_id(32008)[1]
codec = {0: slabitz.BITSHUFFLE, 2: slabitz.LZ4, 3: slabitz.ZSTD}[params[4] if len(params) > 4 else 0]
```

A chunk of an uncompressed dataset (`BITSHUFFLE`) does not say its block size: pass
`block_bytes=params[3] * ds.dtype.itemsize` to `decode` (0 is bitshuffle's default).

`examples/hdf5_roundtrip.py` does all this and compares with `hdf5plugin`.

## Everything on the GPU

With buffers that are already on the GPU, `decode_device` and `encode_device` do not
wait and, once warm, allocate nothing:

```python
gpu.decode_device(src, offsets, lengths, out, codec=slabitz.ZSTD,
                  geom=slabitz.geom_from_chunk(chunk0, "uint16"), err=status, stream=stream)
# ... queue your own kernels on `stream` here: they see the decoded frames ...
gpu.wait()
```

Several calls may be queued before one `wait`, so that the upload of one batch overlaps
the decode of the one before. Until the `wait` returns:

- `src` must not change;
- for zstd, `src` must reach 64 bytes past the last chunk: the decoder reads ahead;
- a kernel queued behind the call can look at `status`: a chunk whose entry is not 0 was
  not decoded. `-9` means that this call needed more scratch memory than was reserved:
  `wait` decodes it again and rewrites `out` and `status`.

See [Other GPU libraries](interop.md) for cupy and torch, and the
[API reference](api.md).

## From C

`examples/c/decode_encode.c` encodes a stack of frames and decodes it again through
[`include/slabitz.h`](https://github.com/jonwright/slabitz/blob/main/include/slabitz.h),
whose first comment is the contract: order, waiting, lifetimes, alignment and threads.
