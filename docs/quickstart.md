# Quickstart

## 1. Encode and decode in Python

See [`examples/quickstart.py`](https://github.com/jonwright/slabitz/blob/main/examples/quickstart.py):

```python
import numpy as np
import slabitz

frame = np.zeros((512, 512), dtype=np.uint16)
frame[200:220, 200:220] = 42

with slabitz.Decoder(device=0) as dec:
    # Encode on the GPU (slabitz.ZSTD or slabitz.LZ4)
    chunk = dec.encode(frame, codec=slabitz.ZSTD)

    # Inspect the filter-32008 header
    codec = slabitz.codec_of_chunk(chunk)
    geom = slabitz.geom_from_chunk(chunk, frame.dtype)

    # Decode back on the GPU
    out, err = dec.decode([chunk], codec, frame.dtype, frame.shape)
    dec.wait()
    assert (err.get() == 0).all()

    decoded = out.get()[0]
    assert np.array_equal(decoded, frame)
```

## 2. HDF5 (`h5py` + `hdf5plugin`) round-trip

`slabitz` produces and consumes standard HDF5 filter-32008 chunks. You can
write GPU-encoded chunks directly with `h5py`'s `write_direct_chunk` and read
them with `hdf5plugin`, or read raw chunks with `read_direct_chunk` and decode
them on the GPU. See `examples/hdf5_roundtrip.py`:

```python
import h5py
import hdf5plugin

with h5py.File("out.h5", "w") as f:
    ds = f.create_dataset(
        "data",
        shape=frames.shape,
        dtype=frames.dtype,
        chunks=(1,) + frames.shape[1:],
        **hdf5plugin.Bitshuffle(nelems=253952 // frames.dtype.itemsize, cname="zstd"),
    )
    for i, chunk in enumerate(chunks):
        ds.id.write_direct_chunk((i, 0, 0), chunk)
```

## 3. Zero-copy GPU handoff (CuPy / PyTorch)

`dec.decode(...)` returns a device array implementing `__cuda_array_interface__`
v3 and `__dlpack__`:

```python
import cupy as cp
import torch

out, err = dec.decode(chunks, slabitz.ZSTD, np.uint16, (2162, 2068))
dec.wait()

cp_arr = cp.from_dlpack(out)     # or cp.asarray(out)
pt_arr = torch.from_dlpack(out)  # zero-copy view on GPU
```

## 4. Device-resident streaming (`decode_device` / `encode_device`)

For pipelines where data stays on the GPU, pre-allocate device buffers once and
pass a CUDA stream (`CuPy` stream, driver `Stream`, or integer `CUstream`
handle). After warmup, `decode_device` and `encode_device` perform **zero
hot-path device allocations** and return without synchronizing the host:

```python
dec.decode_device(
    d_src, offsets, lengths, d_out,
    codec=slabitz.ZSTD, geom=geom, err=d_err, stream=stream,
)
# ... queue downstream GPU reduction on `stream` ...
dec.wait()
```
