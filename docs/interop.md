# Other GPU libraries

slabitz takes and returns GPU arrays through `__cuda_array_interface__` and DLPack, so
it needs none of these libraries and works with all of them.
[`examples/interop.py`](https://github.com/jonwright/slabitz/blob/main/examples/interop.py)
runs every case on this page with the libraries it finds.

## Decoded frames

`decode` returns a `slabitz.cuda.ndarray`. None of these copies:

```python
out, err = gpu.decode(chunks, slabitz.ZSTD, "uint16", (2162, 2068))

a = cupy.asarray(out)
t = torch.from_dlpack(out)                      # uint16 needs torch 2.3 or later
j = jax.dlpack.from_dlpack(out)
n = numba.cuda.from_cuda_array_interface(out.__cuda_array_interface__, owner=out)
```

**When is it complete?** Handing `out` over waits for the decode, and raises its error if
there was one. After that, any stream may use it.

**Whose memory is it?** The array's. The other library keeps `out` alive while its own
array exists (for numba, that is what `owner` does), also after the `Codec` is closed.

pycuda takes an address. `out.ptr` does not wait, so do that yourself, and keep `out`:

```python
import pycuda.autoprimaryctx                    # slabitz uses the primary context too
gpu.wait()
g = pycuda.gpuarray.GPUArray(out.shape, out.dtype, gpudata=out.ptr)
```

## Without waiting, on your own stream

Decode into an array of the other library, on its stream, and queue what comes next:

```python
frames = cupy.empty((n, 2162, 2068), cupy.uint16)
status = cupy.empty(n, cupy.int32)
with cupy.cuda.Stream() as stream:
    gpu.decode_device(src, offsets, lengths, frames, codec=slabitz.ZSTD,
                      geom=geom, err=status, stream=stream)
    total = frames.sum(axis=0)                  # runs after the decode
    gpu.wait()                                  # before src is reused
```

`stream` may be a cupy or torch stream, a `slabitz.cuda.Stream` or the integer value of a
`CUstream`. To use the result on another stream before `wait`, connect the two with an
event, as for any other GPU work. The same goes for the upload of `src`: do it on
`stream`, as `cupy.asarray` does inside the `with` block. A copy from ordinary host
memory can return before its last bytes are on the GPU.

If a zstd call needs more scratch memory than was reserved it is decoded inside `wait`
(its `status` entries are `-9` until then), so what was computed before is wrong for that
call. It happens at most a few times, while the `Codec` learns how much the data needs.
Look at `status`, or compute again.

## Encoding

`encode_device` takes any of these arrays as `src` and `dst`:

```python
block = slabitz.ENCODE_BLOCK_BYTES[slabitz.LZ4]
bound = slabitz.encode_bound(2, block, n, frame_bytes)
dst, offs = cupy.empty(bound, cupy.uint8), cupy.empty(n + 1, cupy.uint64)
gpu.encode_device(frames, dst, chunk_offs=offs, codec=slabitz.LZ4, nframes=n)
gpu.wait()
offs = offs.get()                               # chunk i is dst[offs[i]:offs[i + 1]]
```

The element size comes from the array's dtype. For a `uint8` view of `uint16` frames pass
`elem_size=2`, or they are compressed badly.

## Without any of them

`slabitz.cuda` has the few things a program needs:

```python
import slabitz.cuda as cuda

stream = cuda.Stream()
frames = cuda.empty((16, 2162, 2068), "uint16")
src = cuda.asarray(host_array)
host = frames.get()
```
