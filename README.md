# slabitz

slabitz compresses and decompresses bitshuffle HDF5 chunks (filter 32008:
bitshuffle-LZ4, bitshuffle-zstd and bitshuffle alone) on NVIDIA GPUs, from Python and
from C. It is written for X-ray detector data: frames arrive compressed, are decoded
on the GPU, and stay there for whatever comes next.

```bash
pip install slabitz
```

The wheels are for Linux on x86_64 and ppc64le, for any Python from 2.7, and need only
numpy.

## Requirements

- An NVIDIA GPU from Kepler (`sm_35`) on, and its driver. No CUDA toolkit is needed.
- The driver must support CUDA 12 (version 525 or later) for Maxwell (`sm_50`) and
  newer cards; driver 340 is enough for Kepler.

Tested on L40S (`sm_89`), V100 (`sm_70`, on POWER9), GTX 1050 Ti (`sm_61`) and GTX
TITAN Black (`sm_35`). GPUs newer than `sm_90` use PTX, compiled by the driver.

## Example

```python
import numpy as np
import slabitz

frames = np.random.poisson(1.0, size=(8, 2162, 2068)).astype(np.uint16)

with slabitz.Codec(device=0) as gpu:
    chunks = gpu.encode(frames, codec=slabitz.ZSTD)       # a list of bytes, one per frame
    out, err = gpu.decode(chunks, slabitz.ZSTD, frames.dtype, frames.shape[1:])
    gpu.wait()                                            # raises if a chunk was corrupt
    assert np.array_equal(out.get(), frames)              # out is an array on the GPU
```

The chunks are what `hdf5plugin` reads and writes, so they can go to and come from a
file with h5py's `write_direct_chunk` and `read_direct_chunk`. `out` goes to cupy,
torch, jax or numba without a copy. `decode_device` and `encode_device` work between
buffers that are already on the GPU, on your own CUDA stream.

More in `examples/`:

- [`quickstart.py`](examples/quickstart.py): encode and decode;
- [`hdf5_roundtrip.py`](examples/hdf5_roundtrip.py): through an HDF5 file, checked
  against `hdf5plugin`;
- [`interop.py`](examples/interop.py): cupy, torch, jax, numba and pycuda;
- [`c/decode_encode.c`](examples/c/decode_encode.c): the same from C;
- [`bench_simple.py`](examples/bench_simple.py): throughput against `hdf5plugin` on
  the CPU.

## From C

One header, [`include/slabitz.h`](include/slabitz.h), and one library with no
dependency but the C library: it opens the CUDA driver when a context is created.
Calls queue work on your stream and return.

```bash
make install PREFIX=/opt/slabitz      # the library, the header and the GPU kernels
cc -I/opt/slabitz/include prog.c -L/opt/slabitz/lib -lslabitz -lcuda
```

`make install` needs the kernels built first: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Limits

- **Do not decode data you do not trust.** The headers are checked on the host and the
  compressed blocks on the GPU, and 20,000 corrupted inputs gave no GPU fault, but that
  is a test and not a proof.
- Elements of 1, 2, 4 or 8 bytes.
- At most 4 GiB in one encode call, and 1 GiB of output in one zstd decode call.
- zstd frames that need a dictionary or a window of 512 MiB or more are refused. Zstd
  checksums are not verified.

The API is not stable before version 1.0. Changes are in
[CHANGELOG.md](CHANGELOG.md).

## Documentation

- [Quickstart](docs/quickstart.md)
- [Other GPU libraries](docs/interop.md)
- [API reference](docs/api.md)
- [Benchmarks](docs/benchmarks.md)
- [Building, testing and contributing](CONTRIBUTING.md)

Please report bugs as [GitHub issues](https://github.com/jonwright/slabitz/issues).

## Where the code comes from

- **zstd decoder:** Microsoft's DirectStorage GPU zstd shaders (HLSL), compiled to CUDA
  with [Slang](https://shader-slang.org).
- **LZ4 decoder:** a Slang port of the nvCOMP decoder that
  [bslz4_to_sparse](https://github.com/jonwright/bslz4_to_sparse) uses.
- **Encoders:** bitshuffle and plane-aware LZ4 and zstd encoders, after
  [pac-zstd](https://github.com/jonwright/pac-zstd).

Jon Wright directed the project and tested it on the hardware. Claude (Anthropic),
with DeepSeek V4 served at ESRF as its worker, wrote the decoder, the host library,
the tests and the documentation. To the best of our knowledge the GPU encoder was
written by Gemini in Google Antigravity.

MIT License, Copyright (c) 2026 European Synchrotron Radiation Facility (ESRF) and Jon
Wright: see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
