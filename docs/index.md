# slabitz

**Bitshuffle HDF5 chunks (filter 32008) compressed and decompressed on NVIDIA GPUs,
from Python and C.**

```bash
pip install slabitz
```

- **Decodes and encodes** bitshuffle-LZ4, bitshuffle-zstd and uncompressed bitshuffle:
  the chunks `hdf5plugin` reads and writes.
- **Stays on the GPU.** Calls queue work on your CUDA stream and return, between
  buffers you own. Decoded frames go to cupy, torch, jax or numba without a copy.
- **Needs only the driver.** One wheel for any Python from 2.7, with the kernels for
  every GPU from Kepler (`sm_35`) to Hopper (`sm_90`), and PTX for newer ones.
- **Works from C:** one header, one library, no CUDA toolkit.

Start with the [quickstart](quickstart.md). The [benchmarks](benchmarks.md) say how
fast it is.

## Requirements

Linux on x86_64 or ppc64le, an NVIDIA GPU and its driver: version 525 or later (CUDA 12)
for Maxwell (`sm_50`) and newer cards, 340 for Kepler. Tested on L40S, V100 (POWER9),
GTX 1050 Ti and GTX TITAN Black.

## Limits

!!! warning "Do not decode data you do not trust"
    The headers are checked on the host and the compressed blocks on the GPU, and
    20,000 corrupted inputs gave no GPU fault. That is a test and not a proof.

- **Elements** of 1, 2, 4 or 8 bytes.
- **Block sizes** of 8 KiB to 256 KiB are tested; any multiple of 8 elements is
  accepted.
- **Size of one call:** at most 4 GiB of frames in an encode, 4 GiB of output in an LZ4
  decode, 1 GiB of output in a zstd decode. Split larger batches.
- **zstd:** frames that need a dictionary, or a window of 512 MiB or more, are refused.
  Checksums are skipped, not verified.
- **Plain zstd frames** (not in a bitshuffle chunk) can be decoded from C only, and must
  say their content size, as `zstd file` writes them and a stream from a pipe does not.
  Bitshuffle-zstd chunks need not.

## Bugs and source

[github.com/jonwright/slabitz](https://github.com/jonwright/slabitz): please report bugs
as [issues](https://github.com/jonwright/slabitz/issues). MIT License, Copyright (c) 2026
European Synchrotron Radiation Facility (ESRF) and Jon Wright.
