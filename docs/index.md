# slabitz

**GPU bitshuffle-ZSTD and bitshuffle-LZ4 decoder and encoder for HDF5 filter 32008.**

`slabitz` accelerates compression and decompression of X-ray detector frames
stored in the HDF5 bitshuffle container format (filter ID `32008`, compatible
with `hdf5plugin` and [`pac-zstd`](https://github.com/jonwright/pac-zstd)).

## Features

- **Decode & Encode on NVIDIA GPUs:**
  - **Bitshuffle-ZSTD:** DirectStorage GPU zstd shaders ported to Slang/CUDA
    (decode) and a plane-aware GPU bitshuffle-zstd encoder (`-0.78%` smaller
    than [`pac-zstd`](https://github.com/jonwright/pac-zstd) across the 12-case detector matrix).
  - **Bitshuffle-LZ4:** Slang port of the nvCOMP LZ4 decoder with fused
    decode+unshuffle, plus a GPU bitshuffle-LZ4 encoder (byte-identical to `pac`).
- **Python & C APIs:**
  - Pure-`ctypes` Python package (`slabitz`) supporting `numpy`,
    `__cuda_array_interface__` v3, and `__dlpack__` (CuPy, PyTorch).
  - Non-blocking C API (`include/slabitz.h`) over the CUDA driver API
    (`libcuda.so.1` via `dlopen`), with zero hot-path device allocations.
- **Broad GPU support:** Runs from Kepler (`sm_35`) through Ada/Hopper
  (`sm_89`/`sm_90`) and newer via PTX.

## Current Status & Limits

- **Installation:** Build the wheel (`pixi run wheel` / `sbz wheel`) and
  `pip install dist/slabitz-*.whl` (`py2.py3-none-manylinux_2_17_x86_64` /
  `ppc64le`, bundling `libslabitz.so` and all 30 portable fatbins), or run from
  a built checkout (`PYTHONPATH=.`).
- **Supported element sizes:** `uint8`/`int8` (1 B), `uint16` (2 B),
  `uint32` (4 B), `uint64` (8 B); block sizes 8 KiB – 256 KiB (any multiple
  of `8 * elem_size`).
- **Out of scope / limits:**
  - Zstd dictionaries are rejected (`Unsupported`).
  - Zstd windows `>= 2^29` bytes are rejected (`Unsupported`).
  - Plain `.zst` streams without `Frame_Content_Size` are rejected (`Unsupported`);
    bitshuffle-zstd chunks without FCS are supported.
  - **Security:** Valid frames are memcheck-clean and host walks are
    bounds-checked. The GPU decode kernels check the block sizes, FSE and
    Huffman table headers that a byte-mutation fuzz found to cause faults
    (0 faults in 20,008 corrupt inputs), but that is a test, not a proof.
    **Do not decode untrusted data.**

## Authors & License

- **Project direction:** @jonwright.
- **GPU decoder:** Ported and developed with Claude (Anthropic) and DeepSeek V4
  (served at ESRF).
- **GPU encoder:** Bitshuffle transpose and plane-aware LZ4/zstd encoders were
  developed by Neon and Hydrogen running in Antigravity on a home computer with
  an NVIDIA GeForce GTX 1050 Ti.
- **Code review & hardening audits:** DeepSeek V4.1 Flash identified the
  encoder safety, testing, and regression items fixed prior to merge.

Bug reports may be looked at.

MIT License, Copyright (c) 2026 European Synchrotron Radiation Facility (ESRF)
and Jon Wright.
