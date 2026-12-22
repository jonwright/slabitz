# T33: The public API: what is exported, `Codec`, device arrays, uncompressed bitshuffle

Status: todo
Executor: Claude. The worker may draft the docstrings and `docs/api.md` from the
code; Claude checks them.
Depends on: T32, T19b (the gate must cover the encoder before its code moves)
Branch: `t33-public-api`
Absorbs:
- T28 (encoder API: narrow mode as a parameter, scratch size, `stream=` on
  `encode()`);
- T27 Part B items 1-6 (the header contract).

Audit items (`release_audit.md`): A3, A4, A5, A7 (`slabitz.h` wording), B2, B5,
B6, B7, B8, B9, B10, B11.

## Background

The release library exports about 32 internal `sbz_dctx_*`/`sbz_ectx_*` symbols
next to the 15 public ones. Python users then reach for private modules:
- The examples import `slabitz._backend_drv` for device arrays and streams.
- The array type `decode()` returns is documented nowhere.
- The class that encodes is called `Decoder`.
- `sbz_bshuf_encode_device` blocks the host on every fifth queued call, although
  the header says it does not.
- `Decoder.encode()` flushes every earlier queued call and raises their errors.

On 2026-12-16 the maintainer decided:
- hide the internals and export a deliberate list: encode and decode for
  bitshuffle-LZ4, bitshuffle-zstd, and bitshuffle with no compression;
- rename the class to `Codec`, keeping `Decoder` as an alias;
- export a device-array and stream surface whose CUDA interop is documented,
  as `bslz4_to_sparse` does it.

## Decided

### Exported C API (`include/slabitz.h`), the full list

| Group | Functions |
|---|---|
| Library | `sbz_version` |
| Context | `sbz_ctx_create`, `sbz_ctx_destroy`, `sbz_ctx_device`, `sbz_ctx_error`, `sbz_ctx_wait`, `sbz_ctx_query`, `sbz_ctx_alloc_count` |
| Chunk inspection | `sbz_bshuf_output_bytes` |
| Decode | `sbz_bshuf_decode` (host input), `sbz_bshuf_decode_device` |
| Encode | `sbz_bshuf_encode_bound`, `sbz_bshuf_encode_scratch_bytes` (new, from T28), `sbz_bshuf_encode_device` |
| Plain zstd frames | `sbz_zstd_decode`, `sbz_zstd_frame_sizes` (public since 0.0.1, kept; C only) |

### Codecs

- `SBZ_CODEC_LZ4 = 1` and `SBZ_CODEC_ZSTD = 2`, as today.
- **New: `SBZ_CODEC_BITSHUFFLE = 3`**, bitshuffle with no compression (filter
  32008 `cd_values[4] = 0`). This chunk has no 12-byte header: the output is
  `bshuf_bitshuffle` of the frame (`bitshuffle/src/bshuf_h5filter.c`). The
  caller gives the block size, from the dataset's `cd_values[3]`; 0 means
  bitshuffle's default, `bshuf_default_block_size(elem_size)`. Check that
  function in the vendored source and write down its value.
- `codec_of_chunk` cannot detect this codec; its docstring says so.
- The encode bound for this codec is the raw size.
- The tails (a frame that is not a whole number of blocks, and an element count
  that is not a multiple of 8) follow `bshuf_bitshuffle`.
- Python: `slabitz.BITSHUFFLE`, also accepted as the string `'bitshuffle'`.
- Implement it with the existing kernels where possible:
  - encode with the `BitShuffleEncode` stage writing straight to `dst`;
  - decode with the `BitUnshuffleWarp` and `BitUnshuffleSlow` paths.

  A new entry point follows every kernel rule in `AGENTS.md` (one cubin per
  kernel, wave-op trip counts, `tools/build_all.py`, the kernel ID, sm_35 and
  the fatbins).

### Options struct for encode and decode

The encoder's narrow mode now (T28), and centre + zigzag next (T34), both need
a per-call parameter. Add one now, so that T34 adds fields rather than changing
signatures:

```c
typedef struct sbz_options {
    uint32_t size;    /* sizeof(sbz_options) as the caller compiled it */
    uint32_t flags;   /* SBZ_OPT_*; 0 = defaults */
    /* T34 adds: uint64_t center; */
} sbz_options;
```

- `sbz_bshuf_decode`, `sbz_bshuf_decode_device` and `sbz_bshuf_encode_device`
  take a `const sbz_options *opts`; NULL means the defaults.
- The library reads only the first `size` bytes, so an older caller stays
  valid.
- Flags here: `SBZ_OPT_ENC_WIDE` (narrow mode off), which replaces
  `SLABITZ_ENC_NARROW=0`. Remove that variable.
- This breaks the 0.0.1 signatures. Pre-1.0, say so in `CHANGELOG.md`.

### Symbols, soname and install

- `SBZ_API` stays the public marker. Internal declarations (`src/sbz_chain.h`,
  `src/sbz_encode.h`, `src/sbz_backend.h`) use a new `SBZ_INTERNAL`:
  - in the release library it gives hidden visibility;
  - with `-DSBZ_EXPORT_INTERNAL` it gives default visibility.
- `make` builds both `build/libslabitz.so` (release) and
  `build/libslabitz_internal.so` (same sources, internal symbols visible).
- The tests load the internal library through the one loader T31 made
  (`tests/sbzlib.py`).
- `tests/test_python.py`, the examples and the wheel use only the release
  library.
- The wheel ships only the release library.
- The release library gets the soname `libslabitz.so.0`.
- `make install` installs the following, and fails with a clear message when
  the fatbins are not built:
  - `libslabitz.so.<version>` with the links `.so.0` and `.so`;
  - the header;
  - the fatbins with `sbz_kernels.id`, in `$(PREFIX)/lib/slabitz/kernels`.
- Kernel lookup order, in C:
  1. the `kernel_dir` argument;
  2. `SLABITZ_KERNEL_DIR`;
  3. `<libdir>/kernels` (the wheel);
  4. `<libdir>/slabitz/kernels` (`make install`).

  The README's "or `build/`" belongs to the Python side (`slabitz/_lib.py`);
  say so there.

### Python package

- **`slabitz.Codec`** is the class; `slabitz.Decoder = Codec` stays as an
  alias. Docs and examples use `Codec`.
- **`slabitz.cuda`** is the public device module:
  - `Stream`, `empty`, `zeros`, `asarray`, `synchronize`;
  - the array class `ndarray`, with its methods `get`, `set`, `view` and
    `fill`, plus `record_stream` if kept;
  - `__repr__`, and `__array__` (it calls `get()`).

  The code may stay in `_backend_drv.py`; `slabitz.cuda` re-exports it with
  docstrings. The examples import only `slabitz` and `slabitz.cuda`.
- **Arrays returned by `Codec.decode()`:**
  - they keep a reference to their pending call;
  - `get()`, `__array__`, `__dlpack__` and `__cuda_array_interface__` run
    `wait()` first while that call is still pending, so a user cannot read
    unfinished or to-be-retried output.

  The `__cuda_array_interface__` and `__dlpack__` docstrings say this. Arrays
  the caller passes to `decode_device` are the caller's: their docstrings say
  to call `wait()` before reading them.
- **Exceptions:**
  - `CudaError` becomes a subclass of `SlabitzError` and is exported;
  - new `NoDevice(SlabitzError)`: `Codec()` raises it when there is no driver
    or no GPU (`import slabitz` still works without a GPU);
  - new `OutOfMemory(SlabitzError, MemoryError)` for `SBZ_ERR_NOMEM`;
  - `SBZ_ERR_ARGS` stays `ValueError`, and is documented.
- **`encode()`:**
  - an ndarray with `ndim == 3` is encoded one chunk per frame along axis 0
    and returns a list;
  - `ndim <= 2` is one frame and returns `bytes`, as today. This is a change
    for 3-D input; put it in `CHANGELOG.md`.
- **`encode()` no longer raises the errors of earlier calls and does not drop
  their state.** It waits for its own call only. If that needs an internal C
  call (a per-call event), add one; it is not part of the public list.
- **Constants:**
  - add `slabitz.ENCODE_BLOCK_BYTES = {LZ4: 57344, ZSTD: 253952, BITSHUFFLE:
    8192}`, used everywhere instead of the hard-coded numbers;
  - `DEFAULT_BLOCK_BYTES` keeps its value. Its docstring says it is the block
    size a decoder uses when a chunk header says 0.
- **Docstrings** of every public name are numpy style (Parameters, Returns,
  Raises). They cover:
  - `stride` (0 = packed);
  - `err=None` losing per-chunk indices;
  - raw pointers being accepted;
  - `codec=None` inference;
  - one `Codec` per thread.

  `docs/api.md` is regenerated from them by hand, as one page.

### Encoder (A3, from T28)

- `sbz_bshuf_encode_device` does not block the host. Use per-slot events like
  the decoder's `stage_reserve` (`sbz_chain.c`), in place of the
  `queued_since_sync >= 4` drain and the sync in `ensure_stage`. If a growth
  must wait, it waits on the one slot's event.
- `sbz_bshuf_encode_scratch_bytes(elem_size, block_bytes, nframes,
  frame_bytes, codec)` returns the scratch a call will allocate. Python:
  `slabitz.encode_scratch_bytes(...)`.
- `Codec.encode()` takes `stream=`.

### Header contract (from T27 Part B 1-6)

Check each item against `src/` before writing it in `include/slabitz.h`:
1. thread safety;
2. stream lifetime through `sbz_ctx_wait`;
3. `dev_err` sizing for `sbz_zstd_decode` with `frames == NULL`;
4. `host_src` with `dev_src != 0`;
5. `sbz_zstd_frame_sizes` with more than `n` frames;
6. the encoder constraints (`elem_size`, `block_bytes`, pieces, bound).

Also:
- the new codec and the options struct;
- line 1 says "decoder and encoder";
- `sbz_ctx_create` says "context".

## Acceptance

From the worktree, with `. $SLABITZ_DEV_ROOT/env.sh` and `export PYTHONPATH=$PWD`:

1. `nm -D --defined-only build/libslabitz.so | awk '$2=="T"{print $3}' | sort`
   equals the list above (compare with a sorted list; put both in the report).
   `readelf -d build/libslabitz.so` shows `SONAME libslabitz.so.0`.
2. `sbz test`, `sbz test-kernels` and `sbz pytest` pass (the tests on the
   internal library). Python 2.7, with the T30 command, gives the same pass
   count.
3. **Uncompressed bitshuffle:**
   - encode and decode byte-identical to `bitshuffle.bitshuffle` /
     `bitunshuffle` for u8, u16, u32 and u64;
   - block sizes 0 (default), 8 KiB, 56 KiB and 248 KiB;
   - frames with a partial last block, and an element count not a multiple
     of 8.

   Also cross-checked through hdf5plugin: write with `Bitshuffle(cname='none')`
   (or the hdf5plugin 2.3.2 form under 2.7), read raw chunks, decode on the GPU.
   Print compared bytes, nonzero.
4. **Encoder not blocking:** queue 16 `encode_device` calls on one context
   from a host thread, and time each call's return.
   - No call returns later than 1 ms after it was made, while the GPU queue
     takes over 50 ms.
   - The same test on `main` shows the stall.
   - Put both timings in the report.
5. **Python:**
   - `Codec` and `Decoder` are the same class;
   - `slabitz.cuda` arrays pass a round trip through cupy and torch where they
     are installed (T27 F2 checks it on the release candidate);
   - `get()` before `wait()` returns the final data. Test it with a forced
     RETRY: `SLABITZ_FORCE_OVERFLOW`;
   - `Codec()` with `CUDA_DRIVER` pointing to a missing library raises
     `NoDevice`;
   - `encode()` after a corrupt `decode()` returns its chunks, and the next
     `wait()` raises the decode's error.
6. `make install PREFIX=tmp/t33-public-api/inst` installs the files as decided.
   A C test program, built against the installed header and linked with
   `-L.../lib -lslabitz`, finds the kernels with `SLABITZ_KERNEL_DIR` unset, and
   decodes one chunk.
7. The wheel (`sbz wheel`) holds `libslabitz.so` and no
   `libslabitz_internal.so`. `test_python.py` passes against the installed
   wheel, as in T27 acceptance 4.
8. Gate: `sbatch bench/slurm/gate.sbatch --compare` passes, including the
   encode cells from T19b. If the encode cells got faster, refresh the baseline
   in the same commit (AGENTS.md rule).
9. `sbz lint` gives 0 findings. `examples/*.py` import nothing private
   (`grep -n '_backend_drv\|_lib' examples/` prints nothing).

## Reviewer checks

- Add `SBZ_API` to one internal function: acceptance 1 fails.
- Put back the `queued_since_sync >= 4` drain: acceptance 4 fails.
- Remove the implicit wait from `ndarray.get()`: the forced-RETRY test in
  acceptance 5 fails.
- Swap two planes in the bitshuffle encoder output (one line): acceptance 3
  fails against `bitshuffle.bitshuffle`.
- Pass an `sbz_options` with `size = 4` (an older caller): the call uses the
  defaults for every field past `flags`.

## Report

`docs/archive/dev/reports/T33.md` holds:
- the symbol list and its check;
- every acceptance command with its output;
- the API changes for `CHANGELOG.md`: tuple form (from T32), options struct,
  3-D encode, `Codec`, exceptions;
- the gate output;
- the decisions taken.
