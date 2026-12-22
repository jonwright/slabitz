# T32: Correctness fixes in the C library, the Python package and the examples

Status: done (report: reports/T32.md)
Executor: Claude (C runtime and Python); the worker may draft the tests in Part C
Depends on: T31
Branch: `t32-correctness-fixes`
Audit items (`release_audit.md`): A1, A2, A8, A9, A10, A11, B1, B3, B4, B12,
B13, B15, B16, B17, B18. Also moved here from T27 Part B: items 7-9 (Python
validation).

## Background

The audit found defects that give wrong results, lose errors, or report the
wrong cause. Each fix gets a test that fails without it. The API itself does not
change shape here: renames, new codecs and the encoder's blocking behaviour are
T33's job. This task does have one break: the three-element tuple form of
`decode` is removed (B1).

## Decided

- **B1:** remove the `(buf, offsets, lengths)` tuple form of `Decoder.decode`;
  the `offsets=`/`lengths=` keywords already cover it. A tuple of chunks then
  means a list of chunks, whatever its length. Record this as a break in
  `CHANGELOG.md`.
- **B3:** `decode_device` raises `ValueError` for ZSTD when `src` carries its
  size (`__cuda_array_interface__` shape) and that size is below
  `max(offsets + lengths) + 64`. A raw pointer cannot be checked; its docstring
  says so. The examples allocate the slack.
- **A8:**
  - every environment variable is read once, in `sbz_ctx_create`, into the
    context;
  - `SLABITZ_DEBUG_SYNC` uses `atoi(...) > 0` like the others;
  - test-only switches (`SLABITZ_FORCE_OVERFLOW`, `SLABITZ_LZ4_FUSED`,
    `SLABITZ_ZSTD_FUSED`, `SLABITZ_CHECK_SYNC`) stay in release builds, so the
    test suite can run on the wheel.

  The documentation table is T27's job; this task writes its content into the
  report.
- **A9:**
  - `sbz_zstd_decode` with `frames != NULL` and `n == 0` returns
    `SBZ_ERR_ARGS`, as `sbz_zstd_frame_sizes` does;
  - over 4 GiB of input, both return `SBZ_ERR_LIMIT`.
- **A11:** reject a bitshuffle chunk whose decoded size is over 4 GiB, before
  any accumulation, with `SBZ_ERR_LIMIT`.

## Part A: C library

1. **A1:**
   - every early `SBZ_ERR_ARGS` return of a public call clears the context's
     message and sets one that names the argument (`fail()`);
   - `sbz_ectx_create` failing in `sbz_bshuf_encode_device` sets a message;
   - check every public entry point in `src/sbz_chain.c` for this and list
     them in the report.
2. **A2:** an encoder allocation failure returns `SBZ_ERR_NOMEM`, with the
   backend's message (`sbz_encode.c` `ensure_buf` and its callers).
3. **A9:**
   - `ctx_query_impl` copies the backend's message into the context's;
   - `ctx_wait_impl` reports both errors when the encode and the decode fail
     (the first code; a message holding both);
   - the two `sbz_zstd_*` cases as decided above.
4. **A10:** the encoder synchronises before it frees device or pinned memory
   (`ensure_buf` growth, `sbz_ectx_destroy`). `sbz_ctx_destroy` waits for both
   chains before destroying either.
5. **A11:** as decided above.
6. **A8:** as decided above.

## Part B: Python package and examples

1. **B1:** remove the tuple form, as decided above.
2. **B3:** the slack check, as decided above. `examples/hdf5_roundtrip.py` and
   `examples/bench_simple.py` add 64 zero bytes after the uploaded chunks.
3. **B4:** `encode()` copies back only `total_out` bytes
   (`d_dst[:total_out].get()`).
4. **B12:** with several queued calls, the exception raised by `wait()` says
   which call failed (a `call` attribute, counted from 0 since the last
   `wait()`). `Unsupported` and `LimitError` carry `codes`, as `CorruptChunk`
   does.
5. **B13:** `_coerce_geom` range-checks `elem_size` (1, 2, 4 or 8),
   `chunk_bytes` and `block_bytes` before the ctypes conversion; negative or
   oversized values raise `ValueError`.
6. **T27 B7:** `geom_from_chunk` accepts only element sizes 1, 2, 4 and 8.
7. **T27 B8:** in `encode` and `encode_device`, `block_bytes=None` means the
   default; `0` raises `ValueError`.
8. **T27 B9:** the `encode_device` docstring explains `elem_size`: a `uint8`
   view of `uint16` frames needs `elem_size=2`.
9. **B15:** the examples no longer put the repository root on `sys.path`. Their
   docstrings say: with an installed wheel, run them as they are; from a built
   checkout, run them with `PYTHONPATH=.`.
10. **B16:** fix the `bench_simple.py` docstring: it checks GPU encode against
    GPU decode, plus hdf5plugin decoding of the GPU chunks. Label the CPU
    columns as "HDF5 write+read (CPU)" and the GPU columns as "device-resident,
    no transfers". Add one cross-check: hdf5plugin decodes the GPU chunks, and
    the result is compared to the frames.
11. **B17:** `hdf5_roundtrip.py` accepts only 3-D datasets (frames, rows,
    columns), with a clear error for anything else.
12. **B18:**
    - Check whether `decode()` can drop its pinned buffer while a queued copy
      still reads it, on an error after `cuMemcpyHtoDAsync`.
    - If it can, keep the buffer in the pending set until the next `wait()`.
    - Report the finding either way.

## Part C: tests

One test per fix, in `tests/test_python.py` or in the C-level script it belongs
to (`tests/run_api.py`). Each test fails on `main`:

- A1: an ARGS error after a failing call: the message names the new
  argument, not the old error.
- A2: force an encoder allocation failure (oversized batch, or
  `SLABITZ_FORCE_OVERFLOW`-style injection): the result is `SBZ_ERR_NOMEM`,
  raised in Python as the NOMEM class (`SlabitzError` until T33).
- A9: `sbz_zstd_decode(frames=non-NULL, n=0)` returns `SBZ_ERR_ARGS`.
- A11: a hand-made chunk header claiming more than 4 GiB returns
  `SBZ_ERR_LIMIT`.
- B1: `decode((c0, c1, c2), ...)` decodes three chunks.
- B3: a zstd `decode_device` with no slack raises `ValueError`.
- B4: covered by the existing round trip. Add a test that `encode()` reads back
  at most `total_out + 64` bytes (count the bytes in the copy wrapper).
- B12: two queued calls, the second one corrupt: `wait()` raises with
  `call == 1` and the right indices.
- B13: `elem_size=-1` raises `ValueError`.
- T27 B7: a 3-byte dtype raises `ValueError`.
- T27 B8: `block_bytes=0` raises `ValueError`; `None` still encodes.

## Acceptance

From the worktree, with `. $SLABITZ_DEV_ROOT/env.sh` and `export PYTHONPATH=$PWD`:

1. `sbz test`, `sbz test-kernels` and `sbz pytest` pass. Report the new tests
   by name; each prints a compared count or asserts on a value.
2. Python 2.7: the T30 command gives the same pass count.
3. All three examples pass under Python 3 and 2.7, as T29b ran them.
4. `sbatch bench/slurm/gate.sbatch --compare` passes (the change is in
   `src/`).
5. ASan: `make build/fuzz_encode` and the T19 50k-case run, with 0 findings.
6. `compute-sanitizer --tool memcheck` on `tests/run_api.py`: 0 errors.
7. `sbz lint` gives 0 findings.

## Reviewer checks

- Revert each fix on its own (A1, A2, A9, A11, B1, B3, B12, B13): its test
  fails.
- Set `SLABITZ_DEBUG_SYNC=0`: no per-stage syncs. Compare the
  `SLABITZ_PROFILE` op counts.
- Change an environment variable between two calls on one context: the
  second call behaves as the first (the value was read at create).

## Report

`docs/archive/dev/reports/T32.md` holds:
- each fix with its test;
- the B18 finding;
- the environment-variable table (name, effect, read when, test-only or not);
- the gate output.
