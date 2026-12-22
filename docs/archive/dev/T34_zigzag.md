# T34: Centre + zigzag before bitshuffle (from neoshuf)

Status: done 2026-12-22 ([report](reports/T34.md)), with a changed C API and more scope:
the maintainer asked for the v0.0.1 calls as they were, so zigzag has its own calls
instead of a field in `sbz_options`; one centre per block is possible, and negative ones
for signed data; and a sparse encoding without a file format was added.
Executor: Claude for the kernels and the C/Python API; the worker drafts the tests
and the ratio table
Depends on: T33 (codecs, `sbz_options`, `Codec`), T19b (the gate covers the
encoder)
Branch: `t34-zigzag`

## Background

neoshuf (`~/git/neoshuf`, `neoshuf_encode_block_zz` / `neoshuf_decode_block_zz`,
merged as `41fb873` on 2026-12-12) maps each element on the fly before
bitshuffle. Here N = 8 * `elem_size` bits, the arithmetic is unsigned modulo
2^N, and `center` is truncated to N bits:

```
encode:  d = x - center
         z = (d << 1) ^ (0 - (d >> (N - 1)))
decode:  x = ((z >> 1) ^ (0 - (z & 1))) + center
```

Values near `center` then give mostly-zero high bit planes, which can raise the
compression ratio. In neoshuf the zigzag is always applied when asked for, so
`center = 0` is not the plain encode. Each element depends only on itself and
`center`: there is no prefix sum.

It is part of the bitshuffle load (encode) and store (decode), with no extra
pass. slabitz has those stages in one place each:
- **encode:** `bse_transpose_group` in `kernels/lib/encode.slangh`, used by
  `BitShuffleEncode`;
- **decode:** `bu_store_group` in `kernels/lib/bit_unshuffle.slangh`, used by
  the fused zstd path in `ExecuteSequences`.

The other decode paths each have their own store: `Lz4DecodeUnshuffle`,
`BitUnshuffleWarp` and `BitUnshuffleSlow`. Find every one with `grep` and list
it in the report. Every decode path applies the inverse, including the unfused
oracles. The `AGENTS.md` fusion rule says the fused and unfused paths must
agree.

## Decided (maintainer, 2026-12-16)

- **An API option, with no file format yet.** The chunks keep the filter-32008
  layout, but a standard reader (hdf5plugin, bitshuffle) decodes them to wrong
  values **with no error**. The caller records that zigzag was used, and the
  centre, for instance as HDF5 dataset attributes. The docs mark the option
  **experimental** and say this plainly. A file format comes later, together
  with neoshuf and pac-zstd.
- **One centre per call**, given by the caller, for every frame of the call.
- **Every codec:** LZ4, zstd and uncompressed bitshuffle (T33).
- **C:**
  - `sbz_options` gains `uint64_t center` after `flags`, plus the flag
    `SBZ_OPT_ZIGZAG`. The flag turns zigzag on; `center` alone does not.
  - Encode and decode take the same options.
  - An older caller's shorter `sbz_options` (by its `size` field) means no
    zigzag.
- **Python:**
  - `center=None` (the default) means off; an integer means on, with that
    centre;
  - it is accepted by `Codec.encode`, `encode_device`, `decode` and
    `decode_device`;
  - a centre outside `[0, 2^N)` raises `ValueError`. The caller passes the
    unsigned value: negative centres for signed data are not accepted.
- **Elements of 1, 2, 4 and 8 bytes.** For 8 bytes the arithmetic is 64-bit
  across two 32-bit words. Slang targets that lack 64-bit integers get no
  special treatment: the existing u64 paths already carry the element as two
  words, and the zigzag carries the borrow between them.
- **Narrow mode** (encoder) works on the zigzagged values: the OR used for
  narrow detection is taken after the transform.
- **Kernels:** each stage changes once, in `kernels/lib/`, as an inline step on
  the element before the transpose (encode) or after it (decode). The kernel
  parameters gain `zz` (`uint32_t`, 0/1) and the centre as two `uint32_t`
  words. Follow all the kernel rules in `AGENTS.md`:
  - `tools/build_all.py`, and commit `src/sbz_kernels_gen.h` and the new
    kernel ID;
  - rebuild `build/sm_35` and `build/kernels`;
  - `tests/kparams.py` `check_args` in every script that launches a changed
    kernel;
  - `sbz test-kernels`.

## Oracles

1. **Python reference:** `tests/zigzag_ref.py` implements the formulas above
   with numpy unsigned arithmetic, followed by the bitshuffle the tests already
   use (`tests/bshuf_compat.py`). It runs on Python 2.7 and 3.
2. **neoshuf itself, when available:**
   - the maintainer builds `$SLABITZ_DEV_ROOT/ext/neoshuf` (agents do not
     download);
   - a test loads it through `NEOSHUF_LIB`, calls `neoshuf_encode_block_zz`,
     and compares the result with slabitz's uncompressed-bitshuffle +
     zigzag output, byte for byte, per block;
   - without `NEOSHUF_LIB` that comparison is NOT RUN (the T30 rule); the
     Python reference still runs.
   - Record neoshuf's commit in the report.

## Part A: kernels and host

Make the kernel changes, the `sbz_options` field and the Python `center=`
argument, as decided above.

## Part B: tests

All tests run with `center` in {0, 1, the type's maximum, around the sign bit
(2^(N-1) - 1, 2^(N-1)), a typical pedestal}. This is the same set as neoshuf's
tests.

1. For u8, u16, u32 and u64, LZ4, zstd and uncompressed bitshuffle, and blocks
   of 8 KiB, 56 KiB and 248 KiB including tails:
   - encode with zigzag, decode with zigzag: the frames come back exactly;
   - the uncompressed-bitshuffle output equals the Python reference, and
     neoshuf when available.
2. Every decode path gives the same output: the fused and unfused LZ4 paths,
   the fused zstd path (blocks up to 32 KiB) and the unfused one, and
   `BitUnshuffleSlow`/`Warp`. Force the unfused paths with the env switches the
   tests already use.
3. Decoding a zigzag chunk without zigzag gives different data. This shows the
   test can tell the two apart.
4. `center` is per call: two calls with different centres on one context both
   decode correctly when queued before one `wait()`.
5. Without zigzag, every existing test passes unchanged (`sbz test`).

## Part C: ratio and speed table (informational, no threshold)

1. **Ratio:** for the 12-case matrix (`bench/docs_matrix.py` datasets), the
   ratio with no zigzag, and with zigzag at two centres:
   - the dataset's median pixel value;
   - the mask fill value: 0 for `mask0`, the type's maximum minus 1 for
     `maskmax-1`.
2. **Synthetic case:** add one case where zigzag should help: Poisson noise
   around a pedestal of 1000 in u16 (`tools/synth`, or a few lines in the
   bench script).
3. **Timing:** encode and decode with zigzag against without. Device time from
   `SLABITZ_PROFILE=1`, median of 7, on `gpu-run`.

## Acceptance

From the worktree, with `. $SLABITZ_DEV_ROOT/env.sh` and `export PYTHONPATH=$PWD`:

1. The Part B tests pass. Each prints a compared byte count, nonzero, under
   Python 3 and 2.7.
2. `sbz test`, `sbz test-kernels` and `sbz pytest` pass.
3. Gate: `sbatch bench/slurm/gate.sbatch --compare` passes with zigzag off.
   The kernels changed, so this is the check that the off path costs nothing.
4. Old cards: the T30 crunch check with `build/sm_35`, run on crunch, with the
   zigzag tests included. Or "not run": T27 Part F item 3 then covers it at the
   new kernel ID.
5. The Part C table is in the report and in `docs/benchmarks.md` (one section,
   marked experimental).
6. `docs/api.md` and the docstrings describe `center=`, including the warning
   that standard readers give wrong values without an error.
7. `sbz lint` gives 0 findings.

## Reviewer checks

- Flip the sign handling in the decode inverse (`z & 1`): Part B test 1 fails
  for every codec.
- Apply the inverse in the fused zstd store only, not in the unfused path:
  Part B test 2 fails.
- Drop the borrow between the two 32-bit words for u64: the u64 cases around
  the sign bit fail.
- Take the narrow-mode OR before the transform: compare the zstd chunk sizes
  with the report's. The ratio must change, or the report must explain why it
  does not.

## Report

`docs/dev/reports/T34.md` holds:
- the list of decode paths and the change in each;
- the new kernel ID;
- the tests with their compared counts;
- the neoshuf comparison, or "not run";
- the Part C table;
- the gate output;
- the decisions taken.
