# T24: Why nvCOMP zstd is faster, and one fused-kernel test

Status: Parts 1-3 done (report `docs/archive/dev/reports/T24.md`): batched ExecuteSequences, 1.18-2.19x on the T24 matrix at 248 KiB, gate pass, baseline refreshed; Part 3 fuses the unshuffle into ExecuteSequences for blocks up to 32 KiB (decode 1.07-1.16x at 8 KiB, unchanged at 248 KiB); merged (PR #44)
Executor: Claude
Depends on: T03 (gate); background in `T20` and `T21d` reports (archive)
Branch: `t24-zstd-vs-nvcomp`

## Background

nvCOMP 6.0.0.12 was timed against slabitz on the 12-case matrix with
`bench/nvcomp_decode.py` and `bench/nvcomp_decode_report.py` (nsys kernel
sums, L40S, 16 frames, 8 KiB LZ4 blocks with nvCOMP LSB-first bitshuffle).

- **LZ4:** slabitz kernel time is 0.83-1.05x of nvCOMP's. No gap.
- **Zstd, like for like** (slabitz unshuffle subtracted): nvCOMP is faster
  in 10 of 12 cells, by 1.0-2.0x. slabitz wins on silicon u16/u32
  `maskmax-1` and ties thaumatin u16 `maskmax-1`. Examples, decode only:
  silicon u16 mask0 942 vs 565 us; ceo2 u16 mask0 3321 vs 1694 us.
- The slabitz unshuffle is 10-45% of its zstd time. nvCOMP has no zstd
  shuffle, so a fair full comparison also needs that cost.
- Launch overhead is not the cause: about 90-100 us per call against
  1.5 ms of GPU time.
- nvCOMP structure from nsys kernel names: one `decompression_kernel` takes
  about 80% of its time, plus five small setup kernels. Literals, sequence
  decode and sequence execution look fused, with no device-memory
  intermediates. slabitz runs them as separate kernels (DirectStorage
  design).
- T20 closed without a change: parallel `ExecuteSequences` prototypes were
  byte-exact but 0.49-1.06x. T21d Huffman literals: -13% on `sm_61`,
  neutral on L40S.

The gap follows the data (largest on literal-heavy ceo2, absent on long-match
`maskmax-1`), which points to design rather than hardware tuning. This task
tests that, cheaply, before any kernel is written.

## Part 1: where does nvCOMP win? (no kernel changes)

1. Per matrix cell, tabulate nvCOMP kernel time, slabitz per-stage time
   (`SLABITZ_PROFILE=1`, synced, so small kernels read high), compressed
   bytes, literal bytes, sequence count and mean match length (from the
   encoder output or `kernels/cpu_ref_*.py`).
2. Fit time per cell against literal bytes and sequence count, for both
   tools. State which feature drives each tool's cost.
3. Time the 8 KiB-vs-248 KiB block effect on nvCOMP zstd (its zstd chunk
   size is the block size here; check whether it changes with block count).

Output: a table in the report and a one-paragraph conclusion: "gap is
literals-bound / sequence-bound / block-count-bound".

## Part 2: fused-kernel test

Only if Part 1 shows the gap tracks sequence count or intermediate traffic.

1. From the Part 1 profile, measure the device-memory round trip between
   sequence decode and `ExecuteSequences` (bytes written and read, and the
   share of the stage times). This is the AGENTS.md fusion condition (3).
2. Prototype one workgroup per block: decode sequences into a groupshared
   tile and execute them in place. Condition (2): at most 16 KB groupshared,
   so check block-size limits and keep the unfused kernels as fallback and
   oracle (env switch).
3. Separately test dropping the unshuffle from the zstd path (time with it
   skipped, output not valid) to bound what a fused decode+unshuffle could
   save: 10-45% of the zstd time.

## Acceptance

1. Report `docs/dev/reports/T24.md` holds the Part 1 table and conclusion,
   with every command and its numbers.
2. If a prototype is built: byte-exact against libzstd on the T06/T07
   subsets and the 366-frame matrix, and a `bench/gate.py --compare` table
   from an idle L40S. Target: at least 20% less decode time on ceo2 u16
   mask0 and no cell beyond the gate thresholds. If it misses, nothing is
   merged and `docs/history.md` records why, as for T20.
3. `sbz test` and `sbz test-kernels` pass, kernel sets rebuilt, and
   `src/sbz_kernels_gen.h` regenerated if kernels changed.

## Reviewer checks

Rerun the nsys comparison on an idle GPU (`nvidia-smi` first). Check that
nvCOMP output was verified against CPU zstd before timing (the harness
asserts this) and that the nvCOMP side used preallocated `out=`. Check the
unfused path still passes when forced.

## Notes

- nvCOMP is internal-use only. Do not bundle it in the MIT wheel. Keep
  harness imports optional (`SLABITZ_NVCOMP_PATH`).
- The harness is committed on this branch (`bench/nvcomp_decode.py`,
  `bench/t24_part1.py`, `bench/t24_part1.sbatch`).
- Untested alternative: T20 approach 1 (block waves) for single-frame
  latency, ceiling about 2x on mask0 cells only.
