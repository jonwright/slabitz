# T19b: Encoder cells in the gate, and the gate's node and noise problems

Status: done (report: reports/T19b.md)
Executor: Claude (the investigation in Parts B and C, and the review); the worker may
write the encode cells in Part A from this file
Depends on: T32 (order in `README.md`); before T33 and T34, which change the encoder
Branch: `t19b-encoder-gate`

## Background

**The encoder has had no performance protection since it was merged.**
- T19's report (`docs/archive/dev/reports/T19.md`, section 4) deferred an
  encoder gate on 2026-11-29. Its L40S numbers stand only in
  `reports/T19-L40S-steps.md` Step 4: 16 frames per call, ZSTD 2.20 / 4.68 ms
  and LZ4 1.25 / 2.81 ms on `silicon_u16` / `ceo2_u32`.
- Those steps show why the gate is needed. One intermediate commit (`s4`,
  "ballot BitShuffleEncode") made encoding 2.4x to 4.3x slower, and only a
  hand-run benchmark caught it.
- Since then T24, T25, T26 and T11b have changed `src/`, including
  `src/sbz_encode.c` (T25, T26), and the kernels. No gate cell covered the
  encoder through any of them.
- `docs/benchmarks.md` (L40S, `bench/docs_matrix.py`) has encode numbers, but
  nothing compares them run to run.

**The gate itself has two known problems** (`README.md` minor item 4):
1. **LZ4 sync cells are noisy on one node.** In T26's A/B run (one node, one job,
   3 alternating rounds), `lz4/thaumatin_u32_maskmax-1/sync` ranged 7.25-9.33
   ms, and other LZ4 sync cells varied by up to 25%, on `main` alone. They pass
   only through the 3-IQR rule; one full run gave x1.333.
2. **Three LZ4 async u32 cells depend on the node.** The cells are
   `lz4/ceo2_u32_mask0/async`, `lz4/ceo2_u32_maskmax-1/async` and
   `lz4/thaumatin_u32_maskmax-1/async`.
   - They failed at x1.30-1.57 (re-run included) on `frcrg-gpu5l40s-03` (T29)
     and `-02` (T29b).
   - On the baseline's node, `-01`, they were x1.02-1.09.
   - T29 blamed its own test suite running on the same node. T29b then saw the
     same margins on `-02`, which points to the node instead.
   - The two explanations disagree, and neither was tested. Today a compare
     can only pass on the baseline's node.

   A likely cause, unchecked:
   - async cells upload their input from pinned host memory, and sync and
     device cells do not (or less so);
   - LZ4 u32 has the largest compressed inputs, so it is the most
     upload-bound;
   - so host-to-device bandwidth (the PCIe link, or the process running on
     the CPU socket far from the GPU) would differ between nodes.

**The baseline is old.** `bench/baselines/l40s.json` is from 2026-12-06 (commit
`52da28d`, kernel ID `5aa7d75f83d7b183`). The kernels are now `6667e3f13b133710`
(T11b). Cells that got slower within the limits since then were never looked
at, and this task writes a new baseline.

## Decided

- **Encode cells live in `bench/gate.py`**, not in a separate
  `encode_gate.py`, with the same rules: idle guard, warmup, REPS, IQR,
  profile, re-run, and the same- and cross-node limits.
- **What an encode cell is:**
  - codec: `enc-lz4` (57344-byte blocks) or `enc-zstd` (253952-byte blocks),
    the defaults of `Decoder.encode`;
  - real data: `silicon`, `ceo2` and `thaumatin`, as `u16` and `u32`, with
    `mask0` and `maskmax-1`;
  - mode: `sync` (one call, then `sbz_ctx_wait`) and `async` (ASYNC_CALLS calls
    alternated over two contexts, as the decode async cells do).

  That is 2 x 12 x 2 = 48 cells. Add 6 worst-case cells: raw `random_u16`,
  `all_max_u16` and `all_max_u32`, both codecs, `sync`.
  - The input is raw frames already in device memory (the frames of
    `cpu_frames_real`, uploaded once, outside the timing).
  - 16 frames per call, or fewer where a call's bound would pass 1 GiB.
  - The cell records its frame count, as the zstd decode cells do.
- **Encode cells call `sbz_bshuf_encode_device`, the public entry point.**
  T33 changes its signature (`sbz_options`) and updates the gate in the same
  commit.
- **Correctness inside every encode cell:**
  - decode the cell's output with the slabitz decoder;
  - compare it with the input frames;
  - record `compared_bytes` (nonzero, or the cell fails).
- **Size is gated too.** The encoder is deterministic for a given kernel ID, so
  each cell records its total compressed bytes.
  - `--compare` fails a cell whose output is more than 0.1% larger than the
    baseline's, and lists one that is more than 0.1% smaller, like "faster".
  - A larger size needs an accepted reason and a refreshed baseline, as a slower
    cell does.
- **Wall time is per call:** the mean of 16 frames' encode, from the first
  launch to the wait. Kernel times come from a `SLABITZ_PROFILE=1` context, as
  for decode.
- If a node cause is found (Part C), **fix the gate's environment.** For
  example, `gate.sbatch` binds the process to the GPU's NUMA node, read from
  `nvidia-smi topo -m`. Do not widen limits. Widen a limit only when the cause
  cannot be removed, and then per cell, with the measured reason in a comment
  next to the limit.

## Part A: encode cells

1. Add the cells and their runner to `bench/gate.py` as decided above: `--list`
   shows them, `--only enc-` runs them alone. Add `SLABITZ_GATE_SELFTEST`
   support for one encode cell (`enc-zstd/ceo2_u32_maskmax-1/sync`).
2. Add the size field to the result JSON, and the size check to `compare()`.
3. Record the gate's total run time before and after. If the encode cells add
   more than 40% to the full gate's time on the baseline's node, lower their
   REPS or frame count and record which.

## Part B: has the encoder regressed since T19?

Run an A/B on one node in one job (the T26 method, 3 alternating rounds):
- the T19 merge (`3f25856`) against `main`;
- the new encode cells only, with `SLABITZ_LIB` pointing at each commit's
  build;
- `sbz_bshuf_encode_device`'s signature is the same at both commits: check it
  first.

Report every cell more than 5% slower on `main`. If there are any, bisect
over the merges since `3f25856` (T20, T21d/e/f, T24, T25, T26, T11b, T29,
T29b), and record the commit and the cause. A regression found here becomes
its own task; this task only reports it.

## Part C: the two noise problems

1. **Node dependence of the LZ4 async u32 cells:**
   - On `-01`, `-02` and `-03` (each alone, no suite of ours running on the
     node), record:
     - `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current,clocks.sm,clocks.mem --format=csv`;
     - `nvidia-smi topo -m`;
     - the CPUs the job got (`taskset -cp $$`);
     - a pinned host-to-device bandwidth test of 256 MB, through `tests/py23`
       timing and the gate's `Cuda` class.
   - Run the three cells with `SLABITZ_PROFILE=1` to split upload from kernels.
   - Then rerun them bound to the GPU's NUMA node (`numactl --cpunodebind=N
     --membind=N`) and unbound.
   - Show which variable explains x1.3-1.56, or that none does.
2. **LZ4 sync noise on one node:** for `lz4/thaumatin_u32_maskmax-1/sync`
   and `twin/ceo2_lz4_8k.mask0/sync`, split each call into host walk, upload
   and kernels over 30 calls.
   - Correlate the slow calls with the part that grew.
   - Try the NUMA binding from item 1, and a longer warmup.
   - Record which change reduces the spread, and by how much.
3. Apply the fix as decided above. Then show the T26 A/B spread again for those
   cells (min-max over 3 rounds), before and after.

## Part D: new baseline

1. First, `--compare` of `main` (with this task's harness) against the current
   baseline on the baseline's node. Record every cell that is slower than at
   `52da28d` within the limits, with a ratio above 1.05. Nothing may be
   hidden by the refresh.
2. Then `bench/gate.py --write-baseline` in Slurm on an idle L40S, with the
   fix from Part C in `gate.sbatch`: decode and encode cells, current kernels.
3. Commit the new `bench/baselines/l40s.json` with this task.

## Acceptance

From the worktree, with `. $SLABITZ_DEV_ROOT/env.sh` and `export PYTHONPATH=$PWD`:

1. `python3 bench/gate.py --list` shows 164 decode cells plus the 54 encode
   cells.
2. `sbatch bench/slurm/gate.sbatch --compare` against the new baseline:
   - passes on the baseline's node;
   - passes on one other L40S node, with no limit widened beyond Part C's
     per-cell reasons.
   Put both outputs in the report.
3. Every encode cell records compared bytes > 0 and a compressed size.
4. The Part B table, and the Part C measurements and decision, are in the
   report.
5. `sbz lint` gives 0 findings, and `sbz test` passes (`bench/` imports
   `tests/` helpers).

## Reviewer checks

- `SLABITZ_GATE_SELFTEST=slow:enc-zstd/ceo2_u32_maskmax-1/sync` with
  `--compare`: that cell fails, and no other does.
- Add one `GroupMemoryBarrierWithGroupSync()` per loop iteration in the
  `BitShuffleEncode` entry (a mutant kernel build in `tmp/`, not committed):
  the encode cells fail on time. This is the kind of slowdown T19 Step 4 caught
  by hand.
- In a mutant library, force narrow mode off: the zstd encode cells fail on
  size, not only on time.
- Edit one encode cell's baseline size down by 1%: `--compare` fails it on
  size.
- Run the three LZ4 async cells on `-02` or `-03` with the Part C fix on and
  off: the report's ratio difference reproduces.

## Report

`docs/archive/dev/reports/T19b.md` holds:
- the cell list;
- the gate run time before and after;
- the Part B A/B table;
- the Part C measurements, and the fix with its before/after spread;
- the Part D list of cells slower since `52da28d`;
- both compare outputs;
- the decisions taken.
