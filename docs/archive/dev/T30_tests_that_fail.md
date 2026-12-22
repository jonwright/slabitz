# T30: Tests that can fail, run everywhere, and run fast

Status: done (report `docs/archive/dev/reports/T30.md`), first of the pre-release tasks (the others rely on these tests)
Executor: worker (DeepSeek) for Parts A-G, script by script; Claude writes the
`run_each` rule (Part C1) and reviews
Depends on: T29b (merged `cc86728`)
Branch: `t30-tests-that-fail`
Absorbs: T23 (harness speed and relative kernel symlinks, the old minor items 1-2)
Audit items (`release_audit.md`): C1, C2, C3, C4, C5 (harness part), C8

## Background

The 2026-12-16 audit found tests that pass whatever happens, and tests that no
suite runs:

- `run_gpu_corrupt` runs in `sbz pytest` without `--require-zero`, so it exits 0
  even with GPU faults or hangs. `--replay` always returns 0. Nothing replays the
  seven committed reproducers in `tests/data/corrupt_faults/`.
- `tests/run_async_queue.py`, which holds the T25 review cases, is run by nothing.
- `sbz test` (`run_each` in `tools/sbz.sh`) checks only exit codes:
  - six scripts print no compared count;
  - three print `ok ... skipped` for missing data and then PASS;
  - `run_compat` drops entries whose worker output does not parse.
- The suite list is written out three times (`tools/sbz.sh` `cmd_test`,
  `tests/slurm/multi_gpu.sbatch`, `tests/run_suite_kernel_dir.sh`). The third
  copy has drifted to 10 of the 21 scripts.
- The crunch reference set (`data/`, 52 files) and `check_bshuf.py` run only when
  someone runs them by hand on crunch. crunch stays the low-end support case
  (decided 2026-12-16).
- Outside ESRF, `sbz test` cannot pass:
  - `libpac.so` is required, not optional;
  - `env.sh` always exports `SLABITZ_EXAMPLES`, so scripts that need data fail
    instead of reporting "not run".

## Decided

- **Exit 3 means NOT RUN** on both interpreters for an optional input that is
  missing: real or synthetic data, `libpac.so`, or `bitshuffle`. Such a script
  prints `not run: <n> (<reason>)` next to its compared count. It exits 3 only
  when it compared nothing.
  - `SLABITZ_REQUIRE_DATA=1`, which the ESRF root sets, turns every NOT RUN into a
    failure.
  - T29b's rule for a missing hdf5plugin-zstd stays as it is: NOT RUN under
    Python 2 only.
- **A passing script prints `compared <N>`** with N > 0 (bytes or cases, named on
  the line). `run_each` fails a script that exits 0 without such a line. This is
  the same rule `tests/run_kernel_scripts.sh` already applies.
- **One suite list:** `tests/suite.txt`, one script and its arguments per line.
  `tools/sbz.sh`, `tests/test_suite.py`, `tests/slurm/multi_gpu.sbatch` and
  `tests/run_suite_kernel_dir.sh` all read it. A subset for old cards, if one is
  still needed, is a marked group in the same file, each exclusion with its
  reason.
- **The crunch set moves:** `data/{u*,z-l*,features.tsv}` go to
  `tests/data/crunch/`, and `check_bshuf.py` to `tests/check_bshuf.py`. The
  expected outputs stay as they are.
  - `check_bshuf.py` joins the suite (it is ctypes only and fast).
  - `tools/dump_parse.py`, `tools/gen_crunch_data.py` and the "Pre-Volta" recipe
    in `AGENTS.md` take the new paths.
  - `data/pac/` stays where it is.

## Part A: corrupt-input fuzz and reproducers

1. `tests/test_suite.py` `EXTRA`: run `run_gpu_corrupt` with `--require-zero`.
   Keep the default count (2000) unless `sbz pytest` gets slower than before by
   more than 2 minutes; then lower `--n` and record the time in the report.
2. `--replay FILE` returns nonzero unless the result is `ok` or `corrupt`.
3. New `--replay-all DIR`: replays every reproducer in the directory, prints
   `compared <n> reproducers`, and returns nonzero on any fault, crash or hang.
   It goes in `tests/suite.txt` with `tests/data/corrupt_faults`.

## Part B: run_async_queue

Add `tests/run_async_queue.py` to `tests/suite.txt`. Fix its doc link
(`docs/dev/T25...` now lives under `docs/archive/dev/`). It must print a compared
count.

## Part C: what counts as a pass

1. `run_each` (Claude): exit 0 with no `compared <N>` line where N > 0 is a
   FAIL, with the reason printed. Exit 3 is NOT RUN, or a FAIL under
   `SLABITZ_REQUIRE_DATA=1`. The summary line stays
   `sbz test: N passed, N failed, N not run`.
2. Add a compared count to the six scripts without one: `run_kernel_id`,
   `run_frame_bounds`, `run_chain_stage01`, `run_chain_stage2`,
   `run_chain_frames`, `run_unshuffle_slow`. A parent script that runs
   subprocesses counts the cases they passed.
3. Change `ok ... skipped` to `not run:` in `run_bshuf_chain.py:50`,
   `run_bslz4_chain.py:54,502` and `run_bslz4_device.py:144`, under the exit-3
   rule.
4. `run_compat.py:438-443`:
   - every manifest entry must have a result;
   - a worker whose output does not parse is a failure;
   - the script prints its compared bytes and fails on 0;
   - `reference_check_entry`'s "no bshuf lib (skipped)" becomes `not run`.

## Part D: one suite list

Write `tests/suite.txt` and make all four readers use it.
`tests/run_suite_kernel_dir.sh` runs the whole list against the given kernel
directory, apart from any exclusion that has a stated reason.

## Part E: crunch set

Move the files and update the paths as decided above. Add `check_bshuf.py` to
the suite with a compared count. Run it once on crunch by the AGENTS.md recipe,
or record "not run" if crunch is not reachable.

## Part F: outside ESRF (harness part of C5)

1. `run_zstd_encode.py` and `run_lz4_encode.py`: without `libpac.so`
   (`PAC_LIB` unset and the default path missing), the pac parity cases are NOT
   RUN. The GPU round trip and hdf5plugin cases still run.
2. `tools/setup_workspace.sh`: export `SLABITZ_EXAMPLES` only when `--examples`
   was given.
3. Write down `SLABITZ_SYNTH` (what it is, `python3 -m tools.synth` to make it)
   in the `env.sh` comment. The README text is T27's job.

## Part G: speed and symlinks (was T23)

1. `run_chain_stage01.py`, `run_chain_stage2.py` and `run_frame_bounds.py`
   rebuild their inputs in Python for each case (`text()`, about 35 s per
   case). Build them once into `build/test_cache/`, keyed by input file and
   parameters. After the first run, each case should take under 5 s.
2. `run_bshuf_chain.py`: one process for all cases, not one per case (168 s
   now). Put a case that must stay isolated in a child process only for a
   stated reason, such as a hang guard.
3. `tools/sbz.sh build`: make the `build/sm_35`, `build/kernels` and per-kernel
   symlinks relative, so they work on crunch, which mounts the root as
   `/data/...` rather than `/gpfs/gd/...`.

## Acceptance

From the worktree, with `. $SLABITZ_DEV_ROOT/env.sh`, `export PYTHONPATH=$PWD`,
and every GPU command under `gpu-run` with a `timeout`:

1. `sbz test`: all scripts pass, 0 not run. Every passing script's output has a
   `compared <N>` line with N > 0. Put the per-script compared counts in the
   report.
2. `sbz pytest` passes, and its `run_gpu_corrupt` step ran with
   `--require-zero`.
3. `sbz test-kernels`: 30 PASS (2 RETIRED).
4. Python 2.7: `SBZ_PYTHON="singularity exec --nv
   $SLABITZ_DEV_ROOT/shared/py27/slabitz-py27.sif python2.7" sbz test`, with
   `SLABITZ_LIBZSTD` and `SLABITZ_LIBLZ4` as in AGENTS.md, gives the same pass
   count (T29b rules).
5. Wall times of `sbz test` and `sbz pytest` before (`main`) and after, from
   the same Slurm node:
   - `run_chain_stage01`, `run_chain_stage2` and `run_frame_bounds` at least 3x
     faster on a warm cache;
   - `run_bshuf_chain` at least 2x faster.
6. `sbz lint` passes under both interpreters.
7. `git grep -n 'check_bshuf\|data/u\|data/z-l' -- ':!docs/archive'` finds only
   the new paths.

## Reviewer checks (each must make the suite fail)

- Make one script exit 0 after printing `compared 0`: `sbz test` reports it as
  FAILED.
- Have `run_gpu_corrupt` count one input as `gpu-fault` (patch the counter):
  `sbz pytest` fails.
- Point `--replay-all` at a directory containing a reproducer that hangs (use a
  worker that sleeps past the timeout): it returns nonzero.
- Rename one real-data file: the scripts that need it say `not run: ...`.
  `sbz test` shows NOT RUN, and with `SLABITZ_REQUIRE_DATA=1` it fails.
- Unset `PAC_LIB` and hide the default `libpac.so`: the encode scripts pass
  their GPU cases, and the pac cases show NOT RUN (FAIL under
  `SLABITZ_REQUIRE_DATA=1`).
- Delete one line from `tests/suite.txt`: `sbz test`, `test_suite.py` and
  `run_suite_kernel_dir.sh` all stop running that script (one list).

## Report

`docs/archive/dev/reports/T30.md` holds:
- every acceptance command with its output;
- the per-script compared counts and the before/after times;
- the crunch run, or "not run";
- the decisions taken.
