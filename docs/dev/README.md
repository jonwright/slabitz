# slabitz development plan

This directory tracks **active, deferred, and remaining** tasks for `slabitz`.
Completed tasks and their reports have been moved to `docs/archive/dev/`
and summarized in `docs/history.md`.

## Remaining tasks

Merged and wontfix tasks are archived
in `docs/archive/dev/`, with a summary (and for wontfix, the reason) in
`docs/history.md`.

### Before the release

The 2026-12-16 audit ([release_audit.md](../archive/dev/release_audit.md)) gave T30 to T34
and T19b. All are done and archived.

| # | Task | Executor | Status |
|---|---|---|---|
| T27 | [Release hygiene, docs for people, plan docs, CI, release checks](T27_release_hygiene.md) | Claude + user (Part F) | Parts A, C, D and E done with T33 ([report](../archive/dev/reports/T33.md)); **Part F, the release checks below, is open** ([report](reports/T27.md)) |
| ext | External validators built on the ESRF root (minor item 3) | worker | todo; does not block the release |

### After the release

- **A file format for zigzag and sparse blocks**, together with bsszstd, neoshuf and
  pac-zstd. The calls exist (T34) and are marked experimental until then. bsszstd's wire
  format v2 can be assembled from what they give (`tests/run_sparse.py`, `to_bsszstd`).
  No 2D tiles (maintainer, 2026-12-22: not worth it).

### Release checks (T27 Part F)

| # | Task | Status |
|---|---|---|
| T16 | [Wheel](T16_wheel.md) | released v0.0.1 (PyPI, 2026-11-29); the 0.0.2rc1 wheel passes on the L40S (Python 3 and 2.7), crunch, POWER9 and 1050 Ti |
| T15 | [bslz4_to_sparse decoder hook (other repo)](T15_bslz4_to_sparse_hook.md) | fixed for 0.0.2 and passing against the 0.0.2rc1 wheel (`601767f`, on current `main`); to be pushed and merged there |
| T05 | [Portable kernels and old cards re-check](T05_old_cards.md) | open: the suite on crunch (sm_35; the machine is off, 9 of 28 scripts passed before); 1050 Ti (sm_61) passed 28 of 28 (`tests/check_wheel.sh`, kernel ID `8b8c4d23211357ba`); sm_50 (960M) waits for the hardware and does not block the release |

### Wontfix (decided 2026-12-13)

| # | Task | Reason |
|---|---|---|
| T21 | [Other decoder performance items](../archive/dev/T21_perf_other.md), items 1, 2, 3, 7 (4-6 merged as `T21d`/`e`/`f`) | None is where the time goes. At 248 KiB (T24 Part 1 table): small kernels 120-380 us per call (about 2 % to gain), DecompressSequences about 10 % of the call (about 2 % to gain), the zstd unshuffle already runs at about 75 % of L40S DRAM peak, CUDA graphs save at most 0.2 ms per call and need a second path for driver 340. The cost is ExecuteSequences' serial chain (T24). New performance work starts from a fresh gate profile as a new task. |
| T10p2 | Plain `.zst` streams without `Frame_Content_Size` | Bitshuffle-zstd chunks without an FCS already decode at no cost: the chunk header gives each frame's size (T10 part 1). A plain stream has no outside size, so decoding one needs a mid-call readback or worst-case slots and compaction. Kept as a documented v1 limit (`SBZ_ERR_UNSUPPORTED`, "no content size"). |
| bench repo | Separate `slabitz-bench` repo for nvCOMP comparisons (from minor item 6) | Out of scope; `bench/` and the T24 harness cover it. |

## Minor debugging & polish items

1. and 2. (relative kernel symlinks, test harness speed): now T30 Part G.
3. **External validators on ESRF root (`ext`):** build `pac-zstd/build/check_rfc` and
   `build-compat/` (`verify_bshuf_zstd_1.5.2`, `verify_go`) in
   `$SLABITZ_DEV_ROOT/ext/pac-zstd` (without them, `run_zstd_encode.py` needs
   `SLABITZ_SKIP_EXTERNAL=1`). Not built as of 2026-12-15. Build with
   `make BUILD=build`: `env.sh` exports the conda `BUILD=x86_64-conda-linux-gnu`,
   which pac-zstd's Makefile takes as its build directory (a stray
   `x86_64-conda-linux-gnu/` made that way was removed on 2026-12-15;
   `tests/slurm/multi_gpu.sbatch` already unsets it).
4. **Gate noise in the LZ4 cells:** done in T19b ([report](../archive/dev/reports/T19b.md), Part C).
   The node dependence was the CPU (EPYC 9355 on the one hpc8 node against EPYC 9454
   on hpc7) and, on gpu5l40s-04, slow host memory, in host-walk-bound cells. The gate
   runs on hpc7 without gpu5l40s-04, and fails a compare across CPU models or from a
   host with more than 15% slower memcpy. The sync noise is host-walk time that comes
   and goes; no limit was widened.

5. **No sdist** (decided in T27 Part A): a build needs slangc and CUDA, so only wheels
   are published.

## Completed tasks (archived)

All completed task files and reports live in `docs/archive/dev/` and
`docs/archive/dev/reports/`:
- **Environment, data & harness:** `T-1`, `T00`, `T01`, `T02`, `T03`, `T04`, `T04a`
- **Decoder correctness & hardening:** `T06`, `T07`, `T08` (`pac-zstd` PR #8 `cfb73b8`), `T09`, `T10` (part 1), `T11`, `T11a`, `T11b` (no GPU faults on corrupt blocks)
- **APIs & Python package:** `T12` (zstd device walk), `T13` (`include/slabitz.h`), `T14` (`slabitz/`), `T25` (several calls in flight), `T26` (caller's context restored, `device` honoured)
- **Release preparation:** `T29` and `T29b` (Python 2.7), `T30` (tests that can fail), `T31` (cleanup), `T32` (correctness fixes), `T19b` (encoder gate), `T33` (public API, with most of T27), `T34` (zigzag and sparse calls)
- **GPU encoders:** `T17` (bitshuffle + plane-aware parse), `T18` (LZ4), `T19` (zstd + CF-01..CF-06 hardening + `sm_35` runtime)
- **Performance & portability:** `T20` (closed, no kernel change), `T21d`/`T21e`/`T21f`, `T21` (wontfix, items 4-6 merged), `T22` (Slang target surveys), `T24` (batched ExecuteSequences, fused unshuffle for small blocks)

## How to execute a task (for the agent doing it)

1. **Start in the root.** Start at `$SLABITZ_DEV_ROOT`: read `AGENT_START.md`,
   then `. env.sh`, then `cd wt/<task>`. The reviewer creates the worktree with
   `dev-root new <task>`. Use `sbz build`, `sbz test` and so on. Never run pixi,
   pip or conda, never download, and never read or write outside the root. Real
   data is in `$SLABITZ_EXAMPLES`, synthetic data in `$SLABITZ_SYNTH`. Time only
   through `gpu-run`.
2. **Read first.** Read `AGENTS.md`, this file, and the task file.
3. **Branch.** Work on `tNN-<short-name>`, made from current `main`. Never push:
   the user does all pushes.
4. **Questions.** Non-interactive: decide small choices yourself and record each
   one in the report; write unresolved design questions to `QUESTIONS.txt`.
5. **Kernel changes.** Run `tools/build_all.py`, commit the regenerated
   `src/sbz_kernels_gen.h`, and rebuild `build/sm_35` and `build/kernels`.
6. **Python.** Every Python file runs on Python 2.7 and 3 (`AGENTS.md`):
   `sbz lint` passes before each commit.
7. **Report.** Write `docs/dev/reports/TNN.md` with commits, exact acceptance
   commands and numbers, decisions, deviations, and open issues. A check that
   did not run is "not run", never "pass".

## How to verify a task before merging (for the reviewer)

1. **Diff scope & acceptance.** Check `git diff main...tNN-*` and rerun every
   acceptance and mutation check on an idle GPU (`gpu-run` / Slurm).
2. **Full suite.** Run `CUDA_ARCH=sm_89 sbz test`, `sbz test-kernels`, and
   (if `kernels/`, `src/` or `tools/transform_ds_for_slang.py` changed)
   `sbatch bench/slurm/gate.sbatch --compare`.
3. **After merging.** Update this table, add an entry to `docs/history.md`,
   update `AGENTS.md` if a status row changed, and archive completed task files
   to `docs/archive/dev/`.

## Measurement rules (all tasks)

- **Timeouts.** Run every GPU command under `timeout`. A hang is a failure.
- **Idle GPU.** Check `nvidia-smi` (utilisation near 0, no large foreign process)
  or use `gpu-run` / Slurm (`--partition=low-gpu --gres=gpu:nvidia_l40s:1`).
- **Correctness numbers.** Report compared byte counts (zero compared = failure).
- **Timing numbers.** Median of >= 7 repetitions after warmup; build inputs
  outside the timed loop; report device time (`SLABITZ_PROFILE=1`) and wall time.
- **Performance claims.** Come from `bench/gate.py --compare` over the whole matrix.
