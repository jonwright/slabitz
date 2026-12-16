# slabitz development plan

This directory tracks **active, deferred, and remaining** tasks for `slabitz`.
Completed tasks and their reports have been moved to `docs/archive/dev/`
and summarized in `docs/history.md`.

## Remaining tasks

Scope decided 2026-12-13: the open technical tasks are resolved first, then
T27 (release cleanup) closes the release. Merged and wontfix tasks are archived
in `docs/archive/dev/`, with a summary (and for wontfix, the reason) in
`docs/history.md`.

### Before the release, in this order

The 2026-12-16 audit (`release_audit.md`, items A1-D10 with the maintainer's
decisions) added T30-T34: tests that can fail, cleanup for maintainers,
correctness fixes, a deliberate public API, and centre + zigzag. T23 is part of
T30, T28 is part of T33, and T27 Part B is split between T32 and T33.

| # | Task | Executor | Depends on | Status |
|---|---|---|---|---|
| T30 | [Tests that can fail, run everywhere, and run fast](T30_tests_that_fail.md): fuzz and reproducers fail on faults, `run_async_queue` runs, `compared N>0` rule, NOT RUN for missing optional inputs, one suite list, the crunch set in `sbz test`; absorbs T23 | worker + Claude | - | done ([report](reports/T30.md)) |
| T31 | [Cleanup for human maintainers](T31_maintainer_cleanup.md): delete orphan scripts, ESRF infra to `tools/esrf/`, shared test helpers and paths, dead Python and C code, contradicting comments, dead links | worker + Claude (C) | T30 | done ([report](reports/T31.md)) |
| T32 | [Correctness fixes](T32_correctness_fixes.md): error messages and codes, lost errors, encoder frees, 4 GiB chunk check, env vars read at create; Python tuple form, slack check, readback size, error detail, validation; examples | Claude | T31 | done |
| T19b | [Encoder cells in the gate, and the gate's node and noise problems](T19b_encoder_gate.md): 54 encode cells with a size check, A/B against the T19 merge, the node-dependent LZ4 async cells and noisy LZ4 sync cells (minor item 4), a new baseline | Claude (+ worker for the cells) | T32 | todo |
| T33 | [The public API](T33_public_api.md): exported list, internals hidden (test build), soname and `make install`, `Codec`, `slabitz.cuda`, exceptions, uncompressed bitshuffle codec, `sbz_options`, non-blocking encoder; absorbs T28 and the header contract | Claude | T32, T19b | todo |
| T34 | [Centre + zigzag before bitshuffle](T34_zigzag.md) (from neoshuf), experimental API option for every codec | Claude + worker | T33 | todo |
| ext | External validators built on the ESRF root (minor item 3) | worker | - | todo |
| T27 | [Release hygiene, docs for people, plan docs, CI, release checks](T27_release_hygiene.md) | worker + Claude + user (Part F) | all of the above | todo, last |

### Release checks (T27 Part F)

| # | Task | Status |
|---|---|---|
| T16 | [Wheel](T16_wheel.md) | released v0.0.1 (PyPI, 2026-11-29); open: L40S and crunch fresh-venv install of the release-candidate wheel |
| T15 | [bslz4_to_sparse decoder hook (other repo)](T15_bslz4_to_sparse_hook.md) | implemented on `bslz4_to_sparse` branch `slabitz-decoder` (`c483f9e`); merge once checked against the release-candidate wheel |
| T05 | [Portable kernels and old cards re-check](T05_old_cards.md) | sm_35 (crunch) and sm_61 (1050 Ti) rerun at the current kernel ID; sm_50 (960M) waits for the hardware and does not block the release |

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
4. **Gate noise in the LZ4 cells (`T19b`):** single runs of
   `lz4/*_u32_maskmax-1/sync` and `twin/ceo2_lz4_8k.mask0/sync` vary by up to
   1.33x on one node, beyond the IQR rule (T26 report section 3, A/B table). It
   predates T26. T19b changes the gate anyway: find the cause (host walk timing,
   clocks) and make those cells stable, or widen their limit with the reason.
   Also node-dependent: on gpu5l40s-02 and -03, `lz4/ceo2_u32_mask0/async`,
   `lz4/ceo2_u32_maskmax-1/async` and `lz4/thaumatin_u32_maskmax-1/async` fail
   the +20% other-node limit by x1.31-1.56 on every compare (T29, T29b reports),
   and pass on the baseline's node (x1.02-1.09). A compare off the baseline's
   node cannot pass today: fix the cause or give those cells a per-node reason.

The cupy/torch venv check is T27 Part F item 2, the encoder API polish (was
`T28`) is part of T33, and the PR CI is T27 Part E (the lint workflow is T29's). The separate
benchmark repo is wontfix (table above).

## Completed tasks (archived)

All completed task files and reports live in `docs/archive/dev/` and
`docs/archive/dev/reports/`:
- **Environment, data & harness:** `T-1`, `T00`, `T01`, `T02`, `T03`, `T04`, `T04a`
- **Decoder correctness & hardening:** `T06`, `T07`, `T08` (`pac-zstd` PR #8 `cfb73b8`), `T09`, `T10` (part 1), `T11`, `T11a`, `T11b` (no GPU faults on corrupt blocks)
- **APIs & Python package:** `T12` (zstd device walk), `T13` (`include/slabitz.h`), `T14` (`slabitz/`), `T25` (several calls in flight), `T26` (caller's context restored, `device` honoured)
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
