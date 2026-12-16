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

| # | Task | Executor | Depends on | Status |
|---|---|---|---|---|
| T29 | [Every Python file runs on Python 2.7 and 3](T29_py2_py3_subset.md): `tools/lint_py.py`, `sbz lint`, CI `lint.yml`, `tests/py23.py` | Claude + worker | - | in review |
| T29b | [The test suite runs on Python 2.7](T29b_py27_suite.md): `h5compat`, `bshuf_compat`, `NOT RUN` under 2.7 only | worker + Claude | T29, image `slabitz-py27.sif` | open |
| T19b | Encoder performance gate: encode cells added to `bench/gate.py` and its L40S baseline (not a separate `encode_gate.py`); also the gate's noise in the LZ4 sync cells (minor item 4) | Claude | T19 | todo (task file to write) |
| T28 | Encoder API (was minor item 5, `CF-07`): narrow mode as an API parameter instead of `SLABITZ_ENC_NARROW`, `encode_scratch_bytes(...)` in C and Python, `stream=` on `Decoder.encode()` | Claude | T19b (gate covers the encoder before its code moves) | todo (task file to write) |
| T23 | Test harness speed & relative kernel symlinks (see minor items 1-2) | worker | - | todo (task file to write) |
| ext | External validators built on the ESRF root (minor item 3) | worker | - | todo |
| T27 | [Release hygiene, header contract, plan-doc refresh, release checks](T27_release_hygiene.md) | worker + Claude (Part B) + user (Part F) | all of the above | todo, last |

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

1. **`tools/sbz.sh` relative symlinks on crunch (`T23`):** `sbz build` links
   `build/sm_35`, `build/kernels`, and kernel subdirs with `/gpfs/gd/...`
   absolute paths that dangle on crunch (NFS `/data/...` only). Use relative
   symlinks.
2. **Test harness speed (`T23`):** `run_chain_stage01.py`, `run_chain_stage2.py`,
   and `run_frame_bounds.py` spend ~35 s per case rebuilding inputs in Python
   (`text()`); `run_bshuf_chain.py` spawns one subprocess per case (168 s). Cache
   generated inputs once and drop unnecessary subprocesses.
3. **External validators on ESRF root (`ext`):** build `pac-zstd/build/check_rfc` and
   `build-compat/` (`verify_bshuf_zstd_1.5.2`, `verify_go`) in
   `$SLABITZ_DEV_ROOT/ext/pac-zstd` (without them, `run_zstd_encode.py` needs
   `SLABITZ_SKIP_EXTERNAL=1`). Not built as of 2026-12-15. Build with
   `make BUILD=build`: `env.sh` exports the conda `BUILD=x86_64-conda-linux-gnu`,
   which pac-zstd's Makefile takes as its build directory (a stray
   `x86_64-conda-linux-gnu/` made that way was removed on 2026-12-15;
   `tests/slurm/multi_gpu.sbatch` already unsets it).
4. **Gate noise in the LZ4 sync cells (`T19b`):** single runs of
   `lz4/*_u32_maskmax-1/sync` and `twin/ceo2_lz4_8k.mask0/sync` vary by up to
   1.33x on one node, beyond the IQR rule (T26 report section 3, A/B table). It
   predates T26. T19b changes the gate anyway: find the cause (host walk timing,
   clocks) and make those cells stable, or widen their limit with the reason.

The cupy/torch venv check is T27 Part F item 2, the encoder API polish is
`T28`, and the PR CI is T27 Part E (the lint workflow is T29's). The separate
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
   `sbatch bench/gate.sbatch --compare`.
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
