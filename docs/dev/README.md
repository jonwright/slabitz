# slabitz development plan

This directory tracks **active, deferred, and remaining** tasks for `slabitz`.
Completed tasks and their reports have been moved to `docs/archive/dev/`
and summarized in `docs/history.md`.

## Remaining tasks

Scope decided 2026-12-13: the open technical tasks are resolved first, then
T27 (release cleanup) closes the release. Tasks marked wontfix are archived
by T27 Part D with the reason in `docs/history.md`.

### Before the release, in this order

| # | Task | Executor | Depends on | Status |
|---|---|---|---|---|
| T26 | [Multi-GPU: restore the caller's context, honour `device`](T26_multi_gpu_context.md) | Claude | T25 | todo; design to confirm with the maintainer before coding (test node: `low-p9gpu`, 2x V100) |
| T19b | Encoder performance gate: encode cells added to `bench/gate.py` and its L40S baseline (not a separate `encode_gate.py`) | Claude | T19 | todo (task file to write) |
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

### Merged, to archive (T27 Part D)

| # | Task | Status |
|---|---|---|
| T25 | [Correct results with several calls in flight](T25_async_api_correctness.md) | merged (PR #43) |
| T24 | [Why nvCOMP zstd is faster; fused-kernel test](T24_zstd_vs_nvcomp.md) | merged (PR #44) |
| T11b | [GPU faults on corrupt Huffman, FSE and sequence data](T11b_gpu_faults_corrupt_blocks.md) | merged (PR #46) |

### Wontfix (decided 2026-12-13; T27 Part D archives them)

| # | Task | Reason |
|---|---|---|
| T21 | [Other decoder performance items](T21_perf_other.md), items 1, 2, 3, 7 (4-6 merged as `T21d`/`e`/`f`) | None is where the time goes. At 248 KiB (T24 Part 1 table): small kernels 120-380 us per call (about 2 % to gain), DecompressSequences about 10 % of the call (about 2 % to gain), the zstd unshuffle already runs at about 75 % of L40S DRAM peak, CUDA graphs save at most 0.2 ms per call and need a second path for driver 340. The cost is ExecuteSequences' serial chain (T24). New performance work starts from a fresh gate profile as a new task. |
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
   `SLABITZ_SKIP_EXTERNAL=1`). Not built as of 2026-12-13.
4. **Python `cupy`/`torch` venv check (`T14`), now T27 Part F (user: agents
   do not run pip):** verify `tests/test_python.py` in a fresh venv with
   `cupy` and `torch` installed so those two skipped interop tests execute
   without skipping.
5. **Encoder API polish (`CF-07`):** now task `T28` (table above).
6. **Online docs CI:** the Pages and release workflows exist; the PR workflow
   is T27 Part E. The separate benchmark repo is wontfix (table above).

## Completed tasks (archived)

All completed task files and reports live in `docs/archive/dev/` and
`docs/archive/dev/reports/`:
- **Environment, data & harness:** `T-1`, `T00`, `T01`, `T02`, `T03`, `T04`, `T04a`
- **Decoder correctness & hardening:** `T06`, `T07`, `T08` (`pac-zstd` PR #8 `cfb73b8`), `T09`, `T10` (part 1), `T11`, `T11a`
- **APIs & Python package:** `T12` (zstd device walk), `T13` (`include/slabitz.h`), `T14` (`slabitz/`)
- **GPU encoders:** `T17` (bitshuffle + plane-aware parse), `T18` (LZ4), `T19` (zstd + CF-01..CF-06 hardening + `sm_35` runtime)
- **Performance & portability:** `T20` (closed, no kernel change), `T21d`/`T21e`/`T21f`, `T22` (Slang target surveys)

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
6. **Report.** Write `docs/dev/reports/TNN.md` with commits, exact acceptance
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
