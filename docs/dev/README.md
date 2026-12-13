# slabitz development plan

This directory tracks **active, deferred, and remaining** tasks for `slabitz`.
Completed tasks and their reports have been moved to `docs/archive/dev/`
and summarized in `docs/history.md`.

## Remaining tasks

| # | Task | Executor | Depends on | Status |
|---|---|---|---|---|
| T25 | [Correct results with several calls in flight](T25_async_api_correctness.md) | Claude | T13, T14 | in review (branch `t25-async-api`) |
| T26 | [Multi-GPU: restore the caller's context, honour `device`](T26_multi_gpu_context.md) | Claude | T25 | todo (test node: `low-p9gpu`, 2x V100) |
| T27 | [Release hygiene, header contract, plan-doc refresh](T27_release_hygiene.md) | worker + Claude (Part B) | T25 | todo |
| T16 | [Wheel](T16_wheel.md) | worker | T05, T14 | review (`tools/build_wheel.py` -> `dist/slabitz-0.1.0-py2.py3-none-manylinux_2_17_x86_64.whl` verified on `sm_61`; `ppc64le` in CI; L40S/`crunch` check pending) |
| T15 | [bslz4_to_sparse decoder hook (other repo)](T15_bslz4_to_sparse_hook.md) | Claude + worker | T14 | implemented on `bslz4_to_sparse` branch `slabitz-decoder` (`c483f9e`); awaiting `slabitz` wheel (`T16`) before merge |
| T19b | Encoder performance gate (`bench/encode_gate.py` + L40S baseline, deferred from T19) | Claude | T19 | todo |
| T23 | Test harness speed & relative kernel symlinks (see details below) | worker | - | todo |
| T05 | [Portable kernels and old cards re-check](T05_old_cards.md) | worker + user (hardware) | T01 | in-progress (L40S, sm_61, sm_35 TITAN Black done; sm_50 GTX 960M pending) |
| T21 | [Other decoder performance items](T21_perf_other.md) | Claude | T03 | optional/deferred (`T21d`/`e`/`f` merged; remaining items 1/2/3/7 not started) |
| T11b | [GPU faults on corrupt Huffman, FSE and sequence data](T11b_gpu_faults_corrupt_blocks.md) | Claude | T11, T09 | done, awaiting review (branch `t11b-gpu-faults`): 0 faults in 2008 and 20,008 fuzz inputs (was 11 in 2008), gate pass (`reports/T11b.md`) |
| T24 | [Why nvCOMP zstd is faster; fused-kernel test](T24_zstd_vs_nvcomp.md) | Claude | T03 | Done, awaiting review: gap was per-sequence cost in `ExecuteSequences`; batched rewrite 1.18-2.19x on it, ceo2 u16 mask0 decode -36 %, gate pass; unshuffle fused into ExecuteSequences for blocks <= 32 KiB (decode 1.07-1.16x at 8 KiB, no gain at 248 KiB) (`reports/T24.md`) |
| T10p2 | Plain `.zst` streams without `Frame_Content_Size` (bitshuffle chunks already work) | Claude | T09 | deferred |

## Minor debugging & polish items

1. **`tools/sbz.sh` relative symlinks on crunch (`T23`):** `sbz build` links
   `build/sm_35`, `build/kernels`, and kernel subdirs with `/gpfs/gd/...`
   absolute paths that dangle on crunch (NFS `/data/...` only). Use relative
   symlinks.
2. **Test harness speed (`T23`):** `run_chain_stage01.py`, `run_chain_stage2.py`,
   and `run_frame_bounds.py` spend ~35 s per case rebuilding inputs in Python
   (`text()`); `run_bshuf_chain.py` spawns one subprocess per case (168 s). Cache
   generated inputs once and drop unnecessary subprocesses.
3. **External validators on ESRF root:** build `pac-zstd/build/check_rfc` and
   `build-compat/` (`verify_bshuf_zstd_1.5.2`, `verify_go`) in
   `$SLABITZ_DEV_ROOT/ext/pac-zstd` (without them, `run_zstd_encode.py` needs
   `SLABITZ_SKIP_EXTERNAL=1`).
4. **Python `cupy`/`torch` venv check (`T14`):** verify `tests/test_python.py`
   in a fresh venv with `cupy` and `torch` installed so those two skipped
   interop tests execute without skipping.
5. **Encoder API polish (`CF-07`):** expose `narrow` mode via Python/C API
   instead of `SLABITZ_ENC_NARROW`, document/expose `encode_scratch_bytes(...)`
   (e.g., CeO2 u32 248k x 16 frames uses ~1.5 GB scratch), and optionally add
   `stream=` to `Decoder.encode()`.
6. **Online docs CI & separate nvCOMP benchmark repo:** add GitHub Actions
   CPU-only test + `mkdocs build --strict` workflow, and create a standalone
   `slabitz-bench` repo for fair end-to-end nvCOMP comparisons.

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
