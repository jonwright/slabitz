# T31: Cleanup for human maintainers

Status: done (report `docs/archive/dev/reports/T31.md`)
Executor: worker (DeepSeek) for Parts A-D and F-G; Claude for Part E (C runtime) and
the review
Depends on: T30 (its tests must show that nothing changed)
Branch: `t31-maintainer-cleanup`
Audit items (`release_audit.md`): A6, A7, A12 (part), A14, B14, C6, C7, C9, C10,
C11, plus the task numbers in `src/` and `slabitz/`

## Background

The repository holds the leftovers of six weeks of agent work:
- about 25 one-off benchmark and probe scripts that nothing runs;
- test helpers copied 15 to 19 times;
- about 200 lines of `bslz4_to_sparse` code in `slabitz/_backend_drv.py` that
  nothing calls;
- about 400 lines of a replay path in `src/sbz_chain.c` that T25 made
  unreachable from the public API;
- comments that contradict the code;
- links to task files that have moved;
- 81 task numbers in `src/` comments;
- ESRF-only infrastructure mixed into `tools/` and `bench/`.

A person outside ESRF cannot tell which parts matter. This task changes no
behaviour: every test passes with the same compared counts as on `main`.

## Decided

- **Delete, don't archive**, the orphan scripts. Git history keeps them. Add
  one `docs/history.md` entry that lists them and the last commit that has them.
- Keep `bench/t04_runs.sbatch` and `bench/t04_tables.py` until T05 closes.
- Keep `tests/repro/`: it shows the wave-divergence rule of `AGENTS.md` by
  hanging on purpose. Add a README line saying so, and that no suite runs it.
- **ESRF infrastructure** moves to `tools/esrf/`, with a README that says
  "ESRF maintainer infrastructure: the shared development root, Slurm jobs, the
  Python 2.7 image". Slurm jobs go to `bench/slurm/` and `tests/slurm/`.
  `tools/sbz.sh` stays where it is: its local mode is generic.
- Keep `HufLitIdToHufWId_DBG` and `DispatchArgs`. They are in the DirectStorage
  kernel signatures (`kernels/*.slang`), so removing them changes the kernels.
- Renaming the `Gz*` device buffers is out of scope: the tests read them by name
  through `sbz_dctx_read_buffer`. The header guard and the `gztrace` label do
  get renamed.
- Task numbers in comments under `src/`, `slabitz/`, `include/` and `kernels/lib/`:
  - replace each with the reason it stands for;
  - link to `docs/history.md` only where the history is the point.
  - `tests/`, `tools/` and `bench/` may keep theirs.
- Out of scope: splitting `src/sbz_chain.c` (A13). Revisit after the release if
  it still hurts.

## Part A: delete the orphans (C7)

Delete:
- `bench/`: `run_all.py`, `gen.py`, `baselines.py`, `execute_bench.py`,
  `exec_scaling.py`, `nvcomp_scaling.py`, `nvcomp_decode.py`,
  `nvcomp_decode_report.py`, `t24_part1.py`, `t04_seqstats.py`,
  `t20_dep_stats.py`, `t20_tables.py`, `p4_overlap.py` and `p4_trace_lz4.py`;
- `bench/`: `t24_part1.sbatch`, `t24_exec_probe.sbatch`, `t20_runs.sbatch` and
  `t04a_variants/`;
- `tools/`: `nvcomp_baseline.py`, `survey_targets.py`, `build_cuda.py` and
  `synth/gpu_time.py`;
- `tests/smoke_initfsetable.py` (retired; drop it from the kernel script list).

Before deleting each file:
1. `git grep -n <basename>` must find only archived docs and the file itself.
2. List every hit in the report.
3. A file something live still uses stays, and the report says why.

Two moves:
- `tests/run_parse_blocks.py` is retired as a test but imported by
  `compare_parse_blocks*`. Rename it to a helper module.
- `tools/build_cuda_fatbin.py` is marked "DO NOT SHIP", yet
  `tools/build_kubins.py` imports its `Nvrtc`. Move `Nvrtc` to `tools/nvrtc.py`
  and delete the rest if nothing else uses it.

Also fix the `.gitignore` comment ("regenerate with bench/run_all.py") and the
`bench/__init__.py` docstring.

## Part B: ESRF infrastructure (C9)

Move these to `tools/esrf/`:
- `tools/dev_root.sh`
- `tools/AGENT_START.md.in`
- `tools/data_inventory.py`
- `tools/py27.def`

Move the Slurm jobs:
- `bench/gate.sbatch` goes to `bench/slurm/gate.sbatch`.
- `tests/slurm/` stays where it is.

Then update every reference: `AGENTS.md`, `docs/dev/README.md`,
`tools/sbz.sh` and the `dev-root` wrapper in `$SLABITZ_DEV_ROOT`. The wrapper
lives outside the repository, so name the change the maintainer must make in
the report.

## Part C: shared test helpers and paths (C6)

1. `tests/sbzlib.py` holds the one copy of each of these:
   - loading the library and declaring the `sbz_dctx_*`/`sbz_ectx_*` argtypes
     (`def load()`/`load_lib()` in 19 files);
   - `read_buf` (16 copies);
   - `Span`/`FrameSpan` (15);
   - `make_dctx`/`new_ctx` (7).

   Loading goes through one function, so that T33 can point the tests at the
   internal build of the library in one place.
2. `tests/paths.py` gives `examples()`, `synth()`, `pac_lib()` and
   `dev_root()`, each with one default. They replace the four
   `SLABITZ_EXAMPLES` defaults and the three `PAC_LIB` defaults (C6). The
   default is the variable if it is set, else the `$SLABITZ_DEV_ROOT` layout,
   else nothing (the T30 NOT RUN rule then applies).
3. Hand-written CUDA driver bindings (`cuInit`/`cuMemAlloc` in 15 files) are
   replaced by `slabitz/_backend_drv.py` or `slabitz/loader.py` where the
   replacement is a few lines. Wherever a file keeps its own binding, the
   report gives the reason.
4. `bench/` and `tools/` may import from `tests/`, as they already do for
   `tests/py23.py`.

## Part D: dead Python code (B14)

From `slabitz/_backend_drv.py` delete:
- `FATBIN` and `BSLZ4_CUDA_FATBIN`;
- `_Module`, `_Kernel`, `build_module` and `_ARG`;
- `copy_rows`, `device_bytes` and `_CUDA_MEMCPY2D`;
- `l2_bytes`, `max_grid_x`, `memory_bytes`, `wait_default` and `free_pool`,
  unless something uses them (grep `slabitz/`, `tests/`, `bench/`, `tools/`,
  `examples/`).

Also:
- Fix the module docstring: it still names the bslz4 fatbin, `_backend.py` and
  `_gpu.py`. Keep the provenance line and add "trimmed".
- Remove the unused `_cuEventSynchronize` binding from `slabitz/__init__.py`.

## Part E: dead C code and contradicting comments (Claude; A6, A7, A12, A14)

1. **A6:** delete the `rp_public` branches that cannot be reached:
   - `replay_device` 2820-2853;
   - the `rp_public` tests at 2665, 2683, 2711-2715 and 2739;
   - `replay_exact` case 6;
   - `rp_codec` and `rp_stream`.

   Make `bshuf_decode_zstd_device` take the spans as an argument instead of
   reading `dc->rp_spans`. Before deleting, prove unreachability by tracing
   every writer of `rp_public` and say how in the report.
2. **A6, second half:** the tests-only async path (`sbz_dctx_*_async`,
   `pending`, `replay_*`) next to the `sbz_call_rec` path.
   - Retire it only if every test that uses it can move to the public API or
     to the record path with the same coverage.
   - Otherwise keep it, and list in the report which tests need it.
3. **A7:** fix each comment that contradicts the code (the list is in the
   audit). The `include/slabitz.h` wording is T33's job.
4. **A12:**
   - delete `DS_MIN_COUNT_BLOCKS`;
   - fix the identical ternary branches at `sbz_chain.c:1233-1241`;
   - rename the `GPUS_ZSTD_HOST_WALK_H` guard and `gztrace`;
   - replace the call-kind numbers 1-7 with an `enum`;
   - replace `SBZ_ENC_CODEC_*` with `SBZ_CODEC_*`.
5. **Task numbers** in `src/` comments: as decided above.
6. **A14:**
   - fix the three `-Wshadow` hits;
   - add `__attribute__((format(printf, ...)))` to the `fail` wrappers;
   - check the `uint64` grid count at `sbz_chain.c:1987` against its bound and
     add a cast with a comment, or a check.

## Part F: dead links and stale text (C10, C11)

Fix the links in code to moved docs, as listed in the audit (C10):
`docs/dev/T-1_agent_root.md`, `T03_bench_gate.md`, `T04*`,
`reports/T22_targets.md`, `reports/T24.md`, and `docs/dev/T25`.

Fix the stale text (C11):
- `sbz.sh` help: "(added by tasks T02, T03)", and "tasks added later";
- `pixi.toml`: the "planned tasks" comment;
- the `pixi.toml` header, which says `.pixi` is inside the checkout while the
  README says it is in a separate workspace: make them agree.

## Part G: `sbz lint` and the leftover task numbers

Run `sbz lint` after every part. Count the task numbers left (`git grep -c -E
'\bT[0-9]{2}[a-z]?\b' -- src slabitz include kernels/lib`) before and after; the
target is 0 in `src/`, `slabitz/` and `include/`.

## Acceptance

From the worktree, with `. $SLABITZ_DEV_ROOT/env.sh` and `export PYTHONPATH=$PWD`:

1. `sbz build`, then `sbz test`, `sbz test-kernels` and `sbz pytest` all pass.
   Every compared count in `sbz test` equals the one on `main` with T30 merged;
   put both columns in the report.
2. Python 2.7 `sbz test` (as in T30) gives the same pass count.
3. `sbatch bench/slurm/gate.sbatch --compare` passes (Part E changes `src/`).
4. `sbz lint` gives 0 findings under both interpreters.
5. `make CFLAGS="-O2 -Wshadow"`: 0 warnings.
6. The task-number count from Part G is 0 in `src/`, `slabitz/` and
   `include/`.
7. Run `tmp/t31-maintainer-cleanup/check_links.py` (as described in T27
   acceptance 6, written here first) over `docs/`, `README.md`, `AGENTS.md` and
   every comment path in `src/`, `tools/`, `tests/` and `bench/` that starts
   with `docs/`. It must print 0 missing.
8. `git diff --stat main -- kernels/` is empty.

## Reviewer checks

- Put back one deleted orphan's import in a live script: `sbz test` fails, which
  shows the grep in Part A was needed.
- Revert the `bshuf_decode_zstd_device` spans argument: the T30 suite still
  passes. If it does, read the trace in the report again; the argument is a
  clarity change and needs no test of its own.
- Re-add one `rp_public = 1` path by hand: the report's reachability argument
  must show where it would be needed.
- In `tests/paths.py`, set the `PAC_LIB` default to a wrong path: the encode
  scripts report NOT RUN for their pac cases (T30 rule), not a failure on
  import.

## Report

`docs/archive/dev/reports/T31.md` holds:
- the deleted files, each with the grep evidence for it;
- the moved files and their new paths;
- the change the maintainer must make to the `dev-root` wrapper;
- the compared-count table;
- the gate output;
- the decisions taken.
