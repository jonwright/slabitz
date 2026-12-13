# T27: Release hygiene, header contract, plan-doc refresh, release checks

Status: todo, the last task before the release
Executor: worker (DeepSeek) for Parts A, C, D, E; Claude for Part B (C
contract text needs the runtime read); the user for Part F (hardware, pip).
Reviewed by Claude.
Depends on: T25 (merged; the async contract it wrote is the base for Part B),
and every task in the "Before the release" table of `docs/dev/README.md`:
T26, T19b, T28, T23, ext. Do not start until they are merged.
Branch: `t27-release-hygiene` (a fresh branch from `main` at that point; the
old remote branch of that name only carried this task file)

## Background

The code review of 2026-12-03 (`todo_next.md`, never committed) had five
sections. T25 fixed the C and Python bugs (1.1-1.7, 1.9, 1.10, 2.1, 2.2) and
T26 plans 1.8. This task takes what is left, re-checked on `main` at
`0465655` (2026-12-12). Each item below names the file and line on that commit.
T26 and T28 change `include/slabitz.h`, `slabitz/__init__.py` and `src/`
before this task starts: re-find every line on the branch's base commit and
re-check that each item still applies; record any item that no longer applies
in the report.

On 2026-12-13 the maintainer resolved the open tasks before the release
(`docs/dev/README.md`): T26, T19b, T28, T23 and ext are done first; T21 and
T10 part 2 are wontfix. This task then closes the release.

No kernel or C runtime behaviour changes here, so no gate run.

## Part A: release and packaging (worker)

1. **Version string breaks the next release.** `slabitz/__init__.py:31` and
   `include/slabitz.h:42` (and the comment at `:86`) hold `"v0.0.2dev0"`;
   `docs/api.md:9` quotes it.
   `.github/workflows/release.yml:25` expects the tag `"v" + __version__`,
   which would give `vv0.0.2dev0`. Decided: version strings carry no `v` and
   are PEP 440 normalised: `"0.0.2.dev0"` in all three places. The tag stays
   `v<version>`.
2. **The wheel ships test helpers.** `tools/build_wheel.py:171-177` packs
   `slabitz/loader.py` and `slabitz/zstd_frame.py`. These are bench and test
   helpers (used as `slabitz.loader` by about 17 scripts under `tests/`):
   `loader.py` makes its own `cuCtxCreate` context, binds the non-`_v2`
   `cuMemAlloc`/`cuMemcpyHtoD`, and is Python 3 only (`:35`, `:177`).
   Decided: leave both files where they are in the source tree, drop them from
   the wheel's `py_files`. Check first that no shipped module imports them
   (`grep` on `__init__.py`, `_lib.py`, `_backend_drv.py`; none did on
   `0465655`).
3. **Wheel metadata** (`tools/build_wheel.py:130-150`):
   - remove the classifier `Programming Language :: Python :: Free Threading
     :: 3 - Stable`: `Decoder` keeps shared mutable state with no lock and
     `_lib._LIBS` is an unlocked global;
   - the `py2.py3` tag and `Requires-Python: >=2.7` are right only if the
     three shipped modules compile under Python 2.7 (acceptance 3). If they
     do not, record which lines fail in `QUESTIONS.txt` and do not change the
     tag or the code: the maintainer decides between fixing them and going
     py3-only. Part E item 4 depends on this result, not on the tag;
   - the long description is `README.md`, whose relative links
     (`examples/quickstart.py`, `docs/...`) break on PyPI. Rewrite relative
     links to absolute `https://github.com/jonwright/slabitz/blob/main/...`
     URLs in the long description only (in `build_wheel.py`, at build time),
     not in `README.md` itself.
4. **The release smoke test imports the checkout.** `tests/test_python.py:18-21`
   puts the repo root first on `sys.path`, so `release.yml:50` tests
   `./slabitz`, not the installed wheel. Removing that insert is not enough:
   `python3 -m pytest` puts the current directory first on `sys.path` (before
   `PYTHONPATH`), so from the repo root `import slabitz` still finds
   `./slabitz` (checked in the shared env, Python 3.12). Decided: when the
   environment variable `SLABITZ_TEST_INSTALLED=1` is set, `test_python.py`
   does not insert the root (it still adds `tests/`), removes the root, `''`
   and `'.'` from `sys.path` before `import slabitz`, and a test asserts that
   `slabitz.__file__` is not under the root. The release step at
   `release.yml:50` sets both `SLABITZ_TEST_INSTALLED=1` and
   `PYTHONSAFEPATH=1` (as the `python -c` line above it already does).
5. **ppc64le wheel is never loaded.** In `release.yml:58-66` the
   `docker run --platform linux/ppc64le` only compiles `libslabitz.so`; the
   wheel is built afterwards on the x86 host (`pixi run python3
   tools/build_wheel.py ... --arch ppc64le`, line 66). Add a step after that
   line: a second `docker run --rm --platform linux/ppc64le -v "$PWD:/w" -w /w
   quay.io/pypa/manylinux_2_28_ppc64le` that makes a venv with a named
   interpreter (`/opt/python/cp312-cp312/bin/python -m venv /tmp/v`; the image
   has no bare `python`), installs `dist/*ppc64le.whl` with `--no-deps` plus
   `numpy`, `cd /` (so the checkout is not on `sys.path`), and runs
   `python -c "import slabitz; print(slabitz.__version__, slabitz.version())"`
   (no GPU: it must import and `ctypes.CDLL` the library, nothing more). If
   `import slabitz` needs a GPU, use `ctypes.CDLL` on the installed
   `slabitz/libslabitz.so` and call `sbz_version` instead. If numpy has no
   ppc64le wheel for that Python, pick the newest `cp3*` that has one and
   record which.
6. **No sdist.** Out of scope (the build needs slangc and CUDA). Record the
   decision in the report and in `docs/dev/README.md` minor items.

## Part B: header and docs contract (Claude)

T25 wrote the queueing contract (inputs live until the wait, RETRY, 64-byte
`dev_src` slack). Still missing in `include/slabitz.h`, each to be checked
against `src/sbz_chain.c` / `src/sbz_encode.c` before writing:

1. **Thread safety**: one context per thread at a time; only
   `src/sbz_chain.h:47-48` says so today.
2. **Stream lifetime**: `sbz_ctx_wait` and its re-decodes run on the last
   caller stream; the stream must outlive the wait.
3. **`dev_err` sizing for `sbz_zstd_decode` with `frames == NULL`**: it
   writes `frame_count` entries, whatever `n` is. Check `tests/run_api.py`
   (`n = 0` with a 2-entry `dev_err`) still matches.
4. **`host_src` with `dev_src != 0`**: say whether it is required (it was on
   `80781ee`; re-check after T25).
5. **`sbz_zstd_frame_sizes`** (`slabitz.h:108-114`): the comment says it
   walks up to `n` frames; the code (`sbz_chain.c:3017`) returns
   `SBZ_ERR_ARGS` when there are more. Document the code's behaviour.
6. **Encoder constraints** next to `sbz_bshuf_encode_bound` /
   `sbz_bshuf_encode_device`: `elem_size` in {1, 2, 4, 8}; `block_bytes` a
   multiple of `8 * elem_size` and at most 2^27; at most 256 pieces; bound at
   most 4 GiB (`sbz_encode.c`, re-find the lines). T28 documents its own new
   parameters (narrow mode, `encode_scratch_bytes`, `stream=`); here, check
   that text against the code with the rest.

Python (small validation, `slabitz/__init__.py`):

7. `geom_from_chunk` (`:147-149`) accepts element sizes 3, 5, 6, 7, which
   then fail in C. Accept only 1, 2, 4, 8.
8. `encode_device` (`:610-611`) and `encode` (`:724-725`) treat
   `block_bytes=0` as "default". Decided: `None` means default, `0` raises
   `ValueError`.
9. `encode_device` with array input takes `elem_size` from the dtype unless
   the caller passes `elem_size` (already works). Say so in the docstring
   (a `uint8` view of `uint16` frames needs `elem_size=2`).

## Part C: user docs (worker)

1. `docs/api.md` C API list: add `sbz_version`, `sbz_ctx_error`,
   `sbz_zstd_frame_sizes`, `sbz_bshuf_output_bytes`. Same in `README.md:127`.
2. `README.md:136` and the AGENTS.md status table list `decode`,
   `decode_device`, `encode`, `encode_device` as package contents. They are
   `Decoder` methods (`slabitz.decode` does not exist). Write them as
   `Decoder.decode`, etc.
3. `docs/quickstart.md` section 3 (`:57-67`): say that `torch.from_dlpack`
   on `uint16` needs torch 2.3 or later, and that `dec.wait()`, or work on the
   same stream, is required before another stream reads `out`.
4. `docs/index.md`: the plain-`.zst` limits apply to the C API only (Python
   has no plain-zstd entry). Say so.

## Part D: plan docs (worker)

The 2026-12-13 decisions are already in `docs/dev/README.md` (tables "Before
the release", "Release checks", "Merged, to archive", "Wontfix"). This part
archives what they name and brings the other docs in line.

1. **Archive.** Move to `docs/archive/dev/` (and its `reports/`) the task file
   and report of every task in the "Merged, to archive" table (T24, T25, T11b),
   every task of the "Before the release" table merged by then (T26, T19b,
   T28, T23, with whatever task files and reports they have), and T21 (wontfix).
   List them under "Completed tasks (archived)", T21 as "wontfix, items 4-6
   merged". Fix the relative links that break when moving (`grep -rn
   'T11b_gpu\|T21_perf\|T24_zstd\|T25_async\|T26_multi\|reports/T11b\|reports/T2[1-8]'
   docs AGENTS.md`).
2. **`docs/dev/README.md`** after the move: drop the "Merged, to archive"
   table and the merged rows of "Before the release"; keep the "Wontfix" table
   as it is (it is the record); the T27 row stays until this task merges.
   Minor items: record "No sdist" (Part A item 6); drop items already done.
3. **`docs/history.md`:** one entry each, two or three lines, from their
   reports: T11b, T24, T25, and T26, T19b, T28, T23 if merged. One entry
   "Wontfix (2026-12-13)" for T21 items 1/2/3/7, T10 part 2 and the bench
   repo, copying the reasons from the README "Wontfix" table.
4. `docs/dev/T15_bslz4_to_sparse_hook.md:3`: `Status: todo` -> "implemented
   on `bslz4_to_sparse` branch `slabitz-decoder` (`c483f9e`); merge once
   checked against the release-candidate wheel (T27 Part F)".
5. `docs/dev/T05_old_cards.md:3`: results are at kernel ID
   `4d6567704fd5ebec`; the current ID is the one in `src/sbz_kernels_gen.h`.
   Say "sm_35 and sm_61 rerun at the current kernel ID in T27 Part F; sm_50
   (960M) waits for the hardware and does not block the release".
6. `AGENTS.md`:
   - status table heading date -> the day of the change; kernel ID row = the
     value in `src/sbz_kernels_gen.h` (check it, do not copy it from here);
   - "Wheel (`T16`) todo" -> released v0.0.1; `T15` row as item 4;
   - "GitHub CI / Pages deployment todo" -> Pages, release and PR (Part E)
     workflows exist;
   - add one line each for T25 (queued calls, `SBZ_ERR_RETRY`, inputs live
     until the wait), T24 (batched ExecuteSequences), T26 (context restored,
     `device` honoured) and T28 (encoder API), from their reports;
   - "Encoder gate: deferred to `T19b`" -> the encode cells in `bench/gate.py`;
   - known limits: T10 part 2 "deferred" -> "wontfix for v1";
   - "Plan and next steps": what remains after the release (T05 sm_50, and
     anything the README still lists).

## Part E: pull-request CI (worker)

New `.github/workflows/ci.yml`, on `pull_request` and on `push` to any
branch:

1. Host library build without CUDA (the library dlopens `libcuda`): the
   `gcc` flags and sources of `release.yml:61-64`, on x86_64, plus `-Werror`,
   but with `-o build/libslabitz.so` (not `build/ppc64le/`):
   `slabitz/_lib.py` looks only in `SLABITZ_LIB`, `slabitz/` and
   `build/libslabitz.so`, and step 2 needs to load it.
2. CPU-only pytest: `python -m pytest tests/test_python.py -k
   test_codec_and_geom` (and any other test that skips cleanly without a GPU;
   list which in the report). numpy, h5py, hdf5plugin, pytest from pip.
3. `mkdocs build --strict` with the same tooling as `docs.yml`.
4. Python 2.7 compile check of the shipped modules (`__init__.py`, `_lib.py`,
   `_backend_drv.py`) in the `python:2.7` container:
   `python -m py_compile ...`. Add this job only if acceptance 3 exited 0
   (the modules compile under 2.7 now). If it failed, leave the job out and
   say so in the report and `QUESTIONS.txt`: the maintainer adds it after
   deciding Part A item 3.

No GPU in CI; the GPU suites stay on `sbz test`.

## Part F: release checks (user, with Claude)

After Parts A-E are merged, on the release-candidate wheel built from that
`main` (`sbz wheel`). Each result goes in the report with its numbers; a check
that did not run is "not run".

1. **T16, wheel install:** fresh venv, `pip install` the wheel, then from
   outside the checkout `python3 -m pytest tests/test_python.py -v` with
   `SLABITZ_TEST_INSTALLED=1`: on the L40S (Slurm) and on crunch (TITAN Black,
   sm_35). Report passed/skipped counts per machine.
2. **cupy/torch interop (was minor item 4):** the same venv on the L40S plus
   `cupy` and `torch`: the two interop tests in `tests/test_python.py` run,
   not skip, and pass.
3. **T05, old cards at the current kernel ID:** sm_35 on crunch
   (`tests/run_suite_kernel_dir.sh $PWD/build/kernels` and `build/sm_35`, as
   in `AGENTS.md` "Pre-Volta") and sm_61 on the 1050 Ti. sm_50 only if the
   960M is available; it does not block the release.
4. **T15:** the `bslz4_to_sparse` branch `slabitz-decoder` passes its tests
   against the installed release-candidate wheel; then it can merge there.

## Acceptance

From the worktree with `. $SLABITZ_DEV_ROOT/env.sh`, `PYTHONPATH=$PWD`.

1. `grep -rn 'v0.0.2dev0' slabitz include tools .github docs README.md
   examples` prints nothing (`docs/archive/` and `docs/history.md` may keep
   it only as history: list any such hit in the report);
   `python3 -c "import slabitz; print(slabitz.__version__, slabitz.version())"`
   prints `0.0.2.dev0 0.0.2.dev0` (after `sbz build`).
2. `sbz wheel` (or `python3 tools/build_wheel.py ...` as in `release.yml`):
   `unzip -l dist/*.whl` lists no `loader.py`, no `zstd_frame.py`; `unzip -p
   dist/*.whl '*/METADATA'` has no `Free Threading` line and no relative
   Markdown link (`grep -n '](\(examples\|docs\)/'` prints nothing).
3. `singularity exec ~/git/snakepit/snakepit-legacy.sif python2.7 -m
   py_compile slabitz/__init__.py slabitz/_lib.py slabitz/_backend_drv.py`:
   exit 0, or the failing lines are in `QUESTIONS.txt` (Part A item 3).
4. Installed-wheel test: in a fresh venv under `tmp/t27-release-hygiene/`,
   install the wheel, then from the worktree `SLABITZ_TEST_INSTALLED=1
   PYTHONPATH=<venv site-packages> python3 -m pytest tests/test_python.py -k
   test_codec_and_geom -v`: passes, and the new "imports the installed
   package" test ran (not skipped). Without `SLABITZ_TEST_INSTALLED` the same
   command imports `./slabitz` as before.
5. `sbz pytest` and `sbz test` pass (Part B touches Python validation); the
   new validation has tests: `geom_from_chunk` on a 3-byte dtype raises
   `ValueError`; `encode`/`encode_device` with `block_bytes=0` raise
   `ValueError`; `block_bytes=None` still encodes.
6. Links. `mkdocs` is not in the shared env (do not install it), and
   `mkdocs.yml` excludes `dev/**` and `archive/**`, so `mkdocs build --strict`
   would not see the moved files anyway. Write
   `tmp/t27-release-hygiene/check_links.py` (py2/py3, stdlib only, not
   committed): for every `.md` under `docs/` plus `README.md` and
   `AGENTS.md`, take each Markdown link target that is not a URL or a pure
   `#anchor`, drop any `#anchor`, resolve it relative to the file, and print
   each that does not exist, then the number checked. Acceptance: it prints a
   nonzero count and no missing target. Also run it on `main` first and put
   both outputs in the report: a link already broken on `main` is listed as
   pre-existing, not fixed silently. This covers links into the moved task
   files and reports (Part D item 1) and links out of them (e.g. `reports/T25.md:4`
   `](../T25_async_api_correctness.md)`). `mkdocs build --strict` for the
   public docs runs in `docs.yml` and in the new `ci.yml`: "not run" locally.
7. Workflows: no `actionlint` and no PyYAML in the shared env. Check by eye
   that `ci.yml` and the changed `release.yml` use only steps and actions
   already used in `release.yml`/`docs.yml`, and record "not run" for both
   workflows: the maintainer checks the first PR's CI run and the next
   release run.
8. `git diff --stat main` touches no file under `kernels/` or `src/`, nor
   `tools/transform_ds_for_slang.py`. In `include/slabitz.h` only comments and
   `SBZ_VERSION_STRING` change.

## Reviewer checks

- Put `"v0.0.2dev0"` back in `slabitz/__init__.py` only: `release.yml`'s tag
  check (run its Python snippet by hand with `RELEASE_TAG=v0.0.2.dev0`) must
  fail on the mismatch with the header.
- Remove `SLABITZ_TEST_INSTALLED` handling from `test_python.py`: acceptance 4's
  "installed package" test must fail (it imports `./slabitz`).
- Read every new sentence in `include/slabitz.h` against the code path it
  describes (Part B items 1-6); the worker does not write these.
- Rerun `check_links.py` (acceptance 6) on the branch; then break one link
  in a moved report by hand: it must be reported.
- Run acceptance 4 without `PYTHONSAFEPATH=1` and without the `sys.path`
  cleanup: the "installed package" test must fail, which shows the test can
  tell the two apart.

## Report

`docs/dev/reports/T27.md`: each acceptance command with its output, the list
of CPU-only tests the CI runs, the Python 2.7 result, every decision taken
(with item number), any item that no longer applied on the base commit, and
"not run" for the GitHub workflows. Part F results are added to the same
report after Parts A-E merge; the task is done when Part F is filled in.
