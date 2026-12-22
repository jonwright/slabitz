# T27: Release hygiene, docs for people, plan-doc refresh, release checks

Status: Parts A, C, D and E done on `t33-public-api` (2026-12-22, `docs/archive/dev/reports/T33.md`);
Part F, the release checks on the hardware, is open
Executor: worker (DeepSeek) for Parts A, C, D, E, with Claude checking every
sentence of Part C against the code; the user for Part F (hardware, pip).
Reviewed by Claude.
Depends on: every task in the "Before the release" table of `docs/dev/README.md`:
T30, T31, T32, T19b, T33, T34, ext (T26, T29, T29b merged; T23 went into T30,
T28 into T33). Do not start until they are merged.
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
   - the `py2.py3` tag and `Requires-Python: >=2.7` stay: since T29 every
     Python file compiles under 2.7 and `sbz lint` checks it (acceptance 3);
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

## Part B: moved (2026-12-16)

Items 1-6 (the header contract) moved to T33, which rewrites `include/slabitz.h`;
items 7-9 (Python validation) moved to T32. The text is kept below for those tasks.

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

## Part C: user docs, written for people (worker drafts, Claude checks)

Audit items D1-D9 (`release_audit.md`), B5's interop docs and A8's variable table.
Items 1-4 are from the 2026-12-03 review; items 5-14 are from the 2026-12-16 audit.

1. `docs/api.md` C API list: add `sbz_version`, `sbz_ctx_error`,
   `sbz_zstd_frame_sizes`, `sbz_bshuf_output_bytes`. Same in `README.md:127`.
2. `README.md:136` lists `decode`, `decode_device`, `encode`,
   `encode_device` as package contents. They are `Decoder` methods
   (`slabitz.decode` does not exist). Write them as `Decoder.decode`, etc.
   (The AGENTS.md status table was fixed on 2026-12-15.)
3. `docs/quickstart.md` section 3 (`:57-67`): say that `torch.from_dlpack`
   on `uint16` needs torch 2.3 or later, and that `dec.wait()`, or work on the
   same stream, is required before another stream reads `out`.
4. `docs/index.md`: the plain-`.zst` limits apply to the C API only (Python
   has no plain-zstd entry). Say so.
5. **README for users first.** Order:
   1. what slabitz is (two sentences);
   2. `pip install slabitz` (wheels for x86_64 and ppc64le, any Python 2.7+);
   3. requirements: an NVIDIA driver with CUDA 12 support for sm_50+; driver
      340 for Kepler sm_35, from the fatbins; Linux; no CUDA toolkit;
   4. a 10-line example with `slabitz.Codec`;
   5. limits and security (the `docs/index.md` wording; no task numbers);
   6. links to the docs site.

   Building from source moves to `CONTRIBUTING.md` (item 6). Drop "MVP". Add
   V100 `sm_70` to the verified GPUs, and "newer via PTX".
6. **`CONTRIBUTING.md` for people,** not agents:
   - the build outside ESRF, step by step, as T30 Part F left it working: pixi,
     `tools/setup_workspace.sh`, `bash tools/sbz.sh build|test|pytest|lint`;
   - pac-zstd as an optional test dependency, and `patchelf`;
   - where the data comes from: the example data on Zenodo,
     `10.5281/zenodo.23361659` (as in bslz4_to_sparse), thaumatin from Zenodo
     2412270, and `python3 -m tools.synth` for `SLABITZ_SYNTH`;
   - the repository layout (after T31);
   - how kernels are built (Slang -> CUDA -> cubin/fatbin, one module per
     kernel, the kernel ID);
   - the test rules that matter (compared counts, NOT RUN, `timeout`);
   - the py2/py3 rule and `sbz lint`;
   - the gate;
   - how a release is made (`release.yml`, tag `v<version>`).

   It links to `AGENTS.md` for the ESRF agent workflow, and `AGENTS.md` links
   back.
7. **CUDA interop page** `docs/interop.md`, modelled on bslz4_to_sparse's
   `docs/real/ex14_gpu_libraries.md`:
   - decoded frames handed to cupy, torch, jax, numba and pycuda, through
     `__cuda_array_interface__` and DLPack;
   - whose memory, and when the data is complete (the implicit wait of T33);
   - using a result on another library's stream;
   - `decode_device` into a buffer the caller owns.

   It is backed by `examples/interop.py`, which skips each library that is not
   installed and says so.
8. **C example** `examples/c/decode_encode.c` with a Makefile line. It encodes
   one frame and decodes it back through the public header only. Run it in
   acceptance 9.
9. **Environment variables:** one table in `docs/api.md`, from the T32 report,
   with the test-only switches marked.
10. **`CHANGELOG.md`:**
    - a `0.0.1` entry (the first release, 2026-11-29);
    - the `0.0.2` entry covering T11b (call-wide `CORRUPT`), T24 (speed), T25
      (several calls in flight, RETRY, inputs live until the wait), T26, T29
      and T29b (Python 2.7), T30-T34 (API changes and breaks from the T32 and
      T33 reports, the uncompressed bitshuffle codec, zigzag marked
      experimental).

    Written for users, with no task numbers in the text.
11. **No task numbers** in the user-facing text (README, CHANGELOG, the site
    pages, docstrings): `git grep -n -E '\bT[0-9]{2}[a-z]?\b' -- README.md
    CHANGELOG.md CONTRIBUTING.md docs/*.md ':!docs/history.md' slabitz` prints
    nothing.
12. **`docs/history.md`:**
    - out of the `mkdocs.yml` navigation and the README;
    - it stays in the repository;
    - retitle it from "gpuzstd history" to "slabitz development history", and
      say that it covers 2026-11-18 to the release.
13. **Authors (README and `docs/index.md`, once).** Jon Wright (direction,
    testing on hardware). Claude (Anthropic) drove the DeepSeek V4 worker
    (served at ESRF) for the decoder, host library, tests and docs. The GPU
    encoder (T17-T19) was written by Gemini in Google Antigravity: Gemini "Neon"
    as orchestrator, supervising Gemini "Hydrogen". This is as the maintainer
    recalls it (2026-12-16); those commits carry no co-author line, so say "to the
    best of our knowledge". Drop "Bug reports may be looked at.": say
    where to report bugs (GitHub issues).
14. **Remote branches:** list the merged remote branches (`git branch -r
    --merged origin/main`) and the old `t20-proto-*`, for the maintainer to
    delete (agents do not push).

## Part D: plan docs (worker)

Most of the original Part D was done on 2026-12-15 (branch `plan-cleanup`):
T11b, T21 (wontfix), T24, T25 and T26 archived with their reports, history
entries 38-43 (v0.0.1, T25, T24, T11b, T26, the wontfix decisions), the T05,
T15 and T16 status lines, and the AGENTS.md status table (date, T24/T25/T26,
wheel, T15, CI, T10 part 2 wontfix). What is left for this task:

1. **Archive** the task files and reports of the tasks merged since then (T29,
   T29b, T30-T34, T19b) and `release_audit.md`, list them under "Completed tasks
   (archived)", and fix the links that break (acceptance 6).
2. **`docs/dev/README.md`:** drop their rows from "Before the release"; the
   T27 row stays until this task merges. Minor items: record "No sdist" (Part
   A item 6); drop items done by then.
3. **`docs/history.md`:** one entry each for T29, T29b, T30-T34 and T19b (two
   or three lines, from their reports).
4. **`AGENTS.md`:** status date; kernel ID row = the value in
   `src/sbz_kernels_gen.h` (check it, do not copy it from here); "Encoder gate:
   deferred to `T19b`" -> the encode cells in `bench/gate.py`; rows for the
   public API (T33), the uncompressed codec and zigzag (T34); "Plan and next steps": what remains after the release (T05
   sm_50, and anything the README still lists).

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
4. (Python 2.7: done by T29's `.github/workflows/lint.yml`, which compiles
   every Python file under 2.7; nothing to add here.)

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
   Markdown link (a `grep` for links to `examples/` or `docs/` prints nothing).
3. `sbz lint`: 0 findings under both interpreters (T29).
4. Installed-wheel test: in a fresh venv under `tmp/t27-release-hygiene/`,
   install the wheel, then from the worktree `SLABITZ_TEST_INSTALLED=1
   PYTHONPATH=<venv site-packages> python3 -m pytest tests/test_python.py -k
   test_codec_and_geom -v`: passes, and the new "imports the installed
   package" test ran (not skipped). Without `SLABITZ_TEST_INSTALLED` the same
   command imports `./slabitz` as before.
5. `sbz pytest` and `sbz test` pass. (The Part B validation tests moved to
   T32.)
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
   files and reports (Part D item 1) and links out of them (e.g. an archived
   report's link to `../T25_async_api_correctness.md`). `mkdocs build --strict` for the
   public docs runs in `docs.yml` and in the new `ci.yml`: "not run" locally.
7. Workflows: no `actionlint` and no PyYAML in the shared env. Check by eye
   that `ci.yml` and the changed `release.yml` use only steps and actions
   already used in `release.yml`/`docs.yml`, and record "not run" for both
   workflows: the maintainer checks the first PR's CI run and the next
   release run.
8. `git diff --stat main` touches no file under `kernels/` or `src/`, nor
   `tools/transform_ds_for_slang.py`. In `include/slabitz.h` only comments and
   `SBZ_VERSION_STRING` change.
9. Part C: `examples/c/decode_encode.c` builds against the installed header
   (T33 `make install`) and passes on `gpu-run`; `examples/interop.py` runs and
   prints which libraries it tested and which it skipped; `CONTRIBUTING.md`'s
   outside-ESRF steps are followed once in a fresh clone under
   `tmp/t27-release-hygiene/` without `$SLABITZ_DEV_ROOT` in the environment
   (`env -u SLABITZ_DEV_ROOT ...`), and `sbz test` there reports only NOT RUN
   for data it was not given, no failures.

## Reviewer checks

- Put `"v0.0.2dev0"` back in `slabitz/__init__.py` only: `release.yml`'s tag
  check (run its Python snippet by hand with `RELEASE_TAG=v0.0.2.dev0`) must
  fail on the mismatch with the header.
- Remove `SLABITZ_TEST_INSTALLED` handling from `test_python.py`: acceptance 4's
  "installed package" test must fail (it imports `./slabitz`).
- Read every new sentence of Part C (README, CONTRIBUTING, interop page, CHANGELOG)
  against the code; run every command those pages show.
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
