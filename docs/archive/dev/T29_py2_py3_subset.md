# T29: Every Python file runs on Python 2.7 and 3

Status: done (report `docs/archive/dev/reports/T29.md`); the 2.7 test suite is T29b
Executor: Claude (lint, helpers, kernel-key scripts, CI, review) + worker (the
conversion of the other files)
Depends on: -
Branch: `t29-py2-compat`

## Background

The maintainer's rule is that all Python code runs unchanged on Python 2.7 and
3 (ASCII source; no f-strings, `nonlocal`, keyword-only arguments, ...). On
2026-12-15, 43 of the 132 tracked Python files did not even compile under 2.7
(f-strings since T11 and T13, keyword-only arguments in `bench/gate.py` and
`slabitz/loader.py`), and `tools/lint_py.py` found 858 findings in 112 files
under Python 3: `subprocess.run` with `timeout=`, `time.perf_counter`,
`print(flush=)`, `bytes(array)` (that is `str(array)`, the text, on 2.7),
`int.from_bytes`, `statistics`, `pathlib`, missing `__future__` imports. Nothing
checked the rule, so it decayed.

## Part A: the check and the helpers (Claude, done first)

1. `tools/lint_py.py`: under Python 3, flags Python 3 only syntax, library
   calls, keywords, modules and builtins, Python 2 only names, `print`/`/`
   without their `__future__` import, non-ASCII bytes; under Python 2.7 it also
   compiles every file. Exceptions: a version test or an `ImportError`
   fallback; `# py3-only: <reason>` on a line or `# py3-only-file: <reason>` in
   the first five lines (exceptional, and said in the report). Two rules came
   from the 2.7 run on the GPU: `isinstance(x, int)` without `long` (device
   pointers are `long` on 2.7: use `numbers.Integral`), and an import through a
   directory with no `__init__.py` (Python 2 has no namespace packages).
2. `tests/py23.py`: `run`/`check_output` with a timeout (Python 2's subprocess
   has none, and every GPU test runs under one), `TimeoutExpired`,
   `perf_counter`, `monotonic`, `makedirs`, `temp_dir`, `which`, `median`,
   `mean`, `from_le`/`to_le`, `as_bytes`, `Barrier`, `default_rng` (numpy's
   `default_rng` where it exists, so Python 3 data is unchanged; a `RandomState`
   with the same methods on numpy 1.16, the last release for 2.7).
3. `tests/test_lint_py.py`: the lint finds each construct and is quiet on the
   allowed forms, on both interpreters; the helpers work on both; the whole tree
   is clean.
4. `sbz lint` (both interpreters; a missing 2.7 is a failure), `SBZ_PYTHON` for
   `sbz test`/`sbz test-kernels`/`sbz pytest` under another interpreter. The
   lint uses `$SLABITZ_DEV_ROOT/shared/py27/slabitz-py27.sif` (`tools/esrf/py27.def`:
   Python 2.7.17, numpy 1.16.6, h5py 2.10.0, hdf5plugin 2.3.2, pytest 4.6.11,
   user site off) when it is built, else `snakepit-legacy.sif` (the standard
   library is all the lint needs).
5. `.github/workflows/lint.yml`: the lint under Python 3.12 plus the self-test,
   and the lint under `python:2.7` (docker), on every push and pull request.
6. `AGENTS.md` rule and `docs/dev/README.md` step: `sbz lint` before each commit.
7. `tools/kernel_sources.py` and `tools/gen_kernel_table.py` (they define the
   source key and `SBZ_KERNELS_ID`): `pathlib` replaced by a matcher that
   reproduces `pathlib.Path.glob` (hidden names, `**`, component order).

## Part B: the conversion (worker)

Every other file with a finding, without changing what it does under Python 3:
same output text, same numbers, same files written, same data generated (hence
`py23.default_rng`). Decided:

- f-strings -> `"...".format(...)` or `%` with the same format spec;
  `{x=}` -> `"x={!r}".format(x)`.
- `print(..., flush=True)` -> `print(...)` then `sys.stdout.flush()` (or the
  `file=`'s flush). Every file that calls `print` or uses `/` gets `from
  __future__ import print_function, division` (after the module docstring).
- `subprocess.run`/`check_output` with `timeout=`, `capture_output=`, `text=`
  -> `py23.run(cmd, timeout=, capture=, text=, check=, cwd=, env=)` /
  `py23.check_output`; `subprocess.TimeoutExpired` -> `py23.TimeoutExpired`;
  `subprocess.DEVNULL` -> `open(os.devnull, "wb")`.
- `time.perf_counter`/`monotonic`, `statistics.median`/`mean`,
  `tempfile.TemporaryDirectory`, `os.makedirs(exist_ok=True)`, `shutil.which`,
  `threading.Barrier`, `numpy.random.default_rng` -> the `py23` helpers.
- `int.from_bytes(b, "little")`/`to_bytes` -> `struct` for fixed sizes, else
  `py23.from_le`/`to_le`. `bytes(numpy_array)` -> `.tobytes()`; `bytes(n)` ->
  `b"\0" * n`; `bytes([..])` -> `bytes(bytearray([..]))`; other buffers ->
  `py23.as_bytes`. Indexing or iterating `bytes` for integers ->
  `bytearray(b)[i]`.
- `nonlocal` -> a one-element list. Keyword-only arguments -> `**kw` with
  `kw.pop(name, default)` and a `TypeError` for leftovers (or plain keyword
  parameters when there is no `*args`). `a, *b = x` -> slices. `[*a, b]` ->
  `list(a) + [b]`. `f(*a, b)` -> `f(*(list(a) + [b]))`. `raise X from e` ->
  `raise X`. `super()` -> `super(Class, self)`.
- `concurrent.futures` thread pools -> `multiprocessing.pool.ThreadPool`
  (`close()`/`join()` in a `finally`). `pathlib` -> `os.path`.
  `open(encoding=)` -> `io.open` (write `u"..."` text, or open in binary and
  encode). `os.cpu_count()` -> `multiprocessing.cpu_count()`. `max/min(default=)`
  -> an explicit test. `math.inf` -> `float("inf")`.
- Where the order of a dict's items reaches output, a file or a comparison,
  use `collections.OrderedDict` or sorted keys (Python 2 dicts are unordered).
  `round(x)` used as an int -> `int(round(x))`.
- `tests/`, `bench/`, `tools/` import `py23` (put `tests/` on `sys.path` the way
  they already do for `zstd_compat`). `slabitz/`, `examples/`, `kernels/` and
  `check_bshuf.py` do not import from `tests/`: they use the inline idioms
  (examples: `numpy.random.RandomState(seed)` with `randint`/`random_sample`).
- Non-ASCII -> ASCII (`--` for a dash, `x` for a times sign, `u` or "micro"
  for mu).
- Shebangs stay as they are.

`tools/transform_ds_for_slang.py` is part of `SBZ_KERNELS_ID`, so the ID
changes; its output must not.

## Acceptance

From the worktree, `. $SLABITZ_DEV_ROOT/env.sh`, `export PYTHONPATH=$PWD
SLABITZ_SKIP_EXTERNAL=1`; `PY27="singularity exec --nv
$SLABITZ_DEV_ROOT/shared/py27/snakepit-legacy.sif python2.7"`.

1. `sbz lint`: "0 findings" under both, exit 0.
2. `python3 -m pytest -q tests/test_lint_py.py` and `$PY27 -m pytest -q -p
   no:cacheprovider tests/test_lint_py.py`: all pass (8 tests).
3. Transform output unchanged: `main/`'s and the branch's
   `tools/transform_ds_for_slang.py --out` into two directories under
   `tmp/t29-py2-compat/`; `diff -r` prints nothing (Python 3, and the branch's
   under 2.7 as well).
4. Kernels unchanged: `sbz build`, `sbz build-sm35`, `sbz build-fatbins` from
   source (new key); `git diff main -- src/sbz_kernels_gen.h` changes only the
   `SBZ_KERNELS_ID` line; every cubin and fatbin is byte-identical (`cmp`) to
   the set of `main`'s key `b582d456569ba36c`.
5. Python 3, on an L40S (`gpu-run`): `CUDA_ARCH=sm_89 sbz test` all passed (21
   scripts), `sbz test-kernels` 30 PASS / 0 FAIL / 2 RETIRED, `sbz pytest` passed
   (count) and skipped (count).
6. Python 2.7, the same three on an L40S with `SBZ_PYTHON="$PY27"`: recorded
   per script with the cause of each failure (the image's packages, or the
   code). Decided 2026-12-15: making the whole suite pass under 2.7 is T29b;
   here the package passes (acceptance 8, `quickstart.py`).
7. `sbatch bench/slurm/gate.sbatch --compare` (bench code changed): gate pass.
8. Examples (`quickstart.py`, `hdf5_roundtrip.py`, `bench_simple.py`) pass
   under Python 3; `quickstart.py` passes under 2.7 (the other two need
   hdf5plugin-zstd: T29b).

## Reviewer checks

- Put an f-string into `tests/run_api.py`: `sbz lint` fails under both (SYNTAX
  under 3, COMPILE under 2.7).
- Remove `from __future__ import division` from a file that uses `/`:
  `sbz lint` reports FUTURE.
- Make `py23.run` ignore `timeout` on Python 2: `test_run_capture_and_timeout`
  fails under 2.7.
- Make `kernel_sources._match` skip hidden names or sort by string: the key
  printed by `python3 tools/kernel_sources.py` changes.
- Hide the 2.7 image (`SLABITZ_PY27_SIF=/nonexistent sbz lint`): exit 1 with
  "did not run".

## Report

`docs/archive/dev/reports/T29.md`: each acceptance command with its numbers, the
files exempted with `py3-only` (if any) and why, the Python 2.7 failures that
are the image's, and "not run" for the GitHub workflow until its first run.
