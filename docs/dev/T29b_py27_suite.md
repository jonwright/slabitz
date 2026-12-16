# T29b: The test suite runs on Python 2.7

Status: open
Executor: worker (DeepSeek, script by script) + Claude (the helpers below, review)
Depends on: T29; the image `$SLABITZ_DEV_ROOT/shared/py27/slabitz-py27.sif`, which
the maintainer builds from `tools/py27.def` (agents do not download)
Branch: `t29b-py27-suite`

## Background

T29 made every Python file compile under 2.7 and pass `sbz lint`, and checked the
package on 2.7 (`examples/quickstart.py` passes). It did not run the GPU test suite
under 2.7. The first 2.7 run on an L40S (at `3d6e31f`, before T29's last fixes) gave `sbz test` 2 of 21 scripts passing,
`sbz test-kernels` 2 PASS / 28 FAIL, and `sbz pytest` 57 failed / 18 passed. T29
then fixed these causes:

- `kernels/` and `tools/` became packages.
- Pointers on 2.7 are `long` (`numbers.Integral`).
- `slabitz.zstd_frame` read its frame descriptor as a str.
- `tools/edu_oracle.py` wrote a `str` to an `io.open` text file (19 kernel
  scripts, `run_host_walk`, `run_chain_stage01`).
- `run_frame_bounds.py` read a byte as a str.

T29's report has the rerun at its tip: `sbz test` 4 of 21, `sbz test-kernels`
27 PASS / 3 FAIL, `sbz pytest` 47 passed / 29 failed (logs in
`$SLABITZ_DEV_ROOT/results/t29-py2-compat/py27d/`). The causes that remain fall into these
classes:

1. **hdf5plugin 2.3.2**, the last release for Python 2, has no bitshuffle-zstd:
   `hdf5plugin.Bitshuffle` has no `cname`, and reading a zstd dataset fails with
   `IOError: Can't read data (Non integer number of elements.)`. This breaks
   `run_bshuf_chain`, `run_bslz4_chain`, `run_chain_frames`, `run_*_device`,
   `run_zstd_async`, `run_pac_fixtures`, `run_api`, `run_zstd_encode`, most of
   `test_python.py`, and `hdf5_roundtrip.py`/`bench_simple.py`.
2. **The `bitshuffle` Python package** has no Python 2 build. `run_unshuffle_slow`,
   `run_unshuffle_warp`, `run_encode_stages`, `run_lz4_encode`, `run_api` and
   `run_zstd_encode` import it.
3. **h5py 2.10 on HDF5 1.10.4** has no `DatasetID.get_num_chunks` or
   `get_chunk_info` (`run_synth_decode`).
4. **bytes versus int and str**, script by script. The lint cannot see these
   (examples: `tools/synth/zstdlib.py`, the `val |= b[i] << ...` loops in
   `kernels/cpu_ref_*.py` when `b` is `bytes`; `run_host_walk.py:385`). Also
   `io.open(..., "w")` text files written with `str` (`write() argument 1 must
   be unicode`): write `u"..."` or open in binary.
5. **h5py 2.10's `read_direct_chunk` on Python 2** returns the `repr` text of an
   `array('B', [...])` rather than the chunk. A 32-byte chunk comes back as a
   130-character str starting `"array('B', [0, 1, 2"` (checked with the image's
   own h5py, user site off). This is an h5py bug, and the h5py releases that fix
   it are Python 3 only. 17 files in `tests/`, `bench/` and `tools/`, and both
   examples, read raw chunks this way.

## Decided

- **Image:** `slabitz-py27.sif`: Python 2.7.17, numpy 1.16.6, h5py 2.10.0,
  hdf5plugin 2.3.2, pytest 4.6.11, with the user site off. The run sets
  `SLABITZ_LIBZSTD` and `SLABITZ_LIBLZ4` to the environment's libraries
  (`$SLABITZ_DEV_ROOT/env/.pixi/envs/default/lib/libzstd.so.1`,
  `liblz4.so.1`).
- **`tests/h5compat.py` (Claude, first):**
  - `bitshuffle_filter(nelems, cname)` returns the hdf5plugin keyword arguments.
    With `cname="lz4"` on an hdf5plugin without `cname`, it returns the old
    LZ4 form.
  - `h5_zstd_ok()`: False when the installed hdf5plugin cannot write or read
    bitshuffle-zstd.
  - `chunk_coords(ds)`: every chunk's offset, from `get_chunk_info` where it
    exists, else from the chunk grid (`ds.shape`, `ds.chunks`).
  - `read_chunk(dsid, offsets)`: `read_direct_chunk(...)[1]` as bytes. On
    Python 2, when the result is a str that starts with `"array('B', ["`, it
    parses the integer list back into bytes. A test reads the same chunks of a
    real file under 2.7 and checks them against bytes stored by Python 3.
    Every raw-chunk read in `tests/`, `bench/` and `tools/` goes through it.
    The two examples do not import from `tests/`, so they carry a few-line
    copy.
  - `NOT_RUN = 3`.
- **"Not run" is for Python 2 only.** A case that needs hdf5plugin-zstd while
  `h5_zstd_ok()` is False is counted as not run. A script prints
  `not run: <n> (<reason>)` next to its compared count. If it compared nothing
  and some cases were not run, it exits `NOT_RUN`, and only when
  `sys.version_info[0] == 2`. Under Python 3, a missing zstd filter stays a
  failure, as it is today. A script that compared nothing and skipped nothing
  fails, as before.
- **`sbz test`** runs every script, even after a failure. It reports `NOT RUN`
  for exit code 3, prints a summary (`passed / failed / not run`), and fails if
  any script failed. pytest: such cases `pytest.skip` with the reason, on
  Python 2 only.
- **`tests/bshuf_compat.py` (Claude, first):** the `bitshuffle` package where it
  can be imported, else numpy over `tools/synth/metrics.py`'s helpers. It covers
  `bitshuffle(a, block_size)`, `bitunshuffle(a, block_size)` and
  `compress_lz4(a, block_size)` (the last through `tests/lz4_compat.py`), with
  the package's block sizes and its raw tail. `tests/test_py23_compat.py` checks
  that it gives the same bytes as the package under Python 3: u8, u16, u32 and
  u64; lengths with and without a tail; block sizes 0, 4096 and odd. Scripts
  import `bshuf_compat` instead of `bitshuffle`.
- **Everything else:** the T29 Part B rules. Python 3 behaviour does not change:
  same output, same numbers, same files.
- **Examples:** on an hdf5plugin without zstd, `hdf5_roundtrip.py` and
  `bench_simple.py` run their LZ4 part and print that zstd was not run. Under
  Python 3 they do what they do today.

## Acceptance

From the worktree: `. $SLABITZ_DEV_ROOT/env.sh`, then `export PYTHONPATH=$PWD
SLABITZ_SKIP_EXTERNAL=1`, then
`PY27="singularity exec --nv $SLABITZ_DEV_ROOT/shared/py27/slabitz-py27.sif python2.7"`,
with `SLABITZ_LIBZSTD` and `SLABITZ_LIBLZ4` set as above. Every GPU run goes
through `gpu-run`.

1. `sbz lint`: 0 findings under both interpreters.
2. `python3 -m pytest -q tests/test_py23_compat.py tests/test_lint_py.py` and the
   same under `$PY27`: all pass. The `bshuf_compat` comparison prints a nonzero
   compared byte count.
3. Python 3, `CUDA_ARCH=sm_89`:
   - `sbz test`: 21 passed.
   - `sbz test-kernels`: 30 PASS, 0 FAIL, 2 RETIRED.
   - `sbz pytest`: the passed and skipped counts of T29's report.
   - The three examples pass.
4. Python 2.7 (`SBZ_PYTHON="$PY27"`):
   - `sbz test`: 0 failed. Each `not run` names hdf5plugin-zstd as its reason.
   - `sbz test-kernels`: 30 PASS.
   - `sbz pytest`: 0 failed. Each skip names its image limit.
   - `quickstart.py` passes; `hdf5_roundtrip.py` and `bench_simple.py` pass
     their LZ4 part.
5. A table in the report: compared counts per script under 3 and under 2.7, and
   not-run counts. Every script that runs under 2.7 compares a nonzero count.
6. If `bench/` changed: `sbatch bench/gate.sbatch --compare` passes.

## Reviewer checks

- Make `h5_zstd_ok()` return False under Python 3: `sbz test` fails (no not-run
  under 3).
- Break `bshuf_compat`'s tail handling: `tests/test_py23_compat.py` fails under
  Python 3.
- Run a 2.7 script whose cases all need zstd: exit code 3, and `sbz test` reports
  `NOT RUN` and goes on.

## Report

`docs/dev/reports/T29b.md`: each acceptance command with its numbers, the table
from acceptance 5, and each change that was not mechanical.
