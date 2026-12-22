# T29b: The test suite runs on Python 2.7

Status: open
Executor: worker (DeepSeek, script by script) + Claude (the helpers below, review)
Depends on: T29; the image `$SLABITZ_DEV_ROOT/shared/py27/slabitz-py27.sif`, which
the maintainer builds from `tools/esrf/py27.def` (agents do not download)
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
  hdf5plugin 2.3.2, pytest 4.6.11, bslz4_to_sparse 0.0.23 (its py2.py3 wheel; added
  2026-12-16 for `decode_chunk`), with the user site off. The run sets
  `SLABITZ_LIBZSTD` and `SLABITZ_LIBLZ4` to the environment's libraries
  (`$SLABITZ_DEV_ROOT/env/.pixi/envs/default/lib/libzstd.so.1`,
  `liblz4.so.1`).
- **`tests/h5compat.py` (Claude, first):**
  - `bitshuffle_filter(nelems, cname, clevel)` returns the hdf5plugin keyword
    arguments. With `cname="lz4"` on an hdf5plugin without `cname`, it returns
    the old LZ4 form.
  - `h5_zstd_ok()`: False when the installed hdf5plugin cannot write or read
    bitshuffle-zstd.
  - `chunk_coords(ds)`: every chunk's offset, from `get_chunk_info` where it
    exists, else from the chunk grid (`ds.shape`, `ds.chunks`).
  - `read_chunk(dsid, offsets)`: `read_direct_chunk(...)[1]` as bytes. On
    Python 2 it calls `H5Dread_chunk` in h5py's own libhdf5 through ctypes,
    under h5py's lock, as bslz4_to_sparse 0.0.23's `read_direct_chunk` does
    (decided 2026-12-16; it replaced a parser of the repr text). A test reads
    the chunks of a committed file under 2.7 and checks them against hashes
    Python 3 recorded. Every raw-chunk read in `tests/`, `bench/` and `tools/`
    goes through it. The two examples do not import from `tests/`, so they
    carry a short copy.
  - `NOT_RUN = 3` and `finish()`.
- **zstd inputs on Python 2: a Python 3 fixture (decided 2026-12-16).**
  hdf5plugin 2.3.2 cannot write bitshuffle-zstd. Every place a test writes a
  bitshuffle-zstd dataset goes through one `h5compat` helper that returns the
  raw chunks and the uncompressed bytes. Under Python 3 it writes with
  hdf5plugin as today; with `SLABITZ_PY27_FIXTURES=<dir>` set it also stores
  both, by a key the test gives (script and case name), in an HDF5 file in that
  directory. Under Python 2 without hdf5plugin-zstd it reads them back from
  there (`read_chunk` and a plain dataset read: no zstd filter needed). Python
  2's `default_rng` fallback gives other numbers than Python 3's, so a test
  uses the returned bytes as its reference, never its own array. A Python 3
  step writes the fixtures: `tests/make_py27_fixtures.py` (default directory
  `build/py27_fixtures/`); `sbz test`, `sbz pytest` and `sbz test-kernels`
  under a Python 2 `SBZ_PYTHON` run it first. A missing fixture is a failure,
  never a skip (bslz4_to_sparse learned this: `ed45c0e`).
- **zstd reference decoding on Python 2:** `h5compat.decode_chunk(chunk,
  dtype)` decodes one bitshuffle-LZ4 or -zstd chunk on the CPU:
  `bslz4_to_sparse.decompress` (0.0.23 decodes zstd on Python 2) where it
  imports, else `tests/zstd_compat.py`/`tests/lz4_compat.py` and
  `bshuf_compat`. It replaces hdf5plugin as the reference wherever a test
  decodes a chunk it did not write through the fixture helper (the encoders'
  output, `run_pac_fixtures`, the real data files), on Python 2 only.
  `tests/test_py23_compat.py` checks it against hdf5plugin under Python 3.
- **"Not run" is for Python 2 only,** for what the fixture and `decode_chunk`
  cannot cover. Such a case is counted as not run. A script prints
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
   same under `$PY27`: all pass. The `bshuf_compat`, `read_chunk` and
   `decode_chunk` checks print nonzero compared byte counts.
3. Python 3, `CUDA_ARCH=sm_89`:
   - `sbz test`: 21 passed.
   - `sbz test-kernels`: 30 PASS, 0 FAIL, 2 RETIRED.
   - `sbz pytest`: the passed and skipped counts of T29's report.
   - The three examples pass.
4. Python 2.7 (`SBZ_PYTHON="$PY27"`):
   - `sbz test`: 0 failed. The zstd cases run from the fixture; any `not run`
     is listed in the report with its reason.
   - `sbz test-kernels`: 30 PASS.
   - `sbz pytest`: 0 failed. Each skip names its image limit.
   - `quickstart.py` passes; `hdf5_roundtrip.py` and `bench_simple.py` pass
     their LZ4 part (the examples do not use the fixture).
5. A table in the report: compared counts per script under 3 and under 2.7, and
   not-run counts. Every script that runs under 2.7 compares a nonzero count.
6. If `bench/` changed: `sbatch bench/slurm/gate.sbatch --compare` passes.

## Reviewer checks

- Make `h5_zstd_ok()` return False under Python 3: `sbz test` fails (no not-run
  under 3).
- Break `bshuf_compat`'s tail handling: `tests/test_py23_compat.py` fails under
  Python 3.
- Under 2.7, with `SLABITZ_PY27_FIXTURES` pointing at an empty directory: every
  zstd case fails (a missing fixture is a failure), and `sbz test` goes on to
  the next script.
- Under 2.7, a script that exits 3: `sbz test` reports `NOT RUN` and goes on.
- Under Python 3, `decode_chunk` without bslz4_to_sparse and with it (where
  installed) gives hdf5plugin's bytes (`tests/test_py23_compat.py`).

## Report

`docs/archive/dev/reports/T29b.md`: each acceptance command with its numbers, the table
from acceptance 5, and each change that was not mechanical.
