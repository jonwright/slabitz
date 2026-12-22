# AGENTS.md: slabitz status, rules and plan pointer

GPU decoders and encoders for bitshuffle-zstd and bitshuffle-LZ4 HDF5 chunks
(filter 32008, e.g. pac output). Microsoft DirectStorage (DS) GPU zstd decode
shaders (HLSL) transformed and compiled with Slang to CUDA, a Slang port of
the nvCOMP LZ4 decoder, and Slang GPU bitshuffle + plane-aware LZ4/zstd
encoders, driven by a C host library through the CUDA driver API.
History and lessons: `docs/history.md`. Users: `README.md`; building and testing
outside ESRF: `CONTRIBUTING.md`.

## Build and test

Agents work in the shared root `$SLABITZ_DEV_ROOT` (set in the user's
`~/.bashrc`; maintainer: `/data/id11/jon/hdftest/slabitz`, on GPFS, visible
from the login node, the Slurm GPU nodes and crunch). `$HOME` is nearly
full: never put builds, environments, data or worktrees there. The layout
and tools are defined in `docs/archive/dev/T-1_agent_root.md`:

```
$SLABITZ_DEV_ROOT/AGENT_START.md    read first
. $SLABITZ_DEV_ROOT/env.sh          shared env (no pixi on PATH), data variables, sbz, gpu-run
cd $SLABITZ_DEV_ROOT/wt/<task>      your worktree (made by the reviewer: dev-root new <task>)
sbz build && sbz test               kernels linked from the shared cache by source key; lib built locally
gpu-run sbz test                    same on an idle Slurm L40S (all timing goes through this)
```

Shared and read-only: the environment (`env/`), slangc (`shared/slang`),
real data (`data/real`, `$SLABITZ_EXAMPLES`), synthetic data
(`data/synth/current`, `$SLABITZ_SYNTH`), toolchains, related repositories
(`ext/`: pac-zstd with `$PAC_LIB`, bslz4_to_sparse), and `main/`. Write only
in your worktree and `tmp/<task>`. Never run pixi, pip or conda, and never
download: a missing dependency goes into QUESTIONS.txt. Do not search the
filesystem for test data.

Outside ESRF, `tools/setup_workspace.sh` makes a single-checkout workspace
(see `CONTRIBUTING.md`). Run every GPU test under `timeout`: a wave-divergence bug
shows up as a hang.

## Status (2026-12-22)

| Area | State |
|---|---|
| Kernels (`SBZ_KERNELS_ID` `8b8c4d23211357ba`) | **41 Slang entries** (decode + encode, shared stage code in `kernels/lib/`; 11 are for the experimental calls and load on first use). Portable fatbins (`build/kernels/`): sm_35 (NVRTC 11.8), sm_50..sm_90 (nvcc 12.6), compute_90 PTX |
| Decoders | `sbz_zstd_decode`, `sbz_bshuf_decode`, `sbz_bshuf_decode_device` (LZ4 fused/unfused + zstd device chunk walk). Byte-exact vs libzstd (`18d02cbf`..`1.6.0`), hdf5plugin, and 370-entry feature matrix (`run_features.py`); u8–u64, 8k–256k blocks, tails, corrupt input -> per-chunk `dev_err`. ExecuteSequences batched, and fused with the unshuffle for blocks up to 32 KiB (`T24`) |
| Encoders (T17–T19, merged `3f25856`) | `sbz_bshuf_encode_device` + `sbz_bshuf_encode_bound`: bitshuffle-LZ4 (byte-identical to pac) and bitshuffle-zstd (-0.78% vs pac across 12-case matrix, decoded by slabitz, hdf5plugin, `check_rfc`, libzstd `18d02cbf`..`1.6.0`). Hardened C/Python safety + 50k-case ASan `fuzz_encode` + `compute-sanitizer` memcheck clean (`0` errors). L40S 16 frames/call: ZSTD 65.0 / 61.1 GB/s, LZ4 114.5 / 101.8 GB/s (`silicon_u16` / `ceo2_u32`) |
| Hardware verified | Volta+ (`sm_89` L40S; `sm_70` 2x V100 on POWER9, whole suite, `T26`), Pascal (`sm_61` GTX 1050 Ti), Kepler (`sm_35` TITAN Black, driver 340 — both decode and encode verified). `sm_50` GTX 960M pending (`T05`) |
| Public C API & Python package | `include/slabitz.h` (its first comment is the contract: order, waits, lifetimes, alignment, retry, threads) and `slabitz/` (`Codec`, alias `Decoder`; `slabitz.cuda` for arrays and streams). `libslabitz.so` exports the header's 20 functions only (soname `libslabitz.so.0`); tests that need internals load `build/libslabitz_internal.so` through `tests/sbzlib.py`. Codecs: LZ4, zstd, uncompressed bitshuffle. Several calls in flight, each checked at `sbz_ctx_wait`; a scratch overflow sets `SBZ_ERR_RETRY` and is decoded again there. A warm context never blocks the host, encodes included; staging has 64 slots (`src/sbz_stage.h`). The v0.0.1 functions keep their arguments (`tests/test_api_stable.py`): new features are new functions. `make install` puts the kernels in `lib/slabitz/kernels`. v0.0.1 is on PyPI; the `bslz4_to_sparse` hook (`T15`) is on its branch `slabitz-decoder` (`c483f9e`), merged once checked against the release-candidate wheel (T27 Part F) |
| Experimental calls (T34) | No file format yet. **Zigzag** (`sbz_bshuf_{en,de}code_zigzag`, Python `center=`): the `*Zz` kernels are the classic files compiled with `SBZ_ZIGZAG`; the classic cubins carry nothing of it. **Sparse** (`sbz_sparse_{en,de}code_device`, `Codec.encode_sparse`, ...): bytes plus a `sbz_sparse_block` table, bsszstd v2's modes; layout in `kernels/lib/sparse.slangh`. `tests/run_zigzag.py`, `tests/run_sparse.py`; numbers: `bench/experimental.py` |
| Examples & docs | `examples/` (Python, `examples/c/decode_encode.c`, `interop.py` for cupy, torch, jax, numba, pycuda), `README.md` and `docs/` for users, `CONTRIBUTING.md` for people who build it. Workflows: `ci.yml` (no GPU), `lint.yml`, `docs.yml`, `release.yml` |
| `src/host_walk.c` | Bounds-checked (`SBZ_OK` / `CORRUPT` / `LIMIT` / `UNSUPPORTED`, 200k-mutant ASan fuzz). GPU kernels check corrupt block contents since `T11b` (call-wide `SBZ_ERR_CORRUPT`; 0 faults in 20,008 fuzz inputs) |
| Test harness & gates | `sbz test` (29 scripts from `tests/suite.txt`, incl. encode), `sbz test-kernels` (30 pass), `sbz pytest`. Shared test helpers: `tests/sbzlib.py` (loads the library), `tests/paths.py` (data paths). `SLABITZ_REQUIRE_DATA=1` enforces real/synth data; `SLABITZ_SKIP_EXTERNAL=1` skips unbuilt `pac-zstd` external validators. Gate: `bench/gate.py`, 164 decode and 54 encode cells (encode output size gated too, T19b), L40S baseline on the hpc7 nodes |
| Slang targets (compile survey, `T22`) | Survey at 23 decode kernels: SPIR-V 23/23, HLSL 23/23, Metal 17/23, C++ 11/23 (`docs/archive/dev/reports/T22.md`) |

Output lives on the device (`UnCompressedFramesData` / `BshufOutput`);
`sbz_dctx_read_buffer` copies a named buffer back (also the debug hook for
diffing one stage against `kernels/cpu_ref_*.py`).

## Rules that keep it correct

- Edit DS code only through `tools/transform_ds_for_slang.py` (patches must
  match exactly once) or the Slang entries. Never edit generated `.cu`.
  `third_party/` is vendored upstream code: do not modify.
- One cubin per kernel, each its own CUDA module. A merged module is silently
  wrong (include-guarded DS header compiles once under the first kernel's
  macros).
- Any loop containing wave ops must have the same trip count on every lane
  (pattern: `ZSTDGPU_FOR_WORK_ITEMS` in the transform). Otherwise the CUDA
  warp deadlocks.
- Byte/halfword DS buffers are real `uint8_t`/`uint16_t` buffers (no masked
  read-modify-write: it races). FseProbs is int32-element.
- Entry points take `uint2 groupId2 : SV_GroupID` through
  `zstdgpu_ConvertTo32BitGroupId`; a scalar group id breaks grid.x > 1.
- After changing any kernel source (entries, `kernels/lib/`, the transform,
  the Slang preludes), rerun `tools/build_all.py` and commit the regenerated
  `src/sbz_kernels_gen.h`: it holds the launch-checking table and
  `SBZ_KERNELS_ID`, a hash of the kernel sources. Every kernel directory
  carries a `sbz_kernels.id`; the library refuses a directory with another ID
  (a stale kernel set once loaded silently and crashed on a changed argument
  list). Rebuild `build/sm_35` and `build/kernels` after kernel changes.
- Host C uses only CUDA 6.5 driver API calls, `libcuda` via dlopen (Kepler).
- Build only through pixi (or the Makefile with PATCHELF): the libraries must
  have no RPATH. A conda compiler bakes one in, and a cvmfs RPATH overloaded
  cvmfs on crunch (every dlopen of libcuda searched it).
- ASan on this node: the pixi gcc 13.4 runtime sometimes cannot start under the
  Linux 6.8 kernel's address randomisation (loops on "DEADLYSIGNAL"); run
  sanitizer binaries under `setarch $(uname -m) -R` (run_host_walk.py does).
  A fuzz harness must give the code under test exactly its input, no padding,
  or out-of-bounds reads go unseen.
- A test that compares nothing must fail: print compared counts and check
  they are nonzero. Several `0 == 0` checks have passed before.
- Pre-Volta: every Slang `.cu` is compiled with `tools/slang_cuda_prevolta.h`
  pre-included (build_all.py, build_kubins.py). Before sm_70 it makes all
  `*_sync` and `_wave*` calls use `__activemask()` instead of Slang's tracked
  lane masks, which assume Volta semantics; on sm_70+ it changes nothing (the
  sm_89 cubins are byte-identical). `WaveIsFirstLane` reads the mask directly,
  so `tools/slang_compat.h` replaces it. A new wave intrinsic that reads the
  mask without a `*_sync` call needs the same treatment.
- Python 2.7 and 3: every Python file in the repository (`slabitz/`, `tests/`,
  `bench/`, `tools/`, `examples/`, `kernels/cpu_ref_*.py`) runs unchanged on
  both, in ASCII. No f-strings, `nonlocal`, keyword-only arguments, annotations,
  `print(flush=)`, `subprocess.run`/`timeout=`, `time.perf_counter`, `pathlib`,
  `statistics`, `int.from_bytes`, `bytes(array)`; `print` and `/` need their
  `__future__` imports. Tests, bench and tools take the helpers in
  `tests/py23.py` (`run` with a timeout, `perf_counter`, `median`, `from_le`,
  `as_bytes`, ...; its docstring lists the idioms). `sbz lint` (both
  interpreters; CI runs it as `.github/workflows/lint.yml`) must pass before
  every commit. Python 3 only code only in an exceptional case, marked
  `# py3-only: <reason>` on the line (or `# py3-only-file: <reason>`), and said
  in the report. `SBZ_PYTHON="singularity exec --nv
  $SLABITZ_DEV_ROOT/shared/py27/slabitz-py27.sif python2.7" sbz test` runs the
  suite under 2.7 (T29b), with `SLABITZ_LIBZSTD` and `SLABITZ_LIBLZ4` set to the
  environment's `libzstd.so.1` and `liblz4.so.1` (`env/.pixi/envs/default/lib/`;
  the image's own libzstd is 1.3.3, too old for `tests/zstd_compat.py`).
- Worker (DeepSeek via opencode) output is re-verified before commit; say in
  the commit message when a change was worker-drafted.
- Work goes by task files in `docs/dev/` (see its README): one branch per
  task, a report `docs/dev/reports/TNN.md` with every acceptance command and
  its numbers, and the reviewer reruns the acceptance and reviewer checks
  before a merge. A check that did not run is "not run", never "pass".
- Every Python script that launches a kernel directly checks its argument
  list with `tests/kparams.py` `check_args` (from T01); run `sbz
  test-kernels` after any kernel signature change. A short `cuLaunchKernel`
  list is not an error at launch: the kernel reads garbage (2026-11-25: six
  scripts were behind for weeks).
- Performance claims come from `bench/gate.py --compare` over the whole
  matrix (from T03), never from the one case a change targets; "unchanged"
  means within the gate thresholds in every cell.
- Kernel fusion only when all three hold: (1) one workgroup produces exactly
  the tile the consumer needs; (2) the tile fits in groupshared on every
  target, at most 16 KB per group (Vulkan minimum); (3) the intermediate's
  round trip through device memory is a large, measured share of the time.
  Never merge kernels only to save launches (batch them, or later graphs).
  Each stage is written once, as generic device functions in `kernels/lib/`
  over a source/target interface (global buffer or groupshared tile); fused
  and unfused entry points are thin files over them. The unfused kernels stay,
  as fallback (blocks too big for a tile) and as the test oracle (an env
  switch forces them; tests compare both paths).
- Timing: the login node's L40S is shared with other users' jobs. Check
  `nvidia-smi` first (utilisation near 0, no large foreign process); a busy
  GPU makes every number and every ratio meaningless. For a clean GPU, run a
  short Slurm job: `--partition=low-gpu --gres=gpu:nvidia_l40s:1` (example:
  `$SLABITZ_WS/tmp/p3chk/slurm/overlap.sbatch`).
- An upload with `cuMemcpyHtoD` from pageable memory can return before its last piece
  is on the device, and work on another stream does not wait for it. Tests upload with
  `sbzlib.upload` (T33: `run_api.py` failed 12 of 12 runs on one node, fewer on others).
- Timing: performance claims come from the regression gate, `bench/gate.py`
  (`sbz gate`), over the whole matrix (164 decode cells: 5 codecs x 3 datasets x
  u16/u32 x 2 masks x sync/async/device, plus synthetic twins and worst cases;
  54 encode cells `enc-*`, whose compressed size must stay within +0.1%),
  never from the one case a change targets. `--compare` checks a run against
  `bench/baselines/<gpu>.json`; `sbatch bench/slurm/gate.sbatch` writes the L40S
  baseline on an idle GPU. `gate.sbatch` runs on the hpc7 L40S nodes (EPYC 9454),
  the baseline's CPU class, except gpu5l40s-04: `gate.py` fails a compare across
  CPU models or from a host whose one-thread memcpy is more than 15% below the
  baseline's, because the host-walk-bound LZ4 cells ran x1.30-1.55 slower on hpc7
  than on the one hpc8 node, frcrg-gpu5l40s-01, and x1.38 on gpu5l40s-04 (16.7
  GB/s against 22) than on the other hpc7 nodes (T19b). On a node other than the
  baseline's the wall limit is +20% (same node: +5% and 3 IQR); kernels are +20%
  and 20 us on any node. A cell over a limit is measured once more and fails
  only if the re-run is also over (decided 2026-11-28). Old cards (1050 Ti,
  960M) are checked for correctness only, with no timing baseline. Rules:
  - A PR touching `kernels/`, `src/` or `tools/transform_ds_for_slang.py`
    includes the `--compare` table in its report, from
    `sbatch bench/slurm/gate.sbatch --compare` (any node it selects; the baseline's node,
    `-w $(SLABITZ_GATE_GPU=l40s python3 bench/gate.py --baseline-node)`,
    gives the tighter wall check).
  - A PR that makes cells faster refreshes the baseline
    (`bench/gate.py --write-baseline` in Slurm) in the same commit.
  - A cell that regresses needs an explicit reason in the report, accepted
    by the maintainer, and then a refreshed baseline.
- Timing: ncu does not work on the L40S node (`RmProfilingAdminOnly: 1`); do
  not spend time on environments for it. Use `SLABITZ_PROFILE=1` (CUDA events,
  syncs after every op, so small kernels look slower than they are). LZ4
  reference: `bench/ref_bslz4_cuda.py` (times bslz4_to_sparse's GPU
  `chunk2sparse.decompress`; the top-level `decompress` is its CPU decoder).

## Pre-Volta (crunch)

crunch (TITAN Black sm_35, driver 340) mounts the workspace. Build here:
`pixi run build && pixi run -e kepler build-sm35` (`build/sm_35/`, NVRTC
11.8). On crunch, from the same workspace:
`python3 tests/check_bshuf.py --kernels build/sm_35` (reference data in
`tests/data/crunch`; `sbz test` runs it with the default kernels); the workspace pixi env runs there too, so any test works with
`SLABITZ_KERNEL_DIR=$PWD/build/sm_35 .pixi/envs/default/bin/python3
tests/<name>.py` (per-kernel tests take the cubin as argv). The portable
set: `PYTHON=$PWD/.pixi/envs/default/bin/python3 bash
tests/run_suite_kernel_dir.sh $PWD/build/kernels`. The tests call `make`:
build the library on the login node first (`make -q` must be clean), or
make relinks it on crunch, where there is no patchelf. CUDA device 0
is the TITAN Black (nvidia-smi lists it second). `tools/dump_parse.py`
dumps the parse-stage buffers for diffing two GPUs. Kernels built by NVRTC
11.8 that call `printf` do not load under driver 340; debug by writing values
to an output buffer.

## Plan and next steps

The single actionable plan is `docs/dev/README.md`. Everything the
release needs is done (`T27`). Open, not blocking: the suite on crunch at the current
kernel ID (`T05`; the machine is off) and the `bslz4_to_sparse` merge (`T15`). `T21` and `T10` part 2 are wontfix. Completed task files and reports live in
`docs/archive/dev/` and `docs/history.md`.

Intended use, which every API and performance decision serves: frames arrive
as a stream, the upload of batch n+1 overlaps the decode of batch n, decoded
frames stay on the GPU and are reduced there (e.g. bslz4_to_sparse's sparse
and integrate kernels), and only results smaller than the compressed input
come back. Throughput is then max(upload, device time) per frame, so a call
must not block the host: caller-owned device (or pinned) input, no mid-call
readback except exact mode, per-chunk status left on the device, buffers
reused across calls.

Known limits (tasks that change them in brackets). Rejected before any GPU
work with `SBZ_ERR_UNSUPPORTED` (T09): frames without Frame_Content_Size
in plain zstd input (`sbz_dctx_decompress`, `_frames`) [T10 part 2,
wontfix for v1; inside bitshuffle-zstd chunks they decode since T10, sized from
the chunk's block size], a window of 2^29 bytes or more (kept: the GPU packs offsets
in 29 bits), any Dictionary_ID field (value 0 too). More than 1 GiB of zstd
output per call returns `SBZ_ERR_LIMIT` (the DS request limit; callers
split). On the GPU (T09), a frame that decodes past or short of its content
size, a block over 128 KiB, and a match reaching before its frame's start
(`--patch-from` frames) set a per-frame status and return `SBZ_ERR_CORRUPT`;
such blocks are not written, so neighbours stay intact. Since T11b, a corrupt
compressed block (a literal or stream size past the block, an FSE accuracy log
or probability sum out of range, more symbols than the code has, Huffman
weights giving codes over 11 bits, a Repeat FSE mode with no earlier table,
literal lengths past the block's literals) sets a call-wide flag
(`Counters.Frames_RequestTooLarge` value 4, `kzstdgpu_CallFlag_CorruptBlock`):
every later kernel exits and the whole call returns `SBZ_ERR_CORRUPT` (every
`dev_err` entry of the call, not only the corrupt frame's). T11's fuzz
(`tests/run_gpu_corrupt.py --require-zero`, `--long` for 20,000 inputs) finds 0
GPU faults (was 11 in 2008), and 0 memcheck errors in 2008 under
`compute-sanitizer` (`--sanitize 2008`); the seven committed reproducers in
`tests/data/corrupt_faults/` are memcheck-clean. A fuzz is not a proof: do not
decode untrusted data. A GPU fault, if one is found, is a CUDA illegal-address
error (700/719): the call fails and the process can no longer use the GPU
(primary context). Valid frames are memcheck-clean since T11a (literal slack).

Out of scope for v1: dictionaries (rejected, UNSUPPORTED), GPU checksum verification
(checksums are skipped). Vulkan backend later (behind `src/sbz_backend.h`).
