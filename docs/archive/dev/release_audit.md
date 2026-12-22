# Pre-release audit, 2026-12-16

Item list behind tasks T30-T34 and T27 (`README.md`). Each task names the items it
takes; an item is done when its task merges. Line numbers are on `cc86728` (main after
T29b): re-find each line on the task's base commit before changing it, and record in
the task report any item that no longer applies.

Read-only audit by three Claude reviewers (C library, Python package and examples,
tests/bench/tools) plus the docs by hand. Items already planned (T27, T28, T23, T19b,
ext) are left out.
Spot-checked by hand: A1, A2, A3, B1, B2, B4, C1, C2, D1.

## A. C library (src/, include/, Makefile)

A1. Early SBZ_ERR_ARGS returns leave the previous call's message in sbz_ctx_error
    (sbz_chain.c:3536 bshuf_decode_device_impl, :3568, :3598; :3630 NOMEM with no
    message). Route through fail() naming the argument. S
A2. Encoder maps device alloc failure to SBZ_ERR_BACKEND, not NOMEM
    (sbz_encode.c:96-97 ensure_buf, callers :374-381, :531-553). S
A3. sbz_bshuf_encode_device blocks the host: queued_since_sync >= 4 -> sync_done
    (sbz_encode.c:517-523); ensure_stage syncs on growth (:109). Header :199 says
    "without synchronizing". Per-slot events like the decoder's stage_reserve. M (T28?)
A4. make install: lib looks in <libdir>/kernels, nothing installs kernels; no soname
    (Makefile:65-71). M
A5. ~32 internal symbols exported with SBZ_API (sbz_chain.h 19, sbz_encode.h 12,
    sbz_backend.h 1); tests use them via ctypes. Decide: hide (test build) or document
    as unstable. M
A6. Dead pre-T25 replay path: rp_public branches unreachable (replay_device
    2820-2853, 2665/2683/2711-2715/2739, replay_exact case 6 2577-2599, rp_codec,
    rp_stream); bshuf_decode_zstd_device reads dc->rp_spans implicitly (:2157). Two
    async mechanisms (sbz_dctx_*_async/pending/replay for tests vs sbz_call_rec):
    retiring the first removes ~400 lines. M
A7. Comments contradicting code: sbz_chain.h:4-5 (stage 2 "next slice");
    sbz_dctx_bshuf_decompress_async doc "first call runs exactly" (removed T25);
    sbz_chain.c:1534-1537 contradictory pair; :575-580 host_prepare text above
    stage_reserve ("copied back to back" vs "no host copy" 661-663); :360-366 two
    stacked comments; host_walk.h:60-63 alignment/padding requirement no longer true;
    slabitz.h:1 "decoder public C API", :103 "Create a decode context". S
A8. Env vars: read once at create, documented table, test-only ones marked.
    SLABITZ_DEBUG_SYNC presence-only (=0 enables) unlike the others (atoi>0);
    README says "each kernel stage", it is only zstd stage 2. CUDA_DRIVER, PROFILE,
    TRACE ("gztrace"), CHECK_SYNC, FORCE_OVERFLOW, LZ4_FUSED, ZSTD_FUSED undocumented.
    README:120 claims a build/ fallback for the kernel dir: C has none (Python has). S
A9. Lost errors: ctx_query_impl (:3676) does not copy be->err; ctx_wait_impl (:3660)
    drops the decode error when encode also failed; zstd_decode frames!=NULL, n==0
    silently becomes back-to-back walk while sbz_zstd_frame_sizes says ARGS (:3034);
    frame_sizes ARGS vs host_prepare LIMIT for src_size > 4 GiB (:3031). S
A10. Encoder frees device/pinned memory without sync_done (sbz_encode.c:91-92,
    209-226; sbz_ctx_destroy destroys encoder before decoder sync). Unverified hazard. S
A11. bshuf_walk_chunk truncates nf to uint32 but uses untruncated nfull
    (sbz_chain.c:1702); no per-chunk 4 GiB check before accumulating (:2391). Safe by
    arithmetic only. S
A12. Naming: GPUS_ZSTD_HOST_WALK_H guard, Gz* buffers, gztrace; call kinds magic 1-7
    (enum); 81 task/phase refs in src/; DS_MIN_COUNT_BLOCKS unused; identical ternary
    branches :1233-1241; SBZ_ENC_CODEC_* duplicates SBZ_CODEC_*;
    HufLitIdToHufWId_DBG and DispatchArgs allocated every call, unused;
    sbz_ectx_read_buffer vs sbz_dctx_read_buffer semantics differ. S-M
A13. Optional split of sbz_chain.c (3934 lines): buffers/launch, zstd stages,
    bshuf/lz4, dctx+replay, public API + call records. M
A14. Stricter warnings: -Wshadow (sbz_chain.c:2689, sbz_encode.c:405,419),
    -Wconversion (sbz_chain.c:1987 grid count u64->u32, sbz_cuda.c:323), -Wcast-qual
    (sbz_cuda.c:610), format attribute on fail(). Default flags: 0 warnings. S

## B. Python package and examples

B1. decode((c0,c1,c2), ...) with exactly 3 chunks is taken as (buf, offsets, lengths)
    (__init__.py:464-479). Drop the tuple form (keywords cover it) or type-check. S
B2. encode() calls self.wait() (:779): blocks, and raises earlier decode errors from
    encode (result lost). Guard or document; real fix needs per-call wait. S/M
B3. Examples upload zstd chunks with no 64-byte slack before decode_device
    (hdf5_roundtrip.py:134, bench_simple.py ~146); optionally decode_device checks
    src size >= max(off+len)+64. S
B4. encode() copies the whole worst-case dst back then slices (:783):
    d_dst[:total_out].get(). S
B5. No public way to make device arrays/streams: examples import private
    slabitz._backend_drv (asarray, empty, Stream); returned array class undocumented,
    no __repr__/__array__ (np.asarray(out) -> 0-d object array). M (decision)
B6. __cuda_array_interface__/__dlpack__ docstrings say data complete, stream None
    (copied from bslz4_to_sparse); decode() outputs are complete only after wait(). S/M
B7. Exceptions: CudaError(RuntimeError) not a SlabitzError and not exported; no GPU ->
    ImportError from Decoder(); NOMEM/BACKEND/KERNEL -> generic SlabitzError; ARGS ->
    ValueError undocumented. S
B8. encode(ndarray) is one frame whatever its ndim; a 3-D stack gives one chunk. Doc
    or batch option. S
B9. Block defaults: DEFAULT_BLOCK_BYTES=8192 is "header 0 means"; encode defaults
    57344/253952 hardcoded twice (:641, :755) and in examples, not exported. S
B10. Class Decoder also encodes (decision: alias). S
B11. Docstrings are one-liners (decode_device stride/err, encode_device raw ints,
    decode codec=None, thread safety). numpy-style + api.md. M
B12. wait() errors: with several calls, CorruptChunk.indices of which call; Unsupported
    and LimitError carry no codes. S
B13. _coerce_geom no range check (ctypes wraps negatives) (:169-176). S
B14. ~200 lines dead vendored code in _backend_drv.py (FATBIN/BSLZ4_CUDA_FATBIN,
    _Module/_Kernel/build_module/_ARG, copy_rows, device_bytes, _CUDA_MEMCPY2D,
    l2_bytes, max_grid_x, memory_bytes, wait_default, free_pool); docstring talks of
    bslz4 fatbin/_backend.py/_gpu.py; _cuEventSynchronize bound, unused. S
B15. Examples put the repo root first on sys.path (shadows the installed wheel). S
B16. bench_simple: docstring claims CPU/GPU byte-exact cross-check (it is GPU->GPU);
    CPU times include HDF5 file I/O, GPU times device-resident. S
B17. hdf5_roundtrip accepts ndim>=3 but writes chunk (i,0,0). S
B18. Unverified: decode() error after cuMemcpyHtoDAsync queued drops pinned h_slab. ?

## C. Tests, bench, tools, data

C1. run_gpu_corrupt in pytest EXTRA without --require-zero: always exit 0
    (run_gpu_corrupt.py:1040-1049); replay() always returns 0; the 7 committed
    reproducers tests/data/corrupt_faults/ are replayed by nothing. S
C2. tests/run_async_queue.py (T25 review cases) is run by nothing. S
C3. sbz test passes on exit code only; 6 scripts print no compared count
    (run_kernel_id, run_frame_bounds, run_chain_stage01/stage2/frames,
    run_unshuffle_slow); missing-data skips print "ok ... skipped" then PASS
    (run_bshuf_chain:50, run_bslz4_chain:54,502, run_bslz4_device:144);
    run_compat drops entries with unparseable JSON, no compared>0 check (:438-443),
    reference_check "no bshuf lib (skipped)" = ok (:343). S-M
C4. Suite list copied 3x: sbz.sh cmd_test, tests/slurm/multi_gpu.sbatch:160-164,
    tests/run_suite_kernel_dir.sh:30-41 (10-script subset, drifted). S
C5. Outside ESRF the README path fails: libpac.so mandatory for run_zstd_encode /
    run_lz4_encode (pac_ref._load_pac SystemExit), pac-zstd not documented; env.sh
    always exports SLABITZ_EXAMPLES -> REQUIRE_DATA=1 -> data scripts fail;
    SLABITZ_SYNTH never set/documented; real data sources not documented
    (thaumatin Zenodo 2412270, bslz4_to_sparse examples); patchelf missing from
    "Without pixi" prerequisites; no test command outside ESRF (bash tools/sbz.sh);
    sbz lint needs 2.7. M
C6. Duplicated helpers: ctypes load() of sbz_dctx_* in 19 files, read_buf 16,
    Span/FrameSpan 15, make_dctx 7; cuInit/cuMemAlloc by hand in 15; four
    SLABITZ_EXAMPLES defaults, three PAC_LIB defaults. -> tests/sbzlib.py, paths.py. M
C7. Orphans (delete or archive): bench/{run_all,gen,baselines,execute_bench,
    exec_scaling,nvcomp_scaling,nvcomp_decode,nvcomp_decode_report,t24_part1,
    t04_seqstats,t20_dep_stats,t20_tables,p4_overlap,p4_trace_lz4}.py,
    bench/{t24_part1,t24_exec_probe,t20_runs}.sbatch, bench/t04a_variants/*.patch,
    tools/{nvcomp_baseline,survey_targets,build_cuda}.py, tools/synth/gpu_time.py,
    tests/repro/*, tests/smoke_initfsetable.py (retired). Keep t04_runs/t04_tables
    until T05. run_parse_blocks.py retired but imported -> rename to helper.
    tools/build_cuda_fatbin.py "DO NOT SHIP" yet build_kubins imports its Nvrtc. S
C8. data/: 52 crunch files (4.4 MB chunks + 16.3 MB expected.bin) read only by
    check_bshuf.py (top level), dump_parse, t20_dep_stats. Run check_bshuf in sbz
    test, or move to tests/data/crunch with SHA-256. Top-level check_bshuf.py. S
C9. Hardcoded ESRF paths: tools/py27.def:15, t24 sbatch, gate.sbatch/multi_gpu
    partitions and ../../results, tools/dev_root.sh. Move ESRF infra (dev_root.sh,
    AGENT_START.md.in, data_inventory.py, py27.def, *.sbatch, tests/slurm) under
    tools/esrf/ (+ bench/slurm) with a README. S
C10. Links in code to moved docs: docs/dev/T-1_agent_root.md (sbz.sh, dev_root.sh),
    T03_bench_gate.md (gate.py/.sbatch), T04*, reports/T22_targets.md, reports/T24.md
    (sbz_chain.c), docs/dev/T25 (run_async_queue.py:4). S
C11. Stale text: sbz.sh help "(added by tasks T02, T03)", optional() "tasks added
    later"; pixi.toml "planned tasks (T02 pytest, T18 lz4)"; pixi.toml header says
    .pixi inside checkout vs README separate workspace; .gitignore "bench/run_all.py";
    bench/__init__.py docstring. S

## D. Docs (by hand)

D1. README/index: no `pip install slabitz` (0.0.1 on PyPI, x86_64 + ppc64le wheels);
    no requirements line (driver version, Linux x86_64/ppc64le); "MVP demos".
D2. README security bullet stale (says block contents trusted, T11b) vs index.md.
D3. README GPU list omits V100 sm_70; C API list misses sbz_ctx_device (+T27 C1 ones).
D4. README layout: data/compat is tests/data/compat; crunch set unmentioned.
D5. CHANGELOG: only T26 under 0.0.2; missing T11b (call-wide CORRUPT), T24 (speed),
    T25 (several calls in flight, RETRY, inputs live until wait), T29 (Python 2.7);
    no 0.0.1 entry.
D6. docs/history.md titled "gpuzstd history", intro dated 11-18..11-21; it is in the
    public site nav as "Development History" (agent-process log). Decide.
D7. README and index.md duplicate Authors/License; "Bug reports may be looked at.";
    Neon/Hydrogen/Antigravity, DeepSeek V4 vs V4.1 wording. Maintainer's call.
D8. No human developer guide (CONTRIBUTING.md): AGENTS.md is the de facto one and is
    agent/ESRF-oriented. No C usage example (examples/ is Python only). No env-var
    table. No "reading an HDF5 file with slabitz" page beyond the example.
D9. Task IDs (T11b, T26...) in user-facing text (README, CHANGELOG, __init__ comments).
D10. Stale remote branches: origin/plan-cleanup, origin/t29-py2-compat (merged),
    t20-proto-a/b (old). User's push.

## Maintainer decisions (2026-12-16)

- B5: yes, a public device-array and stream surface, with the interop with the CUDA
  ecosystem documented as `bslz4_to_sparse` does it (`docs/real/ex14_gpu_libraries.md`
  there: cupy, torch, jax, numba, pycuda; whose memory, when the data is complete).
- B10: the class becomes `slabitz.Codec`; `Decoder` stays as an alias.
- A5: hide the internal symbols. The public API is decided as a list: encode and
  decode for bitshuffle-LZ4, bitshuffle-zstd and bitshuffle with no compression (a new
  codec, filter 32008 compression 0).
- C8: keep the crunch set. crunch (TITAN Black, sm_35, driver 340) stays the low-end
  support case; the set moves under `tests/` and runs in `sbz test` everywhere.
- D6: `docs/history.md` stays in the repository, out of the site navigation and the
  README.
- D7: authors: Claude driving DeepSeek (decoder, host library, tests); the encoder
  by Gemini in Antigravity, "Neon" orchestrating and supervising "Hydrogen" (the
  maintainer's recollection; the encoder commits are unsigned).
- New: centre + zigzag (from neoshuf `neoshuf_*_block_zz`) as an option of every
  codec, before the release (T34): an API option with one centre per call; no file
  format yet.
