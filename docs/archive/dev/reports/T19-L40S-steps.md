# T19 L40S results: effect of each optimisation step

Machine: NVIDIA L40S (sm_89) on gpid11-nice02, GPU 0% busy (idle notebooks hold 5 GB of memory).
Each commit built in its own worktree (`sbz build && sbz build-fatbins`). 3 interleaved rounds
(s0 s1 s2 s3, repeated); round-to-round spread <= 1.5%, so differences above ~3% are real.
16 frames per call. GB/s = raw input bytes / time (silicon 143.1 MB, ceo2 286.2 MB).

| label | commit | SBZ_KERNELS_ID | change |
|---|---|---|---|
| s0 | c2ee867 | 056c2531099cee21 | previous report (baseline) |
| s1 | 9bf77f4 | c99eb38ae6adabb2 | step 1: 1-warp-per-sub-block ZstdEncodeBlocks, warp Huffman, PacParse 128B match/probe |
| s2 | 12f6d3c | b10fbf2ae763a06a | step 2: vectorised BitShuffleEncode, 128B PacParse scan, 32-bit FSE normalize |
| s3 | 8b868bc | ffecdf30f9c7666d | step 3: SbzEncSeq packed to 8 bytes |

## End-to-end --bench (median of 3 rounds, ms; GB/s in brackets)

| bench | s0 | s1 | s2 | s3 |
|---|---|---|---|---|
| T19 ZSTD 248k silicon_u16 | 3.01 (47.5) | **2.32 (61.7)** | 2.95 (48.5) | 2.92 (49.0) |
| T19 ZSTD 248k ceo2_u32    | 10.45 (27.4) | **4.85 (59.0)** | 6.13 (46.7) | 6.02 (47.5) |
| T18 LZ4 56k silicon_u16   | 1.54 (92.9) | **1.30 (110.1)** | 1.83 (78.2) | 1.83 (78.2) |
| T18 LZ4 56k ceo2_u32      | 3.02 (94.8) | **2.93 (97.7)** | 3.87 (73.9) | 3.83 (74.7) |
| T17 t+p silicon lz4_56k   | 1.46 | **1.21** | 1.75 | 1.76 |
| T17 t+p silicon zstd_248k | 1.68 | **1.32** | 1.97 | 1.96 |
| T17 t+p ceo2 lz4_56k      | 2.22 | **2.12** | 3.05 | 3.04 |
| T17 t+p ceo2 zstd_248k    | 2.83 | **2.54** | 3.76 | 3.61 |

pac CPU reference (unchanged across steps): pac_1T ZSTD 5.5 / 2.8 GB/s, LZ4 7.7-8.0 / 5.9 GB/s.

## Stage profile, SLABITZ_PROFILE=1 (us per call; mean of 2 calls incl. warm-up; each op synced)

| stage | case | s0 | s1 | s2 | s3 |
|---|---|---|---|---|---|
| BitShuffleEncode | silicon zstd | 481 | 488 | 606 | 611 |
|                  | ceo2 zstd    | 1139 | 1154 | 1283 | 1277 |
|                  | silicon lz4  | 425 | 428 | 580 | 578 |
|                  | ceo2 lz4     | 994 | 995 | 1214 | 1214 |
| PacParse         | silicon zstd | 1182 | **835** | 1350 | 1343 |
|                  | ceo2 zstd    | 1671 | **1310** | 2460 | 2363 |
|                  | silicon lz4  | 1020 | **772** | 1164 | 1166 |
|                  | ceo2 lz4     | 1209 | **1099** | 1804 | 1797 |
| ZstdEncodeBlocks | silicon      | 1313 | 957 | 950 | 930 |
|                  | ceo2         | 7378 | 2047 | 2017 | 2009 |
| Lz4EncodeBlocks  | silicon      | 60 | 59 | 59 | 60 |
|                  | ceo2         | 584 | 579 | 580 | 547 |
| ChunkCompact     | ceo2 zstd    | 234 | 338 | 334 | 333 |
|                  | ceo2 lz4     | 209 | 221 | 221 | 222 |

## Effect of each step on the L40S

1. **Step 1 (9bf77f4): large win everywhere.** ZstdEncodeBlocks 3.6x faster on ceo2 (7378 -> 2047 us),
   1.37x on silicon. PacParse also 9-30% faster (128B match/probe). End to end: ZSTD ceo2 2.15x,
   silicon 1.30x; LZ4 +18% silicon, +3% ceo2. Only cost: ChunkCompact on ceo2 zstd 234 -> 338 us.
2. **Step 2 (12f6d3c): a regression on the L40S, opposite to sm_61.**
   - BitShuffleEncode (vectorised, 128-thread blocks, 16 KB tile): 11-36% slower in every case.
   - PacParse (128B match-start scan): 40-88% slower than step 1 (ceo2 zstd 1310 -> 2460 us,
     silicon lz4 772 -> 1164 us), and slower than the s0 baseline as well.
   - 32-bit FSE normalize: no measurable effect (ZstdEncodeBlocks 2047 -> 2017 us).
   - End to end vs step 1: ZSTD silicon +27%, ceo2 +26% time; LZ4 silicon +41%, ceo2 +32% time.
     LZ4 ends up below the s0 baseline.
3. **Step 3 (8b868bc): small win.** ceo2 zstd -2% end to end (PacParse 2460 -> 2363 us),
   Lz4EncodeBlocks ceo2 -6%, other cases unchanged within noise.

**Fastest on this card is step 1 alone:** ZSTD 61.7 / 59.0 GB/s, LZ4 110 / 98 GB/s
(silicon / ceo2). Reverting or making step 2's BitShuffleEncode and PacParse-scan changes
arch-specific (keeping them on sm_61 only), with step 3 on top, should be expected to land at or
slightly better than step 1. Not measured: step 3 without step 2.

## Correctness of 8b868bc (current head)

- tests/run_zstd_encode.py: PASS; matrix 35,271,603 vs pac 35,548,484 B (-0.78%), same as sm_61.
  Its check_rfc / zstd-1.5.2 / Go checks do not exist on this machine (PAC_ROOT absent) and were
  not run, although the script's PASS line names them.
- Old libzstd 18d02cbf, v1.4.7, v1.6.0: byte-exact round trip (u16/u32 x 8k/248k blocks).
- sbz test: all passed. sbz test-kernels: 30 PASS, 0 FAIL, 2 RETIRED.
- sbz build-sm35 + build-fatbins: OK. sbz gate --compare: PASS (with --force-busy, see above).
- compute-sanitizer: not installed here, not run.

## Step 4: 898f177 measured, then BitShuffleEncode reworked (SBZ_KERNELS_ID 250edd9490db0628)

Same machine and method (3 interleaved rounds, spread <= 1.7%). s1 = 9bf77f4, s3 = 8b868bc,
s4 = 898f177 (ballot BitShuffleEncode, 128B PacParse scan reverted), s6 = this rework.

| bench (ms) | s1 | s3 | s4 | s6 |
|---|---|---|---|---|
| T19 ZSTD silicon_u16 | 2.32 | 2.93 | 5.22 | **2.20** |
| T19 ZSTD ceo2_u32    | 4.84 | 6.02 | 13.97 | **4.68** |
| T18 LZ4 silicon_u16  | 1.29 | 1.82 | 3.87 | **1.25** |
| T18 LZ4 ceo2_u32     | 2.93 | 3.84 | 11.94 | **2.81** |
| T17 t+p silicon lz4_56k / zstd_248k | 1.22 / 1.33 | 1.76 / 1.95 | 3.81 / 4.26 | **1.18 / 1.23** |
| T17 t+p ceo2 lz4_56k / zstd_248k    | 2.13 / 2.54 | 3.05 / 3.63 | 11.17 / 11.67 | **2.00 / 2.31** |

| BitShuffleEncode (us/call) | s1 | s3 | s4 | s6 |
|---|---|---|---|---|
| silicon zstd | 486 | 616 | 3442 | **425** |
| silicon lz4  | 428 | 576 | 3045 | **399** |
| ceo2 zstd    | 1164 | 1273 | 10333 | **1008** |
| ceo2 lz4     | 999 | 1219 | 10083 | **891** |

- 898f177's PacParse revert works (back to step-1 speed). Its ballot BitShuffleEncode was 7-9x
  slower on sm_89: one ballot per bit plane, results stored by lane 0 only.
- Rework (one code path for all cards): aligned blocks with elemSize <= 4 go through 4 KB per-warp
  tiles: coalesced 32-bit loads into groupshared (XOR swizzle), each lane packs one 32-word row
  (1 u32, 2 u16 or 4 u8 groups) and transposes it in registers (bu_transpose32), every lane
  stores its plane words with coalesced 32-bit stores. The rest (end of block after the last
  tile, unaligned blocks or plane sizes, u64) uses step 1's thread-per-group bse_transpose_group.
- Two traps found on the way:
  1. slangc wraps loops in a function that uses wave intrinsics in active-mask tracking and
     drops `[unroll]`, so a[32] went to local memory (128 B stack frame on sm_89). The tile code
     is therefore in a helper (bse_tiles) without wave ops, using block barriers.
  2. A warp-per-group ballot fallback made the last block of each frame (plane size not a
     multiple of 4, e.g. silicon 3357 B) the critical path: about 500 us of the 917 us kernel.
- ptxas: 128 registers, 0 spills, 32.8 KB smem on both sm_89 and sm_61. slangc also compiles
  it for SPIR-V and Metal. Not measured on sm_61 here (measured in [T19.md](T19.md) section 11).
- Correctness: run_encode_stages (full), run_zstd_encode (matrix 35,271,603 B, unchanged),
  run_lz4_encode, run_kernel_id, old libzstd round trips (12 OK), sbz test, sbz test-kernels
  (30 PASS, 0 FAIL, 2 RETIRED), build-sm35 + build-fatbins: all pass. sbz gate --compare:
  pass (--force-busy: an idle notebook holds 1.7 GB, GPU at 0%).
