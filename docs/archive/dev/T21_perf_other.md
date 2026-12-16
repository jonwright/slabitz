# T21: Other decoder performance items

Status: wontfix (2026-12-13) for items 1, 2, 3 and 7; items 4-6 merged as `T21d`/`T21e`/`T21f`. Reason in `docs/history.md`
Executor: Claude
Depends on: T03 (gate); best after T20
Branch: one per item, `t21a-...`, `t21b-...`

## Goal

Work through the remaining decoder costs one at a time. Each item is its own
PR, with a gate `--compare` table. An item that does not pay is recorded in
`docs/history.md` and dropped, and nothing of it is kept.

## Items (in the order to try)

1. **Small kernels.** About 13 small zstd kernels cost about 15 us per
   frame together (synced numbers, so an overestimate). Batch their
   launches, or make them read their counts on the device (DS's indirect
   design), so the launch grid is one worst-case launch.
   Target: at least 30% less total device time across them at 16 frames.
2. **DecompressSequences** runs one thread per compressed block. Measure
   the multi-stream variant (DecompressSequencesMultiStream, already
   present) against block counts, and pick the variant per call.
   Target: the gate's sequences kernel time at least 20% lower on CeO2.
3. **Unshuffle for zstd** (34 / 63 us per frame silicon / CeO2). Check it
   against the LZ4 fused-path unshuffle throughput, and close the gap if
   the zstd path uses the slower variant.
4. **Literals on CeO2** (**done / merged `11c7966`, see `docs/archive/dev/reports/T21d.md`**).
   1,024-dword LDS + single 64-bit shift-register Huffman decoder gave -13%
   Literals on `sm_61`, neutral on L40S.
5. **Upload/decode overlap helper** (**done / merged `32bc476`, see `docs/archive/dev/reports/T21e.md`**).
   `bench/stream_pipeline.py` reaches 0.64–1.08x of `max(upload, device)` on
   L40S (`0` allocs after warmup).
6. **Stock LZ4 with host input beyond 16 frames** (**done / merged `1e1cd31`, see `docs/archive/dev/reports/T21f.md`**).
   Eliminated redundant second host block walk in `src/sbz_chain.c`; 64-frame
   per-frame wall now `<=` 16-frame wall.
7. **CUDA graphs** (lowest priority).
   - **Expected gain:** phase 3 measured the fixed cost per call as device
     time, not launches, so graphs would save at most about 0.2 ms per
     zstd call.
   - **Preconditions:**
     - no mid-call readback in exact mode (indirect-dispatch pattern);
     - stable buffer addresses;
     - graph calls optional, through dlopen (driver 410+);
     - plain launches on driver 340.
   - **Capture:** use stream capture around the existing launch code.

## Acceptance (per item)

1. The report `docs/dev/reports/T21<letter>.md` has a gate `--compare`
   table before and after.
2. The item's target is met with no other cell regressing beyond the gate
   thresholds. If the target is missed, the item is not merged; history
   records why.
3. `sbz test`, `sbz test-kernels` and the T06/T07 subsets pass.
   The kernel sets are rebuilt if kernels changed.

## Reviewer checks

Rerun the gate compare on an idle GPU. Check that the "after" numbers come
from the merged commit, not from an intermediate one.
