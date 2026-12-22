#!/usr/bin/env python3
"""Transform Microsoft DirectStorage HLSL headers so Slang accepts them.

Two mechanical fixes are needed (everything else is plain HLSL Slang already
accepts):

  1. C `typedef struct X { ... } X;` is not folded by Slang (the struct tag and
     the typedef name collide). Rewrite to `struct X { ... };` -- Slang lets you
     use `X` directly as the type name.

  2. `zstdgpu_lds.h` uses `#pragma dxc push/pop`, which Slang does not have;
     drop those lines.

  3. HLSL masks shift counts to the operand width (x >> 32 == x >> 0); C++/CUDA
     does not (UB; on NVIDIA `~0u >> 32` == 0). Slang emits shifts verbatim, so
     DS code relying on HLSL semantics silently breaks on CUDA. Patch the known
     sites to mask the count explicitly (identical result under HLSL).
     See docs/history.md (DecompressHuffmanWeights divergence).

Usage:
    transform_ds_for_slang.py [--in DIR] [--out DIR]

The script copies the DirectStorage shader headers from --in (the zstdgpu/
directory) to --out (a scratch dir), then applies the transforms in place.
By default it transforms the live tree if --in is omitted (write to --out).

Run before feeding the tree to slangc with -I<--out> and -D__hlsl_dx_compiler
(or, better, #include tools/slang_compat.h first).
"""
from __future__ import print_function, division

import argparse, io, os, re, shutil, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
from py23 import makedirs  # noqa: E402

DS_VENDORED = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "third_party", "directstorage_zstdgpu")

# Headers needed to build a kernel entry (everything zstdgpu_shaders.h includes).
DS_HEADERS = [
    "zstdgpu_assert.h",
    "zstdgpu_shared_structs.h",
    "zstdgpu_structs.h",
    "zstdgpu_shaders.h",
    "zstdgpu_lds.h",
    "zstdgpu_lds_hlsl.h",
    "zstdgpu_lds_decl_base.h",
    "zstdgpu_lds_decl_size.h",
    "zstdgpu_lds_decl_undef.h",
    "srt_headers/zstdgpu_srt_structs.h",
]


def transform_struct_typedefs(text):
    names = re.findall(r"typedef\s+struct\s+(\w+)", text)
    text = re.sub(r"typedef\s+struct\s+(\w+)", r"struct \1", text, flags=re.M)
    for n in set(names):
        text = re.sub(r"\}\s*" + re.escape(n) + r"\s*;", "};", text)
    return text


# DS `ZSTDGPU_*_TYPED_BUFFER(ShaderType, StorageType)` declares a typed buffer whose element type
# is the StorageType on D3D12 (true byte/halfword loads+stores, no read-modify-write). Remapping it
# to `RWStructuredBuffer<ShaderType>` (uint32) and doing masked RMW stores races when several lanes
# write consecutive bytes of the same 32-bit word. Fix: give byte/halfword buffers their real element
# type so `buf[i]` is a true byte/halfword store. FseProbs is `(int32_t,int16_t)` but is int32-element
# indexed on GPU (validated), so it must stay int32. These exact instantiations are all that exist.
TYPED_BUFFER_TYPE_PATCHES = [
    ("ZSTDGPU_RW_TYPED_BUFFER(uint32_t, uint8_t)", "RWStructuredBuffer<uint8_t>"),
    ("ZSTDGPU_RO_TYPED_BUFFER(uint32_t, uint8_t)", "StructuredBuffer<uint8_t>"),
    ("ZSTDGPU_RW_TYPED_BUFFER(uint32_t, uint16_t)", "RWStructuredBuffer<uint16_t>"),
    ("ZSTDGPU_RO_TYPED_BUFFER(uint32_t, uint16_t)", "StructuredBuffer<uint16_t>"),
    # FseProbs: storage types says int16 but the DS indexes it as int32 elements (validated).
    ("ZSTDGPU_RW_TYPED_BUFFER(int32_t, int16_t)", "RWStructuredBuffer<int32_t>"),
    ("ZSTDGPU_RO_TYPED_BUFFER(int32_t, int16_t)", "StructuredBuffer<int32_t>"),
]


def patch_typed_buffer_types(text):
    for old, new in TYPED_BUFFER_TYPE_PATCHES:
        text = text.replace(old, new)
    return text


# (exact source text, replacement) -- each must match exactly once or we fail loudly.
HLSL_SHIFT_PATCHES = [
    # Backward_BitBuffer_V0_InitWithSegment: bitcnt == 0 when the segment end is dword-aligned;
    # HLSL gives ~0u, CUDA gave 0 -> garbled start of every backward stream.
    ("uint32_t bitmsk = ~0u >> (32u - bitcnt);",
     "uint32_t bitmsk = ~0u >> ((32u - bitcnt) & 31u);"),
]


def patch_hlsl_shift_semantics(text):
    for old, new in HLSL_SHIFT_PATCHES:
        n = text.count(old)
        if n != 1:
            raise SystemExit("HLSL shift patch: expected 1 match of %r, found %d" % (old, n))
        text = text.replace(old, new)
    return text


# Slang->CUDA lowering bug: a `ZSTDGPU_FOR_WORK_ITEMS` loop whose trip count is not a multiple of
# the thread count makes lanes leave the loop on different iterations. Slang then emits different
# sequences of `__ballot_sync`/`__syncthreads` for the lanes that stay vs. the lanes that break,
# so the warp barrier never matches and the warp deadlocks (see docs/history.md, literals kernel hang, and
# tests/repro/wave_loop_divergence.slang). Fix: give every lane the same trip count and guard the
# body with `if (<id> < <count>)`. On HLSL this is identical when <count> is wave-uniform (it is
# for every DS use; the PreInit counts come from tableId/LDS, plus thisGroupLiteralRemain per group).
#   NOTE for wave-op bodies: the `if` guard keeps lanes converged at the loop level so the wave
#   intrinsics never see a mismatched barrier; the reduction over the *active* lanes is still the
#   DS semantics because the guard is uniform within the last iteration that has any active lane.
FOR_WORK_ITEMS_PATCH = (
    "#   define ZSTDGPU_FOR_WORK_ITEMS(workItemId, workItemCount, groupThreadId, groupThreadCount)   \\\n"
    "        for (ZSTDGPU_WARN_DISABLE_DXC(-Wfor-redefinition, uint32_t workItemId = groupThreadId); workItemId < workItemCount; workItemId += groupThreadCount)",
    "#   define ZSTDGPU_FOR_WORK_ITEMS(workItemId, workItemCount, groupThreadId, groupThreadCount)   \\\n"
    "        for (uint32_t workItemId = groupThreadId, workItemId##force = ((uint32_t)(workItemCount) + (uint32_t)(groupThreadCount) - 1u) / (uint32_t)(groupThreadCount) * (uint32_t)(groupThreadCount); workItemId < workItemId##force; workItemId += groupThreadCount) \\\n"
    "            if (workItemId < (workItemCount))",
)


def patch_for_work_items(text):
    old, new = FOR_WORK_ITEMS_PATCH
    n = text.count(old)
    if n != 1:
        raise SystemExit("FOR_WORK_ITEMS patch: expected 1 match of the macro, found %d" % n)
    return text.replace(old, new)


MATCH_COPY_OLD = """static void zstdgpu_MatchCopy(RWStructuredBuffer<uint8_t> dstData,
                              ZSTDGPU_PARAM_INOUT(uint32_t) dstOfs,
                              zstdgpu_Sequence seq,
                              uint32_t dstEnd  //< NOTE(pamartis): this one is passed for safety clamp, could be ignored
                              )
{
    const uint32_t laneCount = WaveGetLaneCount();
    const uint32_t laneId = WaveGetLaneIndex();

    // When either path could handle the match copy, prefer this one since there is no modulo.
    ZSTDGPU_BRANCH if (seq.offs >= zstdgpu_MinU32(laneCount, seq.mlen))
    {
        uint32_t dstI = dstOfs + laneId;
        dstOfs += seq.mlen;
        dstEnd = zstdgpu_MinU32(dstEnd, dstOfs); //< NOTE(pamartis): could skip min

        ZSTDGPU_LOOP for (; dstI < dstEnd; dstI += laneCount)
        {
            zstdgpu_TypedStoreU8(dstData, dstI, dstData[dstI - seq.offs]);
        }
    }
    else // 'seq.offs < seq.mlen && seq.offs < laneCount':
    {
        uint32_t srcSym = 0;
        ZSTDGPU_BRANCH if (laneId < seq.offs)
        {
            srcSym = dstData[dstOfs + laneId - seq.offs];
        }

        const uint32_t copyLen = zstdgpu_MinU32(dstEnd - dstOfs, seq.mlen); //< NOTE(pamartis): could skip min

        // NOTE(jweinste): It is undefined what is returned upon reading from an inactive lane via WaveReadLaneAt()
        // (most current drivers seem to yield 0 for this case).
        // Hence, we must place the loop exit/break carefully.
        //
        // Consider this example:
        //      "ABC", offs=3, mlen=9 // initial data
        //      "ABCABCABCABC"        // expected output
        //
        //      Say WaveSize = 4:
        //          Store 0: stores ABCA = swizzle(ABC, {0,1,2,0}).
        //          Store 1: stores BCAB = swizzle(ABC, {1,2,0,1}).
        //          Store 2: only lane 0 can be active for the store, but the element it wants (C) is in lane 2.
        for (uint32_t copyId = laneId; /* mid-break in the loop */; copyId += laneCount)
        {
            //< NOTE(pamartis): We could replace 'mod' operation by Lemire'19 approach and precomputing up to 128 constants..
            const uint32_t swizzled = WaveReadLaneAt(srcSym, copyId % seq.offs);
            // Deactivate lanes only after doing WaveReadLaneAt.
            if (copyId >= copyLen)
            {
                break;
            }
            zstdgpu_TypedStoreU8(dstData, dstOfs + copyId, swizzled);
        }
        dstOfs += copyLen;
    }
}"""

MATCH_COPY_NEW = """static void zstdgpu_MatchCopy(RWStructuredBuffer<uint8_t> dstData,
                              RWStructuredBuffer<uint32_t> dstData32,
                              RWStructuredBuffer<uint4> dstData16,
                              ZSTDGPU_PARAM_INOUT(uint32_t) dstOfs,
                              zstdgpu_Sequence seq,
                              uint32_t dstEnd  //< NOTE(pamartis): this one is passed for safety clamp, could be ignored
                              )
{
    const uint32_t laneCount = WaveGetLaneCount();
    const uint32_t laneId = WaveGetLaneIndex();
    const uint32_t copyLen = zstdgpu_MinU32(dstEnd - zstdgpu_MinU32(dstOfs, dstEnd), seq.mlen);
    const bool isOff1 = (seq.offs == 1u) & (copyLen > 0u) & (dstOfs >= 1u);

    // Generic vectorized fill for offset-1 runs (e.g. empty bit-planes in bitshuffle):
    // broadcast the single byte read from L1 (no wave intrinsic), then 16-byte aligned uint4 stores.
    ZSTDGPU_BRANCH if (isOff1)
    {
        const uint32_t sym = dstData[dstOfs - 1u];
        ZSTDGPU_BRANCH if (copyLen >= 32u)
        {
            const uint32_t w = (sym & 0xFFu) * 0x01010101u;
            const uint4 v4 = uint4(w, w, w, w);
            const uint32_t head16 = (16u - (dstOfs & 15u)) & 15u;
            const uint32_t nVecs = (copyLen - head16) >> 4u;
            const uint32_t vecBase = (dstOfs + head16) >> 4u;
            const uint32_t tailStart = head16 + (nVecs << 4u);
            const uint32_t tail16 = copyLen - tailStart;
            if (laneId < head16)
            {
                zstdgpu_TypedStoreU8(dstData, dstOfs + laneId, sym);
            }
            ZSTDGPU_LOOP for (uint32_t v = laneId; v < nVecs; v += laneCount)
            {
                dstData16[vecBase + v] = v4;
            }
            if (laneId < tail16)
            {
                zstdgpu_TypedStoreU8(dstData, dstOfs + tailStart + laneId, sym);
            }
        }
        else
        {
            if (laneId < copyLen)
            {
                zstdgpu_TypedStoreU8(dstData, dstOfs + laneId, sym);
            }
        }
        dstOfs += copyLen;
    }
    // When either path could handle the match copy, prefer this one since there is no modulo.
    else ZSTDGPU_BRANCH if (seq.offs >= zstdgpu_MinU32(laneCount, seq.mlen))
    {
        // Generic vectorized aligned match copy (e.g. plane-to-plane repeats where
        // offset P is a multiple of 16 or 4). When copyLen > seq.offs, chunk by
        // seq.offs so every read stays strictly inside [srcOfs, dstOfs) and
        // every write stays in [curDst, curDst + chunk), with no RAW hazard.
        const bool canVec = (dstOfs >= seq.offs);
        ZSTDGPU_BRANCH if (canVec && copyLen >= 64u && seq.offs >= 64u && (seq.offs & 15u) == 0u)
        {
            const uint32_t srcOfs = dstOfs - seq.offs;
            const uint32_t head16 = (16u - (dstOfs & 15u)) & 15u;
            const uint32_t srcVecBase = (srcOfs + head16) >> 4u;
            uint32_t curDst = dstOfs;
            uint32_t rem = copyLen;
            ZSTDGPU_LOOP while (rem > 0u)
            {
                const uint32_t chunk = zstdgpu_MinU32(rem, seq.offs);
                ZSTDGPU_BRANCH if (chunk >= head16 + 16u)
                {
                    const uint32_t nVecs = (chunk - head16) >> 4u;
                    const uint32_t dstVecBase = (curDst + head16) >> 4u;
                    const uint32_t tailStart = head16 + (nVecs << 4u);
                    const uint32_t tail16 = chunk - tailStart;
                    if (laneId < head16)
                    {
                        zstdgpu_TypedStoreU8(dstData, curDst + laneId, dstData[srcOfs + laneId]);
                    }
                    ZSTDGPU_LOOP for (uint32_t v = laneId; v < nVecs; v += laneCount)
                    {
                        dstData16[dstVecBase + v] = dstData16[srcVecBase + v];
                    }
                    if (laneId < tail16)
                    {
                        zstdgpu_TypedStoreU8(dstData, curDst + tailStart + laneId, dstData[srcOfs + tailStart + laneId]);
                    }
                }
                else
                {
                    ZSTDGPU_LOOP for (uint32_t i = laneId; i < chunk; i += laneCount)
                    {
                        zstdgpu_TypedStoreU8(dstData, curDst + i, dstData[srcOfs + i]);
                    }
                }
                curDst += chunk;
                rem -= chunk;
            }
            dstOfs += seq.mlen;
        }
        else ZSTDGPU_BRANCH if (canVec && copyLen >= 32u && seq.offs >= 32u && (seq.offs & 3u) == 0u)
        {
            const uint32_t srcOfs = dstOfs - seq.offs;
            const uint32_t head4 = (4u - (dstOfs & 3u)) & 3u;
            const uint32_t srcWordBase = (srcOfs + head4) >> 2u;
            uint32_t curDst = dstOfs;
            uint32_t rem = copyLen;
            ZSTDGPU_LOOP while (rem > 0u)
            {
                const uint32_t chunk = zstdgpu_MinU32(rem, seq.offs);
                ZSTDGPU_BRANCH if (chunk >= head4 + 4u)
                {
                    const uint32_t nWords = (chunk - head4) >> 2u;
                    const uint32_t dstWordBase = (curDst + head4) >> 2u;
                    const uint32_t tailStart = head4 + (nWords << 2u);
                    const uint32_t tail4 = chunk - tailStart;
                    if (laneId < head4)
                    {
                        zstdgpu_TypedStoreU8(dstData, curDst + laneId, dstData[srcOfs + laneId]);
                    }
                    ZSTDGPU_LOOP for (uint32_t w = laneId; w < nWords; w += laneCount)
                    {
                        dstData32[dstWordBase + w] = dstData32[srcWordBase + w];
                    }
                    if (laneId < tail4)
                    {
                        zstdgpu_TypedStoreU8(dstData, curDst + tailStart + laneId, dstData[srcOfs + tailStart + laneId]);
                    }
                }
                else
                {
                    ZSTDGPU_LOOP for (uint32_t i = laneId; i < chunk; i += laneCount)
                    {
                        zstdgpu_TypedStoreU8(dstData, curDst + i, dstData[srcOfs + i]);
                    }
                }
                curDst += chunk;
                rem -= chunk;
            }
            dstOfs += seq.mlen;
        }
        else
        {
            uint32_t dstI = dstOfs + laneId;
            dstOfs += seq.mlen;
            dstEnd = zstdgpu_MinU32(dstEnd, dstOfs); //< NOTE(pamartis): could skip min

            ZSTDGPU_LOOP for (; dstI < dstEnd; dstI += laneCount)
            {
                zstdgpu_TypedStoreU8(dstData, dstI, dstData[dstI - seq.offs]);
            }
        }
    }
    else // '1 < seq.offs < seq.mlen && seq.offs < laneCount':
    {
        uint32_t srcSym = 0;
        ZSTDGPU_BRANCH if (laneId < seq.offs)
        {
            srcSym = dstData[dstOfs + laneId - seq.offs];
        }

        // Pad the loop to a uniform trip count so WaveReadLaneAt always runs
        // with the whole wave converged (avoids pre-Volta/CUDA mask deadlock).
        const uint32_t copyEnd = ((copyLen + laneCount - 1) / laneCount) * laneCount;
        for (uint32_t copyId = laneId; copyId < copyEnd; copyId += laneCount)
        {
            const uint32_t swizzled = WaveReadLaneAt(srcSym, copyId % seq.offs);
            if (copyId < copyLen)
            {
                zstdgpu_TypedStoreU8(dstData, dstOfs + copyId, swizzled);
            }
        }
        dstOfs += copyLen;
    }
}"""

MEMCPY_DST_SRC_OLD = """static void zstdgpu_MemCpy_DstSrc(RWStructuredBuffer<uint8_t> dstData,
                                  ZSTDGPU_PARAM_INOUT(uint32_t) dstOfs,
                                  StructuredBuffer<uint8_t> srcData,
                                  ZSTDGPU_PARAM_INOUT(uint32_t) srcOfs,
                                  uint32_t srcCnt,
                                  uint32_t dstEnd //< NOTE(pamartis): this one is passed for safety clamp, could be ignored
                                  )
{
    uint32_t dstI = dstOfs + WaveGetLaneIndex();
    uint32_t srcI = srcOfs + WaveGetLaneIndex();

    dstOfs += srcCnt;
    srcOfs += srcCnt;
    dstEnd = zstdgpu_MinU32(dstEnd, dstOfs);

    ZSTDGPU_LOOP for (; dstI < dstEnd; dstI += WaveGetLaneCount(), srcI += WaveGetLaneCount())
    {
        zstdgpu_TypedStoreU8(dstData, dstI, srcData[srcI]);
    }
}"""

MEMCPY_DST_SRC_NEW = """static void zstdgpu_MemCpy_DstSrc(RWStructuredBuffer<uint8_t> dstData,
                                  RWStructuredBuffer<uint32_t> dstData32,
                                  ZSTDGPU_PARAM_INOUT(uint32_t) dstOfs,
                                  StructuredBuffer<uint8_t> srcData,
                                  ZSTDGPU_PARAM_INOUT(uint32_t) srcOfs,
                                  uint32_t srcCnt,
                                  uint32_t dstEnd //< NOTE(pamartis): this one is passed for safety clamp, could be ignored
                                  )
{
    const uint32_t laneCount = WaveGetLaneCount();
    const uint32_t laneId = WaveGetLaneIndex();
    const uint32_t copyLen = zstdgpu_MinU32(dstEnd - zstdgpu_MinU32(dstOfs, dstEnd), srcCnt);

    ZSTDGPU_BRANCH if (copyLen >= 32u)
    {
        const uint32_t head4 = (4u - (dstOfs & 3u)) & 3u;
        const uint32_t nWords = (copyLen - head4) >> 2u;
        const uint32_t dstWordBase = (dstOfs + head4) >> 2u;
        const uint32_t srcAligned = srcOfs + head4;
        const uint32_t tailStart = head4 + (nWords << 2u);
        const uint32_t tail4 = copyLen - tailStart;
        if (laneId < head4)
        {
            zstdgpu_TypedStoreU8(dstData, dstOfs + laneId, srcData[srcOfs + laneId]);
        }
        ZSTDGPU_LOOP for (uint32_t w = laneId; w < nWords; w += laneCount)
        {
            const uint32_t s = srcAligned + (w << 2u);
            const uint32_t v = uint32_t(srcData[s])
                             | (uint32_t(srcData[s + 1u]) << 8u)
                             | (uint32_t(srcData[s + 2u]) << 16u)
                             | (uint32_t(srcData[s + 3u]) << 24u);
            dstData32[dstWordBase + w] = v;
        }
        if (laneId < tail4)
        {
            zstdgpu_TypedStoreU8(dstData, dstOfs + tailStart + laneId, srcData[srcOfs + tailStart + laneId]);
        }
    }
    else
    {
        if (laneId < copyLen)
        {
            zstdgpu_TypedStoreU8(dstData, dstOfs + laneId, srcData[srcOfs + laneId]);
        }
    }
    dstOfs += srcCnt;
    srcOfs += srcCnt;
}"""

# Exact-once patches to wire inoutUnCompressedFramesData32/16 through ExecuteSequences into MatchCopy & MemCpy_DstSrc.
EXEC_VEC_PATCHES = [
    (MATCH_COPY_OLD, MATCH_COPY_NEW),
    (MEMCPY_DST_SRC_OLD, MEMCPY_DST_SRC_NEW),
    ("static void zstdgpu_ExecuteSequence_FusedCopy(RWStructuredBuffer<uint8_t> dstData,\n"
     "                                              ZSTDGPU_PARAM_INOUT(uint32_t) dstOfs,",
     "static void zstdgpu_ExecuteSequence_FusedCopy(RWStructuredBuffer<uint8_t> dstData,\n"
     "                                              RWStructuredBuffer<uint32_t> dstData32,\n"
     "                                              RWStructuredBuffer<uint4> dstData16,\n"
     "                                              ZSTDGPU_PARAM_INOUT(uint32_t) dstOfs,"),
    ("    else\n"
     "    {\n"
     "        // Fall back to separate literal and match copies when the fused copy conditions are not met.\n"
     "        zstdgpu_MemCpy_DstSrc(dstData, dstOfs, litBuf, litOfs, seq.llen, dstEnd);\n"
     "        zstdgpu_MatchCopy(dstData, dstOfs, seq, dstEnd);\n"
     "    }",
     "    else ZSTDGPU_BRANCH if (seq.offs == 1u && total <= laneCount && dstOfs + total <= dstEnd && (seq.llen > 0u || dstOfs >= 1u))\n"
     "    {\n"
     "        ZSTDGPU_BRANCH if (laneId < total)\n"
     "        {\n"
     "            const uint32_t fillSym = (seq.llen > 0u) ? litBuf[litOfs + seq.llen - 1u] : dstData[dstOfs - 1u];\n"
     "            const uint32_t value = (laneId < seq.llen) ? litBuf[litOfs + laneId] : fillSym;\n"
     "            zstdgpu_TypedStoreU8(dstData, dstOfs + laneId, value);\n"
     "        }\n"
     "        dstOfs += total;\n"
     "        litOfs += seq.llen;\n"
     "    }\n"
     "    else\n"
     "    {\n"
     "        // Fall back to separate literal and match copies when the fused copy conditions are not met.\n"
     "        zstdgpu_MemCpy_DstSrc(dstData, dstData32, dstOfs, litBuf, litOfs, seq.llen, dstEnd);\n"
     "        zstdgpu_MatchCopy(dstData, dstData32, dstData16, dstOfs, seq, dstEnd);\n"
     "    }"),
    ("static void zstdgpu_ExecuteSequencePair_FusedCopy(RWStructuredBuffer<uint8_t> dstData,\n"
     "                                                  ZSTDGPU_PARAM_INOUT(uint32_t) dstOfs,",
     "static void zstdgpu_ExecuteSequencePair_FusedCopy(RWStructuredBuffer<uint8_t> dstData,\n"
     "                                                  RWStructuredBuffer<uint32_t> dstData32,\n"
     "                                                  RWStructuredBuffer<uint4> dstData16,\n"
     "                                                  ZSTDGPU_PARAM_INOUT(uint32_t) dstOfs,"),
    ("        zstdgpu_ExecuteSequence_FusedCopy(dstData, dstOfs, litBuf, litOfs, seq0, dstEnd);\n"
     "        zstdgpu_ExecuteSequence_FusedCopy(dstData, dstOfs, litBuf, litOfs, seq1, dstEnd);",
     "        zstdgpu_ExecuteSequence_FusedCopy(dstData, dstData32, dstData16, dstOfs, litBuf, litOfs, seq0, dstEnd);\n"
     "        zstdgpu_ExecuteSequence_FusedCopy(dstData, dstData32, dstData16, dstOfs, litBuf, litOfs, seq1, dstEnd);"),
    ("            zstdgpu_ExecuteSequencePair_FusedCopy(srt.inoutUnCompressedFramesData, dstOfs, litBuf, litOfs, seq, seq1, dstEnd);",
     "            zstdgpu_ExecuteSequencePair_FusedCopy(srt.inoutUnCompressedFramesData, srt.inoutUnCompressedFramesData32, srt.inoutUnCompressedFramesData16, dstOfs, litBuf, litOfs, seq, seq1, dstEnd);"),
    ("            zstdgpu_ExecuteSequence_FusedCopy(srt.inoutUnCompressedFramesData, dstOfs, litBuf, litOfs, seq, dstEnd);",
     "            zstdgpu_ExecuteSequence_FusedCopy(srt.inoutUnCompressedFramesData, srt.inoutUnCompressedFramesData32, srt.inoutUnCompressedFramesData16, dstOfs, litBuf, litOfs, seq, dstEnd);"),
    ("    zstdgpu_MemCpy_DstSrc(srt.inoutUnCompressedFramesData, dstOfs, litBuf, litOfs, litEnd - litOfs, dstEnd);",
     "    zstdgpu_MemCpy_DstSrc(srt.inoutUnCompressedFramesData, srt.inoutUnCompressedFramesData32, dstOfs, litBuf, litOfs, litEnd - litOfs, dstEnd);"),
    ("                zstdgpu_MatchCopy(srt.inoutUnCompressedFramesData, blockByteCur, seq, blockByteEnd);",
     "                zstdgpu_MatchCopy(srt.inoutUnCompressedFramesData, srt.inoutUnCompressedFramesData32, srt.inoutUnCompressedFramesData16, blockByteCur, seq, blockByteEnd);"),
    # Huffman table init + literals tuning: overlap GS_PreInit with GS_HuffmanTable (1614 -> 1292 dwords)
    # and pack bits into GS_CodeAndSymbol bits 16..23 so Expand Huffman Table skips 3/4 binary searches.
    ("        const uint32_t weightIdAndCodePacked = (weightId << 24) | (code & 0x00ffffffu);",
     "        const uint32_t weightIdAndCodePacked = (weightId << 24) | ((bits & 0xffu) << 16) | (code & 0x0000ffffu);"),
    ("#define ZSTDGPU_INIT_HUFFMAN_TABLE_AND_DECOMPRESS_LITERALS_LDS(base, size)          \\\n"
     "    ZSTDGPU_LDS_SIZE(size)                                                          \\\n"
     "    ZSTDGPU_LDS_BASE(base)                                                          \\\n"
     "    ZSTDGPU_LDS_REGION(CodeAndSymbol   , kzstdgpu_MaxCount_HuffmanWeights)          \\\n"
     "    ZSTDGPU_LDS_REGION(PreInit         , kzstdgpu_PreInitHuffmanTable_LdsSize)      \\\n"
     "    ZSTDGPU_LDS_REGION(RankIndex       , kzstdgpu_MaxCount_HuffmanWeightRanks)      \\\n"
     "    ZSTDGPU_LDS_REGION(HuffmanTable    , 1u << (kzstdgpu_MaxCount_HuffmanWeightBits - 1u))",
     "#define ZSTDGPU_INIT_HUFFMAN_TABLE_AND_DECOMPRESS_LITERALS_LDS(base, size)          \\\n"
     "    ZSTDGPU_LDS_SIZE(size)                                                          \\\n"
     "    ZSTDGPU_LDS_BASE(base)                                                          \\\n"
     "    ZSTDGPU_LDS_REGION(CodeAndSymbol   , kzstdgpu_MaxCount_HuffmanWeights)          \\\n"
     "    ZSTDGPU_LDS_REGION(RankIndex       , kzstdgpu_MaxCount_HuffmanWeightRanks)      \\\n"
     "    ZSTDGPU_LDS_REGION(HuffmanTable    , 1u << (kzstdgpu_MaxCount_HuffmanWeightBits - 1u))"),
    ("        bitsMax,\n"
     "        codeTableSize,\n"
     "        GS_PreInit,\n"
     "        GS_RankIndex,\n"
     "        GS_CodeAndSymbol",
     "        bitsMax,\n"
     "        codeTableSize,\n"
     "        GS_HuffmanTable,\n"
     "        GS_RankIndex,\n"
     "        GS_CodeAndSymbol"),
    ("    const uint32_t stateCnt = zstdgpu_LdsLoadU32(GS_RankIndex + bitsMax);\n"
     "    const uint32_t statePairCnt = stateCnt >> 1u;\n"
     "\n"
     "    // Expand Huffman Table\n"
     "    ZSTDGPU_FOR_WORK_ITEMS(statePairId, statePairCnt, threadId, tgSize)\n"
     "    {\n"
     "        const uint32_t stateId0 = statePairId << 1u;\n"
     "        const uint32_t stateId1 = stateId0 + 1u;\n"
     "\n"
     "        const uint32_t symbolIndex0 = zstdgpu_BinarySearchLds(GS_CodeAndSymbol, 0, codeTableSize, stateId0, 0x00ffffffu);\n"
     "        const uint32_t symbolIndex1 = zstdgpu_BinarySearchLds(GS_CodeAndSymbol, 0, codeTableSize, stateId1, 0x00ffffffu);\n"
     "\n"
     "        const uint32_t bitcntIndex0 = zstdgpu_BinarySearchLds(GS_RankIndex, 0, bitsMax + 1, stateId0, 0xffffffffu);\n"
     "        const uint32_t bitcntIndex1 = zstdgpu_BinarySearchLds(GS_RankIndex, 0, bitsMax + 1, stateId1, 0xffffffffu);\n"
     "\n"
     "        const uint32_t symbol0 = zstdgpu_LdsLoadU32(GS_CodeAndSymbol + symbolIndex0) >> 24;\n"
     "        const uint32_t symbol1 = zstdgpu_LdsLoadU32(GS_CodeAndSymbol + symbolIndex1) >> 24;\n"
     "\n"
     "        const uint32_t bitcnt0 = bitsMax - bitcntIndex0;\n"
     "        const uint32_t bitcnt1 = bitsMax - bitcntIndex1;\n"
     "\n"
     "        const uint32_t symbolAndBitcnt0 = (symbol0 << 8) | bitcnt0;\n"
     "        const uint32_t symbolAndBitcnt1 = (symbol1 << 8) | bitcnt1;\n"
     "\n"
     "        zstdgpu_LdsStoreU32(GS_HuffmanTable + statePairId, (symbolAndBitcnt1 << 16) | symbolAndBitcnt0);\n"
     "    }",
     "    const uint32_t stateCnt = zstdgpu_LdsLoadU32(GS_RankIndex + bitsMax);\n"
     "    const uint32_t statePairCnt = stateCnt >> 1u;\n"
     "    const uint32_t r1 = (bitsMax >= 1u) ? zstdgpu_LdsLoadU32(GS_RankIndex + 1u) : stateCnt;\n"
     "\n"
     "    // Expand Huffman Table: symbols with bits == bitsMax sit 1:1 in [0, r1);\n"
     "    // symbols with bits < bitsMax span >= 2 even-aligned slots so statePairId shares one symbol/bitcnt.\n"
     "    ZSTDGPU_FOR_WORK_ITEMS(statePairId, statePairCnt, threadId, tgSize)\n"
     "    {\n"
     "        const uint32_t stateId0 = statePairId << 1u;\n"
     "        if (stateId0 < r1)\n"
     "        {\n"
     "            const uint32_t symbol0 = zstdgpu_LdsLoadU32(GS_CodeAndSymbol + stateId0) >> 24;\n"
     "            const uint32_t symbol1 = zstdgpu_LdsLoadU32(GS_CodeAndSymbol + stateId0 + 1u) >> 24;\n"
     "            const uint32_t sb0 = (symbol0 << 8) | bitsMax;\n"
     "            const uint32_t sb1 = (symbol1 << 8) | bitsMax;\n"
     "            zstdgpu_LdsStoreU32(GS_HuffmanTable + statePairId, (sb1 << 16) | sb0);\n"
     "        }\n"
     "        else\n"
     "        {\n"
     "            const uint32_t idx = zstdgpu_BinarySearchLds(GS_CodeAndSymbol, r1, codeTableSize - r1, stateId0, 0x0000ffffu);\n"
     "            const uint32_t entry = zstdgpu_LdsLoadU32(GS_CodeAndSymbol + idx);\n"
     "            const uint32_t sb = ((entry >> 24) << 8) | ((entry >> 16) & 0xffu);\n"
     "            zstdgpu_LdsStoreU32(GS_HuffmanTable + statePairId, (sb << 16) | sb);\n"
     "        }\n"
     "    }"),
]


def patch_match_copy_swizzle(text):
    """Uniform the swizzle loop and add generic vectorized fills/copies to zstdgpu_MatchCopy."""
    for idx, (old, new) in enumerate(EXEC_VEC_PATCHES):
        n = text.count(old)
        if n != 1:
            raise SystemExit("EXEC_VEC patch %d: expected 1 match, found %d" % (idx, n))
        text = text.replace(old, new)
    return text


# T24: a sequence whose match source lies wholly before the sequence (offset >= literal length +
# match length) reads only bytes that are final when it starts. Its literal and match bytes are
# then independent, and so are a pair's when the second sequence's offset also clears the pair.
# Load up to SBZ_EXEC_UNROLL bytes per lane first, store them after: one memory latency per
# 32 * SBZ_EXEC_UNROLL output bytes instead of one per 32 (the stock loops alternate a load and
# a store, and a store to dstData may alias the next load, so neither the compiler nor the
# hardware can overlap them). No wave ops inside, so no trip-count rule applies. Sequences over
# 512 bytes keep the separate literal and match copies, whose aligned uint4 paths are wider.
EXEC_INDEP_HELPERS = """#define SBZ_EXEC_UNROLL 8u

// Bytes [0, l0+m0+l1+m1) of one or two sequences, every source final before the call:
// requires o0 >= l0+m0 and o1 >= l0+m0+l1+m1 (pass l1 = m1 = 0 for one sequence).
static void sbz_ExecIndep(RWStructuredBuffer<uint8_t> dstData, uint32_t dstOfs,
                          StructuredBuffer<uint8_t> litBuf, uint32_t litOfs,
                          uint32_t l0, uint32_t m0, uint32_t o0,
                          uint32_t l1, uint32_t m1, uint32_t o1)
{
    const uint32_t laneId = WaveGetLaneIndex();
    const uint32_t laneCount = WaveGetLaneCount();
    const uint32_t t0 = l0 + m0;
    const uint32_t n = t0 + l1 + m1;
    ZSTDGPU_LOOP for (uint32_t base = 0u; base < n; base += laneCount * SBZ_EXEC_UNROLL)
    {
        uint32_t v[SBZ_EXEC_UNROLL];
        [ForceUnroll] for (uint32_t k = 0u; k < SBZ_EXEC_UNROLL; ++k)
        {
            const uint32_t b = base + k * laneCount + laneId;
            v[k] = 0u;
            if (b < n)
            {
                const bool s0 = b < t0;
                const uint32_t local = s0 ? b : (b - t0);
                if (local < (s0 ? l0 : l1))
                    v[k] = litBuf[litOfs + (s0 ? b : (l0 + local))];
                else
                    v[k] = dstData[dstOfs + b - (s0 ? o0 : o1)];
            }
        }
        [ForceUnroll] for (uint32_t k = 0u; k < SBZ_EXEC_UNROLL; ++k)
        {
            const uint32_t b = base + k * laneCount + laneId;
            if (b < n)
                zstdgpu_TypedStoreU8(dstData, dstOfs + b, v[k]);
        }
    }
}

// Match bytes [0, len) at offset offs >= len: every source byte precedes dstOfs.
static void sbz_MatchIndep(RWStructuredBuffer<uint8_t> dstData, uint32_t dstOfs, uint32_t len, uint32_t offs)
{
    const uint32_t laneId = WaveGetLaneIndex();
    const uint32_t laneCount = WaveGetLaneCount();
    ZSTDGPU_LOOP for (uint32_t base = 0u; base < len; base += laneCount * SBZ_EXEC_UNROLL)
    {
        uint32_t v[SBZ_EXEC_UNROLL];
        [ForceUnroll] for (uint32_t k = 0u; k < SBZ_EXEC_UNROLL; ++k)
        {
            const uint32_t b = base + k * laneCount + laneId;
            v[k] = 0u;
            if (b < len)
                v[k] = dstData[dstOfs + b - offs];
        }
        [ForceUnroll] for (uint32_t k = 0u; k < SBZ_EXEC_UNROLL; ++k)
        {
            const uint32_t b = base + k * laneCount + laneId;
            if (b < len)
                zstdgpu_TypedStoreU8(dstData, dstOfs + b, v[k]);
        }
    }
}

static void zstdgpu_MatchCopy("""

EXEC_INDEP_MATCH_OLD = """        else
        {
            uint32_t dstI = dstOfs + laneId;
            dstOfs += seq.mlen;
            dstEnd = zstdgpu_MinU32(dstEnd, dstOfs); //< NOTE(pamartis): could skip min

            ZSTDGPU_LOOP for (; dstI < dstEnd; dstI += laneCount)
            {
                zstdgpu_TypedStoreU8(dstData, dstI, dstData[dstI - seq.offs]);
            }
        }"""
EXEC_INDEP_MATCH_NEW = """        else
        {
            // T24: chunks of at most seq.offs bytes, each reading only bytes written before it.
            uint32_t curDst = dstOfs;
            uint32_t rem = copyLen;
            ZSTDGPU_LOOP while (rem > 0u)
            {
                const uint32_t chunk = zstdgpu_MinU32(rem, seq.offs);
                sbz_MatchIndep(dstData, curDst, chunk, seq.offs);
                curDst += chunk;
                rem -= chunk;
            }
            dstOfs += seq.mlen;
        }"""

# (start anchor, end anchor, replacement): the text from start up to (not including) end.
EXEC_INDEP_SPLICES = [
    ("    // Fast path: fused literal and match copy when the sequence fits within the wave.\n",
     "    else ZSTDGPU_BRANCH if (seq.offs == 1u && total <= laneCount",
     "    // T24: independent sequence (match source before the sequence): one load round per 256 bytes.\n"
     "    ZSTDGPU_BRANCH if (seq.offs >= total && total <= 2u * laneCount * SBZ_EXEC_UNROLL && dstOfs + total <= dstEnd)\n"
     "    {\n"
     "        sbz_ExecIndep(dstData, dstOfs, litBuf, litOfs, seq.llen, seq.mlen, seq.offs, 0u, 0u, 0u);\n"
     "        dstOfs += total;\n"
     "        litOfs += seq.llen;\n"
     "    }\n"),
    ("    // Fast path: attempt to coalesce the two sequences into a single wave-cooperative store.\n",
     "    else\n    {\n        // Fallback to separate fused copies",
     "    // T24: both sequences read only bytes final before the pair: one load round per 256 bytes.\n"
     "    ZSTDGPU_BRANCH if (seq0.offs >= total0 && seq1.offs >= combined && combined <= 2u * laneCount * SBZ_EXEC_UNROLL && dstOfs + combined <= dstEnd)\n"
     "    {\n"
     "        sbz_ExecIndep(dstData, dstOfs, litBuf, litOfs, seq0.llen, seq0.mlen, seq0.offs, seq1.llen, seq1.mlen, seq1.offs);\n"
     "        dstOfs += combined;\n"
     "        litOfs += seq0.llen + seq1.llen;\n"
     "    }\n"),
]


def patch_exec_indep(text):
    """T24: independent-sequence fast paths in ExecuteSequences (one load round per 256 bytes)."""
    anchor = "static void zstdgpu_MatchCopy("
    if text.count(anchor) != 1:
        raise SystemExit("EXEC_INDEP helpers: expected 1 match of the anchor, found %d" % text.count(anchor))
    text = text.replace(anchor, EXEC_INDEP_HELPERS)
    n = text.count(EXEC_INDEP_MATCH_OLD)
    if n != 1:
        raise SystemExit("EXEC_INDEP match loop: expected 1 match, found %d" % n)
    text = text.replace(EXEC_INDEP_MATCH_OLD, EXEC_INDEP_MATCH_NEW)
    for idx, (beg, end, new) in enumerate(EXEC_INDEP_SPLICES):
        if text.count(beg) != 1:
            raise SystemExit("EXEC_INDEP splice %d: expected 1 start, found %d" % (idx, text.count(beg)))
        i = text.index(beg)
        j = text.find(end, i)
        if j < 0 or text.count(end) != 1:
            raise SystemExit("EXEC_INDEP splice %d: expected 1 end after the start, found %d" % (idx, text.count(end)))
        text = text[:i] + new + text[j:]
    return text


# T24: batched ExecuteSequences for one compressed block (entry kernels define SBZ_EXEC_TILE).
# Measured on the T24 matrix: sequences are short (median 16-30 bytes) and mostly offset-1 fills,
# so the stock loop pays dependent memory latencies per sequence (metadata, literal bytes, fill
# byte) for a few stored bytes. Slang also tracks lane masks in any function that uses wave
# intrinsics, adding a __ballot_sync at every branch, so this path uses none: a batch of
# sequences goes through groupshared, literals are staged in a groupshared tile, the last output
# byte stays in a register, and a match byte is read from src = matchStart - O + (k mod O), which
# is final before the sequence starts. An offset-1 fill after a literal then needs no global load.
# A barrier (one warp per group) makes other lanes' stores visible before output is read back.
EXEC_TILE_FUNC = """#ifdef SBZ_EXEC_TILE
#define SBZ_EXEC_TILE_BYTES 2048u
#define SBZ_EXEC_VEC 4u
#define SBZ_EXEC_RUN 4u
#define SBZ_EXEC_BATCH 32u
groupshared uint32_t sbz_gsExecLit[SBZ_EXEC_TILE_BYTES / 4u];
groupshared uint32_t sbz_gsExecL[SBZ_EXEC_BATCH];
groupshared uint32_t sbz_gsExecM[SBZ_EXEC_BATCH];
groupshared uint32_t sbz_gsExecO[SBZ_EXEC_BATCH];

// Literal byte i (absolute index in litBuf): from the tile when [tileBase, tileBase + tileN) holds it.
static uint32_t sbz_ExecLitByte(StructuredBuffer<uint8_t> litBuf, uint32_t i, uint32_t tileBase, uint32_t tileN)
{
    const uint32_t t = i - tileBase;
    if (t < tileN)
        return (sbz_gsExecLit[t >> 2u] >> ((t & 3u) << 3u)) & 0xFFu;
    return litBuf[i];
}

static void sbz_ExecuteSequences_Tile(ZSTDGPU_PARAM_INOUT(zstdgpu_ExecuteSequences_SRT) srt,
                                      StructuredBuffer<uint8_t> litBuf,
                                      uint32_t litOfs,
                                      uint32_t litEnd,
                                      uint32_t dstOfs,
                                      uint32_t dstEnd,
                                      uint32_t seqIdx,
                                      uint32_t seqEnd)
{
    const uint32_t laneId = WaveGetLaneIndex();
    const uint32_t laneCount = WaveGetLaneCount();
    uint32_t tileBase = litOfs;
    uint32_t tileN = 0u;
    bool lastKnown = false;
    uint32_t lastByte = 0u;

    ZSTDGPU_LOOP for (uint32_t batch = seqIdx; batch < seqEnd; batch += SBZ_EXEC_BATCH)
    {
        const uint32_t n = zstdgpu_MinU32(SBZ_EXEC_BATCH, seqEnd - batch);
        ZSTDGPU_LOOP for (uint32_t q = laneId; q < n; q += laneCount)
        {
            sbz_gsExecL[q] = srt.inDecompressedSequenceLLen[batch + q];
            sbz_gsExecM[q] = srt.inDecompressedSequenceMLen[batch + q];
            sbz_gsExecO[q] = srt.inDecompressedSequenceOffs[batch + q];
        }
        GroupMemoryBarrierWithGroupSync();

        uint32_t step = 1u;
        ZSTDGPU_LOOP for (uint32_t j = 0u; j < n; j += step)
        {
            step = 1u;
            const uint32_t L = sbz_gsExecL[j];
            const uint32_t M = sbz_gsExecM[j];
            const uint32_t O = sbz_gsExecO[j];
            const uint32_t total = L + M;
            const uint32_t litLim = litEnd - zstdgpu_MinU32(litOfs, litEnd);

            // T11b: in a corrupt block the literal lengths can run past the literals section
            // (for raw literals that is past the input). Group-uniform (L and litOfs are), so
            // the whole group leaves; the rest of the block stays unwritten.
            ZSTDGPU_BRANCH if (L > litLim)
            {
                InterlockedOr(srt.inCounters[0].Frames_RequestTooLarge, kzstdgpu_CallFlag_CorruptBlock);
                // as at the end of a batch: the frame's next block writes the tables read above
                GroupMemoryBarrierWithGroupSync();
                return;
            }

            // Stage the literals from litOfs on when this sequence's are not all in the tile.
            ZSTDGPU_BRANCH if (L > 0u && L <= SBZ_EXEC_TILE_BYTES && litOfs + L - tileBase > tileN)
            {
                GroupMemoryBarrierWithGroupSync();
                tileBase = litOfs;
                tileN = zstdgpu_MinU32(litLim, SBZ_EXEC_TILE_BYTES);
                ZSTDGPU_LOOP for (uint32_t w = laneId; (w << 2u) < tileN; w += laneCount)
                {
                    const uint32_t b = w << 2u;
                    uint32_t v = litBuf[litOfs + b];
                    if (b + 1u < tileN) v |= uint32_t(litBuf[litOfs + b + 1u]) << 8u;
                    if (b + 2u < tileN) v |= uint32_t(litBuf[litOfs + b + 2u]) << 16u;
                    if (b + 3u < tileN) v |= uint32_t(litBuf[litOfs + b + 3u]) << 24u;
                    sbz_gsExecLit[w] = v;
                }
                GroupMemoryBarrierWithGroupSync();
            }

            const uint32_t mStart = dstOfs + L;
            const bool fill1 = (O == 1u) && (mStart >= 1u) && (mStart + M <= dstEnd);
            ZSTDGPU_BRANCH if (fill1)
            {
                // Offset-1 fill: literals, then M copies of the byte before the match. That byte is
                // the last literal or lastByte; only at the start of a block can it be unknown,
                // then it is read back once (after a barrier: another lane stored it).
                uint32_t fill = lastByte;
                ZSTDGPU_BRANCH if (L > 0u)
                {
                    fill = sbz_ExecLitByte(litBuf, litOfs + L - 1u, tileBase, tileN);
                }
                else ZSTDGPU_BRANCH if (!lastKnown)
                {
                    GroupMemoryBarrierWithGroupSync();
                    fill = srt.inoutUnCompressedFramesData[mStart - 1u];
                }
                ZSTDGPU_LOOP for (uint32_t b = laneId; b < L; b += laneCount)
                {
                    zstdgpu_TypedStoreU8(srt.inoutUnCompressedFramesData, dstOfs + b, sbz_ExecLitByte(litBuf, litOfs + b, tileBase, tileN));
                }
                ZSTDGPU_BRANCH if (M >= 48u)
                {
                    const uint32_t w = fill * 0x01010101u;
                    const uint4 w4 = uint4(w, w, w, w);
                    const uint32_t head = (16u - (mStart & 15u)) & 15u;
                    const uint32_t nVec = (M - head) >> 4u;
                    const uint32_t tail = head + (nVec << 4u);
                    if (laneId < head)
                        zstdgpu_TypedStoreU8(srt.inoutUnCompressedFramesData, mStart + laneId, fill);
                    ZSTDGPU_LOOP for (uint32_t v = laneId; v < nVec; v += laneCount)
                    {
                        srt.inoutUnCompressedFramesData16[((mStart + head) >> 4u) + v] = w4;
                    }
                    if (tail + laneId < M)
                        zstdgpu_TypedStoreU8(srt.inoutUnCompressedFramesData, mStart + tail + laneId, fill);
                }
                else
                {
                    ZSTDGPU_LOOP for (uint32_t b = laneId; b < M; b += laneCount)
                    {
                        zstdgpu_TypedStoreU8(srt.inoutUnCompressedFramesData, mStart + b, fill);
                    }
                }
                lastByte = fill;
                lastKnown = true;
            }
            else
            {
                // A match reads output before this sequence (src < dstOfs), stored by other lanes
                // (barrier first), or this sequence's own literals (from the tile):
                // src = matchStart - O + (k mod O) never reads a byte of this sequence's match.
                // Run: this and up to SBZ_EXEC_RUN - 1 following sequences of the batch whose match
                // sources all end before this sequence starts and whose literals are in the tile:
                // one barrier and one round of loads for the whole run (short-match data).
                uint32_t rS[SBZ_EXEC_RUN], rL[SBZ_EXEC_RUN], rO[SBZ_EXEC_RUN], rP[SBZ_EXEC_RUN];
                [ForceUnroll] for (uint32_t k = 0u; k < SBZ_EXEC_RUN; ++k)
                {
                    rS[k] = 0xFFFFFFFFu; rL[k] = 0u; rO[k] = 0u; rP[k] = 0u;
                }
                rS[0] = 0u; rL[0] = L; rO[0] = O;
                uint32_t runLen = 0u, runT = total, runL = L;
                if (O >= total && total <= laneCount * SBZ_EXEC_UNROLL && litOfs + L - tileBase <= tileN && total <= dstEnd - zstdgpu_MinU32(dstOfs, dstEnd))
                    runLen = 1u;
                [ForceUnroll] for (uint32_t k = 1u; k < SBZ_EXEC_RUN; ++k)
                {
                    if (runLen == k && j + k < n)
                    {
                        const uint32_t Lk = sbz_gsExecL[j + k];
                        const uint32_t Mk = sbz_gsExecM[j + k];
                        const uint32_t Ok = sbz_gsExecO[j + k];
                        const uint32_t tk = Lk + Mk;
                        if (Ok >= runT + tk && runT + tk <= laneCount * SBZ_EXEC_UNROLL &&
                            litOfs + runL + Lk - tileBase <= tileN && runT + tk <= dstEnd - dstOfs)
                        {
                            rS[k] = runT; rL[k] = Lk; rO[k] = Ok; rP[k] = runL;
                            runT += tk; runL += Lk; runLen = k + 1u;
                        }
                    }
                }
                ZSTDGPU_BRANCH if (runLen >= 2u)
                {
                    GroupMemoryBarrierWithGroupSync();
                    uint32_t v[SBZ_EXEC_UNROLL];
                    [ForceUnroll] for (uint32_t k = 0u; k < SBZ_EXEC_UNROLL; ++k)
                    {
                        const uint32_t b = k * laneCount + laneId;
                        v[k] = 0u;
                        if (b < runT)
                        {
                            uint32_t q = 0u;
                            [ForceUnroll] for (uint32_t r = 1u; r < SBZ_EXEC_RUN; ++r)
                                q = (b >= rS[r]) ? r : q;
                            uint32_t qS = rS[0], qL = rL[0], qO = rO[0], qP = rP[0];
                            [ForceUnroll] for (uint32_t r = 1u; r < SBZ_EXEC_RUN; ++r)
                            {
                                if (q == r) { qS = rS[r]; qL = rL[r]; qO = rO[r]; qP = rP[r]; }
                            }
                            const uint32_t local = b - qS;
                            if (local < qL)
                                v[k] = sbz_ExecLitByte(litBuf, litOfs + qP + local, tileBase, tileN);
                            else
                                v[k] = srt.inoutUnCompressedFramesData[dstOfs + b - qO];
                        }
                    }
                    [ForceUnroll] for (uint32_t k = 0u; k < SBZ_EXEC_UNROLL; ++k)
                    {
                        const uint32_t b = k * laneCount + laneId;
                        if (b < runT)
                            zstdgpu_TypedStoreU8(srt.inoutUnCompressedFramesData, dstOfs + b, v[k]);
                    }
                    // The common advance below adds this sequence's total and literals.
                    dstOfs += runT - total;
                    litOfs += runL - L;
                    step = runLen;
                }
                else ZSTDGPU_BRANCH if (M >= 1024u && O >= 16u && (O & 15u) == 0u && mStart >= O && mStart + M <= dstEnd)
                {
                    // Long match at a 16-byte multiple offset (bit-plane repeats): literals, then the
                    // match in chunks of at most O bytes, each reading only earlier chunks' bytes,
                    // with up to SBZ_EXEC_VEC uint4 loads per lane in flight before their stores.
                    ZSTDGPU_LOOP for (uint32_t b = laneId; b < L; b += laneCount)
                    {
                        zstdgpu_TypedStoreU8(srt.inoutUnCompressedFramesData, dstOfs + b, sbz_ExecLitByte(litBuf, litOfs + b, tileBase, tileN));
                    }
                    GroupMemoryBarrierWithGroupSync();
                    const uint32_t head = (16u - (mStart & 15u)) & 15u;
                    if (laneId < head)
                        zstdgpu_TypedStoreU8(srt.inoutUnCompressedFramesData, mStart + laneId, srt.inoutUnCompressedFramesData[mStart + laneId - O]);
                    uint32_t cur = mStart + head;
                    uint32_t rem = (M - head) & ~15u;
                    ZSTDGPU_LOOP while (rem > 0u)
                    {
                        GroupMemoryBarrierWithGroupSync();
                        const uint32_t nv = zstdgpu_MinU32(rem, O) >> 4u;
                        const uint32_t d16 = cur >> 4u;
                        const uint32_t s16 = (cur - O) >> 4u;
                        ZSTDGPU_LOOP for (uint32_t base = 0u; base < nv; base += laneCount * SBZ_EXEC_VEC)
                        {
                            uint4 q[SBZ_EXEC_VEC];
                            [ForceUnroll] for (uint32_t k = 0u; k < SBZ_EXEC_VEC; ++k)
                            {
                                const uint32_t v = base + k * laneCount + laneId;
                                q[k] = uint4(0u, 0u, 0u, 0u);
                                if (v < nv)
                                    q[k] = srt.inoutUnCompressedFramesData16[s16 + v];
                            }
                            [ForceUnroll] for (uint32_t k = 0u; k < SBZ_EXEC_VEC; ++k)
                            {
                                const uint32_t v = base + k * laneCount + laneId;
                                if (v < nv)
                                    srt.inoutUnCompressedFramesData16[d16 + v] = q[k];
                            }
                        }
                        cur += nv << 4u;
                        rem -= nv << 4u;
                    }
                    GroupMemoryBarrierWithGroupSync();
                    const uint32_t tail = mStart + M - cur;
                    if (laneId < tail)
                        zstdgpu_TypedStoreU8(srt.inoutUnCompressedFramesData, cur + laneId, srt.inoutUnCompressedFramesData[cur + laneId - O]);
                }
                else
                {
                    GroupMemoryBarrierWithGroupSync();
                    const bool srcOk = (mStart >= O);
                    const bool indep = (O >= total);
                    ZSTDGPU_LOOP for (uint32_t base = 0u; base < total; base += laneCount * SBZ_EXEC_UNROLL)
                    {
                        uint32_t v[SBZ_EXEC_UNROLL];
                        [ForceUnroll] for (uint32_t k = 0u; k < SBZ_EXEC_UNROLL; ++k)
                        {
                            const uint32_t b = base + k * laneCount + laneId;
                            v[k] = 0u;
                            if (b < total)
                            {
                                if (b < L)
                                {
                                    v[k] = sbz_ExecLitByte(litBuf, litOfs + b, tileBase, tileN);
                                }
                                else if (indep)
                                {
                                    v[k] = srt.inoutUnCompressedFramesData[dstOfs + b - O];
                                }
                                else if (srcOk)
                                {
                                    const uint32_t mk = b - L;
                                    const uint32_t src = mStart - O + ((mk >= O) ? (mk % O) : mk);
                                    if (src >= dstOfs)
                                        v[k] = sbz_ExecLitByte(litBuf, litOfs + (src - dstOfs), tileBase, tileN);
                                    else
                                        v[k] = srt.inoutUnCompressedFramesData[src];
                                }
                            }
                        }
                        [ForceUnroll] for (uint32_t k = 0u; k < SBZ_EXEC_UNROLL; ++k)
                        {
                            const uint32_t b = base + k * laneCount + laneId;
                            if (b < total && dstOfs + b < dstEnd)
                                zstdgpu_TypedStoreU8(srt.inoutUnCompressedFramesData, dstOfs + b, v[k]);
                        }
                    }
                }
                lastKnown = false;
            }
            dstOfs += total;
            litOfs += L;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Remaining literals after the last sequence (all of them when there is none).
    zstdgpu_MemCpy_DstSrc(srt.inoutUnCompressedFramesData, srt.inoutUnCompressedFramesData32, dstOfs, litBuf, litOfs, litEnd - zstdgpu_MinU32(litOfs, litEnd), dstEnd);
}
#endif

static void zstdgpu_ExecuteSequences_Lit("""

EXEC_TILE_CALL_OLD = """                                         uint32_t seqEnd)
{
    ZSTDGPU_BRANCH if (seqIdx < seqEnd)"""
EXEC_TILE_CALL_NEW = """                                         uint32_t seqEnd)
{
#ifdef SBZ_EXEC_TILE
    sbz_ExecuteSequences_Tile(srt, litBuf, litOfs, litEnd, dstOfs, dstEnd, seqIdx, seqEnd);
    return;
#endif
    ZSTDGPU_BRANCH if (seqIdx < seqEnd)"""


def patch_exec_tile(text):
    """T24: batched ExecuteSequences with a groupshared literal tile (under SBZ_EXEC_TILE)."""
    anchor = "static void zstdgpu_ExecuteSequences_Lit("
    for old, new, what in ((anchor, EXEC_TILE_FUNC, "function"), (EXEC_TILE_CALL_OLD, EXEC_TILE_CALL_NEW, "call")):
        n = text.count(old)
        if n != 1:
            raise SystemExit("EXEC_TILE %s: expected 1 match, found %d" % (what, n))
        text = text.replace(old, new)
    return text


def patch_execute_sequences_srt(text):
    """Add 32-bit and 128-bit views of inoutUnCompressedFramesData to ExecuteSequences_SRT."""
    old = (
        "    StructuredBuffer<uint8_t>              inDecompressedLiterals;\n"
        "    RWStructuredBuffer<uint8_t>              inoutUnCompressedFramesData;\n"
        "    ZSTDGPU_RO_BUFFER(zstdgpu_Counters)                     inCounters;"
    )
    new = (
        "    StructuredBuffer<uint8_t>              inDecompressedLiterals;\n"
        "    RWStructuredBuffer<uint8_t>              inoutUnCompressedFramesData;\n"
        "    RWStructuredBuffer<uint32_t>             inoutUnCompressedFramesData32;\n"
        "    RWStructuredBuffer<uint4>                inoutUnCompressedFramesData16;\n"
        "    ZSTDGPU_RW_BUFFER(zstdgpu_Counters)                     inCounters; // T11b: RW (CallFlag_CorruptBlock)"
    )
    n = text.count(old)
    if n != 1:
        raise SystemExit("ExecuteSequences_SRT patch: expected 1 match, found %d" % n)
    return text.replace(old, new)


# T09: per-frame output bounds. ComputeDestBlockOffsets (Slang entry) marks a block
# that does not fit its frame with kzstdgpu_BlockDestOffs_Invalid and a frame
# status; CheckSequenceOffsets (Slang entry) does the same for a block with a match
# reaching before its frame's start (a `--patch-from` frame, or a corrupt one). The
# writers (MemsetMemcpy, ExecuteSequences) skip such blocks.
FRAME_STATUS_ANCHOR = (
    "static const uint32_t kzstdgpu_MaxRequestUncompressedByteSize    = 0x3FFFFFFFu;\n")
FRAME_STATUS_ADD = (
    "\n"
    "// T09 (slabitz): per-frame output bounds, set in stage 2.\n"
    "static const uint32_t kzstdgpu_FrameStatus_OutputPastContentSize  = 0xA07A0007u; // a block ends past the frame's content size\n"
    "static const uint32_t kzstdgpu_FrameStatus_OutputShortOfContentSize = 0xA07A0008u; // the last block ends before the content size\n"
    "static const uint32_t kzstdgpu_FrameStatus_BlockTooLarge          = 0xA07A0009u; // a block decodes to more than 128 KiB\n"
    "static const uint32_t kzstdgpu_FrameStatus_OffsetBeforeFrame      = 0xA07A000Au; // a match reaches before the frame start\n"
    "static const uint32_t kzstdgpu_BlockDestOffs_Invalid              = 0xFFFFFFFFu; // block outside its frame: not written\n"
    "\n"
    "// T11b (slabitz): call-wide flags in Counters.Frames_RequestTooLarge. Value 1 is\n"
    "// DS's request-too-large. Value 2: the call overflowed its scratch capacities (the\n"
    "// host decodes it again, T25). Value 4: a kernel found a corrupt compressed block\n"
    "// (a size, table header or Huffman code out of range); the call fails with\n"
    "// SBZ_ERR_CORRUPT. Every kernel after the frame parse exits when 2 or 4 is set, so\n"
    "// none reads what the corrupt block left behind.\n"
    "static const uint32_t kzstdgpu_CallFlag_Overflow                  = 2u;\n"
    "static const uint32_t kzstdgpu_CallFlag_CorruptBlock              = 4u;\n"
    "static const uint32_t kzstdgpu_CallFlags_Stop                     = 6u;\n"
    "\n"
    "// T11b (slabitz): most symbols an FSE table (or an RLE mode byte) may describe for\n"
    "// each kind, as libzstd: literal length codes 0-35, offset codes 0-31, match length\n"
    "// codes 0-52 (RFC 8878 3.1.1.3.2.1). The sequence decoder indexes 36- and 53-entry\n"
    "// baseline tables with them. Huffman weights keep DS's limit (64).\n"
    "static const uint32_t kzstdgpu_SymbolCountMax_LLen                = 36u;\n"
    "static const uint32_t kzstdgpu_SymbolCountMax_Offs                = 32u;\n"
    "static const uint32_t kzstdgpu_SymbolCountMax_MLen                = 53u;\n"
    "static const uint32_t kzstdgpu_SymbolCountMax_HufW                = 64u;\n"
)


def patch_frame_status_codes(text):
    n = text.count(FRAME_STATUS_ANCHOR)
    if n != 1:
        raise SystemExit("frame status patch: expected 1 match, found %d" % n)
    return text.replace(FRAME_STATUS_ANCHOR, FRAME_STATUS_ANCHOR + FRAME_STATUS_ADD)


EXEC_BOUNDS_PATCHES = [
    # the entry skips blocks marked invalid by ComputeDestBlockOffsets (outside their
    # frame) or CheckSequenceOffsets (a match before the frame start). The offset
    # check itself is a parallel kernel: a per-match test in this serial loop cost
    # 25% on worst/min_matches (T09 gate, job 38896821).
    ("        const uint32_t blockByteEnd = blockByteBeg + blockSize;\n",
     "        const uint32_t blockByteEnd = blockByteBeg + blockSize;\n"
     "        // T09: this block is not written (its frame has a status)\n"
     "        ZSTDGPU_BRANCH if (blockByteBeg == kzstdgpu_BlockDestOffs_Invalid)\n"
     "        {\n"
     "            continue;\n"
     "        }\n"),
]


def patch_exec_bounds(text):
    for idx, (old, new) in enumerate(EXEC_BOUNDS_PATCHES):
        n = text.count(old)
        if n != 1:
            raise SystemExit("EXEC_BOUNDS patch %d: expected 1 match, found %d" % (idx, n))
        text = text.replace(old, new)
    return text


# T11b: corrupt compressed blocks must not make a kernel read or write out of
# bounds. The forward bit buffer (frame headers, block parse, Huffman weight
# headers; none of them a hot loop) gets a sticky `corrupt` flag: a skip past the
# end of its segment is clamped there and sets it, and a fetch past the whole
# buffer reads zero. A segment that ends past the buffer sets it at init.
FORWARD_BITBUF_PATCHES = [
    ("    uint32_t bytesz;    // must be SGPR and must store the entire compressed buffer\n",
     "    uint32_t bytesz;    // must be SGPR and must store the entire compressed buffer\n"
     "    uint32_t corrupt;   // T11b: sticky; a skip ran past the segment or a header is out of range\n"),
    ("    outBuffer.bytesz = bytesz;\n",
     "    outBuffer.bytesz = bytesz;\n"
     "    outBuffer.corrupt = (datasz > bytesz) ? 1u : 0u;\n"),
    ("        inoutBuffer.bitbuf |= (uint64_t)inoutBuffer.buffer[inoutBuffer.offset] << inoutBuffer.bitcnt;\n",
     "        // T11b: past the buffer (a corrupt size), read zeros\n"
     "        const uint32_t fetched = (inoutBuffer.offset < (inoutBuffer.bytesz >> 2)) ? inoutBuffer.buffer[inoutBuffer.offset] : 0u;\n"
     "        inoutBuffer.bitbuf |= (uint64_t)fetched << inoutBuffer.bitcnt;\n"),
    ("    const uint32_t leftcnt = inoutBuffer.bitcnt >> 3;\n",
     "    // T11b: a skip ends at the segment end at most (a corrupt size), so the\n"
     "    // offset cannot run off or wrap\n"
     "    {\n"
     "        const uint32_t pos = (inoutBuffer.offset << 2) - (inoutBuffer.bitcnt >> 3);\n"
     "        const uint32_t room = (inoutBuffer.datasz > pos) ? inoutBuffer.datasz - pos : 0u;\n"
     "        if (bytecnt > room)\n"
     "        {\n"
     "            inoutBuffer.corrupt = 1u;\n"
     "            bytecnt = room;\n"
     "        }\n"
     "    }\n"
     "    const uint32_t leftcnt = inoutBuffer.bitcnt >> 3;\n"),
    ("            inoutBuffer.bitbuf = (uint64_t)inoutBuffer.buffer[inoutBuffer.offset] >> reqbits;\n",
     "            const uint32_t fetched = (inoutBuffer.offset < (inoutBuffer.bytesz >> 2)) ? inoutBuffer.buffer[inoutBuffer.offset] : 0u;\n"
     "            inoutBuffer.bitbuf = (uint64_t)fetched >> reqbits;\n"),
    ("    zstdgpu_Forward_BitBuffer_Pop(inoutBuffer, inoutBuffer.bitcnt & 7);\n}\n",
     "    zstdgpu_Forward_BitBuffer_Pop(inoutBuffer, inoutBuffer.bitcnt & 7);\n}\n"
     "\n"
     "// T11b: the parse ran past its segment (or the parser flagged a bad header)\n"
     "static inline bool zstdgpu_Forward_BitBuffer_IsCorrupt(ZSTDGPU_PARAM_IN(zstdgpu_Forward_BitBuffer) inBuffer)\n"
     "{\n"
     "    return inBuffer.corrupt != 0u ||\n"
     "           (inBuffer.offset << 2) - (inBuffer.bitcnt >> 3) > inBuffer.datasz;\n"
     "}\n"),
]


def patch_forward_bitbuf(text):
    for idx, (old, new) in enumerate(FORWARD_BITBUF_PATCHES):
        n = text.count(old)
        if n != 1:
            raise SystemExit("FORWARD_BITBUF patch %d: expected 1 match, found %d" % (idx, n))
        text = text.replace(old, new)
    return text


# T11b: the block parser's ZSTDGPU_BREAK() calls (empty in this build) mark the
# block corrupt, and the parse sets kzstdgpu_CallFlag_CorruptBlock at its end.
PCB_CORRUPT_PATCHES = [
    # ParseFseHeader: accuracy log above the table kind's maximum
    ("    if (accuracyLog2 > accuracyLog2Max)\n    {\n        ZSTDGPU_BREAK();\n    }\n",
     "    if (accuracyLog2 > accuracyLog2Max)\n    {\n        buffer.corrupt = 1u; // T11b\n    }\n"),
    # ParseFseHeader: probabilities do not sum to the table size
    ("        ZSTDGPU_BREAK(); // Corruption\n    }\n    outFseInfo[outFseTableIndex]",
     "        buffer.corrupt = 1u; // T11b\n    }\n    outFseInfo[outFseTableIndex]"),
    ("        if (kzstdgpu_MaxCount_LiteralBytes < regeneratedSize)\n        {\n"
     "            ZSTDGPU_BREAK(); // Corruption\n",
     "        if (kzstdgpu_MaxCount_LiteralBytes < regeneratedSize)\n        {\n"
     "            buffer.corrupt = 1u; // T11b\n"),
    ("            if (1 > compressedSize)\n            {\n                ZSTDGPU_BREAK();\n",
     "            if (1 > compressedSize)\n            {\n                buffer.corrupt = 1u; // T11b\n"),
    ("            if (10 > compressedSize)\n            {\n                ZSTDGPU_BREAK();\n",
     "            if (10 > compressedSize)\n            {\n                buffer.corrupt = 1u; // T11b\n"),
    # reserved bits of the sequence compression modes
    ("        if (0 != zstdgpu_BitFieldExtractU32(compressionModes, 0, 2))\n        {\n"
     "            ZSTDGPU_BREAK();\n",
     "        if (0 != zstdgpu_BitFieldExtractU32(compressionModes, 0, 2))\n        {\n"
     "            buffer.corrupt = 1u; // T11b\n"),
    ("    srt.inoutCompressedBlocks[threadId] = outBlockData;\n}\n",
     "    srt.inoutCompressedBlocks[threadId] = outBlockData;\n"
     "\n"
     "    // T11b: a corrupt block stops the call (every later kernel exits)\n"
     "    if (zstdgpu_Forward_BitBuffer_IsCorrupt(buffer))\n"
     "    {\n"
     "        InterlockedOr(srt.inoutCounters[0].Frames_RequestTooLarge, kzstdgpu_CallFlag_CorruptBlock);\n"
     "    }\n"
     "}\n"),
    # ParseFseHeader: more symbols than the kind has (an LL or ML symbol past the
    # decoder's baseline tables)
    ("                                   uint32_t accuracyLog2Max)\n{\n",
     "                                   uint32_t accuracyLog2Max,\n"
     "                                   uint32_t symbolCountMax) // T11b\n{\n"),
    ("    if (remain != 0 || symbol >= kzstdgpu_MaxCount_FseProbs)\n",
     "    if (remain != 0 || symbol >= kzstdgpu_MaxCount_FseProbs || symbol > symbolCountMax) // T11b\n"),
    ("fseTableIndex##name, kzstdgpu_FseProbMaxAccuracy_##name)\n",
     "fseTableIndex##name, kzstdgpu_FseProbMaxAccuracy_##name, kzstdgpu_SymbolCountMax_##name)\n"),
    # RLE mode: the byte is the symbol
    ("                fseTableIndex##name = zstdgpu_Forward_BitBuffer_Get(buffer, 8);              \\\n",
     "                fseTableIndex##name = zstdgpu_Forward_BitBuffer_Get(buffer, 8);              \\\n"
     "                if (fseTableIndex##name >= kzstdgpu_SymbolCountMax_##name)                   \\\n"
     "                    buffer.corrupt = 1u; /* T11b */                                          \\\n"),
]


def patch_pcb_corrupt(text):
    for idx, (old, new) in enumerate(PCB_CORRUPT_PATCHES):
        n = text.count(old)
        if n != 1:
            raise SystemExit("PCB_CORRUPT patch %d: expected 1 match, found %d" % (idx, n))
        text = text.replace(old, new)
    return text


# T11b: Huffman weights from a corrupt block can give codes longer than 11 bits
# (up to 23), and every LDS region of the table setup is sized for 11: the
# RankCount and RankIndex writes then run into the neighbouring regions and the
# code table store lands past the group's LDS. Stop as soon as the weight sum is
# known (group-uniform values) and return bitsMax 0, which the literal entry
# reports as a corrupt block. A leftover that is not a power of two is invalid
# zstd too (RFC 8878 4.2.1.3).
HUF_PREINIT_PATCH_OLD = (
    "    const uint32_t lastWeightUniform = zstdgpu_FindFirstBitHiU32(leftoverBitsUniform) + 1u;\n")
HUF_PREINIT_PATCH_NEW = (
    "    const uint32_t lastWeightUniform = zstdgpu_FindFirstBitHiU32(leftoverBitsUniform) + 1u;\n"
    "\n"
    "    // T11b: corrupt weights (no weight, a code over 11 bits, a leftover that is not a\n"
    "    // power of two): the regions below would be written out of range. bitsMax 0\n"
    "    // tells the caller; every value here is the same on all threads.\n"
    "    if (weightSumUniform == 0u ||\n"
    "        maxBitsUniform > kzstdgpu_MaxCount_HuffmanWeightBits ||\n"
    "        (leftoverBitsUniform & (leftoverBitsUniform - 1u)) != 0u)\n"
    "    {\n"
    "        outBitsMax = 0u;\n"
    "        outCodeTableSize = 0u;\n"
    "        return;\n"
    "    }\n")


def patch_huf_preinit(text):
    n = text.count(HUF_PREINIT_PATCH_OLD)
    if n != 1:
        raise SystemExit("HUF_PREINIT patch: expected 1 match, found %d" % n)
    return text.replace(HUF_PREINIT_PATCH_OLD, HUF_PREINIT_PATCH_NEW)


# T11b: the sequence decoders report a corrupt stream through the counters.
SEQ_SRT_COUNTERS_OLD = (
    "    ZSTDGPU_RW_BUFFER(uint32_t)                             inoutPerSeqStreamFinalOffset3;\n"
    "    ZSTDGPU_RO_BUFFER(zstdgpu_Counters)                     inCounters;\n")
SEQ_SRT_COUNTERS_NEW = (
    "    ZSTDGPU_RW_BUFFER(uint32_t)                             inoutPerSeqStreamFinalOffset3;\n"
    "    ZSTDGPU_RW_BUFFER(zstdgpu_Counters)                     inCounters; // T11b: RW, sets CallFlag_CorruptBlock\n")


def patch_seq_srt_counters(text):
    n = text.count(SEQ_SRT_COUNTERS_OLD)
    if n != 1:
        raise SystemExit("SEQ_SRT_COUNTERS patch: expected 1 match, found %d" % n)
    return text.replace(SEQ_SRT_COUNTERS_OLD, SEQ_SRT_COUNTERS_NEW)


# T10: frames without Frame_Content_Size. The host supplies every frame's size
# in UnCompressedFramesRefs (a bitshuffle chunk's block size, or the decoded
# size on the plain path), and ComputeDestBlockOffsets checks the decoded blocks
# against it (T09). So the GPU parser no longer rejects such a frame; its
# header size stays 0 and only feeds the request-size counter, which the host
# checks itself (host_prepare).
NO_FCS_PATCHES = [
    ("    if (0 != (statusFlag & kzstdgpu_FrameStatusFlag_ContentSizeAbsent))\n"
     "    {\n"
     "        return kzstdgpu_FrameStatus_MissingContentSize;\n"
     "    }\n",
     "    // T10 (slabitz): a missing content size is not an error; the host\n"
     "    // supplies the frame size (UnCompressedFramesRefs).\n"),
]


def patch_no_fcs(text):
    for idx, (old, new) in enumerate(NO_FCS_PATCHES):
        n = text.count(old)
        if n != 1:
            raise SystemExit("NO_FCS patch %d: expected 1 match, found %d" % (idx, n))
        text = text.replace(old, new)
    return text


# Rejected (non-zstd) frames in ParseFrames must still count toward Counters.Frames,
# otherwise FinaliseSequenceOffsets (binary search over [0, Counters.Frames)) and
# ExecuteSequences (frameIdx >= Counters.Frames) drop the last K frames of a batch
# whenever K frames are rejected.
NOT_ZSTD_FRAME_COUNT_PATCHES = [
    ("                srt.inoutPerFrameBlockCountRAW[threadId] = 0;\n"
     "                srt.inoutPerFrameBlockCountRLE[threadId] = 0;\n"
     "                srt.inoutPerFrameBlockCountCMP[threadId] = 0;\n"
     "                srt.inoutPerFrameBlockCountAll[threadId] = 0;\n"
     "            }\n",
     "                srt.inoutPerFrameBlockCountRAW[threadId] = 0;\n"
     "                srt.inoutPerFrameBlockCountRLE[threadId] = 0;\n"
     "                srt.inoutPerFrameBlockCountCMP[threadId] = 0;\n"
     "                srt.inoutPerFrameBlockCountAll[threadId] = 0;\n"
     "                const uint32_t badFrameCount = WaveActiveCountBits(true);\n"
     "                if (WaveIsFirstLane())\n"
     "                {\n"
     "                    InterlockedAdd(srt.inoutCounters[0].Frames, badFrameCount);\n"
     "                }\n"
     "            }\n"),
]


def patch_not_zstd_frame_count(text):
    for idx, (old, new) in enumerate(NOT_ZSTD_FRAME_COUNT_PATCHES):
        n = text.count(old)
        if n != 1:
            raise SystemExit("NOT_ZSTD_FRAME_COUNT patch %d: expected 1 match, found %d" % (idx, n))
        text = text.replace(old, new)
    return text


def strip_dxc_pragmas(text):
    return re.sub(r"^#pragma dxc.*$", "", text, flags=re.M)


def patch_byte_buffers(text):
    """Rewrite byte/halfword typed-buffer accesses for the StructuredBuffer<uint32>
    remap, where a bare `buffer[i] = v` would store a full dword (wrong semantics).

    The typed buffers are declared `ZSTDGPU_RW_TYPED_BUFFER(uint32_t, uint8_t|uint16_t)` and
    remapped (in tools/slang_compat.h) to `RWStructuredBuffer<uint32_t>`. The DS HLSL reaches
    them only through two helpers: the stores in `zstdgpu_TypedStoreU8` / `_U16`, and direct
    reads. We patch the store bodies to do masked byte/halfword stores and inject masked
    `zstdgpu_TypedLoadU8`/`_U16` helpers (direct-read rewrite is a separate step).
    """
    masked_u8 = """static void zstdgpu_TypedStoreU8(ZSTDGPU_RW_TYPED_BUFFER(uint32_t, uint8_t) inoutBuffer, uint32_t index, uint32_t value)
{
#ifdef __hlsl_dx_compiler
    uint32_t dw = index >> 2; uint32_t sh = (index & 3) * 8;
    inoutBuffer[dw] = (inoutBuffer[dw] & ~(0xFFu << sh)) | ((value & 0xFFu) << sh);
#else
    ZSTDGPU_ASSERT(value < (1u << 8u));
    inoutBuffer[index] = (uint8_t)value;
#endif
}"""
    masked_u16 = """static void zstdgpu_TypedStoreU16(ZSTDGPU_RW_TYPED_BUFFER(uint32_t, uint16_t) inoutBuffer, uint32_t index, uint32_t value)
{
#ifdef __hlsl_dx_compiler
    uint32_t dw = index >> 2; uint32_t sh = (index & 3) * 8;
    inoutBuffer[dw] = (inoutBuffer[dw] & ~(0xFFFFu << sh)) | ((value & 0xFFFFu) << sh);
#else
    ZSTDGPU_ASSERT(value < (1u << 16u));
    inoutBuffer[index] = (uint16_t)value;
#endif
}"""

    def find_func(txt, fn):
        start = txt.find("static void %s(" % fn)
        if start < 0:
            return None
        end = txt.find("\n}\n", start) + 3
        return start, end

    for fn, masked in (("zstdgpu_TypedStoreU8", masked_u8), ("zstdgpu_TypedStoreU16", masked_u16)):
        span = find_func(text, fn)
        if span:
            s, e = span
            text = text[:s] + masked + text[e:]

    loads = """
static uint32_t zstdgpu_TypedLoadU8(RWStructuredBuffer<uint32_t> inBuffer, uint32_t index)
{
    return (inBuffer[index >> 2] >> ((index & 3) * 8)) & 0xFFu;
}
static uint32_t zstdgpu_TypedLoadU16(RWStructuredBuffer<uint32_t> inBuffer, uint32_t index)
{
    return (inBuffer[index >> 2] >> ((index & 3) * 8)) & 0xFFFFu;
}
static int32_t zstdgpu_TypedLoadI16(RWStructuredBuffer<int32_t> inBuffer, uint32_t index)
{
    uint32_t v = (uint32_t)(inBuffer[index >> 1] >> ((index & 1) * 16)) & 0xFFFFu;
    return (int32_t)(uint32_t)((uint32_t)(v << 16) >> 16);
}
static void zstdgpu_TypedStoreI16(RWStructuredBuffer<int32_t> inoutBuffer, uint32_t index, int32_t value)
{
    uint32_t dw = index >> 1; uint32_t sh = (index & 1) * 16;
    uint32_t v = (uint32_t)value & 0xFFFFu;
    inoutBuffer[dw] = (inoutBuffer[dw] & ~(0xFFFFu << sh)) | (v << sh);
}
"""
    anchor = "static void zstdgpu_TypedStoreU8("
    if anchor in text:
        text = text.replace(anchor, loads.strip() + "\n\n" + anchor, 1)

    # Route direct read/write on the byte/halfword-typed buffers through the masked helpers.
    # Note: DS's `ZSTDGPU_*_TYPED_BUFFER(ShaderType, StorageType)` is `Buffer<ShaderType>` =
    # `RWBuffer<int32_t>` on GPU (see zstdgpu_structs.h), i.e. **int32 element-indexed**; the
    # StorageType (int8/16) is only the CPU-side packed representation. So int16 FseProbs is
    # NOT halfword-indexed on GPU (validated: InitFseTable C1/C2/C3 match a dword-element CPU
    # reference). Only the byte-*stepped* output buffers need masked access.
    I16 = []  # no masked store/load (kept as int32-element access)
    U8 = ["inoutDecompressedHuffmanWeightCount", "inoutDecompressedHuffmanWeights",
          "DecompressedLiterals", "dstData", "srcData", "litBuf",
          "HuffmanWeights", "HuffmanWeightCount"]
    name = re.compile("|".join(sorted((I16 + U8), key=len, reverse=True)))

    # Pass 1: write sites  `[q]name[IDX] = RHS;`  ->  TypedStore(width)([q]name, IDX, RHS);
    # Capture any leading qualifier (e.g. `srt.`) so the store/load sees the whole reference.
    def store_repl(m):
        q, buf, idx, rhs = m.group("q"), m.group("buf"), m.group("idx"), m.group("rhs")
        fn = ("zstdgpu_TypedStoreI16" if buf in I16 else "zstdgpu_TypedStoreU8")
        return "%s(%s%s, %s, %s);" % (fn, q or "", buf, idx.strip(), rhs.strip())
    text = re.sub(r"(?P<q>\b\w+\.)?(?P<buf>\b%s\b)\s*\[\s*(?P<idx>[^\]]+)\s*\]\s*=(?!=)\s*(?P<rhs>[^;]*);"
                  % name.pattern, store_repl, text)

    # Pass 2: all remaining `name[IDX]` are reads  ->  TypedLoad(width)(name, IDX);
    def load_repl(m):
        q, buf, idx = m.group("q"), m.group("buf"), m.group("idx")
        fn = ("zstdgpu_TypedLoadI16" if buf in I16 else "zstdgpu_TypedLoadU8")
        return "%s(%s%s, %s)" % (fn, q or "", buf, idx.strip())
    # skip function-call positions already produced: they read `name,` handled below; we only
    # rewrite bare `name[IDX]` (not preceded by a comma-arg where we already wrapped) -- safe.
    text = re.sub(r"(?P<q>\b\w+\.)?(?P<buf>\b%s\b)\s*\[\s*(?P<idx>[^\]]+)\s*\]" % name.pattern,
                  load_repl, text)

    # The store wrappers above produced TypedStore*(name, IDX, RHS) where a read `name[IDX]` in
    # RHS was already a load by pass 2 (pass 2 ran after). But pass 2 also rewrote the `name` of
    # the store call itself? No -- store call first arg is a bare `name` (no brackets), untouched.

    return text, 2



def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="src", default=None,
                    help="DirectStorage zstdgpu/ dir (default: $SLABITZ_DS_DIR, else the "
                         "vendored third_party/directstorage_zstdgpu)")
    ap.add_argument("--out", dest="dst", required=True, help="scratch output dir")
    a = ap.parse_args(argv)

    src = a.src or os.environ.get("SLABITZ_DS_DIR") or DS_VENDORED
    dst = a.dst
    makedirs(dst)
    makedirs(os.path.join(dst, "srt_headers"))

    for rel in DS_HEADERS:
        s = os.path.join(src, rel)
        if not os.path.exists(s):
            raise SystemExit("missing DirectStorage header: %s (source dir %s)" % (rel, src))
        d = os.path.join(dst, rel)
        text = io.open(s, encoding="utf-8").read()
        if "typedef struct" in text:
            before = len(text)
            text = transform_struct_typedefs(text)
            print("  typedef->struct:", rel, "(%d typedef blobs)" % len(re.findall(r"struct \w+\s*\{", text)))
        if rel == "zstdgpu_lds.h":
            text = strip_dxc_pragmas(text)
            print("  stripped #pragma dxc:", rel)
        if rel == "zstdgpu_structs.h":
            text = patch_hlsl_shift_semantics(text)
            print("  patched HLSL shift-count semantics:", rel, "(%d sites)" % len(HLSL_SHIFT_PATCHES))
            text = patch_for_work_items(text)
            print("  patched FOR_WORK_ITEMS uniform trip count:", rel)
            text = patch_forward_bitbuf(text)
            print("  bounded the forward bit buffer, corrupt flag (T11b):", rel)
        if rel == "zstdgpu_shaders.h":
            text = patch_typed_buffer_types(text)
            print("  typed byte/halfword buffers as native elements:", rel)
            text = patch_match_copy_swizzle(text)
            print("  patched MATCH_COPY swizzle uniform trip count:", rel)
            text = patch_exec_indep(text)
            print("  patched ExecuteSequences independent-sequence load rounds (T24):", rel)
            text = patch_exec_tile(text)
            print("  added batched ExecuteSequences with a literal tile (T24):", rel)
            text = patch_exec_bounds(text)
            print("  patched ExecuteSequences frame bounds (T09):", rel)
            text = patch_no_fcs(text)
            print("  accepted frames without a content size (T10):", rel)
            text = patch_not_zstd_frame_count(text)
            print("  counted rejected frames in Counters.Frames:", rel)
            text = patch_pcb_corrupt(text)
            print("  ParseCompressedBlocks reports corrupt blocks (T11b):", rel)
            text = patch_huf_preinit(text)
            print("  Huffman table setup rejects corrupt weights (T11b):", rel)
        if rel == "zstdgpu_shared_structs.h" or rel.startswith("srt_headers/"):
            text = patch_typed_buffer_types(text)
            print("  typed byte/halfword buffers as native elements:", rel)
            if rel == "zstdgpu_shared_structs.h":
                text = patch_frame_status_codes(text)
                print("  added T09 frame status codes:", rel)
            if rel == "srt_headers/zstdgpu_srt_structs.h":
                text = patch_execute_sequences_srt(text)
                print("  added u32/uint4 output views to ExecuteSequences_SRT:", rel)
                text = patch_seq_srt_counters(text)
                print("  DecompressSequences_SRT counters writable (T11b):", rel)
        io.open(d, "w", encoding="utf-8").write(text)

    print("Wrote ported tree to", dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
