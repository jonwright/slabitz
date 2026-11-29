// Slang entry for zstdgpu_ShaderEntry_ExecuteSequences (DirectStorage, MIT).
// T20: 1-warp hybrid sequence-batch parallelism inside each compressed block.
// One 32-lane warp per frame (groupId = frameIdx), processing EXEC_BATCH (32) sequences:
//   1. All 32 lanes load and prefix-sum literal and destination offsets in registers.
//   2. Short literals (<= SHORT_LIT_MAX) copy in parallel (1 lane per sequence);
//      long literals use 32-lane zstdgpu_MemCpy_DstSrc / zstdgpu_MemSet.
//   3. Each lane builds its intra-batch match dependency bitmask (uint32_t).
//   4. Ready rounds: short matches (<= SHORT_MATCH_MAX) copy in parallel (1 lane per match);
//      long matches use 32-lane vectorized zstdgpu_MatchCopy.
// T09: blocks marked kzstdgpu_BlockDestOffs_Invalid (ComputeDestBlockOffsets,
// CheckSequenceOffsets) are skipped.
#include "slang_compat.h"

#include "zstdgpu_shaders.h"
#include "srt_headers/zstdgpu_srt_structs.h"

#define EXEC_BATCH 32u
#define SHORT_LIT_MAX 32u
#define SHORT_MATCH_MAX 32u

groupshared uint32_t gsLLen[EXEC_BATCH];
groupshared uint32_t gsMLen[EXEC_BATCH];
groupshared uint32_t gsOffs[EXEC_BATCH];
groupshared uint32_t gsLitBeg[EXEC_BATCH];
groupshared uint32_t gsDstBeg[EXEC_BATCH];
groupshared uint32_t gsMDstBeg[EXEC_BATCH];
groupshared uint32_t gsMDstEnd[EXEC_BATCH];

static void exec_cmp_block(ZSTDGPU_PARAM_INOUT(zstdgpu_ExecuteSequences_SRT) srt,
                           StructuredBuffer<uint8_t> litBuf,
                           uint32_t litOfs,
                           uint32_t litEnd,
                           bool isRle,
                           uint32_t rleSym,
                           uint32_t blockByteBeg,
                           uint32_t blockByteEnd,
                           uint32_t seqOfs,
                           uint32_t seqEnd,
                           uint32_t laneId)
{
    uint32_t litCur = litOfs;
    uint32_t dstCur = blockByteBeg;

    for (uint32_t seqCur = seqOfs; seqCur < seqEnd; seqCur += EXEC_BATCH)
    {
        const uint32_t rem = seqEnd - seqCur;
        const uint32_t count = rem < EXEC_BATCH ? rem : EXEC_BATCH;
        const bool active = laneId < count;

        // 1. Load batch and compute literal/destination prefix sums in registers.
        const uint32_t sIdx = seqCur + laneId;
        const uint32_t ll = active ? srt.inDecompressedSequenceLLen[sIdx] : 0u;
        const uint32_t ml = active ? srt.inDecompressedSequenceMLen[sIdx] : 0u;
        const uint32_t off = active ? srt.inDecompressedSequenceOffs[sIdx] : 0u;
        const uint32_t litRel = WavePrefixSum(ll);
        const uint32_t dstRel = WavePrefixSum(ll + ml);
        const uint32_t batchLit = WaveActiveSum(ll);
        const uint32_t batchDst = WaveActiveSum(ll + ml);

        const uint32_t dBeg = dstCur + dstRel;
        const uint32_t lBeg = litCur + litRel;
        const uint32_t mBeg = zstdgpu_MinU32(dBeg + ll, blockByteEnd);
        const uint32_t mEnd = zstdgpu_MinU32(mBeg + ml, blockByteEnd);
        const uint32_t copyLen = mEnd - mBeg;

        gsLLen[laneId] = ll;
        gsMLen[laneId] = ml;
        gsOffs[laneId] = off;
        gsLitBeg[laneId] = lBeg;
        gsDstBeg[laneId] = dBeg;
        gsMDstBeg[laneId] = mBeg;
        gsMDstEnd[laneId] = mEnd;
        GroupMemoryBarrierWithGroupSync();

        // 2. Literal copy: 1 lane per short literal, 32 lanes per long literal.
        if (batchLit > 0u)
        {
            const uint32_t lCopy = active
                ? zstdgpu_MinU32(blockByteEnd - zstdgpu_MinU32(dBeg, blockByteEnd), ll)
                : 0u;
            if (lCopy > 0u && lCopy <= SHORT_LIT_MAX)
            {
                if (isRle)
                {
                    for (uint32_t b = 0u; b < lCopy; ++b)
                    {
                        zstdgpu_TypedStoreU8(srt.inoutUnCompressedFramesData, dBeg + b, rleSym);
                    }
                }
                else
                {
                    for (uint32_t b = 0u; b < lCopy; ++b)
                    {
                        zstdgpu_TypedStoreU8(srt.inoutUnCompressedFramesData, dBeg + b, litBuf[lBeg + b]);
                    }
                }
            }

            uint32_t longLitMask = WaveActiveBallot(lCopy > SHORT_LIT_MAX).x;
            while (longLitMask != 0u)
            {
                const uint32_t k = firstbitlow(longLitMask);
                longLitMask &= longLitMask - 1u;
                uint32_t d = gsDstBeg[k];
                const uint32_t llen = gsLLen[k];
                if (isRle)
                {
                    zstdgpu_MemSet(srt.inoutUnCompressedFramesData, d, rleSym, llen, blockByteEnd);
                }
                else
                {
                    uint32_t l = gsLitBeg[k];
                    zstdgpu_MemCpy_DstSrc(srt.inoutUnCompressedFramesData,
                                          srt.inoutUnCompressedFramesData32,
                                          d, litBuf, l, llen, blockByteEnd);
                }
            }
        }

        // 3. Build intra-batch match dependency bitmask.
        const bool hasMatch = active && (copyLen > 0u);
        uint32_t depMask = 0u;
        if (hasMatch)
        {
            const uint32_t mSrcBeg = (mBeg >= off) ? (mBeg - off) : 0u;
            const uint32_t mSrcReadEnd = zstdgpu_MinU32(mSrcBeg + copyLen, mBeg);
            if (mSrcReadEnd > dstCur)
            {
                for (uint32_t j = 0u; j < laneId; ++j)
                {
                    const uint32_t jBeg = gsMDstBeg[j];
                    const uint32_t jEnd = gsMDstEnd[j];
                    if (jEnd > jBeg && jEnd > mSrcBeg && jBeg < mSrcReadEnd)
                    {
                        depMask |= (1u << j);
                    }
                }
            }
        }

        uint32_t todoMask = WaveActiveBallot(hasMatch).x;
        uint32_t doneMask = 0u;

        // 4. Execute independent ready matches in parallel rounds (zero barriers).
        while (todoMask != 0u)
        {
            const bool isReady = (((todoMask >> laneId) & 1u) != 0u) && ((depMask & ~doneMask) == 0u);
            const uint32_t readyMask = WaveActiveBallot(isReady).x;

            if (isReady && copyLen <= SHORT_MATCH_MAX)
            {
                for (uint32_t b = 0u; b < copyLen; ++b)
                {
                    zstdgpu_TypedStoreU8(srt.inoutUnCompressedFramesData, mBeg + b,
                                         srt.inoutUnCompressedFramesData[mBeg + b - off]);
                }
            }

            uint32_t longMask = WaveActiveBallot(isReady && copyLen > SHORT_MATCH_MAX).x;
            while (longMask != 0u)
            {
                const uint32_t k = firstbitlow(longMask);
                longMask &= longMask - 1u;
                uint32_t mDst = gsMDstBeg[k];
                zstdgpu_Sequence seq;
                seq.llen = 0u;
                seq.mlen = gsMLen[k];
                seq.offs = gsOffs[k];
                zstdgpu_MatchCopy(srt.inoutUnCompressedFramesData,
                                  srt.inoutUnCompressedFramesData32,
                                  srt.inoutUnCompressedFramesData16,
                                  mDst, seq, blockByteEnd);
            }

            doneMask |= readyMask;
            todoMask &= ~readyMask;
        }

        litCur += batchLit;
        dstCur += batchDst;
    }

    // 5. Copy remaining trailing literals (or all literals if seqOfs == seqEnd).
    const uint32_t remLit = litEnd - litCur;
    if (remLit > 0u)
    {
        uint32_t d = dstCur;
        if (isRle)
        {
            zstdgpu_MemSet(srt.inoutUnCompressedFramesData, d, rleSym, remLit, blockByteEnd);
        }
        else
        {
            uint32_t l = litCur;
            zstdgpu_MemCpy_DstSrc(srt.inoutUnCompressedFramesData,
                                  srt.inoutUnCompressedFramesData32,
                                  d, litBuf, l, remLit, blockByteEnd);
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void main(StructuredBuffer<uint8_t> inCompressedData,
          StructuredBuffer<uint8_t> inDecompressedLiterals,
          RWStructuredBuffer<uint8_t> inoutUnCompressedFramesData,
          RWStructuredBuffer<uint32_t> inoutUnCompressedFramesData32,
          RWStructuredBuffer<uint4> inoutUnCompressedFramesData16,
          StructuredBuffer<zstdgpu_Counters> inCounters,
          StructuredBuffer<uint32_t> inPerFrameBlockCountCMP,
          StructuredBuffer<uint32_t> inBlockSizePrefix,
          StructuredBuffer<uint32_t> inBlockDestOffs,
          StructuredBuffer<uint32_t> inDecompressedSequenceLLen,
          StructuredBuffer<uint32_t> inDecompressedSequenceMLen,
          StructuredBuffer<uint32_t> inDecompressedSequenceOffs,
          StructuredBuffer<uint32_t> inGlobalBlockIndexPerCmpBlock,
          StructuredBuffer<uint32_t> inPerSeqStreamSeqStart,
          StructuredBuffer<zstdgpu_CompressedBlockData> inCompressedBlocks,
          uint32_t litCapacity, uint32_t seqCapacity,
          uint2 groupId2 : SV_GroupID, uint32_t i : SV_GroupThreadID)
{
    if ((inCounters[0].Frames_RequestTooLarge & 2u) != 0u ||
        inCounters[0].HUF_Streams_DecodedBytes > litCapacity ||
        inCounters[0].Seq_Streams_DecodedItems > seqCapacity)
        return;

    if (i >= WaveGetLaneCount())
        return;

    const uint32_t frameCnt = inCounters[0].Frames;
    const uint32_t frameIdx = zstdgpu_ConvertTo32BitGroupId(groupId2, 0);
    if (frameIdx >= frameCnt)
        return;

    zstdgpu_ExecuteSequences_SRT srt;
    srt.inCompressedData                = inCompressedData;
    srt.inDecompressedLiterals          = inDecompressedLiterals;
    srt.inoutUnCompressedFramesData     = inoutUnCompressedFramesData;
    srt.inoutUnCompressedFramesData32   = inoutUnCompressedFramesData32;
    srt.inoutUnCompressedFramesData16   = inoutUnCompressedFramesData16;
    srt.inCounters                      = inCounters;
    srt.inPerFrameBlockCountCMP         = inPerFrameBlockCountCMP;
    srt.inBlockSizePrefix               = inBlockSizePrefix;
    srt.inBlockDestOffs                 = inBlockDestOffs;
    srt.inDecompressedSequenceLLen      = inDecompressedSequenceLLen;
    srt.inDecompressedSequenceMLen      = inDecompressedSequenceMLen;
    srt.inDecompressedSequenceOffs      = inDecompressedSequenceOffs;
    srt.inGlobalBlockIndexPerCmpBlock   = inGlobalBlockIndexPerCmpBlock;
    srt.inPerSeqStreamSeqStart          = inPerSeqStreamSeqStart;
    srt.inCompressedBlocks              = inCompressedBlocks;

    const uint32_t seqStreamCnt = inCounters[0].Seq_Streams;
    const uint32_t cmpBlockBeg = inPerFrameBlockCountCMP[frameIdx];
    const uint32_t cmpBlockEnd = (frameIdx + 1u < frameCnt)
                               ? inPerFrameBlockCountCMP[frameIdx + 1u]
                               : inCounters[0].Blocks_CMP;

    for (uint32_t cmpBlockIdx = cmpBlockBeg; cmpBlockIdx < cmpBlockEnd; ++cmpBlockIdx)
    {
        const uint32_t blockIdx = inGlobalBlockIndexPerCmpBlock[cmpBlockIdx];
        uint32_t blockOfs = 0u;
        if (blockIdx > 0u)
        {
            blockOfs = inBlockSizePrefix[blockIdx - 1u];
        }
        const uint32_t blockSize = inBlockSizePrefix[blockIdx] - blockOfs;
        const uint32_t blockByteBeg = inBlockDestOffs[blockIdx];
        const uint32_t blockByteEnd = blockByteBeg + blockSize;
        if (blockByteBeg == kzstdgpu_BlockDestOffs_Invalid)
        {
            continue;
        }

        const zstdgpu_OffsetAndSize literal = inCompressedBlocks[cmpBlockIdx].literal;
        const uint32_t seqStreamIdx = inCompressedBlocks[cmpBlockIdx].seqStreamIndex;

        uint32_t seqOfs = 0u;
        uint32_t seqEnd = 0u;
        if (seqStreamIdx != ~0u)
        {
            seqOfs = inPerSeqStreamSeqStart[seqStreamIdx];
            if (seqStreamIdx + 1u == seqStreamCnt)
            {
                seqEnd = inCounters[0].Seq_Streams_DecodedItems;
            }
            else
            {
                seqEnd = inPerSeqStreamSeqStart[seqStreamIdx + 1u];
            }
        }

        const uint32_t litType = WaveReadLaneFirst(zstdgpu_DecodeLitType(literal.size));
        const uint32_t litSize = zstdgpu_DecodeLitSize(literal.size);
        const uint32_t litOffs = literal.offs;

        if (zstdgpu_IsLitTypeCmp(litType) != 0u)
        {
            exec_cmp_block(srt, inDecompressedLiterals, litOffs, litOffs + litSize,
                           false, 0u, blockByteBeg, blockByteEnd, seqOfs, seqEnd, i);
        }
        else if (zstdgpu_IsLitTypeRaw(litType) != 0u)
        {
            exec_cmp_block(srt, inCompressedData, litOffs, litOffs + litSize,
                           false, 0u, blockByteBeg, blockByteEnd, seqOfs, seqEnd, i);
        }
        else if (zstdgpu_IsLitTypeRle(litType) != 0u)
        {
            exec_cmp_block(srt, inCompressedData, 0u, litSize,
                           true, litOffs, blockByteBeg, blockByteEnd, seqOfs, seqEnd, i);
        }
    }
}
