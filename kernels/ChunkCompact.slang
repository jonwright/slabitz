// GPU chunk compaction for filter-32008 bitshuffle chunks (T18, T19).
// One 256-thread workgroup per bitshuffle block.
#include "slang_compat.h"
#include "zstdgpu_shaders.h"
#include "lib/lz4_encode.slangh"

[shader("compute")]
[numthreads(256, 1, 1)]
void main(StructuredBuffer<uint8_t> inSlots,
          StructuredBuffer<uint8_t> inTransposed,
          StructuredBuffer<SbzEncBlockMeta> inMeta,
          StructuredBuffer<SbzEncSubMeta> inSubMeta,
          StructuredBuffer<uint32_t> inSubSizes,
          StructuredBuffer<uint32_t> inBlockSizes,
          StructuredBuffer<uint32_t> inBlockOffs,
          RWStructuredBuffer<uint8_t> outDst,
          RWStructuredBuffer<uint64_t> outChunkOffs,
          RWStructuredBuffer<uint32_t> outOverflow,
          uint32_t slotStride, uint32_t blocksPerFrame, uint32_t nframes,
          uint32_t frameBytesLo, uint32_t frameBytesHi, uint32_t blockBytesArg,
          uint32_t dstCapLo, uint32_t dstCapHi, uint32_t maxSubs,
          uint32_t numBlocks, uint32_t tgOffset,
          uint2 groupId2 : SV_GroupID, uint32_t t : SV_GroupThreadID)
{
    const uint32_t b = zstdgpu_ConvertTo32BitGroupId(groupId2, tgOffset);
    if (b >= numBlocks)
        return;

    const SbzEncBlockMeta meta = inMeta[b];
    const uint32_t nb = meta.blockBytes;
    const uint32_t tailBytes = (meta.flags >> 8u) & 0xffu;
    const uint32_t csize = inBlockSizes[b];
    const uint32_t dstOff = inBlockOffs[b];
    const uint32_t frameIdx = b / blocksPerFrame;
    const uint32_t blockInFrame = b % blocksPerFrame;
    const uint32_t hdrLen = (blockInFrame == 0u) ? 12u : 0u;
    const uint32_t blkPart = (nb > 0u) ? (4u + csize) : 0u;
    const uint32_t recSize = hdrLen + blkPart + tailBytes;

    const uint64_t dstCap = uint64_t(dstCapLo) | (uint64_t(dstCapHi) << 32u);
    if (uint64_t(dstOff) + uint64_t(recSize) > dstCap)
    {
        if (t == 0u)
            outOverflow[0] = 1u;
        return;
    }

    if (t == 0u)
    {
        if (blockInFrame == 0u)
        {
            const uint64_t frameBytes = uint64_t(frameBytesLo) | (uint64_t(frameBytesHi) << 32u);
            outChunkOffs[frameIdx] = uint64_t(dstOff);
            chunk_write_be64(outDst, dstOff, frameBytes);
            chunk_write_be32(outDst, dstOff + 8u, blockBytesArg);
        }
        if (b == numBlocks - 1u)
            outChunkOffs[nframes] = uint64_t(dstOff) + uint64_t(recSize);
        if (nb > 0u)
            chunk_write_be32(outDst, dstOff + hdrLen, csize);
    }

    if (nb > 0u)
    {
        if (maxSubs == 0u || meta.totalLits == 1u)
        {
            const uint32_t srcBase = b * slotStride;
            const uint32_t dstBase = dstOff + hdrLen + 4u;
            for (uint32_t i = t; i < csize; i += 256u)
                outDst[dstBase + i] = inSlots[srcBase + i];
        }
        else
        {
            const uint32_t numSubs = meta.numZstdBlocks;
            const uint32_t blkSlotBase = b * slotStride;
            uint32_t dstCur = dstOff + hdrLen + 4u;
            for (uint32_t s = 0u; s < numSubs; ++s)
            {
                const uint32_t sSz = inSubSizes[b * maxSubs + s];
                if (sSz > 0u)
                {
                    const uint32_t srcBase = blkSlotBase +
                        ((s == 0u) ? 0u : (inSubMeta[b * maxSubs + s].subStart + s * 256u));
                    for (uint32_t i = t; i < sSz; i += 256u)
                        outDst[dstCur + i] = inSlots[srcBase + i];
                    dstCur += sSz;
                }
            }
        }
    }

    if (t < tailBytes)
        outDst[dstOff + hdrLen + blkPart + t] = inTransposed[meta.outByteOff + nb + t];
}
