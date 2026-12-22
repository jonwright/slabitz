// Sparse encode, last step: one 256-thread workgroup per block copies the block to its
// place in the output and writes its entry of the block table.
#include "slang_compat.h"
#include "zstdgpu_shaders.h"
#include "lib/encode.slangh"
#include "lib/sparse.slangh"

[shader("compute")]
[numthreads(256, 1, 1)]
void main(StructuredBuffer<uint8_t> inSlots,
          StructuredBuffer<uint8_t> inTransposed,
          StructuredBuffer<SbzEncBlockMeta> inMeta,
          StructuredBuffer<SbzEncSubMeta> inSubMeta,
          StructuredBuffer<uint32_t> inSubSizes,
          StructuredBuffer<uint32_t> inBlockSizes,
          StructuredBuffer<uint32_t> inBlockOffs,
          StructuredBuffer<SbzBlockCenter> inBlockCenters, uint32_t centerCount,
          RWStructuredBuffer<uint8_t> outDst,
          RWStructuredBuffer<SbzSparseBlock> outBlocks,
          RWStructuredBuffer<uint32_t> outOverflow,
          uint32_t elemSize, uint32_t backgroundLo, uint32_t backgroundHi,
          uint32_t blockBytesArg, uint32_t frameBytes, uint32_t blocksPerFrame,
          uint32_t slotStride, uint32_t maxSubs, uint32_t dstCapLo, uint32_t dstCapHi,
          uint32_t numBlocks, uint32_t tgOffset,
          uint2 groupId2 : SV_GroupID, uint32_t t : SV_GroupThreadID)
{
    const uint32_t b = zstdgpu_ConvertTo32BitGroupId(groupId2, tgOffset);
    if (b >= numBlocks)
        return;

    const SbzEncBlockMeta meta = inMeta[b];
    const uint32_t stored = meta.blockBytes != 0u ? meta.blockBytes : meta.zeroFrom;
    const bool isZstd = meta.blockBytes != 0u && inBlockSizes[b] < meta.blockBytes;
    const uint32_t size = isZstd ? inBlockSizes[b] : stored;
    const uint32_t dstOff = inBlockOffs[b];

    if (t == 0u)
    {
        const uint32_t inFrame = (b % blocksPerFrame) * blockBytesArg;
        const uint32_t left = frameBytes - inFrame;
        const bool raw = (meta.flags & SBZ_ENC_BLOCK_RAW) != 0u;
        SbzSparseBlock e;
        e.offsLo = dstOff;
        e.offsHi = 0u;
        e.bytes = size;
        e.elems = (left < blockBytesArg ? left : blockBytesArg) / elemSize;
        e.mode = (isZstd ? SBZ_BLOCK_ZSTD : 0u) | (raw ? 0u : SBZ_BLOCK_BITSHUFFLE);
        if ((meta.flags & SBZ_ENC_BLOCK_SPARSE) != 0u)
        {
            e.mode |= SBZ_BLOCK_SPARSE;
            e.events = stored / ((meta.flags >> 16u) & 0xffu);
            e.backgroundLo = backgroundLo;
            e.backgroundHi = backgroundHi;
        }
        else
        {
            const SbzBlockCenter c = inBlockCenters[b < centerCount ? b : centerCount - 1u];
            const bool zz = !raw && c.zigzag != 0u;
            const uint32_t mask = elemSize < 4u ? (1u << (8u * elemSize)) - 1u : 0xffffffffu;
            e.mode |= zz ? SBZ_BLOCK_ZIGZAG : 0u;
            e.events = 0u;
            e.backgroundLo = zz ? (c.lo & mask) : 0u;
            e.backgroundHi = (zz && elemSize == 8u) ? c.hi : 0u;
        }
        outBlocks[b] = e;
    }

    const uint64_t dstCap = uint64_t(dstCapLo) | (uint64_t(dstCapHi) << 32u);
    if (uint64_t(dstOff) + uint64_t(size) > dstCap)
    {
        if (t == 0u)
            outOverflow[0] = 1u;
        return;
    }

    if (!isZstd)
    {
        for (uint32_t i = t; i < size; i += 256u)
            outDst[dstOff + i] = inTransposed[meta.outByteOff + i];
    }
    else if (meta.totalLits == 1u) // one RLE frame, without sub-blocks (ZstdEncodeBlocks)
    {
        for (uint32_t i = t; i < size; i += 256u)
            outDst[dstOff + i] = inSlots[b * slotStride + i];
    }
    else
    {
        uint32_t dstCur = dstOff;
        for (uint32_t s = 0u; s < meta.numZstdBlocks; ++s)
        {
            const uint32_t sSz = inSubSizes[b * maxSubs + s];
            if (sSz > 0u)
            {
                const uint32_t srcBase = b * slotStride +
                    ((s == 0u) ? 0u : (inSubMeta[b * maxSubs + s].subStart + s * 256u));
                for (uint32_t i = t; i < sSz; i += 256u)
                    outDst[dstCur + i] = inSlots[srcBase + i];
                dstCur += sSz;
            }
        }
    }
}
