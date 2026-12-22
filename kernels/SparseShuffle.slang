// Sparse encode, after SparseScan and BitShuffleEncodeZz: one 256-thread workgroup per
// block finishes what the parse reads in outTransposed.
//   sparse   the offsets and the values, each bitshuffled, each with its last n % 8 as
//            they are. Every bit plane of the block is n / 8 bytes, so that the parse
//            treats it as a block of (offset + value)-byte elements.
//   dense    the up to 7 last elements become part of the block
//   raw      copied
#include "slang_compat.h"
#include "zstdgpu_shaders.h"
#include "lib/encode.slangh"
#include "lib/sparse.slangh"

[shader("compute")]
[numthreads(256, 1, 1)]
void main(StructuredBuffer<uint8_t> inRaw,
          StructuredBuffer<uint8_t> inEvents,
          RWStructuredBuffer<uint8_t> outTransposed,
          RWStructuredBuffer<SbzEncBlockMeta> inoutMeta,
          uint32_t elemSize, uint32_t eventStride, uint32_t numBlocks, uint32_t tgOffset,
          uint2 groupId2 : SV_GroupID, uint32_t t : SV_GroupThreadID)
{
    const uint32_t b = zstdgpu_ConvertTo32BitGroupId(groupId2, tgOffset);
    if (b >= numBlocks)
        return;

    const SbzEncBlockMeta meta = inoutMeta[b];
    const uint32_t src = b * eventStride;
    const uint32_t dst = meta.outByteOff;
    if ((meta.flags & SBZ_ENC_BLOCK_RAW) != 0u)
    {
        const bool sparse = (meta.flags & SBZ_ENC_BLOCK_SPARSE) != 0u;
        for (uint32_t i = t; i < meta.zeroFrom; i += 256u)
            outTransposed[dst + i] = sparse ? inEvents[src + i] : inRaw[meta.inByteOff + i];
        return;
    }
    if ((meta.flags & SBZ_ENC_BLOCK_SPARSE) == 0u)
    {
        const uint32_t tailBytes = (meta.flags >> 8u) & 0xffu;
        if (t == 0u && tailBytes != 0u)
        {
            inoutMeta[b].blockBytes = meta.blockBytes + tailBytes;
            inoutMeta[b].zeroFrom = meta.blockBytes + tailBytes;
            inoutMeta[b].flags = meta.flags & 0xffff00ffu;
        }
        return;
    }

    const uint32_t entry = (meta.flags >> 16u) & 0xffu;
    const uint32_t offBytes = entry - elemSize;
    const uint32_t n = meta.blockBytes / entry;
    const uint32_t n8 = n & ~7u;
    const uint32_t groups = (n8 + 31u) / 32u;
    uint32_t orLo = 0u;
    uint32_t orHi = 0u;
    for (uint32_t g = t; g < groups; g += 256u)
    {
        bse_transpose_group(inEvents, outTransposed, src, dst, n8, offBytes, g, orLo, orHi);
        bse_transpose_group(inEvents, outTransposed, src + n * offBytes, dst + n * offBytes, n8,
                            elemSize, g, orLo, orHi);
    }
    if (t < (n - n8) * offBytes)
        outTransposed[dst + n8 * offBytes + t] = inEvents[src + n8 * offBytes + t];
    if (t < (n - n8) * elemSize)
        outTransposed[dst + n * offBytes + n8 * elemSize + t] =
            inEvents[src + n * offBytes + n8 * elemSize + t];
}
