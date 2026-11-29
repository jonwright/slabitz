// GPU LZ4 block encoder matching pac_emit_lz4 byte for byte (T18).
// One 32-thread warp per bitshuffle block.
#include "slang_compat.h"
#include "zstdgpu_shaders.h"
#include "lib/lz4_encode.slangh"

[shader("compute")]
[numthreads(32, 1, 1)]
void main(StructuredBuffer<uint8_t> inTransposed,
          StructuredBuffer<SbzEncBlockMeta> inMeta,
          StructuredBuffer<SbzEncSeq> inSeqs,
          RWStructuredBuffer<uint8_t> outSlots,
          RWStructuredBuffer<uint32_t> outBlockSizes,
          RWStructuredBuffer<uint32_t> outRecSizes,
          uint32_t seqStride, uint32_t slotStride, uint32_t blocksPerFrame,
          uint32_t numBlocks, uint32_t tgOffset,
          uint2 groupId2 : SV_GroupID, uint32_t t : SV_GroupThreadID)
{
    const uint32_t b = zstdgpu_ConvertTo32BitGroupId(groupId2, tgOffset);
    if (b >= numBlocks)
        return;

    const SbzEncBlockMeta meta = inMeta[b];
    const uint32_t nb = meta.blockBytes;
    const uint32_t tailBytes = (meta.flags >> 8u) & 0xffu;

    uint32_t csize = 0u;
    if (nb > 0u)
    {
        csize = lz4_encode_block_warp(inTransposed, meta.outByteOff, nb,
                                      inSeqs, b * seqStride, meta.seqCount,
                                      outSlots, b * slotStride, t);
    }

    if (t == 0u)
    {
        const uint32_t hdr = ((b % blocksPerFrame) == 0u) ? 12u : 0u;
        const uint32_t blkPart = (nb > 0u) ? (4u + csize) : 0u;
        outBlockSizes[b] = csize;
        outRecSizes[b] = hdr + blkPart + tailBytes;
    }
}
