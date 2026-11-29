// GPU bitshuffle transpose with narrow-mode detection (T17).
// One 256-thread workgroup per bitshuffle block (plus optional trailing tail bytes).
#include "slang_compat.h"
#include "zstdgpu_shaders.h"
#include "lib/encode.slangh"

groupshared uint32_t gsOrLo[8];
groupshared uint32_t gsOrHi[8];

[shader("compute")]
[numthreads(256, 1, 1)]
void main(StructuredBuffer<uint8_t> inRaw,
          RWStructuredBuffer<uint8_t> outTransposed,
          RWStructuredBuffer<SbzEncBlockMeta> inoutMeta,
          uint32_t elemSize, uint32_t narrow, uint32_t numBlocks, uint32_t tgOffset,
          uint2 groupId2 : SV_GroupID, uint32_t t : SV_GroupThreadID)
{
    const uint32_t b = zstdgpu_ConvertTo32BitGroupId(groupId2, tgOffset);
    if (b >= numBlocks)
        return;

    const SbzEncBlockMeta meta = inoutMeta[b];
    const uint32_t blockBytes = meta.blockBytes;
    const uint32_t tailBytes = (meta.flags >> 8u) & 0xffu;

    if (t < tailBytes)
        outTransposed[meta.outByteOff + blockBytes + t] = inRaw[meta.inByteOff + blockBytes + t];

    const uint32_t blockElems = blockBytes / elemSize;
    const uint32_t numGroups = (blockElems + 31u) / 32u;

    uint32_t orLo = 0u;
    uint32_t orHi = 0u;
    for (uint32_t g = t; g < numGroups; g += 256u)
    {
        bse_transpose_group(inRaw, outTransposed, meta.inByteOff, meta.outByteOff,
                            blockElems, elemSize, g, orLo, orHi);
    }

    const uint32_t wOrLo = WaveActiveBitOr(orLo);
    const uint32_t wOrHi = WaveActiveBitOr(orHi);
    const uint32_t lane = t & 31u;
    const uint32_t wid = t >> 5u;
    if (lane == 0u)
    {
        gsOrLo[wid] = wOrLo;
        gsOrHi[wid] = wOrHi;
    }
    AllMemoryBarrierWithGroupSync();

    if (t == 0u)
    {
        uint32_t totLo = 0u;
        uint32_t totHi = 0u;
        [unroll]
        for (int w = 0; w < 8; ++w)
        {
            totLo |= gsOrLo[w];
            totHi |= gsOrHi[w];
        }

        uint32_t keep = elemSize;
        if (narrow != 0u && elemSize > 1u)
        {
            if (elemSize == 8u && totHi != 0u)
                keep = 8u;
            else if ((totLo >> 16u) != 0u)
                keep = 4u;
            else if ((totLo >> 8u) != 0u)
                keep = 2u;
            else
                keep = 1u;
        }

        inoutMeta[b].zeroFrom = blockElems * keep;
        inoutMeta[b].flags = (meta.flags & 0xffffff00u) | ((keep < elemSize) ? 1u : 0u);
    }
}
