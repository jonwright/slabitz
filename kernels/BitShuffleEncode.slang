// GPU bitshuffle transpose with narrow-mode detection (T17, T19).
// One 128-thread (4-warp) workgroup per bitshuffle block.
// Uses coalesced 32-bit loads/stores and a 16 KB groupshared tile for 32-group batches
// when 4-byte aligned and elemSize <= 4.
#include "slang_compat.h"
#include "zstdgpu_shaders.h"
#include "lib/encode.slangh"

groupshared uint32_t gsTile[4u * 1024u]; // 16,384 B (reused for gsOrLo/gsOrHi after tile loop)

[shader("compute")]
[numthreads(128, 1, 1)]
void main(StructuredBuffer<uint8_t> inRaw,
          StructuredBuffer<uint32_t> inRaw32,
          RWStructuredBuffer<uint8_t> outTransposed,
          RWStructuredBuffer<uint32_t> outTransposed32,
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
    const uint32_t planeBytes = blockElems >> 3u;
    const uint32_t lane = t & 31u;
    const uint32_t wid = t >> 5u;

    uint32_t orLo = 0u;
    uint32_t orHi = 0u;

    if ((meta.inByteOff & 3u) == 0u && (meta.outByteOff & 3u) == 0u &&
        (planeBytes & 3u) == 0u && elemSize <= 4u)
    {
        const uint32_t fullTileGroups = numGroups & ~31u;
        const uint32_t inDwBase = meta.inByteOff >> 2u;
        const uint32_t outDwBase = meta.outByteOff >> 2u;
        const uint32_t planeDw = planeBytes >> 2u;
        const uint32_t tileBase = wid * 1024u;

        for (uint32_t gTile = 0u; gTile < fullTileGroups; gTile += 128u)
        {
            const uint32_t gBase = gTile + wid * 32u;
            const bool active = (gBase < fullTileGroups);

            if (elemSize == 4u)
            {
                if (active)
                {
                    const uint32_t srcOff = inDwBase + gBase * 32u;
                    for (uint32_t k = 0u; k < 32u; ++k)
                    {
                        const uint32_t w = inRaw32[srcOff + k * 32u + lane];
                        orLo |= w;
                        gsTile[tileBase + k * 32u + (lane ^ k)] = w;
                    }
                }
                GroupMemoryBarrierWithGroupSync();
                if (active)
                {
                    uint32_t aLo[32];
                    for (uint32_t m = 0u; m < 32u; ++m)
                        aLo[m] = gsTile[tileBase + lane * 32u + (m ^ lane)];
                    bu_transpose32(aLo);
                    const uint32_t dstOff = outDwBase + gBase + lane;
                    for (uint32_t p = 0u; p < 32u; ++p)
                        outTransposed32[dstOff + p * planeDw] = aLo[p];
                }
                GroupMemoryBarrierWithGroupSync();
            }
            else if (elemSize == 2u)
            {
                if (active)
                {
                    const uint32_t srcOff = inDwBase + gBase * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k)
                    {
                        const uint32_t idx = k * 32u + lane;
                        const uint32_t w = inRaw32[srcOff + idx];
                        orLo |= (w & 0xffffu) | (w >> 16u);
                        const uint32_t g = idx >> 4u;
                        const uint32_t j = idx & 15u;
                        gsTile[tileBase + g * 32u + (j ^ g)] = w;
                    }
                }
                GroupMemoryBarrierWithGroupSync();
                if (active)
                {
                    uint32_t aLo[32];
                    for (uint32_t j = 0u; j < 16u; ++j)
                    {
                        const uint32_t w = gsTile[tileBase + lane * 32u + (j ^ lane)];
                        aLo[2u * j] = w & 0xffffu;
                        aLo[2u * j + 1u] = w >> 16u;
                    }
                    bu_transpose32(aLo);
                    const uint32_t dstOff = outDwBase + gBase + lane;
                    for (uint32_t p = 0u; p < 16u; ++p)
                        outTransposed32[dstOff + p * planeDw] = aLo[p];
                }
                GroupMemoryBarrierWithGroupSync();
            }
            else // elemSize == 1u
            {
                if (active)
                {
                    const uint32_t srcOff = inDwBase + gBase * 8u;
                    for (uint32_t k = 0u; k < 8u; ++k)
                    {
                        const uint32_t idx = k * 32u + lane;
                        const uint32_t w = inRaw32[srcOff + idx];
                        orLo |= (w & 0xffu) | ((w >> 8u) & 0xffu) | ((w >> 16u) & 0xffu) | (w >> 24u);
                        const uint32_t g = idx >> 3u;
                        const uint32_t j = idx & 7u;
                        gsTile[tileBase + g * 32u + (j ^ g)] = w;
                    }
                }
                GroupMemoryBarrierWithGroupSync();
                if (active)
                {
                    uint32_t aLo[32];
                    for (uint32_t j = 0u; j < 8u; ++j)
                    {
                        const uint32_t w = gsTile[tileBase + lane * 32u + (j ^ lane)];
                        aLo[4u * j] = w & 0xffu;
                        aLo[4u * j + 1u] = (w >> 8u) & 0xffu;
                        aLo[4u * j + 2u] = (w >> 16u) & 0xffu;
                        aLo[4u * j + 3u] = w >> 24u;
                    }
                    bu_transpose32(aLo);
                    const uint32_t dstOff = outDwBase + gBase + lane;
                    for (uint32_t p = 0u; p < 8u; ++p)
                        outTransposed32[dstOff + p * planeDw] = aLo[p];
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }

        for (uint32_t g = fullTileGroups + t; g < numGroups; g += 128u)
        {
            bse_transpose_group(inRaw, outTransposed, meta.inByteOff, meta.outByteOff,
                                blockElems, elemSize, g, orLo, orHi);
        }
    }
    else
    {
        for (uint32_t g = t; g < numGroups; g += 128u)
        {
            bse_transpose_group(inRaw, outTransposed, meta.inByteOff, meta.outByteOff,
                                blockElems, elemSize, g, orLo, orHi);
        }
    }

    const uint32_t wOrLo = WaveActiveBitOr(orLo);
    const uint32_t wOrHi = WaveActiveBitOr(orHi);
    if (lane == 0u)
    {
        gsTile[wid] = wOrLo;
        gsTile[4u + wid] = wOrHi;
    }
    AllMemoryBarrierWithGroupSync();

    if (t == 0u)
    {
        uint32_t totLo = 0u;
        uint32_t totHi = 0u;
        [unroll]
        for (int w = 0; w < 4; ++w)
        {
            totLo |= gsTile[uint32_t(w)];
            totHi |= gsTile[4u + uint32_t(w)];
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
