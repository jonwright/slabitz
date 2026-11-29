// GPU bitshuffle transpose with narrow-mode detection (T17, T19).
// One 256-thread (8-warp) workgroup per bitshuffle block.
// Uses coalesced 32-bit loads/stores, WaveActiveBallot transpose, and a 4 KB
// groupshared staging buffer when 4-byte aligned and elemSize <= 4.
#include "slang_compat.h"
#include "zstdgpu_shaders.h"
#include "lib/encode.slangh"

groupshared uint32_t gsOut[1024u]; // 4,096 B (reused for gsOrLo/gsOrHi after tile loop)

[shader("compute")]
[numthreads(256, 1, 1)]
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
    uint32_t startGroup = 0u;

    if ((meta.inByteOff & 3u) == 0u && (meta.outByteOff & 3u) == 0u &&
        (planeBytes & 3u) == 0u && elemSize <= 4u)
    {
        const uint32_t inDwBase = meta.inByteOff >> 2u;
        const uint32_t outDwBase = meta.outByteOff >> 2u;
        const uint32_t planeDw = planeBytes >> 2u;
        uint32_t fullTileGroups = 0u;

        if (elemSize == 4u)
        {
            fullTileGroups = numGroups & ~31u;
            for (uint32_t gTile = 0u; gTile < fullTileGroups; gTile += 32u)
            {
                for (uint32_t r = 0u; r < 4u; ++r)
                {
                    const uint32_t gLocal = wid * 4u + r;
                    const uint32_t v = inRaw32[inDwBase + (gTile + gLocal) * 32u + lane];
                    orLo |= v;
                    for (uint32_t p = 0u; p < 32u; ++p)
                    {
                        const uint32_t pw = WaveActiveBallot(((v >> p) & 1u) != 0u).x;
                        if (lane == 0u)
                            gsOut[p * 32u + gLocal] = pw;
                    }
                }
                GroupMemoryBarrierWithGroupSync();
                for (uint32_t k = 0u; k < 4u; ++k)
                {
                    const uint32_t p = wid * 4u + k;
                    outTransposed32[outDwBase + gTile + lane + p * planeDw] = gsOut[p * 32u + lane];
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }
        else if (elemSize == 2u)
        {
            fullTileGroups = numGroups & ~63u;
            for (uint32_t gTile = 0u; gTile < fullTileGroups; gTile += 64u)
            {
                for (uint32_t r = 0u; r < 4u; ++r)
                {
                    const uint32_t gLocal0 = wid * 8u + r * 2u;
                    const uint32_t w = inRaw32[inDwBase + (gTile + gLocal0) * 16u + lane];
                    orLo |= (w & 0xffffu) | (w >> 16u);
                    const uint32_t w0 = WaveReadLaneAt(w, lane >> 1u);
                    const uint32_t e0 = ((lane & 1u) == 0u) ? (w0 & 0xffffu) : (w0 >> 16u);
                    const uint32_t w1 = WaveReadLaneAt(w, 16u + (lane >> 1u));
                    const uint32_t e1 = ((lane & 1u) == 0u) ? (w1 & 0xffffu) : (w1 >> 16u);
                    for (uint32_t p = 0u; p < 16u; ++p)
                    {
                        const uint32_t pw0 = WaveActiveBallot(((e0 >> p) & 1u) != 0u).x;
                        const uint32_t pw1 = WaveActiveBallot(((e1 >> p) & 1u) != 0u).x;
                        if (lane == 0u)
                        {
                            gsOut[p * 64u + gLocal0] = pw0;
                            gsOut[p * 64u + gLocal0 + 1u] = pw1;
                        }
                    }
                }
                GroupMemoryBarrierWithGroupSync();
                for (uint32_t k = 0u; k < 2u; ++k)
                {
                    const uint32_t p = wid * 2u + k;
                    outTransposed32[outDwBase + gTile + lane + p * planeDw] = gsOut[p * 64u + lane];
                    outTransposed32[outDwBase + gTile + 32u + lane + p * planeDw] = gsOut[p * 64u + 32u + lane];
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }
        else // elemSize == 1u
        {
            fullTileGroups = numGroups & ~31u;
            for (uint32_t gTile = 0u; gTile < fullTileGroups; gTile += 32u)
            {
                const uint32_t gLocal0 = wid * 4u;
                const uint32_t w = inRaw32[inDwBase + (gTile + gLocal0) * 8u + lane];
                orLo |= (w & 0xffu) | ((w >> 8u) & 0xffu) | ((w >> 16u) & 0xffu) | (w >> 24u);
                for (uint32_t q = 0u; q < 4u; ++q)
                {
                    const uint32_t wq = WaveReadLaneAt(w, q * 8u + (lane >> 2u));
                    const uint32_t eq = (wq >> ((lane & 3u) * 8u)) & 0xffu;
                    for (uint32_t p = 0u; p < 8u; ++p)
                    {
                        const uint32_t pw = WaveActiveBallot(((eq >> p) & 1u) != 0u).x;
                        if (lane == 0u)
                            gsOut[p * 32u + gLocal0 + q] = pw;
                    }
                }
                GroupMemoryBarrierWithGroupSync();
                outTransposed32[outDwBase + gTile + lane + wid * planeDw] = gsOut[wid * 32u + lane];
                GroupMemoryBarrierWithGroupSync();
            }
        }

        startGroup = fullTileGroups;
    }

    for (uint32_t g = startGroup + wid; g < numGroups; g += 8u)
    {
        const uint32_t baseElem = g * 32u;
        const uint32_t remElems = blockElems - baseElem;
        const uint32_t validElems = remElems < 32u ? remElems : 32u;
        const uint32_t validBytes = validElems >> 3u; // 1, 2, 3, or 4
        const uint32_t srcBase = meta.inByteOff + baseElem * elemSize;
        const uint32_t dstCol = meta.outByteOff + g * 4u;

        uint32_t lo = 0u;
        uint32_t hi = 0u;
        if (lane < validElems)
        {
            if (elemSize == 1u)
            {
                lo = uint32_t(inRaw[srcBase + lane]);
            }
            else if (elemSize == 2u)
            {
                const uint32_t o = srcBase + lane * 2u;
                lo = uint32_t(inRaw[o]) | (uint32_t(inRaw[o + 1u]) << 8u);
            }
            else if (elemSize == 4u)
            {
                lo = bse_load_u32_le(inRaw, srcBase + lane * 4u);
            }
            else // elemSize == 8u
            {
                const uint32_t o = srcBase + lane * 8u;
                lo = bse_load_u32_le(inRaw, o);
                hi = bse_load_u32_le(inRaw, o + 4u);
            }
        }
        orLo |= lo;
        orHi |= hi;

        const uint32_t nLoPlanes = (elemSize == 8u) ? 32u : (8u * elemSize);
        for (uint32_t p = 0u; p < nLoPlanes; ++p)
        {
            const uint32_t w = WaveActiveBallot(((lo >> p) & 1u) != 0u).x;
            if (lane < validBytes)
                outTransposed[dstCol + p * planeBytes + lane] = uint8_t(w >> (lane * 8u));
        }
        if (elemSize == 8u)
        {
            for (uint32_t p = 0u; p < 32u; ++p)
            {
                const uint32_t w = WaveActiveBallot(((hi >> p) & 1u) != 0u).x;
                if (lane < validBytes)
                    outTransposed[dstCol + (32u + p) * planeBytes + lane] = uint8_t(w >> (lane * 8u));
            }
        }
    }

    const uint32_t wOrLo = WaveActiveBitOr(orLo);
    const uint32_t wOrHi = WaveActiveBitOr(orHi);
    if (lane == 0u)
    {
        gsOut[wid] = wOrLo;
        gsOut[8u + wid] = wOrHi;
    }
    AllMemoryBarrierWithGroupSync();

    if (t == 0u)
    {
        uint32_t totLo = 0u;
        uint32_t totHi = 0u;
        [unroll]
        for (int w = 0; w < 8; ++w)
        {
            totLo |= gsOut[uint32_t(w)];
            totHi |= gsOut[8u + uint32_t(w)];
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
