// GPU bitshuffle transpose with narrow-mode detection (T17, T19).
// One 256-thread (8-warp) workgroup per bitshuffle block.
// 4-byte aligned blocks with elemSize <= 4: coalesced 32-bit loads into a per-warp
// groupshared tile, register 32x32 bit transpose per lane, coalesced 32-bit stores.
// Tails, unaligned blocks and u64: one thread per 32-element group (bse_transpose_group).
#include "slang_compat.h"
#include "zstdgpu_shaders.h"
#include "lib/encode.slangh"

groupshared uint32_t gsTile[8u * 1024u]; // 32 KB: one 4 KB tile per warp
groupshared uint32_t gsOrLo[8];
groupshared uint32_t gsOrHi[8];

// Aligned fast path for elemSize 1, 2 or 4. Each warp takes 4 KB tiles (1024 words:
// 32 u32 groups, 64 u16 groups or 128 u8 groups). Coalesced 32-bit loads go to the
// warp's groupshared tile (XOR swizzle: no bank conflicts on the row or column
// side); each lane then reads one 32-word row, packs it into 32 words, transposes it
// in registers and every lane writes its plane words with coalesced 32-bit stores.
// Kept out of main and free of wave intrinsics: slangc wraps loops in functions that
// use wave ops in active-mask tracking and drops the unrolling, which puts a[] in
// local memory (128 B stack frame on sm_89). Returns the first group not done.
uint32_t bse_tiles(StructuredBuffer<uint32_t> inRaw32, RWStructuredBuffer<uint32_t> outTransposed32,
                   uint32_t inDwBase, uint32_t outDwBase, uint32_t planeDw, uint32_t numGroups,
                   uint32_t elemSize, uint32_t lane, uint32_t wid, inout uint32_t orLo BSE_ZZ_PARAM)
{
    const uint32_t groupsPerTile = 128u / elemSize;
    const uint32_t numTiles = numGroups / groupsPerTile;
    const uint32_t sBase = wid * 1024u;
    const uint32_t rBase = sBase + lane * 32u;

    // block-uniform trip count: every thread reaches the barriers
    for (uint32_t tBase = 0u; tBase < numTiles; tBase += 8u)
    {
        const uint32_t tile = tBase + wid;
        const bool active = tile < numTiles;
        if (active)
        {
            const uint32_t inTile = inDwBase + tile * 1024u;
            [unroll]
            for (uint32_t k = 0u; k < 32u; ++k)
            {
#ifdef SBZ_ZIGZAG
                const uint32_t v = zz_encode_word(inRaw32[inTile + k * 32u + lane], elemSize, center);
#else
                const uint32_t v = inRaw32[inTile + k * 32u + lane];
#endif
                if (elemSize == 4u)
                    orLo |= v;
                else if (elemSize == 2u)
                    orLo |= (v & 0xffffu) | (v >> 16u);
                else
                    orLo |= (v & 0xffu) | ((v >> 8u) & 0xffu) | ((v >> 16u) & 0xffu) | (v >> 24u);
                gsTile[sBase + k * 32u + (lane ^ k)] = v;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Row `lane` holds 32 consecutive words: one u32 group, two u16 groups
        // (2*lane, 2*lane+1) or four u8 groups (4*lane .. 4*lane+3).
        uint32_t a[32];
        [unroll]
        for (uint32_t m = 0u; m < 32u; ++m)
            a[m] = 0u;
        if (active)
        {
            if (elemSize == 4u)
            {
                [unroll]
                for (uint32_t m = 0u; m < 32u; ++m)
                    a[m] = gsTile[rBase + (m ^ lane)];
            }
            else if (elemSize == 2u)
            {
                // a[m] = group 2l element m (low half) | group 2l+1 element m (high half)
                [unroll]
                for (uint32_t j = 0u; j < 16u; ++j)
                {
                    const uint32_t x = gsTile[rBase + (j ^ lane)];
                    const uint32_t y = gsTile[rBase + ((16u + j) ^ lane)];
                    a[2u * j] = (x & 0xffffu) | (y << 16u);
                    a[2u * j + 1u] = (x >> 16u) | (y & 0xffff0000u);
                }
            }
            else
            {
                // a[m] byte q = group 4l+q element m
                [unroll]
                for (uint32_t q = 0u; q < 4u; ++q)
                {
                    [unroll]
                    for (uint32_t j = 0u; j < 8u; ++j)
                    {
                        const uint32_t w = gsTile[rBase + ((q * 8u + j) ^ lane)];
                        [unroll]
                        for (uint32_t i = 0u; i < 4u; ++i)
                            a[4u * j + i] |= ((w >> (8u * i)) & 0xffu) << (8u * q);
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (active)
        {
            bu_transpose32(a); // a[p] bit m = old a[m] bit p
            const uint32_t outTile = outDwBase + tile * groupsPerTile;
            if (elemSize == 4u)
            {
                [unroll]
                for (uint32_t p = 0u; p < 32u; ++p)
                    outTransposed32[outTile + p * planeDw + lane] = a[p];
            }
            else if (elemSize == 2u)
            {
                [unroll]
                for (uint32_t p = 0u; p < 16u; ++p)
                {
                    outTransposed32[outTile + p * planeDw + 2u * lane] = a[p];
                    outTransposed32[outTile + p * planeDw + 2u * lane + 1u] = a[16u + p];
                }
            }
            else
            {
                [unroll]
                for (uint32_t p = 0u; p < 8u; ++p)
                {
                    [unroll]
                    for (uint32_t q = 0u; q < 4u; ++q)
                        outTransposed32[outTile + p * planeDw + 4u * lane + q] = a[8u * q + p];
                }
            }
        }
    }
    return numTiles * groupsPerTile;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(StructuredBuffer<uint8_t> inRaw,
          StructuredBuffer<uint32_t> inRaw32,
          RWStructuredBuffer<uint8_t> outTransposed,
          RWStructuredBuffer<uint32_t> outTransposed32,
          RWStructuredBuffer<SbzEncBlockMeta> inoutMeta,
#ifdef SBZ_ZIGZAG
          StructuredBuffer<SbzBlockCenter> inBlockCenters, uint32_t centerCount,
#endif
          uint32_t elemSize, uint32_t narrow, uint32_t numBlocks, uint32_t tgOffset,
          uint2 groupId2 : SV_GroupID, uint32_t t : SV_GroupThreadID)
{
    const uint32_t b = zstdgpu_ConvertTo32BitGroupId(groupId2, tgOffset);
    if (b >= numBlocks)
        return;

    const SbzEncBlockMeta meta = inoutMeta[b];
    const uint32_t blockBytes = meta.blockBytes;
    const uint32_t tailBytes = (meta.flags >> 8u) & 0xffu;

#ifdef SBZ_ZIGZAG
    if ((meta.flags & (SBZ_ENC_BLOCK_SPARSE | SBZ_ENC_BLOCK_RAW)) != 0u) // for SparseShuffle
        return;
    const SbzBlockCenter center = inBlockCenters[b < centerCount ? b : centerCount - 1u];
    if (t < tailBytes / elemSize) // the elements behind the last group of 8 too
        zz_store(outTransposed, meta.outByteOff + blockBytes + t * elemSize, elemSize,
                 zz_encode(zz_load(inRaw, meta.inByteOff + blockBytes + t * elemSize, elemSize),
                           elemSize, center));
#else
    if (t < tailBytes)
        outTransposed[meta.outByteOff + blockBytes + t] = inRaw[meta.inByteOff + blockBytes + t];
#endif

    const uint32_t blockElems = blockBytes / elemSize;
    const uint32_t numGroups = (blockElems + 31u) / 32u;
    const uint32_t planeBytes = blockElems >> 3u;
    const uint32_t lane = t & 31u;
    const uint32_t wid = t >> 5u;

    uint32_t orLo = 0u;
    uint32_t orHi = 0u;
    uint32_t startGroup = 0u;

    // Aligned fast path (elemSize 1, 2 or 4), see bse_tiles.
    if ((meta.inByteOff & 3u) == 0u && (meta.outByteOff & 3u) == 0u &&
        (planeBytes & 3u) == 0u && elemSize <= 4u)
    {
        startGroup = bse_tiles(inRaw32, outTransposed32, meta.inByteOff >> 2u,
                               meta.outByteOff >> 2u, planeBytes >> 2u, numGroups,
                               elemSize, lane, wid, orLo BSE_ZZ_ARG);
    }

    // Remaining groups (the part of a block after its last full tile, blocks whose
    // offsets or plane size are not 4-byte aligned, and u64): one thread per group,
    // register transpose (bse_transpose_group). A warp per group with ballots is
    // latency bound here and made the last block of each frame the critical path.
    for (uint32_t g = startGroup + t; g < numGroups; g += 256u)
    {
        bse_transpose_group(inRaw, outTransposed, meta.inByteOff, meta.outByteOff,
                            blockElems, elemSize, g, orLo, orHi BSE_ZZ_ARG);
    }

    const uint32_t wOrLo = WaveActiveBitOr(orLo);
    const uint32_t wOrHi = WaveActiveBitOr(orHi);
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
