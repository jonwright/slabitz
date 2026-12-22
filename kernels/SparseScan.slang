// Sparse encode, first step: one 256-thread workgroup per block counts the events (the
// elements that are not the background) and decides how the block is stored:
//   sparse   at most maxEvents of 1000 elements are events, and they take no more room
//            than the elements: their offsets and values go to outEvents, not yet shuffled
//   dense    otherwise: BitShuffleEncodeZz transposes it
// Blocks with fewer than SBZ_ENC_MIN_ELEMS entries are flagged SBZ_ENC_BLOCK_RAW.
#include "slang_compat.h"
#include "zstdgpu_shaders.h"
#include "lib/encode.slangh"
#include "lib/sparse.slangh"

groupshared uint32_t gsCount[256]; // events per thread, then events before the thread's
groupshared uint32_t gsLast[256];  // last event + 1 per thread (0: none), then before the thread's
groupshared uint32_t gsTotal;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(StructuredBuffer<uint8_t> inRaw,
          StructuredBuffer<uint32_t> inRaw32,
          RWStructuredBuffer<SbzEncBlockMeta> inoutMeta,
          RWStructuredBuffer<uint8_t> outEvents,
          uint32_t elemSize, uint32_t backgroundLo, uint32_t backgroundHi, uint32_t maxEvents,
          uint32_t eventStride, uint32_t numBlocks, uint32_t tgOffset,
          uint2 groupId2 : SV_GroupID, uint32_t t : SV_GroupThreadID)
{
    const uint32_t b = zstdgpu_ConvertTo32BitGroupId(groupId2, tgOffset);
    if (b >= numBlocks)
        return;

    const SbzEncBlockMeta meta = inoutMeta[b];
    const uint32_t bytes = meta.blockBytes + ((meta.flags >> 8u) & 0xffu);
    const uint32_t elems = bytes / elemSize;
    // not where the block ends inside a word: that word may reach past the caller's buffer
    const bool aligned = (meta.inByteOff & ((elemSize < 4u ? elemSize : 4u) - 1u)) == 0u &&
                         ((meta.inByteOff + bytes) & 3u) == 0u;

    // each thread takes one run of consecutive elements
    const uint32_t run = (elems + 255u) / 256u;
    const uint32_t first = t * run < elems ? t * run : elems;
    const uint32_t end = first + run < elems ? first + run : elems;
    uint32_t count = 0u;
    uint32_t last = 0u;
    for (uint32_t i = first; i < end; ++i)
    {
        const uint2 v = sp_load(inRaw32, inRaw, meta.inByteOff + i * elemSize, elemSize, aligned);
        if (v.x != backgroundLo || v.y != backgroundHi)
        {
            count += 1u;
            last = i + 1u;
        }
    }
    gsCount[t] = count;
    gsLast[t] = last;
    GroupMemoryBarrierWithGroupSync();

    if (t == 0u)
    {
        uint32_t sum = 0u;
        uint32_t at = 0u;
        for (uint32_t k = 0u; k < 256u; ++k)
        {
            const uint32_t c = gsCount[k];
            const uint32_t l = gsLast[k];
            gsCount[k] = sum;
            gsLast[k] = at;
            sum += c;
            if (l != 0u)
                at = l;
        }
        gsTotal = sum;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint32_t n = gsTotal;
    const uint32_t offBytes = sp_offset_bytes(elems);
    const uint32_t rest = n * (offBytes + elemSize);
    const bool sparse = n < elems && rest <= bytes &&
                        uint64_t(n) * 1000u <= uint64_t(elems) * maxEvents;

    if (t == 0u)
    {
        SbzEncBlockMeta m = meta;
        if (sparse)
        {
            const bool raw = n < SBZ_ENC_MIN_ELEMS;
            m.blockBytes = raw ? 0u : rest;
            m.zeroFrom = rest;
            m.flags = SBZ_ENC_BLOCK_SPARSE | (raw ? SBZ_ENC_BLOCK_RAW : 0u) |
                      ((offBytes + elemSize) << 16u);
        }
        else if (elems < SBZ_ENC_MIN_ELEMS)
        {
            m.blockBytes = 0u;
            m.zeroFrom = bytes;
            m.flags = SBZ_ENC_BLOCK_RAW | (elemSize << 16u);
        }
        else
        {
            m.flags = (meta.flags & 0xff00u) | (elemSize << 16u);
        }
        inoutMeta[b] = m;
    }

    if (sparse)
    {
        const uint32_t base = b * eventStride;
        uint32_t k = gsCount[t];
        uint32_t prev = gsLast[t];
        for (uint32_t i = first; i < end; ++i)
        {
            const uint2 v = sp_load(inRaw32, inRaw, meta.inByteOff + i * elemSize, elemSize, aligned);
            if (v.x != backgroundLo || v.y != backgroundHi)
            {
                zz_store(outEvents, base + k * offBytes, offBytes, uint2(i - prev, 0u));
                zz_store(outEvents, base + n * offBytes + k * elemSize, elemSize, v);
                prev = i + 1u;
                k += 1u;
            }
        }
    }
}
