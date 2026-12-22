// Sparse decode, after the zstd frames: one 256-thread workgroup per job writes to the
// output
//   a sparse block   the background, then the events at their places
//   elements         that were not bitshuffled: a whole block, or the up to 7 last ones
//                    of a dense block (the unshuffle kernels do the rest)
// The host launches it once for the jobs that read decoded frames and once for those
// that read the input. An event outside its block sets the chunk's status and is not
// written.
#include "slang_compat.h"
#include "zstdgpu_shaders.h"
#include "lib/sparse.slangh"

struct SbzExpandJob
{
    uint32_t src;    // byte offset in the source
    uint32_t dst;    // byte offset in the output
    uint32_t elems;  // to write
    uint32_t events; // of a sparse block
    uint32_t bgLo, bgHi;
    uint32_t mode;   // SBZ_BLOCK_*
    uint32_t chunk;
};

groupshared uint32_t gsPlanes[96u * 8u]; // 32 bits of each bit plane per warp: 256 events
groupshared uint32_t gsGaps[8];

void sp_store(RWStructuredBuffer<uint8_t> buf8, RWStructuredBuffer<uint32_t> buf32, uint32_t at,
              uint32_t elemSize, uint2 v)
{
    if (elemSize >= 4u && (at & 3u) == 0u)
    {
        buf32[at >> 2u] = v.x;
        if (elemSize == 8u)
            buf32[(at >> 2u) + 1u] = v.y;
    }
    else
    {
        zz_store(buf8, at, elemSize, v);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(StructuredBuffer<uint8_t> inUnCompressedFramesData, // or the input
          StructuredBuffer<SbzExpandJob> inExpandJobs,
          RWStructuredBuffer<uint8_t> inoutBshufOutput,
          RWStructuredBuffer<uint32_t> inoutBshufOutput32,
          RWStructuredBuffer<uint32_t> inoutStatus,
          uint32_t elemSize, uint32_t jobCount, uint32_t tgOffset,
          uint2 groupId2 : SV_GroupID, uint32_t t : SV_GroupThreadID)
{
    const uint32_t j = zstdgpu_ConvertTo32BitGroupId(groupId2, tgOffset);
    if (j >= jobCount)
        return;
    const SbzExpandJob job = inExpandJobs[j];
    SbzBlockCenter center;
    center.lo = job.bgLo;
    center.hi = job.bgHi;
    center.zigzag = job.mode & SBZ_BLOCK_ZIGZAG;
    center.reserved = 0u;

    if ((job.mode & SBZ_BLOCK_SPARSE) == 0u)
    {
        for (uint32_t i = t; i < job.elems; i += 256u)
            sp_store(inoutBshufOutput, inoutBshufOutput32, job.dst + i * elemSize, elemSize,
                     zz_decode(zz_load(inUnCompressedFramesData, job.src + i * elemSize, elemSize),
                               elemSize, center));
        return;
    }

    // the background
    const uint32_t outBytes = job.elems * elemSize;
    if (((job.dst | outBytes) & 3u) == 0u)
    {
        uint32_t w0 = job.bgLo;
        if (elemSize == 1u)
            w0 *= 0x01010101u;
        else if (elemSize == 2u)
            w0 *= 0x00010001u;
        const uint32_t w1 = elemSize == 8u ? job.bgHi : w0;
        for (uint32_t i = t; i < outBytes / 4u; i += 256u)
            inoutBshufOutput32[(job.dst >> 2u) + i] = (i & 1u) != 0u ? w1 : w0;
    }
    else
    {
        for (uint32_t i = t; i < job.elems; i += 256u)
            zz_store(inoutBshufOutput, job.dst + i * elemSize, elemSize, uint2(job.bgLo, job.bgHi));
    }
    AllMemoryBarrierWithGroupSync();

    // the events, 256 at a time
    const uint32_t n = job.events;
    const uint32_t offBytes = sp_offset_bytes(job.elems);
    const uint32_t values = job.src + n * offBytes;
    const uint32_t n8 = (job.mode & SBZ_BLOCK_BITSHUFFLE) != 0u ? (n & ~7u) : 0u;
    const uint32_t planeBytes = n8 / 8u;
    const uint32_t offPlanes = 8u * offBytes;
    const uint32_t planes = offPlanes + 8u * elemSize;
    const uint32_t lane = t & 31u;
    const uint32_t wid = t >> 5u;
    const uint32_t steps = (n + 255u) / 256u; // the same on every thread: wave operations below
    uint32_t before = 0u; // background elements before this step's events, at most elems
    for (uint32_t s = 0u; s < steps; ++s)
    {
        for (uint32_t q = t; q < planes * 8u; q += 256u)
        {
            const uint32_t p = q / 8u;
            const uint32_t at = s * 32u + (q % 8u) * 4u; // in the plane
            const uint32_t base = p < offPlanes ? job.src + p * planeBytes
                                                : values + (p - offPlanes) * planeBytes;
            uint32_t w = 0u;
            for (uint32_t k = 0u; k < 4u; ++k)
            {
                if (at + k < planeBytes)
                    w |= uint32_t(inUnCompressedFramesData[base + at + k]) << (8u * k);
            }
            gsPlanes[q] = w;
        }
        GroupMemoryBarrierWithGroupSync();

        const uint32_t e = s * 256u + t;
        uint32_t gap = 0u;
        uint2 v = uint2(0u, 0u);
        if (e < n8)
        {
            for (uint32_t p = 0u; p < offPlanes; ++p)
                gap |= ((gsPlanes[p * 8u + wid] >> lane) & 1u) << p;
            for (uint32_t p = 0u; p < 8u * elemSize; ++p)
            {
                const uint32_t bit = (gsPlanes[(offPlanes + p) * 8u + wid] >> lane) & 1u;
                if (p < 32u)
                    v.x |= bit << p;
                else
                    v.y |= bit << (p - 32u);
            }
        }
        else if (e < n)
        {
            gap = zz_load(inUnCompressedFramesData, job.src + e * offBytes, offBytes).x;
            v = zz_load(inUnCompressedFramesData, values + e * elemSize, elemSize);
        }
        // the host keeps elems below 2^23, so that 256 gaps of at most elems do not wrap
        gap = gap < job.elems ? gap : job.elems;
        const uint32_t inWarp = WavePrefixSum(gap) + gap;
        const uint32_t warpSum = WaveActiveSum(gap);
        if (lane == 0u)
            gsGaps[wid] = warpSum;
        GroupMemoryBarrierWithGroupSync();
        uint32_t lower = 0u;
        uint32_t all = 0u;
        [unroll]
        for (uint32_t k = 0u; k < 8u; ++k)
        {
            const uint32_t g = gsGaps[k];
            lower += k < wid ? g : 0u;
            all += g;
        }
        if (e < n)
        {
            const uint32_t at = before + lower + inWarp + e;
            if (at < job.elems)
                sp_store(inoutBshufOutput, inoutBshufOutput32, job.dst + at * elemSize, elemSize,
                         zz_decode(v, elemSize, center));
            else
                inoutStatus[job.chunk] = 1u;
        }
        before = before + all < job.elems ? before + all : job.elems;
        GroupMemoryBarrierWithGroupSync();
    }
}
