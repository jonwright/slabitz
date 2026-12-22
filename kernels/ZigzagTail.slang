// The last elements of a zigzag chunk (kernels/lib/zigzag.slangh): the up to 7 behind the
// last whole group of 8, which bitshuffle stores as they are. They are already in the
// output; this maps them back in place, with the chunk's last centre.
#include "slang_compat.h"
#include "zstdgpu_shaders.h"
#include "lib/zigzag.slangh"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(RWStructuredBuffer<uint8_t> inoutBshufOutput,
          StructuredBuffer<uint32_t> inChunkStatus,
          StructuredBuffer<SbzBlockCenter> inBlockCenters,
          uint32_t centerCount, uint32_t centerStride, uint32_t centerPerChunk,
          uint32_t elemSize, uint32_t chunkCount,
          uint32_t tailOffset,  // of the tail in its chunk's output
          uint32_t tailElems,   // 1 to 7
          uint32_t checkStatus, // 1: leave the chunks whose status is not 0 (no tail was written)
          uint32_t tgOffset,
          uint2 groupId2 : SV_GroupID, uint32_t t : SV_GroupThreadID)
{
    const uint32_t j = zstdgpu_ConvertTo32BitGroupId(groupId2, tgOffset) * 64u + t;
    const uint32_t chunk = j / tailElems;
    if (chunk >= chunkCount)
        return;
    if (checkStatus != 0u)
    {
        if (inChunkStatus[chunk] != 0u)
            return;
    }
    const uint32_t i = chunk * centerPerChunk + centerPerChunk - 1u;
    const SbzBlockCenter center = inBlockCenters[i < centerCount ? i : centerCount - 1u];
    const uint32_t at = chunk * centerStride + tailOffset + (j - chunk * tailElems) * elemSize;
    // read-write view: the element is loaded byte by byte, as zz_load does
    uint2 v = uint2(0u, 0u);
    for (uint32_t k = 0u; k < elemSize; ++k)
    {
        const uint32_t b = uint32_t(inoutBshufOutput[at + k]) << (8u * (k & 3u));
        if (k < 4u)
            v.x |= b;
        else
            v.y |= b;
    }
    zz_store(inoutBshufOutput, at, elemSize, zz_decode(v, elemSize, center));
}
