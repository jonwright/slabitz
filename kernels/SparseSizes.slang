// Sparse encode: the bytes each block takes in the output, the zstd frame or, where that
// is no smaller, the bytes it was made from.
#include "slang_compat.h"
#include "zstdgpu_shaders.h"
#include "lib/encode.slangh"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(StructuredBuffer<SbzEncBlockMeta> inMeta,
          StructuredBuffer<uint32_t> inBlockSizes,
          RWStructuredBuffer<uint32_t> outSizes,
          uint32_t numBlocks, uint32_t tgOffset,
          uint2 groupId2 : SV_GroupID, uint32_t t : SV_GroupThreadID)
{
    const uint32_t b = zstdgpu_ConvertTo32BitGroupId(groupId2, tgOffset) * 64u + t;
    if (b >= numBlocks)
        return;
    const SbzEncBlockMeta meta = inMeta[b];
    if (meta.blockBytes == 0u)
        outSizes[b] = meta.zeroFrom;
    else
        outSizes[b] = inBlockSizes[b] < meta.blockBytes ? inBlockSizes[b] : meta.blockBytes;
}
