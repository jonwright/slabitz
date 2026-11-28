// P4 step 2c: the bitshuffle-zstd chunk walk on the device (no host pass over
// the compressed bytes). One thread per chunk. The caller states the geometry
// (element size, uncompressed bytes per chunk, bitshuffle block bytes), so the
// host knows every size, output offset and frame count; only each zstd frame's
// input offset and compressed size depend on the bytes, and this kernel finds
// them by walking the chunk's block records ([BE u32 size][data], sequential),
// with the same rules as the host walk (bshuf_walk_chunk in src/sbz_chain.c):
//
//   header: BE u64 total bytes == totalBytes, BE u32 block bytes == blockBytes;
//   each record: 4 bytes inside the chunk, size != 0, data inside the chunk;
//   then tailBytes raw bytes inside the chunk, copied untransposed to the output.
//
// Frame k of chunk c goes to inoutFramesRefs[c * nblk + k]. On any mismatch the
// chunk's status is set (2) and its remaining entries get size 0 at the chunk
// start, which keeps ParseFrames in bounds; the host then replays the call
// exactly from a host copy (the slow path).
#include "slang_compat.h"
#include "zstdgpu_shaders.h"

uint32_t bswzBe32(StructuredBuffer<uint8_t> b, uint32_t at)
{
    return (uint32_t(b[at]) << 24u) | (uint32_t(b[at + 1u]) << 16u) |
           (uint32_t(b[at + 2u]) << 8u) | uint32_t(b[at + 3u]);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void main(StructuredBuffer<uint8_t> inCompressedData,
          StructuredBuffer<uint2> inChunkSpans,
          RWStructuredBuffer<zstdgpu_OffsetAndSize> inoutFramesRefs,
          RWStructuredBuffer<uint32_t> inoutStatus,
          RWStructuredBuffer<uint8_t> inoutBshufOutput,
          uint32_t chunkCount, uint32_t totalBytes, uint32_t blockBytes, uint32_t nblk,
          uint32_t tailBytes, uint32_t chunkOutBytes, uint32_t frameBytes, uint32_t tgOffset,
          uint2 groupId2 : SV_GroupID, uint32_t t : SV_GroupThreadID)
{
    const uint32_t c = zstdgpu_ConvertTo32BitGroupId(groupId2, tgOffset) * 32u + t;
    if (c >= chunkCount)
        return;
    const uint2 sp = inChunkSpans[c];
    const uint32_t base = sp.x;
    const uint32_t clen = sp.y;

    bool ok = clen >= 12u;
    if (ok)
        ok = bswzBe32(inCompressedData, base) == 0u &&
             bswzBe32(inCompressedData, base + 4u) == totalBytes &&
             bswzBe32(inCompressedData, base + 8u) == blockBytes;

    uint32_t pos = 12u;
    for (uint32_t k = 0u; k < nblk; ++k)
    {
        uint32_t cs = 0u;
        uint32_t inOffs = base;
        if (ok)
        {
            if (clen - pos < 4u)
                ok = false;
            else
            {
                cs = bswzBe32(inCompressedData, base + pos);
                if (cs == 0u || clen - pos - 4u < cs)
                    ok = false;
                else
                {
                    inOffs = base + pos + 4u;
                    pos += 4u + cs;
                }
            }
        }
        if (!ok)
        {
            cs = 0u;
            inOffs = base;
        }
        zstdgpu_OffsetAndSize ref;
        ref.offs = inOffs;
        ref.size = cs;
        inoutFramesRefs[c * nblk + k] = ref;
    }
    if (ok && clen - pos < tailBytes)
        ok = false;
    if (ok)
    {
        const uint32_t o = c * chunkOutBytes + frameBytes;
        for (uint32_t i = 0u; i < tailBytes; ++i)
            inoutBshufOutput[o + i] = inCompressedData[base + pos + i];
    }
    if (!ok)
        inoutStatus[c] = 2u;
}
