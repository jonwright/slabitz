// P4 step 3: map internal GPU chunk/frame status buffers into the caller's
// per-chunk/per-frame int32_t dev_err[count] array on the caller's stream.
// No host readback or sync required on the fast path.
//
// Modes:
//   0: bitshuffle-LZ4 (inChunkStatus[i] != 0 -> SBZ_ERR_CORRUPT (-5))
//   1: plain zstd (mapFrameStatus(inFrameStatus[i]))
//   2: bitshuffle-zstd device-walk, uniform framesPerChunk frames per chunk
//   3: bitshuffle-zstd host-walk, variable frame range inChunkRanges[i] = {start, count}
#include "slang_compat.h"
#include "zstdgpu_shaders.h"

int32_t mapFrameStatus(uint32_t st)
{
    if (st == 0u)
        return 0;
    if (st == 0xA07A0003u || st == 0xA07A0004u || st == 0xA07A0005u)
        return -7; // SBZ_ERR_UNSUPPORTED
    if (st == 0xA07A0006u)
        return -6; // SBZ_ERR_LIMIT
    return -5;     // SBZ_ERR_CORRUPT
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(StructuredBuffer<uint32_t> inChunkStatus,
          StructuredBuffer<uint32_t> inFrameStatus,
          StructuredBuffer<uint2> inChunkRanges,
          RWStructuredBuffer<int32_t> inoutDevErr,
          uint32_t count,
          uint32_t mode,
          uint32_t framesPerChunk,
          uint32_t tgOffset,
          uint2 groupId2 : SV_GroupID, uint32_t t : SV_GroupThreadID)
{
    const uint32_t i = zstdgpu_ConvertTo32BitGroupId(groupId2, tgOffset) * 64u + t;
    if (i >= count)
        return;

    int32_t err = 0;
    if (mode == 0u)
    {
        if (inChunkStatus[i] != 0u)
            err = -5;
    }
    else if (mode == 1u)
    {
        err = mapFrameStatus(inFrameStatus[i]);
    }
    else if (mode == 2u)
    {
        if (inChunkStatus[i] != 0u)
        {
            err = -5;
        }
        else
        {
            const uint32_t base = i * framesPerChunk;
            for (uint32_t k = 0u; k < framesPerChunk; ++k)
            {
                const int32_t fe = mapFrameStatus(inFrameStatus[base + k]);
                if (fe != 0)
                {
                    err = fe;
                    break;
                }
            }
        }
    }
    else
    {
        const uint2 r = inChunkRanges[i];
        for (uint32_t k = 0u; k < r.y; ++k)
        {
            const int32_t fe = mapFrameStatus(inFrameStatus[r.x + k]);
            if (fe != 0)
            {
                err = fe;
                break;
            }
        }
    }
    inoutDevErr[i] = err;
}
