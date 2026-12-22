// P4 step 3: map internal GPU chunk/frame status buffers into the caller's
// per-chunk/per-frame int32_t dev_err[count] array on the caller's stream.
// No host readback or sync required on the fast path.
//
// T25: a zstd call (checkCounters != 0) whose literal, sequence or block counts
// exceeded the scratch capacities was skipped by the decode kernels: every entry
// gets SBZ_ERR_RETRY (-9), and sbz_ctx_wait decodes the call again. A chunk the
// device walk could not take (chunk status 2) gets SBZ_ERR_RETRY too (the wait
// decodes it through the host walk). inoutCallStatus[0] (zeroed by the host)
// receives the minimum (most negative, so RETRY first) entry of the call.
//
// T11b: a kernel that found a corrupt compressed block set CallFlag_CorruptBlock;
// the call's output is undefined and every entry without another error gets
// SBZ_ERR_CORRUPT (-5). A retry takes precedence: the exact re-decode reports it.
//
// Modes:
//   0: bitshuffle-LZ4 (inChunkStatus[i] != 0 -> SBZ_ERR_CORRUPT (-5))
//   1: plain zstd (mapFrameStatus(inFrameStatus[i]))
//   2: bitshuffle-zstd device-walk, uniform framesPerChunk frames per chunk
//   3: bitshuffle-zstd host-walk, variable frame range inChunkRanges[i] = {start, count}
//   4: sparse: as 3, and inChunkStatus[i] != 0 -> SBZ_ERR_CORRUPT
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
void main(StructuredBuffer<zstdgpu_Counters> inCounters,
          RWStructuredBuffer<int32_t> inoutCallStatus,
          StructuredBuffer<uint32_t> inChunkStatus,
          StructuredBuffer<uint32_t> inFrameStatus,
          StructuredBuffer<uint2> inChunkRanges,
          RWStructuredBuffer<int32_t> inoutDevErr,
          uint32_t count,
          uint32_t mode,
          uint32_t framesPerChunk,
          uint32_t checkCounters,
          uint32_t litCapacity,
          uint32_t seqCapacity,
          uint32_t tgOffset,
          uint2 groupId2 : SV_GroupID, uint32_t t : SV_GroupThreadID)
{
    const uint32_t i = zstdgpu_ConvertTo32BitGroupId(groupId2, tgOffset) * 64u + t;
    if (i >= count)
        return;

    int32_t err = 0;
    // nested ifs, not &&: the buffers bound in the other modes hold one element
    bool retry = false;
    bool corrupt = false;
    if (checkCounters != 0u)
    {
        const zstdgpu_Counters c = inCounters[0];
        retry = (c.Frames_RequestTooLarge & kzstdgpu_CallFlag_Overflow) != 0u ||
                c.HUF_Streams_DecodedBytes > litCapacity ||
                c.Seq_Streams_DecodedItems > seqCapacity;
        corrupt = (c.Frames_RequestTooLarge & kzstdgpu_CallFlag_CorruptBlock) != 0u;
    }
    if (!retry && (mode == 0u || mode == 2u))
    {
        if (inChunkStatus[i] == 2u)
            retry = true;
    }
    if (retry)
    {
        err = -9; // SBZ_ERR_RETRY
    }
    else if (mode == 0u)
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
        if (mode == 4u)
        {
            if (inChunkStatus[i] != 0u)
                err = -5;
        }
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
    if (corrupt && err == 0)
        err = -5; // SBZ_ERR_CORRUPT
    inoutDevErr[i] = err;
    if (err != 0)
        InterlockedMin(inoutCallStatus[0], err);
}
