// Slang entry for zstdgpu_ShaderEntry_ExecuteSequences (DirectStorage, MIT).
// PC/CUDA: numthreads = kzstdgpu_MAX_COPY_SIZE... the 32 specialization
// (WaveGetLaneCount()=32) so MAX_COPY_SIZE=32. One threadgroup per frame (groupId = frameIdx),
// single wave (32 lanes) since WaveGetLaneCount()=32 retires the redundant lanes. Emits literal +
// match runs into the output using the FinaliseSequenceOffsets-resolved byte offsets.
// T09: blocks marked kzstdgpu_BlockDestOffs_Invalid (ComputeDestBlockOffsets,
// CheckSequenceOffsets) are skipped.
#include "slang_compat.h"

// T24: batched sequences with a groupshared literal tile (tools/transform_ds_for_slang.py).
#define SBZ_EXEC_TILE 1

#include "zstdgpu_shaders.h"
#include "srt_headers/zstdgpu_srt_structs.h"
#include "lib/bit_unshuffle.slangh"

#define MAX_COPY_SIZE 32

[shader("compute")]
[numthreads(MAX_COPY_SIZE, 1, 1)]
void main(StructuredBuffer<uint8_t> inCompressedData,
          StructuredBuffer<uint8_t> inDecompressedLiterals,
          RWStructuredBuffer<uint8_t> inoutUnCompressedFramesData,
          RWStructuredBuffer<uint32_t> inoutUnCompressedFramesData32,
          RWStructuredBuffer<uint4> inoutUnCompressedFramesData16,
          RWStructuredBuffer<zstdgpu_Counters> inCounters, // T11b: RW (CallFlag_CorruptBlock)
          StructuredBuffer<uint32_t> inPerFrameBlockCountCMP,
          StructuredBuffer<uint32_t> inBlockSizePrefix,
          StructuredBuffer<uint32_t> inBlockDestOffs,
          StructuredBuffer<uint32_t> inDecompressedSequenceLLen,
          StructuredBuffer<uint32_t> inDecompressedSequenceMLen,
          StructuredBuffer<uint32_t> inDecompressedSequenceOffs,
          StructuredBuffer<uint32_t> inGlobalBlockIndexPerCmpBlock,
          StructuredBuffer<uint32_t> inPerSeqStreamSeqStart,
          StructuredBuffer<zstdgpu_CompressedBlockData> inCompressedBlocks,
          uint32_t litCapacity, uint32_t seqCapacity,
          RWStructuredBuffer<uint8_t> inoutBshufOutput,
          RWStructuredBuffer<uint32_t> inoutBshufOutput32,
          RWStructuredBuffer<uint4> inoutBshufOutput16,
          StructuredBuffer<uint4> inFrameUnshuffle,
          uint32_t unshuffleElemSize,
          uint2 groupId2 : SV_GroupID, uint32_t i : SV_GroupThreadID)
{
    // P4 step 2b: the host sizes the literal and sequence buffers from per-context
    // capacities instead of reading the counts back. If this call's real counts
    // exceed them, every kernel touching those buffers does nothing, and the host
    // finds out at sbz_dctx_wait (one readback) and redoes the call exactly.
    if ((inCounters[0].Frames_RequestTooLarge & kzstdgpu_CallFlags_Stop) != 0u ||
        inCounters[0].HUF_Streams_DecodedBytes > litCapacity ||
        inCounters[0].Seq_Streams_DecodedItems > seqCapacity)
        return;
    // Retire redundant waves (just recomputing the same result) when the GPU wave is narrower than the group.
    if (i >= WaveGetLaneCount())
        return;

    zstdgpu_ExecuteSequences_SRT srt;
    srt.inCompressedData                = inCompressedData;
    srt.inDecompressedLiterals          = inDecompressedLiterals;
    srt.inoutUnCompressedFramesData     = inoutUnCompressedFramesData;
    srt.inoutUnCompressedFramesData32   = inoutUnCompressedFramesData32;
    srt.inoutUnCompressedFramesData16   = inoutUnCompressedFramesData16;
    srt.inCounters                      = inCounters;
    srt.inPerFrameBlockCountCMP         = inPerFrameBlockCountCMP;
    srt.inBlockSizePrefix               = inBlockSizePrefix;
    srt.inBlockDestOffs                 = inBlockDestOffs;
    srt.inDecompressedSequenceLLen      = inDecompressedSequenceLLen;
    srt.inDecompressedSequenceMLen      = inDecompressedSequenceMLen;
    srt.inDecompressedSequenceOffs      = inDecompressedSequenceOffs;
    srt.inGlobalBlockIndexPerCmpBlock   = inGlobalBlockIndexPerCmpBlock;
    srt.inPerSeqStreamSeqStart          = inPerSeqStreamSeqStart;
    srt.inCompressedBlocks              = inCompressedBlocks;

    const uint32_t frameIdx = zstdgpu_ConvertTo32BitGroupId(groupId2, 0);
    zstdgpu_ShaderEntry_ExecuteSequences(srt, frameIdx);

    // T24: unshuffle fused into the zstd path. A bitshuffle-zstd frame is one bitshuffle
    // block, final once this group has executed its sequences (raw and RLE blocks were
    // written by MemsetMemcpy before this kernel). The group unshuffles it straight into
    // BshufOutput while it is still in L2, instead of a separate BitUnshuffleWarp pass over
    // the whole call. Too large for a groupshared tile (a 248 KiB frame), so the planes are
    // read back from global memory; the barrier makes the other lanes' stores visible.
    // inFrameUnshuffle[frame] = {inByteOffset, outByteOffset, blockElems (0: not fused), 0};
    // unshuffleElemSize 0 (plain zstd calls) turns it off. Same per-lane step as the
    // unfused BitUnshuffleWarp (kernels/lib/bit_unshuffle.slangh).
    if (unshuffleElemSize == 0u)
        return;
    GroupMemoryBarrierWithGroupSync();
    uint32_t tabCount, tabStride, inCount, inStride, outCount, outStride;
    inFrameUnshuffle.GetDimensions(tabCount, tabStride);
    inoutUnCompressedFramesData.GetDimensions(inCount, inStride);
    inoutBshufOutput.GetDimensions(outCount, outStride);
    if (frameIdx >= tabCount || frameIdx >= inCounters[0].Frames)
        return;
    const uint4 e = inFrameUnshuffle[frameIdx];
    const uint32_t blockElems = e.z;
    const uint32_t blockBytes = blockElems * unshuffleElemSize;
    if (blockElems == 0u || (blockElems & 31u) != 0u ||
        uint64_t(e.x) + uint64_t(blockBytes) > uint64_t(inCount) ||
        uint64_t(e.y) + uint64_t(blockBytes) > uint64_t(outCount))
        return;
    GlobalPlanesRW planes;
    planes.buf32 = inoutUnCompressedFramesData32;
    planes.buf8 = inoutUnCompressedFramesData;
    planes.aligned = ((e.x | (blockElems / 8u)) & 3u) == 0u;
    // Software-pipelined: the loads of group g+32 are issued before group g is
    // transposed and stored, so one warp keeps two groups' loads in flight.
    const uint32_t groups = blockElems / 32u;
    uint32_t cur[32];
    uint32_t nxt[32];
    uint32_t g = i;
    if (g < groups)
        bu_load_group(planes, e.x, g, blockElems, unshuffleElemSize, cur);
    for (; g < groups; g += 32u)
    {
        const uint32_t gn = g + 32u;
        if (gn < groups)
            bu_load_group(planes, e.x, gn, blockElems, unshuffleElemSize, nxt);
        bu_store_group(cur, unshuffleElemSize, e.y + g * 32u * unshuffleElemSize,
                       inoutBshufOutput, inoutBshufOutput32, inoutBshufOutput16);
        [unroll]
        for (int m = 0; m < 32; ++m)
            cur[m] = nxt[m];
    }
}
