// Slang entry for zstdgpu_ShaderEntry_InitHuffmanTable_And_DecompressLiterals (DirectStorage, MIT).
// T21d:
//   - Overlap PreInit(322) + RankIndex(12) + CodeAndSymbol(256) with HuffmanTable(1024)
//     so LDS shrinks from 1292 dwords (5168 B) to 1024 dwords (4096 B).
//   - Single 64-bit shift-register Huffman bitstream decoder (one 32-bit refill check
//     per 2 symbols) in place of the dual dataSpare/data0 stream.
#include "slang_compat.h"

#include "zstdgpu_shaders.h"
#include "srt_headers/zstdgpu_srt_structs.h"

groupshared uint32_t Lds[1024];
#define ZSTDGPU_LDS Lds
#include "zstdgpu_lds_hlsl.h"

static uint32_t t21d_expand_pair(uint32_t statePairId, uint32_t r1, uint32_t bitsMax,
                                 uint32_t codeTableSize, uint32_t gsCodeAndSymbol)
{
    const uint32_t stateId0 = statePairId << 1u;
    if (stateId0 < r1)
    {
        const uint32_t symbol0 = Lds[gsCodeAndSymbol + stateId0] >> 24u;
        const uint32_t symbol1 = Lds[gsCodeAndSymbol + stateId0 + 1u] >> 24u;
        const uint32_t sb0 = (symbol0 << 8u) | bitsMax;
        const uint32_t sb1 = (symbol1 << 8u) | bitsMax;
        return (sb1 << 16u) | sb0;
    }
    const uint32_t idx = zstdgpu_BinarySearchLds(gsCodeAndSymbol, r1, codeTableSize - r1,
                                                 stateId0, 0x0000ffffu);
    const uint32_t entry = Lds[gsCodeAndSymbol + idx];
    const uint32_t sb = ((entry >> 24u) << 8u) | ((entry >> 16u) & 0xffu);
    return (sb << 16u) | sb;
}

static void t21d_refill(ByteAddressBuffer CompressedData,
                        uint32_t segStartAligned,
                        ZSTDGPU_PARAM_INOUT(uint32_t) bytePos,
                        ZSTDGPU_PARAM_INOUT(uint64_t) bitBuf,
                        ZSTDGPU_PARAM_INOUT(int32_t) bitsAvail)
{
    if (bitsAvail <= 32 && bytePos > segStartAligned)
    {
        bytePos -= 4u;
        const uint32_t w = CompressedData.Load(bytePos);
        bitBuf |= (uint64_t(w) << uint32_t(32 - bitsAvail));
        bitsAvail += 32;
    }
}

static uint32_t t21d_decode_sym(uint32_t rshift,
                                ZSTDGPU_PARAM_INOUT(uint64_t) bitBuf,
                                ZSTDGPU_PARAM_INOUT(int32_t) bitsAvail)
{
    const uint32_t state = uint32_t(bitBuf >> 32u) >> rshift;
    const uint32_t pair = Lds[state >> 1u];
    const uint32_t sb = ((state & 1u) != 0u) ? (pair >> 16u) : pair;
    const uint32_t sym = (sb >> 8u) & 0xffu;
    const uint32_t bc = sb & 0xffu;
    bitBuf <<= bc;
    bitsAvail -= int32_t(bc);
    return sym;
}

static void t21d_decompress_literals(ByteAddressBuffer CompressedData,
                                     StructuredBuffer<zstdgpu_LitStreamInfo> LitRefs,
                                     RWStructuredBuffer<uint8_t> DecompressedLiterals,
                                     RWStructuredBuffer<uint32_t> DecompressedLiteralsAsDwords,
                                     uint32_t groupId,
                                     uint32_t threadId,
                                     uint32_t htGroupStart,
                                     uint32_t htLiteralStart,
                                     uint32_t htLiteralCount,
                                     uint32_t streamsPerGroup,
                                     uint32_t bitsMax,
                                     uint32_t tgSize)
{
    const uint32_t thisGroupLiteralStart = (groupId - htGroupStart) * streamsPerGroup;
    const uint32_t thisGroupLiteralRemain = zstdgpu_MinU32(htLiteralCount - thisGroupLiteralStart, streamsPerGroup);
    const uint32_t rshift = 32u - bitsMax;

    for (uint32_t literalIndex = threadId; literalIndex < thisGroupLiteralRemain; literalIndex += tgSize)
    {
        const uint32_t literalStreamId = htLiteralStart + thisGroupLiteralStart + literalIndex;
        const zstdgpu_LitStreamInfo lit = LitRefs[literalStreamId];

        const uint32_t dstOffs = lit.dst.offs;
        const uint32_t byteAlignedEnd = dstOffs + lit.dst.size;
        const uint32_t dwordAlignedEnd = zstdgpu_MaxU32(dstOffs, byteAlignedEnd & ~3u);
        const uint32_t dwordAlignedBeg = zstdgpu_MinU32((dstOffs + 3u) & ~3u, dwordAlignedEnd);

        const uint32_t segStartAligned = lit.src.offs & ~3u;
        const uint32_t lastByteIdx = lit.src.offs + lit.src.size - 1u;
        uint32_t bytePos = lastByteIdx & ~3u;
        const uint32_t oobBytes = 3u - (lastByteIdx & 3u);
        const uint32_t w0 = CompressedData.Load(bytePos) << (oobBytes * 8u);
        const uint32_t nonDataBits = 32u - zstdgpu_FindFirstBitHiU32_Nonzero(w0);
        uint64_t bitBuf = (uint64_t(w0) << 32u) << nonDataBits;
        int32_t bitsAvail = int32_t(32u - oobBytes * 8u - nonDataBits);
        t21d_refill(CompressedData, segStartAligned, bytePos, bitBuf, bitsAvail);

        // Head bytes (up to 3)
        uint32_t byteCursor = dstOffs;
        while (byteCursor < dwordAlignedBeg)
        {
            t21d_refill(CompressedData, segStartAligned, bytePos, bitBuf, bitsAvail);
            const uint32_t sym = t21d_decode_sym(rshift, bitBuf, bitsAvail);
            zstdgpu_TypedStoreU8(DecompressedLiterals, byteCursor++, sym);
        }

        // Interior: 4 symbols -> 1 coalesced 32-bit store
        uint32_t dwordIdx = dwordAlignedBeg >> 2u;
        const uint32_t dwordIdxEnd = dwordAlignedEnd >> 2u;
        for (; dwordIdx < dwordIdxEnd; ++dwordIdx)
        {
            t21d_refill(CompressedData, segStartAligned, bytePos, bitBuf, bitsAvail);
            uint32_t dword = t21d_decode_sym(rshift, bitBuf, bitsAvail);
            dword |= t21d_decode_sym(rshift, bitBuf, bitsAvail) << 8u;

            t21d_refill(CompressedData, segStartAligned, bytePos, bitBuf, bitsAvail);
            dword |= t21d_decode_sym(rshift, bitBuf, bitsAvail) << 16u;
            dword |= t21d_decode_sym(rshift, bitBuf, bitsAvail) << 24u;

            DecompressedLiteralsAsDwords[dwordIdx] = dword;
        }

        // Tail bytes (up to 3)
        byteCursor = dwordAlignedEnd;
        while (byteCursor < byteAlignedEnd)
        {
            t21d_refill(CompressedData, segStartAligned, bytePos, bitBuf, bitsAvail);
            const uint32_t sym = t21d_decode_sym(rshift, bitBuf, bitsAvail);
            zstdgpu_TypedStoreU8(DecompressedLiterals, byteCursor++, sym);
        }
    }
}

[shader("compute")]
[numthreads(kzstdgpu_TgSizeX_DecompressLiterals, 1, 1)]
void main(StructuredBuffer<uint32_t> inLitGroupEndPerHuffmanTable,
          RWStructuredBuffer<zstdgpu_Counters> inCounters, // T11b: RW (CallFlag_CorruptBlock)
          StructuredBuffer<zstdgpu_LitStreamInfo> inLitRefs,
          ByteAddressBuffer inCompressedData,
          StructuredBuffer<uint32_t> inHufWIdToHufLitId,
          StructuredBuffer<uint32_t> inHufLitIdToLitStreamId,
          RWStructuredBuffer<uint8_t> inoutDecompressedLiterals,
          RWStructuredBuffer<uint32_t> inoutDecompressedLiterals_Dwords,
          StructuredBuffer<uint8_t> inDecompressedHuffmanWeights,
          StructuredBuffer<uint8_t> inDecompressedHuffmanWeightCount,
          StructuredBuffer<uint32_t> inDispatchArgs,
          uint32_t tgOffset, uint32_t workItemCount, uint32_t streamsPerGroup,
          uint32_t litCapacity,
          uint2 groupId2 : SV_GroupID, uint32_t i : SV_GroupThreadID)
{
    const uint32_t groupId = zstdgpu_ConvertTo32BitGroupId(groupId2, tgOffset);
    if ((inCounters[0].Frames_RequestTooLarge & kzstdgpu_CallFlags_Stop) != 0u ||
        groupId >= inCounters[0].DecompressLiteralsGroups ||
        inCounters[0].HUF_Streams_DecodedBytes > litCapacity)
        return;

    uint32_t htIndex = 0u;
    uint32_t htGroupStart = 0u;
    uint32_t htLiteralStart = 0u;
    uint32_t htLiteralCount = 0u;

    zstdgpu_ConvertThreadgroupIdToDecompressLiteralsInputs(
        inLitGroupEndPerHuffmanTable,
        inHufWIdToHufLitId,
        inHufLitIdToLitStreamId,
        inCounters[0].HufLit,
        inCounters[0].HUF_Streams,
        inCounters[0].Blocks_CMP,
        groupId,
        htIndex,
        htGroupStart,
        htLiteralStart,
        htLiteralCount
    );

    const uint32_t gsPreInit = 0u;       // 322 dwords: 0..321
    const uint32_t gsRankIndex = 756u;   // 12 dwords: 756..767
    const uint32_t gsCodeAndSymbol = 768u; // 256 dwords: 768..1023

    uint32_t bitsMax = 0u;
    uint32_t codeTableSize = 0u;
    zstdgpu_PreInitHuffmanTableToLds(
        inDecompressedHuffmanWeights,
        inDecompressedHuffmanWeightCount,
        htIndex,
        i,
        kzstdgpu_TgSizeX_DecompressLiterals,
        bitsMax,
        codeTableSize,
        gsPreInit,
        gsRankIndex,
        gsCodeAndSymbol
    );
    GroupMemoryBarrierWithGroupSync();

    // T11b: weights from a corrupt block can give no code, a code longer than the
    // 11 bits zstd allows (the rank index has 12 entries, the table 2^11 states), or
    // a table whose codes do not fill 2^bitsMax states. bitsMax and the rank index
    // are the same on every thread, so the whole group returns. (Nested: the rank
    // index is read only for a valid bitsMax.)
    bool badTable = (bitsMax == 0u || bitsMax > 11u);
    if (!badTable)
        badTable = Lds[gsRankIndex + bitsMax] != (1u << bitsMax);
    if (badTable)
    {
        if (i == 0u)
            InterlockedOr(inCounters[0].Frames_RequestTooLarge, kzstdgpu_CallFlag_CorruptBlock);
        return;
    }

    const uint32_t stateCnt = Lds[gsRankIndex + bitsMax];
    const uint32_t statePairCnt = stateCnt >> 1u;
    const uint32_t r1 = (bitsMax >= 1u) ? Lds[gsRankIndex + 1u] : stateCnt;

    // Pass 1: expand pairs [0, min(statePairCnt, 756)) directly into Lds[0..755].
    const uint32_t pass1End = statePairCnt < 756u ? statePairCnt : 756u;
    for (uint32_t sp = i; sp < pass1End; sp += kzstdgpu_TgSizeX_DecompressLiterals)
    {
        Lds[sp] = t21d_expand_pair(sp, r1, bitsMax, codeTableSize, gsCodeAndSymbol);
    }

    // Pass 2: if statePairCnt > 756 (bitsMax == 11 -> 1024), buffer [756..1023] in registers
    // before overwriting Lds[756..1023].
    if (statePairCnt > 756u)
    {
        uint32_t tmp[9];
        for (uint32_t k = 0u; k < 9u; ++k)
        {
            const uint32_t sp = 756u + i + k * 32u;
            if (sp < statePairCnt)
            {
                tmp[k] = t21d_expand_pair(sp, r1, bitsMax, codeTableSize, gsCodeAndSymbol);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint32_t k = 0u; k < 9u; ++k)
        {
            const uint32_t sp = 756u + i + k * 32u;
            if (sp < statePairCnt)
            {
                Lds[sp] = tmp[k];
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    t21d_decompress_literals(
        inCompressedData,
        inLitRefs,
        inoutDecompressedLiterals,
        inoutDecompressedLiterals_Dwords,
        groupId,
        i,
        htGroupStart,
        htLiteralStart,
        htLiteralCount,
        streamsPerGroup,
        bitsMax,
        kzstdgpu_TgSizeX_DecompressLiterals
    );
}
