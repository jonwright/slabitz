// GPU plane-aware parse + pac_build block grouping (T17).
// One 256-thread (8-warp) workgroup per bitshuffle block.
// Phase 1: 8 warps parse pieces (up to 128 KiB each) in parallel into temporary slots.
// Phase 2: thread 0 merges continuations and inserts zstd block delimiters in-place.
#include "slang_compat.h"
#include "zstdgpu_shaders.h"
#include "lib/encode.slangh"

groupshared uint32_t gsPieceCount[SBZ_ENC_MAX_PIECES];
groupshared uint32_t gsPieceLits[SBZ_ENC_MAX_PIECES];
groupshared uint32_t gsPieceTailLit[SBZ_ENC_MAX_PIECES];

[shader("compute")]
[numthreads(256, 1, 1)]
void main(StructuredBuffer<uint8_t> inTransposed,
          RWStructuredBuffer<SbzEncBlockMeta> inoutMeta,
          RWStructuredBuffer<SbzEncSeq> outSeqs,
          uint32_t elemSize, uint32_t codec, uint32_t seqStride,
          uint32_t numBlocks, uint32_t tgOffset,
          uint2 groupId2 : SV_GroupID, uint32_t t : SV_GroupThreadID)
{
    const uint32_t b = zstdgpu_ConvertTo32BitGroupId(groupId2, tgOffset);
    if (b >= numBlocks)
        return;

    const SbzEncBlockMeta meta = inoutMeta[b];
    const uint32_t blockBytes = meta.blockBytes;
    if (blockBytes == 0u)
    {
        if (t == 0u)
        {
            inoutMeta[b].seqCount = 0u;
            inoutMeta[b].totalLits = 0u;
            inoutMeta[b].numZstdBlocks = 0u;
        }
        return;
    }

    const uint32_t zeroFrom = meta.zeroFrom;
    const uint32_t plane = blockBytes / (8u * elemSize);
    const uint32_t piece = (plane < SBZ_ZSTD_BLOCKSIZE_MAX) ? plane : SBZ_ZSTD_BLOCKSIZE_MAX;
    const uint32_t numPieces = (blockBytes + piece - 1u) / piece;
    const bool usePlane = !(codec == SBZ_ENC_CODEC_LZ4 && plane > 65535u);
    const uint32_t outBase = b * seqStride;

    const uint32_t lane = t & 31u;
    const uint32_t wid = t >> 5u;

    for (uint32_t p = wid; p < numPieces; p += 8u)
    {
        const uint32_t from = p * piece;
        const uint32_t to = (from + piece < blockBytes) ? (from + piece) : blockBytes;
        const uint32_t slotStart = outBase + (from / 4u) + p + 1u;

        if (from > zeroFrom && (to - from) >= 4u)
        {
            if (lane == 0u)
            {
                SbzEncSeq s;
                s.litLen = 0u;
                s.matchLen = to - from;
                s.offset = 1u;
                outSeqs[slotStart] = s;
                gsPieceCount[p] = 1u;
                gsPieceLits[p] = 0u;
                gsPieceTailLit[p] = 0u;
            }
        }
        else
        {
            const uint32_t dist = (usePlane && from >= plane) ? plane : 0u;
            uint32_t k, lits, tailLit;
            pac_parse_piece_warp(inTransposed, meta.outByteOff, from, to, dist,
                                 outSeqs, slotStart, lane, k, lits, tailLit);
            if (lane == 0u)
            {
                gsPieceCount[p] = k;
                gsPieceLits[p] = lits;
                gsPieceTailLit[p] = tailLit;
            }
        }
    }

    AllMemoryBarrierWithGroupSync();

    if (t == 0u)
    {
        uint32_t ns = 0u;
        uint32_t blockSeqStart = 0u;
        uint32_t lit = 0u;
        uint32_t zblock = 0u;
        uint32_t total = 0u;
        uint32_t numZstd = 0u;
        bool alone = false;

        for (uint32_t p = 0u; p < numPieces; ++p)
        {
            const uint32_t from = p * piece;
            const uint32_t to = (from + piece < blockBytes) ? (from + piece) : blockBytes;
            const uint32_t plen = to - from;
            const uint32_t slotStart = outBase + (from / 4u) + p + 1u;

            const uint32_t k = gsPieceCount[p];
            const uint32_t lits = gsPieceLits[p];
            const uint32_t tailLit = gsPieceTailLit[p];
            const uint32_t lit0 = lit;
            const bool dense = (plen >= 1024u) && (lits * 20u > plen);

            uint32_t l = (k > 0u) ? tailLit : (lit0 + tailLit);
            uint32_t qStart = 0u;
            bool emittedDelim = false;

            if (zblock > 0u && (alone || dense || zblock + plen > SBZ_ZSTD_BLOCKSIZE_MAX))
            {
                SbzEncSeq delim;
                delim.litLen = lit0;
                delim.matchLen = 0u;
                delim.offset = 0u;
                outSeqs[outBase + ns] = delim;
                ns += 1u;
                numZstd += 1u;
                blockSeqStart = ns;
                zblock = 0u;
                emittedDelim = true;
                if (k == 0u)
                    l = tailLit;
            }
            else if (ns > blockSeqStart && k > 0u)
            {
                const SbzEncSeq firstSeq = outSeqs[slotStart];
                const SbzEncSeq prevSeq = outSeqs[outBase + ns - 1u];
                if (lit0 == 0u && firstSeq.litLen == 0u && firstSeq.matchLen > 0u &&
                    firstSeq.offset == prevSeq.offset)
                {
                    outSeqs[outBase + ns - 1u].matchLen = prevSeq.matchLen + firstSeq.matchLen;
                    qStart = 1u;
                }
            }

            if (qStart == 0u && k > 0u)
            {
                SbzEncSeq firstSeq = outSeqs[slotStart];
                if (!emittedDelim)
                    firstSeq.litLen += lit0;
                outSeqs[outBase + ns] = firstSeq;
                ns += 1u;
                qStart = 1u;
            }

            for (uint32_t q = qStart; q < k; ++q)
            {
                outSeqs[outBase + ns] = outSeqs[slotStart + q];
                ns += 1u;
            }

            lit = l;
            zblock += plen;
            alone = dense;
            total += lits;
        }

        SbzEncSeq endDelim;
        endDelim.litLen = lit;
        endDelim.matchLen = 0u;
        endDelim.offset = 0u;
        outSeqs[outBase + ns] = endDelim;
        ns += 1u;
        numZstd += 1u;

        inoutMeta[b].seqCount = ns;
        inoutMeta[b].totalLits = total;
        inoutMeta[b].numZstdBlocks = numZstd;
    }
}
