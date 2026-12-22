// GPU plane-aware parse + pac_build block grouping + ZSTD sub-block metadata (T17, T19).
// One 256-thread (8-warp) workgroup per bitshuffle block.
// Phase 0 (ZSTD): 8 warps run B128 entropy probe on leading planes to skip parsing raw planes.
// Phase 1: 8 warps parse remaining pieces (up to 128 KiB each) in parallel into temporary slots.
// Phase 2: thread 0 merges continuations, inserts zstd block delimiters, and writes SbzEncSubMeta.
#include "slang_compat.h"
#include "zstdgpu_shaders.h"
#include "lib/encode.slangh"

groupshared uint32_t gsPieceCount[SBZ_ENC_MAX_PIECES];
groupshared uint32_t gsPieceLits[SBZ_ENC_MAX_PIECES];
groupshared uint32_t gsPieceTailLit[SBZ_ENC_MAX_PIECES];
groupshared uint32_t gsProbeHist[8u * 16u];
groupshared uint32_t gsPlaneRaw[SBZ_ENC_MAX_PIECES];
groupshared uint32_t gsFirstCompPlane;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(StructuredBuffer<uint8_t> inTransposed,
          RWStructuredBuffer<SbzEncBlockMeta> inoutMeta,
          RWStructuredBuffer<SbzEncSeq> outSeqs,
          RWStructuredBuffer<SbzEncSubMeta> outSubMeta,
#ifndef SBZ_PLANES_PER_BLOCK
          uint32_t elemSize,
#endif
          uint32_t codec, uint32_t seqStride, uint32_t maxSubs,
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
#ifdef SBZ_PLANES_PER_BLOCK
    const uint32_t plane = blockBytes / (8u * ((meta.flags >> 16u) & 0xffu));
#else
    const uint32_t plane = blockBytes / (8u * elemSize);
#endif
    const uint32_t piece = (plane < SBZ_ZSTD_BLOCKSIZE_MAX) ? plane : SBZ_ZSTD_BLOCKSIZE_MAX;
    const uint32_t numPieces = (blockBytes + piece - 1u) / piece;
    const bool usePlane = !(codec == SBZ_ENC_CODEC_LZ4 && plane > 65535u);
    const uint32_t outBase = b * seqStride;

    const uint32_t lane = t & 31u;
    const uint32_t wid = t >> 5u;

    // Phase 0: for ZSTD, probe leading non-zero planes so incompressible high-bit planes
    // skip pac_parse_piece_warp entirely and are marked rawProbed in SbzEncSubMeta.
    if (codec == SBZ_ENC_CODEC_ZSTD && maxSubs > 0u &&
        blockBytes >= 8192u && plane >= 2048u && zeroFrom > 0u)
    {
        const uint32_t zPieces = (zeroFrom + piece - 1u) / piece;
        const uint32_t probeLimit = (zPieces < numPieces) ? zPieces : numPieces;
        const uint32_t paddedLimit = (probeLimit + 7u) & ~7u;

        for (uint32_t pBase = 0u; pBase < paddedLimit; pBase += 8u)
        {
            const uint32_t p = pBase + wid;
            if (lane < 16u)
                gsProbeHist[wid * 16u + lane] = 0u;
            GroupMemoryBarrierWithGroupSync();

            uint32_t ones = 0u;
            uint32_t xorOnes = 0u;
            uint32_t run4 = 0u;
            uint32_t nsamples = 0u;
            bool hasPrev = false;

            if (p < probeLimit)
            {
                const uint32_t from = p * piece;
                const uint32_t to = (from + piece < blockBytes) ? (from + piece) : blockBytes;
                const uint32_t plen = to - from;
                if (plen >= 256u)
                {
                    nsamples = (plen < 512u) ? 64u : 128u;
                    uint32_t step = plen / nsamples;
                    if (step > 4u && (step & 1u) == 0u)
                        step -= 1u;
                    const uint32_t pOff = meta.outByteOff + from;
                    hasPrev = (from > 0u);
                    const uint32_t prevOff = meta.outByteOff + (hasPrev ? (from - plane) : 0u);

                    for (uint32_t i = lane; i < nsamples; i += 32u)
                    {
                        const uint32_t w = bse_load_u32_le(inTransposed, pOff + i * step);
                        ones += countbits(w);
                        if (hasPrev)
                        {
                            const uint32_t wp = bse_load_u32_le(inTransposed, prevOff + i * step);
                            xorOnes += countbits(w ^ wp);
                        }
                        if (w == (w & 0xffu) * 0x01010101u)
                            run4 += 1u;
                        for (uint32_t sh = 0u; sh < 32u; sh += 4u)
                            InterlockedAdd(gsProbeHist[wid * 16u + ((w >> sh) & 0xfu)], 1u);
                    }
                }
            }

            ones = WaveActiveSum(ones);
            xorOnes = WaveActiveSum(xorOnes);
            run4 = WaveActiveSum(run4);
            GroupMemoryBarrierWithGroupSync();

            if (p < probeLimit && lane == 0u)
            {
                float saving = 100.0f;
                if (nsamples > 0u)
                {
                    const float matchFrac = float(run4) / float(nsamples);
                    const float hP1 = pac_binary_entropy(float(ones) / float(nsamples * 32u));
                    float hPxor = 1.0f;
                    if (hasPrev)
                        hPxor = pac_binary_entropy(float(xorOnes) / float(nsamples * 32u));

                    const float totalNib = float(nsamples * 8u);
                    uint32_t kObs = 0u;
                    float sumClog2C = 0.0f;
                    for (uint32_t j = 0u; j < 16u; ++j)
                    {
                        const uint32_t cnt = gsProbeHist[wid * 16u + j];
                        if (cnt > 0u)
                        {
                            const float c = float(cnt);
                            sumClog2C += c * log2(c);
                            kObs += 1u;
                        }
                    }
                    float h0 = log2(totalNib) - (sumClog2C / totalNib);
                    if (kObs > 1u)
                    {
                        h0 += float(kObs - 1u) / (2.0f * totalNib * 0.69314718f);
                        if (h0 > 4.0f)
                            h0 = 4.0f;
                    }
                    const float hNib = h0 * 0.25f;
                    float hMin = (hP1 < hNib) ? hP1 : hNib;
                    if (hPxor < hMin)
                        hMin = hPxor;
                    saving = 100.0f * (1.0f - (1.0f - matchFrac) * hMin);
                }
                gsPlaneRaw[p] = (saving < 2.0f) ? 1u : 0u;
            }
        }

        GroupMemoryBarrierWithGroupSync();
        if (t == 0u)
        {
            uint32_t firstComp = probeLimit;
            for (uint32_t p = 0u; p < probeLimit; ++p)
            {
                if (gsPlaneRaw[p] == 0u)
                {
                    firstComp = p;
                    break;
                }
            }
            gsFirstCompPlane = firstComp;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    else
    {
        if (t == 0u)
            gsFirstCompPlane = 0u;
        GroupMemoryBarrierWithGroupSync();
    }

    const uint32_t firstCompPlane = gsFirstCompPlane;

    for (uint32_t p = wid; p < numPieces; p += 8u)
    {
        const uint32_t from = p * piece;
        const uint32_t to = (from + piece < blockBytes) ? (from + piece) : blockBytes;
        const uint32_t slotStart = outBase + (from / 4u) + p + 1u;

        if (p < firstCompPlane)
        {
            if (lane == 0u)
            {
                gsPieceCount[p] = 0u;
                gsPieceLits[p] = to - from;
                gsPieceTailLit[p] = to - from;
            }
        }
        else if (from > zeroFrom && (to - from) >= 4u)
        {
            if (lane == 0u)
            {
                outSeqs[slotStart] = sbz_seq_pack(0u, to - from, 1u);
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
        uint32_t subStart = 0u;
        uint32_t subLitCount = 0u;
        uint32_t subPieceCount = 0u;
        bool subFirstPieceRaw = false;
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
                outSeqs[outBase + ns] = sbz_seq_pack(lit0, 0u, 0u);
                if (maxSubs > 0u)
                {
                    SbzEncSubMeta sm;
                    sm.subStart = subStart;
                    sm.ub = zblock;
                    sm.seqStart = blockSeqStart;
                    sm.nbSeq = ns - blockSeqStart;
                    sm.litCount = subLitCount;
                    sm.flags = (subPieceCount == 1u && subFirstPieceRaw) ? 2u : 0u;
                    outSubMeta[b * maxSubs + numZstd] = sm;
                }
                ns += 1u;
                numZstd += 1u;
                blockSeqStart = ns;
                subStart += zblock;
                zblock = 0u;
                subLitCount = 0u;
                subPieceCount = 0u;
                subFirstPieceRaw = false;
                emittedDelim = true;
                if (k == 0u)
                    l = tailLit;
            }
            else if (ns > blockSeqStart && k > 0u)
            {
                const SbzEncSeq firstSeq = outSeqs[slotStart];
                const SbzEncSeq prevSeq = outSeqs[outBase + ns - 1u];
                const uint32_t firstLit = sbz_seq_lit(firstSeq);
                const uint32_t firstMl = sbz_seq_ml(firstSeq);
                const uint32_t firstOff = sbz_seq_off(firstSeq);
                const uint32_t prevLit = sbz_seq_lit(prevSeq);
                const uint32_t prevMl = sbz_seq_ml(prevSeq);
                const uint32_t prevOff = sbz_seq_off(prevSeq);
                if (lit0 == 0u && firstLit == 0u && firstMl > 0u &&
                    firstOff == prevOff)
                {
                    outSeqs[outBase + ns - 1u] = sbz_seq_pack(prevLit, prevMl + firstMl, prevOff);
                    qStart = 1u;
                }
            }

            if (qStart == 0u && k > 0u)
            {
                const SbzEncSeq firstSeq = outSeqs[slotStart];
                const uint32_t firstLit = sbz_seq_lit(firstSeq) + (emittedDelim ? 0u : lit0);
                outSeqs[outBase + ns] = sbz_seq_pack(firstLit, sbz_seq_ml(firstSeq), sbz_seq_off(firstSeq));
                ns += 1u;
                qStart = 1u;
            }

            for (uint32_t q = qStart; q < k; ++q)
            {
                outSeqs[outBase + ns] = outSeqs[slotStart + q];
                ns += 1u;
            }

            if (subPieceCount == 0u)
                subFirstPieceRaw = (p < firstCompPlane);
            subPieceCount += 1u;
            subLitCount += lits;
            lit = l;
            zblock += plen;
            alone = dense;
            total += lits;
        }

        outSeqs[outBase + ns] = sbz_seq_pack(lit, 0u, 0u);
        if (maxSubs > 0u)
        {
            SbzEncSubMeta sm;
            sm.subStart = subStart;
            sm.ub = zblock;
            sm.seqStart = blockSeqStart;
            sm.nbSeq = ns - blockSeqStart;
            sm.litCount = subLitCount;
            sm.flags = 1u | ((subPieceCount == 1u && subFirstPieceRaw) ? 2u : 0u);
            outSubMeta[b * maxSubs + numZstd] = sm;
        }
        ns += 1u;
        numZstd += 1u;

        inoutMeta[b].seqCount = ns;
        inoutMeta[b].totalLits = total;
        inoutMeta[b].numZstdBlocks = numZstd;
    }
}
