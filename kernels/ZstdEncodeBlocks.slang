// GPU bitshuffle-zstd block encoder (T19).
// One 256-thread workgroup per bitshuffle block.
// Writes each block's zstd frame to outSlots[b * slotStride ..] and populates
// outBlockSizes / outRecSizes for PrefixSum + ChunkCompact.
#include "slang_compat.h"
#include "zstdgpu_shaders.h"
#include "lib/zstd_encode.slangh"

groupshared uint32_t gsLitHist[256];
groupshared uint32_t gsHufCode[256];
groupshared uint32_t gsHufWeight[256];
groupshared uint32_t gsStreamSizes[4];
groupshared uint32_t gsShared[16];
// gsShared[0]: action (0=exit, 1=parallel raw copy, 2=compressed subblock, 3=4-stream huf, 4=skip)
// gsShared[1]: srcOff, gsShared[2]: dstOff, gsShared[3]: count
// gsShared[4]: litCount, gsShared[5]: seqStart, gsShared[6]: delimIdx, gsShared[7]: nbSeq
// gsShared[8]: litScratchBase, gsShared[9]: hufTempBase, gsShared[10]: segStride
// gsShared[11]: blkPayloadStart, gsShared[12]: litHdrBytes, gsShared[13]: hufWeightBytes
// gsShared[14]: isLastSub

uint32_t ze_write_lit_raw_hdr(RWStructuredBuffer<uint8_t> dst, uint32_t pos, uint32_t litCount)
{
    if (litCount < 32u)
    {
        dst[pos] = uint8_t(litCount << 3u);
        return 1u;
    }
    if (litCount < 4096u)
    {
        zstd_put_le16(dst, pos, (litCount << 4u) | (1u << 2u));
        return 2u;
    }
    zstd_put_le24(dst, pos, (litCount << 4u) | (3u << 2u));
    return 3u;
}

uint32_t ze_write_lit_rle_hdr(RWStructuredBuffer<uint8_t> dst, uint32_t pos, uint32_t litCount, uint8_t val)
{
    uint32_t hlen = 0u;
    if (litCount < 32u)
    {
        dst[pos] = uint8_t((litCount << 3u) | 1u);
        hlen = 1u;
    }
    else if (litCount < 4096u)
    {
        zstd_put_le16(dst, pos, (litCount << 4u) | (1u << 2u) | 1u);
        hlen = 2u;
    }
    else
    {
        zstd_put_le24(dst, pos, (litCount << 4u) | (3u << 2u) | 1u);
        hlen = 3u;
    }
    dst[pos + hlen] = val;
    return hlen + 1u;
}

uint32_t ze_write_lit_cmp_hdr(RWStructuredBuffer<uint8_t> dst, uint32_t pos,
                              uint32_t sizeFmt, uint32_t regenSize, uint32_t compSize)
{
    if (sizeFmt <= 1u)
    {
        zstd_put_le24(dst, pos, 2u | (sizeFmt << 2u) | (regenSize << 4u) | (compSize << 14u));
        return 3u;
    }
    if (sizeFmt == 2u)
    {
        zstd_put_le32(dst, pos, 2u | (2u << 2u) | (regenSize << 4u) | (compSize << 18u));
        return 4u;
    }
    const uint64_t v = uint64_t(2u) | (uint64_t(3u) << 2u) |
                       (uint64_t(regenSize) << 4u) | (uint64_t(compSize) << 22u);
    zstd_put_le32(dst, pos, uint32_t(v & 0xffffffffull));
    dst[pos + 4u] = uint8_t((v >> 32u) & 0xffu);
    return 5u;
}

uint32_t ze_write_nb_seq(RWStructuredBuffer<uint8_t> dst, uint32_t pos, uint32_t nbSeq)
{
    if (nbSeq < 128u)
    {
        dst[pos] = uint8_t(nbSeq);
        return 1u;
    }
    if (nbSeq < 0x7f00u)
    {
        dst[pos] = uint8_t((nbSeq >> 8u) + 128u);
        dst[pos + 1u] = uint8_t(nbSeq & 0xffu);
        return 2u;
    }
    dst[pos] = 255u;
    zstd_put_le16(dst, pos + 1u, nbSeq - 0x7f00u);
    return 3u;
}

uint32_t ze_encode_huf_stream(RWStructuredBuffer<uint8_t> lits, uint32_t litBase,
                              uint32_t start, uint32_t count,
                              RWStructuredBuffer<uint8_t> dst, uint32_t dstPos)
{
    ZstdBitWriter bw;
    zbw_init(bw, dstPos);
    for (int32_t i = int32_t(count) - 1; i >= 0; --i)
    {
        const uint8_t sym = lits[litBase + start + uint32_t(i)];
        const uint32_t hc = gsHufCode[sym];
        zbw_add_bits(bw, hc & 0xffffu, hc >> 16u);
        zbw_flush(bw, dst);
    }
    return zbw_close(bw, dst);
}

uint32_t ze_write_huf_weights(RWStructuredBuffer<uint8_t> dst, uint32_t pos, uint32_t maxSym)
{
    uint32_t wHist[64];
    for (uint32_t i = 0u; i < 64u; ++i)
        wHist[i] = 0u;
    uint32_t maxW = 0u;
    for (uint32_t s = 0u; s < maxSym; ++s)
    {
        const uint32_t w = gsHufWeight[s];
        wHist[w] += 1u;
        if (w > maxW)
            maxW = w;
    }
    uint32_t uniqueW = 0u;
    for (uint32_t w = 0u; w <= maxW; ++w)
    {
        if (wHist[w] > 0u)
            uniqueW += 1u;
    }

    const uint32_t directSize = (maxSym <= 128u) ? (1u + ((maxSym + 1u) >> 1u)) : 9999u;

    if (uniqueW >= 2u && maxSym >= 2u)
    {
        const uint32_t tableLog = 5u;
        int32_t norm[64];
        for (uint32_t i = 0u; i < 64u; ++i)
            norm[i] = 0;
        zstd_fse_normalize(wHist, norm, maxW, maxSym, tableLog);
        uint32_t stateTable[64];
        uint32_t symDeltaNbBits[64];
        int32_t symDeltaFindState[64];
        uint32_t symInitState[64];
        zstd_fse_build_ctable(norm, maxW, tableLog, stateTable, symDeltaNbBits, symDeltaFindState, symInitState);

        const uint32_t ncPos = pos + 1u;
        const uint32_t ncBytes = zstd_fse_write_ncount(dst, ncPos, norm, maxW, tableLog);
        ZstdBitWriter bw;
        zbw_init(bw, ncPos + ncBytes);

        uint32_t st0, st1;
        if ((maxSym & 1u) != 0u)
        {
            st0 = symInitState[gsHufWeight[maxSym - 1u]];
            st1 = symInitState[gsHufWeight[maxSym - 2u]];
        }
        else
        {
            st1 = symInitState[gsHufWeight[maxSym - 1u]];
            st0 = symInitState[gsHufWeight[maxSym - 2u]];
        }
        for (int32_t idx = int32_t(maxSym) - 3; idx >= 0; --idx)
        {
            const uint32_t w = gsHufWeight[uint32_t(idx)];
            if ((uint32_t(idx) & 1u) == 0u)
                zstd_fse_encode_sym(bw, st0, w, stateTable, symDeltaNbBits, symDeltaFindState);
            else
                zstd_fse_encode_sym(bw, st1, w, stateTable, symDeltaNbBits, symDeltaFindState);
            zbw_flush(bw, dst);
        }
        const uint32_t tableSize = 1u << tableLog;
        zbw_add_bits(bw, st1 - tableSize, tableLog);
        zbw_flush(bw, dst);
        zbw_add_bits(bw, st0 - tableSize, tableLog);
        zbw_flush(bw, dst);
        const uint32_t bsBytes = zbw_close(bw, dst);
        const uint32_t fsePayload = ncBytes + bsBytes;
        if (fsePayload < 128u && (1u + fsePayload) < directSize)
        {
            dst[pos] = uint8_t(fsePayload);
            return 1u + fsePayload;
        }
    }

    if (maxSym > 128u)
        return 0u;

    dst[pos] = uint8_t(127u + maxSym);
    uint32_t p = pos + 1u;
    for (uint32_t s = 0u; s < maxSym; s += 2u)
    {
        const uint32_t w0 = gsHufWeight[s];
        const uint32_t w1 = (s + 1u < maxSym) ? gsHufWeight[s + 1u] : 0u;
        dst[p++] = uint8_t((w0 << 4u) | w1);
    }
    return p - pos;
}

float ze_est_fse_bits(uint32_t counts[64], int32_t norm[64], uint32_t maxSym, uint32_t tableLog)
{
    float bits = 0.0f;
    for (uint32_t s = 0u; s <= maxSym; ++s)
    {
        if (counts[s] > 0u)
        {
            const uint32_t c = (norm[s] < 0) ? 1u : uint32_t(norm[s]);
            bits += float(counts[s]) * (float(tableLog) - log2(float(c)));
        }
    }
    return bits;
}

void ze_choose_seq_mode(uint32_t counts[64], int32_t defaultNorm[64], uint32_t defaultLog,
                        uint32_t maxSymLimit, uint32_t nbSeq,
                        out uint32_t mode, out uint32_t rleSym,
                        out int32_t chosenNorm[64], out uint32_t chosenLog, out uint32_t chosenMaxSym)
{
    for (uint32_t i = 0u; i < 64u; ++i)
        chosenNorm[i] = 0;

    uint32_t unique = 0u;
    uint32_t lastSym = 0u;
    for (uint32_t s = 0u; s <= maxSymLimit; ++s)
    {
        chosenNorm[s] = defaultNorm[s];
        if (counts[s] > 0u)
        {
            unique += 1u;
            lastSym = s;
        }
    }
    chosenMaxSym = lastSym;
    rleSym = lastSym;
    if (unique <= 1u)
    {
        mode = 1u; // RLE
        chosenLog = 0u;
        return;
    }

    const float predefBits = ze_est_fse_bits(counts, defaultNorm, lastSym, defaultLog);
    mode = 0u; // Predefined
    chosenLog = defaultLog;

    if (nbSeq >= 32u)
    {
        const uint32_t customLog = 6u;
        int32_t customNorm[64];
        for (uint32_t i = 0u; i < 64u; ++i)
            customNorm[i] = 0;
        zstd_fse_normalize(counts, customNorm, lastSym, nbSeq, customLog);
        const float customBits = ze_est_fse_bits(counts, customNorm, lastSym, customLog);
        if (customBits + 144.0f < predefBits)
        {
            mode = 2u; // FSE_Compressed
            chosenLog = customLog;
            for (uint32_t s = 0u; s <= lastSym; ++s)
                chosenNorm[s] = customNorm[s];
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(StructuredBuffer<uint8_t> inTransposed,
          StructuredBuffer<SbzEncBlockMeta> inMeta,
          RWStructuredBuffer<SbzEncSeq> inoutSeqs,
          RWStructuredBuffer<uint8_t> inoutLitScratch,
          RWStructuredBuffer<uint8_t> outSlots,
          RWStructuredBuffer<uint32_t> outBlockSizes,
          RWStructuredBuffer<uint32_t> outRecSizes,
          uint32_t elemSize, uint32_t seqStride, uint32_t slotStride,
          uint32_t litScratchStride, uint32_t blocksPerFrame,
          uint32_t numBlocks, uint32_t tgOffset,
          uint2 groupId2 : SV_GroupID, uint32_t t : SV_GroupThreadID)
{
    const uint32_t b = zstdgpu_ConvertTo32BitGroupId(groupId2, tgOffset);
    if (b >= numBlocks)
        return;

    const SbzEncBlockMeta meta = inMeta[b];
    const uint32_t nb = meta.blockBytes;
    const uint32_t tailBytes = (meta.flags >> 8u) & 0xffu;
    const uint32_t hdrLen = ((b % blocksPerFrame) == 0u) ? 12u : 0u;

    if (nb == 0u)
    {
        if (t == 0u)
        {
            outBlockSizes[b] = 0u;
            outRecSizes[b] = hdrLen + tailBytes;
        }
        return;
    }

    const uint32_t slotBase = b * slotStride;
    const uint32_t litBase = b * litScratchStride;
    const uint32_t seqBase = b * seqStride;

    // Fast path: all-constant block -> RLE frame (Erratum Guard 3: cap first RLE block at 131071)
    if (meta.totalLits == 1u)
    {
        if (t == 0u)
        {
            uint32_t pos = zstd_write_fh(outSlots, slotBase, nb);
            const uint8_t val = inTransposed[meta.outByteOff];
            uint32_t done = 0u;
            uint32_t subIdx = 0u;
            while (done < nb)
            {
                const uint32_t cap = (subIdx == 0u) ? 131071u : SBZ_ZSTD_BLOCKSIZE_MAX;
                const uint32_t rem = nb - done;
                const uint32_t rlen = (rem < cap) ? rem : cap;
                const uint32_t isLast = (done + rlen == nb) ? 1u : 0u;
                pos += zstd_write_bh(outSlots, slotBase + pos, isLast, 1u, rlen);
                outSlots[slotBase + pos] = val;
                pos += 1u;
                done += rlen;
                subIdx += 1u;
            }
            outBlockSizes[b] = pos;
            outRecSizes[b] = hdrLen + 4u + pos + tailBytes;
        }
        return;
    }

    const uint32_t plane = nb / (8u * elemSize);
    const uint32_t numSubs = meta.numZstdBlocks;

    // Persistent state on t == 0
    uint32_t pos = 0u;
    uint32_t subStart = 0u;
    uint32_t seqStart = 0u;
    uint32_t rep0 = 1u;
    uint32_t rep1 = 4u;
    uint32_t rep2 = 8u;
    bool rawProbeActive = (nb >= 8192u && plane >= 2048u && meta.zeroFrom > 0u);

    if (t == 0u)
        pos = zstd_write_fh(outSlots, slotBase, nb);

    for (uint32_t subIdx = 0u; subIdx < numSubs; ++subIdx)
    {
        if (t == 0u)
        {
            uint32_t q = seqStart;
            uint32_t ub = 0u;
            uint32_t litCount = 0u;
            while (true)
            {
                const SbzEncSeq s = inoutSeqs[seqBase + q];
                litCount += s.litLen;
                ub += s.litLen + s.matchLen;
                if (s.matchLen == 0u && s.offset == 0u)
                    break;
                q += 1u;
            }
            const uint32_t delimIdx = q;
            const uint32_t nbSeq = delimIdx - seqStart;
            const uint32_t isLastSub = (subIdx + 1u == numSubs) ? 1u : 0u;

            if (ub == 0u)
            {
                gsShared[0] = 4u; // skip empty sub-block (Erratum Guard 2)
            }
            else
            {
                bool emitRaw = false;
                if (rawProbeActive && ub == plane && subStart < meta.zeroFrom)
                {
                    bool byPrev = false;
                    const float saving = zstd_probe_plane(
                        inTransposed, meta.outByteOff + subStart,
                        meta.outByteOff + (subStart >= plane ? (subStart - plane) : 0u),
                        subStart > 0u, plane, byPrev);
                    if (saving < 2.0f)
                        emitRaw = true;
                    else
                        rawProbeActive = false;
                }
                else
                {
                    rawProbeActive = false;
                }

                if (emitRaw)
                {
                    pos += zstd_write_bh(outSlots, slotBase + pos, isLastSub, 0u, ub);
                    gsShared[0] = 1u;
                    gsShared[1] = meta.outByteOff + subStart;
                    gsShared[2] = slotBase + pos;
                    gsShared[3] = ub;
                    pos += ub;
                    subStart += ub;
                    seqStart = delimIdx + 1u;
                }
                else
                {
                    gsShared[0] = 2u;
                    gsShared[4] = litCount;
                    gsShared[5] = seqStart;
                    gsShared[6] = delimIdx;
                    gsShared[7] = nbSeq;
                    gsShared[14] = isLastSub;
                    gsShared[15] = ub;
                }
            }
        }
        AllMemoryBarrierWithGroupSync();

        const uint32_t action = gsShared[0];
        if (action == 4u)
            continue;
        if (action == 1u)
        {
            const uint32_t srcOff = gsShared[1];
            const uint32_t dstOff = gsShared[2];
            const uint32_t cnt = gsShared[3];
            for (uint32_t i = t; i < cnt; i += 256u)
                outSlots[dstOff + i] = inTransposed[srcOff + i];
            AllMemoryBarrierWithGroupSync();
            continue;
        }

        // Compressed sub-block: clear histogram & gather literals
        gsLitHist[t] = 0u;
        const uint32_t litCount = gsShared[4];
        const uint32_t sStart = gsShared[5];
        const uint32_t dIdx = gsShared[6];
        const uint32_t nbSeq = gsShared[7];
        const uint32_t ub = gsShared[15];

        if (nbSeq == 0u)
        {
            const uint32_t srcBase = meta.outByteOff + subStart;
            for (uint32_t i = t; i < litCount; i += 256u)
                inoutLitScratch[litBase + i] = inTransposed[srcBase + i];
        }
        else if (t == 0u)
        {
            uint32_t ip = subStart;
            uint32_t lp = 0u;
            for (uint32_t q = sStart; q <= dIdx; ++q)
            {
                const SbzEncSeq s = inoutSeqs[seqBase + q];
                for (uint32_t k = 0u; k < s.litLen; ++k)
                    inoutLitScratch[litBase + lp + k] = inTransposed[meta.outByteOff + ip + k];
                lp += s.litLen;
                ip += s.litLen + s.matchLen;
            }
        }
        AllMemoryBarrierWithGroupSync();

        for (uint32_t i = t; i < litCount; i += 256u)
        {
            const uint8_t v = inoutLitScratch[litBase + i];
            InterlockedAdd(gsLitHist[v], 1u);
        }
        AllMemoryBarrierWithGroupSync();

        // Phase A: t == 0 prepares Huffman tree + header or RLE/Raw literals
        uint32_t blkPayloadStart = 0u;
        uint32_t savedRep0 = rep0;
        uint32_t savedRep1 = rep1;
        uint32_t savedRep2 = rep2;

        if (t == 0u)
        {
            blkPayloadStart = pos + 3u; // reserve 3 bytes for Block_Header
            uint32_t p = blkPayloadStart;

            uint32_t uniqueLit = 0u;
            uint32_t firstSym = 0u;
            for (uint32_t s = 0u; s < 256u; ++s)
            {
                if (gsLitHist[s] > 0u)
                {
                    if (uniqueLit == 0u)
                        firstSym = s;
                    uniqueLit += 1u;
                }
            }

            gsShared[0] = 0u; // default: no parallel 4-stream needed

            if (litCount >= 4u && uniqueLit == 1u)
            {
                p += ze_write_lit_rle_hdr(outSlots, slotBase + p, litCount, uint8_t(firstSym));
                gsShared[11] = blkPayloadStart;
                gsShared[12] = p;
            }
            else if (litCount >= 32u && uniqueLit >= 2u)
            {
                uint32_t hCode[256];
                uint32_t hWeight[256];
                uint32_t bitsMax = 0u;
                uint32_t maxSym = 0u;
                zstd_build_huffman(gsLitHist, 11u, hCode, hWeight, bitsMax, maxSym);
                for (uint32_t s = 0u; s < 256u; ++s)
                {
                    gsHufCode[s] = hCode[s];
                    gsHufWeight[s] = hWeight[s];
                }

                // Size format: 0=1-stream(3B), 2=4-stream(4B), 3=4-stream(5B)
                const bool fourStream = (litCount >= 1024u);
                const uint32_t hdrBytes = !fourStream ? 3u : ((litCount < 16384u) ? 4u : 5u);
                const uint32_t wBytes = ze_write_huf_weights(outSlots, slotBase + p + hdrBytes, maxSym);

                if (wBytes == 0u)
                {
                    // Fallback to Raw literals
                    p += ze_write_lit_raw_hdr(outSlots, slotBase + p, litCount);
                    for (uint32_t i = 0u; i < litCount; ++i)
                        outSlots[slotBase + p + i] = inoutLitScratch[litBase + i];
                    p += litCount;
                    gsShared[11] = blkPayloadStart;
                    gsShared[12] = p;
                }
                else if (!fourStream)
                {
                    const uint32_t sBytes = ze_encode_huf_stream(
                        inoutLitScratch, litBase, 0u, litCount, outSlots, slotBase + p + hdrBytes + wBytes);
                    const uint32_t compSize = wBytes + sBytes;
                    if (hdrBytes + compSize < litCount && compSize < 1024u)
                    {
                        ze_write_lit_cmp_hdr(outSlots, slotBase + p, 0u, litCount, compSize);
                        p += hdrBytes + compSize;
                    }
                    else
                    {
                        p += ze_write_lit_raw_hdr(outSlots, slotBase + p, litCount);
                        for (uint32_t i = 0u; i < litCount; ++i)
                            outSlots[slotBase + p + i] = inoutLitScratch[litBase + i];
                        p += litCount;
                    }
                    gsShared[11] = blkPayloadStart;
                    gsShared[12] = p;
                }
                else
                {
                    const uint32_t seg = (litCount + 3u) >> 2u;
                    const uint32_t segStride = ((seg * 11u + 7u) >> 3u) + 16u;
                    gsShared[0] = 3u; // trigger 4-stream parallel encode
                    gsShared[8] = litBase;
                    gsShared[9] = slotBase + p + hdrBytes + wBytes + 6u;
                    gsShared[10] = segStride;
                    gsShared[11] = blkPayloadStart;
                    gsShared[12] = hdrBytes;
                    gsShared[13] = wBytes;
                    gsShared[1] = p; // litSectionStart (relative to slotBase)
                }
            }
            else
            {
                p += ze_write_lit_raw_hdr(outSlots, slotBase + p, litCount);
                for (uint32_t i = 0u; i < litCount; ++i)
                    outSlots[slotBase + p + i] = inoutLitScratch[litBase + i];
                p += litCount;
                gsShared[11] = blkPayloadStart;
                gsShared[12] = p;
            }
        }
        AllMemoryBarrierWithGroupSync();

        if (gsShared[0] == 3u && t < 4u)
        {
            const uint32_t seg = (litCount + 3u) >> 2u;
            const uint32_t st = t * seg;
            const uint32_t cnt = (t < 3u) ? seg : (litCount - 3u * seg);
            const uint32_t dstOff = gsShared[9] + t * gsShared[10];
            gsStreamSizes[t] = ze_encode_huf_stream(inoutLitScratch, gsShared[8], st, cnt, outSlots, dstOff);
        }
        AllMemoryBarrierWithGroupSync();

        // Phase B: t == 0 finalizes 4-stream literals + encodes sequences + checks erratum guards
        if (t == 0u)
        {
            uint32_t p = gsShared[12];
            if (gsShared[0] == 3u)
            {
                const uint32_t litSecStart = gsShared[1];
                const uint32_t hdrBytes = gsShared[12];
                const uint32_t wBytes = gsShared[13];
                const uint32_t jtPos = slotBase + litSecStart + hdrBytes + wBytes;
                const uint32_t tempBase = gsShared[9];
                const uint32_t segStride = gsShared[10];
                const uint32_t s0 = gsStreamSizes[0];
                const uint32_t s1 = gsStreamSizes[1];
                const uint32_t s2 = gsStreamSizes[2];
                const uint32_t s3 = gsStreamSizes[3];
                const uint32_t compSize = wBytes + 6u + s0 + s1 + s2 + s3;
                const uint32_t maxComp = (hdrBytes == 4u) ? 16384u : 262144u;

                if (s0 < 65536u && s1 < 65536u && s2 < 65536u && s3 < 65536u &&
                    (hdrBytes + compSize) < litCount && compSize < maxComp)
                {
                    zstd_put_le16(outSlots, jtPos, s0);
                    zstd_put_le16(outSlots, jtPos + 2u, s1);
                    zstd_put_le16(outSlots, jtPos + 4u, s2);
                    // Compact streams 1..3 tightly after stream 0
                    uint32_t dstCursor = jtPos + 6u + s0;
                    for (uint32_t stIdx = 1u; stIdx < 4u; ++stIdx)
                    {
                        const uint32_t srcCursor = tempBase + stIdx * segStride;
                        const uint32_t sz = gsStreamSizes[stIdx];
                        for (uint32_t i = 0u; i < sz; ++i)
                            outSlots[dstCursor + i] = outSlots[srcCursor + i];
                        dstCursor += sz;
                    }
                    const uint32_t sizeFmt = (hdrBytes == 4u) ? 2u : 3u;
                    ze_write_lit_cmp_hdr(outSlots, slotBase + litSecStart, sizeFmt, litCount, compSize);
                    p = litSecStart + hdrBytes + compSize;
                }
                else
                {
                    p = litSecStart;
                    p += ze_write_lit_raw_hdr(outSlots, slotBase + p, litCount);
                    for (uint32_t i = 0u; i < litCount; ++i)
                        outSlots[slotBase + p + i] = inoutLitScratch[litBase + i];
                    p += litCount;
                }
            }

            // Sequences section
            if (nbSeq == 0u)
            {
                outSlots[slotBase + p] = 0u;
                p += 1u;
            }
            else
            {
                p += ze_write_nb_seq(outSlots, slotBase + p, nbSeq);

                uint32_t histLL[64];
                uint32_t histOF[64];
                uint32_t histML[64];
                for (uint32_t i = 0u; i < 64u; ++i)
                {
                    histLL[i] = 0u;
                    histOF[i] = 0u;
                    histML[i] = 0u;
                }

                // Forward pass: resolve repcodes and store offVal in inoutSeqs[q].offset
                for (uint32_t q = sStart; q < dIdx; ++q)
                {
                    const SbzEncSeq s = inoutSeqs[seqBase + q];
                    const uint32_t off = s.offset;
                    uint32_t offVal = 0u;
                    if (s.litLen > 0u)
                    {
                        if (off == rep0)
                        {
                            offVal = 1u;
                        }
                        else if (off == rep1)
                        {
                            offVal = 2u;
                            rep1 = rep0;
                            rep0 = off;
                        }
                        else if (off == rep2)
                        {
                            offVal = 3u;
                            rep2 = rep1;
                            rep1 = rep0;
                            rep0 = off;
                        }
                        else
                        {
                            offVal = off + 3u;
                            rep2 = rep1;
                            rep1 = rep0;
                            rep0 = off;
                        }
                    }
                    else
                    {
                        if (off == rep1)
                        {
                            offVal = 1u;
                            rep1 = rep0;
                            rep0 = off;
                        }
                        else if (off == rep2)
                        {
                            offVal = 2u;
                            rep2 = rep1;
                            rep1 = rep0;
                            rep0 = off;
                        }
                        else if (off + 1u == rep0 && off > 0u)
                        {
                            offVal = 3u;
                            rep2 = rep1;
                            rep1 = rep0;
                            rep0 = off;
                        }
                        else
                        {
                            offVal = off + 3u;
                            rep2 = rep1;
                            rep1 = rep0;
                            rep0 = off;
                        }
                    }
                    inoutSeqs[seqBase + q].offset = offVal;

                    uint32_t cLL, bLL, eLL, cML, bML, eML, cOF, bOF, eOF;
                    zstd_ll_code(s.litLen, cLL, bLL, eLL);
                    zstd_ml_code(s.matchLen, cML, bML, eML);
                    zstd_of_code(offVal, cOF, bOF, eOF);
                    histLL[cLL] += 1u;
                    histOF[cOF] += 1u;
                    histML[cML] += 1u;
                }

                int32_t defLL[64], defOF[64], defML[64];
                for (uint32_t i = 0u; i < 64u; ++i)
                {
                    defLL[i] = (i < 36u) ? kLLDefaultNorm[i] : 0;
                    defOF[i] = (i < 29u) ? kOFDefaultNorm[i] : 0;
                    defML[i] = (i < 53u) ? kMLDefaultNorm[i] : 0;
                }

                uint32_t mLL, rLL, logLL, maxLL;
                uint32_t mOF, rOF, logOF, maxOF;
                uint32_t mML, rML, logML, maxML;
                int32_t normLL[64], normOF[64], normML[64];

                ze_choose_seq_mode(histLL, defLL, 6u, 35u, nbSeq, mLL, rLL, normLL, logLL, maxLL);
                ze_choose_seq_mode(histOF, defOF, 5u, 28u, nbSeq, mOF, rOF, normOF, logOF, maxOF);
                ze_choose_seq_mode(histML, defML, 6u, 52u, nbSeq, mML, rML, normML, logML, maxML);

                outSlots[slotBase + p] = uint8_t((mLL << 6u) | (mOF << 4u) | (mML << 2u));
                p += 1u;

                uint32_t stLL[64], dnbLL[64], initLL[64]; int32_t dfsLL[64];
                uint32_t stOF[64], dnbOF[64], initOF[64]; int32_t dfsOF[64];
                uint32_t stML[64], dnbML[64], initML[64]; int32_t dfsML[64];

                if (mLL == 1u)
                {
                    outSlots[slotBase + p++] = uint8_t(rLL);
                }
                else
                {
                    if (mLL == 2u)
                        p += zstd_fse_write_ncount(outSlots, slotBase + p, normLL, maxLL, logLL);
                    zstd_fse_build_ctable(normLL, (mLL == 0u) ? 35u : maxLL, logLL, stLL, dnbLL, dfsLL, initLL);
                }

                if (mOF == 1u)
                {
                    outSlots[slotBase + p++] = uint8_t(rOF);
                }
                else
                {
                    if (mOF == 2u)
                        p += zstd_fse_write_ncount(outSlots, slotBase + p, normOF, maxOF, logOF);
                    zstd_fse_build_ctable(normOF, (mOF == 0u) ? 28u : maxOF, logOF, stOF, dnbOF, dfsOF, initOF);
                }

                if (mML == 1u)
                {
                    outSlots[slotBase + p++] = uint8_t(rML);
                }
                else
                {
                    if (mML == 2u)
                        p += zstd_fse_write_ncount(outSlots, slotBase + p, normML, maxML, logML);
                    zstd_fse_build_ctable(normML, (mML == 0u) ? 52u : maxML, logML, stML, dnbML, dfsML, initML);
                }

                // Backward sequence bitstream
                ZstdBitWriter bw;
                zbw_init(bw, slotBase + p);

                uint32_t fseLL = 0u, fseOF = 0u, fseML = 0u;
                for (int32_t q = int32_t(dIdx) - 1; q >= int32_t(sStart); --q)
                {
                    const SbzEncSeq s = inoutSeqs[seqBase + uint32_t(q)];
                    uint32_t cLL, bLL, eLL, cML, bML, eML, cOF, bOF, eOF;
                    zstd_ll_code(s.litLen, cLL, bLL, eLL);
                    zstd_ml_code(s.matchLen, cML, bML, eML);
                    zstd_of_code(s.offset, cOF, bOF, eOF);

                    if (q == int32_t(dIdx) - 1)
                    {
                        fseLL = (mLL == 1u) ? 0u : initLL[cLL];
                        fseOF = (mOF == 1u) ? 0u : initOF[cOF];
                        fseML = (mML == 1u) ? 0u : initML[cML];
                    }
                    else
                    {
                        // Reverse of decoder's read_extra_bits_and_update_state: OF -> ML -> LL
                        if (mOF != 1u)
                        {
                            zstd_fse_encode_sym(bw, fseOF, cOF, stOF, dnbOF, dfsOF);
                            zbw_flush(bw, outSlots);
                        }
                        if (mML != 1u)
                        {
                            zstd_fse_encode_sym(bw, fseML, cML, stML, dnbML, dfsML);
                            zbw_flush(bw, outSlots);
                        }
                        if (mLL != 1u)
                        {
                            zstd_fse_encode_sym(bw, fseLL, cLL, stLL, dnbLL, dfsLL);
                            zbw_flush(bw, outSlots);
                        }
                    }

                    // Reverse of decoder's read_seq_bits_and_decompress: LL -> ML -> OF
                    zbw_add_bits(bw, eLL, bLL);
                    zbw_flush(bw, outSlots);
                    zbw_add_bits(bw, eML, bML);
                    zbw_flush(bw, outSlots);
                    zbw_add_bits(bw, eOF, bOF);
                    zbw_flush(bw, outSlots);
                }

                // Initial states in reverse of decoder's read order: ML -> OF -> LL
                if (mML != 1u)
                {
                    zbw_add_bits(bw, fseML - (1u << logML), logML);
                    zbw_flush(bw, outSlots);
                }
                if (mOF != 1u)
                {
                    zbw_add_bits(bw, fseOF - (1u << logOF), logOF);
                    zbw_flush(bw, outSlots);
                }
                if (mLL != 1u)
                {
                    zbw_add_bits(bw, fseLL - (1u << logLL), logLL);
                    zbw_flush(bw, outSlots);
                }

                p += zbw_close(bw, outSlots);
            }

            const uint32_t csize = p - blkPayloadStart;
            const uint32_t isLastSub = gsShared[14];

            // Erratum Guard 1 & 2: compressed block must shrink, be < 128 KiB, and not 0/0
            if (csize < ub && csize < SBZ_ZSTD_BLOCKSIZE_MAX && !(litCount == 0u && nbSeq == 0u))
            {
                zstd_write_bh(outSlots, slotBase + pos, isLastSub, 2u, csize);
                pos = p;
                gsShared[0] = 0u;
            }
            else
            {
                rep0 = savedRep0;
                rep1 = savedRep1;
                rep2 = savedRep2;
                pos += zstd_write_bh(outSlots, slotBase + pos, isLastSub, 0u, ub);
                gsShared[0] = 1u;
                gsShared[1] = meta.outByteOff + subStart;
                gsShared[2] = slotBase + pos;
                gsShared[3] = ub;
                pos += ub;
            }

            subStart += ub;
            seqStart = dIdx + 1u;
        }
        AllMemoryBarrierWithGroupSync();

        if (gsShared[0] == 1u)
        {
            const uint32_t srcOff = gsShared[1];
            const uint32_t dstOff = gsShared[2];
            const uint32_t cnt = gsShared[3];
            for (uint32_t i = t; i < cnt; i += 256u)
                outSlots[dstOff + i] = inTransposed[srcOff + i];
            AllMemoryBarrierWithGroupSync();
        }
    }

    if (t == 0u)
    {
        outBlockSizes[b] = pos;
        outRecSizes[b] = hdrLen + 4u + pos + tailBytes;
    }
}
