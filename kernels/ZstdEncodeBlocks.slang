// GPU bitshuffle-zstd block encoder (T19).
// One 32-thread warp per ZSTD sub-block; all Huffman/FSE scratch packed into
// 3,904 B of groupshared memory (<= 4 KB) for high SM occupancy and zero stack spills.
#include "slang_compat.h"
#include "zstdgpu_shaders.h"
#include "lib/zstd_encode.slangh"

groupshared uint32_t gsPool[768];       // 3,072 B
groupshared uint16_t gsHufCode[256];    //   512 B ((blen << 12) | code)
groupshared uint8_t  gsHufWeight[256];  //   256 B
groupshared uint32_t gsShared[16];      //    64 B

// Packed byte / halfword accessors into gsPool (single-thread writers only)
uint32_t gp_get_u8(uint32_t baseDw, uint32_t idx)
{
    return (gsPool[baseDw + (idx >> 2u)] >> ((idx & 3u) << 3u)) & 0xffu;
}

void gp_set_u8(uint32_t baseDw, uint32_t idx, uint32_t val)
{
    const uint32_t dw = baseDw + (idx >> 2u);
    const uint32_t sh = (idx & 3u) << 3u;
    gsPool[dw] = (gsPool[dw] & ~(0xffu << sh)) | ((val & 0xffu) << sh);
}

uint32_t gp_get_u16(uint32_t baseDw, uint32_t idx)
{
    return (gsPool[baseDw + (idx >> 1u)] >> ((idx & 1u) << 4u)) & 0xffffu;
}

void gp_set_u16(uint32_t baseDw, uint32_t idx, uint32_t val)
{
    const uint32_t dw = baseDw + (idx >> 1u);
    const uint32_t sh = (idx & 1u) << 4u;
    gsPool[dw] = (gsPool[dw] & ~(0xffffu << sh)) | ((val & 0xffffu) << sh);
}

int32_t gp_get_i16(uint32_t baseDw, uint32_t idx)
{
    const uint32_t u = gp_get_u16(baseDw, idx);
    return (u >= 0x8000u) ? (int32_t(u) - 65536) : int32_t(u);
}

void gp_set_i16(uint32_t baseDw, uint32_t idx, int32_t val)
{
    gp_set_u16(baseDw, idx, uint32_t(val) & 0xffffu);
}

void ze_fse_normalize(uint32_t cntBase, uint32_t normBase,
                      uint32_t maxSym, uint32_t total, uint32_t tableLog)
{
    for (uint32_t i = 0u; i < 64u; ++i)
        gsPool[normBase + i] = 0u;

    const uint32_t tableSize = 1u << tableLog;
    const uint32_t lowThresh = total >> tableLog;
    const uint32_t lowOne = (total * 3u) >> (tableLog + 1u);
    uint32_t distributed = 0u;
    uint32_t remTotal = total;
    uint32_t maxCount = 0u;
    uint32_t maxIdx = 0u;

    for (uint32_t s = 0u; s <= maxSym; ++s)
    {
        const uint32_t c = gsPool[cntBase + s];
        if (c == 0u)
        {
            gsPool[normBase + s] = 0u;
        }
        else if (c <= lowThresh)
        {
            gsPool[normBase + s] = asuint(int32_t(-1));
            distributed += 1u;
            remTotal -= c;
        }
        else if (c <= lowOne)
        {
            gsPool[normBase + s] = 1u;
            distributed += 1u;
            remTotal -= c;
        }
        else
        {
            gsPool[normBase + s] = asuint(int32_t(-2));
            if (c > maxCount)
            {
                maxCount = c;
                maxIdx = s;
            }
        }
    }

    uint32_t toDistribute = tableSize - distributed;
    if (toDistribute == 0u)
        return;

    if (remTotal == 0u)
    {
        for (uint32_t s = 0u; s <= maxSym; ++s)
        {
            const int32_t v = asint(gsPool[normBase + s]);
            if (v > 0)
            {
                gsPool[normBase + s] = asuint(v + int32_t(toDistribute));
                return;
            }
        }
        for (uint32_t s = 0u; s <= maxSym; ++s)
        {
            if (asint(gsPool[normBase + s]) == -1)
            {
                gsPool[normBase + s] = 1u + toDistribute;
                return;
            }
        }
        return;
    }

    uint32_t assigned = 0u;
    for (uint32_t s = 0u; s <= maxSym; ++s)
    {
        if (asint(gsPool[normBase + s]) == -2)
        {
            uint32_t n = (gsPool[cntBase + s] * toDistribute) / remTotal;
            if (n == 0u)
                n = 1u;
            gsPool[normBase + s] = n;
            assigned += n;
        }
    }

    int32_t diff = int32_t(toDistribute) - int32_t(assigned);
    if (diff > 0)
    {
        gsPool[normBase + maxIdx] = asuint(asint(gsPool[normBase + maxIdx]) + diff);
    }
    else if (diff < 0)
    {
        uint32_t need = uint32_t(-diff);
        const int32_t mv = asint(gsPool[normBase + maxIdx]);
        if (mv > int32_t(need))
        {
            gsPool[normBase + maxIdx] = asuint(mv - int32_t(need));
        }
        else
        {
            for (uint32_t s = 0u; s <= maxSym && need > 0u; ++s)
            {
                const int32_t nv = asint(gsPool[normBase + s]);
                if (nv > 1)
                {
                    const uint32_t take = uint32_t(nv - 1);
                    const uint32_t d = (take < need) ? take : need;
                    gsPool[normBase + s] = asuint(nv - int32_t(d));
                    need -= d;
                }
            }
        }
    }
}

uint32_t ze_fse_write_ncount(RWStructuredBuffer<uint8_t> dst, uint32_t pos,
                             uint32_t normBase, uint32_t maxSym, uint32_t tableLog)
{
    const uint32_t startPos = pos;
    const uint32_t tableSize = 1u << tableLog;
    int32_t remaining = int32_t(tableSize) + 1;
    int32_t threshold = int32_t(tableSize);
    uint32_t nbBits = tableLog + 1u;
    uint32_t bitStream = tableLog - 5u;
    uint32_t bitCount = 4u;
    uint32_t symbol = 0u;
    const uint32_t alphabetSize = maxSym + 1u;
    bool prevIs0 = false;

    while (symbol < alphabetSize && remaining > 1)
    {
        if (prevIs0)
        {
            uint32_t start = symbol;
            while (symbol < alphabetSize && asint(gsPool[normBase + symbol]) == 0)
                symbol += 1u;
            if (symbol == alphabetSize)
                break;
            while (symbol >= start + 24u)
            {
                start += 24u;
                bitStream += 0xffffu << bitCount;
                dst[pos] = uint8_t(bitStream & 0xffu);
                dst[pos + 1u] = uint8_t((bitStream >> 8u) & 0xffu);
                pos += 2u;
                bitStream >>= 16u;
            }
            while (symbol >= start + 3u)
            {
                start += 3u;
                bitStream += 3u << bitCount;
                bitCount += 2u;
            }
            bitStream += (symbol - start) << bitCount;
            bitCount += 2u;
            if (bitCount > 16u)
            {
                dst[pos] = uint8_t(bitStream & 0xffu);
                dst[pos + 1u] = uint8_t((bitStream >> 8u) & 0xffu);
                pos += 2u;
                bitStream >>= 16u;
                bitCount -= 16u;
            }
        }
        {
            int32_t count = asint(gsPool[normBase + symbol++]);
            const int32_t maxVal = (2 * threshold - 1) - remaining;
            remaining -= (count < 0) ? -count : count;
            count += 1;
            const bool lessThanMax = (count < maxVal);
            if (count >= threshold)
                count += maxVal;
            bitStream += uint32_t(count) << bitCount;
            bitCount += nbBits - (lessThanMax ? 1u : 0u);
            prevIs0 = (count == 1);
            while (remaining < threshold)
            {
                nbBits -= 1u;
                threshold >>= 1;
            }
        }
        if (bitCount > 16u)
        {
            dst[pos] = uint8_t(bitStream & 0xffu);
            dst[pos + 1u] = uint8_t((bitStream >> 8u) & 0xffu);
            pos += 2u;
            bitStream >>= 16u;
            bitCount -= 16u;
        }
    }

    if (bitCount > 0u)
    {
        dst[pos] = uint8_t(bitStream & 0xffu);
        if (bitCount > 8u)
            dst[pos + 1u] = uint8_t((bitStream >> 8u) & 0xffu);
        pos += (bitCount + 7u) >> 3u;
    }
    return pos - startPos;
}

// Compact 128-dword CTable slot layout at ctabBase:
//   +0..63:    dnb[64]  (uint32_t)
//   +64..95:   dfs[64]  (int16_t)
//   +96..111:  st[64]   (uint8_t)
//   +112..127: init[64] (uint8_t)
// Scratch tmpBase uses 48 dwords: tableSym(16), cumul(16), cursor(16) as uint8_t.
void ze_fse_build_ctable(uint32_t normBase, uint32_t maxSym, uint32_t tableLog,
                         uint32_t ctabBase, uint32_t tmpBase)
{
    const uint32_t dnbBase = ctabBase;
    const uint32_t dfsBase = ctabBase + 64u;
    const uint32_t stBase = ctabBase + 96u;
    const uint32_t initBase = ctabBase + 112u;
    const uint32_t tableSymBase = tmpBase;
    const uint32_t cumulBase = tmpBase + 16u;
    const uint32_t cursorBase = tmpBase + 32u;

    const uint32_t tableSize = 1u << tableLog;
    const uint32_t tableMask = tableSize - 1u;
    const uint32_t step = (tableSize >> 1u) + (tableSize >> 3u) + 3u;
    uint32_t highThreshold = tableMask;

    for (uint32_t i = 0u; i < 64u; ++i)
        gsPool[dnbBase + i] = 0u;
    for (uint32_t i = 0u; i < 64u; ++i)
        gsPool[dfsBase + i] = 0u;
    for (uint32_t i = 0u; i < 48u; ++i)
        gsPool[tmpBase + i] = 0u;

    uint32_t total = 0u;
    for (uint32_t s = 0u; s <= maxSym; ++s)
    {
        gp_set_u8(cumulBase, s, total);
        const int32_t n = asint(gsPool[normBase + s]);
        if (n == -1)
        {
            gp_set_u8(tableSymBase, highThreshold, s);
            highThreshold -= 1u;
            total += 1u;
        }
        else if (n > 0)
        {
            total += uint32_t(n);
        }
    }

    uint32_t pos = 0u;
    for (uint32_t s = 0u; s <= maxSym; ++s)
    {
        const int32_t nv = asint(gsPool[normBase + s]);
        if (nv > 0)
        {
            const uint32_t n = uint32_t(nv);
            for (uint32_t i = 0u; i < n; ++i)
            {
                gp_set_u8(tableSymBase, pos, s);
                pos = (pos + step) & tableMask;
                while (pos > highThreshold)
                    pos = (pos + step) & tableMask;
            }
        }
    }

    for (uint32_t s = 0u; s <= maxSym; ++s)
        gp_set_u8(cursorBase, s, gp_get_u8(cumulBase, s));

    for (uint32_t u = 0u; u < tableSize; ++u)
    {
        const uint32_t s = gp_get_u8(tableSymBase, u);
        const uint32_t idx = gp_get_u8(cursorBase, s);
        gp_set_u8(cursorBase, s, idx + 1u);
        gp_set_u8(stBase, idx, tableSize + u);
    }

    for (uint32_t s = 0u; s <= maxSym; ++s)
    {
        const int32_t n = asint(gsPool[normBase + s]);
        if (n == 0)
            continue;
        const uint32_t c = (n < 0) ? 1u : uint32_t(n);
        const uint32_t maxBitsOut = tableLog - zstd_highbit32(c);
        const uint32_t minStatePlus = c << maxBitsOut;
        const uint32_t cum = gp_get_u8(cumulBase, s);
        gsPool[dnbBase + s] = (maxBitsOut << 16u) - minStatePlus;
        gp_set_i16(dfsBase, s, int32_t(cum) - int32_t(c));
        gp_set_u8(initBase, s, gp_get_u8(stBase, cum));
    }
}

void ze_fse_encode_sym(inout ZstdBitWriter bw, inout uint32_t state, uint32_t sym, uint32_t ctabBase)
{
    const uint32_t nbBitsOut = (state + gsPool[ctabBase + sym]) >> 16u;
    const uint32_t bits = state & ((1u << nbBitsOut) - 1u);
    zbw_add_bits(bw, bits, nbBitsOut);
    const int32_t sub = int32_t(state >> nbBitsOut) + gp_get_i16(ctabBase + 64u, sym);
    state = gp_get_u8(ctabBase + 96u, uint32_t(sub));
}

uint32_t ze_node_weight(uint32_t i, uint32_t n)
{
    return (i < n) ? (gsPool[256u + i] >> 8u) : gsPool[512u + i - n];
}

// Warp-parallel length-limited Huffman builder using gsPool[0..767].
// litHist starts in gsPool[0..255]. All 32 lanes must enter together.
void ze_build_huffman_warp(uint32_t maxBitsLimit, uint32_t t,
                           out uint32_t outBitsMax, out uint32_t outMaxSym)
{
    for (uint32_t s = t; s < 256u; s += 32u)
    {
        gsHufCode[s] = 0u;
        gsHufWeight[s] = 0u;
    }

    uint32_t n = 0u;
    uint32_t maxSym = 0u;
    for (uint32_t base = 0u; base < 256u; base += 32u)
    {
        const uint32_t s = base + t;
        const uint32_t c = gsPool[s];
        const bool has = (c > 0u);
        const uint32_t pos = WavePrefixSum(has ? 1u : 0u);
        const uint32_t cnt = WaveActiveSum(has ? 1u : 0u);
        if (has)
            gsPool[256u + n + pos] = (c << 8u) | s;
        n += cnt;
        const uint32_t m = WaveActiveMax(has ? s : 0u);
        if (cnt > 0u)
            maxSym = m;
    }

    const uint32_t sortN = (n <= 32u) ? 32u : ((n <= 64u) ? 64u : ((n <= 128u) ? 128u : 256u));
    const uint32_t halfN = sortN >> 1u;

    for (uint32_t i = n + t; i < sortN; i += 32u)
        gsPool[256u + i] = 0xffffffffu;
    GroupMemoryBarrierWithGroupSync();

    outMaxSym = maxSym;
    if (n < 2u)
    {
        outBitsMax = (n == 1u) ? 1u : 0u;
        if (n == 1u && t == 0u)
        {
            const uint32_t s0 = gsPool[256u] & 0xffu;
            gsHufCode[s0] = uint16_t(1u << 12u);
            gsHufWeight[s0] = 1u;
        }
        GroupMemoryBarrierWithGroupSync();
        return;
    }

    // Power-of-two warp-parallel bitonic sort on gsPool[256..256+sortN-1]
    for (uint32_t k = 2u; k <= sortN; k <<= 1u)
    {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u)
        {
            for (uint32_t p = t; p < halfN; p += 32u)
            {
                const uint32_t i = ((p & ~(j - 1u)) << 1u) | (p & (j - 1u));
                const uint32_t ixj = i ^ j;
                const bool asc = ((i & k) == 0u);
                const uint32_t a = gsPool[256u + i];
                const uint32_t b = gsPool[256u + ixj];
                if ((a > b) == asc)
                {
                    gsPool[256u + i] = b;
                    gsPool[256u + ixj] = a;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (t == 0u)
    {
        // gsPool[0..255]:   packed children (right << 16) | left for internal nodes
        // gsPool[512..767]: internal node weights, then reused as 512 uint16_t depths
        uint32_t bitsMax = 0u;
        for (uint32_t iter = 0u; iter < 16u; ++iter)
        {
            uint32_t q1 = 0u;
            uint32_t q2 = n;
            uint32_t q2End = n;
            for (uint32_t k = 0u; k < n - 1u; ++k)
            {
                uint32_t a, b;
                if (q1 < n && (q2 >= q2End || ze_node_weight(q1, n) <= ze_node_weight(q2, n)))
                    a = q1++;
                else
                    a = q2++;
                if (q1 < n && (q2 >= q2End || ze_node_weight(q1, n) <= ze_node_weight(q2, n)))
                    b = q1++;
                else
                    b = q2++;
                gsPool[512u + k] = ze_node_weight(a, n) + ze_node_weight(b, n);
                gsPool[k] = (b << 16u) | a;
                q2End += 1u;
            }

            const uint32_t root = 2u * n - 2u;
            gp_set_u16(512u, root, 0u);
            for (int32_t idx = int32_t(root); idx >= int32_t(n); --idx)
            {
                const uint32_t d = gp_get_u16(512u, uint32_t(idx)) + 1u;
                const uint32_t packed = gsPool[uint32_t(idx) - n];
                gp_set_u16(512u, packed & 0xffffu, d);
                gp_set_u16(512u, packed >> 16u, d);
            }

            bitsMax = 0u;
            for (uint32_t i = 0u; i < n; ++i)
            {
                const uint32_t d = gp_get_u16(512u, i);
                if (d > bitsMax)
                    bitsMax = d;
            }
            if (bitsMax <= maxBitsLimit)
                break;

            for (uint32_t i = 0u; i < n; ++i)
            {
                const uint32_t item = gsPool[256u + i];
                const uint32_t cv = item >> 8u;
                const uint32_t nv = (cv > 1u) ? (cv >> 1u) : 1u;
                gsPool[256u + i] = (nv << 8u) | (item & 0xffu);
            }
        }

        // Store symBits[256] in gsPool[0..63] (uint8_t)
        for (uint32_t i = 0u; i < 64u; ++i)
            gsPool[i] = 0u;
        for (uint32_t i = 0u; i < n; ++i)
        {
            const uint32_t s = gsPool[256u + i] & 0xffu;
            const uint32_t b = gp_get_u16(512u, i);
            gp_set_u8(0u, s, b);
            gsHufWeight[s] = uint8_t(bitsMax + 1u - b);
        }

        uint32_t rankCount[16];
        for (uint32_t r = 0u; r < 16u; ++r)
            rankCount[r] = 0u;
        for (uint32_t s = 0u; s <= maxSym; ++s)
        {
            const uint32_t b = gp_get_u8(0u, s);
            if (b > 0u)
                rankCount[b] += 1u;
        }

        uint32_t nextCode[16];
        uint32_t acc = 0u;
        for (uint32_t widx = 0u; widx < bitsMax; ++widx)
        {
            const uint32_t b = bitsMax - widx;
            nextCode[b] = acc >> widx;
            acc += rankCount[b] << widx;
        }

        for (uint32_t s = 0u; s <= maxSym; ++s)
        {
            const uint32_t b = gp_get_u8(0u, s);
            if (b > 0u)
            {
                const uint32_t code = nextCode[b];
                nextCode[b] = code + 1u;
                gsHufCode[s] = uint16_t((b << 12u) | code);
            }
        }
        gsShared[14] = bitsMax;
    }
    GroupMemoryBarrierWithGroupSync();
    outBitsMax = gsShared[14];
}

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

// Warp-parallel 32-lane Huffman stream encoder. All 32 lanes enter with uniform arguments.
// Packs 32 symbols/iter via WavePrefixSum + InterlockedOr in gsPool[0..11], writes coalesced
// directly to outSlots[dstPos..]. Returns 0 if output would exceed maxOutBytes.
uint32_t ze_encode_huf_stream_warp(RWStructuredBuffer<uint8_t> lits, uint32_t litBase,
                                   uint32_t start, uint32_t count,
                                   RWStructuredBuffer<uint8_t> dst, uint32_t dstPos,
                                   uint32_t maxOutBytes, uint32_t t)
{
    uint32_t carryBits = 0u;
    uint32_t carryVal = 0u;
    uint32_t written = 0u;
    uint32_t rem = count;

    while (rem > 0u)
    {
        const uint32_t chunk = (rem < 32u) ? rem : 32u;
        const uint32_t sym = (t < chunk) ? uint32_t(lits[litBase + start + rem - 1u - t]) : 0u;
        const uint32_t hc = (t < chunk) ? uint32_t(gsHufCode[sym]) : 0u;
        const uint32_t blen = hc >> 12u;
        const uint32_t code = hc & 0x0fffu;

        const uint32_t bitOff = carryBits + WavePrefixSum(blen);
        const uint32_t totalBits = carryBits + WaveActiveSum(blen);
        const uint32_t nBytes = totalBits >> 3u;

        if (written + nBytes + 1u > maxOutBytes)
            return 0u;

        if (t < 12u)
            gsPool[t] = (t == 0u) ? carryVal : 0u;
        GroupMemoryBarrierWithGroupSync();

        if (blen > 0u)
        {
            const uint32_t dw = bitOff >> 5u;
            const uint32_t sh = bitOff & 31u;
            InterlockedOr(gsPool[dw], code << sh);
            if (sh + blen > 32u)
                InterlockedOr(gsPool[dw + 1u], code >> (32u - sh));
        }
        GroupMemoryBarrierWithGroupSync();

        if (t < nBytes)
            dst[dstPos + written + t] = uint8_t((gsPool[t >> 2u] >> ((t & 3u) << 3u)) & 0xffu);
        if (t + 32u < nBytes)
            dst[dstPos + written + t + 32u] = uint8_t((gsPool[(t + 32u) >> 2u] >> (((t + 32u) & 3u) << 3u)) & 0xffu);

        carryBits = totalBits & 7u;
        carryVal = (carryBits > 0u)
            ? ((gsPool[nBytes >> 2u] >> ((nBytes & 3u) << 3u)) & ((1u << carryBits) - 1u))
            : 0u;
        written += nBytes;
        rem -= chunk;
    }

    if (t == 0u)
        dst[dstPos + written] = uint8_t((carryVal | (1u << carryBits)) & 0xffu);
    return written + 1u;
}

// Uses gsPool[0..303] (single-thread)
uint32_t ze_write_huf_weights(RWStructuredBuffer<uint8_t> dst, uint32_t pos, uint32_t maxSym)
{
    const uint32_t wHistBase = 0u;
    const uint32_t wNormBase = 64u;
    const uint32_t wCtabBase = 128u; // 128 dwords
    const uint32_t wTmpBase = 256u;  // 48 dwords

    for (uint32_t i = 0u; i < 64u; ++i)
        gsPool[wHistBase + i] = 0u;
    uint32_t maxW = 0u;
    for (uint32_t s = 0u; s < maxSym; ++s)
    {
        const uint32_t w = uint32_t(gsHufWeight[s]);
        gsPool[wHistBase + w] += 1u;
        if (w > maxW)
            maxW = w;
    }
    uint32_t uniqueW = 0u;
    for (uint32_t w = 0u; w <= maxW; ++w)
    {
        if (gsPool[wHistBase + w] > 0u)
            uniqueW += 1u;
    }

    const uint32_t directSize = (maxSym <= 128u) ? (1u + ((maxSym + 1u) >> 1u)) : 9999u;

    if (uniqueW >= 2u && maxSym >= 2u)
    {
        const uint32_t tableLog = 5u;
        ze_fse_normalize(wHistBase, wNormBase, maxW, maxSym, tableLog);
        ze_fse_build_ctable(wNormBase, maxW, tableLog, wCtabBase, wTmpBase);

        const uint32_t ncPos = pos + 1u;
        const uint32_t ncBytes = ze_fse_write_ncount(dst, ncPos, wNormBase, maxW, tableLog);
        ZstdBitWriter bw;
        zbw_init(bw, ncPos + ncBytes, pos + 1u + 128u);

        uint32_t st0, st1;
        if ((maxSym & 1u) != 0u)
        {
            st0 = gp_get_u8(wCtabBase + 112u, uint32_t(gsHufWeight[maxSym - 1u]));
            st1 = gp_get_u8(wCtabBase + 112u, uint32_t(gsHufWeight[maxSym - 2u]));
        }
        else
        {
            st1 = gp_get_u8(wCtabBase + 112u, uint32_t(gsHufWeight[maxSym - 1u]));
            st0 = gp_get_u8(wCtabBase + 112u, uint32_t(gsHufWeight[maxSym - 2u]));
        }
        for (int32_t idx = int32_t(maxSym) - 3; idx >= 0; --idx)
        {
            const uint32_t w = uint32_t(gsHufWeight[uint32_t(idx)]);
            if ((uint32_t(idx) & 1u) == 0u)
                ze_fse_encode_sym(bw, st0, w, wCtabBase);
            else
                ze_fse_encode_sym(bw, st1, w, wCtabBase);
            zbw_flush32(bw, dst);
        }
        const uint32_t tableSize = 1u << tableLog;
        zbw_add_bits(bw, st1 - tableSize, tableLog);
        zbw_add_bits(bw, st0 - tableSize, tableLog);
        const uint32_t bsBytes = zbw_close(bw, dst);
        const uint32_t fsePayload = ncBytes + bsBytes;
        if (bw.overflow == 0u && fsePayload < 128u && (1u + fsePayload) < directSize)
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
        const uint32_t w0 = uint32_t(gsHufWeight[s]);
        const uint32_t w1 = (s + 1u < maxSym) ? uint32_t(gsHufWeight[s + 1u]) : 0u;
        dst[p++] = uint8_t((w0 << 4u) | w1);
    }
    return p - pos;
}

float ze_est_fse_bits(uint32_t cntBase, uint32_t normBase, uint32_t maxSym, uint32_t tableLog)
{
    float bits = 0.0f;
    for (uint32_t s = 0u; s <= maxSym; ++s)
    {
        const uint32_t cnt = gsPool[cntBase + s];
        if (cnt > 0u)
        {
            const int32_t nv = asint(gsPool[normBase + s]);
            const uint32_t c = (nv < 0) ? 1u : uint32_t(nv);
            bits += float(cnt) * (float(tableLog) - log2(float(c)));
        }
    }
    return bits;
}

int32_t ze_default_norm(uint32_t kind, uint32_t s)
{
    if (kind == 0u)
        return (s < 36u) ? kLLDefaultNorm[s] : 0;
    if (kind == 1u)
        return (s < 29u) ? kOFDefaultNorm[s] : 0;
    return (s < 53u) ? kMLDefaultNorm[s] : 0;
}

void ze_choose_seq_mode(uint32_t cntBase, uint32_t chosenNormBase, uint32_t tmpNormBase,
                        uint32_t kind, uint32_t defaultLog, uint32_t maxSymLimit, uint32_t nbSeq,
                        out uint32_t mode, out uint32_t rleSym, out uint32_t chosenLog, out uint32_t chosenMaxSym)
{
    for (uint32_t i = 0u; i < 64u; ++i)
        gsPool[chosenNormBase + i] = 0u;

    uint32_t unique = 0u;
    uint32_t lastSym = 0u;
    for (uint32_t s = 0u; s <= maxSymLimit; ++s)
    {
        gsPool[chosenNormBase + s] = asuint(ze_default_norm(kind, s));
        if (gsPool[cntBase + s] > 0u)
        {
            unique += 1u;
            lastSym = s;
        }
    }
    chosenMaxSym = lastSym;
    rleSym = lastSym;
    if (unique <= 1u)
    {
        mode = 1u;
        chosenLog = 0u;
        return;
    }

    const float predefBits = ze_est_fse_bits(cntBase, chosenNormBase, lastSym, defaultLog);
    mode = 0u;
    chosenLog = defaultLog;

    if (nbSeq >= 32u)
    {
        const uint32_t customLog = 6u;
        ze_fse_normalize(cntBase, tmpNormBase, lastSym, nbSeq, customLog);
        const float customBits = ze_est_fse_bits(cntBase, tmpNormBase, lastSym, customLog);
        if (customBits + 144.0f < predefBits)
        {
            mode = 2u;
            chosenLog = customLog;
            for (uint32_t s = 0u; s <= lastSym; ++s)
                gsPool[chosenNormBase + s] = gsPool[tmpNormBase + s];
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void main(StructuredBuffer<uint8_t> inTransposed,
          StructuredBuffer<SbzEncBlockMeta> inMeta,
          StructuredBuffer<SbzEncSubMeta> inSubMeta,
          RWStructuredBuffer<SbzEncSeq> inoutSeqs,
          RWStructuredBuffer<uint8_t> inoutLitScratch,
          RWStructuredBuffer<uint8_t> outSlots,
          RWStructuredBuffer<uint32_t> outSubSizes,
          RWStructuredBuffer<uint32_t> outBlockSizes,
          RWStructuredBuffer<uint32_t> outRecSizes,
          uint32_t elemSize, uint32_t seqStride, uint32_t slotStride,
          uint32_t litScratchStride, uint32_t blocksPerFrame,
          uint32_t maxSubs, uint32_t numBlocks, uint32_t tgOffset,
          uint2 groupId2 : SV_GroupID, uint32_t t : SV_GroupThreadID)
{
    const uint32_t gid = zstdgpu_ConvertTo32BitGroupId(groupId2, tgOffset);
    const uint32_t subIdx = gid / numBlocks;
    const uint32_t b = gid % numBlocks;
    if (subIdx >= maxSubs)
        return;

    const SbzEncBlockMeta meta = inMeta[b];
    const uint32_t nb = meta.blockBytes;
    const uint32_t tailBytes = (meta.flags >> 8u) & 0xffu;
    const uint32_t hdrLen = ((b % blocksPerFrame) == 0u) ? 12u : 0u;

    if (nb == 0u)
    {
        if (subIdx == 0u && t == 0u)
        {
            outBlockSizes[b] = 0u;
            outRecSizes[b] = hdrLen + tailBytes;
        }
        return;
    }

    // Fast path: all-constant block -> RLE frame (Erratum Guard 3: cap first RLE block at 131071)
    if (meta.totalLits == 1u)
    {
        if (subIdx == 0u && t == 0u)
        {
            const uint32_t slotBase = b * slotStride;
            uint32_t pos = zstd_write_fh(outSlots, slotBase, nb);
            const uint8_t val = inTransposed[meta.outByteOff];
            uint32_t done = 0u;
            uint32_t rleIdx = 0u;
            while (done < nb)
            {
                const uint32_t cap = (rleIdx == 0u) ? 131071u : SBZ_ZSTD_BLOCKSIZE_MAX;
                const uint32_t rem = nb - done;
                const uint32_t rlen = (rem < cap) ? rem : cap;
                const uint32_t isLast = (done + rlen == nb) ? 1u : 0u;
                pos += zstd_write_bh(outSlots, slotBase + pos, isLast, 1u, rlen);
                outSlots[slotBase + pos] = val;
                pos += 1u;
                done += rlen;
                rleIdx += 1u;
            }
            outSubSizes[b * maxSubs] = pos;
            outBlockSizes[b] = pos;
            outRecSizes[b] = hdrLen + 4u + pos + tailBytes;
        }
        return;
    }

    if (subIdx >= meta.numZstdBlocks)
        return;

    const SbzEncSubMeta sub = inSubMeta[b * maxSubs + subIdx];
    const uint32_t ub = sub.ub;
    if (ub == 0u)
    {
        if (t == 0u)
            outSubSizes[b * maxSubs + subIdx] = 0u;
        return;
    }

    const uint32_t subSlotBase = b * slotStride + ((subIdx == 0u) ? 0u : (sub.subStart + subIdx * 256u));
    const uint32_t litBase = b * litScratchStride + sub.subStart;
    const uint32_t seqBase = b * seqStride;
    const uint32_t isLastSub = sub.flags & 1u;

    uint32_t pos = 0u;
    if (subIdx == 0u)
    {
        if (t == 0u)
            pos = zstd_write_fh(outSlots, subSlotBase, nb);
        pos = WaveReadLaneAt(pos, 0);
    }

    // Raw-probed plane fast path (decided by PacParse Phase 0)
    if ((sub.flags & 2u) != 0u)
    {
        if (t == 0u)
            pos += zstd_write_bh(outSlots, subSlotBase + pos, isLastSub, 0u, ub);
        pos = WaveReadLaneAt(pos, 0);
        const uint32_t srcOff = meta.outByteOff + sub.subStart;
        const uint32_t dstOff = subSlotBase + pos;
        for (uint32_t i = t; i < ub; i += 32u)
            outSlots[dstOff + i] = inTransposed[srcOff + i];
        pos += ub;
        if (t == 0u)
        {
            outSubSizes[b * maxSubs + subIdx] = pos;
            InterlockedAdd(outBlockSizes[b], pos);
            InterlockedAdd(outRecSizes[b], pos + ((subIdx == 0u) ? (hdrLen + 4u + tailBytes) : 0u));
        }
        return;
    }

    const uint32_t litCount = sub.litCount;
    const uint32_t sStart = sub.seqStart;
    const uint32_t nbSeq = sub.nbSeq;
    const uint32_t dIdx = sStart + nbSeq;

    const uint32_t blkPayloadStart = pos + 3u;
    uint32_t pAfterLit = blkPayloadStart;

    if (litCount < 4u)
    {
        if (t == 0u)
        {
            pAfterLit += ze_write_lit_raw_hdr(outSlots, subSlotBase + pAfterLit, litCount);
            if (litCount > 0u)
            {
                if (nbSeq == 0u)
                {
                    const uint32_t srcBase = meta.outByteOff + sub.subStart;
                    for (uint32_t i = 0u; i < litCount; ++i)
                        outSlots[subSlotBase + pAfterLit + i] = inTransposed[srcBase + i];
                }
                else
                {
                    uint32_t ip = sub.subStart;
                    uint32_t lp = 0u;
                    for (uint32_t q = sStart; q <= dIdx; ++q)
                    {
                        const SbzEncSeq s = inoutSeqs[seqBase + q];
                        const uint32_t ll = sbz_seq_lit(s);
                        for (uint32_t k = 0u; k < ll; ++k)
                            outSlots[subSlotBase + pAfterLit + lp + k] = inTransposed[meta.outByteOff + ip + k];
                        lp += ll;
                        ip += ll + sbz_seq_ml(s);
                    }
                }
                pAfterLit += litCount;
            }
        }
    }
    else
    {
        // Fused literal gather + histogram in gsPool[0..255]
        for (uint32_t i = t; i < 256u; i += 32u)
            gsPool[i] = 0u;
        GroupMemoryBarrierWithGroupSync();

        if (nbSeq == 0u)
        {
            const uint32_t srcBase = meta.outByteOff + sub.subStart;
            for (uint32_t i = t; i < litCount; i += 32u)
            {
                const uint8_t v = inTransposed[srcBase + i];
                inoutLitScratch[litBase + i] = v;
                InterlockedAdd(gsPool[v], 1u);
            }
        }
        else
        {
            uint32_t ip = sub.subStart;
            uint32_t lp = 0u;
            for (uint32_t q = sStart; q <= dIdx; ++q)
            {
                const SbzEncSeq s = inoutSeqs[seqBase + q];
                const uint32_t ll = sbz_seq_lit(s);
                for (uint32_t k = t; k < ll; k += 32u)
                {
                    const uint8_t v = inTransposed[meta.outByteOff + ip + k];
                    inoutLitScratch[litBase + lp + k] = v;
                    InterlockedAdd(gsPool[v], 1u);
                }
                lp += ll;
                ip += ll + sbz_seq_ml(s);
            }
        }
        AllMemoryBarrierWithGroupSync();

        uint32_t localUnique = 0u;
        uint32_t localFirst = 256u;
        float localClog2C = 0.0f;
        for (uint32_t s = t; s < 256u; s += 32u)
        {
            const uint32_t c = gsPool[s];
            if (c > 0u)
            {
                localUnique += 1u;
                if (s < localFirst)
                    localFirst = s;
                localClog2C += float(c) * log2(float(c));
            }
        }
        const uint32_t uniqueLit = WaveActiveSum(localUnique);
        const uint32_t firstSym = WaveActiveMin(localFirst);
        const float sumClog2C = WaveActiveSum(localClog2C);

        const float estBits = float(litCount) * log2(float(litCount)) - sumClog2C;
        const float hufOverhead = (litCount >= 1024u) ? 256.0f : 96.0f;
        const bool hufWorthTrying = (litCount >= 32u && uniqueLit >= 2u) &&
                                    (estBits + hufOverhead < float(litCount * 8u));

        bool copyRawLits = false;

    if (litCount >= 4u && uniqueLit == 1u)
    {
        if (t == 0u)
            pAfterLit += ze_write_lit_rle_hdr(outSlots, subSlotBase + pAfterLit, litCount, uint8_t(firstSym));
        pAfterLit = WaveReadLaneAt(pAfterLit, 0);
    }
    else if (hufWorthTrying)
    {
        uint32_t bitsMax = 0u;
        uint32_t maxSym = 0u;
        ze_build_huffman_warp(11u, t, bitsMax, maxSym);

        const bool fourStream = (litCount >= 1024u);
        const uint32_t hdrBytes = !fourStream ? 3u : ((litCount < 16384u) ? 4u : 5u);
        uint32_t wBytes = 0u;
        if (t == 0u)
            wBytes = ze_write_huf_weights(outSlots, subSlotBase + blkPayloadStart + hdrBytes, maxSym);
        wBytes = WaveReadLaneAt(wBytes, 0);

        if (wBytes == 0u)
        {
            copyRawLits = true;
        }
        else if (!fourStream)
        {
            const uint32_t maxComp = (litCount < 1024u) ? litCount : 1024u;
            const uint32_t budget = (maxComp > hdrBytes + wBytes + 1u)
                ? (maxComp - hdrBytes - wBytes - 1u) : 0u;
            const uint32_t sBytes = (budget > 0u)
                ? ze_encode_huf_stream_warp(
                    inoutLitScratch, litBase, 0u, litCount,
                    outSlots, subSlotBase + blkPayloadStart + hdrBytes + wBytes, budget, t)
                : 0u;
            const uint32_t compSize = wBytes + sBytes;
            if (sBytes > 0u && hdrBytes + compSize < litCount && compSize < 1024u)
            {
                if (t == 0u)
                    ze_write_lit_cmp_hdr(outSlots, subSlotBase + blkPayloadStart, 0u, litCount, compSize);
                pAfterLit = blkPayloadStart + hdrBytes + compSize;
            }
            else
            {
                copyRawLits = true;
            }
        }
        else
        {
            const uint32_t maxComp = (hdrBytes == 4u) ? 16384u : 262144u;
            const uint32_t totalBudget = ((litCount - hdrBytes) < maxComp) ? (litCount - hdrBytes - 1u) : (maxComp - 1u);
            uint32_t remBudget = (totalBudget > wBytes + 6u) ? (totalBudget - wBytes - 6u) : 0u;

            const uint32_t seg = (litCount + 3u) >> 2u;
            const uint32_t jtPos = subSlotBase + blkPayloadStart + hdrBytes + wBytes;
            uint32_t dstCur = jtPos + 6u;
            uint32_t sSizes[4];
            bool ok = (remBudget > 0u);
            for (uint32_t stIdx = 0u; stIdx < 4u; ++stIdx)
            {
                if (!ok)
                {
                    sSizes[stIdx] = 0u;
                    continue;
                }
                const uint32_t st = stIdx * seg;
                const uint32_t cnt = (stIdx < 3u) ? seg : (litCount - 3u * seg);
                const uint32_t smax = (remBudget < 65535u) ? remBudget : 65535u;
                const uint32_t sz = ze_encode_huf_stream_warp(
                    inoutLitScratch, litBase, st, cnt, outSlots, dstCur, smax, t);
                sSizes[stIdx] = sz;
                if (sz == 0u || sz >= 65536u)
                {
                    ok = false;
                }
                else
                {
                    dstCur += sz;
                    remBudget -= sz;
                }
            }

            const uint32_t compSize = wBytes + 6u + sSizes[0] + sSizes[1] + sSizes[2] + sSizes[3];
            if (ok && (hdrBytes + compSize) < litCount && compSize < maxComp)
            {
                if (t == 0u)
                {
                    zstd_put_le16(outSlots, jtPos, sSizes[0]);
                    zstd_put_le16(outSlots, jtPos + 2u, sSizes[1]);
                    zstd_put_le16(outSlots, jtPos + 4u, sSizes[2]);
                    const uint32_t sizeFmt = (hdrBytes == 4u) ? 2u : 3u;
                    ze_write_lit_cmp_hdr(outSlots, subSlotBase + blkPayloadStart, sizeFmt, litCount, compSize);
                }
                pAfterLit = blkPayloadStart + hdrBytes + compSize;
            }
            else
            {
                copyRawLits = true;
            }
        }
    }
    else
    {
        copyRawLits = true;
    }

    if (copyRawLits)
    {
        if (t == 0u)
            pAfterLit += ze_write_lit_raw_hdr(outSlots, subSlotBase + pAfterLit, litCount);
        pAfterLit = WaveReadLaneAt(pAfterLit, 0);
        if (litCount > 0u)
        {
            const uint32_t dstOff = subSlotBase + pAfterLit;
            for (uint32_t i = t; i < litCount; i += 32u)
                outSlots[dstOff + i] = inoutLitScratch[litBase + i];
            pAfterLit += litCount;
        }
    }

    AllMemoryBarrierWithGroupSync();
    }

    if (nbSeq > 0u)
    {
        for (uint32_t i = t; i < 192u; i += 32u)
            gsPool[i] = 0u;
        GroupMemoryBarrierWithGroupSync();
    }

    if (t == 0u)
    {
        // Slot bound invariant (CF-05): sub-block s owns [subSlotBase, subSlotBase + ub + 256)
        // in outSlots (blkPayloadStart <= 12, literals <= blkPayloadStart + ub + 5, FSE seq
        // headers <= 154 bytes only when p + 4 < maxCompPos, and the sequence bitwriter is
        // clamped to slotLimit = subSlotBase + maxCompPos <= subSlotBase + ub + 12).
        uint32_t p = pAfterLit;
        uint32_t seqOverflow = 0u;
        const uint32_t maxCompPos = blkPayloadStart + ub;
        const uint32_t slotLimit = subSlotBase + maxCompPos;
        if (nbSeq == 0u)
        {
            outSlots[subSlotBase + p] = 0u;
            p += 1u;
        }
        else if (p + 4u >= maxCompPos)
        {
            seqOverflow = 1u;
        }
        else
        {
            p += ze_write_nb_seq(outSlots, subSlotBase + p, nbSeq);

            // gsPool[0..767] sequence layout:
            //   [0..191]:   histLL, histOF, histML
            //   [192..255]: normCur
            //   [256..383]: ctabLL (128 dwords)
            //   [384..511]: ctabOF (128 dwords)
            //   [512..639]: ctabML (128 dwords)
            //   [640..703]: tmpNorm (64 dwords)
            //   [704..751]: tmpCtab (48 dwords)
            const uint32_t histLLBase = 0u;
            const uint32_t histOFBase = 64u;
            const uint32_t histMLBase = 128u;
            const uint32_t normCurBase = 192u;
            const uint32_t ctabLLBase = 256u;
            const uint32_t ctabOFBase = 384u;
            const uint32_t ctabMLBase = 512u;
            const uint32_t tmpNormBase = 640u;
            const uint32_t tmpCtabBase = 704u;

            uint32_t rep0 = 1u;
            uint32_t rep1 = 4u;
            uint32_t rep2 = 8u;
            uint32_t validReps = (subIdx == 0u) ? 3u : 0u;

            for (uint32_t q = sStart; q < dIdx; ++q)
            {
                const SbzEncSeq s = inoutSeqs[seqBase + q];
                const uint32_t off = sbz_seq_off(s);
                const uint32_t ll = sbz_seq_lit(s);
                const uint32_t ml = sbz_seq_ml(s);
                uint32_t offVal = 0u;
                if (ll > 0u)
                {
                    if (validReps >= 1u && off == rep0)
                    {
                        offVal = 1u;
                    }
                    else if (validReps >= 2u && off == rep1)
                    {
                        offVal = 2u; rep1 = rep0; rep0 = off;
                    }
                    else if (validReps >= 3u && off == rep2)
                    {
                        offVal = 3u; rep2 = rep1; rep1 = rep0; rep0 = off;
                    }
                    else
                    {
                        offVal = off + 3u;
                        rep2 = rep1; rep1 = rep0; rep0 = off;
                        if (validReps < 3u)
                            validReps += 1u;
                    }
                }
                else
                {
                    if (validReps >= 2u && off == rep1)
                    {
                        offVal = 1u; rep1 = rep0; rep0 = off;
                    }
                    else if (validReps >= 3u && off == rep2)
                    {
                        offVal = 2u; rep2 = rep1; rep1 = rep0; rep0 = off;
                    }
                    else if (validReps >= 1u && off + 1u == rep0 && off > 0u)
                    {
                        offVal = 3u;
                        rep2 = rep1; rep1 = rep0; rep0 = off;
                        if (validReps < 3u)
                            validReps += 1u;
                    }
                    else
                    {
                        offVal = off + 3u;
                        rep2 = rep1; rep1 = rep0; rep0 = off;
                        if (validReps < 3u)
                            validReps += 1u;
                    }
                }
                inoutSeqs[seqBase + q] = sbz_seq_with_off(s, offVal);

                uint32_t cLL, bLL, eLL, cML, bML, eML, cOF, bOF, eOF;
                zstd_ll_code(ll, cLL, bLL, eLL);
                zstd_ml_code(ml, cML, bML, eML);
                zstd_of_code(offVal, cOF, bOF, eOF);
                gsPool[histLLBase + cLL] += 1u;
                gsPool[histOFBase + cOF] += 1u;
                gsPool[histMLBase + cML] += 1u;
            }

            uint32_t mLL, rLL, logLL, maxLL;
            uint32_t mOF, rOF, logOF, maxOF;
            uint32_t mML, rML, logML, maxML;

            const uint32_t modesPos = subSlotBase + p;
            p += 1u;

            ze_choose_seq_mode(histLLBase, normCurBase, tmpNormBase, 0u, 6u, 35u, nbSeq, mLL, rLL, logLL, maxLL);
            if (mLL == 1u)
            {
                outSlots[subSlotBase + p++] = uint8_t(rLL);
            }
            else
            {
                if (mLL == 2u)
                    p += ze_fse_write_ncount(outSlots, subSlotBase + p, normCurBase, maxLL, logLL);
                ze_fse_build_ctable(normCurBase, (mLL == 0u) ? 35u : maxLL, logLL, ctabLLBase, tmpCtabBase);
            }

            ze_choose_seq_mode(histOFBase, normCurBase, tmpNormBase, 1u, 5u, 28u, nbSeq, mOF, rOF, logOF, maxOF);
            if (mOF == 1u)
            {
                outSlots[subSlotBase + p++] = uint8_t(rOF);
            }
            else
            {
                if (mOF == 2u)
                    p += ze_fse_write_ncount(outSlots, subSlotBase + p, normCurBase, maxOF, logOF);
                ze_fse_build_ctable(normCurBase, (mOF == 0u) ? 28u : maxOF, logOF, ctabOFBase, tmpCtabBase);
            }

            ze_choose_seq_mode(histMLBase, normCurBase, tmpNormBase, 2u, 6u, 52u, nbSeq, mML, rML, logML, maxML);
            if (mML == 1u)
            {
                outSlots[subSlotBase + p++] = uint8_t(rML);
            }
            else
            {
                if (mML == 2u)
                    p += ze_fse_write_ncount(outSlots, subSlotBase + p, normCurBase, maxML, logML);
                ze_fse_build_ctable(normCurBase, (mML == 0u) ? 52u : maxML, logML, ctabMLBase, tmpCtabBase);
            }

            outSlots[modesPos] = uint8_t((mLL << 6u) | (mOF << 4u) | (mML << 2u));

            if (p >= maxCompPos)
            {
                seqOverflow = 1u;
            }
            else
            {
                ZstdBitWriter bw;
                zbw_init(bw, subSlotBase + p, slotLimit);

                uint32_t fseLL = 0u, fseOF = 0u, fseML = 0u;
                for (int32_t q = int32_t(dIdx) - 1; q >= int32_t(sStart); --q)
                {
                    const SbzEncSeq s = inoutSeqs[seqBase + uint32_t(q)];
                    uint32_t cLL, bLL, eLL, cML, bML, eML, cOF, bOF, eOF;
                    zstd_ll_code(sbz_seq_lit(s), cLL, bLL, eLL);
                    zstd_ml_code(sbz_seq_ml(s), cML, bML, eML);
                    zstd_of_code(sbz_seq_off(s), cOF, bOF, eOF);

                    if (q == int32_t(dIdx) - 1)
                    {
                        fseLL = (mLL == 1u) ? 0u : gp_get_u8(ctabLLBase + 112u, cLL);
                        fseOF = (mOF == 1u) ? 0u : gp_get_u8(ctabOFBase + 112u, cOF);
                        fseML = (mML == 1u) ? 0u : gp_get_u8(ctabMLBase + 112u, cML);
                    }
                    else
                    {
                        if (mOF != 1u)
                            ze_fse_encode_sym(bw, fseOF, cOF, ctabOFBase);
                        if (mML != 1u)
                            ze_fse_encode_sym(bw, fseML, cML, ctabMLBase);
                        if (mLL != 1u)
                            ze_fse_encode_sym(bw, fseLL, cLL, ctabLLBase);
                        zbw_flush32(bw, outSlots);
                    }

                    zbw_add_bits(bw, eLL, bLL);
                    zbw_add_bits(bw, eML, bML);
                    zbw_flush32(bw, outSlots);
                    zbw_add_bits(bw, eOF, bOF);
                    zbw_flush32(bw, outSlots);
                    if (bw.overflow != 0u)
                        break;
                }

                if (bw.overflow == 0u)
                {
                    if (mML != 1u)
                        zbw_add_bits(bw, fseML - (1u << logML), logML);
                    if (mOF != 1u)
                        zbw_add_bits(bw, fseOF - (1u << logOF), logOF);
                    zbw_flush32(bw, outSlots);
                    if (mLL != 1u)
                        zbw_add_bits(bw, fseLL - (1u << logLL), logLL);

                    p += zbw_close(bw, outSlots);
                }
                if (bw.overflow != 0u)
                    seqOverflow = 1u;
            }
        }

        const uint32_t csize = p - blkPayloadStart;
        if (seqOverflow == 0u && csize < ub && csize < SBZ_ZSTD_BLOCKSIZE_MAX && !(litCount == 0u && nbSeq == 0u))
        {
            zstd_write_bh(outSlots, subSlotBase + pos, isLastSub, 2u, csize);
            pos = p;
            gsShared[0] = 0u;
        }
        else
        {
            pos += zstd_write_bh(outSlots, subSlotBase + pos, isLastSub, 0u, ub);
            gsShared[0] = 1u;
            gsShared[1] = meta.outByteOff + sub.subStart;
            gsShared[2] = subSlotBase + pos;
            pos += ub;
        }
        gsShared[3] = pos;
    }
    AllMemoryBarrierWithGroupSync();

    if (gsShared[0] == 1u)
    {
        const uint32_t srcOff = gsShared[1];
        const uint32_t dstOff = gsShared[2];
        for (uint32_t i = t; i < ub; i += 32u)
            outSlots[dstOff + i] = inTransposed[srcOff + i];
        AllMemoryBarrierWithGroupSync();
    }

    if (t == 0u)
    {
        const uint32_t finalPos = gsShared[3];
        outSubSizes[b * maxSubs + subIdx] = finalPos;
        InterlockedAdd(outBlockSizes[b], finalPos);
        InterlockedAdd(outRecSizes[b], finalPos + ((subIdx == 0u) ? (hdrLen + 4u + tailBytes) : 0u));
    }
}
