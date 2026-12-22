/* slabitz device-resident decode chain: DS zstdgpu.cpp stage logic in C.
 * See sbz_chain.h for the status and the readback-mode design.
 *
 * Buffers are named exactly like the DS resources (zstdgpu_resources.h) and are
 * bound to kernel parameters BY NAME: a parameter "inoutX"/"inX" binds buffer X
 * unless the launch overrides it (generic kernels such as PrefixSum). Every
 * launch is checked against the reflection-generated table (sbz_kernels_gen.h):
 * all parameters bound, element sizes equal, scalars given. A mismatch is a bug
 * and fails with SBZ_ERR_ARGS before anything reaches the GPU.
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sbz_chain.h"
#include "sbz_encode.h"
#include "sbz_stage.h"
#include "sbz_kernels.h"
#include "host_walk.h"

/* ---- DS constants (zstdgpu_structs.h, PC build) ---- */
#define DS_WAVE_SIZE_MIN 4u /* kzstdgpu_WaveSize_Min on PC: sizes lookback buffers */
#define DS_MAX_COUNT_FSE_PROBS 64u
#define DS_FSE_RLE_TABLE_COUNT 256u
#define DS_FSE_ELEM_MAX_HUFW (1u << 7)
#define DS_FSE_ELEM_MAX_LLEN (1u << 9)
#define DS_FSE_ELEM_MAX_OFFS (1u << 8)
#define DS_FSE_ELEM_MAX_MLEN (1u << 9)
#define DS_MAX_COUNT_HUFFMAN_WEIGHTS 256u
#define DS_FSE_DEFAULT_PROB_COUNT_LLEN 36u
#define DS_FSE_DEFAULT_PROB_COUNT_OFFS 29u
#define DS_FSE_DEFAULT_PROB_COUNT_MLEN 53u
#define DS_MIN_COUNT_UNCOMPRESSED_LIT_BYTES 16u
#define DS_MIN_COUNT_UNCOMPRESSED_SEQ_ELEMS 4u

/* stage-2 constant kernels (zstdgpu_structs.h): the fused literal kernel processes
 * `kzstdgpu_StreamsPerGroup_DecompressLiterals` streams per threadgroup. On NVIDIA
 * this is the default width = kzstdgpu_TgSizeX_DecompressLiterals = 32. */
#define DS_DECOMPRESS_LITERALS_STREAMS_PER_GROUP 32u

#define TG_COUNT(n, tg) (((n) + (tg) - 1u) / (tg))
static uint32_t lookback_count(uint32_t n) { return TG_COUNT(n, DS_WAVE_SIZE_MIN); }

/* The fused LZ4 decode+unshuffle kernel's groupshared tile size
 * (kernels/Lz4DecodeUnshuffle.slang); full blocks bigger than this go unfused. */
#define SBZ_LZ4_FUSED_MAX_BLOCK 8192u
/* Bitshuffle-zstd blocks up to this many bytes are unshuffled inside ExecuteSequences
 * (SLABITZ_ZSTD_FUSED=1, default). Measured on the L40S: 1.03-1.14x at 8-32 KiB, mixed
 * at 64 KiB, slower (to 0.83x) from 128 KiB, where one warp's serial unshuffle of its
 * frame is longer than the separate, GPU-wide pass (docs/archive/dev/reports/T24.md). */
#define SBZ_ZSTD_FUSED_MAX_BLOCK 32768u

/* FSE table data layout (zstdgpu_structs.h). The FseElems array is laid out as:
 * [256 RLE tables][cmp * HufW][cmp * LLen][cmp * Offs][cmp * MLen][LLen][Offs][MLen],
 * with per-table capacity kzstdgpu_FseElemMaxCount_<kind>. InitFseTable writes one
 * table per threadgroup at the base + tableIndex*count; DecompressSequences reads it
 * back with zstdgpu_ComputeFseDataStartFromFseIndex*. */
static uint32_t fse_data_start_huw(uint32_t cmp) { return DS_FSE_RLE_TABLE_COUNT + 0u * cmp; }
static uint32_t fse_data_start_llen(uint32_t cmp) {
    return DS_FSE_RLE_TABLE_COUNT + cmp * DS_FSE_ELEM_MAX_HUFW;
}
static uint32_t fse_data_start_offs(uint32_t cmp) {
    return (DS_FSE_RLE_TABLE_COUNT + DS_FSE_ELEM_MAX_LLEN) +
           cmp * (DS_FSE_ELEM_MAX_HUFW + DS_FSE_ELEM_MAX_LLEN);
}
static uint32_t fse_data_start_mlen(uint32_t cmp) {
    return (DS_FSE_RLE_TABLE_COUNT + DS_FSE_ELEM_MAX_LLEN + DS_FSE_ELEM_MAX_OFFS) +
           cmp * (DS_FSE_ELEM_MAX_HUFW + DS_FSE_ELEM_MAX_LLEN + DS_FSE_ELEM_MAX_OFFS);
}

/* DS kzstdgpuFseProbsDefault (zstdgpu.cpp), widened to int32: our InitResources
 * port takes StructuredBuffer<int32_t> inFseProbsDefault. */
static const int32_t kFseProbsDefault[DS_FSE_DEFAULT_PROB_COUNT_LLEN + DS_FSE_DEFAULT_PROB_COUNT_OFFS +
                                      DS_FSE_DEFAULT_PROB_COUNT_MLEN] = {
    /* SEQ_LITERAL_LENGTH_DEFAULT_DIST */
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1,
    /* SEQ_OFFSET_DEFAULT_DIST */
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
    /* SEQ_MATCH_LENGTH_DEFAULT_DIST */
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
};

/* ---- buffer registry ----
 * X(name, element size in bytes, raw)
 * raw = byte-addressed data that kernels view as u8, u32, uint4 or
 * ByteAddressBuffer; such buffers are padded to 4 bytes and may be bound with element
 * size 1, 4 or 16 (uint4 views: the count is bytes/16, and the kernel only stores
 * 16-byte units at 16-byte aligned offsets inside the byte count).
 * Element sizes are OUR port's types (e.g. FseProbs is int32 here, int16 in DS). */
#define SBZ_BUFFER_LIST(X)                                                          \
    /* stage 0 */                                                                  \
    X(CompressedData, 4, 1)                                                        \
    X(FramesRefs, 8, 0)                                                            \
    X(FseProbsDefault, 4, 0)                                                       \
    X(Counters, 88, 0)                                                             \
    X(PerFrameBlockCountRAW, 4, 0)                                                 \
    X(PerFrameBlockCountRLE, 4, 0)                                                 \
    X(PerFrameBlockCountCMP, 4, 0)                                                 \
    X(PerFrameBlockCountAll, 4, 0)                                                 \
    X(PerFrameSeqStreamMinIdx, 4, 0)                                               \
    X(FrameStatus, 4, 0)                                                           \
    X(DispatchArgs, 4, 0) /* never read: we always pass workItemCount >= 0 */      \
    X(PerFrameBlockCountRAWLookback, 4, 0)                                         \
    X(PerFrameBlockCountRLELookback, 4, 0)                                         \
    X(PerFrameBlockCountCMPLookback, 4, 0)                                         \
    X(PerFrameBlockCountAllLookback, 4, 0)                                         \
    /* stage 1 */                                                                  \
    X(BlockSizePrefix, 4, 0)                                                       \
    X(GlobalBlockIndexPerRawBlock, 4, 0)                                           \
    X(GlobalBlockIndexPerRleBlock, 4, 0)                                           \
    X(GlobalBlockIndexPerCmpBlock, 4, 0)                                           \
    X(PerSeqStreamFinalOffset1, 4, 0)                                              \
    X(PerSeqStreamFinalOffset2, 4, 0)                                              \
    X(PerSeqStreamFinalOffset3, 4, 0)                                              \
    X(PerSeqStreamSeqStart, 4, 0)                                                  \
    X(RawBlockSizePrefix, 4, 0)                                                    \
    X(RleBlockSizePrefix, 4, 0)                                                    \
    X(FseProbs, 4, 0)                                                              \
    X(FseInfos, 4, 0)                                                              \
    X(FseElems, 4, 0)                                                              \
    X(DecompressedHuffmanWeights, 1, 1)                                            \
    X(DecompressedHuffmanWeightCount, 1, 1)                                        \
    X(LitRefs, 16, 0)                                                              \
    X(HufLitIdToHufWId_DBG, 4, 0)                                                  \
    X(HufWIdToHufLitId, 4, 0)                                                      \
    X(HufLitIdToLitStreamId, 4, 0)                                                 \
    X(SeqStreamToRef, 8, 0)                                                        \
    X(SeqStreamToLLenFseId, 4, 0)                                                  \
    X(SeqStreamToOffsFseId, 4, 0)                                                  \
    X(SeqStreamToMLenFseId, 4, 0)                                                  \
    X(SeqStreamToBlockId, 4, 0)                                                    \
    X(BlockSeqCountPrefixLookback, 4, 0)                                           \
    X(SeqCountPrefixLookback, 4, 0)                                                \
    X(LitStreamCountPrefixLookback, 4, 0)                                          \
    X(HufLitCompactionLookback, 4, 0)                                              \
    X(HufRefs, 8, 0)                                                               \
    X(CompressedBlocks, 16, 0)                                                     \
    X(FseIndexLookbackLLen, 4, 0)                                                  \
    X(FseIndexLookbackOffs, 4, 0)                                                  \
    X(FseIndexLookbackMLen, 4, 0)                                                  \
    X(LitGroupEndPerHuffmanTable, 4, 0)                                            \
    X(BlocksRLERefs, 8, 0)                                                         \
    X(BlocksRAWRefs, 8, 0)                                                         \
    X(BlocksCMPRefs, 8, 0)                                                         \
    X(BlockDestOffs, 4, 0)                                                         \
    X(BlockSizePrefixLookback, 4, 0)                                               \
    X(RawBlockSizePrefixLookback, 4, 0)                                            \
    X(RleBlockSizePrefixLookback, 4, 0)                                            \
    X(LitGroupEndPerHuffmanTableLookback, 4, 0)                                    \
    X(PerSeqStreamFinalOffset1Lookback, 4, 0)                                      \
    X(PerSeqStreamFinalOffset2Lookback, 4, 0)                                      \
    X(PerSeqStreamFinalOffset3Lookback, 4, 0)                                      \
    /* stage 2 */                                                                  \
    X(DecompressedLiterals, 1, 1)                                                  \
    X(DecompressedSequenceLLen, 4, 0)                                              \
    X(DecompressedSequenceMLen, 4, 0)                                              \
    X(DecompressedSequenceOffs, 4, 0)                                              \
    X(UnCompressedFramesData, 1, 1)                                                \
    X(UnCompressedFramesRefs, 8, 0)                                                \
    /* bitshuffle output (untransposed elements + raw tail) */                     \
    X(BshufOutput, 1, 1)                                                           \
    /* bitshuffle-LZ4: block table (5 x uint32), its fused-path twin (outOffs in
     * BshufOutput space), and per-chunk decode status */                    \
    X(GzLz4BlockRef, 20, 0)                                                        \
    X(GzLz4BlockRefFused, 20, 0)                                                   \
    X(GzLz4Status, 4, 0)                                                           \
    /* batched unshuffle: uint2 {inByteOffset, outByteOffset} per block */          \
    X(GzUnshuffleRef, 8, 0)                                                        \
    /* unshuffle fused into ExecuteSequences, per zstd frame:                       \
     * uint4 {inByteOffset, outByteOffset, blockElems (0: not fused), 0} */         \
    X(FrameUnshuffle, 16, 0)                                                       \
    /* bitshuffle chunk spans {offs, size} for the device chunk walk */             \
    X(ChunkSpans, 8, 0)                                                            \
    /* per-chunk frame ranges {start, count} and the caller's dev_err */           \
    X(ChunkRanges, 8, 0)                                                           \
    X(DevErr, 4, 0)                                                                \
    /* one call's minimum dev_err entry, written by FinalizeStatus */               \
    X(CallStatus, 4, 0)                                                            \
    /* zigzag calls: one entry (sbz_block_center), or the caller's table */         \
    X(BlockCenters, 16, 0)                                                         \
    /* sparse calls: the SparseExpand jobs (sbz_expand_job) */                      \
    X(ExpandJobs, 32, 0)

enum {
#define X(name, esz, raw) B_##name,
    SBZ_BUFFER_LIST(X)
#undef X
    B_COUNT
};

static const struct {
    const char *name;
    uint8_t esize;
    uint8_t raw;
} kBufInfo[B_COUNT] = {
#define X(name, esz, raw) { #name, esz, raw },
    SBZ_BUFFER_LIST(X)
#undef X
};

typedef struct sbz_buf {
    sbz_devptr ptr;
    size_t cap;   /* allocated bytes */
    size_t bytes; /* logical size for this request (count = bytes / esize) */
} sbz_buf;

/* One public call queued since the last sbz_ctx_wait: what the wait needs to
 * check it and, if its scratch overflowed or the device walk could not take a
 * chunk, to decode it again. The inputs (src, dev) are the caller's and must stay
 * valid until the wait (header contract); the chunk list is copied. */
typedef enum sbz_call_kind {
    CALL_ZSTD = 1,           /* sbz_dctx_decompress: back-to-back zstd frames */
    CALL_ZSTD_SPANS = 2,     /* sbz_dctx_decompress_frames: zstd frames at spans */
    CALL_BSHUF_ZSTD = 3,     /* bitshuffle-zstd, host input */
    CALL_BSHUF_LZ4_DEV = 4,  /* bitshuffle-LZ4, device input */
    CALL_BSHUF_ZSTD_DEV = 5, /* bitshuffle-zstd, device input */
    CALL_ZSTD_OUT = 6,       /* sbz_zstd_decode: zstd frames into the caller's buffer */
    CALL_BSHUF_LZ4 = 7,      /* bitshuffle-LZ4, host input */
    CALL_BSHUF_RAW = 8,      /* bitshuffle, not compressed: host or device input */
    CALL_SPARSE = 9          /* sbz_sparse_decode_device: blocks from a table, device input */
} sbz_call_kind;

typedef struct sbz_call_rec {
    sbz_call_kind kind;                /* CALL_BSHUF_ZSTD .. CALL_BSHUF_RAW */
    const void *src;                   /* host input (CALL_BSHUF_ZSTD, _ZSTD_OUT, _BSHUF_LZ4, _BSHUF_RAW) */
    sbz_devptr dev;                    /* device input (0: the library uploads src) */
    size_t size;
    sbz_frame_span *spans;             /* owned copy (NULL for back-to-back plain zstd) */
    sbz_sparse_block *blocks;          /* CALL_SPARSE: owned copy, instead of spans */
    uint32_t n, elem;
    sbz_bshuf_geom geom;
    sbz_devptr dst, err;
    uint64_t dst_cap, stride;
    void *stream;
    int zigzag;                        /* sbz_bshuf_decode_zigzag: geom is set, and zz */
    sbz_zigzag zz;
    int checked;                       /* a non-exact zstd call: the counters are checked */
    uint32_t lit_cap, seq_cap, raw_cap, rle_cap, cmp_cap, all_cap;
    sbz_CountFramesAndBlocksInfo host_count;
} sbz_call_rec;

/* written by the device (asynchronous copies into page-locked memory) */
typedef struct sbz_call_snap {
    sbz_counters counters;
    int32_t status;
    uint32_t pad[3];
} sbz_call_snap;

#define SBZ_SNAP_BLOCK 16u

struct sbz_dctx {
    sbz_backend *be;
    int own_be;
    sbz_buf buf[B_COUNT];
    sbz_counters counters;

    /* host scratch, pooled */
    /* zstd input: the caller's buffer, walked and uploaded where it is (no copy) */
    const uint8_t *src_ptr;
    size_t src_size;
    uint8_t src_tail[4]; /* the last partial word, zero-padded, for the upload */
    sbz_OffsetAndSize *frames;
    sbz_FrameInfo *frame_infos;
    size_t frames_cap;
    uint32_t *frame_status;

    /* per-request facts */
    uint32_t frame_count;
    uint32_t src_bytes_padded;
    sbz_CountFramesAndBlocksInfo host_count;
    int stage_done; /* last completed stage, -1 none */
    int lz4_fused;  /* 1: fused LZ4 decode+unshuffle kernel (default); 0: SLABITZ_LZ4_FUSED=0 */
    /* Environment switches, read once by sbz_dctx_create (a later change of the
     * variable does not affect this context). env_debug_sync: SLABITZ_DEBUG_SYNC > 0,
     * a sync and check after each zstd stage-2 kernel; env_check_sync:
     * SLABITZ_CHECK_SYNC > 0, every zstd call in exact (readback) mode;
     * env_force_overflow, env_force_call: SLABITZ_FORCE_OVERFLOW=<mode>[@<k>]
     * (tests), see force_overflow(). */
    int env_debug_sync, env_check_sync, env_force_overflow, env_force_call;
    int force_now;        /* this call is forced to overflow (force_overflow()) */
    uint32_t n_nonexact;  /* non-exact calls started on this context */
    uint32_t lz4_fused_blocks, lz4_unfused_blocks; /* last bslz4 call's split (debug/tests) */
    /* bitshuffle-zstd frames unshuffled inside ExecuteSequences: 1 (default) blocks up
     * to SBZ_ZSTD_FUSED_MAX_BLOCK bytes; 2 (SLABITZ_ZSTD_FUSED=2, tests) every eligible
     * block; 0 (SLABITZ_ZSTD_FUSED=0) none, the separate unshuffle kernels. unsh_elem: the element size
     * passed to ExecuteSequences for the call being queued (0: no fused unshuffle, every
     * plain zstd call); zstd_fused_frames: last bitshuffle-zstd call's fused frames. */
    int zstd_fused;
    uint32_t unsh_elem;
    uint32_t zstd_fused_frames;
    /* a bslz4 call queued by sbz_dctx_bslz4_decompress_async and not yet
     * waited for; its per-chunk status (GzLz4Status, pending_nchunks entries) is
     * still on the device and is checked by sbz_dctx_wait. */
    int pending;
    uint32_t pending_nchunks;
    /* zstd. `exact`: this call reads the counters back after each stage and
     * sizes everything exactly (a replay, sbz_dctx_parse, or
     * SLABITZ_CHECK_SYNC=1). Otherwise grids come from host bounds, kernels read
     * their counts on the device, and the literal and sequence buffers have the
     * capacities below (learned from earlier calls' counters); the
     * wait checks the counters once and replays the call exactly if they
     * overflowed or the input is corrupt (rare: the slow path). */
    int exact, force_exact, pending_zstd;
    uint32_t lit_cap, seq_cap;         /* capacities for the next non-exact call */
    uint32_t cur_lit_cap, cur_seq_cap; /* the buffers of the current call */
    uint32_t raw_cap, rle_cap, cmp_cap, all_cap;
    uint32_t cur_raw_cap, cur_rle_cap, cur_cmp_cap, cur_all_cap;
    uint32_t n_exact, n_replay;        /* exact calls and replays (sbz_dctx_zstd_stats) */
    /* a call on device-resident input. `geom` (during the call) says
     * the chunk geometry instead of a host walk; `ext_cd` is the caller's device
     * buffer, bound as CompressedData. */
    const sbz_bshuf_geom *geom;
    sbz_devptr ext_cd;
    size_t ext_cd_bytes;
    /* public API: the caller's destination, its stride, and per-chunk/frame errors */
    int public_api;
    sbz_devptr ext_dst;
    size_t ext_dst_bytes;
    int ext_dst_is_zstd;
    /* dev_dst when it is not 16-byte aligned (else 0): the kernels store uint4
     * units at 16-byte aligned offsets from the buffer's start, so the call decodes
     * into the library's own buffer and is copied out (ext_dst is 0 then) */
    sbz_devptr bounce_dst;
    uint64_t dst_stride;
    sbz_devptr ext_err;
    uint32_t ext_err_count;
    const sbz_call_rec *zz; /* the running call, if it maps elements back (zigzag) */
    uint32_t chunk_ranges_count;
    /* the last sbz_dctx_* call, for replay_exact / replay_device (the public
     * API keeps its calls in sbz_call_rec records instead) */
    sbz_bshuf_geom rp_geom;
    sbz_devptr rp_dev;
    int rp_kind;                       /* sbz_call_kind; 0: no call to replay */
    const void *rp_src;
    size_t rp_size;
    const sbz_frame_span *rp_spans;
    uint32_t rp_n, rp_elem;
    /* page-locked staging for the library's own small uploads (block tables): this
     * call's slot (-1: none, uploads go from the caller's memory) and bytes used */
    sbz_stage_pool stages;
    size_t stage_used;
    int stage_slot;
    int stage_armed; /* stage_reserve ran in this call: record the slot's event at its end */
    /* public calls queued since the last wait, and their snapshots */
    sbz_call_rec *recs;
    uint32_t nrec, rec_cap;
    /* page-locked, in blocks of SBZ_SNAP_BLOCK that never move (queued copies write
     * them): record k's snapshot is snap_of(dc, k) */
    sbz_call_snap **snap_blk;
    int call_checked;    /* this call ran stage2 non-exact (FinalizeStatus checks counters) */
    int call_finalized;  /* this call launched FinalizeStatus (CallStatus is written) */

    char err[320];
};

static int fail(sbz_dctx *dc, int code, const char *fmt, ...) SBZ_PRINTF(3, 4);
static int fail(sbz_dctx *dc, int code, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(dc->err, sizeof(dc->err), fmt, ap);
    va_end(ap);
    return code;
}

/* Propagates a backend error into dc->err. */
static int be_fail(sbz_dctx *dc, int code, const char *what)
{
    return fail(dc, code, "%s: %s", what, dc->be->err);
}

/* A public call's argument check: SBZ_ERR_ARGS with a message naming the
 * argument, so sbz_ctx_error never shows an earlier call's message. */
#define ARG_CHECK(dc, cond, ...)                                                  \
    do {                                                                          \
        if (!(cond))                                                              \
            return fail((dc), SBZ_ERR_ARGS, __VA_ARGS__);                         \
    } while (0)

/* Plain zstd input: the DS kernels use 32-bit byte offsets into the input padded
 * to a multiple of 4 (host_prepare). sbz_zstd_decode and sbz_zstd_frame_sizes
 * both return SBZ_ERR_LIMIT for a larger input. */
static int zstd_input_too_large(size_t srcSize)
{
    return (((uint64_t)srcSize + 3u) & ~(uint64_t)3u) > 0xFFFFFFF0ull;
}

#define BE_TRY(expr, what)                                                        \
    do {                                                                          \
        int rc_ = (expr);                                                         \
        if (rc_ != SBZ_OK)                                                         \
            return be_fail(dc, rc_, what);                                        \
    } while (0)

#define TRY(expr)                                                                 \
    do {                                                                          \
        int rc_ = (expr);                                                         \
        if (rc_ != SBZ_OK)                                                         \
            return rc_;                                                           \
    } while (0)

/* ---- buffers ---- */

/* Sizes buffer b to `count` elements, growing its allocation if needed, with
 * `slack` more bytes behind them that the kernels may read but that are not part
 * of the buffer: its size, the element count bound to kernels and what
 * sbz_dctx_read_buffer returns stay `count` elements. Contents are NOT preserved
 * or initialised (like DS's placed heaps): every buffer is written by a memset
 * or a kernel before it is read. */
static int buf_size_slack(sbz_dctx *dc, int b, uint64_t count, uint32_t slack)
{
    sbz_buf *x = &dc->buf[b];
    uint64_t bytes = count * kBufInfo[b].esize;
    if (b == B_BshufOutput && dc->ext_dst && !dc->ext_dst_is_zstd)
        return SBZ_OK;
    if (b == B_UnCompressedFramesData && dc->ext_dst && dc->ext_dst_is_zstd)
        return SBZ_OK;
    if (kBufInfo[b].raw)
        bytes = (bytes + 3u) & ~(uint64_t)3u;
    if (bytes > ((uint64_t)1 << 40))
        return fail(dc, SBZ_ERR_LIMIT, "buffer %s: %llu bytes", kBufInfo[b].name,
                    (unsigned long long)bytes);
    if (bytes + slack > x->cap) {
        if (x->ptr)
            dc->be->ops->sync_done(dc->be);
        dc->be->ops->free(dc->be, x->ptr);
        x->ptr = 0;
        x->cap = 0;
        BE_TRY(dc->be->ops->alloc(dc->be, (size_t)(bytes + slack), &x->ptr), kBufInfo[b].name);
        x->cap = (size_t)(bytes + slack);
    }
    x->bytes = (size_t)bytes;
    return SBZ_OK;
}

static int buf_size(sbz_dctx *dc, int b, uint64_t count)
{
    return buf_size_slack(dc, b, count, 0);
}

/* ExecuteSequences' fused copy fast paths (EXEC_VEC_PATCHES in the
 * transform) load litBuf[litOfs + lane] for every lane of a sequence, also the
 * lanes that copy match bytes, and then select: up to 63 bytes past a block's
 * literals. The values are not used, but the loads must stay inside an
 * allocation, so both literal sources get this much slack: DecompressedLiterals
 * (Huffman-coded literals) and CompressedData (raw literals). Padding costs
 * nothing in the per-match loop; a per-lane guard would cost time (measured). */
#define SBZ_LITERAL_READ_SLACK 64u

static int buf_fill(sbz_dctx *dc, int b, uint32_t value)
{
    BE_TRY(dc->be->ops->fill32(dc->be, dc->buf[b].ptr, value, dc->buf[b].bytes / 4u),
           kBufInfo[b].name);
    return SBZ_OK;
}

static int buf_by_name(const char *name)
{
    int b;
    for (b = 0; b < B_COUNT; ++b)
        if (strcmp(kBufInfo[b].name, name) == 0)
            return b;
    return -1;
}

/* ---- launches ---- */

typedef struct { const char *param; int buf; } sbz_bind;
typedef struct { const char *param; uint32_t value; } sbz_scalar;

/* Kernel parameter name -> DS resource name: strip "inout"/"in", and the
 * "_Dwords" suffix of the u32 alias view of DecompressedLiterals. */
static int auto_buf(const char *param)
{
    char tmp[96];
    size_t n;
    if (strncmp(param, "inout", 5) == 0)
        param += 5;
    else if (strncmp(param, "in", 2) == 0)
        param += 2;
    n = strlen(param);
    if (n >= sizeof(tmp))
        return -1;
    memcpy(tmp, param, n + 1);
    if (n > 7 && strcmp(tmp + n - 7, "_Dwords") == 0)
        tmp[n - 7] = 0;
    return buf_by_name(tmp);
}

/* The current zigzag call (dc->zz): entries per chunk and in its table, bytes between
 * chunks in the output. */
static uint32_t zz_per_chunk(const sbz_dctx *dc)
{
    const sbz_bshuf_geom *g = &dc->zz->geom;
    return (uint32_t)((g->chunkBytes + g->blockBytes - 1u) / g->blockBytes);
}

static uint32_t zz_count(const sbz_dctx *dc)
{
    return (dc->zz->zz.table || dc->zz->kind == CALL_SPARSE) ? dc->zz->n * zz_per_chunk(dc) : 1u;
}

static uint32_t zz_stride(const sbz_dctx *dc)
{
    return (uint32_t)(dc->zz->stride ? dc->zz->stride : dc->zz->geom.chunkBytes);
}

static int launch(sbz_dctx *dc, int k, uint32_t groups, const sbz_bind *binds, int nbinds,
                  const sbz_scalar *scalars, int nscalars)
{
    const sbz_kinfo *ki = &sbz_kernel_table[k];
    sbz_launch_arg args[64];
    unsigned used_b = 0, used_s = 0;
    uint32_t i;
    int j;

    if (ki->nparams > 64 || nbinds > 32 || nscalars > 32)
        return fail(dc, SBZ_ERR_ARGS, "%s: too many params", ki->name);
    for (i = 0; i < ki->nparams; ++i) {
        const sbz_kparam *p = &ki->params[i];
        memset(&args[i], 0, sizeof(args[i]));
        if (p->kind == SBZ_KP_U32) {
            for (j = 0; j < nscalars && strcmp(scalars[j].param, p->name) != 0; ++j)
                ;
            if (j == nscalars)
                return fail(dc, SBZ_ERR_ARGS, "%s: scalar %s not given", ki->name, p->name);
            used_s |= 1u << j;
            args[i].v.u32 = scalars[j].value;
        } else {
            int b = -1;
            const sbz_buf *x;
            for (j = 0; j < nbinds; ++j)
                if (strcmp(binds[j].param, p->name) == 0) {
                    b = binds[j].buf;
                    used_b |= 1u << j;
                    break;
                }
            if (b < 0)
                b = auto_buf(p->name);
            if (b < 0)
                return fail(dc, SBZ_ERR_ARGS, "%s: no buffer for %s", ki->name, p->name);
            if (p->esize != kBufInfo[b].esize &&
                !(kBufInfo[b].raw && (p->esize == 1 || p->esize == 4 || p->esize == 16)))
                return fail(dc, SBZ_ERR_ARGS, "%s: %s element size %u != buffer %s %u", ki->name,
                            p->name, p->esize, kBufInfo[b].name, kBufInfo[b].esize);
            x = &dc->buf[b];
            args[i].is_buf = 1;
            args[i].v.buf.ptr = x->ptr;
            args[i].v.buf.count = x->bytes / p->esize;
            if (b == B_CompressedData && dc->ext_cd) { /* the caller's device input */
                args[i].v.buf.ptr = dc->ext_cd;
                args[i].v.buf.count = (dc->ext_cd_bytes + p->esize - 1u) / p->esize;
            } else if (b == B_BshufOutput && dc->ext_dst && !dc->ext_dst_is_zstd) {
                args[i].v.buf.ptr = dc->ext_dst;
                args[i].v.buf.count = dc->ext_dst_bytes / p->esize;
            } else if (b == B_UnCompressedFramesData && dc->ext_dst && dc->ext_dst_is_zstd) {
                args[i].v.buf.ptr = dc->ext_dst;
                args[i].v.buf.count = dc->ext_dst_bytes / p->esize;
            } else if (b == B_DevErr && dc->ext_err) {
                args[i].v.buf.ptr = dc->ext_err;
                args[i].v.buf.count = dc->ext_err_count;
            } else if (b == B_BlockCenters && dc->zz && dc->zz->zz.table) {
                args[i].v.buf.ptr = dc->zz->zz.table;
                args[i].v.buf.count = zz_count(dc);
            }
        }
    }
    for (j = 0; j < nbinds; ++j)
        if (!(used_b & (1u << j)))
            return fail(dc, SBZ_ERR_ARGS, "%s: bind %s matches no param", ki->name, binds[j].param);
    for (j = 0; j < nscalars; ++j)
        if (!(used_s & (1u << j)))
            return fail(dc, SBZ_ERR_ARGS, "%s: scalar %s matches no param", ki->name,
                        scalars[j].param);
    if (groups == 0)
        return SBZ_OK; /* nothing to do (D3D12 Dispatch(0) is a no-op too) */
    BE_TRY(dc->be->ops->launch(dc->be, k, groups, args, ki->nparams), ki->name);
    return SBZ_OK;
}

/* One thread per work item, groups from the kernel's numthreads. */
static int launch_items(sbz_dctx *dc, int k, uint32_t items, const sbz_bind *binds, int nbinds,
                        const sbz_scalar *scalars, int nscalars)
{
    return launch(dc, k, TG_COUNT(items, sbz_kernel_table[k].block_x), binds, nbinds, scalars,
                  nscalars);
}

#define NB(a) ((int)(sizeof(a) / sizeof((a)[0])))

/* zstdgpu_Bind_PropagateFseIndex_{LLen,Offs,MLen}: propagate Repeat-mode FSE-table
 * indices across sequence streams, one per type. Grid = ceil(seqStreams / 32). */
/* `items` sizes the grid; `count` is the kernel's workItemCount (~0u: the kernel
 * reads Seq_Streams from Counters, as in queued mode). */
static int propagate_fse_index(sbz_dctx *dc, const char *fseIdBuf, const char *lookbackBuf,
                               uint32_t items, uint32_t count)
{
    const sbz_bind b[] = { { "inoutFseIds", buf_by_name(fseIdBuf) },
                          { "inoutFseIndexLookback", buf_by_name(lookbackBuf) } };
    const sbz_scalar s[] = { { "tgOffset", 0 }, { "workItemCount", count } };
    return launch_items(dc, SBZK_PropagateFseIndex, items, b, NB(b), s, NB(s));
}

/* zstdgpu_Bind_PrefixSum_*: exclusive/inclusive prefix over `work_n` items, in place
 * (`grid_n` sizes the launch grid). */
static int prefix_sum(sbz_dctx *dc, int data, int lookback, uint32_t grid_n, uint32_t work_n,
                      uint32_t inclusive)
{
    const sbz_bind b[] = { { "inoutInCountsOutPrefix", data },
                          { "inoutInCountsOutPrefixLookback", lookback } };
    const sbz_scalar s[] = { { "tgOffset", 0 }, { "workItemCount", work_n },
                            { "outputInclusive", inclusive } };
    return launch_items(dc, SBZK_PrefixSum, grid_n, b, NB(b), s, NB(s));
}

/* zstdgpu_InitResources_GetDispatchSizeX, with our numthreads. */
static uint32_t init_resources_groups(uint32_t stage)
{
    uint32_t t = 1;
    if (stage == 1) {
        if (t < DS_FSE_DEFAULT_PROB_COUNT_LLEN) t = DS_FSE_DEFAULT_PROB_COUNT_LLEN;
        if (t < DS_FSE_DEFAULT_PROB_COUNT_OFFS) t = DS_FSE_DEFAULT_PROB_COUNT_OFFS;
        if (t < DS_FSE_DEFAULT_PROB_COUNT_MLEN) t = DS_FSE_DEFAULT_PROB_COUNT_MLEN;
        if (t < DS_FSE_RLE_TABLE_COUNT) t = DS_FSE_RLE_TABLE_COUNT;
    }
    return TG_COUNT(t, sbz_kernel_table[SBZK_InitResources].block_x);
}

static int read_counters(sbz_dctx *dc)
{
    BE_TRY(dc->be->ops->download(dc->be, &dc->counters, dc->buf[B_Counters].ptr,
                                 sizeof(sbz_counters)),
           "readback Counters");
    return SBZ_OK;
}

/* ---- host prep: zstdgpu_SetupInputsAsFramesInCpuMemory ---- */

/* Make room for `bytes` of staged uploads in this call: a staging slot no queued
 * copy still reads (sbz_stage.h). Called once per call, before its first staged
 * upload. If page-locked memory is not available, uploads come from the caller's
 * memory. */
static void stage_reserve(sbz_dctx *dc, size_t bytes)
{
    dc->stage_used = 0;
    dc->stage_armed = 1;
    bytes = (bytes + 0xFFFFu) & ~(size_t)0xFFFFu;
    (void)sbz_stage_take(dc->be, &dc->stages, 0, bytes, &dc->stage_slot);
}

/* Upload a host table through the staging memory when it fits (the copy is
 * then truly asynchronous and the table may be freed at once), else directly. */
static int upload_staged(sbz_dctx *dc, sbz_devptr dst, const void *src, size_t bytes)
{
    const int slot = dc->stage_slot;
    const size_t at = (dc->stage_used + 15u) & ~(size_t)15u;
    if (slot >= 0 && at + bytes <= dc->stages.cap[slot]) {
        memcpy(dc->stages.mem[slot] + at, src, bytes);
        dc->stage_used = at + bytes;
        return dc->be->ops->upload(dc->be, dst, dc->stages.mem[slot] + at, bytes);
    }
    return dc->be->ops->upload(dc->be, dst, src, bytes);
}

/* A call queued by sbz_dctx_*_async must be waited for before the
 * context decodes again: the next call would overwrite its output and status.
 * Public API calls order scratch reuse with events instead. */
static int check_idle(sbz_dctx *dc)
{
    if (dc->pending && !dc->public_api)
        return fail(dc, SBZ_ERR_ARGS, "previous async call not waited for (sbz_dctx_wait)");
    return SBZ_OK;
}

/* zstd output per call (kzstdgpu_MaxRequestUncompressedByteSize) */
#define SBZ_MAX_CALL_OUTPUT 0x3FFFFFFFu

/* Host walk of a zstd call's input, in place (no host copy).
 * spans == NULL: src is one or more back-to-back zstd frames.
 * spans != NULL: src holds nspans zstd frames at the given byte ranges, with
 * anything in between (e.g. bitshuffle's [BE u32 size] records); the GPU reads
 * each frame at its offset and must find exactly those frames with exactly
 * those sizes.
 * expected (may be NULL): per-span decoded size, known to the caller (a bitshuffle
 * chunk's block size). A frame without Frame_Content_Size takes it as its size;
 * the GPU then checks the decoded blocks against it (per-frame bounds status). */
static int host_prepare(sbz_dctx *dc, const void *src, size_t srcSize,
                        const sbz_frame_span *spans, uint32_t nspans, const uint32_t *expected)
{
    size_t padded;
    sbz_CountFramesAndBlocksInfo ci;
    sbz_walk_error we;
    uint32_t i, nf;
    int rc;

    TRY(check_idle(dc));
    padded = (srcSize + 3u) & ~(size_t)3u;
    if (srcSize == 0 || zstd_input_too_large(srcSize))
        return fail(dc, srcSize ? SBZ_ERR_LIMIT : SBZ_ERR_ARGS, "input size %zu", srcSize);
    if (spans) {
        if (nspans == 0)
            return fail(dc, SBZ_ERR_ARGS, "empty frame list");
        for (i = 0; i < nspans; ++i)
            if (spans[i].size == 0 || spans[i].offs > srcSize ||
                spans[i].size > srcSize - spans[i].offs)
                return fail(dc, SBZ_ERR_ARGS, "frame %u [%llu, +%llu) outside input of %zu bytes",
                            i, (unsigned long long)spans[i].offs,
                            (unsigned long long)spans[i].size, srcSize);
    }
    /* The walk reads bytes in place (any alignment, nothing past the size), and
     * the GPU reads the frames at their offsets in the uploaded caller's buffer:
     * no host copy of the input. */
    dc->src_ptr = (const uint8_t *)src;
    dc->src_size = srcSize;
    dc->src_bytes_padded = (uint32_t)padded;

    memset(&ci, 0, sizeof(ci));
    if (!spans) {
        memset(&we, 0, sizeof(we));
        rc = sbz_CountFramesAndBlocks(&ci, src, (uint32_t)srcSize, (uint32_t)srcSize, &we);
        if (rc != SBZ_OK)
            return fail(dc, rc, "%s", we.msg[0] ? we.msg : "invalid frame data");
        nf = ci.frameCount;
    } else {
        nf = nspans;
    }
    if (nf == 0)
        return fail(dc, SBZ_ERR_CORRUPT, "no zstd frame found");
    if (nf > dc->frames_cap) {
        sbz_OffsetAndSize *f = (sbz_OffsetAndSize *)realloc(dc->frames, nf * sizeof(*f));
        sbz_FrameInfo *fi;
        uint32_t *st;
        if (f)
            dc->frames = f;
        fi = (sbz_FrameInfo *)realloc(dc->frame_infos, nf * sizeof(*fi));
        if (fi)
            dc->frame_infos = fi;
        st = (uint32_t *)realloc(dc->frame_status, nf * sizeof(*st));
        if (st)
            dc->frame_status = st;
        if (!f || !fi || !st)
            return fail(dc, SBZ_ERR_NOMEM, "host frame arrays");
        dc->frames_cap = nf;
    }
    if (!spans) {
        memset(&we, 0, sizeof(we));
        rc = sbz_CollectFrames(dc->frames, dc->frame_infos, nf, src, (uint32_t)srcSize,
                              (uint32_t)srcSize, &we);
        if (rc != SBZ_OK)
            return fail(dc, rc, "%s", we.msg[0] ? we.msg : "invalid frame data");
    } else {
        /* each listed span must walk as exactly one frame of exactly its size */
        uint64_t raw = 0, rle = 0, cmp = 0, bytes = 0;
        for (i = 0; i < nspans; ++i) {
            const uint8_t *p = (const uint8_t *)src + spans[i].offs;
            const uint32_t n = (uint32_t)spans[i].size;
            sbz_CountFramesAndBlocksInfo one;
            memset(&one, 0, sizeof(one));
            memset(&we, 0, sizeof(we));
            rc = sbz_CountFramesAndBlocks(&one, p, n, n, &we);
            if (rc == SBZ_OK && one.frameCount != 1)
                return fail(dc, SBZ_ERR_CORRUPT, "frame %u: listed span walks as %u frames", i,
                            one.frameCount);
            if (rc == SBZ_OK)
                rc = sbz_CollectFrames(&dc->frames[i], &dc->frame_infos[i], 1, p, n, n, &we);
            if (rc != SBZ_OK)
                return fail(dc, rc, "frame %u: %s", i, we.msg[0] ? we.msg : "invalid frame data");
            if (dc->frames[i].size != n)
                return fail(dc, SBZ_ERR_CORRUPT, "frame %u: listed %u bytes, header walk %u", i,
                            n, dc->frames[i].size);
            dc->frames[i].offs += (uint32_t)spans[i].offs;
            raw += one.rawBlockCount;
            rle += one.rleBlockCount;
            cmp += one.cmpBlockCount;
            bytes += one.frameByteCount;
            if (raw > 0xFFFFFFF0u || rle > 0xFFFFFFF0u || cmp > 0xFFFFFFF0u ||
                bytes > 0xFFFFFFF0u)
                return fail(dc, SBZ_ERR_LIMIT, "frame %u: a 32-bit running total exceeds the limit",
                            i);
        }
        ci.rawBlockCount = (uint32_t)raw;
        ci.rleBlockCount = (uint32_t)rle;
        ci.cmpBlockCount = (uint32_t)cmp;
        ci.frameCount = nspans;
        ci.frameByteCount = bytes;
    }
    /* A frame without Frame_Content_Size walked with an upper bound as its
     * size. With an expected size it takes that size; otherwise it is not yet
     * supported (the plain zstd path). */
    {
        uint64_t total = 0;
        for (i = 0; i < ci.frameCount; ++i) {
            sbz_FrameInfo *fi = &dc->frame_infos[i];
            if (fi->noContentSize) {
                if (!expected)
                    return fail(dc, SBZ_ERR_UNSUPPORTED, "frame %u: no content size", i);
                if (expected[i] > fi->uncompSize)
                    return fail(dc, SBZ_ERR_CORRUPT,
                                "frame %u: no content size, and its blocks decode to at most %llu "
                                "bytes, short of the expected %u", i,
                                (unsigned long long)fi->uncompSize, expected[i]);
                fi->uncompSize = expected[i];
            }
            total += fi->uncompSize;
        }
        ci.frameByteCount = total;
    }
    /* The GPU decodes at most kzstdgpu_MaxRequestUncompressedByteSize (0x3FFFFFFF) bytes
     * per call: block output offsets are prefix-summed with 30-bit lookback values.
     * Beyond it every frame would get status RequestTooLarge; say so before any GPU
     * work instead. */
    if (ci.frameByteCount > SBZ_MAX_CALL_OUTPUT)
        return fail(dc, SBZ_ERR_LIMIT, "call output %llu bytes exceeds 1 GiB (%u); split the request",
                    (unsigned long long)ci.frameByteCount, SBZ_MAX_CALL_OUTPUT);
    dc->host_count = ci;
    dc->frame_count = ci.frameCount;
    return SBZ_OK;
}

/* A per-frame GPU status (zstdgpu_shared_structs.h, kzstdgpu_FrameStatus_*, and the
 * bounds codes added by tools/transform_ds_for_slang.py) as the error message. */
static int frame_status_fail(sbz_dctx *dc, uint32_t f, uint32_t st)
{
    const char *what;
    int code = SBZ_ERR_CORRUPT;
    switch (st) {
    case 0xA07A0001u: what = "not a zstd frame (NotZstdFrame)"; break;
    case 0xA07A0002u: what = "reserved header bit set (ReservedBitSet)"; break;
    case 0xA07A0003u: what = "dictionary (DictionaryUnsupported)"; code = SBZ_ERR_UNSUPPORTED; break;
    case 0xA07A0004u: what = "window too large (WindowTooLarge)"; code = SBZ_ERR_UNSUPPORTED; break;
    case 0xA07A0005u: what = "no content size (MissingContentSize)"; code = SBZ_ERR_UNSUPPORTED; break;
    case 0xA07A0006u: what = "call output over 1 GiB (RequestTooLarge)"; code = SBZ_ERR_LIMIT; break;
    case 0xA07A0007u: what = "decodes past its content size"; break;
    case 0xA07A0008u: what = "decodes short of its content size"; break;
    case 0xA07A0009u: what = "a block decodes to more than 128 KiB"; break;
    case 0xA07A000Au: what = "match offset before frame start"; break;
    default: what = "corrupt"; break;
    }
    return fail(dc, code, "frame %u: %s (status 0x%08x)", f, what, st);
}

static int check_frame_status(sbz_dctx *dc)
{
    uint32_t f;
    for (f = 0; f < dc->frame_count; ++f)
        if (dc->frame_status[f] != 0)
            return frame_status_fail(dc, f, dc->frame_status[f]);
    return SBZ_OK;
}

/* Counters.Frames_RequestTooLarge value 4 (kzstdgpu_CallFlag_CorruptBlock):
 * a kernel found a corrupt compressed block (a size, FSE or Huffman table header,
 * or a Repeat FSE mode with no earlier table) and every later kernel exited. The
 * frame is not known on the host; the call's output is undefined. */
#define SBZ_CALLFLAG_CORRUPT_BLOCK 4u

static int check_corrupt_block(sbz_dctx *dc)
{
    if ((dc->counters.Frames_RequestTooLarge & SBZ_CALLFLAG_CORRUPT_BLOCK) != 0u)
        return fail(dc, SBZ_ERR_CORRUPT,
                    "corrupt compressed block (sizes, FSE or Huffman tables, or sequences)");
    return SBZ_OK;
}

/* ---- Stage 0: zstdgpu_SubmitStage0 (count blocks per frame) ---- */

static int stage0(sbz_dctx *dc)
{
    const uint32_t nf = dc->frame_count;
    const uint32_t lb = lookback_count(nf);

    /* zstdgpu_ResourceInfo_Stage_0_InitSize */
    if (!dc->geom) {
        if (!dc->ext_cd)
            TRY(buf_size_slack(dc, B_CompressedData, dc->src_bytes_padded / 4u, SBZ_LITERAL_READ_SLACK));
        TRY(buf_size(dc, B_FramesRefs, nf));
    }
    TRY(buf_size(dc, B_FseProbsDefault, NB(kFseProbsDefault)));
    TRY(buf_size(dc, B_Counters, 1));
    TRY(buf_size(dc, B_PerFrameBlockCountRAW, nf));
    TRY(buf_size(dc, B_PerFrameBlockCountRLE, nf));
    TRY(buf_size(dc, B_PerFrameBlockCountCMP, nf));
    TRY(buf_size(dc, B_PerFrameBlockCountAll, nf));
    TRY(buf_size(dc, B_PerFrameBlockCountRAWLookback, lb));
    TRY(buf_size(dc, B_PerFrameBlockCountRLELookback, lb));
    TRY(buf_size(dc, B_PerFrameBlockCountCMPLookback, lb));
    TRY(buf_size(dc, B_PerFrameBlockCountAllLookback, lb));
    TRY(buf_size(dc, B_PerFrameSeqStreamMinIdx, nf));
    TRY(buf_size(dc, B_FrameStatus, nf));
    TRY(buf_size(dc, B_DispatchArgs, 0));

    /* uploads */
    /* the caller's buffer as it is; its last partial word goes up zero-padded, so
     * the device buffer ends in zeros as the padded copy used to */
    if (!dc->geom) {
        if (!dc->ext_cd) {
            const size_t whole = dc->src_size & ~(size_t)3u;
            BE_TRY(dc->be->ops->upload(dc->be, dc->buf[B_CompressedData].ptr, dc->src_ptr, whole),
                   "upload CompressedData");
            if (whole < dc->src_size) {
                memset(dc->src_tail, 0, sizeof(dc->src_tail));
                memcpy(dc->src_tail, dc->src_ptr + whole, dc->src_size - whole);
                BE_TRY(dc->be->ops->upload(dc->be, dc->buf[B_CompressedData].ptr + whole,
                                           dc->src_tail, 4),
                       "upload CompressedData tail");
            }
        }
        BE_TRY(upload_staged(dc, dc->buf[B_FramesRefs].ptr, dc->frames,
                             (size_t)nf * sizeof(sbz_OffsetAndSize)),
               "upload FramesRefs");
    }
    BE_TRY(upload_staged(dc, dc->buf[B_FseProbsDefault].ptr, kFseProbsDefault,
                         sizeof(kFseProbsDefault)),
           "upload FseProbsDefault");

    /* [Init Resources :: Stage 0]: counters (stage-1 FSE buffers are unbound
     * here and untouched by the stage-0 path) */
    {
        const sbz_scalar s[] = { { "initResourcesStage", 0 } };
        TRY(launch(dc, SBZK_InitResources, init_resources_groups(0), NULL, 0, s, NB(s)));
    }
    /* [InitResources :: Memset :: Stage 0] */
    TRY(buf_fill(dc, B_PerFrameSeqStreamMinIdx, ~0u));
    TRY(buf_fill(dc, B_PerFrameBlockCountRAWLookback, 0));
    TRY(buf_fill(dc, B_PerFrameBlockCountRLELookback, 0));
    TRY(buf_fill(dc, B_PerFrameBlockCountCMPLookback, 0));
    TRY(buf_fill(dc, B_PerFrameBlockCountAllLookback, 0));
    /* [Parse Frames :: Count Blocks] */
    {
        const sbz_scalar s[] = { { "frameCount", nf },
                                { "compressedBufferSizeInBytes", dc->src_bytes_padded },
                                { "countBlocksOnly", 1 },
                                { "rawCapacity", ~0u },
                                { "rleCapacity", ~0u },
                                { "cmpCapacity", ~0u },
                                { "allCapacity", ~0u } };
        TRY(launch_items(dc, SBZK_ParseFrames, nf, NULL, 0, s, NB(s)));
    }
    /* [PrefixSum :: Block Counts] (exclusive) */
    TRY(prefix_sum(dc, B_PerFrameBlockCountRAW, B_PerFrameBlockCountRAWLookback, nf, nf, 0));
    TRY(prefix_sum(dc, B_PerFrameBlockCountRLE, B_PerFrameBlockCountRLELookback, nf, nf, 0));
    TRY(prefix_sum(dc, B_PerFrameBlockCountCMP, B_PerFrameBlockCountCMPLookback, nf, nf, 0));
    TRY(prefix_sum(dc, B_PerFrameBlockCountAll, B_PerFrameBlockCountAllLookback, nf, nf, 0));

    /* [Readback Counters :: After Block Count]. FrameStatus is not read here: the
     * count pass does not write it (only the collect pass in stage 1 does), so it
     * would be stale memory. A frame the count pass rejects contributes no blocks,
     * which the host-walk cross-check below catches. */
    if (!dc->exact) { /* checked once, at sbz_dctx_wait */
        dc->stage_done = 0;
        return SBZ_OK;
    }
    TRY(read_counters(dc));
    BE_TRY(dc->be->ops->sync(dc->be), "stage 0");
    if (dc->geom) {
        dc->host_count.rawBlockCount = dc->counters.Blocks_RAW;
        dc->host_count.rleBlockCount = dc->counters.Blocks_RLE;
        dc->host_count.cmpBlockCount = dc->counters.Blocks_CMP;
    } else if (dc->counters.Blocks_RAW != dc->host_count.rawBlockCount ||
               dc->counters.Blocks_RLE != dc->host_count.rleBlockCount ||
               dc->counters.Blocks_CMP != dc->host_count.cmpBlockCount) {
        /* the GPU walk and the host walk read the same headers: any difference is
         * corrupt input (or a bug), never something to size buffers from */
        return fail(dc, SBZ_ERR_CORRUPT,
                    "block counts GPU raw/rle/cmp %u/%u/%u != host %u/%u/%u",
                    dc->counters.Blocks_RAW, dc->counters.Blocks_RLE, dc->counters.Blocks_CMP,
                    dc->host_count.rawBlockCount, dc->host_count.rleBlockCount,
                    dc->host_count.cmpBlockCount);
    }
    dc->stage_done = 0;
    return SBZ_OK;
}

/* ---- Stage 1: zstdgpu_SubmitStage1 (collect blocks, parse compressed blocks) ---- */

static int stage1(sbz_dctx *dc)
{
    const uint32_t nf = dc->frame_count;
    const int dev_bounds = (dc->geom != NULL && !dc->exact);
    /* the host walk's counts (or device-mode capacity bounds) */
    const uint32_t raw = dev_bounds ? dc->cur_raw_cap : dc->host_count.rawBlockCount;
    const uint32_t rle = dev_bounds ? dc->cur_rle_cap : dc->host_count.rleBlockCount;
    const uint32_t cmp = dev_bounds ? dc->cur_cmp_cap : dc->host_count.cmpBlockCount;
    const uint64_t all = dev_bounds ? (uint64_t)dc->cur_all_cap
                                    : (uint64_t)raw + rle + cmp;
    const uint32_t lb_cmp = lookback_count(cmp);

    if (all > 0xFFFFFFFFu / 4u)
        return fail(dc, SBZ_ERR_LIMIT, "block count %llu", (unsigned long long)all);

    /* zstdgpu_ResourceInfo_Stage_1_InitSize */
    {
        const uint64_t seqFseElemMax = DS_FSE_ELEM_MAX_LLEN + DS_FSE_ELEM_MAX_OFFS +
                                       DS_FSE_ELEM_MAX_MLEN;
        const uint64_t nonRleFseTables = (uint64_t)cmp * 4u + 3u;
        const uint64_t fseTables = DS_FSE_RLE_TABLE_COUNT + nonRleFseTables;
        const uint64_t fseElems = DS_FSE_RLE_TABLE_COUNT +
                                  (uint64_t)cmp * (DS_FSE_ELEM_MAX_HUFW + seqFseElemMax) +
                                  seqFseElemMax;

        TRY(buf_size(dc, B_BlocksRAWRefs, raw));
        TRY(buf_size(dc, B_BlocksRLERefs, rle));
        TRY(buf_size(dc, B_BlocksCMPRefs, cmp));
        TRY(buf_size(dc, B_RawBlockSizePrefix, raw));
        TRY(buf_size(dc, B_RleBlockSizePrefix, rle));
        TRY(buf_size(dc, B_RawBlockSizePrefixLookback, lookback_count(raw)));
        TRY(buf_size(dc, B_RleBlockSizePrefixLookback, lookback_count(rle)));
        TRY(buf_size(dc, B_BlockSizePrefix, all));
        TRY(buf_size(dc, B_BlockSizePrefixLookback, lookback_count((uint32_t)all)));
        TRY(buf_size(dc, B_BlockDestOffs, all));
        TRY(buf_size(dc, B_GlobalBlockIndexPerRawBlock, raw));
        TRY(buf_size(dc, B_GlobalBlockIndexPerRleBlock, rle));
        TRY(buf_size(dc, B_GlobalBlockIndexPerCmpBlock, cmp));
        TRY(buf_size(dc, B_PerSeqStreamFinalOffset1, cmp));
        TRY(buf_size(dc, B_PerSeqStreamFinalOffset2, cmp));
        TRY(buf_size(dc, B_PerSeqStreamFinalOffset3, cmp));
        TRY(buf_size(dc, B_PerSeqStreamFinalOffset1Lookback, lb_cmp));
        TRY(buf_size(dc, B_PerSeqStreamFinalOffset2Lookback, lb_cmp));
        TRY(buf_size(dc, B_PerSeqStreamFinalOffset3Lookback, lb_cmp));
        TRY(buf_size(dc, B_PerSeqStreamSeqStart, cmp));
        TRY(buf_size(dc, B_FseInfos, fseTables));
        TRY(buf_size(dc, B_FseProbs, nonRleFseTables * DS_MAX_COUNT_FSE_PROBS));
        TRY(buf_size(dc, B_FseElems, fseElems));
        TRY(buf_size(dc, B_DecompressedHuffmanWeights, (uint64_t)cmp * DS_MAX_COUNT_HUFFMAN_WEIGHTS));
        TRY(buf_size(dc, B_DecompressedHuffmanWeightCount, cmp));
        TRY(buf_size(dc, B_HufRefs, cmp));
        TRY(buf_size(dc, B_LitRefs, (uint64_t)cmp * 4u));
        TRY(buf_size(dc, B_HufLitIdToHufWId_DBG, cmp));
        TRY(buf_size(dc, B_HufWIdToHufLitId, cmp));
        TRY(buf_size(dc, B_HufLitIdToLitStreamId, cmp));
        TRY(buf_size(dc, B_SeqStreamToRef, cmp));
        TRY(buf_size(dc, B_SeqStreamToLLenFseId, cmp));
        TRY(buf_size(dc, B_SeqStreamToOffsFseId, cmp));
        TRY(buf_size(dc, B_SeqStreamToMLenFseId, cmp));
        TRY(buf_size(dc, B_SeqStreamToBlockId, cmp));
        TRY(buf_size(dc, B_CompressedBlocks, cmp));
        TRY(buf_size(dc, B_FseIndexLookbackLLen, lb_cmp));
        TRY(buf_size(dc, B_FseIndexLookbackOffs, lb_cmp));
        TRY(buf_size(dc, B_FseIndexLookbackMLen, lb_cmp));
        TRY(buf_size(dc, B_LitGroupEndPerHuffmanTable, cmp));
        TRY(buf_size(dc, B_LitGroupEndPerHuffmanTableLookback, lb_cmp));
        TRY(buf_size(dc, B_BlockSeqCountPrefixLookback, lb_cmp));
        TRY(buf_size(dc, B_SeqCountPrefixLookback, lb_cmp));
        TRY(buf_size(dc, B_LitStreamCountPrefixLookback, lb_cmp));
        TRY(buf_size(dc, B_HufLitCompactionLookback, lb_cmp));
    }

    /* [InitResources :: Memset :: Stage 1] (+ BlockSize Lookback) */
    TRY(buf_fill(dc, B_RawBlockSizePrefixLookback, 0));
    TRY(buf_fill(dc, B_RleBlockSizePrefixLookback, 0));
    TRY(buf_fill(dc, B_LitGroupEndPerHuffmanTableLookback, 0));
    TRY(buf_fill(dc, B_PerSeqStreamFinalOffset1Lookback, 0));
    TRY(buf_fill(dc, B_PerSeqStreamFinalOffset2Lookback, 0));
    TRY(buf_fill(dc, B_PerSeqStreamFinalOffset3Lookback, 0));
    TRY(buf_fill(dc, B_SeqCountPrefixLookback, 0));
    TRY(buf_fill(dc, B_BlockSeqCountPrefixLookback, 0));
    TRY(buf_fill(dc, B_LitStreamCountPrefixLookback, 0));
    TRY(buf_fill(dc, B_HufLitCompactionLookback, 0));
    TRY(buf_fill(dc, B_FseIndexLookbackLLen, 0));
    TRY(buf_fill(dc, B_FseIndexLookbackOffs, 0));
    TRY(buf_fill(dc, B_FseIndexLookbackMLen, 0));
    TRY(buf_fill(dc, B_HufWIdToHufLitId, ~0u));
    TRY(buf_fill(dc, B_BlockSizePrefixLookback, 0));

    /* [Parse Frames :: Collect Blocks] (before InitResources stage 1 so an
     * overflow sets Frames_RequestTooLarge bit 1 and InitResources exits) */
    {
        const sbz_scalar s[] = { { "frameCount", nf },
                                { "compressedBufferSizeInBytes", dc->src_bytes_padded },
                                { "countBlocksOnly", 0 },
                                { "rawCapacity", raw },
                                { "rleCapacity", rle },
                                { "cmpCapacity", cmp },
                                { "allCapacity", (uint32_t)all } };
        TRY(launch_items(dc, SBZK_ParseFrames, nf, NULL, 0, s, NB(s)));
    }
    /* [Init Resources :: Stage 1]: default FSE infos/probs, RLE tables */
    {
        const sbz_scalar s[] = { { "initResourcesStage", 1 } };
        TRY(launch(dc, SBZK_InitResources, init_resources_groups(1), NULL, 0, s, NB(s)));
    }
    /* [Parse Compressed Blocks] */
    {
        const uint32_t pcmp = dev_bounds ? ~0u : cmp;
        const sbz_scalar s[] = { { "tgOffset", 0 },
                                { "workItemCount", pcmp },
                                { "compressedBufferSizeInBytes", dc->src_bytes_padded },
                                { "frameCount", nf },
                                { "compressedBlockCount", pcmp } };
        TRY(launch_items(dc, SBZK_ParseCompressedBlocks, cmp, NULL, 0, s, NB(s)));
    }
    /* [Prefix RAW/RLE Block Sizes] (exclusive) */
    TRY(prefix_sum(dc, B_RawBlockSizePrefix, B_RawBlockSizePrefixLookback,
                   raw, dev_bounds ? 0xFFFFFFFEu : raw, 0));
    TRY(prefix_sum(dc, B_RleBlockSizePrefix, B_RleBlockSizePrefixLookback,
                   rle, dev_bounds ? 0xFFFFFFFDu : rle, 0));

    if (!dc->exact) {
        /* [Propagate FSE Index] x3 over at most one sequence stream per compressed
         * block; the kernel reads Seq_Streams on the device. No readback. */
        TRY(propagate_fse_index(dc, "SeqStreamToLLenFseId", "FseIndexLookbackLLen", cmp, ~0u));
        TRY(propagate_fse_index(dc, "SeqStreamToOffsFseId", "FseIndexLookbackOffs", cmp, ~0u));
        TRY(propagate_fse_index(dc, "SeqStreamToMLenFseId", "FseIndexLookbackMLen", cmp, ~0u));
        dc->stage_done = 1;
        return SBZ_OK;
    }
    /* [Readback Counters :: After Block Parse] */
    TRY(read_counters(dc));
    /* [Propagate FSE Index] x3: then in-place propagate Repeat-mode FSE-table indices
     * across sequence streams (workItemCount = Seq_Streams). Does not touch counters. */
    TRY(propagate_fse_index(dc, "SeqStreamToLLenFseId", "FseIndexLookbackLLen",
                            dc->counters.Seq_Streams, dc->counters.Seq_Streams));
    TRY(propagate_fse_index(dc, "SeqStreamToOffsFseId", "FseIndexLookbackOffs",
                            dc->counters.Seq_Streams, dc->counters.Seq_Streams));
    TRY(propagate_fse_index(dc, "SeqStreamToMLenFseId", "FseIndexLookbackMLen",
                            dc->counters.Seq_Streams, dc->counters.Seq_Streams));
    /* per-frame status, written by the collect pass of ParseFrames above */
    BE_TRY(dc->be->ops->download(dc->be, dc->frame_status, dc->buf[B_FrameStatus].ptr,
                                 (size_t)nf * 4u),
           "readback FrameStatus");
    BE_TRY(dc->be->ops->sync(dc->be), "stage 1");
    TRY(check_frame_status(dc));
    TRY(check_corrupt_block(dc));
    dc->stage_done = 1;
    return SBZ_OK;
}

/* ---- Stage 2: FSE/huffman/literal/sequence decode + execute ----
 * Follows zstdgpu_SubmitStage2 (zstdgpu.cpp:2879). DS drives every grid via indirect
 * dispatch through UpdateDispatchArgs; here the host reads Counters back and sizes the
 * grids itself (readback mode). The kernel-to-grid mapping is the one in
 * ZstdGpuUpdateDispatchArgs.hlsl: workItemCount per slot is the counter value, and
 * threadgroup size is the kernel's numthreads (the one exception is InitFseTable, which
 * builds one table per threadgroup, so grid = table count, not ceil(count/numthreads)). */

/* `groups`: one threadgroup per table; `count` the kernel's workItemCount (~0u: the
 * table count of this type is read on the device and extra groups exit). */
static int init_fse_table(sbz_dctx *dc, uint32_t groups, uint32_t count, uint32_t tableType,
                          uint32_t startIdx, uint32_t dataStart, uint32_t dataCount)
{
    const sbz_scalar s[] = { { "tgOffset", 0 },       { "workItemCount", count },
                            { "tableType", tableType }, { "tableStartIndex", startIdx },
                            { "tableDataStart", dataStart }, { "tableDataCount", dataCount } };
    return launch(dc, SBZK_InitFseTable, groups, NULL, 0, s, NB(s));
}

/* A capacity that holds what a call needed (`seen`) twice over (1.25x reallocated too often). */
static uint32_t grow_cap(uint32_t cap, uint32_t seen, uint32_t minimum)
{
    uint64_t want = (uint64_t)seen * 2u;
    if (want < minimum)
        want = minimum;
    if (want > 0xFFFFFFF0u)
        want = 0xFFFFFFF0u;
    return (uint32_t)want > cap ? (uint32_t)want : cap;
}

/* Learn from a non-exact call that ran with capacity `ran`: only a count that did
 * not fit (`seen > ran`) grows the capacity, to twice the count. A call that fit
 * changes nothing, so the next call does not reallocate scratch (each cuMemFree
 * waits for the device) just because its defaults were already enough. */
static uint32_t learn_cap(uint32_t cap, uint32_t seen, uint32_t ran, uint32_t minimum)
{
    return seen > ran ? grow_cap(cap, seen, minimum) : cap;
}

/* "Usually nice" literal and sequence capacities for a call of `src` compressed
 * and `decoded` output bytes, before anything is known of its blocks. Real
 * detector data needs at most about 0.2 Huffman literal bytes and 0.007 sequences
 * per output byte (CeO2 u16 at zstd levels 1-9); the limits are 1 and 1/3. A call
 * that needs more is skipped on the device, reported as SBZ_ERR_RETRY, and decoded
 * again by the wait with larger capacities. */
static void default_lit_seq(uint64_t src, uint64_t decoded, uint32_t *lit, uint32_t *seq)
{
    uint64_t l = src * 2u, q = src;
    if (l > decoded)
        l = decoded;
    if (l < 65536u)
        l = 65536u;
    if (q > decoded / 16u)
        q = decoded / 16u;
    if (q < 65536u)
        q = 65536u;
    if (q > decoded / 3u + 64u)
        q = decoded / 3u + 64u;
    if (q < DS_MIN_COUNT_UNCOMPRESSED_SEQ_ELEMS)
        q = DS_MIN_COUNT_UNCOMPRESSED_SEQ_ELEMS;
    if (l > 0xFFFFFFF0u)
        l = 0xFFFFFFF0u;
    if (q > 0xFFFFFFF0u)
        q = 0xFFFFFFF0u;
    *lit = (uint32_t)l;
    *seq = (uint32_t)q;
}

/* SLABITZ_FORCE_OVERFLOW=<mode>[@<k>] (tests): mode 1 = every capacity 1, 2 =
 * literal and sequence capacities 1, in every non-exact call of the context, or
 * only in its non-exact call k (counted from 0) when @<k> is given; read when the
 * context is created, like every switch */
static int force_overflow(const sbz_dctx *dc)
{
    return dc->force_now ? dc->env_force_overflow : 0;
}

/* The start of a zstd call (not of a replay, which is exact): exact mode, and
 * whether this call is forced to overflow. */
static void call_mode(sbz_dctx *dc)
{
    dc->exact = dc->force_exact || dc->env_check_sync;
    dc->n_exact += dc->exact ? 1u : 0u;
    dc->force_now = 0;
    if (!dc->exact) {
        dc->force_now = dc->env_force_overflow > 0 &&
                        (dc->env_force_call < 0 || (uint32_t)dc->env_force_call == dc->n_nonexact);
        ++dc->n_nonexact;
    }
}

/* FinaliseSequenceOffsets threads per call (each strides over the sequences) */
#define SBZ_FSO_THREADS (256u * 1024u)

static int stage2(sbz_dctx *dc)
{
    const uint32_t nf = dc->frame_count;
    const int exact = dc->exact;
    const int dev_bounds = (dc->geom != NULL && !exact);
    const uint32_t cmp = dev_bounds ? dc->cur_cmp_cap : dc->host_count.cmpBlockCount;
    const uint32_t raw = dev_bounds ? dc->cur_raw_cap : dc->host_count.rawBlockCount;
    const uint32_t rle = dev_bounds ? dc->cur_rle_cap : dc->host_count.rleBlockCount;
    const uint32_t all = dev_bounds ? dc->cur_all_cap : (raw + rle + cmp);
    /* exact: the counts read back after stage 1; otherwise host bounds (at most
     * one sequence stream per compressed block) and the context's capacities */
    const uint32_t seqStreams = exact ? dc->counters.Seq_Streams : cmp;
    uint32_t cntLit = exact ? dc->counters.HUF_Streams_DecodedBytes : dc->lit_cap;
    uint32_t cntSeq = exact ? dc->counters.Seq_Streams_DecodedItems : dc->seq_cap;
    uint32_t allocLit, allocSeq;
    uint32_t seqItems;
    uint64_t totalUncomp = 0;
    uint32_t f;

    for (f = 0; f < nf; ++f)
        totalUncomp += dc->frame_infos[f].uncompSize;
    if (!exact && !dev_bounds) {
        /* host walk, not exact: the context's capacities, at least the defaults */
        uint32_t dl, ds;
        const uint64_t src = dc->ext_cd ? (uint64_t)dc->ext_cd_bytes : (uint64_t)dc->src_size;
        default_lit_seq(src, totalUncomp, &dl, &ds);
        /* the generous guess, or twice the most an earlier call needed; capacity
         * costs memory only (no kernel grid is sized from it) */
        dc->cur_lit_cap = dc->lit_cap > dl ? dc->lit_cap : dl;
        dc->cur_seq_cap = dc->seq_cap > ds ? dc->seq_cap : ds;
        if (force_overflow(dc) >= 1)
            dc->cur_lit_cap = dc->cur_seq_cap = 1u;
    }
    if (dev_bounds || !exact) {
        cntLit = dc->cur_lit_cap;
        cntSeq = dc->cur_seq_cap;
        allocLit = cntLit < DS_MIN_COUNT_UNCOMPRESSED_LIT_BYTES
                       ? DS_MIN_COUNT_UNCOMPRESSED_LIT_BYTES : cntLit;
        allocSeq = cntSeq < DS_MIN_COUNT_UNCOMPRESSED_SEQ_ELEMS
                       ? DS_MIN_COUNT_UNCOMPRESSED_SEQ_ELEMS : cntSeq;
    } else {
        if (cntLit < DS_MIN_COUNT_UNCOMPRESSED_LIT_BYTES)
            cntLit = DS_MIN_COUNT_UNCOMPRESSED_LIT_BYTES;
        if (cntSeq < DS_MIN_COUNT_UNCOMPRESSED_SEQ_ELEMS)
            cntSeq = DS_MIN_COUNT_UNCOMPRESSED_SEQ_ELEMS;
        allocLit = cntLit;
        allocSeq = cntSeq;
    }
    seqItems = exact ? dc->counters.Seq_Streams_DecodedItems : allocSeq;
    dc->cur_lit_cap = cntLit;
    dc->cur_seq_cap = cntSeq;
    /* DS kernels address the output with 32-bit byte offsets */
    if (totalUncomp > 0xFFFFFFFFull)
        return fail(dc, SBZ_ERR_LIMIT, "total uncompressed size %llu > 4 GiB; split the request",
                    (unsigned long long)totalUncomp);

    /* zstdgpu_ResourceInfo_Stage_2_InitSize (UnCompressedFramesData/Refs are external). */
    TRY(buf_size_slack(dc, B_DecompressedLiterals, allocLit, SBZ_LITERAL_READ_SLACK));
    TRY(buf_size(dc, B_DecompressedSequenceLLen, allocSeq));
    TRY(buf_size(dc, B_DecompressedSequenceMLen, allocSeq));
    TRY(buf_size(dc, B_DecompressedSequenceOffs, allocSeq));
    TRY(buf_size(dc, B_UnCompressedFramesData, totalUncomp));
    TRY(buf_size(dc, B_UnCompressedFramesRefs, nf));

    /* UnCompressedFramesRefs[f] = {dest offset of frame f, uncompressed size}. */
    {
        sbz_OffsetAndSize *refs = (sbz_OffsetAndSize *)malloc((size_t)nf * sizeof(*refs));
        uint64_t offs = 0;
        if (!refs)
            return fail(dc, SBZ_ERR_NOMEM, "UnCompressedFramesRefs host array");
        for (f = 0; f < nf; ++f) {
            refs[f].offs = (uint32_t)(offs & 0xFFFFFFFFu);
            refs[f].size = (uint32_t)(dc->frame_infos[f].uncompSize & 0xFFFFFFFFu);
            offs += dc->frame_infos[f].uncompSize;
        }
        /* public and device-input calls stage the upload (queued, nothing to wait
         * for); the internal host-input call uploads directly */
        BE_TRY((dc->public_api || dc->geom)
                   ? upload_staged(dc, dc->buf[B_UnCompressedFramesRefs].ptr, refs,
                                   (size_t)nf * sizeof(*refs))
                   : dc->be->ops->upload(dc->be, dc->buf[B_UnCompressedFramesRefs].ptr, refs,
                                         (size_t)nf * sizeof(*refs)),
               "upload UnCompressedFramesRefs");
        free(refs);
    }

    /* [Compute `Per-Huffman Table` Literal Stream Count Prefix] -> DecompressLiteralsGroups */
    {
        const sbz_scalar s[] = { { "tgOffset", 0 },
                                { "workItemCount", dev_bounds ? ~0u : cmp },
                                { "literalsPerGroup", DS_DECOMPRESS_LITERALS_STREAMS_PER_GROUP } };
        TRY(launch_items(dc, SBZK_ComputePrefixSum, cmp, NULL, 0, s, NB(s)));
    }
    if (dc->env_debug_sync) BE_TRY(dc->be->ops->sync(dc->be), "chk:ComputePrefixSum");
    if (exact)
        TRY(read_counters(dc)); /* pick up DecompressLiteralsGroups */

    /* [Init FSE Table] x4 (one threadgroup per table; grid = table count). weight/HufW
     * starts at index 0, LLen at cmp, Offs at 2*cmp+1, MLen at 3*cmp+2. Not exact:
     * at most one table of each kind per compressed block (+1 for the sequence
     * kinds' windows), the kernel reads the real count. */
    if (exact) {
        TRY(init_fse_table(dc, dc->counters.FseHufW, dc->counters.FseHufW, 0u, 0u, fse_data_start_huw(cmp), DS_FSE_ELEM_MAX_HUFW));
        TRY(init_fse_table(dc, dc->counters.FseLLen, dc->counters.FseLLen, 1u, cmp, fse_data_start_llen(cmp), DS_FSE_ELEM_MAX_LLEN));
        TRY(init_fse_table(dc, dc->counters.FseOffs, dc->counters.FseOffs, 2u, 2u * cmp + 1u, fse_data_start_offs(cmp), DS_FSE_ELEM_MAX_OFFS));
        TRY(init_fse_table(dc, dc->counters.FseMLen, dc->counters.FseMLen, 3u, 3u * cmp + 2u, fse_data_start_mlen(cmp), DS_FSE_ELEM_MAX_MLEN));
    } else {
        TRY(init_fse_table(dc, cmp, ~0u, 0u, 0u, fse_data_start_huw(cmp), DS_FSE_ELEM_MAX_HUFW));
        TRY(init_fse_table(dc, cmp + 1u, ~0u, 1u, cmp, fse_data_start_llen(cmp), DS_FSE_ELEM_MAX_LLEN));
        TRY(init_fse_table(dc, cmp + 1u, ~0u, 2u, 2u * cmp + 1u, fse_data_start_offs(cmp), DS_FSE_ELEM_MAX_OFFS));
        TRY(init_fse_table(dc, cmp + 1u, ~0u, 3u, 3u * cmp + 2u, fse_data_start_mlen(cmp), DS_FSE_ELEM_MAX_MLEN));
    }
    if (dc->env_debug_sync) BE_TRY(dc->be->ops->sync(dc->be), "chk:InitFseTable");

    /* [Decompress Huffman Weights] (FSE-compressed) and [Decode Uncompressed Huffman Weights]. */
    {
        /* the kernel bounds itself by Counters.FseHufW (at most one per block) */
        const uint32_t n = exact ? dc->counters.FseHufW : cmp;
        const sbz_scalar s[] = { { "tgOffset", 0 }, { "workItemCount", n } };
        TRY(launch_items(dc, SBZK_DecompressHuffmanWeights, n, NULL, 0, s, NB(s)));
    }
    {
        /* the kernel bounds itself by Counters.HUF_WgtStreams (at most one per block) */
        const uint32_t n = exact ? dc->counters.HUF_WgtStreams : cmp;
        const sbz_scalar s[] = { { "tgOffset", 0 },
                                { "workItemCount", n },
                                { "compressedBufferSizeInBytes", dc->src_bytes_padded } };
        TRY(launch_items(dc, SBZK_DecodeHuffmanWeights, n, NULL, 0, s, NB(s)));
    }
    if (dc->env_debug_sync) BE_TRY(dc->be->ops->sync(dc->be), "chk:HuffWeights");

    /* [Decompress Literals] (grid = DecompressLiteralsGroups). */
    {
        /* Not exact: a bound on DecompressLiteralsGroups (each Huffman table, at most
         * one per block, gets ceil(its streams / per group) groups, and there are at
         * most 4 streams per block); the entry exits above the real count. */
        const uint32_t n = exact ? dc->counters.DecompressLiteralsGroups
                                 : cmp + TG_COUNT(4u * cmp, DS_DECOMPRESS_LITERALS_STREAMS_PER_GROUP);
        const sbz_scalar s[] = { { "tgOffset", 0 },
                                { "workItemCount", n },
                                { "streamsPerGroup", DS_DECOMPRESS_LITERALS_STREAMS_PER_GROUP },
                                { "litCapacity", cntLit } };
        TRY(launch(dc, SBZK_InitHuffmanTableAndDecompressLiterals, n, NULL, 0, s, NB(s)));
    }
    if (dc->env_debug_sync) BE_TRY(dc->be->ops->sync(dc->be), "chk:Literals");

    /* [Decompress Sequences] (reads BlockSizePrefix as per-block literal size). */
    {
        const sbz_scalar s[] = { { "tgOffset", 0 }, { "workItemCount", seqStreams },
                                { "seqCapacity", cntSeq } };
        TRY(launch_items(dc, SBZK_DecompressSequencesMultiStream, seqStreams, NULL, 0, s, NB(s)));
    }
    if (dc->env_debug_sync) BE_TRY(dc->be->ops->sync(dc->be), "chk:Sequences");

    /* [Prefix Block Sizes] (inclusive) now turns BlockSizePrefix into cumulative-inclusive. */
    TRY(prefix_sum(dc, B_BlockSizePrefix, B_BlockSizePrefixLookback,
                   all, dev_bounds ? 0xFFFFFFFCu : all, 1));

    /* [Prefix Sequence Offsets]. */
    {
        const sbz_scalar s[] = { { "tgOffset", 0 }, { "workItemCount", seqStreams },
                                { "frameCount", nf } };
        TRY(launch_items(dc, SBZK_PrefixSequenceOffsets, seqStreams, NULL, 0, s, NB(s)));
    }
    if (dc->env_debug_sync) BE_TRY(dc->be->ops->sync(dc->be), "chk:PrefixSeqOffsets");

    /* [Compute Dest Block Offsets]. */
    {
        const sbz_scalar s[] = { { "tgOffset", 0 },
                                { "workItemCount", dev_bounds ? ~0u : all },
                                { "frameCount", nf } };
        TRY(launch_items(dc, SBZK_ComputeDestBlockOffsets, all, NULL, 0, s, NB(s)));
    }

    /* [Finalise Sequence Offsets]. */
    {
        /* at most SBZ_FSO_THREADS threads, each striding over the sequences
         * (the kernel reads their count): the grid does not grow with the capacity */
        const uint32_t fso = seqItems < SBZ_FSO_THREADS ? seqItems : SBZ_FSO_THREADS;
        const sbz_scalar s[] = { { "tgOffset", 0 }, { "workItemCount", fso },
                                { "seqCapacity", cntSeq } };
        TRY(launch_items(dc, SBZK_FinaliseSequenceOffsets, fso, NULL, 0, s, NB(s)));
    }
    if (dc->env_debug_sync) BE_TRY(dc->be->ops->sync(dc->be), "chk:Finalise");

    /* [Check Sequence Offsets]: one wave per compressed block; a match that
     * reaches before its frame's start marks the block unwritten and sets the frame
     * status (read after this stage, or at the wait). */
    {
        const sbz_scalar s[] = { { "seqCapacity", cntSeq }, { "frameCount", nf } };
        TRY(launch(dc, SBZK_CheckSequenceOffsets, cmp, NULL, 0, s, NB(s)));
    }
    if (dc->env_debug_sync) BE_TRY(dc->be->ops->sync(dc->be), "chk:CheckSeqOffsets");

    /* [Memcpy RAW blocks, Memset RLE blocks]: one 256-thread group per block (grid.x =
     * block count; the kernel has no binary search). Bytes are stored through the u8 view
     * at block edges and as words through a second u32 view of the same buffer. */
    {
        const sbz_bind b[] = { { "inBlocksRefs", B_BlocksRAWRefs },
                              { "inGlobalBlockIndex", B_GlobalBlockIndexPerRawBlock },
                              { "inoutUnCompressedFramesData32", B_UnCompressedFramesData } };
        const sbz_scalar s[] = { { "tgOffset", 0 }, { "flags", 1 } };
        TRY(launch(dc, SBZK_MemsetMemcpy, raw, b, NB(b), s, NB(s)));
    }
    {
        const sbz_bind b[] = { { "inBlocksRefs", B_BlocksRLERefs },
                              { "inGlobalBlockIndex", B_GlobalBlockIndexPerRleBlock },
                              { "inoutUnCompressedFramesData32", B_UnCompressedFramesData } };
        const sbz_scalar s[] = { { "tgOffset", 0 }, { "flags", 0 } };
        TRY(launch(dc, SBZK_MemsetMemcpy, rle, b, NB(b), s, NB(s)));
    }
    if (dc->env_debug_sync) BE_TRY(dc->be->ops->sync(dc->be), "chk:MemsetMemcpy");

    /* [Execute Sequences] (one threadgroup per frame). */
    {
        /* unshuffleElemSize != 0 only for a bitshuffle-zstd call (bshuf_common set
         * up FrameUnshuffle and sized BshufOutput); the kernel then unshuffles each
         * frame of FrameUnshuffle with a nonzero element count into BshufOutput. */
        const sbz_bind b[] = { { "inoutUnCompressedFramesData32", B_UnCompressedFramesData },
                               { "inoutUnCompressedFramesData16", B_UnCompressedFramesData },
                               { "inoutBshufOutput", B_BshufOutput },
                               { "inoutBshufOutput32", B_BshufOutput },
                               { "inoutBshufOutput16", B_BshufOutput },
                               { "inFrameUnshuffle", B_FrameUnshuffle } };
        const sbz_scalar s[] = { { "litCapacity", cntLit }, { "seqCapacity", cntSeq },
                                 { "unshuffleElemSize", dc->unsh_elem } };
        TRY(launch(dc, SBZK_ExecuteSequences, nf, b, NB(b), s, NB(s)));
    }
    if (dc->env_debug_sync) BE_TRY(dc->be->ops->sync(dc->be), "chk:Execute");

    if (!exact) { /* queued only: sbz_dctx_wait checks the counters */
        dc->call_checked = 1;
        dc->pending = 1;
        dc->pending_zstd = 1;
        dc->stage_done = 2;
        return SBZ_OK;
    }
    /* [Readback Counters :: After Block Decompression], and the per-frame status:
     * ComputeDestBlockOffsets and CheckSequenceOffsets report frames that do not fit
     * their content size or reach before their start */
    TRY(read_counters(dc));
    BE_TRY(dc->be->ops->download(dc->be, dc->frame_status, dc->buf[B_FrameStatus].ptr,
                                 (size_t)nf * 4u),
           "readback FrameStatus");
    BE_TRY(dc->be->ops->sync(dc->be), "stage 2");
    TRY(check_frame_status(dc));
    TRY(check_corrupt_block(dc));
    /* capacities for the next calls of this context, from what this one needed */
    dc->lit_cap = grow_cap(dc->lit_cap, dc->counters.HUF_Streams_DecodedBytes,
                           DS_MIN_COUNT_UNCOMPRESSED_LIT_BYTES);
    dc->seq_cap = grow_cap(dc->seq_cap, dc->counters.Seq_Streams_DecodedItems,
                           DS_MIN_COUNT_UNCOMPRESSED_SEQ_ELEMS);
    dc->raw_cap = grow_cap(dc->raw_cap, dc->counters.Blocks_RAW, 1u);
    dc->rle_cap = grow_cap(dc->rle_cap, dc->counters.Blocks_RLE, 1u);
    dc->cmp_cap = grow_cap(dc->cmp_cap, dc->counters.Blocks_CMP, 1u);
    dc->all_cap = grow_cap(dc->all_cap, dc->counters.Blocks_RAW + dc->counters.Blocks_RLE +
                                            dc->counters.Blocks_CMP, 1u);
    dc->stage_done = 2;
    return SBZ_OK;
}

/* ---- public API ---- */

sbz_dctx *sbz_dctx_create(sbz_backend *be, int own_backend)
{
    sbz_dctx *dc;
    if (!be)
        return NULL;
    dc = (sbz_dctx *)calloc(1, sizeof(*dc));
    if (!dc) {
        if (own_backend)
            be->ops->destroy(be);
        return NULL;
    }
    dc->be = be;
    dc->own_be = own_backend;
    dc->stage_done = -1;
    dc->stage_slot = -1;
    dc->lz4_fused = sbz_env_int("SLABITZ_LZ4_FUSED", 1) != 0;
    {
        const int m = sbz_env_int("SLABITZ_ZSTD_FUSED", 1);
        dc->zstd_fused = m == 0 ? 0 : (m == 2 ? 2 : 1);
    }
    dc->env_debug_sync = sbz_env_int("SLABITZ_DEBUG_SYNC", 0) > 0;
    dc->env_check_sync = sbz_env_int("SLABITZ_CHECK_SYNC", 0) > 0;
    {
        const char *v = getenv("SLABITZ_FORCE_OVERFLOW");
        const char *at = v ? strchr(v, '@') : NULL;
        dc->env_force_overflow = v ? atoi(v) : 0;
        dc->env_force_call = at ? atoi(at + 1) : -1;
    }
    return dc;
}

sbz_dctx *sbz_dctx_create_cuda(int device, const char *kernel_dir, char *errbuf, size_t errlen)
{
    sbz_backend *be = sbz_cuda_create(device, kernel_dir, errbuf, errlen);
    sbz_dctx *dc = sbz_dctx_create(be, 1);
    if (be && !dc && errbuf && errlen)
        snprintf(errbuf, errlen, "out of host memory");
    return dc;
}

void sbz_dctx_destroy(sbz_dctx *dc)
{
    int b, entered;
    if (!dc)
        return;
    entered = sbz_be_enter(dc->be) == SBZ_OK;
    dc->be->ops->sync_done(dc->be);
    for (b = 0; b < B_COUNT; ++b)
        dc->be->ops->free(dc->be, dc->buf[b].ptr);
    sbz_stage_free(dc->be, &dc->stages);
    for (b = 0; b < (int)dc->nrec; ++b)
        free(dc->recs[b].spans);
    free(dc->recs);
    for (b = 0; b < (int)(dc->rec_cap / SBZ_SNAP_BLOCK); ++b)
        dc->be->ops->host_free(dc->be, dc->snap_blk[b]);
    free(dc->snap_blk);
    if (dc->own_be)
        dc->be->ops->destroy(dc->be); /* restores the caller's context itself */
    else if (entered)
        sbz_be_leave(dc->be);
    free(dc->frames);
    free(dc->frame_infos);
    free(dc->frame_status);
    free(dc);
}

const char *sbz_dctx_error(const sbz_dctx *dc)
{
    return dc ? dc->err : "null context";
}

static int sbz_dctx_parse_impl(sbz_dctx *dc, const void *src, size_t srcSize)
{
    if (!dc || !src)
        return SBZ_ERR_ARGS;
    dc->be->ops->set_stream(dc->be, NULL, 1);
    dc->err[0] = 0;
    dc->stage_done = -1;
    TRY(host_prepare(dc, src, srcSize, NULL, 0, NULL));
    dc->exact = 1; /* a debug call: the counters are read after each stage */
    TRY(stage0(dc));
    TRY(stage1(dc));
    return SBZ_OK;
}

static int decompress_frames_internal(sbz_dctx *dc, const void *src, size_t srcSize,
                                      const sbz_frame_span *frames, uint32_t nframes,
                                      const uint32_t *expected);

/* A call that may have been queued without the exact checks waits for itself. */
static int finish(sbz_dctx *dc)
{
    return dc->pending ? sbz_dctx_wait(dc) : SBZ_OK;
}

static int sbz_dctx_decompress_impl(sbz_dctx *dc, const void *src, size_t srcSize)
{
    if (!dc || !src)
        return SBZ_ERR_ARGS;
    dc->be->ops->set_stream(dc->be, NULL, 1);
    dc->err[0] = 0;
    dc->stage_done = -1;
    TRY(check_idle(dc));
    dc->rp_kind = CALL_ZSTD;
    dc->rp_src = src;
    dc->rp_size = srcSize;
    TRY(decompress_frames_internal(dc, src, srcSize, NULL, 0, NULL));
    return finish(dc);
}

static int decompress_frames_internal(sbz_dctx *dc, const void *src, size_t srcSize,
                                      const sbz_frame_span *frames, uint32_t nframes,
                                      const uint32_t *expected)
{
    TRY(host_prepare(dc, src, srcSize, frames, nframes, expected));
    /* exact (readback) mode on a replay and on demand (SLABITZ_CHECK_SYNC);
     * otherwise queued with no host wait before sbz_dctx_wait: the capacities
     * start from default_lit_seq, and an overflow is replayed by the wait */
    call_mode(dc);
    TRY(stage0(dc));
    TRY(stage1(dc));
    TRY(stage2(dc));
    return SBZ_OK;
}

static int sbz_dctx_decompress_frames_impl(sbz_dctx *dc, const void *src, size_t srcSize,
                                           const sbz_frame_span *frames, uint32_t nframes)
{
    if (!dc || !src || !frames)
        return SBZ_ERR_ARGS;
    dc->be->ops->set_stream(dc->be, NULL, 1);
    dc->err[0] = 0;
    dc->stage_done = -1;
    TRY(check_idle(dc));
    dc->rp_kind = CALL_ZSTD_SPANS;
    dc->rp_src = src;
    dc->rp_size = srcSize;
    dc->rp_spans = frames;
    dc->rp_n = nframes;
    TRY(decompress_frames_internal(dc, src, srcSize, frames, nframes, NULL));
    return finish(dc);
}

/* ---- bitshuffle-zstd chunks (bshuf_h5filter.c / bitshuffle_core.c) ---- */

static uint64_t sbz_be64(const uint8_t *p)
{
    return ((uint64_t)p[0] << 56) | ((uint64_t)p[1] << 48) | ((uint64_t)p[2] << 40) |
           ((uint64_t)p[3] << 32) | ((uint64_t)p[4] << 24) | ((uint64_t)p[5] << 16) |
           ((uint64_t)p[6] << 8) | (uint64_t)p[7];
}

static uint32_t sbz_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

/* Per-chunk decode layout (host walk of a bitshuffle-zstd chunk). Sizes in
 * elements, e = elemSize: [BE u64 total][BE u32 block bytes]; B = block/e = the
 * block's element count (a multiple of 8); S = total/e. floor(S/B) full blocks of
 * B elements then one block of (S%B) - (S%B)%8 elements if nonzero; each block
 * [BE u32 c][c bytes = one zstd frame] decoding to (elems x e) bit-transposed
 * bytes; then (S%8) x e raw bytes, not transposed. */
typedef struct sbz_bshuf_chunk {
    uint64_t inOffs;      /* chunk's frames byte offset in UnCompressedFramesData */
    uint64_t outOffs;     /* chunk's output byte offset in BshufOutput */
    uint64_t frameBytes;  /* decoded bytes of the frames (nfull*B*e + last2*e) */
    uint64_t tailBytes;   /* (S%8)*e raw bytes, stored untransposed after frameBytes */
    uint64_t blockBytes;  /* decoded bytes of one full block = B*e */
    uint64_t tailOff;     /* src byte offset of the raw tail */
    uint32_t nfull;       /* floor(S/B) */
    uint32_t lastElems;   /* (S%B)-(S%B)%8, 0 if none */
    uint32_t blockElems;  /* B */
} sbz_bshuf_chunk;

/* A chunk's layout from the stated geometry (the rules of the host
 * walk below, without reading the chunk). SBZ_ERR_ARGS if the geometry is not
 * a valid bitshuffle layout. */
static int bshuf_geom_chunk(sbz_dctx *dc, const sbz_bshuf_geom *g, sbz_bshuf_chunk *ci)
{
    const uint32_t e = g->elemSize;
    uint64_t S, B, nfull, last2;
    if (e == 0 || e > 8 || g->chunkBytes % e || g->blockBytes == 0 || g->blockBytes % e ||
        (g->blockBytes / e) % 8u || g->chunkBytes > 0xFFFFFFFFull)
        return fail(dc, SBZ_ERR_ARGS, "geometry e=%u chunk %llu block %u is not a bitshuffle "
                    "layout", e, (unsigned long long)g->chunkBytes, g->blockBytes);
    S = g->chunkBytes / e;
    B = g->blockBytes / e;
    nfull = S / B;
    last2 = (S - nfull * B) - (S - nfull * B) % 8u;
    memset(ci, 0, sizeof(*ci));
    ci->frameBytes = (nfull * B + last2) * e;
    ci->tailBytes = (S % 8u) * e;
    ci->blockBytes = B * e;
    ci->nfull = (uint32_t)nfull;
    ci->lastElems = (uint32_t)last2;
    ci->blockElems = (uint32_t)B;
    return SBZ_OK;
}

/* One LZ4 block's decode record, mirrored in kernels/Lz4DecodeBlocks.slang and
 * kernels/Lz4DecodeUnshuffle.slang (Lz4BlockRef). Element size 20 (5 x uint32). */
typedef struct sbz_bshuf_block {
    uint32_t inputOffs;   /* byte offset in CompressedData of the block's LZ4 data */
    uint32_t compSize;    /* compressed bytes (the [BE u32 c] record's value) */
    uint32_t decodedSize; /* bytes the block must decode to */
    uint32_t outOffs;     /* the block's output offset (see each kernel's space) */
    uint32_t chunkIndex;
} sbz_bshuf_block;

typedef struct sbz_lz4_collect {
    sbz_bshuf_block *ubuf;
    sbz_bshuf_block *fbuf;
    uint32_t nu, ucap;
    uint32_t nf, fcap;
} sbz_lz4_collect;

static void lz4_collect_free(sbz_lz4_collect *col)
{
    free(col->ubuf);
    free(col->fbuf);
    col->ubuf = col->fbuf = NULL;
    col->nu = col->ucap = col->nf = col->fcap = 0;
}

static int lz4_collect_push(sbz_dctx *dc, sbz_bshuf_block **buf, uint32_t *n, uint32_t *cap,
                            uint32_t reserve_hint, uint32_t inputOffs, uint32_t compSize,
                            uint32_t decodedSize, uint32_t outOffs, uint32_t chunkIndex)
{
    if (*n == *cap) {
        uint32_t nc = *cap ? (*cap * 2u) : (reserve_hint ? reserve_hint : 64u);
        sbz_bshuf_block *nb = (sbz_bshuf_block *)realloc(*buf, (size_t)nc * sizeof(*nb));
        if (!nb)
            return fail(dc, SBZ_ERR_NOMEM, "LZ4 block table");
        *buf = nb;
        *cap = nc;
    }
    (*buf)[*n].inputOffs = inputOffs;
    (*buf)[*n].compSize = compSize;
    (*buf)[*n].decodedSize = decodedSize;
    (*buf)[*n].outOffs = outOffs;
    (*buf)[*n].chunkIndex = chunkIndex;
    ++(*n);
    return SBZ_OK;
}

static int bshuf_chunk_full_fused(sbz_dctx *dc, uint32_t elemSize, uint32_t blockElems);

/* Host walk of one chunk: header, every block record, and the raw tail.
 * When `col != NULL` (LZ4 host walk), also populates `col->fbuf` / `col->ubuf`
 * in the same single pass. Returns SBZ_OK and fills *ci, or SBZ_ERR_* on error. */
static int bshuf_walk_chunk(sbz_dctx *dc, const uint8_t *c, uint64_t clen, uint64_t base,
                            uint32_t elemSize, sbz_bshuf_chunk *ci, sbz_lz4_collect *col,
                            uint32_t chunkIdx, uint64_t inOffs, uint64_t outOffs,
                            uint32_t nchunks)
{
    uint64_t total, S, B, nfull, last, last2, pos, frameBytes, tail;
    uint64_t ios = inOffs, bs = 0;
    uint32_t blockBytes, k, nf;
    int fuse = 0;

    if (clen < 12)
        return fail(dc, SBZ_ERR_CORRUPT, "chunk too short (%llu bytes)", (unsigned long long)clen);
    total = sbz_be64(c);
    blockBytes = sbz_be32(c + 8);
    /* one call decodes at most 4 GiB (32-bit offsets): refuse a larger chunk before
     * any count below is narrowed to 32 bits or added to the call's totals */
    if (total > 0xFFFFFFFFull)
        return fail(dc, SBZ_ERR_LIMIT, "chunk %u decodes to %llu bytes > 4 GiB", chunkIdx,
                    (unsigned long long)total);
    if (total % elemSize)
        return fail(dc, SBZ_ERR_CORRUPT, "chunk total %llu not a multiple of e=%u",
                    (unsigned long long)total, elemSize);
    if (blockBytes == 0 || blockBytes % elemSize)
        return fail(dc, SBZ_ERR_CORRUPT, "block bytes %u not a multiple of e=%u", blockBytes,
                    elemSize);
    S = total / elemSize;
    B = blockBytes / elemSize;
    if (B == 0 || B % 8)
        return fail(dc, SBZ_ERR_CORRUPT, "block elems %llu not a multiple of 8",
                    (unsigned long long)B);
    nfull = S / B;
    last = S - nfull * B;
    last2 = last - last % 8;
    nf = (uint32_t)(nfull + (last2 ? 1u : 0u));
    if (col)
        fuse = bshuf_chunk_full_fused(dc, elemSize, (uint32_t)B);

    /* walk the block records */
    pos = 12;
    for (k = 0; k < nf; ++k) {
        uint32_t cs;
        if (clen - pos < 4)
            return fail(dc, SBZ_ERR_CORRUPT, "chunk: block size record %u past the end", k);
        cs = sbz_be32(c + pos);
        if (cs == 0)
            return fail(dc, SBZ_ERR_CORRUPT, "chunk: block %u has size 0", k);
        if (clen - pos - 4 < cs)
            return fail(dc, SBZ_ERR_CORRUPT, "chunk: block %u frame (%u bytes) past the end", k, cs);
        if (col) {
            const int isFull = k < (uint32_t)nfull;
            const uint32_t dsz = (uint32_t)((isFull ? B : last2) * elemSize);
            if (fuse && isFull) {
                TRY(lz4_collect_push(dc, &col->fbuf, &col->nf, &col->fcap,
                                     (uint32_t)(nchunks * (uint32_t)nfull),
                                     (uint32_t)(base + pos + 4u), cs, dsz,
                                     (uint32_t)(outOffs + bs), chunkIdx));
                bs += dsz;
            } else {
                const uint32_t hint = fuse ? nchunks : (uint32_t)(nchunks * nf);
                TRY(lz4_collect_push(dc, &col->ubuf, &col->nu, &col->ucap, hint,
                                     (uint32_t)(base + pos + 4u), cs, dsz,
                                     (uint32_t)ios, chunkIdx));
            }
            ios += dsz;
        }
        pos += 4u + cs;
    }

    tail = (S % 8u) * elemSize;
    if (clen - pos < tail)
        return fail(dc, SBZ_ERR_CORRUPT, "chunk: raw tail (%llu bytes) past the end",
                    (unsigned long long)tail);
    frameBytes = (nfull * B + last2) * elemSize;

    ci->inOffs = 0;      /* set by the caller (running over prior chunks) */
    ci->outOffs = 0;     /* set by the caller */
    ci->frameBytes = frameBytes;
    ci->tailBytes = tail;
    ci->blockBytes = B * elemSize;
    ci->tailOff = base + pos;
    ci->nfull = (uint32_t)nfull;
    ci->lastElems = (uint32_t)last2;
    ci->blockElems = (uint32_t)B;
    return SBZ_OK;
}

/* Whether this chunk's full blocks take the fused LZ4 decode+unshuffle path.
 * The fused kernel only handles full blocks that fit the
 * 8 KB tile, with e in {1,2,4} and blockElems % 32 == 0 (the BitUnshuffleWarp
 * cases). The partial last block and every other case go unfused. */
static int bshuf_chunk_full_fused(sbz_dctx *dc, uint32_t elemSize, uint32_t blockElems)
{
    if (!dc->lz4_fused)
        return 0;
    if (elemSize != 1u && elemSize != 2u && elemSize != 4u)
        return 0;
    if (blockElems % 32u)
        return 0;
    if ((uint64_t)blockElems * elemSize > SBZ_LZ4_FUSED_MAX_BLOCK)
        return 0;
    return 1;
}

/* Whether a bitshuffle-zstd block of `blockElems` elements is unshuffled inside
 * ExecuteSequences (its group, after executing the frame): the BitUnshuffleWarp cases, up
 * to SBZ_ZSTD_FUSED_MAX_BLOCK bytes unless SLABITZ_ZSTD_FUSED=2. */
static int zstd_block_fused(const sbz_dctx *dc, uint32_t elemSize, uint32_t blockElems)
{
    if (!dc->zstd_fused)
        return 0;
    if (!(elemSize == 1u || elemSize == 2u || elemSize == 4u) || blockElems == 0u ||
        blockElems % 32u != 0u)
        return 0;
    return dc->zstd_fused == 2 || (uint64_t)blockElems * elemSize <= SBZ_ZSTD_FUSED_MAX_BLOCK;
}

/* The per-frame table of the fused zstd unshuffle, in frame order (chunk by chunk,
 * block by block, as the frames are decoded into UnCompressedFramesData). Uploads it,
 * sets dc->unsh_elem and returns in *any whether a frame is fused. */
static int zstd_fused_table(sbz_dctx *dc, const sbz_bshuf_chunk *ci, uint32_t nchunks,
                            uint32_t elemSize, uint64_t nframes, int *any)
{
    uint32_t *t;
    uint32_t c, k, fi = 0, nfused = 0;
    *any = 0;
    dc->unsh_elem = 0;
    dc->zstd_fused_frames = 0;
    if (!dc->zstd_fused || dc->zz || nframes == 0 || nframes > 0xFFFFFFFFull)
        return SBZ_OK;
    t = (uint32_t *)calloc((size_t)nframes, 16u);
    if (!t)
        return fail(dc, SBZ_ERR_NOMEM, "fused unshuffle table");
    for (c = 0; c < nchunks; ++c) {
        const uint32_t nb = ci[c].nfull + (ci[c].lastElems ? 1u : 0u);
        const uint64_t step = (uint64_t)ci[c].blockElems * elemSize;
        for (k = 0; k < nb && fi < nframes; ++k, ++fi) {
            const uint32_t elems = k < ci[c].nfull ? ci[c].blockElems : ci[c].lastElems;
            if (!zstd_block_fused(dc, elemSize, elems))
                continue;
            t[4u * fi] = (uint32_t)(ci[c].inOffs + k * step);
            t[4u * fi + 1u] = (uint32_t)(ci[c].outOffs + k * step);
            t[4u * fi + 2u] = elems;
            ++nfused;
        }
    }
    if (nfused > 0) {
        int rc = buf_size(dc, B_FrameUnshuffle, nframes);
        if (rc == SBZ_OK)
            rc = upload_staged(dc, dc->buf[B_FrameUnshuffle].ptr, t, (size_t)nframes * 16u);
        if (rc != SBZ_OK) {
            free(t);
            return be_fail(dc, rc, "upload fused unshuffle table");
        }
        dc->unsh_elem = elemSize;
        dc->zstd_fused_frames = nfused;
        *any = 1;
    }
    free(t);
    return SBZ_OK;
}

/* ---- batched unshuffle ----
 * The unshuffle kernels take a block table (uint2 {inByteOffset, outByteOffset} per
 * block). All blocks of a call are collected into buckets keyed by
 * (kernel, elemSize, blockElems), then each kernel is launched ONCE per bucket instead
 * of once per chunk part: in practice one launch for the full blocks and one for the
 * partial last blocks, independent of the number of chunks. */

typedef struct sbz_unsh_ref { uint32_t inOff, outOff; } sbz_unsh_ref;
typedef struct sbz_unsh_bucket {
    int kernel;          /* SBZK_BitUnshuffleWarp or SBZK_BitUnshuffleSlow */
    uint32_t elemSize;
    uint32_t blockElems; /* every entry is a block of this many elements */
    uint32_t n;
    uint32_t cap;
    sbz_unsh_ref *refs;
} sbz_unsh_bucket;
/* The buckets of one call. Grown as needed: a call whose chunks have many different
 * partial-last-block sizes gets one bucket (one launch) per size, never an error.
 * `hint` is the last bucket used, so the common case (runs of blocks with the same
 * key) does not scan the list. */
typedef struct sbz_unsh_set {
    sbz_unsh_bucket *b;
    int n, cap, hint;
} sbz_unsh_set;

static void bshuf_set_free(sbz_unsh_set *set)
{
    int i;
    for (i = 0; i < set->n; ++i)
        free(set->b[i].refs);
    free(set->b);
    set->b = NULL;
    set->n = set->cap = set->hint = 0;
}

/* The kernel to unshuffle a block of `blockElems` elements of `elemSize`-byte elements:
 * the warp kernel handles e in {1,2,4} with blockElems % 32 == 0, else the slow one. */
static int bshuf_unshuffle_kernel(uint32_t elemSize, uint32_t blockElems)
{
    if ((elemSize == 1 || elemSize == 2 || elemSize == 4) && blockElems % 32u == 0)
        return SBZK_BitUnshuffleWarp;
    return SBZK_BitUnshuffleSlow;
}

/* Append one block {inOff, outOff} to the bucket keyed by (kernel, elemSize, blockElems). */
static int bshuf_bucket_add(sbz_dctx *dc, sbz_unsh_set *set, uint32_t elemSize,
                            uint32_t blockElems, uint32_t inOff, uint32_t outOff)
{
    const int kernel = bshuf_unshuffle_kernel(elemSize, blockElems);
    int i = set->hint;
    sbz_unsh_bucket *bk;
    if (!(i < set->n && set->b[i].kernel == kernel && set->b[i].elemSize == elemSize &&
          set->b[i].blockElems == blockElems)) {
        for (i = 0; i < set->n; ++i)
            if (set->b[i].kernel == kernel && set->b[i].elemSize == elemSize &&
                set->b[i].blockElems == blockElems)
                break;
    }
    if (i == set->n) {
        if (set->n == set->cap) {
            const int nc = set->cap ? set->cap * 2 : 8;
            sbz_unsh_bucket *nbk = (sbz_unsh_bucket *)realloc(set->b, (size_t)nc * sizeof(*nbk));
            if (!nbk)
                return fail(dc, SBZ_ERR_NOMEM, "unshuffle buckets");
            set->b = nbk;
            set->cap = nc;
        }
        bk = &set->b[set->n++];
        bk->kernel = kernel;
        bk->elemSize = elemSize;
        bk->blockElems = blockElems;
        bk->n = 0;
        bk->cap = 0;
        bk->refs = NULL;
    }
    set->hint = i;
    bk = &set->b[i];
    if (bk->n == bk->cap) {
        uint32_t nc = bk->cap ? bk->cap * 2u : 64u;
        sbz_unsh_ref *r = (sbz_unsh_ref *)realloc(bk->refs, (size_t)nc * sizeof(*r));
        if (!r)
            return fail(dc, SBZ_ERR_NOMEM, "unshuffle block table");
        bk->refs = r;
        bk->cap = nc;
    }
    bk->refs[bk->n].inOff = inOff;
    bk->refs[bk->n].outOff = outOff;
    ++bk->n;
    return SBZ_OK;
}

/* Collect one chunk's unshuffle parts into the buckets: its full blocks (unless a
 * fused kernel handles them, `fullFused`) and its partial last block (unless
 * `lastFused`: only the zstd path fuses a last block). */
static int bshuf_unshuffle_collect(sbz_dctx *dc, sbz_unsh_set *set,
                                   uint32_t blockElems, uint32_t nfull, uint32_t lastElems,
                                   uint32_t elemSize, uint32_t inOff, uint32_t outOff,
                                   uint32_t fullFused, uint32_t lastFused)
{
    uint32_t b;
    if (nfull > 0 && !fullFused) {
        const uint32_t step = (uint32_t)((uint64_t)blockElems * elemSize);
        for (b = 0; b < nfull; ++b)
            TRY(bshuf_bucket_add(dc, set, elemSize, blockElems, inOff + b * step,
                                 outOff + b * step));
    }
    if (lastElems > 0 && !lastFused) {
        const uint32_t step = (uint32_t)((uint64_t)nfull * blockElems * elemSize);
        TRY(bshuf_bucket_add(dc, set, elemSize, lastElems, inOff + step, outOff + step));
    }
    return SBZ_OK;
}

/* The scalars of the kernels that map elements back (kernels/lib/zigzag.slangh), last in
 * a launch's list: a call without zigzag passes the list without them. */
#define ZZ_NSCALARS 4
#define ZZ_SCALARS(dc)                                                        \
    { "centerCount", (dc)->zz ? zz_count(dc) : 0u },                          \
    { "centerStride", (dc)->zz ? zz_stride(dc) : 0u },                        \
    { "centerBlockBytes", (dc)->zz ? (dc)->zz->geom.blockBytes : 0u },        \
    { "centerPerChunk", (dc)->zz ? zz_per_chunk(dc) : 0u }

/* Map back the last elements of each chunk, which are in the output as they were stored.
 * check_status: not in chunks with a nonzero chunk status. */
static int zigzag_tails(sbz_dctx *dc, int check_status)
{
    const sbz_call_rec *r = dc->zz;
    const uint32_t e = r->geom.elemSize;
    const uint32_t tail = (uint32_t)(r->geom.chunkBytes / e % 8u);
    const sbz_scalar s[] = { { "elemSize", e }, { "chunkCount", r->n },
                            { "tailOffset", (uint32_t)(r->geom.chunkBytes - tail * e) },
                            { "tailElems", tail }, { "checkStatus", check_status ? 1u : 0u },
                            { "tgOffset", 0u }, { "centerCount", zz_count(dc) },
                            { "centerStride", zz_stride(dc) },
                            { "centerPerChunk", zz_per_chunk(dc) } };
    const sbz_bind b[] = { { "inChunkStatus", B_GzLz4Status } };
    if (tail == 0u)
        return SBZ_OK;
    if (dc->buf[B_GzLz4Status].bytes == 0)
        TRY(buf_size(dc, B_GzLz4Status, 1));
    return launch_items(dc, SBZK_ZigzagTail, r->n * tail, b, NB(b), s, NB(s));
}

/* Launch one unshuffle kernel per (non-empty) bucket; all blocks of the call go in the
 * one launch of each group. `in` holds the bit-transposed blocks: UnCompressedFramesData
 * after a decode, CompressedData when the chunks are not compressed. */
static int bshuf_unshuffle_launch(sbz_dctx *dc, const sbz_unsh_set *set, int in)
{
    const int zz = dc->zz != NULL;
    int i;
    uint32_t nmax = 0;
    const int bshuf = B_BshufOutput;
    const sbz_bind binds[] = { { "inUnCompressedFramesData", in },
                              { "inoutBshufOutput", bshuf },
                              { "inBlockTable", B_GzUnshuffleRef } };
    /* the warp kernel also takes uint32 word views and a uint4 store view of the same
     * two buffers (the byte views are the only ones the slow kernel needs) */
    const sbz_bind wbinds[] = { { "inUnCompressedFramesData", in },
                               { "inUnCompressedFramesData32", in },
                               { "inoutBshufOutput", bshuf },
                               { "inoutBshufOutput32", bshuf },
                               { "inoutBshufOutput16", bshuf },
                               { "inBlockTable", B_GzUnshuffleRef } };
    /* size the table once for the largest bucket: growing it between launches would
     * free the buffer an earlier, still queued launch reads. Each bucket's upload is
     * stream-ordered after the previous bucket's launch. */
    for (i = 0; i < set->n; ++i)
        if (set->b[i].n > nmax)
            nmax = set->b[i].n;
    if (nmax == 0)
        return SBZ_OK;
    TRY(buf_size(dc, B_GzUnshuffleRef, nmax));
    for (i = 0; i < set->n; ++i) {
        const sbz_unsh_bucket *bk = &set->b[i];
        if (bk->n == 0)
            continue;
        BE_TRY(upload_staged(dc, dc->buf[B_GzUnshuffleRef].ptr, bk->refs,
                                   (size_t)bk->n * sizeof(*bk->refs)),
               "upload unshuffle table");
        if (bk->kernel == SBZK_BitUnshuffleWarp) {
            const uint32_t groups = bk->blockElems / 32u;
            const uint32_t nslices = (groups + 31u) / 32u;
            const sbz_scalar s[] = { { "elemSize", bk->elemSize }, { "blockElems", bk->blockElems },
                                    { "fullBlocks", bk->n }, { "tgOffset", 0u }, ZZ_SCALARS(dc) };
            TRY(launch(dc, zz ? SBZK_BitUnshuffleWarpZz : SBZK_BitUnshuffleWarp,
                       (bk->n * nslices + 7u) / 8u, wbinds, NB(wbinds), s,
                       NB(s) - (zz ? 0 : ZZ_NSCALARS)));
        } else {
            const sbz_scalar s[] = { { "elemSize", bk->elemSize }, { "blockElems", bk->blockElems },
                                    { "fullBlocks", bk->n }, { "tgOffset", 0u }, ZZ_SCALARS(dc) };
            /* n * blockElems elements are at most the call's output, which
             * bshuf_common keeps under 4 GiB: at most 2^24 groups of 256 */
            const uint32_t groups =
                (uint32_t)TG_COUNT((uint64_t)bk->n * bk->blockElems, 256u);
            TRY(launch(dc, zz ? SBZK_BitUnshuffleSlowZz : SBZK_BitUnshuffleSlow, groups, binds,
                       NB(binds), s, NB(s) - (zz ? 0 : ZZ_NSCALARS)));
        }
    }
    return SBZ_OK;
}

/* Decode the bitshuffle-LZ4 blocks of all chunks and unshuffle the full blocks
 * here if the fused path is eligible for a chunk's full blocks. Two block tables:
 * `fbuf` (the fused path) and `ubuf` (the unfused path), pre-populated by
 * bshuf_walk_chunk on the host path or by BshufWalkChunks on the device path. */
static int bshuf_decode_lz4(sbz_dctx *dc, const void *src, size_t srcSize,
                            const sbz_frame_span *chunks, uint32_t nchunks, uint32_t elemSize,
                            const sbz_bshuf_chunk *ci, uint64_t decoded,
                            uint64_t totalOut, const sbz_lz4_collect *col)
{
    const sbz_bshuf_block *ubuf = col ? col->ubuf : NULL;
    const sbz_bshuf_block *fbuf = col ? col->fbuf : NULL;
    uint32_t nu = col ? col->nu : 0u;
    uint32_t nf = col ? col->nf : 0u;
    uint32_t i;
    int rc = SBZ_OK;

    /* nblocks can be 0 (chunks of fewer than 8 elements): the status is still cleared and
     * the walk kernel still copies the elements */
    if (dc->geom) {
        /* device input: sizes from the geometry; the BshufWalkChunks kernel walks the
         * block records on the device and writes both tables and the raw tails */
        const sbz_bshuf_chunk *c0 = &ci[0];
        const int fuse = bshuf_chunk_full_fused(dc, elemSize, c0->blockElems);
        const uint32_t nblk = c0->nfull + (c0->lastElems ? 1u : 0u);
        uint32_t *spans = (uint32_t *)malloc((size_t)nchunks * 8u);
        (void)src;
        nf = fuse ? nchunks * c0->nfull : 0u;
        nu = fuse ? (c0->lastElems ? nchunks : 0u) : nchunks * nblk;
        if (!spans)
            return fail(dc, SBZ_ERR_NOMEM, "chunk spans");
        for (i = 0; i < nchunks; ++i) {
            spans[2 * i] = (uint32_t)chunks[i].offs;
            spans[2 * i + 1] = (uint32_t)chunks[i].size;
        }
        rc = buf_size(dc, B_ChunkSpans, nchunks);
        if (rc == SBZ_OK)
            rc = upload_staged(dc, dc->buf[B_ChunkSpans].ptr, spans, (size_t)nchunks * 8u);
        free(spans);
        if (rc != SBZ_OK)
            return be_fail(dc, rc, "upload chunk spans");
        TRY(buf_size(dc, B_UnCompressedFramesData, decoded));
        TRY(buf_size(dc, B_BshufOutput, totalOut));
        TRY(buf_size(dc, B_GzLz4BlockRef, nu ? nu : 1u));
        TRY(buf_size(dc, B_GzLz4BlockRefFused, nf ? nf : 1u));
        TRY(buf_size(dc, B_GzLz4Status, nchunks));
        TRY(buf_fill(dc, B_GzLz4Status, 0));
        {
            const uint32_t outStride = (uint32_t)(dc->dst_stride
                                                  ? dc->dst_stride
                                                  : (c0->frameBytes + c0->tailBytes));
            const sbz_scalar s[] = {
                { "chunkCount", nchunks },
                { "totalBytes", (uint32_t)dc->geom->chunkBytes },
                { "blockBytes", dc->geom->blockBytes },
                { "nfull", c0->nfull },
                { "lastBytes", c0->lastElems * elemSize },
                { "tailBytes", (uint32_t)c0->tailBytes },
                { "fused", fuse ? 1u : 0u },
                { "chunkOutBytes", outStride },
                { "frameBytes", (uint32_t)c0->frameBytes },
                { "tgOffset", 0u } };
            const sbz_bind b[] = { { "inoutBlockTable", B_GzLz4BlockRef },
                                  { "inoutBlockTableFused", B_GzLz4BlockRefFused },
                                  { "inoutStatus", B_GzLz4Status } };
            TRY(launch(dc, SBZK_BshufWalkChunks, TG_COUNT(nchunks, 32u), b, NB(b), s, NB(s)));
        }
        goto decode;
    }

    TRY(buf_size(dc, B_UnCompressedFramesData, decoded));
    TRY(buf_size(dc, B_BshufOutput, totalOut));
    TRY(buf_size(dc, B_GzLz4BlockRef, nu ? nu : 1u));
    TRY(buf_size(dc, B_GzLz4BlockRefFused, nf ? nf : 1u));
    TRY(buf_size(dc, B_GzLz4Status, nchunks));
    /* the input is already queued for upload (bshuf_common, before the walk) */
    (void)srcSize;
    TRY(buf_fill(dc, B_GzLz4Status, 0));

decode:
    if (nu > 0) {
        if (!dc->geom)
            BE_TRY(upload_staged(dc, dc->buf[B_GzLz4BlockRef].ptr, ubuf,
                                 (size_t)nu * sizeof(*ubuf)),
                   "upload LZ4 block table");
        TRY(launch(dc, SBZK_Lz4DecodeBlocks, nu, (const sbz_bind[]){
            { "inCompressedData", B_CompressedData },
            { "inBlockTable", B_GzLz4BlockRef },
            { "inoutDecoded", B_UnCompressedFramesData },
            { "inoutStatus", B_GzLz4Status },
        }, 4, (const sbz_scalar[]){ { "blockCount", nu }, { "tgOffset", 0u } }, 2));
    }
    if (nf > 0) {
        if (!dc->geom)
            BE_TRY(upload_staged(dc, dc->buf[B_GzLz4BlockRefFused].ptr, fbuf,
                                 (size_t)nf * sizeof(*fbuf)),
                   "upload LZ4 fused block table");
        TRY(launch(dc, dc->zz ? SBZK_Lz4DecodeUnshuffleZz : SBZK_Lz4DecodeUnshuffle, nf,
                   (const sbz_bind[]){
            { "inCompressedData", B_CompressedData },
            { "inBlockTable", B_GzLz4BlockRefFused },
            { "inoutStatus", B_GzLz4Status },
            { "inoutBshufOutput", B_BshufOutput },
            { "inoutBshufOutput32", B_BshufOutput },
            { "inoutBshufOutput16", B_BshufOutput },
        }, 6, (const sbz_scalar[]){ { "blockCount", nf }, { "elemSize", elemSize },
                                   { "tgOffset", 0u }, ZZ_SCALARS(dc) },
                   dc->zz ? 3 + ZZ_NSCALARS : 3));
    }

    /* The per-chunk status (nonzero = a corrupt LZ4 block, fused or unfused) stays
     * on the device; sbz_dctx_wait reads it once the queued work is done. */
    dc->pending_nchunks = nchunks;
    dc->lz4_fused_blocks = nf;
    dc->lz4_unfused_blocks = nu;
    return rc;
}

/* Host arrays for nf zstd frames. */
static int frames_reserve(sbz_dctx *dc, uint32_t nf)
{
    if (nf > dc->frames_cap) {
        sbz_OffsetAndSize *f = (sbz_OffsetAndSize *)realloc(dc->frames, nf * sizeof(*f));
        sbz_FrameInfo *fi = (sbz_FrameInfo *)realloc(dc->frame_infos, nf * sizeof(*fi));
        uint32_t *st = (uint32_t *)realloc(dc->frame_status, nf * sizeof(*st));
        if (f)
            dc->frames = f;
        if (fi)
            dc->frame_infos = fi;
        if (st)
            dc->frame_status = st;
        if (!f || !fi || !st)
            return fail(dc, SBZ_ERR_NOMEM, "host frame arrays");
        dc->frames_cap = nf;
    }
    return SBZ_OK;
}

/* The zstd stages of a call whose frames the host did not walk: FramesRefs is on the
 * device, frame_infos has the size each frame must decode to (`decoded` in all), and at
 * most zstd_blocks zstd blocks are expected (more: found on the device, decoded again
 * at the wait). */
static int run_unwalked_stages(sbz_dctx *dc, size_t srcSize, uint64_t zstd_blocks, uint64_t decoded)
{
    call_mode(dc);
    if (!dc->exact) {
        uint64_t est_cap = zstd_blocks + zstd_blocks / 4u + 16u;
        const uint64_t src_bound = (uint64_t)(srcSize / 3u) + 16u;
        uint32_t init_lit, init_seq;
        default_lit_seq(srcSize, decoded, &init_lit, &init_seq);
        if (est_cap > src_bound)
            est_cap = src_bound;
        if (est_cap < 1u)
            est_cap = 1u;
        if (est_cap > 0xFFFFFFFFu / 4u)
            est_cap = 0xFFFFFFFFu / 4u;
        dc->cur_raw_cap = dc->raw_cap > (uint32_t)est_cap ? dc->raw_cap : (uint32_t)est_cap;
        dc->cur_rle_cap = dc->rle_cap > (uint32_t)est_cap ? dc->rle_cap : (uint32_t)est_cap;
        dc->cur_cmp_cap = dc->cmp_cap > (uint32_t)est_cap ? dc->cmp_cap : (uint32_t)est_cap;
        dc->cur_all_cap = dc->all_cap > (uint32_t)est_cap ? dc->all_cap : (uint32_t)est_cap;
        dc->cur_lit_cap = dc->lit_cap > init_lit ? dc->lit_cap : init_lit;
        dc->cur_seq_cap = dc->seq_cap > init_seq ? dc->seq_cap : init_seq;
        {
            const int ov = force_overflow(dc);
            if (ov == 1) {
                dc->cur_raw_cap = dc->cur_rle_cap = dc->cur_cmp_cap = dc->cur_all_cap = 1u;
                dc->cur_lit_cap = dc->cur_seq_cap = 1u;
            } else if (ov == 2) {
                dc->cur_lit_cap = dc->cur_seq_cap = 1u;
            }
        }
    }
    TRY(stage0(dc));
    TRY(stage1(dc));
    TRY(stage2(dc));
    return SBZ_OK;
}

/* zstd: each block is one zstd frame, decoded by the stage-0/1/2 chain
 * (decompress_frames_internal), which also sizes UnCompressedFramesData.
 * Both produce the same layout (decoded bit-transposed blocks, back to back in
 * chunk order, chunk i at ci[i].inOffs) for the common unshuffle. `nframesTot` is
 * the frame count. */
static int bshuf_decode_zstd_device(sbz_dctx *dc, size_t srcSize,
                                    const sbz_frame_span *chunks, uint32_t nchunks,
                                    uint32_t elemSize, const sbz_bshuf_chunk *ci,
                                    uint64_t nframesTot, uint64_t decoded, uint64_t totalOut)
{
    const sbz_bshuf_chunk *c0 = &ci[0];
    const uint32_t nblk = c0->nfull + (c0->lastElems ? 1u : 0u);
    uint32_t *spans;
    uint32_t c, k, fi, nf;
    int rc;

    if (decoded > SBZ_MAX_CALL_OUTPUT || nframesTot > 0xFFFFFFFFull)
        return fail(dc, SBZ_ERR_LIMIT, "call output %llu bytes or %llu frames exceeds limit",
                    (unsigned long long)decoded, (unsigned long long)nframesTot);
    nf = (uint32_t)nframesTot;
    TRY(frames_reserve(dc, nf));
    fi = 0;
    for (c = 0; c < nchunks; ++c) {
        for (k = 0; k < nblk; ++k) {
            dc->frame_infos[fi].uncompSize =
                (k < c0->nfull) ? c0->blockBytes : (uint64_t)c0->lastElems * elemSize;
            dc->frame_infos[fi].noContentSize = 0;
            ++fi;
        }
    }
    dc->frame_count = nf;
    dc->src_bytes_padded = (uint32_t)((srcSize + 3u) & ~(size_t)3u);
    dc->pending_nchunks = nchunks;

    spans = (uint32_t *)malloc((size_t)nchunks * 8u);
    if (!spans)
        return fail(dc, SBZ_ERR_NOMEM, "chunk spans");
    for (c = 0; c < nchunks; ++c) {
        spans[2u * c] = (uint32_t)chunks[c].offs;
        spans[2u * c + 1u] = (uint32_t)chunks[c].size;
    }
    rc = buf_size(dc, B_ChunkSpans, nchunks);
    if (rc == SBZ_OK)
        rc = upload_staged(dc, dc->buf[B_ChunkSpans].ptr, spans, (size_t)nchunks * 8u);
    free(spans);
    if (rc != SBZ_OK)
        return be_fail(dc, rc, "upload chunk spans");

    TRY(buf_size(dc, B_BshufOutput, totalOut));
    TRY(buf_size(dc, B_FramesRefs, nf ? nf : 1u));
    TRY(buf_size(dc, B_GzLz4Status, nchunks));
    TRY(buf_fill(dc, B_GzLz4Status, 0));
    {
        const uint32_t outStride = (uint32_t)(dc->dst_stride
                                              ? dc->dst_stride
                                              : (c0->frameBytes + c0->tailBytes));
        const sbz_scalar s[] = {
            { "chunkCount", nchunks },
            { "totalBytes", (uint32_t)dc->geom->chunkBytes },
            { "blockBytes", dc->geom->blockBytes },
            { "nblk", nblk },
            { "tailBytes", (uint32_t)c0->tailBytes },
            { "chunkOutBytes", outStride },
            { "frameBytes", (uint32_t)c0->frameBytes },
            { "tgOffset", 0u } };
        const sbz_bind b[] = { { "inoutFramesRefs", B_FramesRefs },
                              { "inoutStatus", B_GzLz4Status } };
        TRY(launch(dc, SBZK_BshufWalkZstd, TG_COUNT(nchunks, 32u), b, NB(b), s, NB(s)));
    }
    if (nf == 0)
        return SBZ_OK;

    {
        const uint64_t per_frame = (c0->blockBytes + 131071ull) / 131072ull;
        return run_unwalked_stages(dc, srcSize, nf * (per_frame ? per_frame : 1u), decoded);
    }
}

static int bshuf_decode_zstd(sbz_dctx *dc, const void *src, size_t srcSize,
                             const sbz_frame_span *chunks, uint32_t nchunks, uint32_t elemSize,
                             const sbz_bshuf_chunk *ci, uint64_t nframesTot,
                             uint64_t decoded, uint64_t totalOut)
{
    sbz_frame_span *spans = NULL;
    uint32_t *expected = NULL;
    uint32_t fi = 0, i;
    int rc = SBZ_OK;

    if (dc->geom)
        return bshuf_decode_zstd_device(dc, srcSize, chunks, nchunks, elemSize, ci,
                                        nframesTot, decoded, totalOut);

    if (nframesTot > 0) {
        spans = malloc((size_t)nframesTot * sizeof(*spans));
        expected = malloc((size_t)nframesTot * sizeof(*expected));
        if (!spans || !expected) {
            rc = fail(dc, SBZ_ERR_NOMEM, "frame list");
            goto out;
        }
        for (i = 0; i < nchunks; ++i) {
            const uint8_t *c = (const uint8_t *)src + chunks[i].offs;
            const uint64_t B = ci[i].blockElems;
            const uint32_t nfull = ci[i].nfull;
            const uint64_t last2 = ci[i].lastElems;
            uint64_t pos = 12;
            uint32_t nf;
            for (nf = 0; nf < nfull + (last2 ? 1u : 0u); ++nf) {
                uint32_t cs = sbz_be32(c + pos);
                spans[fi].offs = chunks[i].offs + pos + 4;
                spans[fi].size = cs;
                expected[fi] = (uint32_t)((nf < nfull ? B : last2) * elemSize);
                ++fi;
                pos += 4u + cs;
            }
        }
        rc = decompress_frames_internal(dc, src, srcSize, spans, (uint32_t)nframesTot, expected);
        if (rc)
            goto out;
        for (fi = 0; fi < nframesTot; ++fi)
            if (dc->frame_infos[fi].uncompSize != expected[fi]) {
                rc = fail(dc, SBZ_ERR_CORRUPT,
                          "frame %u decoded %llu bytes, expected %u (block elems x e)", fi,
                          (unsigned long long)dc->frame_infos[fi].uncompSize, expected[fi]);
                goto out;
            }
    }
out:
    free(spans);
    free(expected);
    return rc;
}

/* Shared bitshuffle pipeline: walk every chunk (header, block records, raw tail),
 * run the decode stage (zstd frames or LZ4 blocks), then size the output, unshuffle
 * every decoded block and upload each chunk's raw tail. Only the decode stage
 * differs between zstd and LZ4. */
/* Per-chunk (or per-frame) status into dev_err, and the call's minimum into
 * CallStatus. Public calls always run it (into an internal DevErr if the caller
 * gave none): the wait reads CallStatus of every queued call. */
static int launch_finalize_status(sbz_dctx *dc, uint32_t count, uint32_t mode,
                                  uint32_t framesPerChunk)
{
    const uint32_t check = (mode != 0u && dc->call_checked) ? 1u : 0u;
    if ((!dc->ext_err && !dc->public_api) || count == 0)
        return SBZ_OK;
    if (dc->buf[B_GzLz4Status].bytes == 0)
        TRY(buf_size(dc, B_GzLz4Status, 1));
    if (dc->buf[B_FrameStatus].bytes == 0)
        TRY(buf_size(dc, B_FrameStatus, 1));
    if (dc->buf[B_ChunkRanges].bytes == 0)
        TRY(buf_size(dc, B_ChunkRanges, 1));
    if (dc->buf[B_Counters].bytes == 0)
        TRY(buf_size(dc, B_Counters, 1));
    if (!dc->ext_err)
        TRY(buf_size(dc, B_DevErr, count));
    TRY(buf_size(dc, B_CallStatus, 1));
    TRY(buf_fill(dc, B_CallStatus, 0));
    {
        const sbz_bind b[] = { { "inChunkStatus", B_GzLz4Status },
                               { "inFrameStatus", B_FrameStatus },
                               { "inChunkRanges", B_ChunkRanges },
                               { "inoutDevErr", B_DevErr } };
        const sbz_scalar s[] = { { "count", count },
                                 { "mode", mode },
                                 { "framesPerChunk", framesPerChunk },
                                 { "checkCounters", check },
                                 { "litCapacity", check ? dc->cur_lit_cap : 0u },
                                 { "seqCapacity", check ? dc->cur_seq_cap : 0u },
                                 { "tgOffset", 0u } };
        TRY(launch_items(dc, SBZK_FinalizeStatus, count, b, NB(b), s, NB(s)));
    }
    dc->call_finalized = 1;
    return SBZ_OK;
}

/* A call that decodes into buffer b on behalf of bounce_dst: the buffer starts as a
 * copy of the caller's bytes, because a chunk that is not decoded (corrupt, or a
 * replay that fails) must leave dev_dst as it was. */
static int bounce_in(sbz_dctx *dc, int b, uint64_t bytes)
{
    TRY(buf_size(dc, b, bytes));
    BE_TRY(dc->be->ops->copy(dc->be, dc->buf[b].ptr, dc->bounce_dst, (size_t)bytes),
           "copy from dev_dst");
    return SBZ_OK;
}

static int bshuf_common(sbz_dctx *dc, const void *src, size_t srcSize,
                        const sbz_frame_span *chunks, uint32_t nchunks, uint32_t elemSize,
                        int lz4)
{
    sbz_bshuf_chunk *ci = NULL;
    sbz_lz4_collect lz4_col = { NULL, NULL, 0, 0, 0, 0 };
    uint64_t totalOut = 0, reqOut = 0, decoded = 0, nblocksTot = 0;
    uint32_t i;
    int rc = SBZ_OK;
    int zfused = 0; /* some zstd frames of this call are unshuffled by ExecuteSequences */
    if (!dc || (!src && !dc->geom) || !chunks || nchunks == 0)
        return SBZ_ERR_ARGS;
    if (elemSize == 0 || elemSize > 8)
        return fail(dc, SBZ_ERR_ARGS, "elemSize %u not in 1..8", elemSize);
    TRY(check_idle(dc));
    dc->err[0] = 0;
    dc->stage_done = -1;
    if (dc->dst_stride > 0xFFFFFFFFull) /* i * stride must not wrap */
        return fail(dc, SBZ_ERR_LIMIT, "dst_stride %llu > 4 GiB",
                    (unsigned long long)dc->dst_stride);

    if (lz4 && !dc->geom && !dc->ext_cd) {
        /* Queue the input upload first: it needs only srcSize, so the copy runs
         * while the host walks the chunks and builds the block tables below
         * (about 1 ms for a 16-frame CeO2 call), instead of after them.
         * CompressedData is a padded buffer: its size is rounded up to a
         * multiple of 4 and src is uploaded up to srcSize. If the walk then
         * fails, the upload was wasted but harmless. */
        if (srcSize + 3u > 0xFFFFFFFFull)
            return fail(dc, SBZ_ERR_LIMIT, "input %zu bytes > 4 GiB", srcSize);
        TRY(buf_size(dc, B_CompressedData, (uint32_t)((srcSize + 3u) & ~(size_t)3u) / 4u));
        BE_TRY(dc->be->ops->upload(dc->be, dc->buf[B_CompressedData].ptr, src, srcSize),
               "upload LZ4 input");
    }

    ci = malloc((size_t)nchunks * sizeof(*ci));
    if (!ci)
        return fail(dc, SBZ_ERR_NOMEM, "chunk list");

    /* pass 1: walk every chunk, count blocks, accumulate buffer offsets */
    for (i = 0; i < nchunks; ++i) {
        uint64_t nb, cbytes;
        if (chunks[i].offs > srcSize || chunks[i].size > srcSize - chunks[i].offs) {
            rc = fail(dc, SBZ_ERR_ARGS, "chunk %u outside input of %zu bytes", i, srcSize);
            goto out;
        }
        const uint64_t chunkOut = dc->dst_stride ? (uint64_t)i * dc->dst_stride : totalOut;
        if (dc->geom)
            rc = bshuf_geom_chunk(dc, dc->geom, &ci[i]);
        else
            rc = bshuf_walk_chunk(dc, (const uint8_t *)src + chunks[i].offs, chunks[i].size,
                                  chunks[i].offs, elemSize, &ci[i],
                                  lz4 ? &lz4_col : NULL, i, decoded, chunkOut, nchunks);
        if (rc)
            goto out;
        cbytes = ci[i].frameBytes + ci[i].tailBytes;
        if (dc->zz && (cbytes != dc->zz->geom.chunkBytes ||
                       ci[i].blockBytes != dc->zz->geom.blockBytes)) {
            /* a replay on the host: the centres are those of the geometry's blocks */
            rc = fail(dc, SBZ_ERR_CORRUPT, "chunk %u has %llu bytes in blocks of %llu, not as geom "
                      "says", i, (unsigned long long)cbytes, (unsigned long long)ci[i].blockBytes);
            goto out;
        }
        if (dc->dst_stride != 0 && dc->dst_stride < cbytes) {
            rc = fail(dc, SBZ_ERR_ARGS, "dst_stride %llu < chunk %u bytes %llu",
                      (unsigned long long)dc->dst_stride, i, (unsigned long long)cbytes);
            goto out;
        }
        ci[i].inOffs = decoded;
        ci[i].outOffs = dc->dst_stride ? (uint64_t)i * dc->dst_stride : totalOut;
        nb = (uint64_t)ci[i].nfull + (ci[i].lastElems ? 1u : 0u);
        nblocksTot += nb;
        decoded += ci[i].frameBytes;
        totalOut += cbytes;
        reqOut = dc->dst_stride ? (ci[i].outOffs + cbytes) : totalOut;
        if (reqOut > 0xFFFFFFFFull) {
            rc = fail(dc, SBZ_ERR_LIMIT, "total output %llu bytes > 4 GiB",
                      (unsigned long long)reqOut);
            goto out;
        }
    }
    if (dc->public_api && reqOut > dc->ext_dst_bytes) {
        rc = fail(dc, SBZ_ERR_ARGS, "dst_capacity %zu < required %llu",
                  dc->ext_dst_bytes, (unsigned long long)reqOut);
        goto out;
    }
    if (dc->bounce_dst && (rc = bounce_in(dc, B_BshufOutput, reqOut)) != SBZ_OK)
        goto out;

    /* staged uploads of this call: the LZ4 block tables (both together hold each
     * block once, 20 bytes) and the unshuffle tables (8 bytes per block), plus
     * UnCompressedFramesRefs (8 bytes per block) + FseProbsDefault + alignment */
    stage_reserve(dc, (size_t)nblocksTot * (20u + 8u + 8u + 16u) + (size_t)nchunks * 8u + 512u + 64u * 16u);
    if (!lz4 && !dc->geom && (dc->ext_err || dc->public_api)) { /* FinalizeStatus mode 3 */
        uint32_t *ranges = (uint32_t *)malloc((size_t)nchunks * 8u);
        uint32_t fstart = 0;
        if (!ranges) {
            rc = fail(dc, SBZ_ERR_NOMEM, "chunk ranges");
            goto out;
        }
        for (i = 0; i < nchunks; ++i) {
            uint32_t nb = ci[i].nfull + (ci[i].lastElems ? 1u : 0u);
            ranges[2u * i] = fstart;
            ranges[2u * i + 1u] = nb;
            fstart += nb;
        }
        rc = buf_size(dc, B_ChunkRanges, nchunks);
        if (rc == SBZ_OK)
            rc = upload_staged(dc, dc->buf[B_ChunkRanges].ptr, ranges, (size_t)nchunks * 8u);
        free(ranges);
        if (rc != SBZ_OK) {
            rc = be_fail(dc, rc, "upload chunk ranges");
            goto out;
        }
    }
    if (!lz4) {
        /* frames unshuffled inside ExecuteSequences need BshufOutput sized and the
         * per-frame table on the device before the decode is queued. */
        rc = buf_size(dc, B_BshufOutput, reqOut);
        if (rc == SBZ_OK)
            rc = zstd_fused_table(dc, ci, nchunks, elemSize, nblocksTot, &zfused);
        if (rc)
            goto out;
    }
    if (lz4)
        rc = bshuf_decode_lz4(dc, src, srcSize, chunks, nchunks, elemSize, ci, decoded,
                              reqOut, &lz4_col);
    else
        rc = bshuf_decode_zstd(dc, src, srcSize, chunks, nchunks, elemSize, ci, nblocksTot,
                              decoded, reqOut);
    dc->unsh_elem = 0; /* only this call's ExecuteSequences launch unshuffles */
    if (rc)
        goto out;

    /* size the output (the fused LZ4 kernel already wrote its full blocks here),
     * collect every chunk's unfused blocks into per-(kernel, blockElems) buckets and
     * launch one unshuffle per bucket, then upload the raw tails */
    rc = buf_size(dc, B_BshufOutput, reqOut); /* not TRY: clean up at `out` */
    if (rc)
        goto out;
    {
        const sbz_devptr dst_base = dc->ext_dst ? dc->ext_dst : dc->buf[B_BshufOutput].ptr;
        sbz_unsh_set set = { NULL, 0, 0, 0 };
        for (i = 0; i < nchunks; ++i) {
            const uint32_t fused = lz4 ? (uint32_t)bshuf_chunk_full_fused(dc, elemSize, ci[i].blockElems)
                                       : (uint32_t)(zfused && zstd_block_fused(dc, elemSize, ci[i].blockElems));
            const uint32_t lastFused = !lz4 && zfused && zstd_block_fused(dc, elemSize, ci[i].lastElems);
            rc = bshuf_unshuffle_collect(dc, &set, ci[i].blockElems, ci[i].nfull,
                                         ci[i].lastElems, elemSize, (uint32_t)ci[i].inOffs,
                                         (uint32_t)ci[i].outOffs, fused, lastFused);
            if (rc) {
                bshuf_set_free(&set);
                goto out;
            }
            if (ci[i].tailBytes > 0 && !dc->geom) { /* geom: the walk kernel copies it */
                rc = dc->be->ops->upload(dc->be, dst_base + ci[i].outOffs + ci[i].frameBytes,
                                         (const uint8_t *)src + ci[i].tailOff,
                                         (size_t)ci[i].tailBytes);
                if (rc != SBZ_OK) {
                    rc = be_fail(dc, rc, "BshufOutput tail");
                    bshuf_set_free(&set);
                    goto out;
                }
            }
        }
        rc = bshuf_unshuffle_launch(dc, &set, B_UnCompressedFramesData);
        bshuf_set_free(&set);
        if (rc)
            goto out;
        if (dc->zz && (rc = zigzag_tails(dc, dc->geom != NULL)) != SBZ_OK)
            goto out;
    }
    for (i = 0; dc->bounce_dst && i < nchunks; ++i) { /* chunk by chunk: not the stride gaps */
        rc = dc->be->ops->copy(dc->be, dc->bounce_dst + ci[i].outOffs,
                               dc->buf[B_BshufOutput].ptr + ci[i].outOffs,
                               (size_t)(ci[i].frameBytes + ci[i].tailBytes));
        if (rc != SBZ_OK) {
            rc = be_fail(dc, rc, "copy to dev_dst");
            goto out;
        }
    }
    if (dc->ext_err || dc->public_api) {
        const uint32_t mode = lz4 ? 0u : (dc->geom ? 2u : 3u);
        const uint32_t fpc = (!lz4 && dc->geom) ? (ci[0].nfull + (ci[0].lastElems ? 1u : 0u)) : 0u;
        rc = launch_finalize_status(dc, nchunks, mode, fpc);
        if (rc)
            goto out;
    }
    if (dc->public_api || lz4 || dc->pending_zstd || (dc->geom && !lz4)) {
        /* queued only: wait syncs and checks the per-chunk status (LZ4)
         * or the counters, chunk status and frame status (zstd, not exact) */
        dc->pending = 1;
    } else {
        rc = dc->be->ops->sync(dc->be);
        if (rc != SBZ_OK) {
            rc = be_fail(dc, rc, "bshuf unshuffle");
            goto out;
        }
    }
    dc->stage_done = 2;

out:
    dc->unsh_elem = 0;
    if (rc != SBZ_OK) { /* nothing queued is waited for after a failure */
        dc->pending = 0;
        dc->pending_zstd = 0;
    }
    lz4_collect_free(&lz4_col);
    free(ci);
    return rc;
}

static int sbz_dctx_bshuf_decompress_async_impl(sbz_dctx *dc, const void *src, size_t srcSize,
                                                const sbz_frame_span *chunks, uint32_t nchunks,
                                                uint32_t elemSize)
{
    if (!dc)
        return SBZ_ERR_ARGS;
    TRY(check_idle(dc));
    dc->be->ops->set_stream(dc->be, NULL, 1);
    dc->rp_kind = CALL_BSHUF_ZSTD;
    dc->rp_src = src;
    dc->rp_size = srcSize;
    dc->rp_spans = chunks;
    dc->rp_n = nchunks;
    dc->rp_elem = elemSize;
    return bshuf_common(dc, src, srcSize, chunks, nchunks, elemSize, 0);
}

static int sbz_dctx_bshuf_decompress_impl(sbz_dctx *dc, const void *src, size_t srcSize,
                                          const sbz_frame_span *chunks, uint32_t nchunks, uint32_t elemSize)
{
    TRY(sbz_dctx_bshuf_decompress_async(dc, src, srcSize, chunks, nchunks, elemSize));
    return finish(dc);
}

static int sbz_dctx_bslz4_decompress_async_impl(sbz_dctx *dc, const void *src, size_t srcSize,
                                                const sbz_frame_span *chunks, uint32_t nchunks,
                                                uint32_t elemSize)
{
    if (!dc)
        return SBZ_ERR_ARGS;
    dc->be->ops->set_stream(dc->be, NULL, 1);
    dc->rp_kind = CALL_BSHUF_LZ4; /* a corrupt block fails at the wait, no replay */
    return bshuf_common(dc, src, srcSize, chunks, nchunks, elemSize, 1);
}

static int replay_device(sbz_dctx *dc);

/* The slow path: redo the last call with the counters read back after each stage
 * (exact sizes and checks). After a capacity overflow it decodes and grows the
 * capacities; on corrupt input it returns the precise error. */
static int replay_exact(sbz_dctx *dc)
{
    int rc;
    dc->pending = 0;
    dc->pending_zstd = 0;
    dc->force_exact = 1;
    ++dc->n_replay;
    switch (dc->rp_kind) {
    case CALL_ZSTD:
        rc = sbz_dctx_decompress(dc, dc->rp_src, dc->rp_size);
        break;
    case CALL_ZSTD_SPANS:
        rc = sbz_dctx_decompress_frames(dc, dc->rp_src, dc->rp_size, dc->rp_spans, dc->rp_n);
        break;
    case CALL_BSHUF_ZSTD:
        rc = sbz_dctx_bshuf_decompress(dc, dc->rp_src, dc->rp_size, dc->rp_spans, dc->rp_n,
                                      dc->rp_elem);
        break;
    default:
        rc = fail(dc, SBZ_ERR_ARGS, "no call to replay");
    }
    dc->force_exact = 0;
    return rc;
}

/* A non-exact zstd call is done: read the counters and the frame status once.
 * Block counts that differ from the host walk, a nonzero frame status, or more
 * literal bytes or sequences than the buffers held: replay exactly. */
static int wait_zstd(sbz_dctx *dc)
{
    const uint32_t nf = dc->frame_count;
    uint32_t *chunk_status = NULL;
    uint32_t f, c;
    int rc, bad = 0;

    dc->pending_zstd = 0;
    if (dc->rp_kind == CALL_BSHUF_ZSTD_DEV) {
        chunk_status = (uint32_t *)malloc((size_t)dc->pending_nchunks * sizeof(*chunk_status));
        if (!chunk_status)
            return fail(dc, SBZ_ERR_NOMEM, "chunk status");
        rc = dc->be->ops->download(dc->be, chunk_status, dc->buf[B_GzLz4Status].ptr,
                                   (size_t)dc->pending_nchunks * sizeof(*chunk_status));
    } else {
        rc = SBZ_OK;
    }
    if (rc == SBZ_OK)
        rc = dc->be->ops->download(dc->be, &dc->counters, dc->buf[B_Counters].ptr,
                                   sizeof(sbz_counters));
    if (rc == SBZ_OK)
        rc = dc->be->ops->download(dc->be, dc->frame_status, dc->buf[B_FrameStatus].ptr,
                                   (size_t)nf * 4u);
    if (rc == SBZ_OK)
        rc = dc->be->ops->sync(dc->be);
    if (rc != SBZ_OK) {
        free(chunk_status);
        return be_fail(dc, rc, "readback Counters");
    }
    if (dc->rp_kind == CALL_BSHUF_ZSTD_DEV) {
        const uint32_t all = dc->counters.Blocks_RAW + dc->counters.Blocks_RLE +
                             dc->counters.Blocks_CMP;
        int overflow = 0, walk_bad = 0;
        for (c = 0; c < dc->pending_nchunks; ++c) {
            if (chunk_status[c] == 2u)
                walk_bad = 1;
            else if (chunk_status[c] != 0u)
                bad = 1;
        }
        if ((dc->counters.Frames_RequestTooLarge & 2u) != 0 ||
            dc->counters.Blocks_RAW > dc->cur_raw_cap ||
            dc->counters.Blocks_RLE > dc->cur_rle_cap ||
            dc->counters.Blocks_CMP > dc->cur_cmp_cap ||
            all > dc->cur_all_cap ||
            dc->counters.HUF_Streams_DecodedBytes > dc->cur_lit_cap ||
            dc->counters.Seq_Streams_DecodedItems > dc->cur_seq_cap)
            overflow = 1;
        free(chunk_status);
        if (overflow || walk_bad)
            return replay_device(dc);
        if (bad)
            return fail(dc, SBZ_ERR_CORRUPT, "chunk corrupt");
        TRY(check_corrupt_block(dc));
        for (f = 0; f < nf; ++f)
            if (dc->frame_status[f] != 0)
                return replay_device(dc);
    } else {
        free(chunk_status);
        if (dc->counters.Blocks_RAW != dc->host_count.rawBlockCount ||
            dc->counters.Blocks_RLE != dc->host_count.rleBlockCount ||
            dc->counters.Blocks_CMP != dc->host_count.cmpBlockCount)
            bad = 1;
        if (dc->counters.HUF_Streams_DecodedBytes > dc->cur_lit_cap ||
            dc->counters.Seq_Streams_DecodedItems > dc->cur_seq_cap)
            bad = 1;
        if (bad)
            return replay_exact(dc);
        TRY(check_corrupt_block(dc));
        for (f = 0; f < nf; ++f)
            if (dc->frame_status[f] != 0)
                return replay_exact(dc);
    }
    { /* every kind learns its capacities from the counters (none runs exactly by default) */
        const sbz_counters *cn = &dc->counters;
        dc->lit_cap = learn_cap(dc->lit_cap, cn->HUF_Streams_DecodedBytes, dc->cur_lit_cap,
                                DS_MIN_COUNT_UNCOMPRESSED_LIT_BYTES);
        dc->seq_cap = learn_cap(dc->seq_cap, cn->Seq_Streams_DecodedItems, dc->cur_seq_cap,
                                DS_MIN_COUNT_UNCOMPRESSED_SEQ_ELEMS);
        dc->raw_cap = learn_cap(dc->raw_cap, cn->Blocks_RAW, dc->cur_raw_cap, 1u);
        dc->rle_cap = learn_cap(dc->rle_cap, cn->Blocks_RLE, dc->cur_rle_cap, 1u);
        dc->cmp_cap = learn_cap(dc->cmp_cap, cn->Blocks_CMP, dc->cur_cmp_cap, 1u);
        dc->all_cap = learn_cap(dc->all_cap, cn->Blocks_RAW + cn->Blocks_RLE + cn->Blocks_CMP,
                                dc->cur_all_cap, 1u);
    }
    return SBZ_OK;
}

static int sbz_dctx_wait_impl(sbz_dctx *dc)
{
    uint32_t *status;
    uint32_t i, n;
    int rc;

    if (!dc)
        return SBZ_ERR_ARGS;
    dc->be->ops->set_stream(dc->be, NULL, 1);
    BE_TRY(dc->be->ops->sync_done(dc->be), "wait");
    BE_TRY(dc->be->ops->sync(dc->be), "wait");
    if (!dc->pending)
        return SBZ_OK;
    dc->pending = 0;
    if (dc->pending_zstd)
        return wait_zstd(dc);
    n = dc->pending_nchunks;
    if (n == 0)
        return SBZ_OK;
    status = (uint32_t *)malloc((size_t)n * sizeof(*status));
    if (!status)
        return fail(dc, SBZ_ERR_NOMEM, "LZ4 status");
    rc = dc->be->ops->download(dc->be, status, dc->buf[B_GzLz4Status].ptr,
                               (size_t)n * sizeof(*status));
    if (rc == SBZ_OK)
        rc = dc->be->ops->sync(dc->be);
    if (rc != SBZ_OK) {
        free(status);
        return be_fail(dc, rc, "read LZ4 status");
    }
    for (i = 0; i < n; ++i)
        if (status[i]) {
            free(status);
            if (dc->rp_kind == CALL_BSHUF_LZ4_DEV || dc->rp_kind == CALL_BSHUF_ZSTD_DEV)
                return replay_device(dc);
            return fail(dc, SBZ_ERR_CORRUPT, "chunk %u has a corrupt LZ4 block", i);
        }
    free(status);
    return SBZ_OK;
}

static int sbz_dctx_bshuf_decompress_device_impl(sbz_dctx *dc, uint64_t dev_src, size_t srcSize,
                                                 const sbz_frame_span *chunks, uint32_t nchunks,
                                                 const sbz_bshuf_geom *geom)
{
    int rc;
    if (!dc || !dev_src || !geom || !chunks)
        return SBZ_ERR_ARGS;
    TRY(check_idle(dc));
    dc->be->ops->set_stream(dc->be, NULL, 1);
    if (srcSize == 0 || srcSize + 3u > 0xFFFFFFFFull)
        return fail(dc, SBZ_ERR_LIMIT, "input %zu bytes", srcSize);
    dc->rp_kind = CALL_BSHUF_ZSTD_DEV;
    dc->rp_dev = (sbz_devptr)dev_src;
    dc->rp_size = srcSize;
    dc->rp_spans = chunks;
    dc->rp_n = nchunks;
    dc->rp_geom = *geom;
    dc->geom = &dc->rp_geom;
    dc->ext_cd = (sbz_devptr)dev_src;
    dc->ext_cd_bytes = srcSize;
    rc = bshuf_common(dc, NULL, srcSize, chunks, nchunks, geom->elemSize, 0);
    dc->geom = NULL; /* everything is queued: the bindings are taken */
    dc->ext_cd = 0;
    dc->ext_cd_bytes = 0;
    return rc;
}

static int sbz_dctx_bslz4_decompress_device_impl(sbz_dctx *dc, uint64_t dev_src, size_t srcSize,
                                                 const sbz_frame_span *chunks, uint32_t nchunks,
                                                 const sbz_bshuf_geom *geom)
{
    int rc;
    if (!dc || !dev_src || !geom || !chunks)
        return SBZ_ERR_ARGS;
    TRY(check_idle(dc));
    dc->be->ops->set_stream(dc->be, NULL, 1);
    if (srcSize == 0 || srcSize + 3u > 0xFFFFFFFFull)
        return fail(dc, SBZ_ERR_LIMIT, "input %zu bytes", srcSize);
    dc->rp_kind = CALL_BSHUF_LZ4_DEV;
    dc->rp_dev = (sbz_devptr)dev_src;
    dc->rp_size = srcSize;
    dc->rp_spans = chunks;
    dc->rp_n = nchunks;
    dc->rp_geom = *geom;
    dc->geom = &dc->rp_geom;
    dc->ext_cd = (sbz_devptr)dev_src;
    dc->ext_cd_bytes = srcSize & ~(size_t)3u; /* whole words; reads stay inside */
    rc = bshuf_common(dc, NULL, srcSize, chunks, nchunks, geom->elemSize, 1);
    dc->geom = NULL; /* everything is queued: the bindings are taken */
    dc->ext_cd = 0;
    dc->ext_cd_bytes = 0;
    return rc;
}

/* The slow path of a device-input call: copy the input back to the host and
 * redo the call there, exactly (the host walk gives the precise error). */
static int replay_device(sbz_dctx *dc)
{
    uint8_t *host;
    int rc;
    ++dc->n_replay;
    host = (uint8_t *)malloc(dc->rp_size);
    if (!host)
        return fail(dc, SBZ_ERR_NOMEM, "host copy for the replay");
    rc = dc->be->ops->download(dc->be, host, dc->rp_dev, dc->rp_size);
    if (rc == SBZ_OK)
        rc = dc->be->ops->sync(dc->be);
    if (rc != SBZ_OK) {
        free(host);
        return be_fail(dc, rc, "copy the input back for the replay");
    }
    if (dc->rp_kind == CALL_BSHUF_ZSTD_DEV) {
        dc->force_exact = 1;
        rc = sbz_dctx_bshuf_decompress(dc, host, dc->rp_size, dc->rp_spans, dc->rp_n,
                                       dc->rp_geom.elemSize);
        dc->force_exact = 0;
    } else {
        rc = sbz_dctx_bslz4_decompress(dc, host, dc->rp_size, dc->rp_spans, dc->rp_n,
                                      dc->rp_geom.elemSize);
    }
    free(host);
    return rc;
}

static int sbz_dctx_bslz4_decompress_impl(sbz_dctx *dc, const void *src, size_t srcSize,
                                          const sbz_frame_span *chunks, uint32_t nchunks, uint32_t elemSize)
{
    int rc = sbz_dctx_bslz4_decompress_async(dc, src, srcSize, chunks, nchunks, elemSize);
    if (rc != SBZ_OK)
        return rc;
    return sbz_dctx_wait(dc);
}

int sbz_dctx_counters(const sbz_dctx *dc, sbz_counters *out)
{
    if (!dc || !out || dc->stage_done < 0)
        return SBZ_ERR_ARGS;
    *out = dc->counters;
    return SBZ_OK;
}

int sbz_dctx_zstd_stats(const sbz_dctx *dc, uint32_t *exact_calls, uint32_t *replays,
                       uint32_t *lit_cap, uint32_t *seq_cap)
{
    if (!dc)
        return SBZ_ERR_ARGS;
    if (exact_calls)
        *exact_calls = dc->n_exact;
    if (replays)
        *replays = dc->n_replay;
    if (lit_cap)
        *lit_cap = dc->lit_cap;
    if (seq_cap)
        *seq_cap = dc->seq_cap;
    return SBZ_OK;
}

int sbz_dctx_lz4_blocks(const sbz_dctx *dc, uint32_t *fused, uint32_t *unfused)
{
    if (!dc)
        return SBZ_ERR_ARGS;
    if (fused)
        *fused = dc->lz4_fused_blocks;
    if (unfused)
        *unfused = dc->lz4_unfused_blocks;
    return SBZ_OK;
}

int sbz_dctx_zstd_fused_frames(const sbz_dctx *dc, uint32_t *frames)
{
    if (!dc)
        return SBZ_ERR_ARGS;
    if (frames)
        *frames = dc->zstd_fused_frames;
    return SBZ_OK;
}

static int sbz_dctx_read_buffer_impl(sbz_dctx *dc, const char *name, void *dst, size_t *bytes_inout)
{
    int b;
    size_t n;
    if (!dc || !name || !bytes_inout)
        return SBZ_ERR_ARGS;
    b = buf_by_name(name);
    if (b < 0)
        return fail(dc, SBZ_ERR_ARGS, "no buffer named %s", name);
    n = dc->buf[b].bytes;
    if (!dst) {
        *bytes_inout = n;
        return SBZ_OK;
    }
    if (*bytes_inout < n)
        n = *bytes_inout;
    dc->be->ops->set_stream(dc->be, NULL, 1);
    BE_TRY(dc->be->ops->download(dc->be, dst, dc->buf[b].ptr, n), name);
    BE_TRY(dc->be->ops->sync(dc->be), name);
    *bytes_inout = n;
    return SBZ_OK;
}

/* ---- public C API (include/slabitz.h) ---- */

struct sbz_ctx {
    sbz_dctx *dc;
    sbz_ectx *ec;
    int pending_encode;
    /* sbz_ctx_error reads the message of the last call: err when own_err (a wait
     * where the encode and the decode both failed), else the encoder's when
     * last_was_encode, else the decoder's */
    int last_was_encode;
    int own_err;
    char err[700];
};

const char *sbz_version(void)
{
    return SBZ_VERSION_STRING;
}

sbz_ctx *sbz_ctx_create(int device, const char *kernel_dir, char *err, size_t errlen)
{
    sbz_ctx *ctx = (sbz_ctx *)calloc(1, sizeof(*ctx));
    if (!ctx) {
        if (err && errlen)
            snprintf(err, errlen, "out of host memory");
        return NULL;
    }
    ctx->dc = sbz_dctx_create_cuda(device, kernel_dir, err, errlen);
    if (!ctx->dc) {
        free(ctx);
        return NULL;
    }
    /* the encoder shares the backend; its buffers are allocated by the first
     * encode, but it is created (and reads its environment switches) here */
    ctx->ec = sbz_ectx_create(ctx->dc->be, 0);
    if (!ctx->ec) {
        sbz_dctx_destroy(ctx->dc);
        free(ctx);
        if (err && errlen)
            snprintf(err, errlen, "out of host memory");
        return NULL;
    }
    return ctx;
}

void sbz_ctx_destroy(sbz_ctx *ctx)
{
    if (!ctx)
        return;
    /* Encode and decode calls form one chain on the shared backend (each call
     * waits for the previous call's done event): waiting for the last done event
     * waits for both, before either context frees memory a call may still use. */
    if (sbz_be_enter(ctx->dc->be) == SBZ_OK) {
        (void)ctx->dc->be->ops->sync_done(ctx->dc->be);
        sbz_be_leave(ctx->dc->be);
    }
    sbz_ectx_destroy(ctx->ec);
    sbz_dctx_destroy(ctx->dc);
    free(ctx);
}

const char *sbz_ctx_error(const sbz_ctx *ctx)
{
    if (!ctx)
        return "null context";
    if (ctx->own_err)
        return ctx->err;
    return (ctx->last_was_encode && ctx->ec) ? sbz_ectx_error(ctx->ec) : sbz_dctx_error(ctx->dc);
}

int sbz_ctx_device(const sbz_ctx *ctx)
{
    if (!ctx || !ctx->dc || !ctx->dc->be->ops->device)
        return SBZ_ERR_ARGS;
    return ctx->dc->be->ops->device(ctx->dc->be);
}

uint64_t sbz_ctx_alloc_count(const sbz_ctx *ctx)
{
    if (!ctx || !ctx->dc || !ctx->dc->be || !ctx->dc->be->ops->alloc_count)
        return 0;
    return ctx->dc->be->ops->alloc_count(ctx->dc->be);
}

int sbz_bshuf_output_bytes(const void *host_src, const sbz_chunk *chunks, uint32_t n,
                           uint64_t *bytes)
{
    uint64_t total = 0;
    uint32_t i;
    if (!host_src || !chunks || n == 0 || !bytes)
        return SBZ_ERR_ARGS;
    for (i = 0; i < n; ++i) {
        const uint8_t *p;
        uint64_t cbytes;
        if (chunks[i].size < 12u)
            return SBZ_ERR_CORRUPT;
        p = (const uint8_t *)host_src + chunks[i].offs;
        cbytes = sbz_be64(p);
        if (cbytes > 0xFFFFFFFFull) /* no call can decode it (bshuf_walk_chunk) */
            return SBZ_ERR_LIMIT;
        total += cbytes; /* n < 2^32 chunks of < 2^32 bytes: no wrap */
    }
    *bytes = total;
    return SBZ_OK;
}

int sbz_zstd_frame_sizes(const void *host_src, size_t src_size, const sbz_chunk *frames,
                         uint32_t n, uint64_t *out_sizes, uint32_t *out_count,
                         uint64_t *total_bytes)
{
    uint32_t nf, i;
    uint64_t tot = 0;
    if (!host_src || src_size == 0)
        return SBZ_ERR_ARGS;
    if (zstd_input_too_large(src_size))
        return SBZ_ERR_LIMIT;
    if (frames) {
        if (n == 0)
            return SBZ_ERR_ARGS;
        for (i = 0; i < n; ++i) {
            const uint8_t *p;
            sbz_CountFramesAndBlocksInfo ci;
            sbz_OffsetAndSize fref;
            sbz_FrameInfo fi;
            sbz_walk_error we;
            int rc;
            if (frames[i].size == 0 || frames[i].offs > src_size ||
                frames[i].size > src_size - frames[i].offs)
                return SBZ_ERR_ARGS;
            p = (const uint8_t *)host_src + frames[i].offs;
            memset(&ci, 0, sizeof(ci));
            memset(&we, 0, sizeof(we));
            rc = sbz_CountFramesAndBlocks(&ci, p, (uint32_t)frames[i].size,
                                          (uint32_t)frames[i].size, &we);
            if (rc != SBZ_OK)
                return rc;
            if (ci.frameCount != 1u)
                return SBZ_ERR_CORRUPT;
            rc = sbz_CollectFrames(&fref, &fi, 1u, p, (uint32_t)frames[i].size,
                                   (uint32_t)frames[i].size, &we);
            if (rc != SBZ_OK)
                return rc;
            if (fi.noContentSize)
                return SBZ_ERR_UNSUPPORTED;
            if (out_sizes)
                out_sizes[i] = fi.uncompSize;
            tot += fi.uncompSize;
        }
        if (out_count)
            *out_count = n;
        if (total_bytes)
            *total_bytes = tot;
        return SBZ_OK;
    } else {
        sbz_CountFramesAndBlocksInfo ci;
        sbz_OffsetAndSize *frefs;
        sbz_FrameInfo *fis;
        sbz_walk_error we;
        int rc;
        memset(&ci, 0, sizeof(ci));
        memset(&we, 0, sizeof(we));
        rc = sbz_CountFramesAndBlocks(&ci, host_src, (uint32_t)src_size, (uint32_t)src_size, &we);
        if (rc != SBZ_OK)
            return rc;
        nf = ci.frameCount;
        if (nf == 0)
            return SBZ_ERR_CORRUPT;
        if (out_sizes && n < nf)
            return SBZ_ERR_ARGS;
        frefs = (sbz_OffsetAndSize *)malloc((size_t)nf * sizeof(*frefs));
        fis = (sbz_FrameInfo *)malloc((size_t)nf * sizeof(*fis));
        if (!frefs || !fis) {
            free(frefs);
            free(fis);
            return SBZ_ERR_NOMEM;
        }
        rc = sbz_CollectFrames(frefs, fis, nf, host_src, (uint32_t)src_size, (uint32_t)src_size, &we);
        if (rc == SBZ_OK) {
            for (i = 0; i < nf; ++i) {
                if (fis[i].noContentSize) {
                    rc = SBZ_ERR_UNSUPPORTED;
                    break;
                }
                if (out_sizes)
                    out_sizes[i] = fis[i].uncompSize;
                tot += fis[i].uncompSize;
            }
        }
        free(frefs);
        free(fis);
        if (rc != SBZ_OK)
            return rc;
        if (out_count)
            *out_count = nf;
        if (total_bytes)
            *total_bytes = tot;
        return SBZ_OK;
    }
}

static size_t spans_max_end(const sbz_chunk *chunks, uint32_t n)
{
    uint64_t mx = 0;
    uint32_t i;
    for (i = 0; i < n; ++i) {
        uint64_t end = chunks[i].offs + chunks[i].size;
        if (end < chunks[i].offs)
            return 0;
        if (end > mx)
            mx = end;
    }
    return (size_t)mx;
}

static void clear_public_state(sbz_dctx *dc)
{
    dc->public_api = 0;
    dc->geom = NULL;
    dc->ext_cd = 0;
    dc->ext_cd_bytes = 0;
    dc->ext_dst = 0;
    dc->ext_dst_bytes = 0;
    dc->ext_dst_is_zstd = 0;
    dc->bounce_dst = 0;
    dc->dst_stride = 0;
    dc->ext_err = 0;
    dc->ext_err_count = 0;
    dc->zz = NULL;
}

/* ---- public calls, one record each ----
 *
 * A public call queues its work behind the previous call of the context (done
 * event), then FinalizeStatus writes dev_err and the call's minimum status, and
 * two copies bring the call's Counters and status into its page-locked snapshot.
 * Nothing is read back during the call. sbz_ctx_wait waits for the last call
 * and checks every record in order: a zstd call whose counts exceeded the
 * capacities it ran with is decoded again (capacities grown from its counters),
 * and a chunk the device walk could not take is decoded through the host walk. */

static sbz_call_snap *snap_of(sbz_dctx *dc, uint32_t k)
{
    return &dc->snap_blk[k / SBZ_SNAP_BLOCK][k % SBZ_SNAP_BLOCK];
}

/* Room for one more record and its snapshot. Never waits for the GPU. */
static int recs_reserve(sbz_dctx *dc)
{
    const uint32_t nblk = dc->rec_cap / SBZ_SNAP_BLOCK;
    sbz_call_rec *r;
    sbz_call_snap **blk, *sn = NULL;
    if (dc->nrec < dc->rec_cap)
        return SBZ_OK;
    r = (sbz_call_rec *)realloc(dc->recs, (size_t)(dc->rec_cap + SBZ_SNAP_BLOCK) * sizeof(*r));
    if (!r)
        return fail(dc, SBZ_ERR_NOMEM, "call records");
    dc->recs = r;
    blk = (sbz_call_snap **)realloc(dc->snap_blk, (size_t)(nblk + 1u) * sizeof(*blk));
    if (!blk)
        return fail(dc, SBZ_ERR_NOMEM, "call snapshots");
    dc->snap_blk = blk;
    if (dc->be->ops->host_alloc(dc->be, SBZ_SNAP_BLOCK * sizeof(*sn), (void **)&sn) != SBZ_OK || !sn)
        return fail(dc, SBZ_ERR_NOMEM, "page-locked call snapshots");
    blk[nblk] = sn;
    dc->rec_cap += SBZ_SNAP_BLOCK;
    return SBZ_OK;
}

static void rec_free(sbz_call_rec *r)
{
    free(r->spans);
    free(r->blocks);
    r->spans = NULL;
    r->blocks = NULL;
}

/* Bitshuffle chunks with no compression (filter 32008, cd_values[4] = 0): no header
 * and no block records, a chunk is its elements, each block of blockBytes
 * bit-transposed in place, the last (shorter) block of whole groups of 8 elements
 * too, then up to 7 elements as they are (bshuf_bitshuffle). So a chunk decodes to
 * its own size and nothing in it can be corrupt. */
static int bshuf_raw(sbz_dctx *dc, const sbz_call_rec *r)
{
    const uint32_t elem = r->elem, block = r->geom.blockBytes;
    const uint64_t unit = 8u * (uint64_t)elem;
    sbz_unsh_set set = { NULL, 0, 0, 0 };
    uint64_t out = 0, need = 0, nblocks = 0;
    sbz_devptr dst;
    uint32_t i, delta = 0;
    int rc = SBZ_OK;

    dc->err[0] = 0;
    for (i = 0; i < r->n; ++i) {
        const uint64_t bytes = r->spans[i].size;
        const uint64_t at = r->stride ? (uint64_t)i * r->stride : out;
        if (bytes == 0 || bytes % elem != 0)
            return fail(dc, SBZ_ERR_ARGS, "chunk %u: %llu bytes is not a whole number of %u-byte "
                        "elements", i, (unsigned long long)bytes, elem);
        if (r->geom.chunkBytes && bytes != r->geom.chunkBytes)
            return fail(dc, SBZ_ERR_CORRUPT, "chunk %u has %llu bytes, geom says %llu", i,
                        (unsigned long long)bytes, (unsigned long long)r->geom.chunkBytes);
        if (r->stride && bytes > r->stride)
            return fail(dc, SBZ_ERR_ARGS, "dst_stride %llu < chunk %u bytes %llu",
                        (unsigned long long)r->stride, i, (unsigned long long)bytes);
        need = at + bytes;
        if (need > 0xFFFFFFFFull)
            return fail(dc, SBZ_ERR_LIMIT, "total output %llu bytes > 4 GiB",
                        (unsigned long long)need);
        out += bytes;
        nblocks += bytes / block + 1u;
    }
    if (need > r->dst_cap)
        return fail(dc, SBZ_ERR_ARGS, "dst_capacity %llu < required %llu",
                    (unsigned long long)r->dst_cap, (unsigned long long)need);
    if (r->dev) {
        /* bind from the aligned address below dev_src: the kernels take blocks at any
         * byte offset, but the buffer itself must start on a word */
        delta = (uint32_t)(r->dev & 15u);
        dc->ext_cd = r->dev - delta;
        dc->ext_cd_bytes = r->size + delta;
        if ((uint64_t)r->size + delta > 0xFFFFFFFFull)
            return fail(dc, SBZ_ERR_LIMIT, "input %zu bytes > 4 GiB", r->size);
    } else {
        TRY(buf_size(dc, B_CompressedData, ((uint64_t)r->size + 3u) / 4u));
        BE_TRY(dc->be->ops->upload(dc->be, dc->buf[B_CompressedData].ptr, r->src, r->size),
               "upload the chunks");
    }
    if (dc->bounce_dst)
        TRY(bounce_in(dc, B_BshufOutput, need));
    dst = dc->ext_dst ? dc->ext_dst : dc->buf[B_BshufOutput].ptr;

    stage_reserve(dc, (size_t)nblocks * (sizeof(sbz_unsh_ref) + 16u));
    for (i = 0, out = 0; i < r->n && rc == SBZ_OK; ++i) {
        const uint64_t bytes = r->spans[i].size, at = r->stride ? (uint64_t)i * r->stride : out;
        const uint64_t whole = bytes - bytes % unit;
        rc = bshuf_unshuffle_collect(dc, &set, block / elem, (uint32_t)(whole / block),
                                     (uint32_t)(whole % block) / elem, elem,
                                     (uint32_t)r->spans[i].offs + delta, (uint32_t)at, 0u, 0u);
        if (rc == SBZ_OK && bytes > whole &&
            (rc = dc->be->ops->copy(dc->be, dst + at + whole,
                                    (r->dev ? r->dev : dc->buf[B_CompressedData].ptr) +
                                        r->spans[i].offs + whole,
                                    (size_t)(bytes - whole))) != SBZ_OK)
            rc = be_fail(dc, rc, "copy the last elements");
        out += bytes;
    }
    if (rc == SBZ_OK)
        rc = bshuf_unshuffle_launch(dc, &set, B_CompressedData);
    bshuf_set_free(&set);
    if (rc == SBZ_OK && dc->zz)
        rc = zigzag_tails(dc, 0);
    for (i = 0, out = 0; dc->bounce_dst && i < r->n && rc == SBZ_OK; ++i) {
        const uint64_t at = r->stride ? (uint64_t)i * r->stride : out;
        rc = dc->be->ops->copy(dc->be, dc->bounce_dst + at, dst + at, (size_t)r->spans[i].size);
        if (rc != SBZ_OK)
            rc = be_fail(dc, rc, "copy to dev_dst");
        out += r->spans[i].size;
    }
    if (rc == SBZ_OK && r->err && (rc = dc->be->ops->fill32(dc->be, r->err, 0u, r->n)) != SBZ_OK)
        rc = be_fail(dc, rc, "clear dev_err");
    return rc;
}

/* ---- blocks from a table (sbz_sparse_decode_device) ---- */

/* SparseExpand adds up 256 event gaps, each at most a block, in 32 bits */
#define SBZ_SPARSE_MAX_ELEMS (1u << 23)

/* struct SbzExpandJob in kernels/SparseExpand.slang */
typedef struct sbz_expand_job {
    uint32_t src, dst, elems, events, bg_lo, bg_hi, mode, chunk;
} sbz_expand_job;

/* The blocks whose bytes are in one buffer: the input, or the decoded zstd frames. */
typedef struct sparse_part {
    sbz_unsh_set set;
    sbz_expand_job *jobs;
    uint32_t njobs;
} sparse_part;

/* Bytes of a block before zstd. */
static uint64_t sparse_stored_bytes(const sbz_sparse_block *b, uint32_t elem)
{
    if (b->mode & SBZ_BLOCK_SPARSE)
        return (uint64_t)b->events * ((b->elems <= 65536u ? 2u : 4u) + elem);
    return (uint64_t)b->elems * elem;
}

static int sparse_add(sbz_dctx *dc, sparse_part *p, const sbz_sparse_block *b, uint32_t elem,
                      uint32_t src, uint32_t dst, uint32_t chunk)
{
    sbz_expand_job *j;
    uint32_t done = 0; /* elements the unshuffle kernels write */
    if ((b->mode & (SBZ_BLOCK_SPARSE | SBZ_BLOCK_BITSHUFFLE)) == SBZ_BLOCK_BITSHUFFLE) {
        done = b->elems & ~7u;
        if (done)
            TRY(bshuf_bucket_add(dc, &p->set, elem, done, src, dst));
        if (done == b->elems)
            return SBZ_OK;
    }
    j = &p->jobs[p->njobs++];
    j->src = src + done * elem;
    j->dst = dst + done * elem;
    j->elems = b->elems - done;
    j->events = b->events;
    j->bg_lo = (uint32_t)b->background;
    j->bg_hi = (uint32_t)(b->background >> 32u);
    j->mode = b->mode;
    j->chunk = chunk;
    return SBZ_OK;
}

static int sparse_part_launch(sbz_dctx *dc, const sparse_part *p, uint32_t elem, int in)
{
    const sbz_bind b[] = { { "inUnCompressedFramesData", in },
                           { "inExpandJobs", B_ExpandJobs },
                           { "inoutBshufOutput", B_BshufOutput },
                           { "inoutBshufOutput32", B_BshufOutput },
                           { "inoutStatus", B_GzLz4Status } };
    const sbz_scalar s[] = { { "elemSize", elem }, { "jobCount", p->njobs }, { "tgOffset", 0u } };
    TRY(bshuf_unshuffle_launch(dc, &p->set, in));
    if (p->njobs == 0)
        return SBZ_OK;
    /* behind the launch that read an earlier table; B_ExpandJobs has the size already */
    BE_TRY(upload_staged(dc, dc->buf[B_ExpandJobs].ptr, p->jobs, (size_t)p->njobs * sizeof(*p->jobs)),
           "upload the sparse blocks");
    return launch(dc, SBZK_SparseExpand, p->njobs, b, NB(b), s, NB(s));
}

/* Host tables of one sparse call. */
typedef struct sparse_tables {
    sparse_part in, dec;
    uint32_t *ranges;          /* {first zstd frame, count} per chunk */
    sbz_block_center *centers; /* per block, for the dense ones */
} sparse_tables;

static int sparse_run(sbz_dctx *dc, const sbz_call_rec *r, sparse_tables *t)
{
    const uint32_t elem = r->elem, per = (uint32_t)((r->geom.chunkBytes + r->geom.blockBytes - 1u) /
                                                    r->geom.blockBytes);
    const uint64_t step = r->stride ? r->stride : r->geom.chunkBytes;
    const uint64_t need = (r->n - 1u) * step + r->geom.chunkBytes;
    const uint32_t nblocks = r->n * per; /* checked by the caller */
    uint64_t decoded = 0, zblocks = 0;
    uint32_t i, k, nf = 0, njobs;
    int zigzag = 0;

    for (i = 0; i < nblocks; ++i)
        nf += (r->blocks[i].mode & SBZ_BLOCK_ZSTD) ? 1u : 0u;
    TRY(frames_reserve(dc, nf));
    stage_reserve(dc, (size_t)nblocks * (sizeof(sbz_unsh_ref) + sizeof(sbz_expand_job) + 16u + 16u +
                                         sizeof(sbz_block_center)) +
                          (size_t)r->n * 8u + 512u + 64u * 16u);
    if (dc->bounce_dst)
        TRY(bounce_in(dc, B_BshufOutput, need));
    else
        TRY(buf_size(dc, B_BshufOutput, need));

    for (i = 0, nf = 0; i < r->n; ++i) {
        t->ranges[2u * i] = nf;
        for (k = 0; k < per; ++k) {
            const sbz_sparse_block *b = &r->blocks[i * per + k];
            const uint32_t dst = (uint32_t)(i * step + (uint64_t)k * r->geom.blockBytes);
            const uint64_t stored = sparse_stored_bytes(b, elem);
            const int dense_zz = (b->mode & (SBZ_BLOCK_SPARSE | SBZ_BLOCK_ZIGZAG)) == SBZ_BLOCK_ZIGZAG;
            t->centers[i * per + k].center = b->background;
            t->centers[i * per + k].zigzag = dense_zz ? 1u : 0u;
            zigzag |= dense_zz;
            if (b->mode & SBZ_BLOCK_ZSTD) {
                dc->frames[nf].offs = (uint32_t)b->offs;
                dc->frames[nf].size = b->bytes;
                dc->frame_infos[nf].uncompSize = stored;
                dc->frame_infos[nf].noContentSize = 0;
                ++nf;
                TRY(sparse_add(dc, &t->dec, b, elem, (uint32_t)decoded, dst, i));
                decoded += stored;
                zblocks += (stored + 131071u) / 131072u;
            } else {
                TRY(sparse_add(dc, &t->in, b, elem, (uint32_t)b->offs, dst, i));
            }
        }
        t->ranges[2u * i + 1u] = nf - t->ranges[2u * i];
    }
    if (decoded > SBZ_MAX_CALL_OUTPUT)
        return fail(dc, SBZ_ERR_LIMIT, "%llu bytes of zstd output exceed 1 GiB (%u); split the request",
                    (unsigned long long)decoded, SBZ_MAX_CALL_OUTPUT);

    if (!dc->ext_cd) /* nothing but blocks of the background: the kernels still need a buffer */
        TRY(buf_size(dc, B_CompressedData, 1));
    TRY(buf_size(dc, B_GzLz4Status, r->n));
    TRY(buf_fill(dc, B_GzLz4Status, 0));
    TRY(buf_size(dc, B_ChunkRanges, r->n));
    BE_TRY(upload_staged(dc, dc->buf[B_ChunkRanges].ptr, t->ranges, (size_t)r->n * 8u),
           "upload chunk ranges");
    if (zigzag) {
        dc->zz = r;
        TRY(buf_size(dc, B_BlockCenters, nblocks));
        BE_TRY(upload_staged(dc, dc->buf[B_BlockCenters].ptr, t->centers,
                             (size_t)nblocks * sizeof(*t->centers)), "upload the centers");
    }
    njobs = t->in.njobs > t->dec.njobs ? t->in.njobs : t->dec.njobs;
    if (njobs) /* once: growing it would free what a queued launch reads */
        TRY(buf_size(dc, B_ExpandJobs, njobs));
    /* one unshuffle table for both parts, for the same reason */
    TRY(buf_size(dc, B_GzUnshuffleRef, nblocks));
    TRY(sparse_part_launch(dc, &t->in, elem, B_CompressedData));
    if (nf) {
        dc->frame_count = nf;
        dc->src_bytes_padded = (uint32_t)((r->size + 3u) & ~(size_t)3u);
        TRY(buf_size(dc, B_FramesRefs, nf));
        BE_TRY(upload_staged(dc, dc->buf[B_FramesRefs].ptr, dc->frames,
                             (size_t)nf * sizeof(*dc->frames)), "upload the frame list");
        TRY(run_unwalked_stages(dc, r->size, zblocks, decoded));
        TRY(sparse_part_launch(dc, &t->dec, elem, B_UnCompressedFramesData));
    }
    for (i = 0; dc->bounce_dst && i < r->n; ++i)
        BE_TRY(dc->be->ops->copy(dc->be, dc->bounce_dst + i * step, dc->buf[B_BshufOutput].ptr + i * step,
                                 (size_t)r->geom.chunkBytes), "copy to dev_dst");
    return launch_finalize_status(dc, r->n, 4u, 0u);
}

static int bshuf_sparse(sbz_dctx *dc, const sbz_call_rec *r)
{
    const size_t nblocks = (size_t)r->n * (size_t)((r->geom.chunkBytes + r->geom.blockBytes - 1u) /
                                                   r->geom.blockBytes);
    sparse_tables t;
    int rc;
    dc->err[0] = 0;
    dc->stage_done = -1;
    memset(&t, 0, sizeof(t));
    t.in.jobs = (sbz_expand_job *)malloc(nblocks * sizeof(*t.in.jobs));
    t.dec.jobs = (sbz_expand_job *)malloc(nblocks * sizeof(*t.dec.jobs));
    t.ranges = (uint32_t *)malloc((size_t)r->n * 8u);
    t.centers = (sbz_block_center *)calloc(nblocks, sizeof(*t.centers));
    if (!t.in.jobs || !t.dec.jobs || !t.ranges || !t.centers)
        rc = fail(dc, SBZ_ERR_NOMEM, "block tables");
    else
        rc = sparse_run(dc, r, &t);
    bshuf_set_free(&t.in.set);
    bshuf_set_free(&t.dec.set);
    free(t.in.jobs);
    free(t.dec.jobs);
    free(t.ranges);
    free(t.centers);
    return rc;
}

/* Run (or re-run) the call described by `r` on the current stream: sets the public
 * state from it, queues everything, leaves the state set (the caller clears it). */
static int run_rec(sbz_dctx *dc, const sbz_call_rec *r)
{
    const int lz4 = (r->kind == CALL_BSHUF_LZ4_DEV || r->kind == CALL_BSHUF_LZ4);
    const int dev = (r->kind == CALL_BSHUF_LZ4_DEV || r->kind == CALL_BSHUF_ZSTD_DEV ||
                     r->kind == CALL_SPARSE);
    uint64_t tot = 0;
    int rc;
    dc->public_api = 1;
    dc->geom = dev ? &r->geom : NULL; /* r outlives the call */
    dc->ext_cd = r->dev;
    dc->ext_cd_bytes = r->size;
    dc->bounce_dst = (r->dst & 15u) ? r->dst : 0;
    dc->ext_dst = dc->bounce_dst ? 0 : r->dst;
    dc->ext_dst_bytes = (size_t)r->dst_cap;
    dc->ext_dst_is_zstd = (r->kind == CALL_ZSTD_OUT);
    dc->dst_stride = r->stride;
    dc->ext_err = r->err;
    dc->ext_err_count = r->n;
    dc->call_checked = 0;
    dc->call_finalized = 0;
    dc->stage_armed = 0;
    dc->stage_slot = -1;

    dc->zz = r->zigzag ? r : NULL;
    if (r->zigzag && !r->zz.table) {
        TRY(buf_size(dc, B_BlockCenters, 1));
        BE_TRY(sbz_fill_center(dc->be, dc->buf[B_BlockCenters].ptr, r->zz.center, 1u),
               "the center");
    }

    if (r->kind == CALL_BSHUF_RAW)
        return bshuf_raw(dc, r);
    if (r->dev && !lz4 && (r->dev & 3u)) {
        /* the zstd kernels read words of the input: give them an aligned copy */
        dc->err[0] = 0;
        TRY(buf_size_slack(dc, B_CompressedData, ((uint64_t)r->size + 3u) / 4u,
                           SBZ_LITERAL_READ_SLACK));
        BE_TRY(dc->be->ops->copy(dc->be, dc->buf[B_CompressedData].ptr, r->dev, r->size),
               "copy an unaligned dev_src");
        dc->ext_cd = dc->buf[B_CompressedData].ptr;
    }
    if (r->kind == CALL_SPARSE)
        return bshuf_sparse(dc, r);
    if (r->kind != CALL_ZSTD_OUT)
        return bshuf_common(dc, dev ? NULL : r->src, r->size, r->spans, r->n,
                            dev ? r->geom.elemSize : r->elem, lz4);

    /* plain zstd frames */
    dc->err[0] = 0;
    dc->stage_done = -1;
    rc = host_prepare(dc, r->src, r->size, r->spans, r->spans ? r->n : 0u, NULL);
    if (rc == SBZ_OK) {
        uint32_t f;
        for (f = 0; f < dc->frame_count; ++f)
            tot += dc->frame_infos[f].uncompSize;
        if (tot > r->dst_cap)
            rc = fail(dc, SBZ_ERR_ARGS, "dst_capacity %llu < output %llu",
                      (unsigned long long)r->dst_cap, (unsigned long long)tot);
    }
    if (rc == SBZ_OK && dc->bounce_dst)
        rc = bounce_in(dc, B_UnCompressedFramesData, tot);
    if (rc == SBZ_OK) {
        dc->ext_err_count = dc->frame_count;
        call_mode(dc);
        stage_reserve(dc, (size_t)dc->frame_count * 16u + 512u + 64u * 16u);
        rc = stage0(dc);
        if (rc == SBZ_OK)
            rc = stage1(dc);
        if (rc == SBZ_OK)
            rc = stage2(dc);
        if (rc == SBZ_OK && dc->bounce_dst &&
            (rc = dc->be->ops->copy(dc->be, dc->bounce_dst, dc->buf[B_UnCompressedFramesData].ptr,
                                    (size_t)tot)) != SBZ_OK)
            rc = be_fail(dc, rc, "copy to dev_dst");
        if (rc == SBZ_OK)
            rc = launch_finalize_status(dc, dc->frame_count, 1u, 0u);
    }
    return rc;
}

/* After run_rec: copy the call's status and counters into snapshot `sn` (queued),
 * mark the staging slot, record the done event. */
static int end_call(sbz_dctx *dc, sbz_call_rec *r, sbz_call_snap *sn)
{
    int rc = SBZ_OK;
    memset(sn, 0, sizeof(*sn));
    r->checked = dc->call_checked;
    r->lit_cap = dc->cur_lit_cap;
    r->seq_cap = dc->cur_seq_cap;
    r->raw_cap = dc->cur_raw_cap;
    r->rle_cap = dc->cur_rle_cap;
    r->cmp_cap = dc->cur_cmp_cap;
    r->all_cap = dc->cur_all_cap;
    r->host_count = dc->host_count;
    if (dc->call_finalized)
        rc = dc->be->ops->download(dc->be, &sn->status, dc->buf[B_CallStatus].ptr, 4u);
    if (rc == SBZ_OK && dc->call_checked)
        rc = dc->be->ops->download(dc->be, &sn->counters, dc->buf[B_Counters].ptr,
                                   sizeof(sn->counters));
    if (rc == SBZ_OK && dc->stage_armed && dc->stage_slot >= 0)
        rc = dc->be->ops->record_slot(dc->be, dc->stage_slot);
    if (rc != SBZ_OK)
        return be_fail(dc, rc, "queue the call status");
    return SBZ_OK;
}

/* One public call: order it behind the previous call, run it, keep its record. */
static int public_call(sbz_dctx *dc, sbz_call_rec *r)
{
    int rc, rc2;
    dc->err[0] = 0;
    if (r->spans == NULL && r->blocks == NULL && r->kind != CALL_ZSTD_OUT) {
        rec_free(r);
        return fail(dc, SBZ_ERR_NOMEM, "chunk list copy");
    }
    rc = recs_reserve(dc);
    if (rc != SBZ_OK) {
        rec_free(r);
        return rc;
    }
    rc = dc->be->ops->set_stream(dc->be, r->stream, 0);
    if (rc == SBZ_OK)
        rc = dc->be->ops->wait_prev(dc->be);
    if (rc != SBZ_OK) {
        rec_free(r);
        clear_public_state(dc);
        return be_fail(dc, rc, "order behind the previous call");
    }
    rc = run_rec(dc, r);
    if (rc == SBZ_OK)
        rc = end_call(dc, r, snap_of(dc, dc->nrec));
    else if (dc->stage_armed && dc->stage_slot >= 0) /* its queued copies still read the slot */
        (void)dc->be->ops->record_slot(dc->be, dc->stage_slot);
    /* also after a failure: whatever was queued is fenced for the next call */
    rc2 = dc->be->ops->record_done(dc->be);
    if (rc == SBZ_OK && rc2 != SBZ_OK)
        rc = be_fail(dc, rc2, "record the done event");
    clear_public_state(dc);
    dc->pending = 0; /* public calls are checked through their records */
    dc->pending_zstd = 0;
    if (rc != SBZ_OK) {
        rec_free(r);
        return rc;
    }
    dc->recs[dc->nrec++] = *r;
    return SBZ_OK;
}

static sbz_frame_span *copy_spans(const sbz_chunk *chunks, uint32_t n)
{
    sbz_frame_span *s;
    if (!chunks || n == 0)
        return NULL;
    s = (sbz_frame_span *)malloc((size_t)n * sizeof(*s));
    if (s)
        memcpy(s, chunks, (size_t)n * sizeof(*s));
    return s;
}

/* The host did not walk the frames of this call: its block counts are estimates too. */
static int rec_unwalked(const sbz_call_rec *r)
{
    return r->kind == CALL_BSHUF_ZSTD_DEV || r->kind == CALL_SPARSE;
}

static int rec_overflowed(const sbz_call_rec *r, const sbz_counters *c)
{
    if (!r->checked)
        return 0;
    if ((c->Frames_RequestTooLarge & 2u) != 0u || c->HUF_Streams_DecodedBytes > r->lit_cap ||
        c->Seq_Streams_DecodedItems > r->seq_cap)
        return 1;
    if (rec_unwalked(r) &&
        (c->Blocks_RAW > r->raw_cap || c->Blocks_RLE > r->rle_cap || c->Blocks_CMP > r->cmp_cap ||
         (uint64_t)c->Blocks_RAW + c->Blocks_RLE + c->Blocks_CMP > r->all_cap))
        return 1;
    return 0;
}

static void grow_caps(sbz_dctx *dc, const sbz_call_rec *r, const sbz_counters *c)
{
    dc->lit_cap = learn_cap(dc->lit_cap, c->HUF_Streams_DecodedBytes, r->lit_cap,
                            DS_MIN_COUNT_UNCOMPRESSED_LIT_BYTES);
    dc->seq_cap = learn_cap(dc->seq_cap, c->Seq_Streams_DecodedItems, r->seq_cap,
                            DS_MIN_COUNT_UNCOMPRESSED_SEQ_ELEMS);
    dc->raw_cap = learn_cap(dc->raw_cap, c->Blocks_RAW, r->raw_cap, 1u);
    dc->rle_cap = learn_cap(dc->rle_cap, c->Blocks_RLE, r->rle_cap, 1u);
    dc->cmp_cap = learn_cap(dc->cmp_cap, c->Blocks_CMP, r->cmp_cap, 1u);
    dc->all_cap = learn_cap(dc->all_cap, c->Blocks_RAW + c->Blocks_RLE + c->Blocks_CMP,
                            r->all_cap, 1u);
}

/* Re-run record r (all earlier work is done) and wait for it; its snapshot is
 * rewritten. */
static int rerun_rec(sbz_dctx *dc, sbz_call_rec *r, sbz_call_snap *sn)
{
    int rc;
    rc = dc->be->ops->set_stream(dc->be, r->stream, 0);
    if (rc != SBZ_OK)
        return be_fail(dc, rc, "set_stream");
    rc = run_rec(dc, r);
    if (rc == SBZ_OK)
        rc = end_call(dc, r, sn);
    if (rc == SBZ_OK && (rc = dc->be->ops->record_done(dc->be)) != SBZ_OK)
        rc = be_fail(dc, rc, "record the done event");
    if (rc == SBZ_OK && (rc = dc->be->ops->sync_done(dc->be)) != SBZ_OK)
        rc = be_fail(dc, rc, "wait for the re-decode");
    clear_public_state(dc);
    dc->pending = 0;
    dc->pending_zstd = 0;
    return rc;
}

/* The slow path of one record: decode it again exactly. A device-walk call is
 * copied back and decoded through the host walk (which takes any chunk layout and
 * gives the precise error). On failure every dev_err entry of the call gets the
 * error code. */
static int exact_rec(sbz_dctx *dc, sbz_call_rec *r, sbz_call_snap *sn)
{
    sbz_call_rec h = *r;
    uint8_t *host = NULL;
    int rc = SBZ_OK;
    ++dc->n_replay;
    if (r->kind == CALL_BSHUF_LZ4_DEV || r->kind == CALL_BSHUF_ZSTD_DEV) {
        host = (uint8_t *)malloc(r->size ? r->size : 1u);
        if (!host)
            return fail(dc, SBZ_ERR_NOMEM, "host copy for the replay");
        rc = dc->be->ops->set_stream(dc->be, r->stream, 0);
        if (rc == SBZ_OK)
            rc = dc->be->ops->download(dc->be, host, r->dev, r->size);
        if (rc == SBZ_OK)
            rc = dc->be->ops->sync(dc->be);
        if (rc != SBZ_OK) {
            free(host);
            return be_fail(dc, rc, "copy the input back for the replay");
        }
        h.kind = (r->kind == CALL_BSHUF_LZ4_DEV) ? CALL_BSHUF_LZ4 : CALL_BSHUF_ZSTD;
        h.src = host;
        h.elem = r->geom.elemSize;
    }
    dc->force_exact = 1;
    rc = rerun_rec(dc, &h, sn);
    dc->force_exact = 0;
    if (rc == SBZ_OK && sn->status != 0)
        rc = fail(dc, sn->status, "chunk or frame status %d (see dev_err)", (int)sn->status);
    /* plain zstd: per frame */
    const uint32_t nerr = (r->kind == CALL_ZSTD_OUT) ? dc->frame_count : r->n;
    if (rc != SBZ_OK && r->err && nerr > 0) {
        /* The entries still reading SBZ_ERR_RETRY get the error. The others keep
         * their status: a failed replay writes nothing (it fails in the host walk
         * or before ExecuteSequences), so the chunks the first run decoded are
         * intact and still 0. */
        char keep[sizeof(dc->err)];
        int32_t *e = (int32_t *)malloc((size_t)nerr * 4u);
        uint32_t i;
        memcpy(keep, dc->err, sizeof(keep));
        if (e && dc->be->ops->set_stream(dc->be, r->stream, 0) == SBZ_OK &&
            dc->be->ops->download(dc->be, e, r->err, (size_t)nerr * 4u) == SBZ_OK &&
            dc->be->ops->sync(dc->be) == SBZ_OK) {
            for (i = 0; i < nerr; ++i)
                if (e[i] == SBZ_ERR_RETRY)
                    e[i] = rc;
            if (dc->be->ops->upload(dc->be, r->err, e, (size_t)nerr * 4u) == SBZ_OK)
                dc->be->ops->sync(dc->be);
        }
        free(e);
        memcpy(dc->err, keep, sizeof(keep));
    }
    free(host);
    return rc;
}

/* Check one finished record; decode it again if needed. */
static int check_rec(sbz_dctx *dc, sbz_call_rec *r, sbz_call_snap *sn, uint32_t k)
{
    int tries;
    int rc;
    for (tries = 0; tries < 4; ++tries) {
        const int over = rec_overflowed(r, &sn->counters);
        const int walk_mismatch =
            r->checked && (r->kind == CALL_BSHUF_ZSTD || r->kind == CALL_ZSTD_OUT) &&
            (sn->counters.Blocks_RAW != r->host_count.rawBlockCount ||
             sn->counters.Blocks_RLE != r->host_count.rleBlockCount ||
             sn->counters.Blocks_CMP != r->host_count.cmpBlockCount);
        if (r->checked)
            grow_caps(dc, r, &sn->counters); /* counts that did not fit (partial if overflowed) */
        if (walk_mismatch) /* the GPU and host walks disagree: corrupt input */
            return exact_rec(dc, r, sn);
        if (!over) {
            if (sn->status == SBZ_ERR_RETRY) /* a chunk the device walk could not take */
                return exact_rec(dc, r, sn);
            if (sn->status != 0)
                return fail(dc, sn->status, "call %u since the last wait: status %d (see dev_err)",
                            k, (int)sn->status);
            return SBZ_OK;
        }
        /* scratch overflow: double every capacity that was too small (the counts of
         * an overflowed call can be partial: a block overflow stops the literal and
         * sequence counts), then again */
        {
            const sbz_counters *c = &sn->counters;
            const int blocks_over = (c->Frames_RequestTooLarge & 2u) != 0u;
            if (c->HUF_Streams_DecodedBytes > r->lit_cap)
                dc->lit_cap = grow_cap(dc->lit_cap, r->lit_cap, 1u);
            if (c->Seq_Streams_DecodedItems > r->seq_cap)
                dc->seq_cap = grow_cap(dc->seq_cap, r->seq_cap, 1u);
            if (rec_unwalked(r) && (blocks_over || c->Blocks_RAW > r->raw_cap))
                dc->raw_cap = grow_cap(dc->raw_cap, r->raw_cap, 1u);
            if (rec_unwalked(r) && (blocks_over || c->Blocks_RLE > r->rle_cap))
                dc->rle_cap = grow_cap(dc->rle_cap, r->rle_cap, 1u);
            if (rec_unwalked(r) && (blocks_over || c->Blocks_CMP > r->cmp_cap))
                dc->cmp_cap = grow_cap(dc->cmp_cap, r->cmp_cap, 1u);
            if (rec_unwalked(r) && blocks_over)
                dc->all_cap = grow_cap(dc->all_cap, r->all_cap, 1u);
        }
        ++dc->n_replay;
        rc = rerun_rec(dc, r, sn);
        if (rc != SBZ_OK)
            return rc;
    }
    return exact_rec(dc, r, sn);
}

/* sbz_ctx_wait for decode calls: wait for the last one, then check every record. */
static int public_wait(sbz_dctx *dc)
{
    char first_err[sizeof(dc->err)];
    int first = SBZ_OK;
    uint32_t k, n;
    int rc;
    rc = dc->be->ops->sync_done(dc->be);
    if (rc != SBZ_OK) {
        for (k = 0; k < dc->nrec; ++k)
            rec_free(&dc->recs[k]);
        dc->nrec = 0;
        return be_fail(dc, rc, "wait");
    }
    n = dc->nrec;
    first_err[0] = 0;
    for (k = 0; k < n; ++k) {
        rc = check_rec(dc, &dc->recs[k], snap_of(dc, k), k);
        if (rc != SBZ_OK && first == SBZ_OK) {
            first = rc;
            memcpy(first_err, dc->err, sizeof(first_err));
        }
    }
    for (k = 0; k < n; ++k)
        rec_free(&dc->recs[k]);
    dc->nrec = 0;
    dc->pending = 0;
    dc->pending_zstd = 0;
    if (first != SBZ_OK)
        memcpy(dc->err, first_err, sizeof(first_err));
    return first;
}

static int codec_known(int codec)
{
    return codec == SBZ_CODEC_LZ4 || codec == SBZ_CODEC_ZSTD || codec == SBZ_CODEC_BITSHUFFLE;
}

/* sbz_bshuf_decode_device (geom != NULL: no host input), sbz_bshuf_decode_zigzag (zz
 * too) and sbz_bshuf_decode (geom NULL: elem_size and host_src) */
static int bshuf_decode_impl(sbz_ctx *ctx, int codec, const sbz_bshuf_geom *geom,
                             uint32_t elem_size, const void *host_src, uint64_t dev_src,
                             const sbz_chunk *chunks, uint32_t n, uint64_t dev_dst,
                             uint64_t dst_stride, uint64_t dst_capacity, uint64_t dev_err,
                             void *stream, const sbz_zigzag *zz)
{
    sbz_dctx *dc = ctx->dc;
    sbz_call_rec r;
    size_t src_bytes;
    ARG_CHECK(dc, codec_known(codec), "unknown codec %d", codec);
    ARG_CHECK(dc, geom || host_src, "host_src is NULL");
    ARG_CHECK(dc, !geom || dev_src, "dev_src is 0");
    ARG_CHECK(dc, chunks, "chunks is NULL");
    ARG_CHECK(dc, n > 0, "n is 0");
    ARG_CHECK(dc, dev_dst, "dev_dst is 0");
    ARG_CHECK(dc, (dev_err & 3u) == 0, "dev_err is not aligned to an int32");
    src_bytes = spans_max_end(chunks, n);
    if (src_bytes == 0 || src_bytes + 3u > 0xFFFFFFFFull)
        return fail(dc, src_bytes ? SBZ_ERR_LIMIT : SBZ_ERR_ARGS, "input size %zu", src_bytes);
    memset(&r, 0, sizeof(r));
    r.elem = geom ? geom->elemSize : elem_size;
    if (geom)
        r.geom = *geom;
    if (codec == SBZ_CODEC_BITSHUFFLE) {
        r.kind = CALL_BSHUF_RAW;
        ARG_CHECK(dc, r.elem >= 1 && r.elem <= 8, "elem_size %u not in 1..8", r.elem);
        if (r.geom.blockBytes == 0)
            r.geom.blockBytes = sbz_default_block_bytes(r.elem);
        ARG_CHECK(dc, r.geom.blockBytes % (8u * r.elem) == 0,
                  "block_bytes %u is not a multiple of 8 * elem_size (%u)", r.geom.blockBytes,
                  8u * r.elem);
    } else if (geom) {
        r.kind = (codec == SBZ_CODEC_LZ4) ? CALL_BSHUF_LZ4_DEV : CALL_BSHUF_ZSTD_DEV;
    } else {
        r.kind = (codec == SBZ_CODEC_LZ4) ? CALL_BSHUF_LZ4 : CALL_BSHUF_ZSTD;
    }
    if (zz) {
        const uint32_t e = r.elem;
        ARG_CHECK(dc, e == 1u || e == 2u || e == 4u || e == 8u, "elemSize %u is not 1, 2, 4 or 8", e);
        ARG_CHECK(dc, r.geom.chunkBytes && r.geom.blockBytes, "geom chunkBytes or blockBytes is 0");
        ARG_CHECK(dc, sbz_zigzag_check(zz, e) == SBZ_OK, "%s",
                  zz->table ? "dev_centers is not aligned to 8 bytes" : "center does not fit an element");
        if (r.geom.chunkBytes > 0xFFFFFFFFull || dst_stride > 0xFFFFFFFFull ||
            n * ((r.geom.chunkBytes + r.geom.blockBytes - 1u) / r.geom.blockBytes) > 0xFFFFFFFFull)
            return fail(dc, SBZ_ERR_LIMIT, "chunks, blocks or dst_stride over 4 GiB");
        r.zigzag = 1;
        r.zz = *zz;
    }
    r.src = host_src;
    r.dev = (sbz_devptr)dev_src;
    r.size = src_bytes;
    r.spans = copy_spans(chunks, n);
    r.n = n;
    r.dst = (sbz_devptr)dev_dst;
    r.dst_cap = dst_capacity;
    r.stride = dst_stride;
    r.err = (sbz_devptr)dev_err;
    r.stream = stream;
    return public_call(dc, &r);
}

/* One entry of a sparse block table against the geometry and the input. */
static const char *sparse_block_error(const sbz_sparse_block *b, uint32_t elem, uint32_t elems,
                                      uint64_t src_bytes)
{
    const uint64_t stored = sparse_stored_bytes(b, elem);
    if (b->elems != elems)
        return "elems is not the block's size in geom";
    if (b->mode > 15u)
        return "unknown mode";
    if (b->events > ((b->mode & SBZ_BLOCK_SPARSE) ? b->elems : 0u))
        return "too many events";
    if (elem < 8u && b->background >> (8u * elem))
        return "background does not fit an element";
    if (!(b->mode & (SBZ_BLOCK_SPARSE | SBZ_BLOCK_ZIGZAG)) && b->background)
        return "a background without SPARSE or ZIGZAG";
    if (b->offs > src_bytes || b->bytes > src_bytes - b->offs)
        return "outside the input";
    if ((b->mode & SBZ_BLOCK_ZSTD) ? (stored == 0 || b->bytes == 0) : b->bytes != stored)
        return "bytes does not match events and elems";
    return NULL;
}

static int sparse_decode_impl(sbz_ctx *ctx, const sbz_bshuf_geom *geom, uint64_t dev_src,
                              uint64_t src_bytes, const sbz_sparse_block *blocks, uint32_t n,
                              uint64_t dev_dst, uint64_t dst_stride, uint64_t dst_capacity,
                              uint64_t dev_err, void *stream)
{
    sbz_dctx *dc = ctx->dc;
    sbz_call_rec r;
    uint64_t per, need, i;
    uint32_t e;
    ARG_CHECK(dc, geom, "geom is NULL");
    ARG_CHECK(dc, blocks, "blocks is NULL");
    ARG_CHECK(dc, n > 0, "n is 0");
    ARG_CHECK(dc, dev_src || src_bytes == 0, "dev_src is 0");
    ARG_CHECK(dc, dev_dst, "dev_dst is 0");
    ARG_CHECK(dc, (dev_err & 3u) == 0, "dev_err is not aligned to an int32");
    e = geom->elemSize;
    ARG_CHECK(dc, e == 1u || e == 2u || e == 4u || e == 8u, "elemSize %u is not 1, 2, 4 or 8", e);
    ARG_CHECK(dc, geom->chunkBytes && geom->chunkBytes % e == 0,
              "geom chunkBytes %llu is not a whole number of elements", (unsigned long long)geom->chunkBytes);
    ARG_CHECK(dc, geom->blockBytes && geom->blockBytes % e == 0,
              "geom blockBytes %u is not a whole number of elements", geom->blockBytes);
    ARG_CHECK(dc, dst_stride == 0 || dst_stride >= geom->chunkBytes, "dst_stride %llu < chunk %llu bytes",
              (unsigned long long)dst_stride, (unsigned long long)geom->chunkBytes);
    if (geom->blockBytes / e > SBZ_SPARSE_MAX_ELEMS)
        return fail(dc, SBZ_ERR_LIMIT, "blocks of %u elements, over %u", geom->blockBytes / e,
                    SBZ_SPARSE_MAX_ELEMS);
    if (src_bytes + 3u > 0xFFFFFFFFull || src_bytes > 0xFFFFFFFFull)
        return fail(dc, SBZ_ERR_LIMIT, "input %llu bytes > 4 GiB", (unsigned long long)src_bytes);
    if (geom->chunkBytes > 0xFFFFFFFFull || dst_stride > 0xFFFFFFFFull)
        return fail(dc, SBZ_ERR_LIMIT, "chunkBytes or dst_stride over 4 GiB");
    need = (n - 1u) * (dst_stride ? dst_stride : geom->chunkBytes) + geom->chunkBytes;
    if (need > 0xFFFFFFFFull)
        return fail(dc, SBZ_ERR_LIMIT, "total output %llu bytes > 4 GiB", (unsigned long long)need);
    ARG_CHECK(dc, need <= dst_capacity, "dst_capacity %llu < required %llu",
              (unsigned long long)dst_capacity, (unsigned long long)need);
    per = (geom->chunkBytes + geom->blockBytes - 1u) / geom->blockBytes;
    /* each block is at least one element of the output: n * per < 2^32 */
    for (i = 0; i < n * per; ++i) {
        const uint64_t k = i % per;
        const uint64_t left = geom->chunkBytes - k * geom->blockBytes;
        const char *why = sparse_block_error(&blocks[i], e, (uint32_t)((left < geom->blockBytes
                                             ? left : geom->blockBytes) / e), src_bytes);
        if (why)
            return fail(dc, SBZ_ERR_CORRUPT, "frame %llu, block %llu: %s", (unsigned long long)(i / per),
                        (unsigned long long)k, why);
    }
    memset(&r, 0, sizeof(r));
    r.kind = CALL_SPARSE;
    r.elem = e;
    r.geom = *geom;
    r.dev = src_bytes ? (sbz_devptr)dev_src : 0;
    r.size = (size_t)src_bytes;
    r.blocks = (sbz_sparse_block *)malloc((size_t)(n * per) * sizeof(*blocks));
    if (r.blocks)
        memcpy(r.blocks, blocks, (size_t)(n * per) * sizeof(*blocks));
    r.n = n;
    r.dst = (sbz_devptr)dev_dst;
    r.dst_cap = dst_capacity;
    r.stride = dst_stride;
    r.err = (sbz_devptr)dev_err;
    r.stream = stream;
    return public_call(dc, &r); /* takes r.blocks */
}

static int zstd_decode_impl(sbz_ctx *ctx, const void *host_src, size_t src_size, uint64_t dev_src,
                            const sbz_chunk *frames, uint32_t n, uint64_t dev_dst, uint64_t dst_capacity,
                            uint64_t dev_err, void *stream)
{
    sbz_call_rec r;
    sbz_dctx *dc;
    if (!ctx || !ctx->dc)
        return SBZ_ERR_ARGS;
    dc = ctx->dc;
    ARG_CHECK(dc, host_src, "host_src is NULL");
    ARG_CHECK(dc, src_size > 0, "src_size is 0");
    ARG_CHECK(dc, dev_dst, "dev_dst is 0");
    ARG_CHECK(dc, !frames || n > 0, "frames is not NULL and n is 0");
    ARG_CHECK(dc, (dev_err & 3u) == 0, "dev_err is not aligned to an int32");
    if (zstd_input_too_large(src_size))
        return fail(dc, SBZ_ERR_LIMIT, "input %zu bytes > 4 GiB", src_size);
    memset(&r, 0, sizeof(r));
    r.kind = CALL_ZSTD_OUT;
    r.src = host_src;
    r.dev = (sbz_devptr)dev_src;
    r.size = src_size;
    r.spans = frames ? copy_spans(frames, n) : NULL;
    if (frames && !r.spans)
        return fail(dc, SBZ_ERR_NOMEM, "frame list copy");
    r.n = n;
    r.dst = (sbz_devptr)dev_dst;
    r.dst_cap = dst_capacity;
    r.err = (sbz_devptr)dev_err;
    r.stream = stream;
    return public_call(ctx->dc, &r);
}

static int bshuf_encode_device_impl(sbz_ctx *ctx, int codec, uint32_t elem_size,
                                    uint32_t block_bytes, uint64_t dev_src, uint32_t nframes,
                                    uint64_t frame_bytes, uint64_t dev_dst, uint64_t dst_capacity,
                                    uint64_t dev_chunk_offs, void *stream, const sbz_zigzag *zz)
{
    int rc;
    ARG_CHECK(ctx->dc, codec_known(codec), "unknown codec %d", codec);
    /* the encoder names its own argument errors */
    ctx->last_was_encode = 1;
    rc = sbz_ectx_encode_device_async(ctx->ec, codec, elem_size, block_bytes, dev_src, nframes,
                                      frame_bytes, dev_dst, dst_capacity, dev_chunk_offs, stream, 0u,
                                      zz);
    if (rc == SBZ_OK)
        ctx->pending_encode = 1;
    return rc;
}

static int ctx_wait_impl(sbz_ctx *ctx)
{
    int had_enc, rc_enc = SBZ_OK, rc_dec = SBZ_OK;
    if (!ctx || !ctx->dc)
        return SBZ_ERR_ARGS;
    had_enc = ctx->pending_encode;
    if (had_enc) {
        ctx->pending_encode = 0;
        rc_enc = sbz_ectx_wait_encode(ctx->ec);
    }
    if (!had_enc || ctx->dc->nrec)
        rc_dec = public_wait(ctx->dc);
    if (rc_enc != SBZ_OK && rc_dec != SBZ_OK) {
        /* both chains failed: the encode's code, and a message holding both */
        snprintf(ctx->err, sizeof(ctx->err), "encode: %s; decode: %s", sbz_ectx_error(ctx->ec),
                 sbz_dctx_error(ctx->dc));
        ctx->own_err = 1;
        return rc_enc;
    }
    if (rc_enc != SBZ_OK) {
        ctx->last_was_encode = 1;
        return rc_enc;
    }
    if (rc_dec != SBZ_OK) {
        ctx->last_was_encode = 0;
        return rc_dec;
    }
    return SBZ_OK;
}

static int ctx_query_impl(sbz_ctx *ctx)
{
    int rc;
    if (!ctx || !ctx->dc)
        return SBZ_ERR_ARGS;
    rc = ctx->dc->be->ops->query_done(ctx->dc->be);
    if (rc == SBZ_ERR_BUSY)
        return rc;
    if (rc != SBZ_OK)
        return be_fail(ctx->dc, rc, "query");
    return ctx_wait_impl(ctx);
}

/* ---- exported entry points: the context bracket (sbz_backend.h) around
 * the implementations above, so the caller's CUDA context is current again on
 * every return. Calls between them nest (only the outermost pair switches). */

int sbz_dctx_parse(sbz_dctx *dc, const void *src, size_t srcSize)
{
    int rc;
    if (!dc)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(dc->be)) != SBZ_OK)
        return fail(dc, rc, "%s", dc->be->err);
    rc = sbz_dctx_parse_impl(dc, src, srcSize);
    sbz_be_leave(dc->be);
    return rc;
}

int sbz_dctx_decompress(sbz_dctx *dc, const void *src, size_t srcSize)
{
    int rc;
    if (!dc)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(dc->be)) != SBZ_OK)
        return fail(dc, rc, "%s", dc->be->err);
    rc = sbz_dctx_decompress_impl(dc, src, srcSize);
    sbz_be_leave(dc->be);
    return rc;
}

int sbz_dctx_decompress_frames(sbz_dctx *dc, const void *src, size_t srcSize,
                              const sbz_frame_span *frames, uint32_t nframes)
{
    int rc;
    if (!dc)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(dc->be)) != SBZ_OK)
        return fail(dc, rc, "%s", dc->be->err);
    rc = sbz_dctx_decompress_frames_impl(dc, src, srcSize, frames, nframes);
    sbz_be_leave(dc->be);
    return rc;
}

int sbz_dctx_bshuf_decompress_async(sbz_dctx *dc, const void *src, size_t srcSize,
                                   const sbz_frame_span *chunks, uint32_t nchunks,
                                   uint32_t elemSize)
{
    int rc;
    if (!dc)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(dc->be)) != SBZ_OK)
        return fail(dc, rc, "%s", dc->be->err);
    rc = sbz_dctx_bshuf_decompress_async_impl(dc, src, srcSize, chunks, nchunks, elemSize);
    sbz_be_leave(dc->be);
    return rc;
}

int sbz_dctx_bshuf_decompress(sbz_dctx *dc, const void *src, size_t srcSize,
                             const sbz_frame_span *chunks, uint32_t nchunks, uint32_t elemSize)
{
    int rc;
    if (!dc)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(dc->be)) != SBZ_OK)
        return fail(dc, rc, "%s", dc->be->err);
    rc = sbz_dctx_bshuf_decompress_impl(dc, src, srcSize, chunks, nchunks, elemSize);
    sbz_be_leave(dc->be);
    return rc;
}

int sbz_dctx_bslz4_decompress_async(sbz_dctx *dc, const void *src, size_t srcSize,
                                   const sbz_frame_span *chunks, uint32_t nchunks,
                                   uint32_t elemSize)
{
    int rc;
    if (!dc)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(dc->be)) != SBZ_OK)
        return fail(dc, rc, "%s", dc->be->err);
    rc = sbz_dctx_bslz4_decompress_async_impl(dc, src, srcSize, chunks, nchunks, elemSize);
    sbz_be_leave(dc->be);
    return rc;
}

int sbz_dctx_wait(sbz_dctx *dc)
{
    int rc;
    if (!dc)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(dc->be)) != SBZ_OK)
        return fail(dc, rc, "%s", dc->be->err);
    rc = sbz_dctx_wait_impl(dc);
    sbz_be_leave(dc->be);
    return rc;
}

int sbz_dctx_bshuf_decompress_device(sbz_dctx *dc, uint64_t dev_src, size_t srcSize,
                                    const sbz_frame_span *chunks, uint32_t nchunks,
                                    const sbz_bshuf_geom *geom)
{
    int rc;
    if (!dc)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(dc->be)) != SBZ_OK)
        return fail(dc, rc, "%s", dc->be->err);
    rc = sbz_dctx_bshuf_decompress_device_impl(dc, dev_src, srcSize, chunks, nchunks, geom);
    sbz_be_leave(dc->be);
    return rc;
}

int sbz_dctx_bslz4_decompress_device(sbz_dctx *dc, uint64_t dev_src, size_t srcSize,
                                    const sbz_frame_span *chunks, uint32_t nchunks,
                                    const sbz_bshuf_geom *geom)
{
    int rc;
    if (!dc)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(dc->be)) != SBZ_OK)
        return fail(dc, rc, "%s", dc->be->err);
    rc = sbz_dctx_bslz4_decompress_device_impl(dc, dev_src, srcSize, chunks, nchunks, geom);
    sbz_be_leave(dc->be);
    return rc;
}

int sbz_dctx_bslz4_decompress(sbz_dctx *dc, const void *src, size_t srcSize,
                             const sbz_frame_span *chunks, uint32_t nchunks, uint32_t elemSize)
{
    int rc;
    if (!dc)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(dc->be)) != SBZ_OK)
        return fail(dc, rc, "%s", dc->be->err);
    rc = sbz_dctx_bslz4_decompress_impl(dc, src, srcSize, chunks, nchunks, elemSize);
    sbz_be_leave(dc->be);
    return rc;
}

int sbz_dctx_read_buffer(sbz_dctx *dc, const char *name, void *dst, size_t *bytes_inout)
{
    int rc;
    if (!dc)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(dc->be)) != SBZ_OK)
        return fail(dc, rc, "%s", dc->be->err);
    rc = sbz_dctx_read_buffer_impl(dc, name, dst, bytes_inout);
    sbz_be_leave(dc->be);
    return rc;
}

/* The public entry points below are thin wrappers: the context bracket
 * (sbz_backend.h) around the implementation, so the caller's CUDA context is
 * current again on every return. A caller stream of another context is refused
 * before anything is queued. */
static int ctx_enter(sbz_ctx *ctx, void *stream)
{
    sbz_backend *be = ctx->dc->be;
    int rc;
    /* every call reports through the decode context unless it says otherwise */
    ctx->last_was_encode = 0;
    ctx->own_err = 0;
    rc = sbz_be_enter(be);
    if (rc != SBZ_OK)
        return fail(ctx->dc, rc, "%s", be->err);
    if (stream && be->ops->check_stream && (rc = be->ops->check_stream(be, stream)) != SBZ_OK) {
        fail(ctx->dc, rc, "%s", be->err);
        sbz_be_leave(be);
        return rc;
    }
    return SBZ_OK;
}

int sbz_bshuf_decode_device(sbz_ctx *ctx, int codec, const sbz_bshuf_geom *geom,
                            uint64_t dev_src, const sbz_chunk *chunks, uint32_t n,
                            uint64_t dev_dst, uint64_t dst_stride, uint64_t dst_capacity,
                            uint64_t dev_err, void *stream)
{
    int rc;
    if (!ctx || !ctx->dc)
        return SBZ_ERR_ARGS;
    if ((rc = ctx_enter(ctx, stream)) != SBZ_OK)
        return rc;
    if (!geom)
        rc = fail(ctx->dc, SBZ_ERR_ARGS, "geom is NULL");
    else
        rc = bshuf_decode_impl(ctx, codec, geom, 0u, NULL, dev_src, chunks, n, dev_dst, dst_stride,
                               dst_capacity, dev_err, stream, NULL);
    sbz_be_leave(ctx->dc->be);
    return rc;
}

int sbz_bshuf_decode_zigzag(sbz_ctx *ctx, int codec, const sbz_bshuf_geom *geom,
                            uint64_t dev_src, const sbz_chunk *chunks, uint32_t n,
                            uint64_t center, uint64_t dev_centers, uint64_t dev_dst,
                            uint64_t dst_stride, uint64_t dst_capacity, uint64_t dev_err,
                            void *stream)
{
    sbz_zigzag zz;
    int rc;
    if (!ctx || !ctx->dc)
        return SBZ_ERR_ARGS;
    if ((rc = ctx_enter(ctx, stream)) != SBZ_OK)
        return rc;
    zz.center = center;
    zz.table = dev_centers;
    if (!geom)
        rc = fail(ctx->dc, SBZ_ERR_ARGS, "geom is NULL");
    else
        rc = bshuf_decode_impl(ctx, codec, geom, 0u, NULL, dev_src, chunks, n, dev_dst, dst_stride,
                               dst_capacity, dev_err, stream, &zz);
    sbz_be_leave(ctx->dc->be);
    return rc;
}

int sbz_bshuf_decode(sbz_ctx *ctx, int codec, uint32_t elem_size, const void *host_src,
                     uint64_t dev_src, const sbz_chunk *chunks, uint32_t n, uint64_t dev_dst,
                     uint64_t dst_stride, uint64_t dst_capacity, uint64_t dev_err, void *stream)
{
    int rc;
    if (!ctx || !ctx->dc)
        return SBZ_ERR_ARGS;
    if ((rc = ctx_enter(ctx, stream)) != SBZ_OK)
        return rc;
    rc = bshuf_decode_impl(ctx, codec, NULL, elem_size, host_src, dev_src, chunks, n, dev_dst,
                           dst_stride, dst_capacity, dev_err, stream, NULL);
    sbz_be_leave(ctx->dc->be);
    return rc;
}

int sbz_zstd_decode(sbz_ctx *ctx, const void *host_src, size_t src_size, uint64_t dev_src,
                    const sbz_chunk *frames, uint32_t n, uint64_t dev_dst, uint64_t dst_capacity,
                    uint64_t dev_err, void *stream)
{
    int rc;
    if (!ctx || !ctx->dc)
        return SBZ_ERR_ARGS;
    if ((rc = ctx_enter(ctx, stream)) != SBZ_OK)
        return rc;
    rc = zstd_decode_impl(ctx, host_src, src_size, dev_src, frames, n, dev_dst, dst_capacity,
                          dev_err, stream);
    sbz_be_leave(ctx->dc->be);
    return rc;
}

int sbz_bshuf_encode_device(sbz_ctx *ctx, int codec, uint32_t elem_size,
                            uint32_t block_bytes, uint64_t dev_src, uint32_t nframes,
                            uint64_t frame_bytes, uint64_t dev_dst, uint64_t dst_capacity,
                            uint64_t dev_chunk_offs, void *stream)
{
    int rc;
    if (!ctx || !ctx->dc)
        return SBZ_ERR_ARGS;
    if ((rc = ctx_enter(ctx, stream)) != SBZ_OK)
        return rc;
    rc = bshuf_encode_device_impl(ctx, codec, elem_size, block_bytes, dev_src, nframes, frame_bytes,
                                  dev_dst, dst_capacity, dev_chunk_offs, stream, NULL);
    sbz_be_leave(ctx->dc->be);
    return rc;
}

int sbz_bshuf_encode_zigzag(sbz_ctx *ctx, int codec, uint32_t elem_size, uint32_t block_bytes,
                            uint64_t dev_src, uint32_t nframes, uint64_t frame_bytes,
                            uint64_t center, uint64_t dev_centers, uint64_t dev_dst,
                            uint64_t dst_capacity, uint64_t dev_chunk_offs, void *stream)
{
    sbz_zigzag zz;
    int rc;
    if (!ctx || !ctx->dc)
        return SBZ_ERR_ARGS;
    if ((rc = ctx_enter(ctx, stream)) != SBZ_OK)
        return rc;
    zz.center = center;
    zz.table = dev_centers;
    rc = bshuf_encode_device_impl(ctx, codec, elem_size, block_bytes, dev_src, nframes, frame_bytes,
                                  dev_dst, dst_capacity, dev_chunk_offs, stream, &zz);
    sbz_be_leave(ctx->dc->be);
    return rc;
}

int sbz_sparse_encode_device(sbz_ctx *ctx, uint32_t elem_size, uint32_t block_bytes, uint64_t dev_src,
                             uint32_t nframes, uint64_t frame_bytes, uint64_t background,
                             uint32_t max_events, uint64_t dev_centers, uint64_t dev_dst,
                             uint64_t dst_capacity, uint64_t dev_blocks, void *stream)
{
    int rc;
    if (!ctx || !ctx->dc)
        return SBZ_ERR_ARGS;
    if ((rc = ctx_enter(ctx, stream)) != SBZ_OK)
        return rc;
    ctx->last_was_encode = 1;
    rc = sbz_ectx_encode_sparse_async(ctx->ec, elem_size, block_bytes, dev_src, nframes, frame_bytes,
                                      background, max_events, dev_centers, dev_dst, dst_capacity,
                                      dev_blocks, stream);
    if (rc == SBZ_OK)
        ctx->pending_encode = 1;
    sbz_be_leave(ctx->dc->be);
    return rc;
}

int sbz_sparse_decode_device(sbz_ctx *ctx, const sbz_bshuf_geom *geom, uint64_t dev_src,
                             uint64_t src_bytes, const sbz_sparse_block *blocks, uint32_t n,
                             uint64_t dev_dst, uint64_t dst_stride, uint64_t dst_capacity,
                             uint64_t dev_err, void *stream)
{
    int rc;
    if (!ctx || !ctx->dc)
        return SBZ_ERR_ARGS;
    if ((rc = ctx_enter(ctx, stream)) != SBZ_OK)
        return rc;
    rc = sparse_decode_impl(ctx, geom, dev_src, src_bytes, blocks, n, dev_dst, dst_stride, dst_capacity,
                            dev_err, stream);
    sbz_be_leave(ctx->dc->be);
    return rc;
}

int sbz_ctx_wait(sbz_ctx *ctx)
{
    int rc;
    if (!ctx || !ctx->dc)
        return SBZ_ERR_ARGS;
    if ((rc = ctx_enter(ctx, NULL)) != SBZ_OK)
        return rc;
    rc = ctx_wait_impl(ctx);
    sbz_be_leave(ctx->dc->be);
    return rc;
}

int sbz_ctx_query(sbz_ctx *ctx)
{
    int rc;
    if (!ctx || !ctx->dc)
        return SBZ_ERR_ARGS;
    if ((rc = ctx_enter(ctx, NULL)) != SBZ_OK)
        return rc;
    rc = ctx_query_impl(ctx);
    sbz_be_leave(ctx->dc->be);
    return rc;
}
