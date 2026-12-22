/* Host driver for GPU bitshuffle compression (bitshuffle-LZ4 and bitshuffle-zstd). */
#include "sbz_encode.h"
#include "sbz_kernels.h"
#include "sbz_stage.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ZSTD_BLOCKSIZE_MAX 131072u
#define ENC_MAX_PIECES 256u

typedef struct sbz_ebuf {
    sbz_devptr ptr;
    size_t cap;
    size_t bytes;
} sbz_ebuf;

/* the encoder's device buffers */
enum {
    EB_IN, /* host input of sbz_ectx_transpose_and_parse (tests) */
    EB_TRANSPOSED,
    EB_META,
    EB_SUB_META,
    EB_SEQS,
    EB_LIT_SCRATCH, /* zstd only */
    EB_SLOTS,
    EB_SUB_SIZES,
    EB_BLK_SIZES,
    EB_BLK_OFFS,
    EB_LOOKBACK,
    EB_OVERFLOW,
    EB_DUMMY_ARGS,
    EB_DUMMY_CNT,
    EB_DUMMY_OFFS, /* chunk offsets nobody asked for */
    EB_CENTER,     /* the one entry of a zigzag call without a table */
    EB_COUNT
};

struct sbz_ectx {
    sbz_backend *be;
    int own_backend;
    sbz_ebuf buf[EB_COUNT];
    sbz_enc_block_meta *host_meta;
    size_t host_meta_cap;
    sbz_stage_pool stages; /* a queued call's block table */
    /* one overflow word per call in a ring of SBZ_ENC_OVF_RING (EB_OVERFLOW),
     * so a later queued call cannot clear an earlier call's overflow. `unchecked`
     * calls since the last check, the newest being call `call_seq - 1`; a found
     * overflow is kept (ovf_call, 1-based) until sbz_ectx_wait_encode reports it. */
    uint32_t call_seq, unchecked, ovf_call;
    uint32_t nblocks;
    uint32_t seq_stride;
    char err[320];
};

static int fail(sbz_ectx *ec, int code, const char *fmt, ...) SBZ_PRINTF(3, 4);
static int fail(sbz_ectx *ec, int code, const char *fmt, ...)
{
    va_list ap;
    if (!ec) /* sbz_bshuf_encode_scratch_bytes has no context */
        return code;
    va_start(ap, fmt);
    vsnprintf(ec->err, sizeof(ec->err), fmt, ap);
    va_end(ap);
    return code;
}

#define SBZ_ENC_OVF_RING 64u

/* After sync_done: read the overflow words of the unchecked calls. */
static int check_overflow_words(sbz_ectx *ec)
{
    uint32_t w[SBZ_ENC_OVF_RING];
    uint32_t k;
    if (ec->unchecked == 0u || !ec->buf[EB_OVERFLOW].ptr)
        return SBZ_OK;
    if (ec->be->ops->set_stream(ec->be, NULL, 1) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "set_stream: %s", ec->be->err);
    if (ec->be->ops->download(ec->be, w, ec->buf[EB_OVERFLOW].ptr, sizeof(w)) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "download overflow: %s", ec->be->err);
    if (ec->be->ops->sync(ec->be) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "sync overflow: %s", ec->be->err);
    for (k = ec->unchecked; k > 0u; --k) {
        const uint32_t seq = ec->call_seq - k;
        if (w[seq % SBZ_ENC_OVF_RING] != 0u && ec->ovf_call == 0u)
            ec->ovf_call = ec->unchecked - k + 1u;
    }
    ec->unchecked = 0u;
    return SBZ_OK;
}

/* Grow a device buffer. An earlier queued call may still use the old one: wait
 * for the last queued call before freeing it. An allocation failure returns the
 * backend's code (SBZ_ERR_NOMEM when the device is out of memory). */
static int ensure_buf(sbz_ectx *ec, sbz_ebuf *b, size_t bytes)
{
    size_t want = bytes ? bytes : 4;
    int rc;
    if (want > b->cap) {
        if (b->ptr) {
            if (ec->be->ops->sync_done(ec->be) != SBZ_OK)
                return fail(ec, SBZ_ERR_BACKEND, "sync_done: %s", ec->be->err);
            ec->be->ops->free(ec->be, b->ptr);
            b->ptr = 0;
            b->cap = 0;
        }
        rc = ec->be->ops->alloc(ec->be, want, &b->ptr);
        if (rc != SBZ_OK)
            return fail(ec, rc, "alloc %zu: %s", want, ec->be->err);
        b->cap = want;
    }
    b->bytes = bytes;
    return SBZ_OK;
}

static int launch_checked(sbz_ectx *ec, int k, uint32_t groups,
                          const char *const *bnames, const sbz_devptr *bptrs,
                          const size_t *bbytes, int nb,
                          const char *const *snames, const uint32_t *svals, int ns)
{
    const sbz_kinfo *ki = &sbz_kernel_table[k];
    sbz_launch_arg args[24];
    uint32_t i;
    int j;

    if (ki->nparams > 24)
        return fail(ec, SBZ_ERR_ARGS, "%s: too many params", ki->name);
    for (i = 0; i < ki->nparams; ++i) {
        const sbz_kparam *p = &ki->params[i];
        args[i].pad_ = 0;
        if (p->kind == SBZ_KP_U32) {
            int found = 0;
            for (j = 0; j < ns; ++j) {
                if (strcmp(snames[j], p->name) == 0) {
                    args[i].is_buf = 0;
                    args[i].v.u32 = svals[j];
                    found = 1;
                    break;
                }
            }
            if (!found)
                return fail(ec, SBZ_ERR_ARGS, "%s: missing scalar %s", ki->name, p->name);
        } else {
            int found = 0;
            for (j = 0; j < nb; ++j) {
                if (strcmp(bnames[j], p->name) == 0) {
                    args[i].is_buf = 1;
                    args[i].v.buf.ptr = bptrs[j];
                    args[i].v.buf.count = bbytes[j] / p->esize;
                    found = 1;
                    break;
                }
            }
            if (!found)
                return fail(ec, SBZ_ERR_ARGS, "%s: missing buffer %s", ki->name, p->name);
        }
    }
    if (groups == 0)
        return SBZ_OK;
    if (ec->be->ops->launch(ec->be, k, groups, args, ki->nparams) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "%s: %s", ki->name, ec->be->err);
    return SBZ_OK;
}

sbz_ectx *sbz_ectx_create(sbz_backend *be, int own_backend)
{
    sbz_ectx *ec;
    if (!be)
        return NULL;
    ec = (sbz_ectx *)calloc(1, sizeof(*ec));
    if (!ec)
        return NULL;
    ec->be = be;
    ec->own_backend = own_backend;
    return ec;
}

sbz_ectx *sbz_ectx_create_cuda(int device, const char *kernel_dir, char *errbuf, size_t errlen)
{
    sbz_backend *be = sbz_cuda_create(device, kernel_dir, errbuf, errlen);
    sbz_ectx *ec;
    if (!be)
        return NULL;
    ec = sbz_ectx_create(be, 1);
    if (!ec) {
        be->ops->destroy(be);
        if (errbuf && errlen)
            snprintf(errbuf, errlen, "out of memory");
        return NULL;
    }
    return ec;
}

void sbz_ectx_destroy(sbz_ectx *ec)
{
    int i;
    if (!ec)
        return;
    if (ec->be) {
        const int entered = sbz_be_enter(ec->be) == SBZ_OK;
        if (entered) /* queued calls may still read or write these buffers */
            (void)ec->be->ops->sync_done(ec->be);
        for (i = 0; i < EB_COUNT; ++i)
            ec->be->ops->free(ec->be, ec->buf[i].ptr);
        sbz_stage_free(ec->be, &ec->stages);
        if (ec->own_backend)
            ec->be->ops->destroy(ec->be); /* restores the caller's context itself */
        else if (entered)
            sbz_be_leave(ec->be);
    }
    free(ec->host_meta);
    free(ec);
}

const char *sbz_ectx_error(const sbz_ectx *ec)
{
    return ec ? ec->err : "NULL context";
}

uint32_t sbz_ectx_block_count(const sbz_ectx *ec)
{
    return ec ? ec->nblocks : 0;
}

uint32_t sbz_ectx_seq_stride(const sbz_ectx *ec)
{
    return ec ? ec->seq_stride : 0;
}

static int encode_args_valid(uint32_t elem_size, uint32_t block_bytes, uint64_t frame_bytes)
{
    if (elem_size != 1u && elem_size != 2u && elem_size != 4u && elem_size != 8u)
        return 0;
    if (block_bytes == 0u || (block_bytes % (8u * elem_size)) != 0u || block_bytes > (1u << 27))
        return 0;
    if (frame_bytes % elem_size != 0u)
        return 0;
    return 1;
}

/* The argument encode_args_valid refused, by name. */
static int encode_args_fail(sbz_ectx *ec, uint32_t elem_size, uint32_t block_bytes,
                            uint64_t frame_bytes)
{
    if (elem_size != 1u && elem_size != 2u && elem_size != 4u && elem_size != 8u)
        return fail(ec, SBZ_ERR_ARGS, "elem_size %u is not 1, 2, 4 or 8", elem_size);
    if (block_bytes == 0u || (block_bytes % (8u * elem_size)) != 0u || block_bytes > (1u << 27))
        return fail(ec, SBZ_ERR_ARGS,
                    "block_bytes %u is not a nonzero multiple of 8 * elem_size (%u) up to 128 MiB",
                    block_bytes, 8u * elem_size);
    return fail(ec, SBZ_ERR_ARGS, "frame_bytes %llu is not a multiple of elem_size %u",
                (unsigned long long)frame_bytes, elem_size);
}

uint64_t sbz_bshuf_encode_bound(uint32_t elem_size, uint32_t block_bytes,
                                uint32_t nframes, uint64_t frame_bytes)
{
    uint64_t blocks, zbound, lbound, per, per_frame, hdr_tail;
    if (!encode_args_valid(elem_size, block_bytes, frame_bytes))
        return 0;
    if (nframes == 0u || frame_bytes == 0u)
        return 0;
    if (frame_bytes > UINT64_MAX - block_bytes)
        return 0;
    blocks = frame_bytes / block_bytes + 1u;
    zbound = (uint64_t)block_bytes + ((uint64_t)block_bytes >> 8u) +
             (block_bytes < (128u << 10u) ? (((128u << 10u) - block_bytes) >> 11u) : 0u);
    lbound = (uint64_t)block_bytes + (uint64_t)block_bytes / 255u + 16u;
    per = lbound > zbound ? lbound : zbound;
    per += 256u + 3u * ((uint64_t)block_bytes >> 17u);
    hdr_tail = 12u + 8u * (uint64_t)elem_size;
    if (blocks > (UINT64_MAX - hdr_tail) / (4u + per))
        return 0;
    per_frame = hdr_tail + blocks * (4u + per);
    if (per_frame > UINT64_MAX / nframes)
        return 0;
    return (uint64_t)nframes * per_frame;
}

static int validate_encode_geom(sbz_ectx *ec, uint32_t nframes, uint64_t frame_bytes,
                                uint32_t block_bytes, uint32_t max_subs,
                                uint64_t *out_total_bytes, uint32_t *out_bpf,
                                uint32_t *out_nblocks)
{
    uint64_t total_bytes_64, bpf_64, nblocks_64;
    if (nframes >= UINT32_MAX)
        return fail(ec, SBZ_ERR_LIMIT, "nframes %u exceeds limit", nframes);
    if (nframes > 0u && frame_bytes > (uint64_t)UINT32_MAX / nframes)
        return fail(ec, SBZ_ERR_LIMIT, "total_bytes exceeds 4 GiB");
    total_bytes_64 = (uint64_t)nframes * frame_bytes;
    bpf_64 = (frame_bytes + (uint64_t)block_bytes - 1u) / block_bytes;
    nblocks_64 = (uint64_t)nframes * bpf_64;
    if (nblocks_64 == 0u || nblocks_64 >= 0x7fff0000ull)
        return fail(ec, SBZ_ERR_LIMIT, "nblocks %llu exceeds limit",
                    (unsigned long long)nblocks_64);
    if (max_subs > 0u && nblocks_64 > (uint64_t)UINT32_MAX / max_subs)
        return fail(ec, SBZ_ERR_LIMIT, "nblocks * max_subs exceeds 32-bit limit");
    *out_total_bytes = total_bytes_64;
    *out_bpf = (uint32_t)bpf_64;
    *out_nblocks = (uint32_t)nblocks_64;
    return SBZ_OK;
}

/* in_at, out_at: byte offset of frame 0 in the kernel's input and output buffers. */
static void fill_meta(sbz_enc_block_meta *meta, uint32_t nframes, uint64_t frame_bytes,
                      uint32_t block_bytes, uint32_t blocks_per_frame, uint32_t elem_size,
                      uint32_t in_at, uint32_t out_at)
{
    uint32_t f, j, idx = 0;
    for (f = 0; f < nframes; ++f) {
        for (j = 0; j < blocks_per_frame; ++j) {
            uint64_t off = (uint64_t)f * frame_bytes + (uint64_t)j * block_bytes;
            uint64_t rem = frame_bytes - (uint64_t)j * block_bytes;
            uint32_t blen = (uint32_t)(rem < block_bytes ? rem : block_bytes);
            uint32_t tail = blen % (8u * elem_size);
            uint32_t nb = blen - tail;
            sbz_enc_block_meta *m = &meta[idx++];
            m->in_byte_off = (uint32_t)off + in_at;
            m->out_byte_off = (uint32_t)off + out_at;
            m->block_bytes = nb;
            m->zero_from = 0;
            m->seq_count = 0;
            m->total_lits = 0;
            m->num_zstd_blocks = 0;
            m->flags = tail << 8u;
        }
    }
}

/* BitShuffleEncode: nblocks blocks of `src` (from src_bytes) into `dst`. With zz, its
 * variant that maps the elements first. */
static int launch_transpose(sbz_ectx *ec, uint32_t elem_size, uint32_t narrow, uint32_t nblocks,
                            sbz_devptr src, size_t src_bytes, sbz_devptr dst, size_t dst_bytes,
                            const sbz_zigzag *zz)
{
    const uint32_t centers = zz && zz->table ? nblocks : 1u;
    const char *bnames[] = { "inRaw", "inRaw32", "outTransposed", "outTransposed32", "inoutMeta",
                             "inBlockCenters" };
    const sbz_devptr bptrs[] = { src, src, dst, dst, ec->buf[EB_META].ptr,
                                 zz && zz->table ? zz->table : ec->buf[EB_CENTER].ptr };
    const size_t bbytes[] = { src_bytes, src_bytes, dst_bytes, dst_bytes, ec->buf[EB_META].bytes,
                              (size_t)centers * sizeof(sbz_block_center) };
    const char *snames[] = { "elemSize", "narrow", "numBlocks", "tgOffset", "centerCount" };
    const uint32_t svals[] = { elem_size, narrow, nblocks, 0u, centers };
    if (zz && !zz->table && sbz_fill_center(ec->be, ec->buf[EB_CENTER].ptr, zz->center) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "fill32 center: %s", ec->be->err);
    return launch_checked(ec, zz ? SBZK_BitShuffleEncodeZz : SBZK_BitShuffleEncode, nblocks, bnames,
                          bptrs, bbytes, zz ? 6 : 5, snames, svals, zz ? 5 : 4);
}

static int sbz_ectx_transpose_and_parse_device_impl(sbz_ectx *ec, uint64_t dev_src,
                                                    uint32_t nframes, uint64_t frame_bytes,
                                                    uint32_t elem_size, uint32_t block_bytes,
                                                    int codec, int narrow)
{
    uint64_t total_bytes_64;
    uint32_t blocks_per_frame, nblocks, plane, piece, max_pieces, seq_stride;
    int rc;

    if (!ec)
        return SBZ_ERR_ARGS;
    ec->err[0] = 0;
    if (!encode_args_valid(elem_size, block_bytes, frame_bytes))
        return encode_args_fail(ec, elem_size, block_bytes, frame_bytes);
    if (codec != SBZ_CODEC_LZ4 && codec != SBZ_CODEC_ZSTD)
        return fail(ec, SBZ_ERR_ARGS, "invalid codec %d", codec);

    if (nframes == 0u || frame_bytes == 0u) {
        ec->nblocks = 0;
        ec->seq_stride = 0;
            return SBZ_OK;
    }
    if (!dev_src)
        return fail(ec, SBZ_ERR_ARGS, "dev_src must be nonzero");

    plane = block_bytes / (8u * elem_size);
    piece = plane < ZSTD_BLOCKSIZE_MAX ? plane : ZSTD_BLOCKSIZE_MAX;
    max_pieces = (block_bytes + piece - 1u) / piece;
    if (max_pieces > ENC_MAX_PIECES)
        return fail(ec, SBZ_ERR_LIMIT, "max_pieces %u > %u", max_pieces, ENC_MAX_PIECES);

    rc = validate_encode_geom(ec, nframes, frame_bytes, block_bytes, 0u,
                              &total_bytes_64, &blocks_per_frame, &nblocks);
    if (rc != SBZ_OK)
        return rc;

    seq_stride = block_bytes / 4u + max_pieces + 2u;

    if ((rc = ensure_buf(ec, &ec->buf[EB_TRANSPOSED], (size_t)total_bytes_64)) != SBZ_OK)
        return rc;
    if ((rc = ensure_buf(ec, &ec->buf[EB_META], (size_t)nblocks * sizeof(sbz_enc_block_meta))) != SBZ_OK)
        return rc;
    if ((rc = ensure_buf(ec, &ec->buf[EB_SUB_META], sizeof(sbz_enc_sub_meta))) != SBZ_OK)
        return rc;
    if ((rc = ensure_buf(ec, &ec->buf[EB_SEQS], (size_t)nblocks * seq_stride * sizeof(sbz_enc_seq))) != SBZ_OK)
        return rc;

    if (nblocks > ec->host_meta_cap) {
        sbz_enc_block_meta *p = (sbz_enc_block_meta *)realloc(
            ec->host_meta, (size_t)nblocks * sizeof(sbz_enc_block_meta));
        if (!p)
            return fail(ec, SBZ_ERR_NOMEM, "host_meta alloc failed");
        ec->host_meta = p;
        ec->host_meta_cap = nblocks;
    }

    fill_meta(ec->host_meta, nframes, frame_bytes, block_bytes, blocks_per_frame, elem_size, 0u, 0u);

    if (ec->be->ops->upload(ec->be, ec->buf[EB_META].ptr, ec->host_meta,
                            (size_t)nblocks * sizeof(sbz_enc_block_meta)) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "upload meta: %s", ec->be->err);

    rc = launch_transpose(ec, elem_size, narrow ? 1u : 0u, nblocks, dev_src, (size_t)total_bytes_64,
                          ec->buf[EB_TRANSPOSED].ptr, ec->buf[EB_TRANSPOSED].bytes, NULL);
    if (rc != SBZ_OK)
        return rc;

    {
        const char *bnames[] = { "inTransposed", "inoutMeta", "outSeqs", "outSubMeta" };
        const sbz_devptr bptrs[] = { ec->buf[EB_TRANSPOSED].ptr, ec->buf[EB_META].ptr, ec->buf[EB_SEQS].ptr,
                                     ec->buf[EB_SUB_META].ptr };
        const size_t bbytes[] = { ec->buf[EB_TRANSPOSED].bytes, ec->buf[EB_META].bytes, ec->buf[EB_SEQS].bytes,
                                  ec->buf[EB_SUB_META].bytes };
        const char *snames[] = { "elemSize", "codec", "seqStride", "maxSubs", "numBlocks", "tgOffset" };
        const uint32_t svals[] = { elem_size, (uint32_t)codec, seq_stride, 0u, nblocks, 0u };
        rc = launch_checked(ec, SBZK_PacParse, nblocks,
                            bnames, bptrs, bbytes, 4, snames, svals, 6);
        if (rc != SBZ_OK)
            return rc;
    }

    if (ec->be->ops->sync(ec->be) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "sync: %s", ec->be->err);

    ec->nblocks = nblocks;
    ec->seq_stride = seq_stride;
    return SBZ_OK;
}

static int sbz_ectx_transpose_and_parse_impl(sbz_ectx *ec, const void *host_src,
                                             uint32_t nframes, uint64_t frame_bytes,
                                             uint32_t elem_size, uint32_t block_bytes,
                                             int codec, int narrow)
{
    uint64_t total_bytes_64;
    int rc;
    if (!ec)
        return SBZ_ERR_ARGS;
    if (nframes > 0u && frame_bytes > (uint64_t)UINT32_MAX / nframes)
        return fail(ec, SBZ_ERR_LIMIT, "total_bytes exceeds 4 GiB");
    total_bytes_64 = (uint64_t)nframes * frame_bytes;
    if (total_bytes_64 == 0)
        return sbz_ectx_transpose_and_parse_device(ec, 0, nframes, frame_bytes,
                                                   elem_size, block_bytes, codec, narrow);
    if (!host_src)
        return fail(ec, SBZ_ERR_ARGS, "NULL host_src");
    if ((rc = ensure_buf(ec, &ec->buf[EB_IN], (size_t)total_bytes_64)) != SBZ_OK)
        return rc;
    if (ec->be->ops->upload(ec->be, ec->buf[EB_IN].ptr, host_src, (size_t)total_bytes_64) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "upload src: %s", ec->be->err);
    return sbz_ectx_transpose_and_parse_device(ec, ec->buf[EB_IN].ptr, nframes, frame_bytes,
                                               elem_size, block_bytes, codec, narrow);
}

/* What one encode call needs: the geometry of its blocks and the bytes of each
 * device buffer (0: not used). */
typedef struct enc_layout {
    uint64_t total_bytes;
    uint32_t blocks_per_frame, nblocks;
    uint32_t max_subs, seq_stride, slot_stride, lit_scratch_stride;
    uint32_t ps_groups;
    size_t bytes[EB_COUNT];
} enc_layout;

/* ec may be NULL (no message then). */
static int encode_layout(sbz_ectx *ec, int codec, uint32_t elem_size, uint32_t block_bytes,
                         uint32_t nframes, uint64_t frame_bytes, enc_layout *l)
{
    uint32_t plane, piece, max_pieces;
    uint64_t bound;
    size_t nb;
    int rc;

    memset(l, 0, sizeof(*l));
    if (codec != SBZ_CODEC_LZ4 && codec != SBZ_CODEC_ZSTD && codec != SBZ_CODEC_BITSHUFFLE)
        return fail(ec, SBZ_ERR_ARGS, "invalid codec %d", codec);
    if (!encode_args_valid(elem_size, block_bytes, frame_bytes))
        return encode_args_fail(ec, elem_size, block_bytes, frame_bytes);
    if (nframes == 0u)
        return fail(ec, SBZ_ERR_ARGS, "nframes must be nonzero");
    if (frame_bytes == 0u)
        return fail(ec, SBZ_ERR_ARGS, "frame_bytes must be nonzero");

    if (codec == SBZ_CODEC_BITSHUFFLE) {
        rc = validate_encode_geom(ec, nframes, frame_bytes, block_bytes, 0u, &l->total_bytes,
                                  &l->blocks_per_frame, &l->nblocks);
        if (rc != SBZ_OK)
            return rc;
        l->bytes[EB_META] = (size_t)l->nblocks * sizeof(sbz_enc_block_meta);
        l->bytes[EB_OVERFLOW] = SBZ_ENC_OVF_RING * sizeof(uint32_t);
        l->bytes[EB_CENTER] = sizeof(sbz_block_center);
        return SBZ_OK;
    }

    plane = block_bytes / (8u * elem_size);
    piece = plane < ZSTD_BLOCKSIZE_MAX ? plane : ZSTD_BLOCKSIZE_MAX;
    max_pieces = (block_bytes + piece - 1u) / piece;
    if (max_pieces > ENC_MAX_PIECES)
        return fail(ec, SBZ_ERR_LIMIT, "max_pieces %u > %u", max_pieces, ENC_MAX_PIECES);
    l->seq_stride = block_bytes / 4u + max_pieces + 2u;
    if (codec == SBZ_CODEC_ZSTD) {
        l->max_subs = max_pieces;
        l->slot_stride = block_bytes + l->max_subs * 256u + 256u;
        l->lit_scratch_stride = block_bytes;
    } else {
        l->slot_stride = block_bytes + block_bytes / 255u + 16u;
    }
    rc = validate_encode_geom(ec, nframes, frame_bytes, block_bytes, l->max_subs, &l->total_bytes,
                              &l->blocks_per_frame, &l->nblocks);
    if (rc != SBZ_OK)
        return rc;
    bound = sbz_bshuf_encode_bound(elem_size, block_bytes, nframes, frame_bytes);
    if (bound == 0u || bound > (uint64_t)UINT32_MAX)
        return fail(ec, SBZ_ERR_LIMIT, "encoded output bound exceeds 4 GiB");
    {
        const uint32_t ps_tg = sbz_kernel_table[SBZK_PrefixSum].block_x;
        const size_t subs = l->max_subs ? (size_t)l->nblocks * l->max_subs : 1u;
        l->ps_groups = (l->nblocks + ps_tg - 1u) / ps_tg;
        nb = (size_t)l->nblocks;
        l->bytes[EB_TRANSPOSED] = (size_t)l->total_bytes;
        l->bytes[EB_META] = nb * sizeof(sbz_enc_block_meta);
        l->bytes[EB_SUB_META] = subs * sizeof(sbz_enc_sub_meta);
        l->bytes[EB_SEQS] = nb * l->seq_stride * sizeof(sbz_enc_seq);
        l->bytes[EB_LIT_SCRATCH] = nb * l->lit_scratch_stride;
        l->bytes[EB_SLOTS] = nb * l->slot_stride;
        l->bytes[EB_SUB_SIZES] = subs * sizeof(uint32_t);
        l->bytes[EB_BLK_SIZES] = nb * sizeof(uint32_t);
        l->bytes[EB_BLK_OFFS] = nb * sizeof(uint32_t);
        l->bytes[EB_LOOKBACK] = (size_t)l->ps_groups * sizeof(uint32_t);
        l->bytes[EB_OVERFLOW] = SBZ_ENC_OVF_RING * sizeof(uint32_t);
        l->bytes[EB_DUMMY_ARGS] = sizeof(uint32_t);
        l->bytes[EB_DUMMY_CNT] = 88u;
        l->bytes[EB_DUMMY_OFFS] = ((size_t)nframes + 1u) * sizeof(uint64_t);
        l->bytes[EB_CENTER] = sizeof(sbz_block_center);
    }
    return SBZ_OK;
}

int sbz_zigzag_check(const sbz_zigzag *zz, uint32_t elem_size)
{
    if (zz->table)
        return (zz->table & 7u) ? SBZ_ERR_ARGS : SBZ_OK;
    return elem_size < 8u && (zz->center >> (8u * elem_size)) != 0u ? SBZ_ERR_ARGS : SBZ_OK;
}

int sbz_fill_center(sbz_backend *be, sbz_devptr at, uint64_t center)
{
    int rc = be->ops->fill32(be, at, (uint32_t)center, 1u);
    if (rc == SBZ_OK)
        rc = be->ops->fill32(be, at + 4u, (uint32_t)(center >> 32u), 1u);
    if (rc == SBZ_OK)
        rc = be->ops->fill32(be, at + 8u, 1u, 1u);
    if (rc == SBZ_OK)
        rc = be->ops->fill32(be, at + 12u, 0u, 1u);
    return rc;
}

uint32_t sbz_default_block_bytes(uint32_t elem_size)
{
    uint32_t n = 8192u / elem_size; /* BSHUF_TARGET_BLOCK_SIZE_B, in elements */
    n -= n % 8u;                    /* BSHUF_BLOCKED_MULT */
    return (n < 128u ? 128u : n) * elem_size; /* BSHUF_MIN_RECOMMEND_BLOCK */
}

uint64_t sbz_bshuf_encode_scratch_bytes(uint32_t elem_size, uint32_t block_bytes,
                                        uint32_t nframes, uint64_t frame_bytes, int codec)
{
    enc_layout l;
    uint64_t sum = 0;
    int i;
    if (codec == SBZ_CODEC_BITSHUFFLE && block_bytes == 0u && elem_size >= 1u && elem_size <= 8u)
        block_bytes = sbz_default_block_bytes(elem_size);
    if (encode_layout(NULL, codec, elem_size, block_bytes, nframes, frame_bytes, &l) != SBZ_OK)
        return 0;
    for (i = 0; i < EB_COUNT; ++i)
        sum += l.bytes[i];
    return sum;
}

/* The compressing stages, behind the transpose's input upload. */
static int queue_compress(sbz_ectx *ec, int codec, const enc_layout *l, uint32_t elem_size,
                          uint32_t block_bytes, uint32_t nframes, uint64_t frame_bytes,
                          sbz_devptr src, size_t src_bytes, sbz_devptr dst, uint64_t dst_capacity,
                          sbz_devptr offs_ptr, uint32_t narrow, const sbz_zigzag *zz)
{
    const uint32_t nblocks = l->nblocks, blocks_per_frame = l->blocks_per_frame;
    const uint32_t max_subs = l->max_subs, seq_stride = l->seq_stride;
    const uint32_t slot_stride = l->slot_stride, lit_scratch_stride = l->lit_scratch_stride;
    const uint32_t ps_groups = l->ps_groups;
    const size_t offs_bytes = ((size_t)nframes + 1u) * sizeof(uint64_t);
    const sbz_devptr ovf_ptr =
        ec->buf[EB_OVERFLOW].ptr + (sbz_devptr)(ec->call_seq % SBZ_ENC_OVF_RING) * 4u;
    int rc;

    /* 1. BitShuffleEncode */
    rc = launch_transpose(ec, elem_size, narrow, nblocks, src, src_bytes,
                          ec->buf[EB_TRANSPOSED].ptr, ec->buf[EB_TRANSPOSED].bytes, zz);
    if (rc != SBZ_OK)
        return rc;

    /* 2. PacParse */
    {
        const char *bnames[] = { "inTransposed", "inoutMeta", "outSeqs", "outSubMeta" };
        const sbz_devptr bptrs[] = { ec->buf[EB_TRANSPOSED].ptr, ec->buf[EB_META].ptr, ec->buf[EB_SEQS].ptr,
                                     ec->buf[EB_SUB_META].ptr };
        const size_t bbytes[] = { ec->buf[EB_TRANSPOSED].bytes, ec->buf[EB_META].bytes, ec->buf[EB_SEQS].bytes,
                                  ec->buf[EB_SUB_META].bytes };
        const char *snames[] = { "elemSize", "codec", "seqStride", "maxSubs", "numBlocks", "tgOffset" };
        const uint32_t svals[] = { elem_size, (uint32_t)codec, seq_stride, max_subs, nblocks, 0u };
        rc = launch_checked(ec, SBZK_PacParse, nblocks,
                            bnames, bptrs, bbytes, 4, snames, svals, 6);
        if (rc != SBZ_OK)
            return rc;
    }

    /* 3. Block encoder */
    if (codec == SBZ_CODEC_ZSTD) {
        if (ec->be->ops->fill32(ec->be, ec->buf[EB_BLK_SIZES].ptr, 0u, nblocks) != SBZ_OK)
            return fail(ec, SBZ_ERR_BACKEND, "fill32 blk_sizes: %s", ec->be->err);
        if (ec->be->ops->fill32(ec->be, ec->buf[EB_BLK_OFFS].ptr, 0u, nblocks) != SBZ_OK)
            return fail(ec, SBZ_ERR_BACKEND, "fill32 blk_offs: %s", ec->be->err);
        const char *bnames[] = { "inTransposed", "inMeta", "inSubMeta", "inoutSeqs",
                                 "inoutLitScratch", "outSlots", "outSubSizes",
                                 "outBlockSizes", "outRecSizes" };
        const sbz_devptr bptrs[] = { ec->buf[EB_TRANSPOSED].ptr, ec->buf[EB_META].ptr, ec->buf[EB_SUB_META].ptr,
                                     ec->buf[EB_SEQS].ptr, ec->buf[EB_LIT_SCRATCH].ptr, ec->buf[EB_SLOTS].ptr,
                                     ec->buf[EB_SUB_SIZES].ptr, ec->buf[EB_BLK_SIZES].ptr, ec->buf[EB_BLK_OFFS].ptr };
        const size_t bbytes[] = { ec->buf[EB_TRANSPOSED].bytes, ec->buf[EB_META].bytes, ec->buf[EB_SUB_META].bytes,
                                  ec->buf[EB_SEQS].bytes, ec->buf[EB_LIT_SCRATCH].bytes, ec->buf[EB_SLOTS].bytes,
                                  ec->buf[EB_SUB_SIZES].bytes, ec->buf[EB_BLK_SIZES].bytes, ec->buf[EB_BLK_OFFS].bytes };
        const char *snames[] = { "elemSize", "seqStride", "slotStride", "litScratchStride",
                                 "blocksPerFrame", "maxSubs", "numBlocks", "tgOffset" };
        const uint32_t svals[] = { elem_size, seq_stride, slot_stride, lit_scratch_stride,
                                   blocks_per_frame, max_subs, nblocks, 0u };
        rc = launch_checked(ec, SBZK_ZstdEncodeBlocks, nblocks * max_subs,
                            bnames, bptrs, bbytes, 9, snames, svals, 8);
        if (rc != SBZ_OK)
            return rc;
    } else {
        const char *bnames[] = { "inTransposed", "inMeta", "inSeqs",
                                 "outSlots", "outBlockSizes", "outRecSizes" };
        const sbz_devptr bptrs[] = { ec->buf[EB_TRANSPOSED].ptr, ec->buf[EB_META].ptr, ec->buf[EB_SEQS].ptr,
                                     ec->buf[EB_SLOTS].ptr, ec->buf[EB_BLK_SIZES].ptr, ec->buf[EB_BLK_OFFS].ptr };
        const size_t bbytes[] = { ec->buf[EB_TRANSPOSED].bytes, ec->buf[EB_META].bytes, ec->buf[EB_SEQS].bytes,
                                  ec->buf[EB_SLOTS].bytes, ec->buf[EB_BLK_SIZES].bytes, ec->buf[EB_BLK_OFFS].bytes };
        const char *snames[] = { "seqStride", "slotStride", "blocksPerFrame", "numBlocks", "tgOffset" };
        const uint32_t svals[] = { seq_stride, slot_stride, blocks_per_frame, nblocks, 0u };
        rc = launch_checked(ec, SBZK_Lz4EncodeBlocks, nblocks,
                            bnames, bptrs, bbytes, 6, snames, svals, 5);
        if (rc != SBZ_OK)
            return rc;
    }

    /* 4. PrefixSum over outRecSizes -> exclusive byte offsets */
    if (ec->be->ops->fill32(ec->be, ec->buf[EB_LOOKBACK].ptr, 0u, ps_groups) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "fill32 lookback: %s", ec->be->err);
    {
        const char *bnames[] = { "inoutInCountsOutPrefix", "inoutInCountsOutPrefixLookback",
                                 "inDispatchArgs", "inCounters" };
        const sbz_devptr bptrs[] = { ec->buf[EB_BLK_OFFS].ptr, ec->buf[EB_LOOKBACK].ptr,
                                     ec->buf[EB_DUMMY_ARGS].ptr, ec->buf[EB_DUMMY_CNT].ptr };
        const size_t bbytes[] = { ec->buf[EB_BLK_OFFS].bytes, ec->buf[EB_LOOKBACK].bytes,
                                  ec->buf[EB_DUMMY_ARGS].bytes, ec->buf[EB_DUMMY_CNT].bytes };
        const char *snames[] = { "tgOffset", "workItemCount", "outputInclusive" };
        const uint32_t svals[] = { 0u, nblocks, 0u };
        rc = launch_checked(ec, SBZK_PrefixSum, ps_groups,
                            bnames, bptrs, bbytes, 4, snames, svals, 3);
        if (rc != SBZ_OK)
            return rc;
    }

    /* 5. ChunkCompact */
    if (ec->be->ops->fill32(ec->be, ovf_ptr, 0u, 1u) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "fill32 overflow: %s", ec->be->err);
    {
        const char *bnames[] = { "inSlots", "inTransposed", "inMeta", "inSubMeta", "inSubSizes",
                                 "inBlockSizes", "inBlockOffs",
                                 "outDst", "outChunkOffs", "outOverflow" };
        const sbz_devptr bptrs[] = { ec->buf[EB_SLOTS].ptr, ec->buf[EB_TRANSPOSED].ptr, ec->buf[EB_META].ptr,
                                     ec->buf[EB_SUB_META].ptr, ec->buf[EB_SUB_SIZES].ptr,
                                     ec->buf[EB_BLK_SIZES].ptr, ec->buf[EB_BLK_OFFS].ptr,
                                     dst, offs_ptr, ovf_ptr };
        const size_t bbytes[] = { ec->buf[EB_SLOTS].bytes, ec->buf[EB_TRANSPOSED].bytes, ec->buf[EB_META].bytes,
                                  ec->buf[EB_SUB_META].bytes, ec->buf[EB_SUB_SIZES].bytes,
                                  ec->buf[EB_BLK_SIZES].bytes, ec->buf[EB_BLK_OFFS].bytes,
                                  (size_t)dst_capacity, offs_bytes, sizeof(uint32_t) };
        const char *snames[] = { "slotStride", "blocksPerFrame", "nframes",
                                 "frameBytesLo", "frameBytesHi", "blockBytesArg",
                                 "dstCapLo", "dstCapHi", "maxSubs", "numBlocks", "tgOffset" };
        const uint32_t svals[] = {
            slot_stride, blocks_per_frame, nframes,
            (uint32_t)(frame_bytes & 0xffffffffu), (uint32_t)(frame_bytes >> 32u), block_bytes,
            (uint32_t)(dst_capacity & 0xffffffffu), (uint32_t)(dst_capacity >> 32u), max_subs, nblocks, 0u
        };
        rc = launch_checked(ec, SBZK_ChunkCompact, nblocks,
                            bnames, bptrs, bbytes, 10, snames, svals, 11);
        if (rc != SBZ_OK)
            return rc;
    }

    return SBZ_OK;
}

/* Queue one encode on `stream`, behind the context's previous call. Waits for the GPU
 * only when a device buffer must grow, when SBZ_ENC_OVF_RING calls have not been
 * waited for, or when every staging slot is in flight. */
static int encode_device_impl(sbz_ectx *ec, int codec, uint32_t elem_size, uint32_t block_bytes,
                              uint64_t dev_src, uint32_t nframes, uint64_t frame_bytes,
                              uint64_t dev_dst, uint64_t dst_capacity, uint64_t dev_chunk_offs,
                              void *stream, uint32_t flags, const sbz_zigzag *zz)
{
    const int raw = codec == SBZ_CODEC_BITSHUFFLE;
    const uint32_t narrow = (flags & SBZ_ENC_WIDE) || raw ? 0u : 1u;
    /* the kernels read (and, for `raw`, write) words where the block offsets allow it:
     * bind the buffers from the word below an unaligned address */
    const uint32_t in_at = (uint32_t)(dev_src & 3u), out_at = raw ? (uint32_t)(dev_dst & 3u) : 0u;
    enc_layout l;
    size_t meta_bytes, offs_bytes;
    int rc, rc2, slot, k;
    uint8_t *stg;

    ec->err[0] = 0;
    if (raw && block_bytes == 0u && elem_size >= 1u && elem_size <= 8u)
        block_bytes = sbz_default_block_bytes(elem_size);
    if ((rc = encode_layout(ec, codec, elem_size, block_bytes, nframes, frame_bytes, &l)) != SBZ_OK)
        return rc;
    if (!dev_src || !dev_dst)
        return fail(ec, SBZ_ERR_ARGS, "dev_src and dev_dst must be nonzero");
    if (dev_chunk_offs & 7u)
        return fail(ec, SBZ_ERR_ARGS, "dev_chunk_offs is not aligned to a uint64");
    if (zz && (rc = sbz_zigzag_check(zz, elem_size)) != SBZ_OK)
        return fail(ec, rc, "%s", zz->table ? "dev_centers is not aligned to 8 bytes"
                                            : "center does not fit an element");
    if (l.total_bytes + 3u > (uint64_t)UINT32_MAX)
        return fail(ec, SBZ_ERR_LIMIT, "total_bytes exceeds 4 GiB");
    if (raw && dst_capacity < l.total_bytes) /* the size is known: no need to run it */
        return fail(ec, SBZ_ERR_LIMIT, "dst_capacity %llu < %llu bytes of uncompressed chunks",
                    (unsigned long long)dst_capacity, (unsigned long long)l.total_bytes);
    if (dev_chunk_offs)
        l.bytes[EB_DUMMY_OFFS] = 0;

    if (ec->unchecked >= SBZ_ENC_OVF_RING) {
        if (ec->be->ops->sync_done(ec->be) != SBZ_OK)
            return fail(ec, SBZ_ERR_BACKEND, "sync_done: %s", ec->be->err);
        if ((rc = check_overflow_words(ec)) != SBZ_OK)
            return rc;
    }
    if (ec->be->ops->set_stream(ec->be, stream, 0) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "set_stream: %s", ec->be->err);
    if (ec->be->ops->wait_prev(ec->be) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "wait_prev: %s", ec->be->err);
    for (k = 0; k < EB_COUNT; ++k)
        if (l.bytes[k] && (rc = ensure_buf(ec, &ec->buf[k], l.bytes[k])) != SBZ_OK)
            return rc;

    /* the block table and, when they are known here, the chunk offsets */
    meta_bytes = (size_t)l.nblocks * sizeof(sbz_enc_block_meta);
    offs_bytes = raw && dev_chunk_offs ? ((size_t)nframes + 1u) * sizeof(uint64_t) : 0u;
    rc = sbz_stage_take(ec->be, &ec->stages, SBZ_STAGE_SLOTS, meta_bytes + offs_bytes, &slot);
    if (rc != SBZ_OK)
        return fail(ec, rc, "staging memory (%zu bytes): %s", meta_bytes + offs_bytes, ec->be->err);
    stg = ec->stages.mem[slot];
    fill_meta((sbz_enc_block_meta *)(void *)stg, nframes, frame_bytes, block_bytes,
              l.blocks_per_frame, elem_size, in_at, out_at);
    rc = ec->be->ops->upload(ec->be, ec->buf[EB_META].ptr, stg, meta_bytes);
    if (rc == SBZ_OK && offs_bytes) {
        uint64_t *offs = (uint64_t *)(void *)(stg + meta_bytes);
        uint32_t i;
        for (i = 0; i <= nframes; ++i)
            offs[i] = (uint64_t)i * frame_bytes;
        rc = ec->be->ops->upload(ec->be, dev_chunk_offs, offs, offs_bytes);
    }
    if (rc != SBZ_OK) {
        rc = fail(ec, SBZ_ERR_BACKEND, "upload the block table: %s", ec->be->err);
    } else if (raw) {
        const sbz_devptr ovf =
            ec->buf[EB_OVERFLOW].ptr + (sbz_devptr)(ec->call_seq % SBZ_ENC_OVF_RING) * 4u;
        rc = launch_transpose(ec, elem_size, narrow, l.nblocks, dev_src - in_at,
                              (size_t)l.total_bytes + in_at, dev_dst - out_at,
                              (size_t)l.total_bytes + out_at, zz);
        if (rc == SBZ_OK && ec->be->ops->fill32(ec->be, ovf, 0u, 1u) != SBZ_OK)
            rc = fail(ec, SBZ_ERR_BACKEND, "fill32 overflow: %s", ec->be->err);
    } else {
        rc = queue_compress(ec, codec, &l, elem_size, block_bytes, nframes, frame_bytes,
                            dev_src - in_at, (size_t)l.total_bytes + in_at, dev_dst, dst_capacity,
                            dev_chunk_offs ? dev_chunk_offs : ec->buf[EB_DUMMY_OFFS].ptr, narrow,
                            zz);
    }
    if (rc == SBZ_OK) {
        ec->call_seq++; /* this call's overflow word is now queued to be written */
        ec->unchecked++;
        ec->nblocks = l.nblocks;
        ec->seq_stride = l.seq_stride;
    }
    /* also after a failure: what was queued still reads the slot and the buffers */
    rc2 = ec->be->ops->record_slot(ec->be, SBZ_STAGE_SLOTS + slot);
    if (rc2 == SBZ_OK)
        rc2 = ec->be->ops->record_done(ec->be);
    if (rc == SBZ_OK && rc2 != SBZ_OK)
        rc = fail(ec, SBZ_ERR_BACKEND, "record the call's events: %s", ec->be->err);
    return rc;
}

static int sbz_ectx_wait_encode_impl(sbz_ectx *ec)
{
    uint32_t ov = 0u;
    if (!ec)
        return SBZ_ERR_ARGS;
    if (ec->be->ops->sync_done(ec->be) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "sync_done: %s", ec->be->err);
    if (check_overflow_words(ec) != SBZ_OK)
        return SBZ_ERR_BACKEND;
    if (ec->ovf_call != 0u) {
        ov = ec->ovf_call;
        ec->ovf_call = 0u;
        return fail(ec, SBZ_ERR_LIMIT,
                    "dst_capacity too small for compressed chunks (encode call %u since the "
                    "last wait)", ov);
    }
    return SBZ_OK;
}

static int sbz_ectx_read_buffer_impl(sbz_ectx *ec, const char *name, void *dst, size_t *bytes)
{
    const sbz_ebuf *b = NULL;
    if (!ec || !name || !bytes)
        return SBZ_ERR_ARGS;
    if (strcmp(name, "Transposed") == 0)
        b = &ec->buf[EB_TRANSPOSED];
    else if (strcmp(name, "BlockMeta") == 0)
        b = &ec->buf[EB_META];
    else if (strcmp(name, "Sequences") == 0)
        b = &ec->buf[EB_SEQS];
    else
        return fail(ec, SBZ_ERR_ARGS, "unknown encode buffer %s", name);

    if (!dst) {
        *bytes = b->bytes;
        return SBZ_OK;
    }
    if (*bytes < b->bytes)
        return fail(ec, SBZ_ERR_ARGS, "buffer %s needs %zu bytes, got %zu", name, b->bytes, *bytes);
    *bytes = b->bytes;
    if (b->bytes == 0)
        return SBZ_OK;
    if (ec->be->ops->download(ec->be, dst, b->ptr, b->bytes) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "download %s: %s", name, ec->be->err);
    return SBZ_OK;
}

/* ---- exported entry points: the context bracket (sbz_backend.h) around
 * the implementations above, so the caller's CUDA context is current again on
 * every return. Calls between them nest (only the outermost pair switches). */

int sbz_ectx_transpose_and_parse_device(sbz_ectx *ec, uint64_t dev_src,
                                        uint32_t nframes, uint64_t frame_bytes,
                                        uint32_t elem_size, uint32_t block_bytes,
                                        int codec, int narrow)
{
    int rc;
    if (!ec)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(ec->be)) != SBZ_OK)
        return fail(ec, rc, "%s", ec->be->err);
    rc = sbz_ectx_transpose_and_parse_device_impl(ec, dev_src, nframes, frame_bytes, elem_size,
                                                  block_bytes, codec, narrow);
    sbz_be_leave(ec->be);
    return rc;
}

int sbz_ectx_transpose_and_parse(sbz_ectx *ec, const void *host_src,
                                 uint32_t nframes, uint64_t frame_bytes,
                                 uint32_t elem_size, uint32_t block_bytes,
                                 int codec, int narrow)
{
    int rc;
    if (!ec)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(ec->be)) != SBZ_OK)
        return fail(ec, rc, "%s", ec->be->err);
    rc = sbz_ectx_transpose_and_parse_impl(ec, host_src, nframes, frame_bytes, elem_size,
                                           block_bytes, codec, narrow);
    sbz_be_leave(ec->be);
    return rc;
}

int sbz_ectx_encode_device_async(sbz_ectx *ec, int codec, uint32_t elem_size, uint32_t block_bytes,
                                 uint64_t dev_src, uint32_t nframes, uint64_t frame_bytes,
                                 uint64_t dev_dst, uint64_t dst_capacity, uint64_t dev_chunk_offs,
                                 void *stream, uint32_t flags, const sbz_zigzag *zz)
{
    int rc;
    if (!ec)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(ec->be)) != SBZ_OK)
        return fail(ec, rc, "%s", ec->be->err);
    rc = encode_device_impl(ec, codec, elem_size, block_bytes, dev_src, nframes, frame_bytes,
                            dev_dst, dst_capacity, dev_chunk_offs, stream, flags, zz);
    sbz_be_leave(ec->be);
    return rc;
}

int sbz_ectx_wait_encode(sbz_ectx *ec)
{
    int rc;
    if (!ec)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(ec->be)) != SBZ_OK)
        return fail(ec, rc, "%s", ec->be->err);
    rc = sbz_ectx_wait_encode_impl(ec);
    sbz_be_leave(ec->be);
    return rc;
}

int sbz_ectx_read_buffer(sbz_ectx *ec, const char *name, void *dst, size_t *bytes)
{
    int rc;
    if (!ec)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(ec->be)) != SBZ_OK)
        return fail(ec, rc, "%s", ec->be->err);
    rc = sbz_ectx_read_buffer_impl(ec, name, dst, bytes);
    sbz_be_leave(ec->be);
    return rc;
}
