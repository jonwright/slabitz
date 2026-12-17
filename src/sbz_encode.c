/* Host driver for GPU bitshuffle compression (bitshuffle-LZ4 and bitshuffle-zstd). */
#include "sbz_encode.h"
#include "sbz_kernels.h"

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

struct sbz_ectx {
    sbz_backend *be;
    int own_backend;
    sbz_ebuf dev_in;
    sbz_ebuf dev_transposed;
    sbz_ebuf dev_meta;
    sbz_ebuf dev_sub_meta;
    sbz_ebuf dev_seqs;
    sbz_ebuf dev_lit_scratch;
    sbz_ebuf dev_slots;
    sbz_ebuf dev_sub_sizes;
    sbz_ebuf dev_blk_sizes;
    sbz_ebuf dev_blk_offs;
    sbz_ebuf dev_lookback;
    sbz_ebuf dev_overflow;
    sbz_ebuf dev_dummy_args;
    sbz_ebuf dev_dummy_cnt;
    sbz_ebuf dev_dummy_offs;
    sbz_enc_block_meta *host_meta;
    size_t host_meta_cap;
    uint8_t *stage[4];
    size_t stage_cap[4];
    int stage_slot;
    uint32_t queued_since_sync;
    /* one overflow word per call in a ring of SBZ_ENC_OVF_RING (dev_overflow),
     * so a later queued call cannot clear an earlier call's overflow. `unchecked`
     * calls since the last check, the newest being call `call_seq - 1`; a found
     * overflow is kept (ovf_call, 1-based) until sbz_ectx_wait_encode reports it. */
    uint32_t call_seq, unchecked, ovf_call;
    uint32_t nblocks;
    uint32_t seq_stride;
    size_t total_bytes;
    /* SLABITZ_ENC_NARROW, read by sbz_ectx_create: 0 turns off narrow mode, in
     * which BitShuffleEncode transposes only the low bytes that are nonzero
     * somewhere in the block; default 1 */
    uint32_t narrow;
    char err[320];
};

static int fail(sbz_ectx *ec, int code, const char *fmt, ...) SBZ_PRINTF(3, 4);
static int fail(sbz_ectx *ec, int code, const char *fmt, ...)
{
    va_list ap;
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
    if (ec->unchecked == 0u || !ec->dev_overflow.ptr)
        return SBZ_OK;
    if (ec->be->ops->set_stream(ec->be, NULL, 1) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "set_stream: %s", ec->be->err);
    if (ec->be->ops->download(ec->be, w, ec->dev_overflow.ptr, sizeof(w)) != SBZ_OK)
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
            ec->queued_since_sync = 0u;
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

static int ensure_stage(sbz_ectx *ec, int slot, size_t bytes, void **out)
{
    size_t want = bytes ? bytes : 4;
    int rc;
    if (want > ec->stage_cap[slot]) {
        if (ec->stage[slot]) {
            if (ec->be->ops->sync_done(ec->be) != SBZ_OK)
                return fail(ec, SBZ_ERR_BACKEND, "sync_done: %s", ec->be->err);
            ec->queued_since_sync = 0u;
            ec->be->ops->host_free(ec->be, ec->stage[slot]);
            ec->stage[slot] = NULL;
            ec->stage_cap[slot] = 0;
        }
        rc = ec->be->ops->host_alloc(ec->be, want, (void **)&ec->stage[slot]);
        if (rc != SBZ_OK)
            return fail(ec, rc, "host_alloc %zu: %s", want, ec->be->err);
        ec->stage_cap[slot] = want;
    }
    *out = ec->stage[slot];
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
    ec->narrow = sbz_env_int("SLABITZ_ENC_NARROW", 1) == 0 ? 0u : 1u;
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
        if (ec->dev_in.ptr) ec->be->ops->free(ec->be, ec->dev_in.ptr);
        if (ec->dev_transposed.ptr) ec->be->ops->free(ec->be, ec->dev_transposed.ptr);
        if (ec->dev_meta.ptr) ec->be->ops->free(ec->be, ec->dev_meta.ptr);
        if (ec->dev_sub_meta.ptr) ec->be->ops->free(ec->be, ec->dev_sub_meta.ptr);
        if (ec->dev_seqs.ptr) ec->be->ops->free(ec->be, ec->dev_seqs.ptr);
        if (ec->dev_lit_scratch.ptr) ec->be->ops->free(ec->be, ec->dev_lit_scratch.ptr);
        if (ec->dev_slots.ptr) ec->be->ops->free(ec->be, ec->dev_slots.ptr);
        if (ec->dev_sub_sizes.ptr) ec->be->ops->free(ec->be, ec->dev_sub_sizes.ptr);
        if (ec->dev_blk_sizes.ptr) ec->be->ops->free(ec->be, ec->dev_blk_sizes.ptr);
        if (ec->dev_blk_offs.ptr) ec->be->ops->free(ec->be, ec->dev_blk_offs.ptr);
        if (ec->dev_lookback.ptr) ec->be->ops->free(ec->be, ec->dev_lookback.ptr);
        if (ec->dev_overflow.ptr) ec->be->ops->free(ec->be, ec->dev_overflow.ptr);
        if (ec->dev_dummy_args.ptr) ec->be->ops->free(ec->be, ec->dev_dummy_args.ptr);
        if (ec->dev_dummy_cnt.ptr) ec->be->ops->free(ec->be, ec->dev_dummy_cnt.ptr);
        if (ec->dev_dummy_offs.ptr) ec->be->ops->free(ec->be, ec->dev_dummy_offs.ptr);
        for (i = 0; i < 4; ++i) {
            if (ec->stage[i])
                ec->be->ops->host_free(ec->be, ec->stage[i]);
        }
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

static void fill_meta(sbz_enc_block_meta *meta, uint32_t nframes, uint64_t frame_bytes,
                      uint32_t block_bytes, uint32_t blocks_per_frame, uint32_t elem_size)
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
            m->in_byte_off = (uint32_t)off;
            m->out_byte_off = (uint32_t)off;
            m->block_bytes = nb;
            m->zero_from = 0;
            m->seq_count = 0;
            m->total_lits = 0;
            m->num_zstd_blocks = 0;
            m->flags = tail << 8u;
        }
    }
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
        ec->total_bytes = 0;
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

    if ((rc = ensure_buf(ec, &ec->dev_transposed, (size_t)total_bytes_64)) != SBZ_OK)
        return rc;
    if ((rc = ensure_buf(ec, &ec->dev_meta, (size_t)nblocks * sizeof(sbz_enc_block_meta))) != SBZ_OK)
        return rc;
    if ((rc = ensure_buf(ec, &ec->dev_sub_meta, sizeof(sbz_enc_sub_meta))) != SBZ_OK)
        return rc;
    if ((rc = ensure_buf(ec, &ec->dev_seqs, (size_t)nblocks * seq_stride * sizeof(sbz_enc_seq))) != SBZ_OK)
        return rc;

    if (nblocks > ec->host_meta_cap) {
        sbz_enc_block_meta *p = (sbz_enc_block_meta *)realloc(
            ec->host_meta, (size_t)nblocks * sizeof(sbz_enc_block_meta));
        if (!p)
            return fail(ec, SBZ_ERR_NOMEM, "host_meta alloc failed");
        ec->host_meta = p;
        ec->host_meta_cap = nblocks;
    }

    fill_meta(ec->host_meta, nframes, frame_bytes, block_bytes, blocks_per_frame, elem_size);

    if (ec->be->ops->upload(ec->be, ec->dev_meta.ptr, ec->host_meta,
                            (size_t)nblocks * sizeof(sbz_enc_block_meta)) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "upload meta: %s", ec->be->err);

    {
        const char *bnames[] = { "inRaw", "inRaw32", "outTransposed", "outTransposed32", "inoutMeta" };
        const sbz_devptr bptrs[] = { dev_src, dev_src, ec->dev_transposed.ptr, ec->dev_transposed.ptr, ec->dev_meta.ptr };
        const size_t bbytes[] = { (size_t)total_bytes_64, (size_t)total_bytes_64,
                                  ec->dev_transposed.bytes, ec->dev_transposed.bytes, ec->dev_meta.bytes };
        const char *snames[] = { "elemSize", "narrow", "numBlocks", "tgOffset" };
        const uint32_t svals[] = { elem_size, narrow ? 1u : 0u, nblocks, 0u };
        rc = launch_checked(ec, SBZK_BitShuffleEncode, nblocks,
                            bnames, bptrs, bbytes, 5, snames, svals, 4);
        if (rc != SBZ_OK)
            return rc;
    }

    {
        const char *bnames[] = { "inTransposed", "inoutMeta", "outSeqs", "outSubMeta" };
        const sbz_devptr bptrs[] = { ec->dev_transposed.ptr, ec->dev_meta.ptr, ec->dev_seqs.ptr,
                                     ec->dev_sub_meta.ptr };
        const size_t bbytes[] = { ec->dev_transposed.bytes, ec->dev_meta.bytes, ec->dev_seqs.bytes,
                                  ec->dev_sub_meta.bytes };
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
    ec->total_bytes = (size_t)total_bytes_64;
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
    if ((rc = ensure_buf(ec, &ec->dev_in, (size_t)total_bytes_64)) != SBZ_OK)
        return rc;
    if (ec->be->ops->upload(ec->be, ec->dev_in.ptr, host_src, (size_t)total_bytes_64) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "upload src: %s", ec->be->err);
    return sbz_ectx_transpose_and_parse_device(ec, ec->dev_in.ptr, nframes, frame_bytes,
                                               elem_size, block_bytes, codec, narrow);
}

static int encode_device_async_common(sbz_ectx *ec, int codec, uint32_t elem_size,
                                      uint32_t block_bytes, uint64_t dev_src,
                                      uint32_t nframes, uint64_t frame_bytes,
                                      uint64_t dev_dst, uint64_t dst_capacity,
                                      uint64_t dev_chunk_offs, void *stream)
{
    uint64_t total_bytes_64, bound;
    uint32_t blocks_per_frame, nblocks, plane, piece, max_pieces, max_subs, seq_stride, slot_stride;
    uint32_t lit_scratch_stride = 0u;
    uint32_t ps_tg, ps_groups;
    void *stg = NULL;
    sbz_devptr offs_ptr;
    size_t offs_bytes;
    int rc, launched = 0;
    sbz_devptr ovf_ptr;

    if (!ec)
        return SBZ_ERR_ARGS;
    ec->err[0] = 0;
    if (!encode_args_valid(elem_size, block_bytes, frame_bytes))
        return encode_args_fail(ec, elem_size, block_bytes, frame_bytes);
    if (nframes == 0u)
        return fail(ec, SBZ_ERR_ARGS, "nframes must be nonzero");
    if (!dev_src || !dev_dst)
        return fail(ec, SBZ_ERR_ARGS, "dev_src and dev_dst must be nonzero");
    if (frame_bytes == 0u)
        return fail(ec, SBZ_ERR_ARGS, "frame_bytes must be nonzero");

    plane = block_bytes / (8u * elem_size);
    piece = plane < ZSTD_BLOCKSIZE_MAX ? plane : ZSTD_BLOCKSIZE_MAX;
    max_pieces = (block_bytes + piece - 1u) / piece;
    if (max_pieces > ENC_MAX_PIECES)
        return fail(ec, SBZ_ERR_LIMIT, "max_pieces %u > %u", max_pieces, ENC_MAX_PIECES);

    seq_stride = block_bytes / 4u + max_pieces + 2u;
    if (codec == SBZ_CODEC_ZSTD) {
        max_subs = max_pieces;
        slot_stride = block_bytes + max_subs * 256u + 256u;
        lit_scratch_stride = block_bytes;
    } else {
        max_subs = 0u;
        slot_stride = block_bytes + block_bytes / 255u + 16u;
    }

    rc = validate_encode_geom(ec, nframes, frame_bytes, block_bytes, max_subs,
                              &total_bytes_64, &blocks_per_frame, &nblocks);
    if (rc != SBZ_OK)
        return rc;

    bound = sbz_bshuf_encode_bound(elem_size, block_bytes, nframes, frame_bytes);
    if (bound == 0u || bound > (uint64_t)UINT32_MAX)
        return fail(ec, SBZ_ERR_LIMIT, "encoded output bound exceeds 4 GiB");

    ps_tg = sbz_kernel_table[SBZK_PrefixSum].block_x;
    ps_groups = (nblocks + ps_tg - 1u) / ps_tg;

    if (ec->queued_since_sync >= 4u || ec->unchecked >= SBZ_ENC_OVF_RING) {
        if (ec->be->ops->sync_done(ec->be) != SBZ_OK)
            return fail(ec, SBZ_ERR_BACKEND, "sync_done: %s", ec->be->err);
        ec->queued_since_sync = 0u;
        if (ec->unchecked >= SBZ_ENC_OVF_RING && (rc = check_overflow_words(ec)) != SBZ_OK)
            return rc;
    }

    const int next_slot = (ec->stage_slot + 1) & 3;
    if (ec->be->ops->set_stream(ec->be, stream, 0) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "set_stream: %s", ec->be->err);
    if (ec->be->ops->wait_prev(ec->be) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "wait_prev: %s", ec->be->err);

    {
        /* this call's device buffers (dev_lit_scratch only for zstd) */
        const size_t subs = max_subs ? (size_t)nblocks * max_subs : 1u;
        sbz_ebuf *const bufs[] = {
            &ec->dev_transposed, &ec->dev_meta, &ec->dev_sub_meta, &ec->dev_seqs,
            codec == SBZ_CODEC_ZSTD ? &ec->dev_lit_scratch : NULL, &ec->dev_slots,
            &ec->dev_sub_sizes, &ec->dev_blk_sizes, &ec->dev_blk_offs, &ec->dev_lookback,
            &ec->dev_overflow, &ec->dev_dummy_args, &ec->dev_dummy_cnt
        };
        const size_t sizes[] = {
            (size_t)total_bytes_64, (size_t)nblocks * sizeof(sbz_enc_block_meta),
            subs * sizeof(sbz_enc_sub_meta), (size_t)nblocks * seq_stride * sizeof(sbz_enc_seq),
            (size_t)nblocks * lit_scratch_stride, (size_t)nblocks * slot_stride,
            subs * sizeof(uint32_t), (size_t)nblocks * sizeof(uint32_t),
            (size_t)nblocks * sizeof(uint32_t), (size_t)ps_groups * sizeof(uint32_t),
            SBZ_ENC_OVF_RING * sizeof(uint32_t), sizeof(uint32_t), 88u
        };
        size_t k;
        for (k = 0; k < sizeof(bufs) / sizeof(bufs[0]); ++k)
            if (bufs[k] && (rc = ensure_buf(ec, bufs[k], sizes[k])) != SBZ_OK)
                return rc;
    }

    if (dev_chunk_offs) {
        offs_ptr = (sbz_devptr)dev_chunk_offs;
        offs_bytes = (size_t)(nframes + 1u) * sizeof(uint64_t);
    } else {
        if ((rc = ensure_buf(ec, &ec->dev_dummy_offs, (size_t)(nframes + 1u) * sizeof(uint64_t))) != SBZ_OK)
            return rc;
        offs_ptr = ec->dev_dummy_offs.ptr;
        offs_bytes = ec->dev_dummy_offs.bytes;
    }

    rc = ensure_stage(ec, next_slot, (size_t)nblocks * sizeof(sbz_enc_block_meta), &stg);
    if (rc != SBZ_OK)
        return rc;
    ec->stage_slot = next_slot;
    fill_meta((sbz_enc_block_meta *)stg, nframes, frame_bytes, block_bytes, blocks_per_frame, elem_size);

    if (ec->be->ops->upload(ec->be, ec->dev_meta.ptr, stg,
                            (size_t)nblocks * sizeof(sbz_enc_block_meta)) != SBZ_OK) {
        rc = fail(ec, SBZ_ERR_BACKEND, "upload meta: %s", ec->be->err);
        goto fail_launch;
    }
    launched = 1;

    /* 1. BitShuffleEncode */
    {
        const char *bnames[] = { "inRaw", "inRaw32", "outTransposed", "outTransposed32", "inoutMeta" };
        const sbz_devptr bptrs[] = { (sbz_devptr)dev_src, (sbz_devptr)dev_src,
                                     ec->dev_transposed.ptr, ec->dev_transposed.ptr, ec->dev_meta.ptr };
        const size_t bbytes[] = { (size_t)total_bytes_64, (size_t)total_bytes_64,
                                  ec->dev_transposed.bytes, ec->dev_transposed.bytes, ec->dev_meta.bytes };
        const char *snames[] = { "elemSize", "narrow", "numBlocks", "tgOffset" };
        const uint32_t svals[] = { elem_size, ec->narrow, nblocks, 0u };
        rc = launch_checked(ec, SBZK_BitShuffleEncode, nblocks,
                            bnames, bptrs, bbytes, 5, snames, svals, 4);
        if (rc != SBZ_OK)
            goto fail_launch;
    }

    /* 2. PacParse */
    {
        const char *bnames[] = { "inTransposed", "inoutMeta", "outSeqs", "outSubMeta" };
        const sbz_devptr bptrs[] = { ec->dev_transposed.ptr, ec->dev_meta.ptr, ec->dev_seqs.ptr,
                                     ec->dev_sub_meta.ptr };
        const size_t bbytes[] = { ec->dev_transposed.bytes, ec->dev_meta.bytes, ec->dev_seqs.bytes,
                                  ec->dev_sub_meta.bytes };
        const char *snames[] = { "elemSize", "codec", "seqStride", "maxSubs", "numBlocks", "tgOffset" };
        const uint32_t svals[] = { elem_size, (uint32_t)codec, seq_stride, max_subs, nblocks, 0u };
        rc = launch_checked(ec, SBZK_PacParse, nblocks,
                            bnames, bptrs, bbytes, 4, snames, svals, 6);
        if (rc != SBZ_OK)
            goto fail_launch;
    }

    /* 3. Block encoder */
    if (codec == SBZ_CODEC_ZSTD) {
        if (ec->be->ops->fill32(ec->be, ec->dev_blk_sizes.ptr, 0u, nblocks) != SBZ_OK) {
            rc = fail(ec, SBZ_ERR_BACKEND, "fill32 blk_sizes: %s", ec->be->err);
            goto fail_launch;
        }
        if (ec->be->ops->fill32(ec->be, ec->dev_blk_offs.ptr, 0u, nblocks) != SBZ_OK) {
            rc = fail(ec, SBZ_ERR_BACKEND, "fill32 blk_offs: %s", ec->be->err);
            goto fail_launch;
        }
        const char *bnames[] = { "inTransposed", "inMeta", "inSubMeta", "inoutSeqs",
                                 "inoutLitScratch", "outSlots", "outSubSizes",
                                 "outBlockSizes", "outRecSizes" };
        const sbz_devptr bptrs[] = { ec->dev_transposed.ptr, ec->dev_meta.ptr, ec->dev_sub_meta.ptr,
                                     ec->dev_seqs.ptr, ec->dev_lit_scratch.ptr, ec->dev_slots.ptr,
                                     ec->dev_sub_sizes.ptr, ec->dev_blk_sizes.ptr, ec->dev_blk_offs.ptr };
        const size_t bbytes[] = { ec->dev_transposed.bytes, ec->dev_meta.bytes, ec->dev_sub_meta.bytes,
                                  ec->dev_seqs.bytes, ec->dev_lit_scratch.bytes, ec->dev_slots.bytes,
                                  ec->dev_sub_sizes.bytes, ec->dev_blk_sizes.bytes, ec->dev_blk_offs.bytes };
        const char *snames[] = { "elemSize", "seqStride", "slotStride", "litScratchStride",
                                 "blocksPerFrame", "maxSubs", "numBlocks", "tgOffset" };
        const uint32_t svals[] = { elem_size, seq_stride, slot_stride, lit_scratch_stride,
                                   blocks_per_frame, max_subs, nblocks, 0u };
        rc = launch_checked(ec, SBZK_ZstdEncodeBlocks, nblocks * max_subs,
                            bnames, bptrs, bbytes, 9, snames, svals, 8);
        if (rc != SBZ_OK)
            goto fail_launch;
    } else {
        const char *bnames[] = { "inTransposed", "inMeta", "inSeqs",
                                 "outSlots", "outBlockSizes", "outRecSizes" };
        const sbz_devptr bptrs[] = { ec->dev_transposed.ptr, ec->dev_meta.ptr, ec->dev_seqs.ptr,
                                     ec->dev_slots.ptr, ec->dev_blk_sizes.ptr, ec->dev_blk_offs.ptr };
        const size_t bbytes[] = { ec->dev_transposed.bytes, ec->dev_meta.bytes, ec->dev_seqs.bytes,
                                  ec->dev_slots.bytes, ec->dev_blk_sizes.bytes, ec->dev_blk_offs.bytes };
        const char *snames[] = { "seqStride", "slotStride", "blocksPerFrame", "numBlocks", "tgOffset" };
        const uint32_t svals[] = { seq_stride, slot_stride, blocks_per_frame, nblocks, 0u };
        rc = launch_checked(ec, SBZK_Lz4EncodeBlocks, nblocks,
                            bnames, bptrs, bbytes, 6, snames, svals, 5);
        if (rc != SBZ_OK)
            goto fail_launch;
    }

    /* 4. PrefixSum over outRecSizes -> exclusive byte offsets */
    if (ec->be->ops->fill32(ec->be, ec->dev_lookback.ptr, 0u, ps_groups) != SBZ_OK) {
        rc = fail(ec, SBZ_ERR_BACKEND, "fill32 lookback: %s", ec->be->err);
        goto fail_launch;
    }
    {
        const char *bnames[] = { "inoutInCountsOutPrefix", "inoutInCountsOutPrefixLookback",
                                 "inDispatchArgs", "inCounters" };
        const sbz_devptr bptrs[] = { ec->dev_blk_offs.ptr, ec->dev_lookback.ptr,
                                     ec->dev_dummy_args.ptr, ec->dev_dummy_cnt.ptr };
        const size_t bbytes[] = { ec->dev_blk_offs.bytes, ec->dev_lookback.bytes,
                                  ec->dev_dummy_args.bytes, ec->dev_dummy_cnt.bytes };
        const char *snames[] = { "tgOffset", "workItemCount", "outputInclusive" };
        const uint32_t svals[] = { 0u, nblocks, 0u };
        rc = launch_checked(ec, SBZK_PrefixSum, ps_groups,
                            bnames, bptrs, bbytes, 4, snames, svals, 3);
        if (rc != SBZ_OK)
            goto fail_launch;
    }

    /* 5. ChunkCompact */
    ovf_ptr = ec->dev_overflow.ptr + (sbz_devptr)(ec->call_seq % SBZ_ENC_OVF_RING) * 4u;
    if (ec->be->ops->fill32(ec->be, ovf_ptr, 0u, 1u) != SBZ_OK) {
        rc = fail(ec, SBZ_ERR_BACKEND, "fill32 overflow: %s", ec->be->err);
        goto fail_launch;
    }
    {
        const char *bnames[] = { "inSlots", "inTransposed", "inMeta", "inSubMeta", "inSubSizes",
                                 "inBlockSizes", "inBlockOffs",
                                 "outDst", "outChunkOffs", "outOverflow" };
        const sbz_devptr bptrs[] = { ec->dev_slots.ptr, ec->dev_transposed.ptr, ec->dev_meta.ptr,
                                     ec->dev_sub_meta.ptr, ec->dev_sub_sizes.ptr,
                                     ec->dev_blk_sizes.ptr, ec->dev_blk_offs.ptr,
                                     (sbz_devptr)dev_dst, offs_ptr, ovf_ptr };
        const size_t bbytes[] = { ec->dev_slots.bytes, ec->dev_transposed.bytes, ec->dev_meta.bytes,
                                  ec->dev_sub_meta.bytes, ec->dev_sub_sizes.bytes,
                                  ec->dev_blk_sizes.bytes, ec->dev_blk_offs.bytes,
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
            goto fail_launch;
    }

    ec->call_seq++; /* this call's overflow word is now queued to be written */
    ec->unchecked++;
    if (ec->be->ops->record_done(ec->be) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "record_done: %s", ec->be->err);

    ec->queued_since_sync++;
    ec->nblocks = nblocks;
    ec->seq_stride = seq_stride;
    ec->total_bytes = (size_t)total_bytes_64;
    return SBZ_OK;

fail_launch:
    if (launched) {
        (void)ec->be->ops->record_done(ec->be);
        ec->queued_since_sync++;
    }
    return rc;
}

static int sbz_ectx_encode_lz4_device_async_impl(sbz_ectx *ec, uint32_t elem_size,
                                                 uint32_t block_bytes, uint64_t dev_src,
                                                 uint32_t nframes, uint64_t frame_bytes,
                                                 uint64_t dev_dst, uint64_t dst_capacity,
                                                 uint64_t dev_chunk_offs, void *stream)
{
    return encode_device_async_common(ec, SBZ_CODEC_LZ4, elem_size, block_bytes,
                                      dev_src, nframes, frame_bytes,
                                      dev_dst, dst_capacity, dev_chunk_offs, stream);
}

static int sbz_ectx_encode_zstd_device_async_impl(sbz_ectx *ec, uint32_t elem_size,
                                                  uint32_t block_bytes, uint64_t dev_src,
                                                  uint32_t nframes, uint64_t frame_bytes,
                                                  uint64_t dev_dst, uint64_t dst_capacity,
                                                  uint64_t dev_chunk_offs, void *stream)
{
    return encode_device_async_common(ec, SBZ_CODEC_ZSTD, elem_size, block_bytes,
                                      dev_src, nframes, frame_bytes,
                                      dev_dst, dst_capacity, dev_chunk_offs, stream);
}

static int sbz_ectx_wait_encode_impl(sbz_ectx *ec)
{
    uint32_t ov = 0u;
    if (!ec)
        return SBZ_ERR_ARGS;
    if (ec->be->ops->sync_done(ec->be) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "sync_done: %s", ec->be->err);
    ec->queued_since_sync = 0u;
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
        b = &ec->dev_transposed;
    else if (strcmp(name, "BlockMeta") == 0)
        b = &ec->dev_meta;
    else if (strcmp(name, "Sequences") == 0)
        b = &ec->dev_seqs;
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

int sbz_ectx_encode_lz4_device_async(sbz_ectx *ec, uint32_t elem_size,
                                     uint32_t block_bytes, uint64_t dev_src,
                                     uint32_t nframes, uint64_t frame_bytes,
                                     uint64_t dev_dst, uint64_t dst_capacity,
                                     uint64_t dev_chunk_offs, void *stream)
{
    int rc;
    if (!ec)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(ec->be)) != SBZ_OK)
        return fail(ec, rc, "%s", ec->be->err);
    rc = sbz_ectx_encode_lz4_device_async_impl(ec, elem_size, block_bytes, dev_src, nframes,
                                               frame_bytes, dev_dst, dst_capacity, dev_chunk_offs,
                                               stream);
    sbz_be_leave(ec->be);
    return rc;
}

int sbz_ectx_encode_zstd_device_async(sbz_ectx *ec, uint32_t elem_size,
                                      uint32_t block_bytes, uint64_t dev_src,
                                      uint32_t nframes, uint64_t frame_bytes,
                                      uint64_t dev_dst, uint64_t dst_capacity,
                                      uint64_t dev_chunk_offs, void *stream)
{
    int rc;
    if (!ec)
        return SBZ_ERR_ARGS;
    if ((rc = sbz_be_enter(ec->be)) != SBZ_OK)
        return fail(ec, rc, "%s", ec->be->err);
    rc = sbz_ectx_encode_zstd_device_async_impl(ec, elem_size, block_bytes, dev_src, nframes,
                                                frame_bytes, dev_dst, dst_capacity, dev_chunk_offs,
                                                stream);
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
