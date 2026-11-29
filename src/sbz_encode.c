/* Internal host driver for GPU bitshuffle transpose and plane-aware parse (T17). */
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
    sbz_ebuf dev_in;
    sbz_ebuf dev_transposed;
    sbz_ebuf dev_meta;
    sbz_ebuf dev_seqs;
    sbz_enc_block_meta *host_meta;
    size_t host_meta_cap;
    uint32_t nblocks;
    uint32_t seq_stride;
    size_t total_bytes;
    char err[320];
};

static int fail(sbz_ectx *ec, int code, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(ec->err, sizeof(ec->err), fmt, ap);
    va_end(ap);
    return code;
}

static int ensure_buf(sbz_ectx *ec, sbz_ebuf *b, size_t bytes)
{
    size_t want = bytes ? bytes : 4;
    if (want > b->cap) {
        if (b->ptr) {
            ec->be->ops->free(ec->be, b->ptr);
            b->ptr = 0;
            b->cap = 0;
        }
        if (ec->be->ops->alloc(ec->be, want, &b->ptr) != SBZ_OK)
            return fail(ec, SBZ_ERR_BACKEND, "alloc %zu: %s", want, ec->be->err);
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
    sbz_launch_arg args[16];
    uint32_t i;
    int j;

    if (ki->nparams > 16)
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

sbz_ectx *sbz_ectx_create_cuda(int device, const char *kernel_dir, char *errbuf, size_t errlen)
{
    sbz_ectx *ec = (sbz_ectx *)calloc(1, sizeof(*ec));
    if (!ec) {
        if (errbuf && errlen)
            snprintf(errbuf, errlen, "out of memory");
        return NULL;
    }
    ec->be = sbz_cuda_create(device, kernel_dir, errbuf, errlen);
    if (!ec->be) {
        free(ec);
        return NULL;
    }
    return ec;
}

void sbz_ectx_destroy(sbz_ectx *ec)
{
    if (!ec)
        return;
    if (ec->be) {
        if (ec->dev_in.ptr) ec->be->ops->free(ec->be, ec->dev_in.ptr);
        if (ec->dev_transposed.ptr) ec->be->ops->free(ec->be, ec->dev_transposed.ptr);
        if (ec->dev_meta.ptr) ec->be->ops->free(ec->be, ec->dev_meta.ptr);
        if (ec->dev_seqs.ptr) ec->be->ops->free(ec->be, ec->dev_seqs.ptr);
        ec->be->ops->destroy(ec->be);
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

int sbz_ectx_transpose_and_parse_device(sbz_ectx *ec, uint64_t dev_src,
                                        uint32_t nframes, uint64_t frame_bytes,
                                        uint32_t elem_size, uint32_t block_bytes,
                                        int codec, int narrow)
{
    uint64_t total_bytes_64;
    uint32_t blocks_per_frame, nblocks, plane, piece, max_pieces, seq_stride;
    uint32_t f, j, idx;

    if (!ec)
        return SBZ_ERR_ARGS;
    if (elem_size != 1u && elem_size != 2u && elem_size != 4u && elem_size != 8u)
        return fail(ec, SBZ_ERR_ARGS, "invalid elem_size %u", elem_size);
    if (block_bytes == 0u || (block_bytes % (8u * elem_size)) != 0u || block_bytes > (1u << 27))
        return fail(ec, SBZ_ERR_ARGS, "invalid block_bytes %u for elem_size %u", block_bytes, elem_size);
    if (frame_bytes % elem_size != 0u)
        return fail(ec, SBZ_ERR_ARGS, "frame_bytes %llu not multiple of elem_size %u",
                    (unsigned long long)frame_bytes, elem_size);
    if (codec != SBZ_ENC_CODEC_LZ4 && codec != SBZ_ENC_CODEC_ZSTD)
        return fail(ec, SBZ_ERR_ARGS, "invalid codec %d", codec);

    total_bytes_64 = (uint64_t)nframes * frame_bytes;
    if (total_bytes_64 > (uint64_t)UINT32_MAX)
        return fail(ec, SBZ_ERR_LIMIT, "total_bytes exceeds 4 GiB");

    if (nframes == 0u || frame_bytes == 0u) {
        ec->nblocks = 0;
        ec->seq_stride = 0;
        ec->total_bytes = 0;
        return SBZ_OK;
    }

    plane = block_bytes / (8u * elem_size);
    piece = plane < ZSTD_BLOCKSIZE_MAX ? plane : ZSTD_BLOCKSIZE_MAX;
    max_pieces = (block_bytes + piece - 1u) / piece;
    if (max_pieces > ENC_MAX_PIECES)
        return fail(ec, SBZ_ERR_LIMIT, "max_pieces %u > %u", max_pieces, ENC_MAX_PIECES);

    seq_stride = block_bytes / 4u + max_pieces + 2u;
    blocks_per_frame = (uint32_t)((frame_bytes + block_bytes - 1u) / block_bytes);
    nblocks = nframes * blocks_per_frame;

    if (ensure_buf(ec, &ec->dev_transposed, (size_t)total_bytes_64) != SBZ_OK)
        return SBZ_ERR_BACKEND;
    if (ensure_buf(ec, &ec->dev_meta, (size_t)nblocks * sizeof(sbz_enc_block_meta)) != SBZ_OK)
        return SBZ_ERR_BACKEND;
    if (ensure_buf(ec, &ec->dev_seqs, (size_t)nblocks * seq_stride * sizeof(sbz_enc_seq)) != SBZ_OK)
        return SBZ_ERR_BACKEND;

    if (nblocks > ec->host_meta_cap) {
        sbz_enc_block_meta *p = (sbz_enc_block_meta *)realloc(
            ec->host_meta, (size_t)nblocks * sizeof(sbz_enc_block_meta));
        if (!p)
            return fail(ec, SBZ_ERR_NOMEM, "host_meta alloc failed");
        ec->host_meta = p;
        ec->host_meta_cap = nblocks;
    }

    idx = 0;
    for (f = 0; f < nframes; ++f) {
        for (j = 0; j < blocks_per_frame; ++j) {
            uint64_t off = (uint64_t)f * frame_bytes + (uint64_t)j * block_bytes;
            uint64_t rem = frame_bytes - (uint64_t)j * block_bytes;
            uint32_t blen = (uint32_t)(rem < block_bytes ? rem : block_bytes);
            uint32_t tail = blen % (8u * elem_size);
            uint32_t nb = blen - tail;
            sbz_enc_block_meta *m = &ec->host_meta[idx++];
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

    if (ec->be->ops->upload(ec->be, ec->dev_meta.ptr, ec->host_meta,
                            (size_t)nblocks * sizeof(sbz_enc_block_meta)) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "upload meta: %s", ec->be->err);

    {
        const char *bnames[] = { "inRaw", "outTransposed", "inoutMeta" };
        const sbz_devptr bptrs[] = { dev_src, ec->dev_transposed.ptr, ec->dev_meta.ptr };
        const size_t bbytes[] = { (size_t)total_bytes_64, ec->dev_transposed.bytes, ec->dev_meta.bytes };
        const char *snames[] = { "elemSize", "narrow", "numBlocks", "tgOffset" };
        const uint32_t svals[] = { elem_size, narrow ? 1u : 0u, nblocks, 0u };
        int rc = launch_checked(ec, SBZK_BitShuffleEncode, nblocks,
                                bnames, bptrs, bbytes, 3, snames, svals, 4);
        if (rc != SBZ_OK)
            return rc;
    }

    {
        const char *bnames[] = { "inTransposed", "inoutMeta", "outSeqs" };
        const sbz_devptr bptrs[] = { ec->dev_transposed.ptr, ec->dev_meta.ptr, ec->dev_seqs.ptr };
        const size_t bbytes[] = { ec->dev_transposed.bytes, ec->dev_meta.bytes, ec->dev_seqs.bytes };
        const char *snames[] = { "elemSize", "codec", "seqStride", "numBlocks", "tgOffset" };
        const uint32_t svals[] = { elem_size, (uint32_t)codec, seq_stride, nblocks, 0u };
        int rc = launch_checked(ec, SBZK_PacParse, nblocks,
                                bnames, bptrs, bbytes, 3, snames, svals, 5);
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

int sbz_ectx_transpose_and_parse(sbz_ectx *ec, const void *host_src,
                                 uint32_t nframes, uint64_t frame_bytes,
                                 uint32_t elem_size, uint32_t block_bytes,
                                 int codec, int narrow)
{
    uint64_t total_bytes_64 = (uint64_t)nframes * frame_bytes;
    if (!ec)
        return SBZ_ERR_ARGS;
    if (total_bytes_64 > (uint64_t)UINT32_MAX)
        return fail(ec, SBZ_ERR_LIMIT, "total_bytes exceeds 4 GiB");
    if (total_bytes_64 == 0)
        return sbz_ectx_transpose_and_parse_device(ec, 0, nframes, frame_bytes,
                                                   elem_size, block_bytes, codec, narrow);
    if (!host_src)
        return fail(ec, SBZ_ERR_ARGS, "NULL host_src");
    if (ensure_buf(ec, &ec->dev_in, (size_t)total_bytes_64) != SBZ_OK)
        return SBZ_ERR_BACKEND;
    if (ec->be->ops->upload(ec->be, ec->dev_in.ptr, host_src, (size_t)total_bytes_64) != SBZ_OK)
        return fail(ec, SBZ_ERR_BACKEND, "upload src: %s", ec->be->err);
    return sbz_ectx_transpose_and_parse_device(ec, ec->dev_in.ptr, nframes, frame_bytes,
                                               elem_size, block_bytes, codec, narrow);
}

int sbz_ectx_read_buffer(sbz_ectx *ec, const char *name, void *dst, size_t *bytes)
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
