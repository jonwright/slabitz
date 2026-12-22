/* Internal host C API for the GPU compression stages. */
#ifndef SBZ_ENCODE_H
#define SBZ_ENCODE_H

#include <stddef.h>
#include <stdint.h>

#include "sbz_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Packed 8-byte sequence:
 *   w0[17:0]  = lit_len (0..131072)
 *   w0[31:18] = match_len[13:0]
 *   w1[3:0]   = match_len[17:14] (0..131072; 0 = zstd block delimiter)
 *   w1[31:4]  = offset / zstd off_val (0..2^28-1)
 */
typedef struct sbz_enc_seq {
    uint32_t w0;
    uint32_t w1;
} sbz_enc_seq;

typedef struct sbz_enc_block_meta {
    uint32_t in_byte_off;
    uint32_t out_byte_off;
    uint32_t block_bytes;
    uint32_t zero_from;
    uint32_t seq_count;
    uint32_t total_lits;
    uint32_t num_zstd_blocks;
    uint32_t flags;
} sbz_enc_block_meta;

typedef struct sbz_enc_sub_meta {
    uint32_t sub_start;
    uint32_t ub;
    uint32_t seq_start;
    uint32_t nb_seq;
    uint32_t lit_count;
    uint32_t flags;
} sbz_enc_sub_meta;

typedef struct sbz_ectx sbz_ectx;

SBZ_INTERNAL sbz_ectx *sbz_ectx_create(sbz_backend *be, int own_backend);
SBZ_INTERNAL sbz_ectx *sbz_ectx_create_cuda(int device, const char *kernel_dir,
                                       char *errbuf, size_t errlen);
SBZ_INTERNAL void sbz_ectx_destroy(sbz_ectx *ec);
SBZ_INTERNAL const char *sbz_ectx_error(const sbz_ectx *ec);

/* sbz_ectx_encode_device_async flags. SBZ_ENC_WIDE (tests, timing): transpose element by
 * element, without the shortcut for data whose upper bytes are zero. Same output. */
#define SBZ_ENC_WIDE 1u

/* The centre + zigzag step of an encode (NULL: none): one entry per block at `table`, or,
 * if that is 0, `center` for every block. */
typedef struct sbz_zigzag {
    uint64_t center;
    uint64_t table;
} sbz_zigzag;

/* sbz_bshuf_encode_device: queue one encode (codec: SBZ_CODEC_*, flags: SBZ_ENC_*). */
SBZ_INTERNAL int sbz_ectx_encode_device_async(sbz_ectx *ec, int codec, uint32_t elem_size,
                                              uint32_t block_bytes, uint64_t dev_src,
                                              uint32_t nframes, uint64_t frame_bytes,
                                              uint64_t dev_dst, uint64_t dst_capacity,
                                              uint64_t dev_chunk_offs, void *stream,
                                              uint32_t flags, const sbz_zigzag *zz);
/* SBZ_ERR_ARGS for a misaligned table, or a center of more than elem_size bytes */
SBZ_INTERNAL int sbz_zigzag_check(const sbz_zigzag *zz, uint32_t elem_size);
/* Queue the one-entry table {center, zigzag} at `at`. */
SBZ_INTERNAL int sbz_fill_center(sbz_backend *be, sbz_devptr at, uint64_t center, uint32_t zigzag);

/* sbz_sparse_encode_device: queue one encode. */
SBZ_INTERNAL int sbz_ectx_encode_sparse_async(sbz_ectx *ec, uint32_t elem_size, uint32_t block_bytes,
                                              uint64_t dev_src, uint32_t nframes,
                                              uint64_t frame_bytes, uint64_t background,
                                              uint32_t max_events, uint64_t dev_centers,
                                              uint64_t dev_dst, uint64_t dst_capacity,
                                              uint64_t dev_blocks, void *stream);
/* The largest block of a sparse call: the kernels add up 256 event gaps in 32 bits. */
#define SBZ_SPARSE_MAX_BLOCK (1u << 20)

/* bitshuffle's bshuf_default_block_size, in bytes: the block size when the filter
 * parameters or the caller say 0. */
SBZ_INTERNAL uint32_t sbz_default_block_bytes(uint32_t elem_size);
SBZ_INTERNAL int sbz_ectx_wait_encode(sbz_ectx *ec);

SBZ_INTERNAL int sbz_ectx_transpose_and_parse(sbz_ectx *ec, const void *host_src,
                                         uint32_t nframes, uint64_t frame_bytes,
                                         uint32_t elem_size, uint32_t block_bytes,
                                         int codec, int narrow);

SBZ_INTERNAL int sbz_ectx_transpose_and_parse_device(sbz_ectx *ec, uint64_t dev_src,
                                                uint32_t nframes, uint64_t frame_bytes,
                                                uint32_t elem_size, uint32_t block_bytes,
                                                int codec, int narrow);

/* Read back "Transposed", "BlockMeta", or "Sequences" after a call. */
SBZ_INTERNAL int sbz_ectx_read_buffer(sbz_ectx *ec, const char *name, void *dst, size_t *bytes);

SBZ_INTERNAL uint32_t sbz_ectx_block_count(const sbz_ectx *ec);
SBZ_INTERNAL uint32_t sbz_ectx_seq_stride(const sbz_ectx *ec);

#ifdef __cplusplus
}
#endif

#endif /* SBZ_ENCODE_H */
