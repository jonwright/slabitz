/* slabitz: GPU decoder and encoder for bitshuffle HDF5 chunks (filter 32008:
 * bitshuffle-LZ4, bitshuffle-zstd and bitshuffle alone), and plain zstd frames.
 * Public C API.
 *
 * The caller owns the device memory (CUdeviceptr as uint64_t) and the CUDA stream
 * (CUstream as void *, NULL = legacy default stream). Decode and encode calls
 * queue work on the stream and return without synchronizing; sbz_ctx_wait says
 * how they went. Decode calls also write a status per chunk or frame into dev_err
 * (int32_t[n], 0 = ok) for work queued behind them.
 *
 * Order. The calls of one context run one after another on the GPU, in the order
 * they were made, also on different streams. Work of the caller's own is ordered
 * by the stream alone: queue the upload of dev_src before the call and the use of
 * dev_dst after it on the same stream, or connect the streams with events. This goes
 * for cuMemcpyHtoD too: from pageable memory it may return before the last bytes are
 * on the device, and a call on another stream then reads old ones. Upload with
 * cuMemcpyHtoDAsync on the stream of the call.
 *
 * When a call does wait. The calls keep to device memory allocated by earlier
 * ones. A call that needs more than any before it waits for the queued work and
 * allocates; so does the 65th decode or encode call in flight. A context that is
 * warm and has fewer calls in flight never blocks the host.
 *
 * Lifetimes. Several calls may be queued before one sbz_ctx_wait. Until that wait
 * returns:
 *   - host_src and dev_src of every queued decode call must stay valid and
 *     unchanged (uploads from pinned host memory run after the call returns,
 *     and the wait may decode a call again from its inputs);
 *   - dev_src of an encode, dev_dst, dev_err and dev_chunk_offs must stay
 *     allocated;
 *   - the streams must not be destroyed.
 * The chunk and frame lists and the geometry are copied: they may be reused when the
 * call returns.
 *
 * Alignment. dev_src and dev_dst may be any address. A decode into a dev_dst that
 * is not 16-byte aligned, or a zstd decode from a dev_src that is not 4-byte
 * aligned, goes through a buffer of the library's own (one more copy on the
 * device). dev_err must be aligned to 4 bytes and dev_chunk_offs to 8
 * (SBZ_ERR_ARGS otherwise).
 *
 * Read-ahead. The zstd decoder reads dev_src up to 64 bytes past the end of the
 * last chunk (the values are not used): allocate at least 64 bytes behind the
 * input. The library's own upload buffers have this slack.
 *
 * Retry. A zstd call whose scratch capacities were too small is skipped on the
 * GPU: every dev_err entry of the call reads SBZ_ERR_RETRY, so work queued behind
 * it can tell. sbz_ctx_wait then decodes it again (synchronously) and rewrites
 * its dev_dst and dev_err. The capacities grow from what each call needed, so
 * this happens at most a few times per context.
 *
 * Corrupt data. A zstd call with a corrupt compressed block (a size, FSE or
 * Huffman table header out of range) is stopped on the GPU after the block parse:
 * every dev_err entry of the call reads SBZ_ERR_CORRUPT, not only the corrupt
 * frame's, and the call's output is undefined.
 *
 * CUDA context. Every call makes the context's CUDA context current while it
 * runs and restores the calling thread's current context (or none) before it
 * returns, on every path, errors included. Device buffers and streams passed to
 * a context must belong to its CUDA context (sbz_ctx_create); a stream of
 * another context is refused with SBZ_ERR_ARGS before anything is queued (on
 * drivers with cuStreamGetCtx, CUDA 9.2+; older drivers cannot check).
 *
 * Threads. An sbz_ctx has no lock: use it from one thread at a time. Different
 * contexts may be used from different threads at once. The functions without an
 * sbz_ctx argument may be called from any thread.
 */
#ifndef SLABITZ_H
#define SLABITZ_H

#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) && __GNUC__ >= 4
#define SBZ_API __attribute__((visibility("default")))
#else
#define SBZ_API
#endif

#define SBZ_VERSION_MAJOR 0
#define SBZ_VERSION_MINOR 0
#define SBZ_VERSION_PATCH 2
#define SBZ_VERSION_STRING "0.0.2.dev0"

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes returned by API calls and written to dev_err. */
enum {
    SBZ_OK = 0,
    SBZ_ERR_BACKEND = -1,     /* CUDA driver failure */
    SBZ_ERR_NOMEM = -2,       /* device or host allocation failed */
    SBZ_ERR_ARGS = -3,        /* invalid arguments */
    SBZ_ERR_KERNEL = -4,      /* kernel image missing or failed to load */
    SBZ_ERR_CORRUPT = -5,     /* corrupt compressed data or chunk header */
    SBZ_ERR_LIMIT = -6,       /* input or output exceeds decoder limits */
    SBZ_ERR_UNSUPPORTED = -7, /* valid zstd feature not supported (dictionary,
                               * window >= 2^29, or missing content size) */
    SBZ_ERR_BUSY = -8,        /* non-blocking query: GPU work still in flight */
    SBZ_ERR_RETRY = -9        /* in dev_err only: not decoded yet, scratch too small
                               * (or a chunk the device walk cannot take); the
                               * next sbz_ctx_wait decodes it */
};

/* Compression inside a bitshuffle chunk. */
enum {
    SBZ_CODEC_LZ4 = 1,
    SBZ_CODEC_ZSTD = 2,
    SBZ_CODEC_BITSHUFFLE = 3 /* not compressed: filter 32008 with cd_values[4] = 0.
                              * A chunk has no header and is as long as its data */
};

typedef struct sbz_ctx sbz_ctx;

/* Byte range [offs, offs + size) of one chunk or frame in a buffer. */
typedef struct sbz_chunk {
    uint64_t offs;
    uint64_t size;
} sbz_chunk;

/* Uniform bitshuffle geometry for device-only chunk walks. blockBytes 0 is
 * bitshuffle's default block size, for SBZ_CODEC_BITSHUFFLE only. */
typedef struct sbz_bshuf_geom {
    uint32_t elemSize;   /* bytes of one element */
    uint64_t chunkBytes; /* bytes one chunk decodes to */
    uint32_t blockBytes; /* bytes of one bitshuffle block, before compression */
} sbz_bshuf_geom;

/* The library's version, SBZ_VERSION_STRING of the header it was built with. */
SBZ_API const char *sbz_version(void);

/* Create a decode context. Which CUDA context it uses:
 *   device >= 0: the calling thread's current CUDA context if it is on
 *     `device` (borrowed: for callers with their own cuCtxCreate context),
 *     otherwise the device's primary context (retained; on drivers without
 *     the primary-context API, a context of the library's own).
 *   device == -1: the calling thread's current context; it is an error
 *     (NULL, message in err) if none is current.
 * Changed in v0.0.2: a current context on another device is no longer used
 * for device >= 0 (it was, silently); `device` is always honoured.
 * sbz_ctx_device says which device a context uses.
 * kernel_dir: the directory of the GPU kernels. If NULL, $SLABITZ_KERNEL_DIR,
 * else `kernels` or `slabitz/kernels` in the directory of the library.
 * Returns NULL on failure with a message in err (may be NULL). */
SBZ_API sbz_ctx *sbz_ctx_create(int device, const char *kernel_dir,
                                char *err, size_t errlen);

/* The device ordinal of ctx's CUDA context (SBZ_ERR_ARGS for a NULL ctx). */
SBZ_API int sbz_ctx_device(const sbz_ctx *ctx);

SBZ_API void sbz_ctx_destroy(sbz_ctx *ctx);

/* Message of the last failed call on ctx (an argument error names the
 * argument). Read it before the next call: a successful call may leave the
 * previous message in place. */
SBZ_API const char *sbz_ctx_error(const sbz_ctx *ctx);

/* Compute total uncompressed output bytes from host bitshuffle chunk headers
 * (LZ4 and zstd; no decompression). SBZ_ERR_LIMIT if one chunk decodes to more than 4 GiB
 * (no call can decode it). */
SBZ_API int sbz_bshuf_output_bytes(const void *host_src,
                                   const sbz_chunk *chunks, uint32_t n,
                                   uint64_t *bytes);

/* Inspect back-to-back or listed plain zstd frames in host_src.
 * If frames != NULL, checks those n spans (n == 0 is SBZ_ERR_ARGS); if
 * frames == NULL, walks back-to-back frames to the end of host_src: *out_count is
 * their number, *total_bytes the sum of their sizes. If out_sizes != NULL and there
 * are more than n frames, returns SBZ_ERR_ARGS and writes nothing: call it with
 * out_sizes == NULL first to count them. Returns SBZ_ERR_UNSUPPORTED if any frame lacks
 * Frame_Content_Size, SBZ_ERR_LIMIT for an input over 4 GiB - 16 bytes
 * (as sbz_zstd_decode). */
SBZ_API int sbz_zstd_frame_sizes(const void *host_src, size_t src_size,
                                 const sbz_chunk *frames, uint32_t n,
                                 uint64_t *out_sizes, uint32_t *out_count,
                                 uint64_t *total_bytes);

/* Decode n bitshuffle chunks from device memory dev_src (no host pass over
 * compressed bytes). Output is written to dev_dst with chunk i at byte
 * offset i * dst_stride (dst_stride == 0 means packed = geom->chunkBytes).
 * The gaps between chunks of a larger stride are not written.
 * dev_err (if nonzero) receives int32_t[n] status codes (0 = ok).
 * With SBZ_CODEC_BITSHUFFLE every chunk must be geom->chunkBytes long:
 * SBZ_ERR_CORRUPT at once, with nothing queued, if one is not. */
SBZ_API int sbz_bshuf_decode_device(sbz_ctx *ctx, int codec,
                                    const sbz_bshuf_geom *geom,
                                    uint64_t dev_src,
                                    const sbz_chunk *chunks, uint32_t n,
                                    uint64_t dev_dst, uint64_t dst_stride,
                                    uint64_t dst_capacity, uint64_t dev_err,
                                    void *stream);

/* Decode n bitshuffle chunks using host_src for the header/block walk.
 * If dev_src == 0, the library uploads host_src on `stream`. If dev_src != 0, it
 * holds the same bytes at the same offsets (or will, once the work queued on
 * `stream` has run), and host_src, still required, is only read by the host.
 * Both must stay valid and unchanged until sbz_ctx_wait returns.
 * Chunk i goes to i * dst_stride, or behind chunk i-1 for dst_stride == 0.
 * SBZ_CODEC_BITSHUFFLE chunks do not say their block size: this call takes them to
 * have bitshuffle's default. For another, use sbz_bshuf_decode_device, whose geom
 * says it.
 * dev_err (if nonzero) receives int32_t[n] status codes. */
SBZ_API int sbz_bshuf_decode(sbz_ctx *ctx, int codec, uint32_t elem_size,
                             const void *host_src, uint64_t dev_src,
                             const sbz_chunk *chunks, uint32_t n,
                             uint64_t dev_dst, uint64_t dst_stride,
                             uint64_t dst_capacity, uint64_t dev_err,
                             void *stream);

/* Decode plain zstd frames (back-to-back if frames == NULL, or n listed
 * spans; frames != NULL with n == 0 is SBZ_ERR_ARGS). Output is packed into
 * dev_dst up to dst_capacity bytes. If dev_src != 0, reads compressed bytes
 * from device (host_src is still required, as in sbz_bshuf_decode); else uploads
 * host_src. dev_err (if nonzero) receives one int32_t per frame: with
 * frames == NULL that is the number of frames in src, which
 * sbz_zstd_frame_sizes counts. SBZ_ERR_LIMIT for an input over 4 GiB - 16
 * bytes. */
SBZ_API int sbz_zstd_decode(sbz_ctx *ctx, const void *host_src,
                            size_t src_size, uint64_t dev_src,
                            const sbz_chunk *frames, uint32_t n,
                            uint64_t dev_dst, uint64_t dst_capacity,
                            uint64_t dev_err, void *stream);

/* Wait for every call queued on ctx since the last wait. Checks each decode
 * call, decodes again any call marked SBZ_ERR_RETRY, and returns SBZ_OK or the
 * first error (the message names the call: 0 = first queued since the wait).
 * For encodes, SBZ_ERR_LIMIT if any queued encode overflowed dst_capacity.
 * When both an encode and a decode failed, returns the encode's code and
 * sbz_ctx_error holds both messages. */
SBZ_API int sbz_ctx_wait(sbz_ctx *ctx);

/* Non-blocking check: returns SBZ_ERR_BUSY if GPU work is still running,
 * otherwise completes (same as sbz_ctx_wait). A driver error is returned with
 * its message in sbz_ctx_error. */
SBZ_API int sbz_ctx_query(sbz_ctx *ctx);

/* Total device memory allocations performed by ctx (for testing hot-path
 * zero-allocation guarantees). */
SBZ_API uint64_t sbz_ctx_alloc_count(const sbz_ctx *ctx);

/* Upper bound on total compressed bytes for nframes of frame_bytes each (LZ4 and
 * zstd; SBZ_CODEC_BITSHUFFLE chunks take exactly nframes * frame_bytes).
 * Returns 0 if arguments are invalid. */
SBZ_API uint64_t sbz_bshuf_encode_bound(uint32_t elem_size, uint32_t block_bytes,
                                        uint32_t nframes, uint64_t frame_bytes);

/* Device memory a context allocates for its largest encode of this shape, kept
 * until sbz_ctx_destroy (dev_src and dev_dst are the caller's and not included).
 * Returns 0 if the arguments are invalid or over the encoder's limits. */
SBZ_API uint64_t sbz_bshuf_encode_scratch_bytes(uint32_t elem_size,
                                                uint32_t block_bytes,
                                                uint32_t nframes,
                                                uint64_t frame_bytes, int codec);

/* Encode nframes of frame_bytes each from device memory dev_src into
 * back-to-back filter-32008 chunks in dev_dst (up to dst_capacity bytes).
 * dev_chunk_offs (if nonzero) receives uint64_t[nframes + 1] chunk byte
 * offsets (chunk i is [offs[i], offs[i+1])).
 * elem_size is 1, 2, 4 or 8, frame_bytes a multiple of it, and block_bytes a
 * multiple of 8 * elem_size (0 = bitshuffle's default, for SBZ_CODEC_BITSHUFFLE
 * only): else SBZ_ERR_ARGS. SBZ_ERR_LIMIT if nframes * frame_bytes or the encode
 * bound is over 4 GiB, or for LZ4 and zstd blocks over 32 MiB; blocks of 8 KiB to
 * 256 KiB are what is tested and used.
 * sbz_ctx_wait reports SBZ_ERR_LIMIT if dst_capacity was exceeded (for
 * SBZ_CODEC_BITSHUFFLE this call does). SBZ_ERR_NOMEM if the encoder's device or
 * pinned scratch cannot be allocated. */
SBZ_API int sbz_bshuf_encode_device(sbz_ctx *ctx, int codec,
                                    uint32_t elem_size, uint32_t block_bytes,
                                    uint64_t dev_src, uint32_t nframes,
                                    uint64_t frame_bytes,
                                    uint64_t dev_dst, uint64_t dst_capacity,
                                    uint64_t dev_chunk_offs, void *stream);

/* ---- experimental: centre + zigzag ----
 *
 * A step before the bitshuffle transpose, for data that lies on both sides of some
 * value, such as a detector's pedestal: each element x becomes its distance from a
 * centre, written so that small distances of either sign have zero upper bits. With N
 * bits per element, unsigned and modulo 2^N:
 *     encode: d = x - center;  z = (d << 1) ^ (0 - (d >> (N-1)))
 *     decode: d = (z >> 1) ^ (0 - (z & 1));  x = d + center
 * It is lossless for every x and centre; for signed elements give the centre's bit
 * pattern. Data near 0 gains nothing from it (use the plain calls).
 *
 * THE CHUNKS DO NOT SAY THAT THEY WERE MADE THIS WAY. Every other reader of filter
 * 32008, and sbz_bshuf_decode_device, decodes them without an error to wrong values.
 * Keep the centres and the fact with the data, and do not write such chunks to an HDF5
 * dataset with filter 32008 that others will read. No file format for them exists yet;
 * these two calls may change until one does. */

/* One entry per bitshuffle block. */
typedef struct sbz_block_center {
    uint64_t center;   /* the low elem_size bytes are used */
    uint32_t zigzag;   /* 1: map the block's elements; 0: store them as they are */
    uint32_t reserved; /* 0 */
} sbz_block_center;

/* sbz_bshuf_encode_device, with the step above. dev_centers == 0: `center` (below
 * 2^N) for every block. Otherwise the device address, aligned to 8 bytes, of
 * nframes * B entries, with B = ceil(frame_bytes / block_bytes) blocks per frame: entry
 * f * B + k is for the elements of frame f from byte k * block_bytes on, and `center` is
 * ignored. The table is read when the encode runs, like dev_src. */
SBZ_API int sbz_bshuf_encode_zigzag(sbz_ctx *ctx, int codec,
                                    uint32_t elem_size, uint32_t block_bytes,
                                    uint64_t dev_src, uint32_t nframes,
                                    uint64_t frame_bytes,
                                    uint64_t center, uint64_t dev_centers,
                                    uint64_t dev_dst, uint64_t dst_capacity,
                                    uint64_t dev_chunk_offs, void *stream);

/* sbz_bshuf_decode_device for those chunks, with the same centres: `center`, or
 * dev_centers with n * ceil(geom->chunkBytes / geom->blockBytes) entries, kept
 * unchanged until sbz_ctx_wait returns, like dev_src. geom gives the block size for
 * every codec, and a chunk that says another one is SBZ_ERR_CORRUPT. */
SBZ_API int sbz_bshuf_decode_zigzag(sbz_ctx *ctx, int codec,
                                    const sbz_bshuf_geom *geom,
                                    uint64_t dev_src,
                                    const sbz_chunk *chunks, uint32_t n,
                                    uint64_t center, uint64_t dev_centers,
                                    uint64_t dev_dst, uint64_t dst_stride,
                                    uint64_t dst_capacity, uint64_t dev_err,
                                    void *stream);

/* ---- experimental: sparse blocks ----
 *
 * For frames where most elements have one value (the background): a block then holds
 * the places and values of the others (the events), bitshuffled and compressed with
 * zstd. Blocks with too many events are stored as zstd-compressed bitshuffle blocks,
 * so any data can be given.
 *
 * There is no chunk header and no file format: an encode gives the blocks' bytes and a
 * table that says what they are, and a decode takes the two. How the table is stored is
 * the caller's affair. A block of n events is
 *     n offsets, then n values (elem_size bytes each)
 * where offset k counts the background elements between event k-1 and event k (from the
 * start of the block for k = 0), in 2 bytes if the block has at most 65536 elements, else
 * in 4. Each of the two parts is bitshuffled by itself, its last n % 8 entries left as
 * they are; the whole is one zstd frame. A dense block is its elements, bitshuffled the
 * same way, as one zstd frame. mode says which of these steps were made. Every multi-byte
 * number is little-endian. These calls may change until a format is fixed. */

/* sbz_sparse_block.mode */
#define SBZ_BLOCK_ZSTD 1u
#define SBZ_BLOCK_BITSHUFFLE 2u
#define SBZ_BLOCK_ZIGZAG 4u /* elements (or a sparse block's values) less `background`,
                             * zigzag: see sbz_bshuf_encode_zigzag */
#define SBZ_BLOCK_SPARSE 8u

typedef struct sbz_sparse_block {
    uint64_t offs;       /* of the block's bytes in the data */
    uint64_t background; /* SPARSE: the background. Dense with ZIGZAG: the centre. Else 0 */
    uint32_t bytes;      /* the block's size in the data (0: SPARSE with no events) */
    uint32_t mode;       /* SBZ_BLOCK_* */
    uint32_t events;     /* n (0 for a dense block) */
    uint32_t elems;      /* elements the block decodes to */
} sbz_sparse_block;

/* Encode nframes of frame_bytes each from dev_src: every frame in B =
 * ceil(frame_bytes / block_bytes) blocks, the blocks of all frames back to back in
 * dev_dst, and their nframes * B table entries in dev_blocks (aligned to 8 bytes), block
 * k of frame f at entry f * B + k. The encoded size is offs + bytes of the last entry; it
 * is never more than nframes * frame_bytes.
 * background: the value that is not stored (below 2^(8 * elem_size)).
 * max_events: a block with more than this many events in 1000 elements is stored dense; 100
 * is a good start, 0 stores only blocks without events sparse.
 * dev_centers: 0, or a table as for sbz_bshuf_encode_zigzag for the dense blocks.
 * elem_size is 1, 2, 4 or 8, block_bytes a multiple of 8 * elem_size up to 1 MiB; the
 * other limits, and SBZ_ERR_LIMIT from sbz_ctx_wait for a dst_capacity that was too small,
 * are as in sbz_bshuf_encode_device. */
SBZ_API int sbz_sparse_encode_device(sbz_ctx *ctx, uint32_t elem_size,
                                     uint32_t block_bytes, uint64_t dev_src,
                                     uint32_t nframes, uint64_t frame_bytes,
                                     uint64_t background, uint32_t max_events,
                                     uint64_t dev_centers,
                                     uint64_t dev_dst, uint64_t dst_capacity,
                                     uint64_t dev_blocks, void *stream);

/* Decode n frames of geom->chunkBytes each. blocks is a host array (copied) of n * B
 * entries in the order above, which may come from any encoder: every combination of
 * the mode bits is read. The entries are checked before anything is queued:
 * SBZ_ERR_CORRUPT if one does not fit geom or the src_bytes bytes at dev_src. A block has
 * at most 2^23 elements; geom->blockBytes is any multiple of elemSize. With zstd
 * blocks dev_src must be readable 64 bytes past src_bytes, as for the other zstd calls.
 * dev_dst, dst_stride, dst_capacity and dev_err (one status per frame) are as in
 * sbz_bshuf_decode_device. */
SBZ_API int sbz_sparse_decode_device(sbz_ctx *ctx, const sbz_bshuf_geom *geom,
                                     uint64_t dev_src, uint64_t src_bytes,
                                     const sbz_sparse_block *blocks, uint32_t n,
                                     uint64_t dev_dst, uint64_t dst_stride,
                                     uint64_t dst_capacity, uint64_t dev_err,
                                     void *stream);

#ifdef __cplusplus
}
#endif

#endif /* SLABITZ_H */
