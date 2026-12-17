/* slabitz: GPU bitshuffle-zstd and bitshuffle-LZ4 decoder public C API.
 *
 * Caller owns device memory (CUdeviceptr as uint64_t) and CUDA stream
 * (CUstream as void *, NULL = legacy default stream). Decode calls queue
 * work on the caller's stream without synchronizing, write per-chunk or
 * per-frame status into dev_err (int32_t[n], 0 = ok), and order scratch
 * reuse across calls on one context with CUDA events. The calls of one
 * context run one after another on the GPU, in the order they were made.
 *
 * Several calls may be queued before one sbz_ctx_wait. Until that wait returns:
 *   - host_src and dev_src of every queued decode call must stay valid and
 *     unchanged (uploads from pinned host memory run after the call returns,
 *     and the wait may decode a call again from its inputs). The chunk and
 *     frame lists are copied: they may be reused when the call returns.
 *   - dev_dst and dev_err must stay allocated.
 * A zstd call whose scratch capacities were too small is skipped on the GPU:
 * every dev_err entry of the call reads SBZ_ERR_RETRY, so work queued behind
 * it can tell. sbz_ctx_wait then decodes it again (synchronously) and rewrites
 * its dev_dst and dev_err. The capacities grow from what each call needed, so
 * this happens at most a few times per context.
 *
 * A zstd call with a corrupt compressed block (a size, FSE or Huffman table
 * header out of range) is stopped on the GPU after the block parse: every
 * dev_err entry of the call reads SBZ_ERR_CORRUPT, not only the corrupt frame's,
 * and the call's output is undefined.
 *
 * Device input (dev_src) is read up to 64 bytes past the end of the last chunk
 * by the zstd decoder (literal copies read ahead; the values are not used):
 * allocate dev_src with at least 64 bytes behind the input. The library's own
 * upload buffers have this slack.
 *
 * CUDA context: every call makes the context's CUDA context current while it
 * runs and restores the calling thread's current context (or none) before it
 * returns, on every path, errors included. Device buffers and streams passed to
 * a context must belong to its CUDA context (sbz_ctx_create); a stream of
 * another context is refused with SBZ_ERR_ARGS before anything is queued (on
 * drivers with cuStreamGetCtx, CUDA 9.2+; older drivers cannot check).
 * Use a context from one thread at a time (the save/restore state is per
 * context); several contexts may run in several threads.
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
#define SBZ_VERSION_STRING "v0.0.2dev0"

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

/* Compression codec for bitshuffle chunk decoders. */
enum {
    SBZ_CODEC_LZ4 = 1,
    SBZ_CODEC_ZSTD = 2
};

typedef struct sbz_ctx sbz_ctx;

/* Byte range [offs, offs + size) of one chunk or frame in a buffer. */
typedef struct sbz_chunk {
    uint64_t offs;
    uint64_t size;
} sbz_chunk;

/* Uniform bitshuffle geometry for device-only chunk walks. */
typedef struct sbz_bshuf_geom {
    uint32_t elemSize;
    uint64_t chunkBytes;
    uint32_t blockBytes;
} sbz_bshuf_geom;

/* Library version string ("v0.0.2dev0"). */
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
 * If kernel_dir is NULL, checks $SLABITZ_KERNEL_DIR then <libdir>/kernels
 * next to libslabitz.so. Returns NULL on failure with message in err. */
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
 * (no decompression). SBZ_ERR_LIMIT if one chunk decodes to more than 4 GiB
 * (no call can decode it). */
SBZ_API int sbz_bshuf_output_bytes(const void *host_src,
                                   const sbz_chunk *chunks, uint32_t n,
                                   uint64_t *bytes);

/* Inspect back-to-back or listed plain zstd frames in host_src.
 * If frames != NULL, checks those n spans (n == 0 is SBZ_ERR_ARGS); if
 * frames == NULL, walks up to n frames (or all frames if out_sizes == NULL)
 * and sets *out_count. Returns SBZ_ERR_UNSUPPORTED if any frame lacks
 * Frame_Content_Size, SBZ_ERR_LIMIT for an input over 4 GiB - 16 bytes
 * (as sbz_zstd_decode). */
SBZ_API int sbz_zstd_frame_sizes(const void *host_src, size_t src_size,
                                 const sbz_chunk *frames, uint32_t n,
                                 uint64_t *out_sizes, uint32_t *out_count,
                                 uint64_t *total_bytes);

/* Decode n bitshuffle chunks from device memory dev_src (no host pass over
 * compressed bytes). Output is written to dev_dst with chunk i at byte
 * offset i * dst_stride (dst_stride == 0 means packed = geom->chunkBytes).
 * dev_err (if nonzero) receives int32_t[n] status codes (0 = ok).
 * Queues all work on `stream` (CUstream, NULL = legacy default) and returns
 * SBZ_OK without synchronizing. */
SBZ_API int sbz_bshuf_decode_device(sbz_ctx *ctx, int codec,
                                    const sbz_bshuf_geom *geom,
                                    uint64_t dev_src,
                                    const sbz_chunk *chunks, uint32_t n,
                                    uint64_t dev_dst, uint64_t dst_stride,
                                    uint64_t dst_capacity, uint64_t dev_err,
                                    void *stream);

/* Decode n bitshuffle chunks using host_src for the header/block walk.
 * If dev_src != 0, the compressed bytes are already on the device (or queued
 * on `stream`); if dev_src == 0, the library uploads host_src on `stream`.
 * host_src (and dev_src) must stay valid and unchanged until sbz_ctx_wait
 * returns (see the top of this file). */
SBZ_API int sbz_bshuf_decode(sbz_ctx *ctx, int codec, uint32_t elem_size,
                             const void *host_src, uint64_t dev_src,
                             const sbz_chunk *chunks, uint32_t n,
                             uint64_t dev_dst, uint64_t dst_stride,
                             uint64_t dst_capacity, uint64_t dev_err,
                             void *stream);

/* Decode plain zstd frames (back-to-back if frames == NULL, or n listed
 * spans; frames != NULL with n == 0 is SBZ_ERR_ARGS). Output is packed into
 * dev_dst up to dst_capacity bytes. If dev_src != 0, reads compressed bytes
 * from device; else uploads host_src. SBZ_ERR_LIMIT for an input over
 * 4 GiB - 16 bytes. */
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

/* Upper bound on total compressed bytes for nframes of frame_bytes each.
 * Returns 0 if arguments are invalid. */
SBZ_API uint64_t sbz_bshuf_encode_bound(uint32_t elem_size, uint32_t block_bytes,
                                        uint32_t nframes, uint64_t frame_bytes);

/* Encode nframes of frame_bytes each from device memory dev_src into
 * back-to-back filter-32008 chunks in dev_dst (up to dst_capacity bytes).
 * dev_chunk_offs (if nonzero) receives uint64_t[nframes + 1] chunk byte
 * offsets (chunk i is [offs[i], offs[i+1])). Queues work on stream and
 * returns SBZ_OK without synchronizing; sbz_ctx_wait reports SBZ_ERR_LIMIT
 * if dst_capacity was exceeded. SBZ_ERR_NOMEM if the encoder's device or
 * pinned scratch cannot be allocated. */
SBZ_API int sbz_bshuf_encode_device(sbz_ctx *ctx, int codec,
                                    uint32_t elem_size, uint32_t block_bytes,
                                    uint64_t dev_src, uint32_t nframes,
                                    uint64_t frame_bytes,
                                    uint64_t dev_dst, uint64_t dst_capacity,
                                    uint64_t dev_chunk_offs, void *stream);

#ifdef __cplusplus
}
#endif

#endif /* SLABITZ_H */
