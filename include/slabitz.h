/* slabitz: GPU bitshuffle-zstd and bitshuffle-LZ4 decoder public C API.
 *
 * Caller owns device memory (CUdeviceptr as uint64_t) and CUDA stream
 * (CUstream as void *, NULL = legacy default stream). Decode calls queue
 * work on the caller's stream without synchronizing, write per-chunk or
 * per-frame status into dev_err (int32_t[n], 0 = ok), and order scratch
 * reuse across calls on one context with CUDA events.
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
    SBZ_ERR_BUSY = -8         /* non-blocking query: GPU work still in flight */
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

/* Create a decode context on `device`. Uses the calling thread's current
 * CUDA context if one is set, or retains the device's primary context.
 * If kernel_dir is NULL, checks $SLABITZ_KERNEL_DIR then <libdir>/kernels
 * next to libslabitz.so. Returns NULL on failure with message in err. */
SBZ_API sbz_ctx *sbz_ctx_create(int device, const char *kernel_dir,
                                char *err, size_t errlen);

SBZ_API void sbz_ctx_destroy(sbz_ctx *ctx);

/* Last error message on ctx (empty string if none). */
SBZ_API const char *sbz_ctx_error(const sbz_ctx *ctx);

/* Compute total uncompressed output bytes from host bitshuffle chunk headers
 * (no decompression). */
SBZ_API int sbz_bshuf_output_bytes(const void *host_src,
                                   const sbz_chunk *chunks, uint32_t n,
                                   uint64_t *bytes);

/* Inspect back-to-back or listed plain zstd frames in host_src.
 * If frames != NULL, checks those n spans; if frames == NULL, walks up to
 * n frames (or all frames if out_sizes == NULL) and sets *out_count.
 * Returns SBZ_ERR_UNSUPPORTED if any frame lacks Frame_Content_Size. */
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
 * host_src is read only during this call. */
SBZ_API int sbz_bshuf_decode(sbz_ctx *ctx, int codec, uint32_t elem_size,
                             const void *host_src, uint64_t dev_src,
                             const sbz_chunk *chunks, uint32_t n,
                             uint64_t dev_dst, uint64_t dst_stride,
                             uint64_t dst_capacity, uint64_t dev_err,
                             void *stream);

/* Decode plain zstd frames (back-to-back if frames == NULL, or n listed
 * spans). Output is packed into dev_dst up to dst_capacity bytes.
 * If dev_src != 0, reads compressed bytes from device; else uploads host_src. */
SBZ_API int sbz_zstd_decode(sbz_ctx *ctx, const void *host_src,
                            size_t src_size, uint64_t dev_src,
                            const sbz_chunk *frames, uint32_t n,
                            uint64_t dev_dst, uint64_t dst_capacity,
                            uint64_t dev_err, void *stream);

/* Wait for the last queued call on ctx, check zstd capacities / chunk
 * status, and replay on the slow path if needed. Returns SBZ_OK or error. */
SBZ_API int sbz_ctx_wait(sbz_ctx *ctx);

/* Non-blocking check: returns SBZ_ERR_BUSY if GPU work is still running,
 * otherwise completes (same as sbz_ctx_wait). */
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
 * if dst_capacity was exceeded. */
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
