/* slabitz device backend interface.
 *
 * The stage logic (sbz_chain.c) talks to the GPU only through this small vtable,
 * so a Vulkan backend can be added later without touching the orchestration.
 * The only implementation today is the CUDA driver API backend (sbz_cuda.c),
 * which dlopen()s libcuda and uses only calls that exist in CUDA 6.5 (driver
 * 340, Kepler sm_35 floor).
 *
 * Model: one backend == one context + one in-order queue (CUDA stream).
 * Every operation is enqueued in order; `sync` waits for all of it. `download`
 * results are only valid after `sync`. `upload` may return before the copy is
 * done; the source must stay valid until the next `sync`.
 *
 * Device memory is an opaque 64-bit handle (a CUdeviceptr for CUDA). 0 is the
 * "no buffer" handle and is legal to bind for a buffer of 0 elements.
 */
#ifndef SBZ_BACKEND_H
#define SBZ_BACKEND_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "slabitz.h"

/* printf-style argument checking for the library's error formatters */
#if defined(__GNUC__) || defined(__clang__)
#define SBZ_PRINTF(fmt_idx, first_arg) __attribute__((format(printf, fmt_idx, first_arg)))
#else
#define SBZ_PRINTF(fmt_idx, first_arg)
#endif

/* Functions shared between the library's files, not part of the public API: hidden
 * in the release library, exported by build/libslabitz_internal.so (the tests' and
 * benchmarks' build of the same sources, -DSBZ_EXPORT_INTERNAL). */
#if !defined(__GNUC__)
#define SBZ_INTERNAL
#elif defined(SBZ_EXPORT_INTERNAL)
#define SBZ_INTERNAL __attribute__((visibility("default")))
#else
#define SBZ_INTERNAL __attribute__((visibility("hidden")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* An integer environment switch: atoi of its value, or dflt when it is unset.
 * The library reads every switch once, when a context is created. */
static inline int sbz_env_int(const char *name, int dflt)
{
    const char *v = getenv(name);
    return v ? atoi(v) : dflt;
}

typedef uint64_t sbz_devptr;

/* One kernel launch argument, in kernel parameter order. For a buffer the
 * {ptr,count} pair is laid out exactly like Slang's CUDA (RW)StructuredBuffer /
 * ByteAddressBuffer { T *data; size_t count; } so a backend can pass &arg.v.buf
 * straight through. count is in elements (bytes for a ByteAddressBuffer). */
typedef struct sbz_launch_arg {
    uint32_t is_buf;
    uint32_t pad_;
    union {
        struct { sbz_devptr ptr; uint64_t count; } buf;
        uint32_t u32;
    } v;
} sbz_launch_arg;

typedef struct sbz_backend sbz_backend;

typedef struct sbz_backend_ops {
    void (*destroy)(sbz_backend *be);
    int (*alloc)(sbz_backend *be, size_t bytes, sbz_devptr *out);
    void (*free)(sbz_backend *be, sbz_devptr p);
    int (*upload)(sbz_backend *be, sbz_devptr dst, const void *src, size_t bytes);
    int (*download)(sbz_backend *be, void *dst, sbz_devptr src, size_t bytes);
    int (*fill32)(sbz_backend *be, sbz_devptr dst, uint32_t value, size_t count);
    /* kernel: enum sbz_kernel_id; groups: 1-D grid size (> 0); block size comes
     * from the generated kernel table. */
    int (*launch)(sbz_backend *be, int kernel, uint32_t groups,
                  const sbz_launch_arg *args, uint32_t nargs);
    int (*sync)(sbz_backend *be);
    /* Page-locked host memory for staging small uploads, so an upload queued on
     * the stream does not hold the host until the stream reaches it. */
    int (*host_alloc)(sbz_backend *be, size_t bytes, void **out);
    void (*host_free)(sbz_backend *be, void *p);
    /* External stream selection, inter-call event ordering, and
     * device allocation counter. */
    int (*set_stream)(sbz_backend *be, void *stream, int use_own);
    int (*wait_prev)(sbz_backend *be);
    int (*record_done)(sbz_backend *be);
    int (*query_done)(sbz_backend *be);
    int (*sync_done)(sbz_backend *be);
    uint64_t (*alloc_count)(sbz_backend *be);
    /* Numbered events (0 .. SBZ_SLOT_EVENTS-1) recorded on the active stream,
     * for reusing a staging slot only after the copies queued from it have run.
     * sync_slot returns at once for a slot never recorded. */
    int (*record_slot)(sbz_backend *be, int slot);
    int (*sync_slot)(sbz_backend *be, int slot);
    /* The context bracket. Every operation above runs between enter and
     * leave (the CUDA backend fails an int-returning op called outside it).
     * enter saves the thread's current context and makes the backend's current;
     * leave restores the saved one. Nested pairs only count: the outermost pair
     * switches. On failure enter leaves nothing to undo (do not call leave).
     * The exported entry points (sbz_chain.c, sbz_encode.c) are thin wrappers
     * around this pair, so every exit path restores the caller's context. */
    int (*enter)(sbz_backend *be);
    void (*leave)(sbz_backend *be);
    /* SBZ_OK if `stream` (a CUstream, not NULL) belongs to the backend's
     * context, else SBZ_ERR_ARGS with a message. Returns SBZ_OK when the driver
     * cannot tell (no cuStreamGetCtx before driver API 9.2). Call inside enter. */
    int (*check_stream)(sbz_backend *be, void *stream);
    /* The device ordinal of the backend's context. */
    int (*device)(const sbz_backend *be);
    /* Device to device copy, queued like the uploads. */
    int (*copy)(sbz_backend *be, sbz_devptr dst, sbz_devptr src, size_t bytes);
    /* SBZ_OK if the slot's event has completed (or was never recorded),
     * SBZ_ERR_BUSY if not. Does not wait. */
    int (*query_slot)(sbz_backend *be, int slot);
} sbz_backend_ops;

/* Staging slots (sbz_stage.h) of the decoder (events 0 ..) and of the encoder
 * (events SBZ_STAGE_SLOTS ..): this many calls of each can be in flight before a
 * further call waits for the oldest. */
#define SBZ_STAGE_SLOTS 64
#define SBZ_SLOT_EVENTS (2 * SBZ_STAGE_SLOTS)

struct sbz_backend {
    const sbz_backend_ops *ops;
    char err[256]; /* last error message, NUL-terminated */
};

/* The bracket for backends that have one (a test mock may leave it NULL). */
static inline int sbz_be_enter(sbz_backend *be)
{
    return be->ops->enter ? be->ops->enter(be) : SBZ_OK;
}

static inline void sbz_be_leave(sbz_backend *be)
{
    if (be->ops->leave)
        be->ops->leave(be);
}

/* CUDA driver backend.
 *   device:     CUDA device ordinal (>= 0): the thread's current context if it is
 *               on that device (borrowed, never destroyed), else the device's
 *               primary context (retained), else, on drivers without the
 *               primary-context API, a context of the library's own.
 *               -1: the thread's current context (none current is an error).
 *               The thread's current context is the same after the call as
 *               before it.
 *   kernel_dir: directory holding the per-kernel cubins at the paths listed in
 *               sbz_kernels_gen.h (normally the repo `build/`). NULL -> $SLABITZ_KERNEL_DIR.
 * Returns NULL on failure and, if errbuf is non-NULL, writes a message there. */
SBZ_INTERNAL sbz_backend *sbz_cuda_create(int device, const char *kernel_dir, char *errbuf, size_t errlen);

#ifdef __cplusplus
}
#endif

#endif /* SBZ_BACKEND_H */
