/* CUDA driver API backend for slabitz (see sbz_backend.h).
 *
 * libcuda is dlopen()ed at run time (no link-time CUDA dependency) and only
 * entry points that exist in CUDA 6.5 / driver 340 are used, so the same
 * library runs on the Kepler sm_35 floor and on current cards.
 *
 * Kernels are loaded lazily, one CUDA module per kernel cubin (never one
 * combined module: see tools/build_all.py for why).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "sbz_backend.h"
#include "sbz_kernels.h"

/* ---- minimal driver API declarations (ABI-stable since CUDA 3.2 _v2) ---- */
typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef struct CUevent_st *CUevent;
typedef unsigned long long CUdeviceptr;

#define CU_STREAM_NON_BLOCKING 0x1

typedef struct cu_api {
    CUresult (*Init)(unsigned int);
    CUresult (*DeviceGet)(CUdevice *, int);
    CUresult (*CtxGetCurrent)(CUcontext *);
    CUresult (*CtxSetCurrent)(CUcontext);
    CUresult (*CtxCreate)(CUcontext *, unsigned int, CUdevice);
    CUresult (*CtxDestroy)(CUcontext);
    CUresult (*CtxPopCurrent)(CUcontext *);
    CUresult (*CtxGetDevice)(CUdevice *);
    CUresult (*ModuleLoadData)(CUmodule *, const void *);
    CUresult (*ModuleUnload)(CUmodule);
    CUresult (*ModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*MemAlloc)(CUdeviceptr *, size_t);
    CUresult (*MemFree)(CUdeviceptr);
    CUresult (*EventCreate)(CUevent *, unsigned int);
    CUresult (*EventRecord)(CUevent, CUstream);
    CUresult (*EventQuery)(CUevent);
    CUresult (*EventSynchronize)(CUevent);
    CUresult (*EventElapsedTime)(float *, CUevent, CUevent);
    CUresult (*EventDestroy)(CUevent);
    CUresult (*MemHostAlloc)(void **, size_t, unsigned int);
    CUresult (*MemFreeHost)(void *);
    CUresult (*MemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
    CUresult (*MemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream);
    CUresult (*MemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
    CUresult (*MemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream);
    CUresult (*LaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                             unsigned int, unsigned int, unsigned int, unsigned int,
                             CUstream, void **, void **);
    CUresult (*StreamCreate)(CUstream *, unsigned int);
    CUresult (*StreamDestroy)(CUstream);
    CUresult (*StreamWaitEvent)(CUstream, CUevent, unsigned int);
    CUresult (*StreamSynchronize)(CUstream);
    CUresult (*GetErrorString)(CUresult, const char **); /* optional (6.0+) */
    CUresult (*PrimaryCtxRetain)(CUcontext *, CUdevice);  /* optional (7.0+) */
    CUresult (*PrimaryCtxRelease)(CUdevice);              /* optional (7.0+) */
    CUresult (*PrimaryCtxGetState)(CUdevice, unsigned int *, int *); /* optional (7.0+) */
    CUresult (*StreamGetCtx)(CUstream, CUcontext *);      /* optional (9.2+) */
} cu_api;

#define N_PROF_OPS 7 /* the P_* operations below */

typedef struct sbz_cuda {
    sbz_backend base; /* must be first */
    void *lib;
    cu_api cu;
    CUcontext ctx;
    int own_ctx;  /* 1: we created ctx (driver without the primary-context API) */
    int prim;     /* 1: ctx is the device's primary context, retained by us */
    CUdevice dev;
    int ordinal;         /* device ordinal of ctx (sbz_ctx_device) */
    int depth;           /* nesting depth of the enter/leave bracket */
    CUcontext saved;     /* the caller's context, restored by the outermost leave */
    CUstream stream;     /* active stream (own_stream or caller's stream) */
    CUstream own_stream; /* backend's own non-blocking stream */
    CUevent done_ev;     /* event recorded at end of each public API call */
    int has_done_ev;
    CUevent slot_ev[SBZ_SLOT_EVENTS]; /* staging-slot events (record_slot) */
    int has_slot_ev[SBZ_SLOT_EVENTS];
    uint64_t n_allocs;
    /* SLABITZ_FAIL_ALLOC=<k> (tests, read at create): device allocation k of this
     * backend (counted from 1, successful or not) fails with SBZ_ERR_NOMEM */
    uint64_t n_alloc_tries, fail_alloc_at;
    char kernel_dir[1024];
    CUmodule mod[SBZK_COUNT];
    CUfunction fn[SBZK_COUNT];
    /* SLABITZ_PROFILE=1: every operation is followed by a stream sync and its
     * wall time is accumulated per kernel / op kind; the table is printed to
     * stderr at destroy. Serialises everything: for finding hot spots only. */
    int prof;
    double prof_t[SBZK_COUNT + N_PROF_OPS];
    unsigned long prof_n[SBZK_COUNT + N_PROF_OPS];
    /* SLABITZ_TRACE=1: a CUDA event before and after every upload, download,
     * fill and launch on the stream, no syncs; the device timeline is printed
     * to stderr at destroy, one "sbztrace" line per op, in microseconds on a
     * clock shared by every context of the process (each context's origin event
     * is aligned to the host clock at create, so lines of several contexts can be
     * merged to within some microseconds). For finding what overlaps. */
    int trace;
    CUevent trace_origin;
    double trace_host0;
    struct sbz_trace_ev { int slot; CUevent a, b; } *tr;
    size_t trn, trcap;
} sbz_cuda;

static double g_trace_zero; /* host time of the first traced context's origin */

enum { P_UPLOAD = SBZK_COUNT, P_DOWNLOAD, P_FILL, P_SYNC, P_ALLOC, P_FREE, P_COPY };
static const char *const kProfOps[N_PROF_OPS] = { "upload", "download", "fill32", "sync",
                                                 "alloc", "free", "copy" };

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* trace: an event recorded on the stream now (NULL if tracing is off or fails) */
static CUevent trace_mark(sbz_cuda *c)
{
    CUevent e = NULL;
    if (!c->trace || c->cu.EventCreate(&e, 0) != 0)
        return NULL;
    if (c->cu.EventRecord(e, c->stream) != 0) {
        c->cu.EventDestroy(e);
        return NULL;
    }
    return e;
}

/* trace: close the op started by trace_mark (stream ops only) */
static void trace_add(sbz_cuda *c, int slot, CUevent a)
{
    CUevent b;
    if (!a)
        return;
    if (slot == P_SYNC || slot == P_ALLOC || slot == P_FREE || !(b = trace_mark(c))) {
        c->cu.EventDestroy(a);
        return;
    }
    if (c->trn == c->trcap) {
        size_t n = c->trcap ? 2 * c->trcap : 1024;
        struct sbz_trace_ev *t = (struct sbz_trace_ev *)realloc(c->tr, n * sizeof(*t));
        if (!t) {
            c->cu.EventDestroy(a);
            c->cu.EventDestroy(b);
            return;
        }
        c->tr = t;
        c->trcap = n;
    }
    c->tr[c->trn].slot = slot;
    c->tr[c->trn].a = a;
    c->tr[c->trn].b = b;
    ++c->trn;
}

/* profile bracket: PROF_BEGIN before the op, PROF_END(slot) after it */
#define PROF_BEGIN                                                              \
    double prof_t0 = c->prof ? now_s() : 0.0;                                  \
    CUevent trace_a = trace_mark(c)
#define PROF_END(slot)                                                          \
    do {                                                                        \
        trace_add(c, (slot), trace_a);                                          \
        if (c->prof) {                                                          \
            c->cu.StreamSynchronize(c->stream);                                 \
            c->prof_t[slot] += now_s() - prof_t0;                               \
            c->prof_n[slot] += 1;                                               \
        }                                                                       \
    } while (0)

static void set_err(sbz_backend *be, const char *fmt, ...) SBZ_PRINTF(2, 3);
static void set_err(sbz_backend *be, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(be->err, sizeof(be->err), fmt, ap);
    va_end(ap);
}

/* Records a failing driver call in be->err; returns SBZ_OK or SBZ_ERR_BACKEND. */
static int cu_check(sbz_cuda *c, CUresult r, const char *what)
{
    const char *s = NULL;
    if (r == 0)
        return SBZ_OK;
    if (c->cu.GetErrorString)
        c->cu.GetErrorString(r, &s);
    set_err(&c->base, "%s failed: CUresult %d (%s)", what, (int)r, s ? s : "?");
    return SBZ_ERR_BACKEND;
}

#define CU(call, what) cu_check(c, (call), (what))

static int load_api(sbz_cuda *c, char *errbuf, size_t errlen)
{
    const char *names[] = { getenv("CUDA_DRIVER"), "libcuda.so.1", "libcuda.so" };
    size_t i;
    for (i = 0; i < sizeof(names) / sizeof(names[0]) && !c->lib; ++i)
        if (names[i] && names[i][0])
            c->lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
    if (!c->lib) {
        snprintf(errbuf, errlen, "cannot dlopen libcuda: %s", dlerror());
        return SBZ_ERR_BACKEND;
    }
#define SYM(field, name)                                                        \
    do {                                                                        \
        *(void **)(&c->cu.field) = dlsym(c->lib, name);                         \
        if (!c->cu.field) {                                                     \
            snprintf(errbuf, errlen, "libcuda lacks %s", name);                 \
            return SBZ_ERR_BACKEND;                                              \
        }                                                                       \
    } while (0)
    *(void **)(&c->cu.PrimaryCtxRetain) = dlsym(c->lib, "cuDevicePrimaryCtxRetain");
    *(void **)(&c->cu.PrimaryCtxRelease) = dlsym(c->lib, "cuDevicePrimaryCtxRelease_v2");
    if (!c->cu.PrimaryCtxRelease)
        *(void **)(&c->cu.PrimaryCtxRelease) = dlsym(c->lib, "cuDevicePrimaryCtxRelease");
    if (!c->cu.PrimaryCtxRelease)
        c->cu.PrimaryCtxRetain = NULL;
    SYM(Init, "cuInit");
    SYM(DeviceGet, "cuDeviceGet");
    SYM(CtxGetCurrent, "cuCtxGetCurrent");
    SYM(CtxSetCurrent, "cuCtxSetCurrent");
    SYM(CtxCreate, "cuCtxCreate_v2");
    SYM(CtxDestroy, "cuCtxDestroy_v2");
    SYM(CtxPopCurrent, "cuCtxPopCurrent_v2");
    SYM(CtxGetDevice, "cuCtxGetDevice");
    SYM(ModuleLoadData, "cuModuleLoadData");
    SYM(ModuleUnload, "cuModuleUnload");
    SYM(ModuleGetFunction, "cuModuleGetFunction");
    SYM(MemAlloc, "cuMemAlloc_v2");
    SYM(MemFree, "cuMemFree_v2");
    SYM(EventCreate, "cuEventCreate");
    SYM(EventRecord, "cuEventRecord");
    SYM(EventQuery, "cuEventQuery");
    SYM(EventSynchronize, "cuEventSynchronize");
    SYM(EventElapsedTime, "cuEventElapsedTime");
    SYM(EventDestroy, "cuEventDestroy_v2");
    SYM(MemHostAlloc, "cuMemHostAlloc");
    SYM(MemFreeHost, "cuMemFreeHost");
    SYM(MemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2");
    SYM(MemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2");
    SYM(MemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2");
    SYM(MemsetD32Async, "cuMemsetD32Async");
    SYM(LaunchKernel, "cuLaunchKernel");
    SYM(StreamCreate, "cuStreamCreate");
    SYM(StreamDestroy, "cuStreamDestroy_v2");
    SYM(StreamWaitEvent, "cuStreamWaitEvent");
    SYM(StreamSynchronize, "cuStreamSynchronize");
#undef SYM
    *(void **)(&c->cu.GetErrorString) = dlsym(c->lib, "cuGetErrorString");
    *(void **)(&c->cu.PrimaryCtxGetState) = dlsym(c->lib, "cuDevicePrimaryCtxGetState");
    *(void **)(&c->cu.StreamGetCtx) = dlsym(c->lib, "cuStreamGetCtx");
    return SBZ_OK;
}

/* Contexts this library created itself (drivers without the primary-context API,
 * e.g. Kepler's 340): such a context stays current on the thread after its
 * sbz_dctx's calls, and must never be borrowed by another sbz_dctx, which would
 * crash once the creator destroys it. Guarded by a spin lock (creates are rare). */
#define SBZ_MAX_OWN_CTX 256
static CUcontext g_own_ctx[SBZ_MAX_OWN_CTX];
static int g_own_n;
static volatile int g_own_lock;

static void own_ctx_lock(void)
{
    while (__sync_lock_test_and_set(&g_own_lock, 1))
        ;
}

static void own_ctx_unlock(void) { __sync_lock_release(&g_own_lock); }

static int own_ctx_known(CUcontext x)
{
    int i, found = 0;
    own_ctx_lock();
    for (i = 0; i < g_own_n && !found; ++i)
        found = g_own_ctx[i] == x;
    own_ctx_unlock();
    return found;
}

static void own_ctx_add(CUcontext x)
{
    own_ctx_lock();
    if (g_own_n < SBZ_MAX_OWN_CTX)
        g_own_ctx[g_own_n++] = x;
    own_ctx_unlock();
}

static void own_ctx_forget(CUcontext x)
{
    int i;
    own_ctx_lock();
    for (i = 0; i < g_own_n; ++i)
        if (g_own_ctx[i] == x) {
            g_own_ctx[i] = g_own_ctx[--g_own_n];
            break;
        }
    own_ctx_unlock();
}

static void cuda_destroy(sbz_backend *be)
{
    sbz_cuda *c = (sbz_cuda *)be;
    int k;
    if (!c)
        return;
    if (c->prof) {
        double tot = 0;
        for (k = 0; k < SBZK_COUNT + N_PROF_OPS; ++k)
            tot += c->prof_t[k];
        fprintf(stderr, "slabitz profile (each op synced; ms total, calls, us/call):\n");
        for (k = 0; k < SBZK_COUNT + N_PROF_OPS; ++k)
            if (c->prof_n[k])
                fprintf(stderr, "  %-40s %9.3f %7lu %9.1f\n",
                        k < SBZK_COUNT ? sbz_kernel_table[k].name : kProfOps[k - SBZK_COUNT],
                        1e3 * c->prof_t[k], c->prof_n[k], 1e6 * c->prof_t[k] / c->prof_n[k]);
        fprintf(stderr, "  %-40s %9.3f\n", "total", 1e3 * tot);
    }
    if (c->ctx) {
        /* the caller's context (saved by an enclosing enter, or current now)
         * is restored at the end, unless it is the context this destroys. */
        CUcontext saved = NULL;
        if (c->depth > 0)
            saved = c->saved;
        else if (c->cu.CtxGetCurrent(&saved) != 0)
            saved = NULL;
        if (saved != c->ctx)
            c->cu.CtxSetCurrent(c->ctx);
        if (c->has_done_ev && c->done_ev)
            c->cu.EventSynchronize(c->done_ev);
        if (c->own_stream)
            c->cu.StreamSynchronize(c->own_stream);
        if (c->trace_origin) {
            size_t i;
            const double off = 1e6 * (c->trace_host0 - g_trace_zero);
            for (i = 0; i < c->trn; ++i) {
                float ta = 0.f, tb = 0.f;
                const int s = c->tr[i].slot;
                c->cu.EventElapsedTime(&ta, c->trace_origin, c->tr[i].a);
                c->cu.EventElapsedTime(&tb, c->trace_origin, c->tr[i].b);
                fprintf(stderr, "sbztrace %p %12.1f %12.1f %s\n", (void *)c, off + 1e3 * ta,
                        off + 1e3 * tb, s < SBZK_COUNT ? sbz_kernel_table[s].name : kProfOps[s - SBZK_COUNT]);
                c->cu.EventDestroy(c->tr[i].a);
                c->cu.EventDestroy(c->tr[i].b);
            }
            free(c->tr);
            c->cu.EventDestroy(c->trace_origin);
        }
        for (k = 0; k < SBZK_COUNT; ++k)
            if (c->mod[k])
                c->cu.ModuleUnload(c->mod[k]);
        if (c->done_ev)
            c->cu.EventDestroy(c->done_ev);
        for (k = 0; k < SBZ_SLOT_EVENTS; ++k)
            if (c->slot_ev[k])
                c->cu.EventDestroy(c->slot_ev[k]);
        if (c->own_stream)
            c->cu.StreamDestroy(c->own_stream);
        if (saved != c->ctx)
            c->cu.CtxSetCurrent(saved); /* restore before the context can go */
        if (c->own_ctx) {
            /* when it is the caller's current context, destroying it pops it:
             * the context below it on the stack (or none) becomes current */
            own_ctx_forget(c->ctx);
            c->cu.CtxDestroy(c->ctx);
        }
        if (c->prim) {
            c->cu.PrimaryCtxRelease(c->dev);
            if (saved == c->ctx) {
                /* the caller had this primary context current: keep it unless this
                 * was its last retain (then it is inactive: leave none current) */
                unsigned int flags = 0;
                int active = 0;
                if (!c->cu.PrimaryCtxGetState ||
                    c->cu.PrimaryCtxGetState(c->dev, &flags, &active) != 0 || !active)
                    c->cu.CtxSetCurrent(NULL);
            }
        }
    }
    if (c->lib)
        dlclose(c->lib);
    free(c);
}

/* The context bracket (sbz_backend.h). The outermost enter saves the
 * thread's current context and makes ours current (no switch when it already
 * is); the matching leave restores it. Every stream and memory operation below
 * requires the bracket: the exported entry points take it, so the caller's
 * context is the same after every call as before it. */
static int cuda_enter(sbz_backend *be)
{
    sbz_cuda *c = (sbz_cuda *)be;
    CUcontext cur = NULL;
    if (c->depth > 0) {
        ++c->depth;
        return SBZ_OK;
    }
    if (CU(c->cu.CtxGetCurrent(&cur), "cuCtxGetCurrent"))
        return SBZ_ERR_BACKEND;
    if (cur != c->ctx && CU(c->cu.CtxSetCurrent(c->ctx), "cuCtxSetCurrent"))
        return SBZ_ERR_BACKEND;
    c->saved = cur;
    c->depth = 1;
    return SBZ_OK;
}

static void cuda_leave(sbz_backend *be)
{
    sbz_cuda *c = (sbz_cuda *)be;
    if (c->depth <= 0 || --c->depth > 0)
        return;
    if (c->saved != c->ctx)
        c->cu.CtxSetCurrent(c->saved);
    c->saved = NULL;
}

/* An int-returning operation outside the bracket is a library bug: say so
 * instead of running it in whatever context is current. */
#define NEED_BRACKET(c, what)                                                   \
    do {                                                                        \
        if ((c)->depth <= 0) {                                                  \
            set_err(&(c)->base, "slabitz internal error: %s outside enter/leave", \
                    (what));                                                    \
            return SBZ_ERR_BACKEND;                                             \
        }                                                                       \
    } while (0)

static int cuda_alloc(sbz_backend *be, size_t bytes, sbz_devptr *out)
{
    sbz_cuda *c = (sbz_cuda *)be;
    CUdeviceptr p = 0;
    CUresult r;
    *out = 0;
    if (bytes == 0)
        return SBZ_OK;
    NEED_BRACKET(c, "alloc");
    if (++c->n_alloc_tries == c->fail_alloc_at) {
        set_err(be, "cuMemAlloc(%zu) failed by SLABITZ_FAIL_ALLOC", bytes);
        return SBZ_ERR_NOMEM;
    }
    {
        PROF_BEGIN;
        r = c->cu.MemAlloc(&p, bytes);
        PROF_END(P_ALLOC);
    }
    if (r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */) {
        set_err(be, "cuMemAlloc(%zu) out of memory", bytes);
        return SBZ_ERR_NOMEM;
    }
    if (CU(r, "cuMemAlloc"))
        return SBZ_ERR_BACKEND;
    ++c->n_allocs;
    *out = (sbz_devptr)p;
    return SBZ_OK;
}

static int cuda_host_alloc(sbz_backend *be, size_t bytes, void **out)
{
    sbz_cuda *c = (sbz_cuda *)be;
    CUresult r;
    *out = NULL;
    NEED_BRACKET(c, "host_alloc");
    r = c->cu.MemHostAlloc(out, bytes, 0);
    if (r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */) {
        set_err(be, "cuMemHostAlloc(%zu) out of memory", bytes);
        return SBZ_ERR_NOMEM;
    }
    return CU(r, "cuMemHostAlloc");
}

/* The two frees have no status to fail with: outside the bracket they take it
 * themselves (pinned host memory belongs to a context too). */
static void cuda_host_free(sbz_backend *be, void *p)
{
    sbz_cuda *c = (sbz_cuda *)be;
    if (p && cuda_enter(be) == SBZ_OK) {
        c->cu.MemFreeHost(p);
        cuda_leave(be);
    }
}

static void cuda_free(sbz_backend *be, sbz_devptr p)
{
    sbz_cuda *c = (sbz_cuda *)be;
    if (!p)
        return;
    if (cuda_enter(be) == SBZ_OK) {
        PROF_BEGIN;
        c->cu.MemFree((CUdeviceptr)p);
        PROF_END(P_FREE);
        cuda_leave(be);
    }
}

static int cuda_upload(sbz_backend *be, sbz_devptr dst, const void *src, size_t bytes)
{
    sbz_cuda *c = (sbz_cuda *)be;
    if (bytes == 0)
        return SBZ_OK;
    NEED_BRACKET(c, "upload");
    {
        int rc;
        PROF_BEGIN;
        rc = CU(c->cu.MemcpyHtoDAsync((CUdeviceptr)dst, src, bytes, c->stream), "cuMemcpyHtoDAsync");
        PROF_END(P_UPLOAD);
        return rc;
    }
}

static int cuda_download(sbz_backend *be, void *dst, sbz_devptr src, size_t bytes)
{
    sbz_cuda *c = (sbz_cuda *)be;
    if (bytes == 0)
        return SBZ_OK;
    NEED_BRACKET(c, "download");
    {
        int rc;
        PROF_BEGIN;
        rc = CU(c->cu.MemcpyDtoHAsync(dst, (CUdeviceptr)src, bytes, c->stream), "cuMemcpyDtoHAsync");
        PROF_END(P_DOWNLOAD);
        return rc;
    }
}

static int cuda_copy(sbz_backend *be, sbz_devptr dst, sbz_devptr src, size_t bytes)
{
    sbz_cuda *c = (sbz_cuda *)be;
    if (bytes == 0)
        return SBZ_OK;
    NEED_BRACKET(c, "copy");
    {
        int rc;
        PROF_BEGIN;
        rc = CU(c->cu.MemcpyDtoDAsync((CUdeviceptr)dst, (CUdeviceptr)src, bytes, c->stream),
                "cuMemcpyDtoDAsync");
        PROF_END(P_COPY);
        return rc;
    }
}

static int cuda_fill32(sbz_backend *be, sbz_devptr dst, uint32_t value, size_t count)
{
    sbz_cuda *c = (sbz_cuda *)be;
    if (count == 0)
        return SBZ_OK;
    NEED_BRACKET(c, "fill32");
    {
        int rc;
        PROF_BEGIN;
        rc = CU(c->cu.MemsetD32Async((CUdeviceptr)dst, value, count, c->stream), "cuMemsetD32Async");
        PROF_END(P_FILL);
        return rc;
    }
}

static int load_kernel(sbz_cuda *c, int k)
{
    char cubin[1300], fatbin[1300];
    const char *opened;
    FILE *f;
    long n;
    void *img;
    CUresult r;

    snprintf(cubin, sizeof(cubin), "%s/%s", c->kernel_dir, sbz_kernel_table[k].cubin);
    /* A fatbin is one kernel compiled for many architectures: same path, .fatbin
     * in place of .cubin (build/kernels/<sub>/<stem>.fatbin). Prefer it; fall back
     * to the single-arch cubin so every existing kernel directory keeps working. */
    snprintf(fatbin, sizeof(fatbin), "%s", cubin);
    {
        char *dot = strrchr(fatbin, '.');
        if (dot && strcmp(dot, ".cubin") == 0)
            strcpy(dot, ".fatbin");
    }
    f = fopen(fatbin, "rb");
    opened = fatbin;
    if (!f) {
        f = fopen(cubin, "rb");
        opened = cubin;
    }
    if (!f) {
        set_err(&c->base, "cannot open kernel %s or %s", fatbin, cubin);
        return SBZ_ERR_KERNEL;
    }
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    fseek(f, 0, SEEK_SET);
    img = n > 0 ? malloc((size_t)n) : NULL;
    if (!img || fread(img, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(img);
        set_err(&c->base, "cannot read kernel %s", opened);
        return SBZ_ERR_KERNEL;
    }
    fclose(f);
    r = c->cu.ModuleLoadData(&c->mod[k], img);
    free(img);
    if (r) {
        cu_check(c, r, "cuModuleLoadData");
        c->mod[k] = NULL;
        return SBZ_ERR_KERNEL;
    }
    if (CU(c->cu.ModuleGetFunction(&c->fn[k], c->mod[k], sbz_kernel_table[k].entry),
           "cuModuleGetFunction")) {
        c->cu.ModuleUnload(c->mod[k]); /* do not leak the module */
        c->mod[k] = NULL;
        c->fn[k] = NULL;
        return SBZ_ERR_KERNEL;
    }
    return SBZ_OK;
}

static int cuda_launch(sbz_backend *be, int k, uint32_t groups, const sbz_launch_arg *args,
                       uint32_t nargs)
{
    sbz_cuda *c = (sbz_cuda *)be;
    void *params[64];
    uint32_t i;
    int rc;

    if (k < 0 || k >= SBZK_COUNT || nargs > 64 || groups == 0) {
        set_err(be, "bad launch (kernel %d, nargs %u, groups %u)", k, nargs, groups);
        return SBZ_ERR_ARGS;
    }
    NEED_BRACKET(c, "launch");
    if (!c->fn[k] && (rc = load_kernel(c, k)) != SBZ_OK)
        return rc;
    for (i = 0; i < nargs; ++i)
        params[i] = args[i].is_buf ? (void *)&args[i].v.buf : (void *)&args[i].v.u32;
    /* grid.x up to 2^31-1 on sm_30+; DS's 2-D (groupId.y << 15) split is not needed */
    {
        PROF_BEGIN;
        rc = CU(c->cu.LaunchKernel(c->fn[k], groups, 1, 1, sbz_kernel_table[k].block_x, 1, 1, 0,
                                   c->stream, params, NULL),
                sbz_kernel_table[k].name);
        PROF_END(k);
    }
    return rc;
}

static int cuda_sync(sbz_backend *be)
{
    sbz_cuda *c = (sbz_cuda *)be;
    NEED_BRACKET(c, "sync");
    {
        int rc;
        PROF_BEGIN;
        rc = CU(c->cu.StreamSynchronize(c->stream), "cuStreamSynchronize");
        PROF_END(P_SYNC);
        return rc;
    }
}

static int cuda_set_stream(sbz_backend *be, void *stream, int use_own)
{
    sbz_cuda *c = (sbz_cuda *)be;
    c->stream = use_own ? c->own_stream : (CUstream)stream;
    return SBZ_OK;
}

static int cuda_wait_prev(sbz_backend *be)
{
    sbz_cuda *c = (sbz_cuda *)be;
    if (!c->has_done_ev)
        return SBZ_OK;
    NEED_BRACKET(c, "wait_prev");
    return CU(c->cu.StreamWaitEvent(c->stream, c->done_ev, 0), "cuStreamWaitEvent");
}

static int cuda_record_done(sbz_backend *be)
{
    sbz_cuda *c = (sbz_cuda *)be;
    NEED_BRACKET(c, "record_done");
    if (!c->done_ev) {
        if (CU(c->cu.EventCreate(&c->done_ev, 2 /* CU_EVENT_DISABLE_TIMING */), "cuEventCreate"))
            return SBZ_ERR_BACKEND;
    }
    if (CU(c->cu.EventRecord(c->done_ev, c->stream), "cuEventRecord"))
        return SBZ_ERR_BACKEND;
    c->has_done_ev = 1;
    return SBZ_OK;
}

static int cuda_query_done(sbz_backend *be)
{
    sbz_cuda *c = (sbz_cuda *)be;
    CUresult r;
    if (!c->has_done_ev)
        return SBZ_OK;
    NEED_BRACKET(c, "query_done");
    r = c->cu.EventQuery(c->done_ev);
    if (r == 0)
        return SBZ_OK;
    if (r == 600 /* CUDA_ERROR_NOT_READY */)
        return SBZ_ERR_BUSY;
    return cu_check(c, r, "cuEventQuery");
}

static int cuda_sync_done(sbz_backend *be)
{
    sbz_cuda *c = (sbz_cuda *)be;
    if (!c->has_done_ev)
        return SBZ_OK;
    NEED_BRACKET(c, "sync_done");
    return CU(c->cu.EventSynchronize(c->done_ev), "cuEventSynchronize");
}

static int cuda_record_slot(sbz_backend *be, int slot)
{
    sbz_cuda *c = (sbz_cuda *)be;
    if (slot < 0 || slot >= SBZ_SLOT_EVENTS)
        return SBZ_ERR_ARGS;
    NEED_BRACKET(c, "record_slot");
    if (!c->slot_ev[slot] &&
        CU(c->cu.EventCreate(&c->slot_ev[slot], 2 /* CU_EVENT_DISABLE_TIMING */), "cuEventCreate"))
        return SBZ_ERR_BACKEND;
    if (CU(c->cu.EventRecord(c->slot_ev[slot], c->stream), "cuEventRecord"))
        return SBZ_ERR_BACKEND;
    c->has_slot_ev[slot] = 1;
    return SBZ_OK;
}

static int cuda_sync_slot(sbz_backend *be, int slot)
{
    sbz_cuda *c = (sbz_cuda *)be;
    if (slot < 0 || slot >= SBZ_SLOT_EVENTS)
        return SBZ_ERR_ARGS;
    if (!c->has_slot_ev[slot])
        return SBZ_OK;
    NEED_BRACKET(c, "sync_slot");
    return CU(c->cu.EventSynchronize(c->slot_ev[slot]), "cuEventSynchronize");
}

static int cuda_query_slot(sbz_backend *be, int slot)
{
    sbz_cuda *c = (sbz_cuda *)be;
    CUresult r;
    if (slot < 0 || slot >= SBZ_SLOT_EVENTS)
        return SBZ_ERR_ARGS;
    if (!c->has_slot_ev[slot])
        return SBZ_OK;
    NEED_BRACKET(c, "query_slot");
    r = c->cu.EventQuery(c->slot_ev[slot]);
    if (r == 600 /* CUDA_ERROR_NOT_READY */)
        return SBZ_ERR_BUSY;
    return CU(r, "cuEventQuery");
}

static uint64_t cuda_alloc_count(sbz_backend *be)
{
    sbz_cuda *c = (sbz_cuda *)be;
    return c->n_allocs;
}

/* A caller stream of another context would fail part-way through a queued
 * call (or run on the wrong device): reject it before anything is queued. Only
 * drivers with cuStreamGetCtx (API 9.2+) can tell; driver 340 cannot. */
static int cuda_check_stream(sbz_backend *be, void *stream)
{
    sbz_cuda *c = (sbz_cuda *)be;
    CUcontext sctx = NULL;
    CUresult r;
    if (!stream || !c->cu.StreamGetCtx)
        return SBZ_OK;
    r = c->cu.StreamGetCtx((CUstream)stream, &sctx);
    if (r != 0) {
        cu_check(c, r, "cuStreamGetCtx");
        return SBZ_ERR_ARGS;
    }
    if (sctx != c->ctx) {
        set_err(be, "stream %p belongs to another CUDA context (%p), not this context's "
                "(%p, device %d)", stream, (void *)sctx, (void *)c->ctx, c->ordinal);
        return SBZ_ERR_ARGS;
    }
    return SBZ_OK;
}

static int cuda_device(const sbz_backend *be)
{
    return ((const sbz_cuda *)be)->ordinal;
}

static const sbz_backend_ops cuda_ops = {
    cuda_destroy, cuda_alloc, cuda_free, cuda_upload, cuda_download,
    cuda_fill32, cuda_launch, cuda_sync, cuda_host_alloc, cuda_host_free,
    cuda_set_stream, cuda_wait_prev, cuda_record_done, cuda_query_done,
    cuda_sync_done, cuda_alloc_count, cuda_record_slot, cuda_sync_slot,
    cuda_enter, cuda_leave, cuda_check_stream, cuda_device, cuda_copy, cuda_query_slot,
};

/* The kernel directory must hold the kernel set this library was generated
 * with: its sbz_kernels.id (written by tools/gen_kernel_table.py and copied by
 * build_kubins.py / build_fatbins.py) must equal SBZ_KERNELS_ID. A stale set
 * would otherwise load silently, and a changed argument list crashes the
 * launch. Returns 0 if it matches. */
static int check_kernels_id(const char *kernel_dir, char *errbuf, size_t errlen)
{
    char path[1100], id[64];
    size_t n;
    FILE *f;

    snprintf(path, sizeof(path), "%s/sbz_kernels.id", kernel_dir);
    f = fopen(path, "rb");
    if (!f) {
        snprintf(errbuf, errlen,
                 "kernel dir %s has no sbz_kernels.id (built before kernel IDs, or not a "
                 "kernel dir); rebuild the kernels", kernel_dir);
        return 1;
    }
    n = fread(id, 1, sizeof(id) - 1, f);
    fclose(f);
    id[n] = 0;
    while (n > 0 && (id[n - 1] == '\n' || id[n - 1] == '\r' || id[n - 1] == ' '))
        id[--n] = 0;
    if (strcmp(id, SBZ_KERNELS_ID) != 0) {
        snprintf(errbuf, errlen,
                 "kernel dir %s holds kernels id %s, this library expects %s: kernels and "
                 "library come from different sources; rebuild both", kernel_dir, id,
                 SBZ_KERNELS_ID);
        return 1;
    }
    return 0;
}

/* The kernels next to this library: <libdir>/kernels (the wheel, build/) or
 * <libdir>/slabitz/kernels (`make install`), whichever holds a kernel set. With
 * neither, dir names the first, for the error message. Returns 0 if the library's
 * own path is not known. */
static int find_kernel_dir(char *dir, size_t len)
{
    static const char *const sub[] = { "/kernels", "/slabitz/kernels" };
    Dl_info dli;
    const char *slash;
    char id[1100];
    size_t dlen;
    int i;
    if (!dladdr((const void *)(uintptr_t)sbz_cuda_create, &dli) || !dli.dli_fname)
        return 0;
    slash = strrchr(dli.dli_fname, '/');
    if (!slash)
        return 0;
    dlen = (size_t)(slash - dli.dli_fname);
    if (dlen + sizeof("/slabitz/kernels") > len)
        return 0;
    memcpy(dir, dli.dli_fname, dlen);
    for (i = 0; i < 2; ++i) {
        FILE *f;
        strcpy(dir + dlen, sub[i]);
        snprintf(id, sizeof(id), "%s/sbz_kernels.id", dir);
        if ((f = fopen(id, "rb")) != NULL) {
            fclose(f);
            return 1;
        }
    }
    strcpy(dir + dlen, sub[0]);
    return 1;
}

sbz_backend *sbz_cuda_create(int device, const char *kernel_dir, char *errbuf, size_t errlen)
{
    char dummy[8];
    char dl_kdir[1024];
    sbz_cuda *c;
    CUcontext cur = NULL;
    CUdevice dev;

    if (!errbuf) {
        errbuf = dummy;
        errlen = sizeof(dummy);
    }
    errbuf[0] = 0;
    if (!kernel_dir || !kernel_dir[0])
        kernel_dir = getenv("SLABITZ_KERNEL_DIR");
    if ((!kernel_dir || !kernel_dir[0]) && find_kernel_dir(dl_kdir, sizeof(dl_kdir)))
        kernel_dir = dl_kdir;
    if (!kernel_dir || !kernel_dir[0] || strlen(kernel_dir) >= sizeof(c->kernel_dir)) {
        snprintf(errbuf, errlen, "no kernel dir (pass one or set SLABITZ_KERNEL_DIR)");
        return NULL;
    }
    c = (sbz_cuda *)calloc(1, sizeof(*c));
    if (!c) {
        snprintf(errbuf, errlen, "out of host memory");
        return NULL;
    }
    c->base.ops = &cuda_ops;
    c->prof = sbz_env_int("SLABITZ_PROFILE", 0) > 0;
    {
        const int k = sbz_env_int("SLABITZ_FAIL_ALLOC", 0);
        c->fail_alloc_at = k > 0 ? (uint64_t)k : 0u;
    }
    strcpy(c->kernel_dir, kernel_dir);
    if (check_kernels_id(kernel_dir, errbuf, errlen)) {
        free(c);
        return NULL;
    }
    if (load_api(c, errbuf, errlen))
        goto fail;
    if (CU(c->cu.Init(0), "cuInit"))
        goto fail_msg;
    if (CU(c->cu.CtxGetCurrent(&cur), "cuCtxGetCurrent"))
        goto fail_msg;
    c->saved = cur; /* restored before returning, on success and failure */
    /* Which CUDA context:
     *   device >= 0: the caller's current context if it is on `device` (borrowed:
     *     the caller's buffers belong to it), else the device's primary context,
     *     retained (shared, refcounted: what cupy, torch and jax use), else, on
     *     drivers without that API (340), one of our own. A context this library
     *     created for another sbz_ctx is never borrowed (it goes with that one).
     *   device == -1: the caller's current context; none current is an error. */
    if (device == -1) {
        if (!cur) {
            snprintf(errbuf, errlen, "device -1 asks for the calling thread's current CUDA "
                     "context, and none is current");
            goto fail;
        }
        if (CU(c->cu.CtxGetDevice(&dev), "cuCtxGetDevice"))
            goto fail_msg;
        c->ctx = cur;
    } else {
        int cur_on_dev = 0;
        if (CU(c->cu.DeviceGet(&dev, device), "cuDeviceGet"))
            goto fail_msg;
        if (cur && !own_ctx_known(cur)) {
            CUdevice cdev = -1;
            if (CU(c->cu.CtxGetDevice(&cdev), "cuCtxGetDevice"))
                goto fail_msg;
            cur_on_dev = cdev == dev;
        }
        if (cur_on_dev && c->cu.PrimaryCtxRetain) {
            /* the primary context itself: retain it (it then outlives the
             * caller's use); any other context on the device: borrow. Retain
             * only an active primary context, which costs nothing. */
            unsigned int flags = 0;
            int active = 0;
            if (c->cu.PrimaryCtxGetState && c->cu.PrimaryCtxGetState(dev, &flags, &active) == 0 &&
                active) {
                CUcontext pctx = NULL;
                if (CU(c->cu.PrimaryCtxRetain(&pctx, dev), "cuDevicePrimaryCtxRetain"))
                    goto fail_msg;
                if (pctx == cur)
                    c->prim = 1;
                else
                    c->cu.PrimaryCtxRelease(dev);
            }
            c->ctx = cur;
        } else if (cur_on_dev) {
            c->ctx = cur;
        } else if (c->cu.PrimaryCtxRetain) {
            if (CU(c->cu.PrimaryCtxRetain(&c->ctx, dev), "cuDevicePrimaryCtxRetain"))
                goto fail_msg;
            c->prim = 1;
        } else {
            CUcontext popped = NULL;
            if (CU(c->cu.CtxCreate(&c->ctx, 0, dev), "cuCtxCreate"))
                goto fail_msg;
            c->own_ctx = 1;
            own_ctx_add(c->ctx);
            /* cuCtxCreate pushed it: pop it, so the caller's stack is as it was */
            if (CU(c->cu.CtxPopCurrent(&popped), "cuCtxPopCurrent"))
                goto fail_msg;
        }
    }
    c->dev = dev;
    if (c->ctx != cur && CU(c->cu.CtxSetCurrent(c->ctx), "cuCtxSetCurrent"))
        goto fail_msg;
    c->depth = 1;
    /* sbz_ctx_device: the device of the context in use, read back from it */
    if (CU(c->cu.CtxGetDevice(&dev), "cuCtxGetDevice"))
        goto fail_msg;
    c->ordinal = (int)dev; /* a CUdevice is its ordinal (cuDeviceGet) */
    if (CU(c->cu.StreamCreate(&c->own_stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate"))
        goto fail_msg;
    c->stream = c->own_stream;
    if (sbz_env_int("SLABITZ_TRACE", 0) > 0 &&
        c->cu.EventCreate(&c->trace_origin, 0) == 0) {
        c->cu.EventRecord(c->trace_origin, c->stream);
        c->cu.EventSynchronize(c->trace_origin);
        c->trace_host0 = now_s();
        if (g_trace_zero == 0.0)
            g_trace_zero = c->trace_host0;
        c->trace = 1;
    }
    cuda_leave(&c->base);
    return &c->base;

fail_msg:
    snprintf(errbuf, errlen, "%s", c->base.err);
fail:
    /* cuda_destroy restores c->saved when inside the bracket; before it nothing
     * was switched (CtxCreate's push is popped at once) */
    if (c->depth == 0)
        c->depth = 1;
    cuda_destroy(&c->base);
    return NULL;
}
