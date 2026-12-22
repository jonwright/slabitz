/* ASan/UBSan host-safety fuzzer and regression tests for sbz_encode.c (CF-04).
 *
 * Uses a mock sbz_backend with exact-sized malloc() for host_alloc so ASan
 * catches any out-of-bounds write in fill_meta() or staging, plus counters to
 * verify sync_done, record_done, and own_stream selection without a GPU.
 */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sbz_encode.h"

typedef struct mock_be {
    sbz_backend base;
    uint64_t next_ptr;
    unsigned long sync_done_calls;
    unsigned long record_done_calls;
    unsigned long own_stream_calls;
    unsigned long host_free_calls;
    unsigned long launch_calls;
    unsigned long fail_on_launch;
    unsigned long sync_slot_calls;
    int gpu_stuck; /* 1: recorded slot events do not complete until they are waited for */
    unsigned char inflight[SBZ_SLOT_EVENTS];
    int depth; /* T26: enter/leave nesting; every op must run inside */
} mock_be;

/* T26: an operation outside the context bracket is a library bug */
static void mock_in(sbz_backend *be, const char *op)
{
    if (((mock_be *)be)->depth <= 0) {
        fprintf(stderr, "FAIL: backend op %s outside enter/leave\n", op);
        abort();
    }
}

static void mock_destroy(sbz_backend *be)
{
    /* sbz_ectx_destroy enters once, and the destroy ends the bracket */
    if (((mock_be *)be)->depth != 1) {
        fprintf(stderr, "FAIL: destroy at bracket depth %d (want 1)\n", ((mock_be *)be)->depth);
        abort();
    }
    free(be);
}

static int mock_enter(sbz_backend *be)
{
    ++((mock_be *)be)->depth;
    return SBZ_OK;
}

static void mock_leave(sbz_backend *be)
{
    if (--((mock_be *)be)->depth < 0) {
        fprintf(stderr, "FAIL: leave without enter\n");
        abort();
    }
}

static int mock_check_stream(sbz_backend *be, void *stream)
{
    (void)stream;
    mock_in(be, "check_stream");
    return SBZ_OK;
}

static int mock_device(const sbz_backend *be)
{
    (void)be;
    return 0;
}

static int mock_alloc(sbz_backend *be, size_t bytes, sbz_devptr *out)
{
    mock_be *m = (mock_be *)be;
    mock_in(be, "alloc");
    if (bytes > (64u << 20)) {
        snprintf(be->err, sizeof(be->err), "mock alloc > 64 MiB (%zu)", bytes);
        return SBZ_ERR_NOMEM;
    }
    m->next_ptr += 0x1000u;
    *out = m->next_ptr;
    return SBZ_OK;
}

static void mock_free(sbz_backend *be, sbz_devptr p)
{
    mock_in(be, "free");
    (void)be;
    (void)p;
}

static int mock_upload(sbz_backend *be, sbz_devptr dst, const void *src, size_t bytes)
{
    mock_in(be, "upload");
    (void)be;
    (void)dst;
    (void)src;
    (void)bytes;
    return SBZ_OK;
}

static int mock_download(sbz_backend *be, void *dst, sbz_devptr src, size_t bytes)
{
    mock_in(be, "download");
    (void)be;
    (void)src;
    if (dst && bytes)
        memset(dst, 0, bytes);
    return SBZ_OK;
}

static int mock_fill32(sbz_backend *be, sbz_devptr dst, uint32_t value, size_t count)
{
    mock_in(be, "fill32");
    (void)be;
    (void)dst;
    (void)value;
    (void)count;
    return SBZ_OK;
}

static int mock_launch(sbz_backend *be, int kernel, uint32_t groups,
                       const sbz_launch_arg *args, uint32_t nargs)
{
    mock_be *m = (mock_be *)be;
    mock_in(be, "launch");
    (void)kernel;
    (void)groups;
    (void)args;
    (void)nargs;
    ++m->launch_calls;
    if (m->fail_on_launch > 0 && m->launch_calls == m->fail_on_launch) {
        snprintf(be->err, sizeof(be->err), "injected launch failure");
        return SBZ_ERR_BACKEND;
    }
    return SBZ_OK;
}

static int mock_sync(sbz_backend *be)
{
    mock_in(be, "sync");
    (void)be;
    return SBZ_OK;
}

static int mock_host_alloc(sbz_backend *be, size_t bytes, void **out)
{
    void *p = malloc(bytes ? bytes : 1u);
    mock_in(be, "host_alloc");
    if (!p) {
        snprintf(be->err, sizeof(be->err), "malloc(%zu) failed", bytes);
        return SBZ_ERR_NOMEM;
    }
    *out = p;
    return SBZ_OK;
}

static void mock_host_free(sbz_backend *be, void *p)
{
    mock_be *m = (mock_be *)be;
    mock_in(be, "host_free");
    ++m->host_free_calls;
    free(p);
}

static int mock_set_stream(sbz_backend *be, void *stream, int use_own)
{
    mock_be *m = (mock_be *)be;
    (void)stream;
    if (use_own)
        ++m->own_stream_calls;
    return SBZ_OK;
}

static int mock_wait_prev(sbz_backend *be)
{
    mock_in(be, "wait_prev");
    (void)be;
    return SBZ_OK;
}

static int mock_record_done(sbz_backend *be)
{
    mock_be *m = (mock_be *)be;
    mock_in(be, "record_done");
    ++m->record_done_calls;
    return SBZ_OK;
}

static int mock_query_done(sbz_backend *be)
{
    mock_in(be, "query_done");
    (void)be;
    return SBZ_OK;
}

static int mock_sync_done(sbz_backend *be)
{
    mock_be *m = (mock_be *)be;
    mock_in(be, "sync_done");
    ++m->sync_done_calls;
    memset(m->inflight, 0, sizeof(m->inflight));
    return SBZ_OK;
}

static uint64_t mock_alloc_count(sbz_backend *be)
{
    (void)be;
    return 0;
}

static unsigned char *mock_slot(sbz_backend *be, int slot, const char *op)
{
    mock_in(be, op);
    if (slot < 0 || slot >= SBZ_SLOT_EVENTS) {
        fprintf(stderr, "FAIL: %s of slot %d\n", op, slot);
        abort();
    }
    return &((mock_be *)be)->inflight[slot];
}

static int mock_record_slot(sbz_backend *be, int slot)
{
    unsigned char *s = mock_slot(be, slot, "record_slot");
    if (*s) {
        fprintf(stderr, "FAIL: slot %d taken while its call is in flight\n", slot);
        abort();
    }
    *s = (unsigned char)((mock_be *)be)->gpu_stuck;
    return SBZ_OK;
}

static int mock_sync_slot(sbz_backend *be, int slot)
{
    *mock_slot(be, slot, "sync_slot") = 0;
    ++((mock_be *)be)->sync_slot_calls;
    return SBZ_OK;
}

static int mock_query_slot(sbz_backend *be, int slot)
{
    return *mock_slot(be, slot, "query_slot") ? SBZ_ERR_BUSY : SBZ_OK;
}

static int mock_copy(sbz_backend *be, sbz_devptr dst, sbz_devptr src, size_t bytes)
{
    mock_in(be, "copy");
    (void)dst;
    (void)src;
    (void)bytes;
    return SBZ_OK;
}

static const sbz_backend_ops kMockOps = {
    mock_destroy,
    mock_alloc,
    mock_free,
    mock_upload,
    mock_download,
    mock_fill32,
    mock_launch,
    mock_sync,
    mock_host_alloc,
    mock_host_free,
    mock_set_stream,
    mock_wait_prev,
    mock_record_done,
    mock_query_done,
    mock_sync_done,
    mock_alloc_count,
    mock_record_slot,
    mock_sync_slot,
    mock_enter,
    mock_leave,
    mock_check_stream,
    mock_device,
    mock_copy,
    mock_query_slot
};

/* Stub required by sbz_ectx_create_cuda in sbz_encode.c */
sbz_backend *sbz_cuda_create(int device, const char *kernel_dir, char *errbuf, size_t errlen)
{
    (void)device;
    (void)kernel_dir;
    if (errbuf && errlen)
        snprintf(errbuf, errlen, "mock build");
    return NULL;
}

static mock_be *make_mock(void)
{
    mock_be *m = (mock_be *)calloc(1, sizeof(*m));
    assert(m != NULL);
    m->base.ops = &kMockOps;
    m->next_ptr = 0x10000u;
    return m;
}

static int enc(sbz_ectx *ec, int codec, uint32_t elem, uint32_t block, uint64_t src, uint32_t nframes,
               uint64_t frame_bytes, uint64_t dst, uint64_t cap, uint64_t offs, void *stream)
{
    return sbz_ectx_encode_device_async(ec, codec, elem, block, src, nframes, frame_bytes, dst, cap,
                                        offs, stream, 0u, NULL);
}

static int enc_sparse(sbz_ectx *ec, uint32_t elem, uint32_t block, uint64_t src, uint32_t nframes,
                      uint64_t frame_bytes, uint32_t max_events, uint64_t centers, uint64_t dst,
                      uint64_t cap, uint64_t table)
{
    return sbz_ectx_encode_sparse_async(ec, elem, block, src, nframes, frame_bytes, 0u, max_events,
                                        centers, dst, cap, table, NULL);
}

/* the calls check_never_waits makes: 0 is a sparse encode */
static int enc_small(sbz_ectx *ec, int codec)
{
    if (!codec)
        return enc_sparse(ec, 2u, 8192u, 1u, 1u, 32768u, 100u, 0u, 1u, 32768u, 8u);
    return enc(ec, codec, 2u, 8192u, 1u, 1u, 32768u, 1u, 1u << 20, 8u, NULL);
}

/* A queued encode must not wait for the ones before it: with a GPU that never
 * finishes, 64 calls go through without a wait and the next one waits. */
static void check_never_waits(int codec)
{
    mock_be *m = make_mock();
    sbz_ectx *ec = sbz_ectx_create(&m->base, 1);
    int i;
    assert(ec != NULL);
    assert(enc_small(ec, codec) == SBZ_OK); /* allocates */
    assert(sbz_ectx_wait_encode(ec) == SBZ_OK);
    m->gpu_stuck = 1;
    m->sync_done_calls = m->sync_slot_calls = 0;
    for (i = 0; i < SBZ_STAGE_SLOTS; ++i)
        assert(enc_small(ec, codec) == SBZ_OK);
    assert(m->sync_done_calls == 0 && m->sync_slot_calls == 0);
    assert(enc_small(ec, codec) == SBZ_OK);
    assert(m->sync_done_calls + m->sync_slot_calls >= 1u);
    sbz_ectx_destroy(ec);
    printf("never_waits codec %d (0: sparse): %d calls queued without a wait\n", codec, SBZ_STAGE_SLOTS);
}

static void check_targeted(void)
{
    mock_be *m = make_mock();
    sbz_ectx *ec = sbz_ectx_create(&m->base, 1);
    int i, rc;
    uint64_t b;
    assert(ec != NULL);

    /* CF-04a: wrapped 64-bit product (2^31 * 2^33 == 0 mod 2^64) */
    rc = enc(ec, SBZ_CODEC_ZSTD, 1u, 8192u, 1u,
                                           1u << 31, 1ULL << 33,
                                           1u, 1ULL << 30, 0u, NULL);
    assert(rc == SBZ_ERR_LIMIT);

    /* CF-04a: nframes == UINT32_MAX */
    rc = enc(ec, SBZ_CODEC_LZ4, 1u, 8192u, 1u,
                                          UINT32_MAX, 8192u,
                                          1u, 1ULL << 30, 0u, NULL);
    assert(rc == SBZ_ERR_LIMIT);

    /* CF-04b: input <= 4 GiB whose encoded output bound exceeds 4 GiB */
    rc = enc(ec, SBZ_CODEC_ZSTD, 2u, 8192u, 1u,
                                           16u, 256ULL * 1024u * 1024u,
                                           1u, 1ULL << 32, 0u, NULL);
    assert(rc == SBZ_ERR_LIMIT);

    /* CF-04f: invalid arguments and zero-frame/zero-byte bounds */
    assert(sbz_bshuf_encode_bound(2u, 8192u, 1u, 0u) == 0u);
    assert(sbz_bshuf_encode_bound(3u, 8192u, 1u, 16384u) == 0u);
    assert(sbz_bshuf_encode_bound(2u, 8192u, 0u, 16384u) == 0u);
    assert(sbz_bshuf_encode_bound(2u, 8192u, UINT32_MAX, 1ULL << 40) == 0u);

    assert(enc(ec, SBZ_CODEC_ZSTD, 2u, 8192u, 1u, 0u, 16384u, 1u, 32768u, 0u, NULL) == SBZ_ERR_ARGS);
    assert(enc(ec, SBZ_CODEC_ZSTD, 2u, 8192u, 1u, 1u, 0u, 1u, 32768u, 0u, NULL) == SBZ_ERR_ARGS);
    assert(enc(ec, SBZ_CODEC_ZSTD, 2u, 8192u, 0u, 1u, 16384u, 1u, 32768u, 0u, NULL) == SBZ_ERR_ARGS);
    assert(enc(ec, SBZ_CODEC_ZSTD, 2u, 8192u, 1u, 1u, 16384u, 0u, 32768u, 0u, NULL) == SBZ_ERR_ARGS);
    assert(sbz_ectx_transpose_and_parse_device(ec, 0u, 1u, 16384u, 2u, 8192u, SBZ_CODEC_ZSTD, 0) == SBZ_ERR_ARGS);

    /* CF-04c: growing the buffers must sync_done before it frees them. */
    b = sbz_bshuf_encode_bound(2u, 8192u, 1u, 32768u);
    assert(b > 32768u);
    m->sync_done_calls = 0;
    for (i = 0; i < 6; ++i) {
        rc = enc(ec, SBZ_CODEC_ZSTD, 2u, 8192u, 1u, 1u, 32768u, 1u, b, 0u, NULL);
        assert(rc == SBZ_OK);
    }

    /* uncompressed: exact size, refused at once if dst is too small */
    assert(enc(ec, SBZ_CODEC_BITSHUFFLE, 2u, 0u, 1u, 2u, 32768u, 3u, 65536u, 8u, NULL) == SBZ_OK);
    assert(enc(ec, SBZ_CODEC_BITSHUFFLE, 2u, 0u, 1u, 2u, 32768u, 3u, 65535u, 8u, NULL) == SBZ_ERR_LIMIT);
    assert(enc(ec, SBZ_CODEC_ZSTD, 2u, 8192u, 1u, 1u, 32768u, 1u, b, 4u, NULL) == SBZ_ERR_ARGS);

    {
        unsigned long prev_sync = m->sync_done_calls;
        unsigned long prev_free = m->host_free_calls;
        uint64_t b2 = sbz_bshuf_encode_bound(2u, 8192u, 4u, 65536u);
        rc = enc(ec, SBZ_CODEC_ZSTD, 2u, 8192u, 1u, 4u, 65536u, 1u, b2, 0u, NULL);
        assert(rc == SBZ_OK);
        assert(m->host_free_calls > prev_free);
        assert(m->sync_done_calls > prev_sync);
    }

    /* CF-04e: sbz_ectx_wait_encode switches to own_stream before download/sync */
    {
        unsigned long prev_own = m->own_stream_calls;
        rc = sbz_ectx_wait_encode(ec);
        assert(rc == SBZ_OK);
        assert(m->own_stream_calls > prev_own);
    }

    /* CF-04d: mid-pipeline launch failure must still record_done */
    {
        unsigned long prev_rec = m->record_done_calls;
        m->launch_calls = 0;
        m->fail_on_launch = 2; /* fail on PacParse after BitShuffleEncode */
        rc = enc(ec, SBZ_CODEC_ZSTD, 2u, 8192u, 1u, 1u, 32768u, 1u, b, 0u, NULL);
        assert(rc == SBZ_ERR_BACKEND);
        assert(m->record_done_calls > prev_rec);
        m->fail_on_launch = 0;
    }

    sbz_ectx_destroy(ec);
}

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static uint64_t rnd64(void)
{
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    return g_rng * 0x2545F4914F6CDD1DULL;
}

static void run_fuzz(void)
{
    static const uint32_t kElems[] = { 0u, 1u, 2u, 3u, 4u, 8u, 16u };
    static const uint32_t kBlks[] = { 0u, 8u, 64u, 8192u, 57344u, 253952u, 1u << 27, 1u << 28 };
    static const uint32_t kNframes[] = { 0u, 1u, 2u, 4u, 16u, 1024u, 1u << 31, UINT32_MAX };
    static const uint64_t kFrames[] = {
        0u, 1u, 16u, 8192u, 32768u, 131072u,
        256ULL * 1024u * 1024u, 1ULL << 32, 1ULL << 33, UINT64_MAX - 16u
    };

    mock_be *m = make_mock();
    sbz_ectx *ec = sbz_ectx_create(&m->base, 1);
    unsigned long n_ok = 0, n_args = 0, n_limit = 0, n_nomem = 0, n_backend = 0, n_other = 0;
    unsigned long n_zigzag = 0, n_sparse = 0;
    int iter;
    assert(ec != NULL);

    for (iter = 0; iter < 50000; ++iter) {
        uint64_t r = rnd64();
        uint32_t elem = kElems[(r >> 0) % 7];
        uint32_t blk = kBlks[(r >> 4) % 8];
        uint32_t nf = kNframes[(r >> 8) % 8];
        uint64_t fb = kFrames[(r >> 12) % 10];
        uint64_t src = ((r >> 16) & 7u) ? 1u : 0u;
        uint64_t dst = ((r >> 19) & 7u) ? 1u : 0u;
        uint64_t offs = ((r >> 22) & 1u) ? 8u : 0u;
        int codec = 1 + (int)((r >> 27) % 3u); /* SBZ_CODEC_* */
        uint64_t bound = sbz_bshuf_encode_bound(elem, blk, nf, fb);
        uint64_t cap = ((r >> 24) & 3u) == 0 ? 8u : (bound ? bound : 1ULL << 30);
        uint64_t scratch;
        int rc;

        if ((iter & 3) == 1) {
            /* the experimental calls: a table of centres (misaligned: ARGS), sparse blocks */
            const uint64_t table = ((r >> 32) & 3u) * 16u + (((r >> 34) & 7u) == 0 ? 4u : 0u);
            sbz_zigzag zz;
            zz.center = (r >> 40) & 0xFFFFu;
            zz.table = table;
            if ((r >> 35) & 1u) {
                rc = sbz_ectx_encode_device_async(ec, codec, elem, blk, src, nf, fb, dst, cap, offs,
                                                  NULL, 0u, &zz);
                n_zigzag += rc == SBZ_OK;
            } else {
                cap = ((r >> 24) & 3u) == 0 ? 8u : nf * fb;
                rc = enc_sparse(ec, elem, blk, src, nf, fb, (uint32_t)((r >> 40) % 1200u), table, dst,
                                cap, ((r >> 36) & 7u) ? 8u : 0u);
                n_sparse += rc == SBZ_OK;
            }
        } else if ((iter & 3) == 0) {
            rc = sbz_ectx_transpose_and_parse_device(ec, src, nf, fb, elem, blk, codec, (int)((r >> 26) & 1u));
        } else {
            rc = enc(ec, codec, elem, blk, src, nf, fb, dst, cap, offs, NULL);
            scratch = sbz_bshuf_encode_scratch_bytes(elem, blk, nf, fb, codec);
            assert(rc != SBZ_OK || scratch > 0u); /* what encodes has a scratch size */
        }

        if (rc == SBZ_OK)
            ++n_ok;
        else if (rc == SBZ_ERR_ARGS)
            ++n_args;
        else if (rc == SBZ_ERR_LIMIT)
            ++n_limit;
        else if (rc == SBZ_ERR_NOMEM)
            ++n_nomem;
        else if (rc == SBZ_ERR_BACKEND)
            ++n_backend;
        else
            ++n_other;
    }

    sbz_ectx_destroy(ec);
    printf("fuzz_encode: 50000 cases: OK=%lu (zigzag %lu, sparse %lu) ARGS=%lu LIMIT=%lu NOMEM=%lu "
           "BACKEND=%lu OTHER=%lu\n",
           n_ok, n_zigzag, n_sparse, n_args, n_limit, n_nomem, n_backend, n_other);
    assert(n_other == 0);
    assert(n_ok > 0 && n_args > 0 && n_limit > 0 && n_zigzag > 0 && n_sparse > 0);
}

int main(void)
{
    check_targeted();
    check_never_waits(SBZ_CODEC_LZ4);
    check_never_waits(SBZ_CODEC_ZSTD);
    check_never_waits(SBZ_CODEC_BITSHUFFLE);
    check_never_waits(0);
    run_fuzz();
    return 0;
}
