/* Encode a stack of frames to bitshuffle-zstd HDF5 chunks on the GPU and decode them
 * again, from C.
 *
 * After `make install PREFIX=/opt/slabitz` (needs cuda.h and libcuda from a CUDA
 * toolkit and driver; slabitz itself needs neither at build time):
 *
 *   cc -I/opt/slabitz/include decode_encode.c -L/opt/slabitz/lib -lslabitz -lcuda \
 *      -Wl,-rpath,/opt/slabitz/lib -o decode_encode
 *
 * The chunks are what HDF5 filter 32008 stores: write them with H5Dwrite_chunk to a
 * dataset created with that filter and the parameters {BLOCK_BYTES / 2, 3} (block size
 * in elements; 3 for zstd, 2 for LZ4), or get such chunks from H5Dread_chunk.
 */
#include <cuda.h>
#include <slabitz.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NFRAMES 4u
#define ROWS 1024u
#define COLS 1024u
#define BLOCK_BYTES 253952u /* 248 KiB: a multiple of 8 * sizeof(uint16_t) */

static void cu(CUresult rc, const char *what)
{
    if (rc != CUDA_SUCCESS) {
        fprintf(stderr, "%s: CUresult %d\n", what, (int)rc);
        exit(1);
    }
}

static void sbz(int rc, const sbz_ctx *ctx, const char *what)
{
    if (rc != SBZ_OK) {
        fprintf(stderr, "%s: %d: %s\n", what, rc, sbz_ctx_error(ctx));
        exit(1);
    }
}

int main(void)
{
    const uint64_t frame_bytes = (uint64_t)ROWS * COLS * sizeof(uint16_t);
    const uint64_t raw_bytes = NFRAMES * frame_bytes;
    const uint64_t bound =
        sbz_bshuf_encode_bound(sizeof(uint16_t), BLOCK_BYTES, NFRAMES, frame_bytes);
    const sbz_bshuf_geom geom = { sizeof(uint16_t), frame_bytes, BLOCK_BYTES };
    uint16_t *frames = malloc(raw_bytes), *back = malloc(raw_bytes);
    uint64_t offs[NFRAMES + 1];
    int32_t status[NFRAMES];
    sbz_chunk chunks[NFRAMES];
    CUdevice dev;
    CUcontext cuctx;
    CUstream stream;
    CUdeviceptr d_raw, d_chunks, d_offs, d_out, d_status;
    char err[512];
    sbz_ctx *ctx;
    uint32_t i;

    if (!frames || !back)
        return 1;
    for (i = 0; i < NFRAMES * ROWS * COLS; ++i)
        frames[i] = (uint16_t)((i * 2654435761u >> 28) + (i % 4099u == 0u ? 1000u : 0u));

    /* the caller owns the CUDA context, the stream and the device buffers */
    cu(cuInit(0), "cuInit");
    cu(cuDeviceGet(&dev, 0), "cuDeviceGet");
    cu(cuDevicePrimaryCtxRetain(&cuctx, dev), "cuDevicePrimaryCtxRetain");
    cu(cuCtxSetCurrent(cuctx), "cuCtxSetCurrent");
    cu(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
    cu(cuMemAlloc(&d_raw, raw_bytes), "cuMemAlloc");
    cu(cuMemAlloc(&d_chunks, bound + 64), "cuMemAlloc"); /* + 64: the zstd read-ahead */
    cu(cuMemAlloc(&d_offs, sizeof(offs)), "cuMemAlloc");
    cu(cuMemAlloc(&d_out, raw_bytes), "cuMemAlloc");
    cu(cuMemAlloc(&d_status, sizeof(status)), "cuMemAlloc");
    /* on the stream, so that the encode runs behind it (see "Order" in slabitz.h) */
    cu(cuMemcpyHtoDAsync(d_raw, frames, raw_bytes, stream), "upload");

    ctx = sbz_ctx_create(0, NULL, err, sizeof(err));
    if (!ctx) {
        fprintf(stderr, "sbz_ctx_create: %s\n", err);
        return 1;
    }

    /* encode: queued on the stream, checked by the wait */
    sbz(sbz_bshuf_encode_device(ctx, SBZ_CODEC_ZSTD, sizeof(uint16_t), BLOCK_BYTES, d_raw, NFRAMES,
                                frame_bytes, d_chunks, bound, d_offs, stream, NULL),
        ctx, "encode");
    sbz(sbz_ctx_wait(ctx), ctx, "wait for the encode");
    cu(cuMemcpyDtoH(offs, d_offs, sizeof(offs)), "download the offsets");
    for (i = 0; i < NFRAMES; ++i) {
        chunks[i].offs = offs[i];
        chunks[i].size = offs[i + 1] - offs[i];
    }

    /* decode: the chunks stay on the GPU */
    sbz(sbz_bshuf_decode_device(ctx, SBZ_CODEC_ZSTD, &geom, d_chunks, chunks, NFRAMES, d_out, 0,
                                raw_bytes, d_status, stream, NULL),
        ctx, "decode");
    /* ... kernels that read d_out can be queued on the stream here ... */
    sbz(sbz_ctx_wait(ctx), ctx, "wait for the decode");
    cu(cuMemcpyDtoH(back, d_out, raw_bytes), "download the frames");
    cu(cuMemcpyDtoH(status, d_status, sizeof(status)), "download the status");
    for (i = 0; i < NFRAMES; ++i)
        if (status[i] != SBZ_OK)
            return 1;
    if (memcmp(frames, back, raw_bytes) != 0) {
        fprintf(stderr, "the decoded frames differ\n");
        return 1;
    }
    printf("slabitz %s: %u frames, %llu bytes -> %llu bytes -> compared %llu bytes\n", sbz_version(),
           NFRAMES, (unsigned long long)raw_bytes, (unsigned long long)offs[NFRAMES],
           (unsigned long long)raw_bytes);

    sbz_ctx_destroy(ctx);
    cuMemFree(d_raw);
    cuMemFree(d_chunks);
    cuMemFree(d_offs);
    cuMemFree(d_out);
    cuMemFree(d_status);
    cuStreamDestroy(stream);
    cuDevicePrimaryCtxRelease(dev);
    free(frames);
    free(back);
    return 0;
}
