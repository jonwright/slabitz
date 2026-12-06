# T26: Multi-GPU: restore the caller's context, honour `device`

Status: todo
Executor: Claude (C runtime: not for the worker)
Depends on: T25 (touches the same public entry points)
Branch: `t26-multi-gpu`

## Background

Review finding 1.8 (2026-12-03):

1. Every backend operation calls `cuCtxSetCurrent(c->ctx)` (`make_current`,
   `src/sbz_cuda.c`) and nothing restores the caller's context. After a call
   on a device-1 context, code on the same thread that relies on the current
   context (driver calls, libraries that do not set their device first)
   allocates or launches on device 1. Invisible with one GPU (every library
   shares device 0's primary context).
2. `sbz_ctx_create(device, ...)` borrows the thread's current context whenever
   one is set, and ignores `device`. CuPy on GPU 0 first, then
   `sbz_ctx_create(1, ...)`, gives a context on GPU 0, silently. There is no
   call that says which device a context uses.

## Design (to confirm with the maintainer before coding)

1. Every public entry point (`sbz_ctx_create`/`destroy`, the decode and encode
   calls, `sbz_ctx_wait`/`query`/`alloc_count`) saves the current context on
   entry (`cuCtxGetCurrent`), makes the library's current, and restores the
   saved one on every exit path. Internal helpers stop switching on their own.
   CUDA 6.5 driver API only.
2. `device >= 0`: always that device's primary context (retained). `device ==
   -1`: borrow the thread's current context (today's behaviour, now explicit).
   This changes behaviour for callers that relied on the silent borrow: state it
   in the changelog. The Python `Decoder(device=...)` keeps passing its device.
3. New `int sbz_ctx_device(const sbz_ctx *ctx)`: the device ordinal.
4. Optional: if `cuStreamGetCtx` exists (driver API 9.2+, looked up with
   `dlsym`, absent on Kepler's driver 340), a caller stream from another context
   is rejected with `SBZ_ERR_ARGS` at the call instead of failing at launch.

## Acceptance

On the `low-p9gpu` Slurm partition (POWER9, 2x V100), with a ppc64le build:

1. New `tests/run_multi_gpu.py` (skips with a message, and exits nonzero under
   `SLABITZ_REQUIRE_MULTI_GPU=1`, if fewer than 2 GPUs):
   - device 0's context current, decode on a device-1 sbz context, wait:
     device 0's context is current afterwards (each public call checked);
   - device 0's context current, `sbz_ctx_create(1, ...)`: `sbz_ctx_device`
     returns 1, and output lands on device 1 (`cuPointerGetAttribute`);
   - `device = -1` borrows the current context;
   - two Python `Decoder`s, one per GPU, two threads, 50 batches each, queued
     calls before each wait: every output byte-exact; compared bytes printed and
     nonzero;
   - (if item 4 is done) a device-0 stream passed to a device-1 context:
     `SBZ_ERR_ARGS`.
2. `sbz test`, `sbz test-kernels`, `sbz pytest` pass on the L40S; the
   single-GPU suite also passes on the V100 node.
3. `bench/gate.py --compare` on an idle L40S: no cell beyond the thresholds
   (two extra driver calls per public call).
4. Kepler (crunch, driver 340): `tests/run_api.py` passes with `build/sm_35`.

## Reviewer checks

- Remove the restore on one exit path (e.g. an argument error after the
  switch): the "context restored" check for that call must fail.
- Make `sbz_ctx_create` borrow again for `device >= 0`: the device check must
  fail.
