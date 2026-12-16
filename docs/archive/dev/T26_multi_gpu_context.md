# T26: Multi-GPU: restore the caller's context, honour `device`

Status: merged (PR #48; report `docs/archive/dev/reports/T26.md`)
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
3. The Python wrapper has the same leak: `Decoder.__init__` and the decode
   and encode methods call `cu.use_device(self._dev)` (9 places in
   `slabitz/__init__.py`) and never switch back.

## Design (settled with the maintainer 2026-12-13)

1. **Save and restore at the public boundary.** Each public C function in
   `include/slabitz.h` that touches CUDA becomes a thin wrapper: save the
   current context (`cuCtxGetCurrent`), make the sbz context current, call the
   implementation, restore the saved context, return. The implementation has
   no restore logic of its own, so every exit path restores by construction.
   The per-operation `make_current` calls in `src/sbz_cuda.c` (about 15) go;
   the backend gets an enter/leave pair the wrappers call. Covers
   `sbz_ctx_create`/`destroy`, the decode and encode calls,
   `sbz_ctx_wait`/`query`, and `sbz_ctx_alloc_count` only if it calls the
   driver. CUDA 6.5 driver API only.
   - `sbz_ctx_destroy`: if the saved context is the one being destroyed (the
     library's own context on drivers without the primary-context API) or a
     primary context whose last retain this releases, restore `NULL` instead.
   - `sbz_ctx_create` on failure restores too.
2. **Which context `sbz_ctx_create(device, ...)` uses.**
   - `device >= 0`: if the thread's current context is on `device`
     (`cuCtxGetDevice`, CUDA 6.5 API), borrow it: this keeps callers with
     their own `cuCtxCreate` context working (their buffers belong to it) and
     keeps Kepler working. Otherwise retain `device`'s primary context; on
     drivers without the primary-context API (driver 340) create the
     library's own, as today (`own_ctx`, never borrowed by another sbz_ctx).
   - `device == -1`: borrow the current context; no current context is an
     error (NULL, message in `err`).
   - Only change of behaviour: a caller asking for device N while a context on
     another device is current now gets device N (it silently got the other
     device before). Say so in the header comment (`slabitz.h:94-97`,
     rewritten to this rule) and in the changelog.
3. **`int sbz_ctx_device(const sbz_ctx *ctx)`:** the device ordinal (the
   backend already stores `c->dev`; for a borrowed context, from
   `cuCtxGetDevice` at create). Python's `Decoder.device` reads it.
4. **Foreign streams rejected at entry (required).** If `cuStreamGetCtx`
   exists (driver API 9.2+, looked up with `dlsym`; absent on driver 340,
   where nothing is checked, as today), a caller stream whose context is not
   the sbz context returns `SBZ_ERR_ARGS` before anything is queued. Since
   T25 calls are queued, so a launch failure part-way through would leave
   queued state behind. One extra driver call, only when a stream is passed.
5. **Python.** Every `Decoder` method that touches CUDA (including
   `__init__`, allocation of outputs, `wait`, `close`) runs inside
   `with cu.device(self._dev):` (the existing save/restore context manager in
   `slabitz/_backend_drv.py`) instead of calling `cu.use_device`. No bare
   `cu.use_device` call is left in `slabitz/__init__.py`. `Decoder(device=None)`
   keeps meaning "the current device".
6. **Building on the V100 node (ppc64le).** Neither the Makefile nor pixi has
   a ppc64le target. On the `low-p9gpu` node, build `libslabitz.so` with the
   node's system gcc using the flags and sources of `release.yml:61-64` (host
   C only, no CUDA headers), into `build/ppc64le/libslabitz.so`, and use the
   portable kernels in `build/kernels` (they include sm_70). Point the tests
   at them with `SLABITZ_LIB` and `SLABITZ_KERNEL_DIR`. Python: the
   `jupyter-slurm` module if it loads on that node; if no Python with numpy
   is available there, write it to `QUESTIONS.txt` (do not install anything).
   Put the build and run commands in a committed Slurm script,
   `tests/slurm/multi_gpu.sbatch`.

## Acceptance

On the `low-p9gpu` Slurm partition (POWER9, 2x V100), with the ppc64le build
of design item 6:

1. New `tests/run_multi_gpu.py` (py2/py3; skips with a message, and exits
   nonzero under `SLABITZ_REQUIRE_MULTI_GPU=1`, if fewer than 2 GPUs). C API
   through ctypes:
   - device 0's primary context current, then on a device-1 sbz context each
     public call (create, decode device and host paths, encode, query, wait,
     destroy) and each argument-error return after the switch: device 0's
     context is current after every one (print the number of calls checked,
     nonzero);
   - no context current before a call: none current after it;
   - device 0's context current, `sbz_ctx_create(1, ...)`: `sbz_ctx_device`
     returns 1, and output lands on device 1 (`cuPointerGetAttribute`
     `DEVICE_ORDINAL`);
   - a caller-created (`cuCtxCreate`) context on device 1 current,
     `sbz_ctx_create(1, ...)`: it is borrowed (decode into a buffer allocated
     in that context succeeds, byte-exact);
   - `device = -1` borrows the current context; with none current it fails
     with a message;
   - a device-0 stream passed to a device-1 sbz context: `SBZ_ERR_ARGS`, and
     a following valid call on that context succeeds;
   - Python: device 0 current, a `Decoder(device=1)` created, used for
     `decode_device`, `decode`, `encode`, `wait`, closed: device 0's context
     is current after each;
   - two Python `Decoder`s, one per GPU, two threads, 50 batches each, queued
     calls before each wait: every output byte-exact; compared bytes printed
     and nonzero.
2. `sbz test`, `sbz test-kernels`, `sbz pytest` pass on the L40S; the
   single-GPU suite (`tests/run_api.py`, `sbz pytest`) also passes on the V100
   node.
3. `bench/gate.py --compare` on an idle L40S: no cell beyond the thresholds
   (two extra driver calls per public call, one more with a caller stream).
4. Kepler (crunch, driver 340): `tests/run_api.py` passes with `build/sm_35`,
   and `run_multi_gpu.py`'s single-GPU checks (context restored, own-context
   path, `device = -1`) pass there; the foreign-stream check reports "not
   available (no cuStreamGetCtx)", not pass.
5. `grep -n 'use_device' slabitz/__init__.py` prints nothing.

## Reviewer checks

- Return early from one implementation function past the wrapper (e.g. skip
  the wrapper's restore for one entry point): the "context restored" check for
  that call must fail.
- Make `sbz_ctx_create` borrow any current context again for `device >= 0`:
  the device check must fail.
- Make `sbz_ctx_create` always take the primary context for `device >= 0`:
  the caller-created-context check must fail.
- Remove the `cuStreamGetCtx` check: the foreign-stream check must fail (no
  `SBZ_ERR_ARGS`).
- Put one `cu.use_device(self._dev)` back in a `Decoder` method: the Python
  restore check must fail.
