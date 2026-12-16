# T25: Correct results with several calls in flight

Status: merged (PR #43; baseline refreshed; report `docs/archive/dev/reports/T25.md`)
Executor: Claude (C runtime and concurrency: not for the worker)
Depends on: T13, T14 (public C API, Python package)
Branch: `t25-async-api`

## Background

The code review of 2026-12-03 (`todo_next.md`, not committed) found that the
asynchronous public API can return wrong output with no error once more than
one call is queued before a wait, or when a zstd call needs more scratch than
the context's capacities. Replay, status and staging state were per context and
described only the last call. Findings fixed here: 1.1-1.7, 1.9, 1.10, 2.1,
2.2. Not here: 1.8 (multi-GPU context restore, needs its own design).

## Design (decided with the maintainer, 2026-12-05)

1. **No extra host parsing.** Scratch capacities stay "usually nice" defaults
   sized from the call's output and compressed size, grown from what earlier
   calls needed. The first zstd call of a context is no longer a synchronous
   exact call.
2. **Overflow is detected on the device and reported.** The kernels already
   skip a call whose literal, sequence or block counts exceed the capacities.
   `FinalizeStatus` now sees that too and writes the new status
   `SBZ_ERR_RETRY` (-9) into every `dev_err` entry of the call. Work the
   caller queues behind the call can test `dev_err` on the device.
3. **One record per queued call.** Each call queues an asynchronous copy of its
   counters and a call status word into its own pinned slot. `sbz_ctx_wait`
   checks every call queued since the last wait (not only the last), grows the
   capacities from each, and re-decodes, exactly and synchronously, every call
   that overflowed. The re-decode rewrites that call's `dev_dst` and `dev_err`.
   The chunk list is copied into the record, so it need only live during the
   call.
4. **Inputs live until the wait.** `host_src` and `dev_src` must stay valid
   and unchanged until `sbz_ctx_wait` returns (header contract). The Python
   `Decoder` keeps each pending call's input buffers until its wait.
5. **Staging ring** slots are guarded by an event each: a slot is reused only
   after the copy queued from it has run.
6. **Encoder overflow** is kept per queued call and reported by the wait.

## Acceptance

All on an idle L40S (`nvidia-smi` first), from the worktree with
`. $SLABITZ_DEV_ROOT/env.sh` and `PYTHONPATH=$PWD`.

1. `python3 tests/run_async_queue.py` passes: every case prints its compared
   byte count, and the total is nonzero. Before the fix (on `main`) the cases
   for 1.1, 1.2, 1.3, 1.4 and 2.1 fail; the report shows that output. (1.7, a
   stale LZ4 status, did not reproduce on `main`; its case stays as a guard.)
2. `sbz test` and `sbz test-kernels` pass; `sbz pytest` passes.
3. `compute-sanitizer --tool memcheck` on `tests/run_async_queue.py --small`:
   0 errors (including the tightly sized caller `dev_src` case of 1.6).
4. Kernel sets rebuilt (`tools/build_all.py`, `sbz build-sm35`,
   `sbz build-fatbins`), `src/sbz_kernels_gen.h` regenerated and committed.
5. `sbatch bench/gate.sbatch --compare`: no cell beyond the gate thresholds
   (the change adds two small device-to-host copies per call and one argument
   to `FinalizeStatus`).

## Reviewer checks

- Revert the `FinalizeStatus` change only: the queued-overflow case must fail.
- Make `sbz_ctx_wait` check only the last record: the queued-overflow case
  must fail.
- Drop the per-slot staging event: the staging-ring case must fail.
- Clear the encoder overflow word per call again: the queued-encode case must
  fail.
