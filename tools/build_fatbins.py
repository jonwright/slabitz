#!/usr/bin/env python3
"""One fatbin per kernel, each holding every supported architecture.

For each entry in tools/build_all.py's KERNEL_MAP (23 Slang kernels), bundle into a
single `.fatbin` (build/kernels/<sub>/<stem>.fatbin, one CUDA module per file):

  - SASS cubins for sm_50 .. sm_90, built by the default environment's nvcc 12.6
    over the `.cu` that slangc already wrote (build/<sub>/<ker>.cu);
  - PTX for compute_90, so a card newer than this list JITs it;
  - the sm_35 cubin from build/sm_35 (NVRTC 11.8 - the last toolkit that supports
    Kepler; run `pixi run -e kepler build-sm35` first, or pass --no-sm35).

The architectures are compiled in parallel (a process pool). Each fatbin stays one
kernel's CUDA module - never several kernels in one file (AGENTS.md: a merged module
compiles the include-guarded DS shader bodies once, under the first kernel's macros).

Usage:
  pixi run build-fatbins                                   # default archs into build/kernels
  python3 tools/build_fatbins.py --archs none --out build/kernels_ptx   # PTX only
"""
from __future__ import print_function, division

import argparse
import multiprocessing
import multiprocessing.pool
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from build_all import KERNEL_MAP  # noqa: E402
from py23 import run as py23_run, makedirs  # noqa: E402

SLANGINC = os.path.join(ROOT, "third_party", "slang", "include")
SHIM = "slang_cuda_prevolta.h"   # pre-Volta wave semantics (no-op on sm_70+)
ARCHS = "50,52,60,61,70,75,80,86,89,90"


def compile_one(job):
    """Compile one (kernel, arch) image. job is a tuple of strings."""
    _ker, _sub, arch, cu, dst, nvcc = job
    if arch.startswith("compute_"):
        # PTX: forward-compatible JIT for cards newer than the SASS list.
        cmd = [nvcc, "-arch=" + arch, "-ptx", "-I", str(HERE), "-I", SLANGINC,
               "-include", SHIM, cu, "-o", dst]
    else:
        # SASS cubin, with exactly the flags tools/build_all.py uses (the shim is a
        # no-op from sm_70, so one .cu serves every architecture).
        cmd = [nvcc, "-arch=" + arch, "-cubin", "-I", str(HERE), "-I", SLANGINC,
               "-include", SHIM, cu, "-o", dst]
    py23_run(cmd, check=True)
    return dst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "build", "kernels"),
                    help="output directory (build/kernels/<sub>/<stem>.fatbin)")
    ap.add_argument("--build", default=os.path.join(ROOT, "build"),
                    help="dir holding build/<sub>/<ker>.cu (tools/build_all.py) and build/sm_35")
    ap.add_argument("--archs", default=ARCHS,
                    help="comma-separated SASS archs, or 'none' for a PTX-only set")
    ap.add_argument("--ptx", default="90",
                    help="compute capability of the forward-compat PTX image (default 90)")
    ap.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"))
    ap.add_argument("--fatbinary", default=os.environ.get("FATBINARY", "fatbinary"))
    ap.add_argument("--jobs", default=multiprocessing.cpu_count(), type=int)
    ap.add_argument("--no-sm35", action="store_true")
    a = ap.parse_args(argv)

    build = a.build
    out = a.out
    makedirs(out)
    # the kernel set's build ID (tools/gen_kernel_table.py); the sm_35 cubins
    # must come from the same kernel sources
    kid = os.path.join(build, "sbz_kernels.id")
    if not os.path.exists(kid):
        raise SystemExit("missing %s (run tools/build_all.py first)" % kid)
    kid35 = os.path.join(build, "sm_35", "sbz_kernels.id")
    if not a.no_sm35 and (not os.path.exists(kid35) or
                          open(kid35, "rb").read() != open(kid, "rb").read()):
        raise SystemExit("%s is missing or differs from %s: the sm_35 cubins are from other "
                         "kernel sources; rerun `pixi run -e kepler build-sm35`" % (kid35, kid))
    if a.archs.lower() == "none":
        sass_archs = []
    else:
        sass_archs = [x.strip() for x in a.archs.split(",") if x.strip()]

    tmp = os.path.join(build, "_fatbin_tmp")
    makedirs(tmp)
    t0 = time.time()
    jobs = []                      # tuple for compile_one
    per_kernel = []                # (stem, [ (sm, kind, file), ... ]) in image order

    for ker, sub, cubin in KERNEL_MAP:
        cu = os.path.join(build, sub, "%s.cu" % ker)
        if not os.path.exists(cu):
            raise SystemExit("missing %s (run tools/build_all.py first)" % cu)
        stem = cubin[:-len(".cubin")]
        imgs = []
        # fatbinary's image3 `sm=` is the bare compute capability (35, 50, ...).
        sm35_cubin = os.path.join(build, "sm_35", sub, cubin)
        if os.path.exists(sm35_cubin):
            imgs.append(("35", "elf", sm35_cubin))
        elif not a.no_sm35:
            raise SystemExit(
                "missing %s\n  run `pixi run -e kepler build-sm35` to build the sm_35 "
                "cubins, or pass --no-sm35 to skip them" % sm35_cubin)
        for arch in sass_archs:
            s = "sm_%s" % arch
            img = os.path.join(tmp, "%s_%s.sass" % (sub, s))
            jobs.append((ker, sub, s, str(cu), str(img), a.nvcc))
            imgs.append((arch, "elf", img))
        ptx_arch = "compute_%s" % a.ptx
        ptx = os.path.join(tmp, "%s_compute_%s.ptx" % (sub, a.ptx))
        jobs.append((ker, sub, ptx_arch, str(cu), str(ptx), a.nvcc))
        imgs.append((a.ptx, "ptx", ptx))
        per_kernel.append((sub, stem, imgs))

    total_size = 0
    built = 0
    pool = multiprocessing.pool.ThreadPool(a.jobs)
    try:
        print("compiling %d images for %d kernels with %d worker(s)" %
              (len(jobs), len(KERNEL_MAP), a.jobs))
        sys.stdout.flush()
        pool.map(compile_one, jobs)
        for sub, stem, imgs in per_kernel:
            d = os.path.join(out, sub)
            makedirs(d)
            fat = os.path.join(d, "%s.fatbin" % stem)
            cmd = [a.fatbinary, "--create=" + str(fat), "-64"] + \
                  ["--image3=kind=%s,sm=%s,file=%s" % (kind, sm, f)
                   for sm, kind, f in imgs]
            py23_run(cmd, check=True)
            total_size += os.path.getsize(fat)
            built += 1
            print("* %s (%.1f KB, %d images)" % (fat, os.path.getsize(fat) / 1e3, len(imgs)))
            sys.stdout.flush()
        open(os.path.join(out, "sbz_kernels.id"), "wb").write(open(kid, "rb").read())
    finally:
        pool.close()
        pool.join()
        shutil.rmtree(tmp, ignore_errors=True)
    wall = time.time() - t0
    print("done: %d fatbins in %.1f s, %.1f MB" % (built, wall, total_size / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main())
