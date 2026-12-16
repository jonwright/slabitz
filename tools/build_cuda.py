"""Compile Slang zstd kernels to a CUDA cubin plus a kernel-name map.

Pipeline:  .slang  --slangc -target cu-->  .cu  --nvcc -cubin-->  .cubin

The Slang CUDA target emits ``extern "C" __global__`` functions, so each
kernel's CUDA symbol equals its Slang function name (no mangling); the name map
is therefore identity, but it mirrors bslz4_to_sparse's fatbin+maps convention.

Toolchain:
  * slangc  shader-slang v2026.22: --slangc, else $SLANGC, else the in-repo
            third_party/slang/bin/slangc (tools/fetch_slangc.sh), else PATH
  * nvcc    CUDA 12.x: --nvcc, else $NVCC, else PATH
"""
from __future__ import print_function, division

import argparse
import io
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
from py23 import run as py23_run, makedirs  # noqa: E402


def run(cmd):
    print("  +", " ".join(cmd))
    sys.stdout.flush()
    py23_run(cmd, check=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("slang_files", nargs="+")
    vendored = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "third_party", "slang", "bin", "slangc")
    p.add_argument("--slangc", default=os.environ.get(
        "SLANGC", vendored if os.path.isfile(vendored) else "slangc"))
    p.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"))
    p.add_argument("--arch", default=os.environ.get("CUDA_ARCH", "sm_89"))
    p.add_argument("--slang-profile", default="sm_6_0")
    p.add_argument("--entries", nargs="+", required=True)
    p.add_argument("--outdir", default="build")
    a = p.parse_args(argv)

    outdir = a.outdir
    makedirs(outdir)

    combined = os.path.join(outdir, "slabitz_kernels.slang")
    with open(combined, "w") as fo:
        for f in a.slang_files:
            fo.write("// -----  %s  -----\n" % f)
            fo.write(io.open(f, encoding="utf-8").read())
            fo.write("\n")

    cu_file = os.path.join(outdir, "slabitz_kernels.cu")
    cmd = [a.slangc, str(combined), "-target", "cu", "-profile", a.slang_profile, "-o", str(cu_file)]
    for e in a.entries:
        cmd += ["-entry", e]
    run(cmd)

    cubin = os.path.join(outdir, "slabitz_kernels.cubin")
    run([a.nvcc, "-arch=" + a.arch, "-cubin", str(cu_file), "-o", str(cubin)])

    with open(os.path.join(outdir, "slabitz_kernels.json"), "w") as fo:
        json.dump({e: e for e in a.entries}, fo, indent=2)

    print("Wrote", cubin, "+", os.path.join(outdir, "slabitz_kernels.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
