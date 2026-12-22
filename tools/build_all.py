#!/usr/bin/env python3
"""One-command build for the slabitz Slang->CUDA kernels.

Reproduces every kernel artifact from source, with no dependency on /tmp:
  transform DS tree -> build/ds
  slangc each kernel -> build/<dir>/<K>.cu   (entry `main`, symbol `main_0`)
  nvcc -cubin  each -> build/<dir>/<dir>.cubin

Each kernel is compiled as its OWN Slang module. Do not try to merge them into
one module/fatbin: the DS headers (zstdgpu_shaders.h) are include-guarded, so a
combined module compiles the shader entry bodies once under the FIRST kernel's
macro state (e.g. IS_MULTI_WAVE), silently breaking every later kernel that sets
its own. Per-kernel cubins, each loaded as its own CUDA module, are the correct
artifact. (The NVRTC helper once shipped in tools/build_cuda_fatbin.py, an
experimental fatbin path, now lives in tools/nvrtc.py.)

Tooling (in order): $SLANGC/env/--slangc then third_party/slang/bin/slangc;
$NVCC/env/--nvcc then `nvcc`. Always run slangc vendored in-repo so results don't
depend on a /tmp checkout. See tools/fetch_slangc.sh to restore slangc.

Usage:
  python3 tools/build_all.py                                   # per-kernel cubins (sm_89)
  CUDA_ARCH=sm_70 python3 tools/build_all.py                   # pick an arch
"""
from __future__ import print_function, division

import argparse
import os
import subprocess
import multiprocessing
import sys
from multiprocessing.pool import ThreadPool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
KERNELS = os.path.join(ROOT, "kernels")

sys.path.insert(0, os.path.join(ROOT, "tests"))
from py23 import run as py23_run, makedirs  # noqa: E402
# kernel -> (build subdir, cubin name). All kernels are Slang. These match the paths the test harnesses
# already take on argv (build/exec/exec.cubin etc.), so nothing else has to move.
KERNEL_MAP = [
    ("MemsetMemcpy", "mmcpy", "mmcpy.cubin"),
    ("ComputeDestBlockOffsets", "bo", "bo.cubin"),
    ("InitResources", "ir", "ir.cubin"),
    ("PropagateFseIndex", "pfi", "pfi.cubin"),
    ("DecodeHuffmanWeights", "dhw2", "dhw2.cubin"),
    ("PrefixSum", "ps", "ps.cubin"),
    ("ComputePrefixSum", "cps", "cps.cubin"),
    ("PrefixSequenceOffsets", "pso", "pso.cubin"),
    ("ParseFrames", "frames", "frames.cubin"),
    ("ParseCompressedBlocks", "pcb", "pcb.cubin"),
    ("InitFseTable", "ifs", "ifs.cubin"),
    ("DecompressHuffmanWeights", "dhw", "dhw.cubin"),
    ("InitHuffmanTableAndDecompressLiterals", "lit", "lit.cubin"),
    ("DecompressSequences", "seq", "seq.cubin"),
    ("DecompressSequencesMultiStream", "seqms", "seqms.cubin"),
    ("FinaliseSequenceOffsets", "fso", "fso.cubin"),
    ("CheckSequenceOffsets", "cso", "cso.cubin"),
    ("ExecuteSequences", "exec", "exec.cubin"),
    ("BitUnshuffleSlow", "unshuf", "unshuf.cubin"),
    ("BitUnshuffleWarp", "unshufw", "unshufw.cubin"),
    ("Lz4DecodeBlocks", "lz4", "lz4.cubin"),
    ("Lz4DecodeUnshuffle", "lz4fus", "lz4fus.cubin"),
    ("BshufWalkChunks", "bswalk", "bswalk.cubin"),
    ("BshufWalkZstd", "bswalkz", "bswalkz.cubin"),
    ("FinalizeStatus", "status", "status.cubin"),
    ("BitShuffleEncode", "bshuf_enc", "bshuf_enc.cubin"),
    ("PacParse", "pacparse", "pacparse.cubin"),
    ("Lz4EncodeBlocks", "lz4enc", "lz4enc.cubin"),
    ("ChunkCompact", "ccompact", "ccompact.cubin"),
    ("ZstdEncodeBlocks", "zstdenc", "zstdenc.cubin"),
    # centre + zigzag (kernels/lib/zigzag.slangh)
    ("BitShuffleEncodeZz", "bshuf_enc_zz", "bshuf_enc_zz.cubin"),
    ("BitUnshuffleWarpZz", "unshufw_zz", "unshufw_zz.cubin"),
    ("BitUnshuffleSlowZz", "unshuf_zz", "unshuf_zz.cubin"),
    ("Lz4DecodeUnshuffleZz", "lz4fus_zz", "lz4fus_zz.cubin"),
    ("ZigzagTail", "zztail", "zztail.cubin"),
    # sparse blocks (kernels/lib/sparse.slangh)
    ("SparseScan", "spscan", "spscan.cubin"),
    ("SparseShuffle", "spshuf", "spshuf.cubin"),
    ("PacParseSp", "pacparse_sp", "pacparse_sp.cubin"),
    ("SparseSizes", "spsizes", "spsizes.cubin"),
    ("SparseCompact", "spcompact", "spcompact.cubin"),
    ("SparseExpand", "spexpand", "spexpand.cubin"),
]


def run(cmd, **kw):
    print("  +", " ".join(str(c) for c in cmd))
    sys.stdout.flush()
    py23_run([str(c) for c in cmd], check=True, **kw)


def default_jobs():
    """The CPUs this process may use (a Slurm job's, not the node's), at most 8."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # Python 2
        n = multiprocessing.cpu_count()
    return min(n, 8)


def find_slangc(arg):
    for c in (arg, os.environ.get("SLANGC"), os.path.join(ROOT, "third_party", "slang", "bin", "slangc")):
        if c and (os.path.exists(str(c)) or c == "slangc"):
            return c
    raise SystemExit("no slangc: set SLANGC or run tools/fetch_slangc.sh")


def transform(out):
    print("* transform DS tree -> %s/ds" % out)
    run([sys.executable, os.path.join(HERE, "transform_ds_for_slang.py"), "--out", os.path.join(out, "ds")])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.environ.get("BUILD_DIR", os.path.join(ROOT, "build")))
    ap.add_argument("--arch", default=os.environ.get("CUDA_ARCH", "sm_89"))
    ap.add_argument("--slang-profile", default="sm_6_0")
    ap.add_argument("--slangc", default=os.environ.get("SLANGC"))
    ap.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"))
    ap.add_argument("--jobs", type=int, default=default_jobs(), help="kernels compiled at once")
    a = ap.parse_args(argv)

    out = a.out
    makedirs(out)
    slangc = find_slangc(a.slangc)
    print("slangc:", slangc)

    transform(out)

    def compile_kernel(entry):
        ker, sub, cubin_name = entry
        d = os.path.join(out, sub)
        makedirs(d)
        src = os.path.join(KERNELS, "%s.slang" % ker)
        cu = os.path.join(d, "%s.cu" % ker)
        run([slangc, str(src), "-target", "cu", "-profile", a.slang_profile,
             "-I", str(HERE), "-I", str(os.path.join(out, "ds")), "-entry", "main", "-o", str(cu),
             "-reflection-json", str(os.path.join(d, "%s.json" % ker))])
        # tools/slang_cuda_prevolta.h: pre-Volta wave-mask semantics (no-op on sm_70+),
        # so the same build works for any CUDA_ARCH.
        run([a.nvcc, "-arch=" + a.arch, "-cubin", "-I", str(HERE),
             "-I", str(os.path.join(ROOT, "third_party", "slang", "include")),
             "-include", "slang_cuda_prevolta.h", str(cu), "-o", str(os.path.join(d, cubin_name))])

    # each kernel is two compiler processes of its own; the first failure ends the build
    pool = ThreadPool(max(1, a.jobs))
    try:
        for _ in pool.imap_unordered(compile_kernel, KERNEL_MAP):
            pass
    finally:
        pool.terminate()

    # C launch table (param names/kinds/element sizes + numthreads) for src/sbz_chain.c
    run([sys.executable, os.path.join(HERE, "gen_kernel_table.py"), "--build", str(out)])
    print("done: kernels in %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
