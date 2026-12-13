#!/bin/bash
# T26: multi-GPU checks on the POWER9 node with two V100s (Slurm partition low-p9gpu).
# Submit from the worktree root, after `sbz build-fatbins` (build/kernels holds sm_70):
#   sbatch tests/slurm/multi_gpu.sbatch             run_multi_gpu.py, run_api.py, the pytest suite
#   sbatch tests/slurm/multi_gpu.sbatch --quick     run_multi_gpu.py only
#   sbatch tests/slurm/multi_gpu.sbatch --package   run_multi_gpu.py and tests/test_python.py
# Python: PYTHON=<ppc64le python3>, or P9_IMAGE=<apptainer image> to run python3 in an
# image (e.g. /data/id11/jon/p9env/sif/p9imaged11.sif: Python 3.14, numpy 2.5, h5py 3.16,
# hdf5plugin 7.1, pytest 9, cupy), default the node's /usr/bin/python3 (numpy 1.17,
# h5py 2.10, pytest 4.6). None of them had the module zstandard on 2026-12-13, which
# run_api.py and most suite scripts import: those fail with ModuleNotFoundError.
# The log is build/multi_gpu-<job>.out.
#
# Neither the Makefile nor pixi has a ppc64le target: the library is built here with the
# node's system gcc, with the flags and sources of .github/workflows/release.yml (host C
# only, no CUDA headers), into build/ppc64le/libslabitz.so, and the portable kernels in
# build/kernels are used. The x86 pixi environment is not used (do not run it here):
# Python is the system python3 (numpy, pytest) with the user site off (an x86 numpy in
# ~/.local breaks it). Tests that run `make` or load build/libslabitz.so by path
# (run_api.py, the pytest suite) run in a scratch copy of the tree,
# build/ppc64le/tree, built natively there with the Makefile, so the worktree's x86
# build/ is never touched. Tests that need an x86-only external (pac-zstd) are skipped
# with SLABITZ_SKIP_EXTERNAL=1.
#SBATCH --partition=low-p9gpu
#SBATCH --gres=gpu:2
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --job-name=slabitz-multi-gpu
#SBATCH --output=build/multi_gpu-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
REPO="$PWD"
[ -f "$REPO/include/slabitz.h" ] || { echo "submit from the worktree root" >&2; exit 2; }
[ -f "$REPO/build/kernels/sbz_kernels.id" ] ||
    { echo "no build/kernels/sbz_kernels.id: run sbz build-fatbins first" >&2; exit 2; }

# only the system toolchain: an inherited x86 environment (env.sh) must not leak in
export PATH="/usr/bin:/bin:$PATH"
unset LD_LIBRARY_PATH PYTHONPATH CONDA_PREFIX PYTHONHOME
# PY_EXTRA_PATH: directories put on PYTHONPATH (e.g. a stand-in for a missing module)
EXTRA="${PY_EXTRA_PATH:-}"
[ -n "$EXTRA" ] && export PYTHONPATH="$EXTRA"
export PYTHONNOUSERSITE=1
if [ -n "${P9_IMAGE:-}" ]; then
    # the working directory must exist in the image, or apptainer starts in $HOME:
    # bind /gpfs (Slurm gives the real /gpfs path of /data)
    binds=()
    [ -d /gpfs ] && binds=(--bind /gpfs)
    PY=(apptainer exec --nv "${binds[@]}" "$P9_IMAGE" python3)
else
    PY=("${PYTHON:-/usr/bin/python3}")
fi
CC=/usr/bin/gcc
if [ -n "${SLABITZ_DEV_ROOT:-}" ]; then
    export SLABITZ_EXAMPLES="${SLABITZ_EXAMPLES:-$SLABITZ_DEV_ROOT/data/real}"
    export SLABITZ_SYNTH="${SLABITZ_SYNTH:-$SLABITZ_DEV_ROOT/data/synth/current}"
fi
export SLABITZ_SKIP_EXTERNAL=1
export SLABITZ_KERNEL_DIR="$REPO/build/kernels"

echo "node $(hostname) $(uname -m) job ${SLURM_JOB_ID:-} commit $(git rev-parse --short HEAD) $(date -Is)"
nvidia-smi --query-gpu=index,name,driver_version,utilization.gpu,memory.used --format=csv,noheader
echo "gcc: $($CC --version | head -1)"
echo "python: $("${PY[@]}" -c 'import sys, numpy; print(sys.version.split()[0], "numpy", numpy.__version__)')"
echo "kernels: $SLABITZ_KERNEL_DIR ($(cat "$SLABITZ_KERNEL_DIR/sbz_kernels.id"))"

fail=0
stage() {  # stage NAME CMD...: run, report, remember a failure
    local name="$1" t0 rc
    shift
    echo "== $name: $*"
    t0=$(date +%s)
    "$@"
    rc=$?
    echo "== $name: rc=$rc ($(( $(date +%s) - t0 )) s)"
    [ "$rc" = 0 ] || fail=1
    return "$rc"
}

# 1) the library, as release.yml builds the ppc64le wheel's
mkdir -p build/ppc64le
stage build-lib $CC -O2 -Wall -Wextra -std=c99 -D_POSIX_C_SOURCE=200809L -Iinclude \
    -fPIC -fvisibility=hidden -shared \
    src/host_walk.c src/sbz_cuda.c src/sbz_chain.c src/sbz_encode.c \
    -o build/ppc64le/libslabitz.so -ldl || exit 1

# 2) the T26 checks (both GPUs required)
SLABITZ_LIB="$REPO/build/ppc64le/libslabitz.so" SLABITZ_REQUIRE_MULTI_GPU=1 \
    stage run_multi_gpu timeout 1800 "${PY[@]}" tests/run_multi_gpu.py

MODE="${1:-}"
if [ "$MODE" = "--package" ]; then
    # the Python package tests need no zstandard; build/libslabitz.so by path is not used
    SLABITZ_LIB="$REPO/build/ppc64le/libslabitz.so" \
        stage test_python timeout 1800 "${PY[@]}" -m pytest -p no:cacheprovider -q tests/test_python.py
elif [ "$MODE" != "--quick" ]; then
    # 3) the single-GPU suite, in a native scratch copy of the tree
    TREE="$REPO/build/ppc64le/tree"
    rm -rf "$TREE"
    mkdir -p "$TREE"
    tar -C "$REPO" --exclude=./build --exclude=./.git --exclude=./.pixi --exclude=./third_party \
        -cf - . | tar -C "$TREE" -xf -
    cp -a "$REPO/third_party" "$TREE/third_party" 2>/dev/null || true
    # the fuzz binaries too: the tests' own `make` calls must then have nothing to do
    # (inside an image there may be no compiler)
    stage make-tree make -s -C "$TREE" CC=$CC PATCHELF=true all build/fuzz_encode \
        build/fuzz_host_walk || exit 1
    export SLABITZ_LIB="$TREE/build/libslabitz.so"
    export PYTHONPATH="$TREE${EXTRA:+:$EXTRA}"
    if [ -n "${P9_IMAGE:-}" ]; then
        # the ASan fuzz binaries were linked by the host gcc: give them its sanitizer
        # runtimes inside the image (copies; nothing else on that path)
        mkdir -p "$TREE/build/hostlibs"
        for l in libasan.so libubsan.so; do
            f=$($CC -print-file-name=$l)
            [ -e "$f" ] && cp -L "$(readlink -f "$f")" "$TREE/build/hostlibs/$(objdump -p "$f" | awk '/SONAME/ {print $2}')"
        done
        ls "$TREE/build/hostlibs"
        export APPTAINERENV_LD_LIBRARY_PATH="$TREE/build/hostlibs"
    fi
    (cd "$TREE" && stage run_api timeout 1800 "${PY[@]}" tests/run_api.py) || fail=1
    (cd "$TREE" && stage pytest timeout 7200 "${PY[@]}" -m pytest -p no:cacheprovider -q tests) || fail=1
fi

echo "multi_gpu.sbatch: $([ "$fail" = 0 ] && echo 'all passed' || echo 'FAILED')"
exit "$fail"
