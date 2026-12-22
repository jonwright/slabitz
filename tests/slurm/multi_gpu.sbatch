#!/bin/bash
# T26: multi-GPU checks on the POWER9 node with two V100s (Slurm partition low-p9gpu).
# Submit from the worktree root, after `sbz build-fatbins` (build/kernels, portable) and,
# for the full suite, `sbz build --arch sm_70` (the V100 per-kernel set, in the cache):
#   sbatch tests/slurm/multi_gpu.sbatch             run_multi_gpu.py, then what `sbz test`,
#                                                   `sbz test-kernels` and `sbz pytest` run
#   sbatch tests/slurm/multi_gpu.sbatch --quick     run_multi_gpu.py only
#   sbatch tests/slurm/multi_gpu.sbatch --package   run_multi_gpu.py and tests/test_python.py
# Python: P9_IMAGE=<apptainer image> runs python3 in an image (the full suite passes with
# /data/id11/jon/p9env/sif/p9imaged11.sif: Python 3.14, numpy, h5py 3.16, hdf5plugin,
# bitshuffle, pytest); PYTHON=<ppc64le python3> another one; default the node's
# /usr/bin/python3 (numpy 1.17, h5py 2.10: some h5py checks fail there). zstd and LZ4
# come from tests/zstd_compat.py and tests/lz4_compat.py (stdlib or ctypes over libzstd
# and liblz4). The log is build/multi_gpu-<job>.out.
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
# an x86 conda environment (env.sh) in the submitting shell exports its compiler flags
# and its triplet as BUILD and HOST (pac-zstd's Makefile reads BUILD as its build dir)
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS DEBUG_CFLAGS DEBUG_CXXFLAGS DEBUG_CPPFLAGS BUILD HOST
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
    export PATH="$(dirname "${PY[0]}"):$PATH"   # scripts that call `python3` get it too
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
    [ "$rc" = 3 ] && { echo "NOT RUN: $name (an optional input is missing)"; return 0; }
    [ "$rc" = 0 ] || fail=1
    return "$rc"
}

# 1) the library, as release.yml builds the ppc64le wheel's
mkdir -p build/ppc64le
stage build-lib $CC -O2 -Wall -Wextra -std=c99 -D_POSIX_C_SOURCE=200809L -Iinclude \
    -fPIC -fvisibility=hidden -DSBZ_EXPORT_INTERNAL -shared \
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
    export SLABITZ_LIB="$TREE/build/libslabitz_internal.so"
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
    # kernels as `sbz build` links them: this GPU's per-kernel set from the shared cache
    # in build/, the portable set as build/kernels (built on the login node:
    # `sbz build --arch sm_70`; the source key must match this tree)
    ARCH="sm_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)"
    KEY="$(cd "$TREE" && /usr/bin/python3 tools/kernel_sources.py)"
    SET="$SLABITZ_DEV_ROOT/kernels/$KEY/$ARCH"
    if [ ! -f "$SET/sbz_kernels.id" ]; then
        echo "no $SET: run  sbz build --arch $ARCH  on the login node"; exit 1
    fi
    for e in "$SET"/*; do
        [ "$(basename "$e")" = sbz_kernels_gen.h ] || ln -sfn "$e" "$TREE/build/$(basename "$e")"
    done
    # (plain readlink: -f gives a path of this node only; a relative link starts at build/)
    # (`sbz build-fatbins` after a local build leaves a directory there, not a link)
    PORTABLE="$(readlink "$REPO/build/kernels" || echo kernels)"
    case "$PORTABLE" in /*) ;; *) PORTABLE="$REPO/build/$PORTABLE" ;; esac
    ln -sfn "$PORTABLE" "$TREE/build/kernels"
    echo "kernels: $SET (+ portable $PORTABLE)"
    unset SLABITZ_KERNEL_DIR
    # pac-zstd (the encoders' reference, ext/ in the dev root) is built for x86 only: build
    # it natively in the tree (libpac.so and its check_rfc validator); PAC_LIB points the
    # encode tests at it
    PAC_SRC="${SLABITZ_DEV_ROOT:-}/ext/pac-zstd"
    if [ -f "$PAC_SRC/Makefile" ]; then
        rm -rf "$TREE/pac-zstd"
        mkdir -p "$TREE/pac-zstd"
        tar -C "$PAC_SRC" --exclude='./build*' --exclude=./.git -cf - . | tar -C "$TREE/pac-zstd" -xf -
        (stage pac-zstd make -s -j8 -C "$TREE/pac-zstd" CC=$CC BUILD=build build/libpac.so build/check_rfc) &&
            export PAC_LIB="$TREE/pac-zstd/build/libpac.so" || fail=1
    fi
    # tools/edu_oracle.py compiles its reference decoder on first use: build it here
    (cd "$TREE" && stage edu-oracle /usr/bin/python3 -c \
        "import sys; sys.path.insert(0, 'tools'); import edu_oracle; print(edu_oracle.build('$CC'))") || fail=1
    # `sbz test`, `sbz test-kernels`, `sbz pytest`, with this Python (in the image if any)
    RUN=()
    [ -n "${P9_IMAGE:-}" ] && RUN=(apptainer exec --nv "${binds[@]}" "$P9_IMAGE")
    # the [test] list of tests/suite.txt (T30: one list); an entry is a script and its arguments
    while read -r line; do
        if [ "$line" = tests/run_install.py ]; then
            # needs a compiler, readelf and cuda.h (the same on every platform), which the
            # image lacks: the node's own Python and gcc
            (cd "$TREE" && CC=$CC PATCHELF=true stage test:run_install timeout 900 env \
                CUDA_PATH="$SLABITZ_DEV_ROOT/env/.pixi/envs/default" /usr/bin/python3 $line) || fail=1
            continue
        fi
        # shellcheck disable=SC2086
        (cd "$TREE" && stage "test:$(basename ${line%% *} .py)" timeout 900 "${PY[@]}" $line < /dev/null) || fail=1
    done < <(cd "$TREE" && /usr/bin/python3 tests/suite.py test)
    (cd "$TREE" && stage test-kernels "${RUN[@]}" bash tests/run_kernel_scripts.sh) || fail=1
    (cd "$TREE" && stage pytest timeout 7200 "${PY[@]}" -m pytest -p no:cacheprovider -q tests \
        --deselect "tests/test_suite.py::test_script[run_install]") || fail=1
fi

echo "multi_gpu.sbatch: $([ "$fail" = 0 ] && echo 'all passed' || echo 'FAILED')"
exit "$fail"
