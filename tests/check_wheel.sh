#!/bin/bash
# Check a slabitz wheel on this machine's GPU, and write one log to send back.
#
#   tests/check_wheel.sh slabitz-<version>-<platform>.whl
#
# Run it with the Python that has the test packages (numpy, h5py, hdf5plugin, pytest),
# a C compiler and make on PATH: `pixi run bash tests/check_wheel.sh WHEEL`, or set
# PYTHON. The wheel goes into a virtual environment of its own, build/check_wheel/venv.
#   1. the package's tests on the installed wheel, and three examples;
#   2. tests/run_suite_kernel_dir.sh on the wheel's kernels, with the C library built
#      from this checkout (no slangc or nvcc needed).
# SLABITZ_EXAMPLES: the directory of the real detector files; the tests that need them
# FAIL without it. A step that fails does not stop the others.
# The checkout must be of the wheel's version, without kernels of another one in build/.
set -u
[ $# -eq 1 ] && [ -f "$1" ] || { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
WHEEL="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$(command -v "${PYTHON:-python3}")"
want="$(sed -n 's/^#define SBZ_KERNELS_ID "\(.*\)"/\1/p' "$ROOT/src/sbz_kernels_gen.h")"
for id in "$ROOT"/build/sbz_kernels.id "$ROOT"/build/*/sbz_kernels.id; do
    [ ! -f "$id" ] || [ "$(cat "$id")" = "$want" ] ||
        { echo "$(dirname "$id") holds kernels of another version: use a clean checkout" >&2; exit 2; }
done
OUT="$ROOT/build/check_wheel"
LOG="$ROOT/build/check_wheel.log"
rm -rf "$OUT"
mkdir -p "$OUT"
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 SLABITZ_SKIP_EXTERNAL=1
unset PYTHONPATH SLABITZ_LIB SLABITZ_KERNEL_DIR
failed=""
step() {  # step NAME CMD...
    local name="$1" t0=$SECONDS; shift
    echo "== $name"
    if "$@"; then echo "== $name: PASS ($((SECONDS - t0)) s)"
    else echo "== $name: FAIL ($((SECONDS - t0)) s)"; failed="$failed $name"; fi
}
outside() { (cd / && PYTHONSAFEPATH=1 "$@"); }  # so that `import slabitz` is the wheel's
main() {
    echo "wheel:  $(basename "$WHEEL")"
    echo "commit: $(git -C "$ROOT" describe --always --dirty 2>/dev/null)"
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu \
        --format=csv,noheader
    step install install_wheel
    local vpy="$OUT/venv/bin/python" pkg
    pkg="$(outside "$vpy" -c 'import os, slabitz; print(os.path.dirname(slabitz.__file__))')"
    case "$pkg" in "$OUT"/venv/*) ;; *) echo "the wheel is not installed ($pkg)"; return 1;; esac
    echo "kernel ID: $(cat "$pkg/kernels/sbz_kernels.id")"
    step package-tests outside env SLABITZ_TEST_INSTALLED=1 timeout 900 "$vpy" -m pytest \
        -p no:cacheprovider -q -rs "$ROOT/tests/test_python.py"
    for e in quickstart hdf5_roundtrip bench_simple; do
        step "example-$e" outside timeout 600 "$vpy" "$ROOT/examples/$e.py"
    done
    step build-library make -C "$ROOT" build/libslabitz_internal.so build/fuzz_encode \
        build/fuzz_host_walk
    step suite env PYTHON="$vpy" bash "$ROOT/tests/run_suite_kernel_dir.sh" "$pkg/kernels"
    for f in "$ROOT"/build/suite_*.log; do  # the end of every log that does not end in PASS
        tail -n 1 "$f" | grep -q '^PASS' && continue
        echo "-- $(basename "$f")"; tail -n 25 "$f"
    done
    [ -z "$failed" ] && echo "ALL PASS" || { echo "FAILED:$failed"; return 1; }
}
install_wheel() {
    "$PY" -m venv --system-site-packages "$OUT/venv" &&
        "$OUT/venv/bin/python" -m pip install -q --no-deps --no-index "$WHEEL"
}
rm -f "$ROOT"/build/suite_*.log
main 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
echo "log: $LOG"
exit "$rc"
