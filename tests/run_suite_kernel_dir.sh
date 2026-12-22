#!/bin/bash
# Run the regression suite against one kernel directory (the per-kernel fatbins).
#
#   tests/run_suite_kernel_dir.sh DIR
#
# DIR is what SLABITZ_KERNEL_DIR points at (e.g. build/kernels or a PTX-only set).
# It runs the [test] list of tests/suite.txt, less [not-kernel-dir]. A script passes
# with exit 0 and a `compared N` line with N > 0 (tests/outcome.py); exit 3 (not run)
# is a FAIL here. This script rebuilds NOTHING: build/libslabitz_internal.so
# and the kernel directory must already exist (the chain tests' internal `make -s`
# is a no-op once the library is up to date).
set -e
set -o pipefail
DIR="${1:?usage: run_suite_kernel_dir.sh DIR}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
# Run from the project's pixi environment (`pixi shell`, or set PYTHON to its
# python, e.g. PYTHON=$ROOT/.pixi/envs/default/bin/python3 on a machine without
# pixi): zstandard/numpy versions matter for the test vectors.
PY="${PYTHON:-python3}"
echo "kernel dir: $DIR"
echo "lib:        $ROOT/build/libslabitz_internal.so"
echo "python:     $(command -v "$PY")"
export SLABITZ_KERNEL_DIR="$DIR"
fail=0
run() {  # run NAME CMD...
  local name="$1"; shift
  printf '%-20s' "$name"
  if (cd "$ROOT" && timeout 900 "$@" </dev/null >"$ROOT/build/suite_$name.log" 2>&1) &&
     n="$(grep -E '^compared [0-9]+( |$)' "$ROOT/build/suite_$name.log" | tail -1 | awk '{print $2}')" &&
     [ -n "$n" ] && [ "$n" -gt 0 ]; then
    echo " PASS (compared $n)"
  else
    echo " FAIL (see build/suite_$name.log)"; fail=1
  fi
}
# the [test] list of tests/suite.txt (T30: one list), less its [not-kernel-dir] entries;
# the unshuffle tests find their fatbin through SLABITZ_KERNEL_DIR (tests/kparams.py)
while read -r line; do
  # shellcheck disable=SC2086  # an entry is a script and its arguments
  set -- $line
  run "$(basename "$1" .py)" "$PY" "$ROOT/$1" "${@:2}"
done < <(cd "$ROOT" && python3 tests/suite.py test --kernel-dir)
exit $fail
