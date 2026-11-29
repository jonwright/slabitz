#!/bin/bash
# T20 L40S timing of prototypes A and B against base, rounds interleaved in one job (as
# bench/t04_runs.sbatch). Submit from the worktree after `. env.sh`:
#   sbatch -w frcrg-gpu5l40s-01 bench/t20_runs.sbatch [ROUNDS]
# Libraries: base = this worktree's build, proto-a = wt/t20-proto-a, proto-b = wt/t20-proto-b.
# Results: $SLABITZ_DEV_ROOT/tmp/t20-exec-parallel/results/<job>/<tag>-r<n>.json
#SBATCH --partition=low-gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=02:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --job-name=slabitz-t20
#SBATCH --output=../../tmp/t20-exec-parallel/t20-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
: "${SLABITZ_DEV_ROOT:?source env.sh before sbatch}"
. "$SLABITZ_DEV_ROOT/env.sh"
ROUNDS=${1:-3}
WT=$SLABITZ_DEV_ROOT/wt
OUT=$SLABITZ_DEV_ROOT/tmp/t20-exec-parallel/results/${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
echo "node $(hostname) job ${SLURM_JOB_ID:-} harness $(git rev-parse --short HEAD) $(date -Is)"
nvidia-smi --query-gpu=name,pci.bus_id,utilization.gpu,memory.used --format=csv,noheader
lib() {
    case $1 in
    base) echo "$WT/t20-exec-parallel/build/libslabitz.so" ;;
    a) echo "$WT/t20-proto-a/build/libslabitz.so" ;;
    b) echo "$WT/t20-proto-b/build/libslabitz.so" ;;
    esac
}
gate() {  # gate <tag> <round> LIBNAME -- gate args
    local tag=$1 r=$2 l=$3; shift 4
    echo "=== $tag round $r $(date +%T)"
    SLABITZ_LIB="$(lib "$l")" timeout 1800 python3 bench/gate.py -o "$OUT/$tag-r$r.json" "$@" \
        || echo "FAILED $tag r$r rc=$?"
}
ONLY=()
for ds in silicon_u16 silicon_u32 ceo2_u32; do for m in mask0 maskmax-1; do for c in pac-zstd zstd3; do
    ONLY+=(--only "$c/${ds}_$m/sync"); done; done; done
for c in pac-zstd zstd3; do ONLY+=(--only "$c/thaumatin_u16_mask0/sync"); done
for r in $(seq 1 "$ROUNDS"); do
    for l in base a b; do gate main-$l "$r" $l -- "${ONLY[@]}" --frames 16; done
    for f in 1 64; do for l in base b; do
        gate f$f-$l "$r" $l -- --only pac-zstd/silicon_u16_mask0/sync --only zstd3/silicon_u16_mask0/sync --frames $f
    done; done
done
echo "done $(date -Is)"
