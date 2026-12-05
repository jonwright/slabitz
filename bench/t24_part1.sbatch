#!/bin/bash
# T24 Part 1 on an idle L40S: nsys kernel times of nvCOMP and slabitz zstd decode on the
# 12-case matrix at two zstd block sizes, chunk dumps, kernel signatures, statistics, table.
#
#   cd $SLABITZ_DEV_ROOT/wt/t24-zstd-vs-nvcomp && sbatch bench/t24_part1.sbatch [OUTDIR]
#
# OUTDIR defaults to $TMPDIR/part1 (env.sh: tmp/<task>). Smoke test on any GPU:
#   T24_CASES=silicon_u16_mask0 T24_REPS=1 bash bench/t24_part1.sbatch OUTDIR
#SBATCH --partition=low-gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=01:30:00
#SBATCH --mem=48G
#SBATCH --job-name=t24-part1
#SBATCH --output=t24-part1-%j.log
set -euo pipefail
. "${SLABITZ_DEV_ROOT:-/data/id11/jon/hdftest/slabitz}/env.sh" >/dev/null
OUT=${1:-$TMPDIR/part1}
NSYS=${NSYS:-/cvmfs/hpc.esrf.fr/software/packages/ubuntu24.04/x86_64/cuda/13.2.1/nsight-systems-2025.6.3/bin/nsys}
REPS=${T24_REPS:-7}
CASES=${T24_CASES:-}
mkdir -p "$OUT/dump"
hostname; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv; git log --oneline -1
python3 bench/t24_part1.py ksig build "$OUT/ksig.json"
for bb in 253952 8192; do
    CUDA_MODULE_LOADING=EAGER timeout 2400 "$NSYS" profile --trace=cuda,nvtx --sample=none \
        --cpuctxsw=none -o "$OUT/z$bb" --force-overwrite true \
        python3 bench/nvcomp_decode.py --reps "$REPS" --codecs zstd --zstd-block "$bb" \
        --dump-dir "$OUT/dump" ${CASES:+--cases "$CASES"} > "$OUT/z$bb.log" 2>&1
    "$NSYS" export --type sqlite -o "$OUT/z$bb.sqlite" --force-overwrite true "$OUT/z$bb.nsys-rep" \
        > /dev/null
done
python3 bench/t24_part1.py stats "$OUT/dump" "$OUT/stats.json" > "$OUT/stats.log"
python3 bench/t24_part1.py table --sqlite "$OUT/z253952.sqlite" --block 253952 \
    --sqlite "$OUT/z8192.sqlite" --block 8192 --ksig "$OUT/ksig.json" --stats "$OUT/stats.json" \
    --md "$OUT/table.md" --json "$OUT/cells.json"
