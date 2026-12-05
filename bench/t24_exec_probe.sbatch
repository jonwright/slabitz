#!/bin/bash
# T24 Part 2 probe: slabitz zstd ExecuteSequences device time (SLABITZ_TRACE events, no syncs)
# for a few T24 cells, median over reps. For comparing kernel variants quickly.
#   sbatch bench/t24_exec_probe.sbatch "silicon_u16_mask0,ceo2_u16_mask0" [label] [slabitz root, e.g. main/]
#SBATCH --partition=low-gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=00:30:00
#SBATCH --mem=48G
#SBATCH --job-name=t24-probe
set -euo pipefail
. "${SLABITZ_DEV_ROOT:-/data/id11/jon/hdftest/slabitz}/env.sh" >/dev/null
hostname; nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
R=${3:-$PWD}; export SBZ_T24_SLABITZ_ROOT=$R
echo "label ${2:-} root $R kernels $(cat $R/build/sbz_kernels.id)"
for c in ${1//,/ }; do
    SLABITZ_TRACE=1 timeout 600 python3 bench/nvcomp_decode.py --tools slabitz --codecs zstd \
        --cases "$c" --reps 9 2>&1 | python3 -c '
from __future__ import print_function
import sys, collections
t = collections.defaultdict(list)
for line in sys.stdin:
    f = line.split()
    if f and f[0] == "gztrace" and len(f) >= 5:
        t[f[4]].append(float(f[3]) - float(f[2]))
    elif "compared" in line or "VERIFIED" in line or "Error" in line:
        print(line.rstrip())
for k in ("ExecuteSequences",):
    v = sorted(t.get(k, []))
    print("'"$c"'", k, "n", len(v), "median us %.1f" % (v[len(v) // 2] if v else -1))
'
done
