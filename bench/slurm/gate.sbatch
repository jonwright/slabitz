#!/bin/bash
# Benchmark gate on an idle L40S (docs/archive/dev/T03_bench_gate.md). Submit from the worktree:
#   sbatch bench/slurm/gate.sbatch                measure, write the baseline, then --noise
#   sbatch bench/slurm/gate.sbatch --compare      any gate.py arguments instead; --compare
#                                                 runs on any hpc7 L40S (another node than the
#                                                 baseline's: wall limit +20%, not +5%); add
#     -w $(SLABITZ_GATE_GPU=l40s python3 bench/gate.py --baseline-node) for the baseline's node
# The log goes to $SLABITZ_DEV_ROOT/results/gate-<job>.out (results/ when run outside the root
# needs SLABITZ_DEV_ROOT set; sbatch reads the --output line before this script runs, so the
# log path is relative to the submit directory: ../../results from wt/<task>).
# One CPU class (T19b, reports/T19b.md Part C): the ESRF L40S nodes are the same GPU, PCIe
# link (gen4 x16, 26.8 GB/s pinned) and kernel times, but frcrg-gpu5l40s-01 (feature hpc8) has
# an EPYC 9355 and the ten others (hpc7) an EPYC 9454. Cells whose host walk is most of the
# call (stock LZ4, 8 kB blocks) ran x1.30-1.55 on hpc7 against an hpc8 baseline; Slurm
# already places the job's CPUs on the GPU's NUMA node, and numactl binding changed nothing.
# The baseline is written on hpc7 (ten nodes); gate.py fails a compare across CPU models.
# One hpc7 node is excluded: gpu5l40s-04 copies 16.5-16.7 GB/s host to host on one thread, the
# seven others probed 21.8-22.1 (2026-12-17), and its host-bound cells ran x1.38. gate.py
# records the host copy figure and fails a compare from a host more than 15% below the baseline.
#SBATCH --partition=low-gpu
#SBATCH --constraint=hpc7
#SBATCH --exclude=gpu5l40s-04
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=02:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --job-name=slabitz-gate
#SBATCH --output=../../results/gate-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
: "${SLABITZ_DEV_ROOT:?set SLABITZ_DEV_ROOT (source env.sh before sbatch)}"
. "$SLABITZ_DEV_ROOT/env.sh"
echo "node $(hostname) job ${SLURM_JOB_ID:-} commit $(git rev-parse --short HEAD) $(date -Is)"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
sbz build
if [ $# -gt 0 ]; then
    timeout 6000 python3 bench/gate.py "$@"
else
    rc=0
    timeout 3000 python3 bench/gate.py --write-baseline || rc=$?
    timeout 3000 python3 bench/gate.py --noise || rc=$?
    exit $rc
fi
