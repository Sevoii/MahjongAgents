#!/bin/bash
#SBATCH --job-name=wwyd
# Resources (cores, memory, GPU, time, array size) are set by submit.sh from config.json. Do not sbatch this directly.
set -uo pipefail
KIND=$1
MINUTES=$2
cd "$SLURM_SUBMIT_DIR"
module purge >/dev/null 2>&1 || true
MOD=$(cat "$WWYD_VENV/.module" 2>/dev/null || true)
if [ -n "$MOD" ]; then module load "$MOD"; fi
source "$WWYD_VENV/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
[ "$KIND" = gpu ] && nvidia-smi -L
python worker.py "$KIND" --minutes "$MINUTES"
# refresh the progress summary now and then (one task per array, not all of them)
if [ "${SLURM_ARRAY_TASK_ID:-1}" = 1 ]; then python report.py; fi
