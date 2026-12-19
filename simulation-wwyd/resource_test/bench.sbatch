#!/bin/bash
#SBATCH --job-name=wwyd-bench
# Started by resource_test/run_bench.sh, which sets cores, memory, GPU and time from config.json exactly as submit.sh
# does for the real workers. Do not sbatch this directly.
set -uo pipefail
KIND=$1
shift
cd "$SLURM_SUBMIT_DIR"
module purge >/dev/null 2>&1 || true
MOD=$(cat "$WWYD_VENV/.module" 2>/dev/null || true)
if [ -n "$MOD" ]; then module load "$MOD"; fi
source "$WWYD_VENV/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
# keep every cache off /home (about 10 GB on Adroit)
export XDG_CACHE_HOME="$WWYD_TEST/cache" CUDA_CACHE_PATH="$WWYD_TEST/cache/nv" TRITON_CACHE_DIR="$WWYD_TEST/cache/triton"
echo "job $SLURM_JOB_ID on $(hostname): $SLURM_CPUS_PER_TASK cores, ${SLURM_MEM_PER_NODE} MB requested"
SMI=""
if [ "$KIND" = gpu ]; then
  nvidia-smi -L
  nvidia-smi --query-gpu=driver_version,name,memory.total --format=csv
  # utilization every 2 s (a MIG slice reports [N/A]: then rely on the bench's own timing split)
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 2 \
    > "$WWYD_TEST/logs/gpu-util-$SLURM_JOB_ID.csv" 2>&1 &
  SMI=$!
fi
python resource_test/bench.py "$KIND" --out "$WWYD_TEST/bench-$KIND-$SLURM_JOB_ID.json" "$@"
status=$?
[ -n "$SMI" ] && kill "$SMI" 2>/dev/null
exit $status
