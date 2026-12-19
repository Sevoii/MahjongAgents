#!/bin/bash
# Submit the simulation jobs (run after setup.sh; running it again later is safe: finished work is skipped):
#   bash submit.sh          # CPU and GPU workers
#   bash submit.sh cpu      # only CPU workers   (or: bash submit.sh gpu)
# Each kind is submitted as `chained_rounds` job arrays, each starting when the previous one ends, so the whole run
# fits the 4-hour limit per job without anyone resubmitting by hand. Workers with nothing left to do exit at once.
set -euo pipefail
cd "$(dirname "$0")"
WHICH=${1:-both}

cfg() { python3 -c "import json,sys; c=json.load(open('config.json')); v=c[sys.argv[1]]; print(v.format(netid=c['netid']) if isinstance(v, str) else v)" "$1"; }
VENV=$(cfg venv_dir)
RESULTS=$(cfg results_dir)
[ -x "$VENV/bin/python" ] || { echo "Run setup.sh first."; exit 1; }
TIME=$(cfg time_limit)
ROUNDS=$(cfg chained_rounds)
MINUTES=$(python3 -c "h, m, s = map(int, '$TIME'.split(':')); print(h * 60 + m)")
mkdir -p "$RESULTS/logs"

submit_chain() {   # kind, array size, extra sbatch args...
  local kind=$1 n=$2; shift 2
  local prev="" id
  for r in $(seq 1 "$ROUNDS"); do
    id=$(sbatch --parsable --array=1-"$n" --time="$TIME" ${prev:+--dependency=afterany:$prev} \
         --output="$RESULTS/logs/${kind}_%A_%a.out" --export=ALL,WWYD_VENV="$VENV" "$@" \
         run_worker.sbatch "$kind" "$MINUTES")
    echo "  $kind round $r: job array $id ($n tasks)"
    prev=$id
  done
}

if [ "$WHICH" != gpu ]; then
  echo "CPU workers:"
  submit_chain cpu "$(cfg cpu_workers)" --cpus-per-task="$(cfg cpu_cores_per_worker)" --mem="$(cfg cpu_mem)"
fi
if [ "$WHICH" != cpu ]; then
  echo "GPU workers:"
  submit_chain gpu "$(cfg gpu_workers)" --gres=gpu:1 --cpus-per-task="$(cfg gpu_cores_per_worker)" --mem="$(cfg gpu_mem)"
fi
echo
echo "Check on it:  squeue -u $USER        progress:  $VENV/bin/python report.py"
echo "Logs: $RESULTS/logs     Cancel everything:  scancel -u $USER -n wwyd"
