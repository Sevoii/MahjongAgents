#!/bin/bash
# Resource test, run after setup.sh: one GPU job and one CPU job with the same cores, memory and GPU request that
# submit.sh gives the real workers (from config.json). Each simulates one problem and reports throughput, CPU use,
# peak memory and (GPU) how the time splits between the network and everything else. Nothing is written to the real
# results directory; output goes to <scratch>/wwyd-test.
#   bash resource_test/run_bench.sh          # both
#   bash resource_test/run_bench.sh gpu      # or: cpu
set -euo pipefail
cd "$(dirname "$0")/.."
WHICH=${1:-both}

cfg() { python3 -c "import json,sys; c=json.load(open('config.json')); v=c[sys.argv[1]]; print(v.format(netid=c['netid']) if isinstance(v, str) else v)" "$1"; }
VENV=$(cfg venv_dir)
[ -x "$VENV/bin/python" ] || { echo "Run setup.sh first."; exit 1; }
TEST="$(dirname "$(cfg results_dir)")/wwyd-test"
mkdir -p "$TEST/logs" "$TEST/cache"
common=(--parsable --export=ALL,WWYD_VENV="$VENV",WWYD_TEST="$TEST" --output="$TEST/logs/%x-%j.out")

if [ "$WHICH" != cpu ]; then
  # the real slots_gpu first, then larger batches; n_sims as in the real run (2 discards x n_sims rounds per phase)
  id=$(sbatch "${common[@]}" --job-name=wwyd-bench-gpu --time=00:40:00 --gres=gpu:1 \
       --cpus-per-task="$(cfg gpu_cores_per_worker)" --mem="$(cfg gpu_mem)" \
       resource_test/bench.sbatch gpu --slots "$(cfg slots_gpu)" 2048 512 --n-sims "$(cfg n_sims)" --budget-min 34)
  echo "GPU test: job $id"
fi
if [ "$WHICH" != gpu ]; then
  # a CPU worker is much slower: fewer simulations, enough for its rate and memory
  id=$(sbatch "${common[@]}" --job-name=wwyd-bench-cpu --time=00:30:00 \
       --cpus-per-task="$(cfg cpu_cores_per_worker)" --mem="$(cfg cpu_mem)" \
       resource_test/bench.sbatch cpu --slots "$(cfg slots_cpu)" --n-sims 500 --budget-min 25)
  echo "CPU test: job $id"
fi
echo "Logs: $TEST/logs    Results: $TEST/bench-*.json    After a job ends: jobstats <jobid>"
