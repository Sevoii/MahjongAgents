# OUR END (WSL Ubuntu): setup.sh + submit.sh (fake sbatch) + two CPU workers on a copy of the bundle.
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
T=~/wwyd-e2e; rm -rf $T; mkdir -p $T/bin
cp -r /mnt/c/Users/a/PycharmProjects/MahjongAgents-wt/wwyd/simulation-wwyd $T/bundle
cd $T/bundle
python3 - <<'PY'
import json, os
c = json.load(open("config.json"))
c.update(netid=os.environ["USER"], results_dir=os.path.expanduser("~/wwyd-e2e/scratch/{netid}/wwyd-results"),
         venv_dir=os.path.expanduser("~/wwyd-e2e/scratch/{netid}/wwyd-venv"), torch="torch==2.16.0",
         torch_index_url="https://download.pytorch.org/whl/cpu", n_sims=30, cpu_workers=2, gpu_workers=1)
json.dump(c, open("config.json", "w"), indent=1)
PY
# fake sbatch: print args, return an id
cat > $T/bin/sbatch <<'SB'
#!/bin/bash
echo "sbatch $*" >> ~/wwyd-e2e/sbatch.log; echo $((RANDOM+1000))
SB
chmod +x $T/bin/sbatch; export PATH=$T/bin:$PATH
export PATH="$(dirname "$(uv python find 3.12)"):$PATH"
bash setup.sh 2>&1 | tail -15
bash submit.sh 2>&1
cat ~/wwyd-e2e/sbatch.log
# run the job script as slurm would, twice in parallel (two array tasks)
V=$(python3 -c "import json;c=json.load(open('config.json'));print(c['venv_dir'].format(netid=c['netid']))")
for i in 1 2; do SLURM_SUBMIT_DIR=$PWD SLURM_CPUS_PER_TASK=2 SLURM_ARRAY_TASK_ID=$i SLURM_ARRAY_JOB_ID=777 WWYD_VENV=$V timeout 300 bash run_worker.sbatch cpu 6 > $T/task$i.log 2>&1 & done; wait
tail -4 $T/task1.log; tail -3 $T/task2.log
ls ~/wwyd-e2e/scratch/a/wwyd-results/claims | head
