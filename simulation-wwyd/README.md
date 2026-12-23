# wwyd discard simulations (internal, do not share further)

Simulates 1,051 "what would you discard" problems with the Epsilon Prism mahjong AI: for each problem, the accepted
answer and 1-4 alternative discards, 20,000 simulated rounds each (about 66 million rounds in all). The other 62 of the
1,113 problems in `problems.json` already have their 20,000 rounds and are skipped (`done.json`). Every discard of a
problem plays the same 20,000 walls; a wall whose round ends before our turn, or in an abortive draw, is dropped for all
of them. Everything is prebuilt; you only need to set it up once and submit. Written for Princeton's Adroit cluster
(Slurm).

## What you do

1. On Adroit, clone the branch (the repo is private: GitHub asks for your user name and a personal access token):

   ```
   cd /scratch/network/<netid>
   git clone --depth 1 -b wwyd-simulation https://github.com/Sevoii/MahjongAgents.git
   ```

2. On Adroit, put your NetID in `config.json` (`"netid": "CHANGE_ME"`).

3. Set up (once, on the login node, a few minutes; it downloads PyTorch and Epsilon's weights and ends with a short self-test):

   ```
   cd /scratch/network/<netid>/MahjongAgents/simulation-wwyd
   bash setup.sh
   ```

4. Submit:

   ```
   bash submit.sh gpu
   ```

   This queues 4 GPU workers, eight times in a row (each round starts when the previous one ends;
   jobs are capped at 4 hours on Adroit). Workers take problems one at a time and skip whatever is already done, so if
   anything dies, just run `bash submit.sh` again. Each finished problem is saved right away as
   `/scratch/network/<netid>/wwyd-results-20k/problems-b1/<problem>.json`.

5. Check progress any time:

   ```
   /scratch/network/<netid>/wwyd-venv/bin/python report.py
   ```

6. Send back the finished problems, whenever you like (partial is fine, send again later for the rest):

   ```
   cd /scratch/network/<netid> && tar czf wwyd-results-20k.tar.gz wwyd-results-20k/problems* wwyd-results-20k/summary.json
   ```

## Expected time

At most about 28 hours with 4 GPUs running all the time: that is at the ~165 rounds/s per GPU of the earlier 20,000-round
run. The Epsilon Prism in these wheels is faster (compiled network), so expect less; `bash resource_test/run_bench.sh gpu`
measures it. GPU workers print "Epsilon Prism compiled" at the top of their log and stop if that mode is not available.
`bash submit.sh` without `gpu` also queues CPU workers, but each takes 1.5 to 3 hours per problem and adds little.

Updating an older clone: `git pull` and run `bash setup.sh` again before submitting (it replaces the
simulator in the existing environment).

## More rounds later (only if asked)

Set `"batch": 2` in `config.json` (then 3, 4, ...) and run `bash submit.sh` again: each batch plays new walls for the
same discards and is saved in `wwyd-results-20k/problems-b2/` etc.; `report.py` adds the batches together. Send back the
whole `wwyd-results-20k/problems*` folders.

## If something goes wrong

* `squeue -u $USER` shows the jobs; logs are in `/scratch/network/<netid>/wwyd-results-20k/logs/`.
* Cancel everything: `scancel -u $USER -n wwyd`. Restart: `bash submit.sh` (nothing done is lost).
* **GPU jobs fail with "torch sees no GPU"**: the PyTorch build needs a newer GPU driver than the nodes have. The CPU
  workers keep going on their own. To fix, set `"torch_index_url": "https://download.pytorch.org/whl/cu126"` in
  `config.json`, run `bash setup.sh` again, then `bash submit.sh gpu`.
* **Jobs stay pending for a long time**: that is the queue; `report.py` still shows progress from the jobs that ran.
* Anything else: send the last lines of a log file from `logs/`.
