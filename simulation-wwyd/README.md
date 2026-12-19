# wwyd discard simulations (internal, do not share further)

Simulates 1,113 "what would you discard" problems with the Epsilon Prism mahjong AI: for each problem, the accepted
answer and 1-4 alternative discards, 2,500 simulated rounds each (about 8.7 million rounds in all). Every discard of a
problem plays the same 2,500 walls; a wall whose round ends before our turn, or in an abortive draw, is dropped for all
of them. Everything is prebuilt; you only need to set it up once and submit. Written for Princeton's Adroit cluster
(Slurm).

## What you do

1. Copy this whole folder to Adroit, e.g. from your machine (VPN when off campus):

   ```
   scp -r simulation-wwyd <netid>@adroit.princeton.edu:/scratch/network/<netid>/
   ```

2. On Adroit, put your NetID in `config.json` (`"netid": "CHANGE_ME"`).

3. Set up (once, on the login node, a few minutes; it downloads PyTorch and ends with a short self-test):

   ```
   cd /scratch/network/<netid>/simulation-wwyd
   bash setup.sh
   ```

4. Submit:

   ```
   bash submit.sh
   ```

   This queues 32 CPU workers and 4 GPU workers, three times in a row (each round starts when the previous one ends;
   jobs are capped at 4 hours on Adroit). Workers take problems one at a time and skip whatever is already done, so if
   anything dies, just run `bash submit.sh` again. Each finished problem is saved right away as
   `/scratch/network/<netid>/wwyd-results/problems/<problem>.json`.

5. Check progress any time:

   ```
   /scratch/network/<netid>/wwyd-venv/bin/python report.py
   ```

6. Send back the finished problems, whenever you like (partial is fine, send again later for the rest):

   ```
   cd /scratch/network/<netid> && tar czf wwyd-results.tar.gz wwyd-results/problems* wwyd-results/summary.json
   ```

## Expected time

Roughly 4 to 8 hours of running jobs, depending on how busy the queue is (Adroit allows each user 4 GPUs and 80 CPU
cores at once for jobs up to 4 hours).

## More rounds later (only if asked)

Set `"batch": 1` in `config.json` (then 2, 3, ...) and run `bash submit.sh` again: each batch plays new walls for the
same discards and is saved in `wwyd-results/problems-b1/` etc.; `report.py` adds the batches together. Send back the
whole `wwyd-results/problems*` folders.

## If something goes wrong

* `squeue -u $USER` shows the jobs; logs are in `/scratch/network/<netid>/wwyd-results/logs/`.
* Cancel everything: `scancel -u $USER -n wwyd`. Restart: `bash submit.sh` (nothing done is lost).
* **GPU jobs fail with "torch sees no GPU"**: the PyTorch build needs a newer GPU driver than the nodes have. The CPU
  workers keep going on their own. To fix, set `"torch_index_url": "https://download.pytorch.org/whl/cu126"` in
  `config.json`, run `bash setup.sh` again, then `bash submit.sh gpu`.
* **Jobs stay pending for a long time**: that is the queue; `report.py` still shows progress from the jobs that ran.
* Anything else: send the last lines of a log file from `logs/`.
