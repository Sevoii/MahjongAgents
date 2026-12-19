"""Compare grouped-wall runs (antithetic_walls.py) with independent walls.

For each run and each quantity (every discard's mean, and answer - alt paired per wall):
  se_iid   = sd / sqrt(N): the standard error N independent walls would give (sd is the marginal sd, which grouping
             does not change)
  se_group = sd(group means) / sqrt(G): the correct standard error of the grouped run
  VRF      = se_iid^2 / se_group^2: how many times fewer simulations grouping needs for the same precision
             (its own relative error is about sqrt(2/G))
The cluster's independent-wall result for the same problem is shown for reference (mean, se).

    python analyze_antithetic.py <dir with *-<scheme>.json> <dir with cluster problem files>
"""
import glob
import json
import os
import sys

import numpy as np


def stats(x, K):
    N = len(x)
    gm = x.reshape(N // K, K).mean(axis=1)
    se_iid = x.std(ddof=1) / np.sqrt(N)
    se_grp = gm.std(ddof=1) / np.sqrt(len(gm)) if K > 1 else se_iid
    return x.mean(), se_iid, se_grp, (se_iid / se_grp) ** 2


def main(run_dir, cluster_dir):
    files = sorted(glob.glob(os.path.join(run_dir, "*-*.json")) + glob.glob(os.path.join(run_dir, "*-*.json.partial")))
    for f in files:
        if f.endswith("smoke.json") or (f.endswith(".partial") and os.path.exists(f[:-len(".partial")])):
            continue
        r = json.load(open(f))
        T, K = r["tiles"], r["K"]
        D = np.array(r["deltas"], float)
        if "done" in r:     # keep the groups whose every variant and discard is finished
            fin = np.array(r["done"], bool)
            whole = fin.reshape(len(T), -1, K).all(axis=(0, 2))
            D = D.reshape(len(T), -1, K)[:, whole].reshape(len(T), -1)
        c = json.load(open(os.path.join(cluster_dir, r["source"] + ".json")))
        CD = np.array(c["raw"]["deltas"], float)
        b = T.index(r["alt"])
        tag = " PARTIAL" if f.endswith(".partial") else ""
        print(f"\n{r['source']}  scheme={r['scheme']} K={K} N={D.shape[1]}/{r['n_sims']}{tag} "
              f"rerolls={r['rerolls']} ({r['seconds']:.0f} s)")
        print(f"  {'quantity':<10} {'mean':>8} {'se_iid':>7} {'se_grp':>7} {'VRF':>5}   cluster mean (se)")
        items = [(t, D[i], CD[i]) for i, t in enumerate(T)]
        items += [(f"{a}-{r['alt']}", D[T.index(a)] - D[b], CD[T.index(a)] - CD[b]) for a in r["answers"]]
        for name, x, cx in items:
            m, si, sg, vrf = stats(x, K)
            cse = cx.std(ddof=1) / np.sqrt(len(cx))
            print(f"  {name:<10} {m:8.1f} {si:7.1f} {sg:7.1f} {vrf:5.2f}   {cx.mean():8.1f} ({cse:.1f})")


if __name__ == "__main__":
    main(*sys.argv[1:3])
