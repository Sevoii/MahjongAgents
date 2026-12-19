"""Control-variate check on finished cluster results (no new simulation).

The walls of a problem are rebuilt from its seed: run_discard_simulation draws all N attempt-0 walls first
(`walls = [[maker.layout(rng)] for _ in range(N)]` right after `rng = default_rng(seed)`), so simulation j of every
discard used walls[j]. Rerolled simulations (~4%) ran on a replacement wall that cannot be rebuilt; their features
come from the attempt-0 wall, which only weakens the correlation: the attempt-0 walls are i.i.d. uniform, so the
features still have exactly the known mean and the corrected estimator stays unbiased.

Features of simulation j (all with known means):
  A  for each discard d and each of our next m draws k = 1..m (our queue under stable_wall: live[offset + 4k]):
     1 if the tile is an ukeire tile of the hand left after discarding d. Mean = (#unseen copies of those kinds)/121,
     since every non-fixed wall position is uniform over the 121 unseen tiles.
     Plus the number of dora and red fives among those m draws.
  B  A + the shanten of each opponent's starting hand (mean estimated from 20,000 extra walls).
Estimator: mean(Y - beta'(X - mu)) with beta from 5-fold cross-fitting (fit on 4 folds, apply to the 5th), so the
reported variance reduction is not flattered by in-sample fitting.  VRF = Var(Y) / Var(residual).

    python control_variate.py <cluster problems dir> <out.jsonl> [--m 8] [--procs 20]
Appends one line per problem to out.jsonl as it goes and skips problems already there (resumable).
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
RED_IDS = (16, 52, 88)
N_MC = 20000


def shanten_of(counts):
    import epsilon_rs
    return epsilon_rs.shanten(list(counts), 0)


def ukeire(hand13):
    """Kinds that lower the shanten of the 13-tile hand (kinds 0-33)."""
    c = np.bincount(hand13, minlength=34)
    s0 = shanten_of(c)
    out = []
    for k in range(34):
        if c[k] >= 4:
            continue
        c[k] += 1
        best = min(shanten_of(c - np.eye(34, dtype=int)[x]) for x in range(34) if c[x] > 0)
        c[k] -= 1
        if best < s0:
            out.append(k)
    return out, s0


def features(p, walls, m, opp, maker, pos):
    """[N, F] feature matrix and the known means [F] (opponent-shanten means filled in by the caller)."""
    from mjsim.tiles import parse_tile
    hand = [t // 4 for t in maker.hand_ids] + [maker.drawn_id // 4]
    dora_ind = parse_tile(p["dora_indicator"])[0]
    dora = (dora_ind // 9 * 9 + (dora_ind % 9 + 1) % 9) if dora_ind < 27 else (
        27 + (dora_ind - 27 + 1) % 4 if dora_ind < 31 else 31 + (dora_ind - 31 + 1) % 3)
    free = maker.free
    live = np.array([w["live"] for w in walls])                           # [N, 70]
    ours = live[:, [pos.offset + 4 * k for k in range(1, m + 1)]]          # [N, m] our next m draws (ids)
    cols, mus, names = [], [], []
    for d in p["discards"]:
        dk = parse_tile(d)[0]
        h = list(hand)
        h.remove(dk)
        U, _ = ukeire(np.array(h))
        isU = np.isin(ours // 4, U)
        mu = np.isin(free // 4, U).mean()
        for k in range(m):
            cols.append(isU[:, k]); mus.append(mu); names.append(f"uke_{d}_{k + 1}")
    cols.append((ours // 4 == dora).sum(1)); mus.append(m * (free // 4 == dora).mean()); names.append("dora")
    cols.append(np.isin(ours, RED_IDS).sum(1)); mus.append(m * np.isin(free, RED_IDS).mean()); names.append("red")
    X = np.column_stack(cols).astype(float)
    if opp:
        sh = np.array([[shanten_of(np.bincount(np.array(w["haipai"][s]) // 4, minlength=34))
                        for s in range(4) if s != pos.offset] for w in walls], float)
        X = np.column_stack([X, sh])
        names += ["opp_sh_1", "opp_sh_2", "opp_sh_3"]
    return X, np.array(mus), names


def crossfit_resid(Y, Xc, folds=5, seed=0):
    n = len(Y)
    idx = np.random.default_rng(seed).permutation(n)
    r = np.empty(n)
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        A = np.column_stack([np.ones(len(tr)), Xc[tr]])
        beta = np.linalg.lstsq(A, Y[tr], rcond=None)[0][1:]
        r[te] = Y[te] - Xc[te] @ beta
    return r


def one(args):
    path, m = args
    from mjsim.discard import Position, WallMaker
    r = json.load(open(path))
    p = next(x for x in PROBLEMS if x["source"] == r["source"])
    T = r["raw"]["tiles"]
    D = np.array(r["raw"]["deltas"], float)
    N = D.shape[1]
    pos = Position(p["hand"], p["draw"], p["seat"], p["round"], p["dora_indicator"])
    maker = WallMaker(pos, red_fives=True)
    rng = np.random.default_rng(int(r["seed"]))
    walls = [maker.layout(rng) for _ in range(N)]
    XB, muA, names = features(p, walls, m, True, maker, pos)
    XA = XB[:, :-3]
    rng2 = np.random.default_rng(int(r["seed"]) ^ 0x5EED)   # independent walls for the opponent-shanten means
    mc = [maker.layout(rng2) for _ in range(N_MC)]
    sh = np.array([[shanten_of(np.bincount(np.array(w["haipai"][s]) // 4, minlength=34))
                    for s in range(4) if s != pos.offset] for w in mc], float)
    muB = np.concatenate([muA, sh.mean(0)])
    XAc, XBc = XA - muA, XB - muB
    b = T.index(r["alt"])
    out = {"source": r["source"], "D": len(T), "rerolls": r.get("rerolls"), "quantities": []}
    targets = [(f"{a}-{r['alt']}", D[T.index(a)] - D[b], "diff") for a in r["answers"]]
    targets += [(t, D[i], "level") for i, t in enumerate(T)]
    for name, Y, kind in targets:
        vY = Y.var(ddof=1)
        rA, rB = crossfit_resid(Y, XAc), crossfit_resid(Y, XBc)
        out["quantities"].append({"name": name, "kind": kind, "mean": Y.mean(), "se": np.sqrt(vY / N),
                                  "mean_A": rA.mean(), "se_A": np.sqrt(rA.var(ddof=1) / N),
                                  "mean_B": rB.mean(), "se_B": np.sqrt(rB.var(ddof=1) / N),
                                  "vrf_A": vY / rA.var(ddof=1), "vrf_B": vY / rB.var(ddof=1)})
    return out


def init():
    global PROBLEMS
    PROBLEMS = json.load(open(PROJECT / "problems.json", encoding="utf-8"))
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cluster_dir")
    ap.add_argument("out")
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["source"] for l in open(a.out) if l.strip()}
    files = sorted(f for f in Path(a.cluster_dir).glob("*.json") if f.stem not in done)
    if a.limit:
        files = files[:a.limit]
    print(f"{len(done)} done already, {len(files)} to go", flush=True)
    with Pool(a.procs, initializer=init) as pool, open(a.out, "a") as fo:
        for i, res in enumerate(pool.imap_unordered(one, [(str(f), a.m) for f in files]), 1):
            fo.write(json.dumps(res) + "\n")
            fo.flush()
            if i % 50 == 0:
                print(f"  {i}/{len(files)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
