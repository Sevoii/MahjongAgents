"""Test of grouped ("antithetic") walls for the discard simulation, run locally.

A copy of mjsim.discard.run_discard_simulation in which simulation n uses variant (n % K) of base wall (n // K):
the live wall is cut into blocks of 4 (one go-around; with stable_wall, column j of every block is seat oya+j's
queue), block 0 (our draw and the first draws of the seats before us), positions 68-69, the haipai and the dead
wall stay fixed, and blocks 1-16 are transformed:

  rot     K=4  rotate the 4 positions inside every block by r = 0..3 (each live tile goes to each seat once)
  rev     K=2  reverse the order of blocks 1-16 (early draws become late ones)
  rotrev  K=8  both
  iid     K=1  the original scheme (independent walls)

Every variant of a uniformly random wall is again uniformly random with the same fixed tiles, so each simulation
is unbiased; the K simulations of a group are dependent, so standard errors are computed over group means.
A reroll (round over before our decision) replaces the base wall of that group for that simulation's attempt.

    python antithetic_walls.py --source nanikiru-2111 --scheme rot --n-sims 2496 --out out.json [--resume]

Results so far are saved to out.json.partial every --save-every seconds (default 60), with a `done` mask; jobs run
group by group, so the finished part is always whole groups (analyze_antithetic.py reads partial files). --resume
continues from out.json.partial after an interruption.
"""
import argparse
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
LIVE, BLOCKS = 70, range(1, 17)   # blocks 1..16 = positions 4..67
K_OF = {"iid": 1, "rev": 2, "rot": 4, "rotrev": 8}


def variant(layout: dict, scheme: str, v: int) -> dict:
    if scheme == "iid" or v == 0:
        return layout
    rot = v % 4 if scheme in ("rot", "rotrev") else 0
    rev = (v // 4 if scheme == "rotrev" else v) if scheme in ("rev", "rotrev") else 0
    old = layout["live"]
    new = list(old)
    for b in BLOCKS:
        src = (17 - b) if rev else b            # block reversal: 1 <-> 16, 2 <-> 15, ...
        for j in range(4):
            new[4 * b + j] = old[4 * src + (j + rot) % 4]
    out = dict(layout)
    out["live"] = new
    return out


def write_atomic(path: Path, obj):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":")))
    os.replace(tmp, path)


def run_grouped(p, agent, n_sims, scheme, seed, slots=256, threads=None, max_rerolls=50,
                checkpoint=None, save_every=60.0, resume=None, meta=None):
    """`checkpoint`: path rewritten every `save_every` s with the results so far (`done` marks finished entries).
    `resume`: a previous checkpoint of the same run (same seed and settings): its finished entries are kept and
    only the rest is simulated (the base walls are the same, being drawn first from the seed)."""
    import riichienv_ext as X
    from mjsim.discard import (T_END_KYOKU, T_HORA, T_REACH_ACC, T_RYUKYOKU, Position, WallMaker, _force_ours,
                               stable_rule)

    K = K_OF[scheme]
    assert n_sims % K == 0
    pos = Position(p["hand"], p["draw"], p["seat"], p["round"], p["dora_indicator"])
    maker = WallMaker(pos, red_fives=True)
    targets = [maker.discard_id(d) for d in p["discards"]]
    D, N = len(targets), int(n_sims)
    rng = np.random.default_rng(seed)
    base = [[maker.layout(rng)] for _ in range(N // K)]     # base[group][attempt]

    def wall_of(job, attempt):
        g, v = divmod(job % N, K)
        versions = base[g]
        while len(versions) <= attempt:
            versions.append(maker.layout(rng))
        return variant(versions[attempt], scheme, v)

    if hasattr(agent, "reset"):
        agent.reset()
    n_jobs = D * N
    S = min(slots, n_jobs)
    env = X.VecEnv(S, np.zeros(0, np.uint64), rule=stable_rule(None), threads=threads, game_mode="4p-red-half")
    deltas = np.zeros((D, N), np.int32)
    won, dealt, draw, fin = (np.zeros((D, N), bool) for _ in range(4))
    attempts = np.zeros((D, N), np.int16)
    rerolls, seconds0 = 0, 0.0
    if resume:
        deltas[:] = resume["deltas"]
        won[:], dealt[:], draw[:], fin[:] = resume["won"], resume["dealt_in"], resume["draw"], resume["done"]
        attempts[:] = resume["attempts"]
        rerolls, seconds0 = resume["rerolls"], resume["seconds"]
    # job = discard * N + simulation, queued group by group (all variants and discards of group 0, then group 1,
    # ...), so that the finished part at any time is made of whole groups
    queue = deque((d * N + j, 0) for j in range(N) for d in range(D) if not fin[d, j])
    done = int(fin.sum())

    class Slot:
        job = -1

    state = [Slot() for _ in range(S)]

    def results():
        out = {"deltas": deltas.tolist(), "won": won.tolist(), "dealt_in": dealt.tolist(), "draw": draw.tolist(),
               "done": fin.tolist(), "attempts": attempts.tolist(), "rerolls": rerolls,
               "seconds": seconds0 + time.perf_counter() - t0}
        out.update(meta or {})
        return out

    def start(g):
        st = state[g]
        if not queue:
            st.job = -1
            return
        st.job, st.attempt = queue.popleft()
        st.prefix, st.delta, st.won, st.dealt_in, st.draw = True, 0, False, False, False
        env.start_game_from_round(g, wall_of(st.job, st.attempt), pos.scores, pos.bakaze, pos.oya, pos.honba,
                                  pos.kyotaku, seed=int(rng.integers(1 << 63)))

    for g in range(S):
        start(g)
    seat_ = pos.seat
    t0 = last = saved = time.perf_counter()
    done0 = done
    while done < n_jobs:
        q = env.poll()
        finished = []
        evo, oco = q["ev_offsets"], q["oc_offsets"]
        et, ea, eg, ocd = q["ev_type"], q["ev_actor"], q["ev_target"], q["oc_deltas"]
        for g, st in enumerate(state):
            if st.job < 0:
                continue
            k = 4 * g + seat_
            oi = int(oco[k])
            for r in range(int(evo[k]), int(evo[k + 1])):
                t = et[r]
                if t == T_REACH_ACC and ea[r] == seat_:
                    st.delta -= 1000
                elif t == T_HORA or t == T_RYUKYOKU:
                    st.delta += int(ocd[oi][seat_])
                    if t == T_HORA:
                        st.won |= int(ea[r]) == seat_
                        st.dealt_in |= int(eg[r]) == seat_ and int(ea[r]) != seat_
                    else:
                        st.draw = True
                    oi += 1
                elif t == T_END_KYOKU:
                    finished.append(g)
                    if st.prefix:
                        if st.attempt >= max_rerolls:
                            raise RuntimeError(f"simulation {st.job}: {st.attempt + 1} rerolls in a row")
                        queue.appendleft((st.job, st.attempt + 1))
                        rerolls += 1
                        st.job = -1
                        break
                    d, j = divmod(st.job, N)
                    deltas[d, j], won[d, j], dealt[d, j], draw[d, j] = st.delta, st.won, st.dealt_in, st.draw
                    attempts[d, j], fin[d, j] = st.attempt, True
                    done += 1
                    st.job = -1
                    break
        if done >= n_jobs:
            break
        n = int(q["n_decisions"])
        ctrl = np.zeros((S, 4), bool)
        ctrl[[g for g, st in enumerate(state) if st.job >= 0]] = True
        agent.controlled = ctrl
        actions = np.asarray(agent.act(q)).astype(np.int16)
        ex = getattr(agent, "exact", None)
        exact = np.full(n, -1, np.int32) if ex is None else np.array(ex, np.int32)
        gi, se = q["game_idx"], q["seat"]
        mine = ctrl[gi, se] if n else np.zeros(0, bool)
        if n and not mine.all():
            rnd = env.random_actions(int(rng.integers(1 << 63)))
            actions[~mine] = rnd[~mine]
            exact[~mine] = -1
        _force_ours(q, state, pos, targets, N, maker.drawn_id, actions, exact)
        env.step(actions, exact=exact)
        for g in finished:
            start(g)
        now = time.perf_counter()
        if now - last > 30:
            last = now
            print(f"  {done}/{n_jobs} ({(done - done0) / (now - t0):.1f} rounds/s)", flush=True)
        if checkpoint and now - saved > save_every:
            saved = now
            write_atomic(checkpoint, results())
    return results()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--scheme", choices=list(K_OF), required=True)
    ap.add_argument("--n-sims", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--slots", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-every", type=float, default=60, help="seconds between saves of <out>.partial")
    ap.add_argument("--resume", action="store_true", help="continue from <out>.partial if it exists")
    a = ap.parse_args()
    out = Path(a.out)
    partial = out.with_name(out.name + ".partial")

    import torch
    torch.set_num_threads(a.threads)
    os.environ.setdefault("EPSILON_WEIGHTS", str(PROJECT / "weights" / "epsilon-prism-v760"))
    from mjagents import load_agent

    p = next(x for x in json.load(open(PROJECT / "problems.json", encoding="utf-8")) if x["source"] == a.source)
    agent = load_agent("epsilon_prism", device="cpu")
    meta = dict(source=a.source, scheme=a.scheme, K=K_OF[a.scheme], n_sims=a.n_sims, seed=a.seed,
                tiles=p["discards"], answers=p["answers"], alt=p["alt"])
    resume = None
    if a.resume and partial.exists():
        resume = json.loads(partial.read_text())
        if any(resume.get(k) != v for k, v in meta.items()):
            sys.exit(f"{partial} is from a different run (source/scheme/n_sims/seed differ)")
        print(f"resuming: {sum(map(sum, resume['done']))} simulations already done", flush=True)
    print(f"{a.source} {a.scheme} K={K_OF[a.scheme]} n={a.n_sims} discards={p['discards']}", flush=True)
    r = run_grouped(p, agent, a.n_sims, a.scheme, a.seed, a.slots, a.threads,
                    checkpoint=partial, save_every=a.save_every, resume=resume, meta=meta)
    write_atomic(out, r)
    partial.unlink(missing_ok=True)
    print(f"done: {a.n_sims * len(p['discards'])} rounds in {r['seconds']:.0f} s, rerolls {r['rerolls']}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
