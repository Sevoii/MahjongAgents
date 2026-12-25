# SPDX-License-Identifier: MIT
"""Four different agents at one table: a duplicate match with every agent in every seat on the same walls.

    python mjagents/bench/four_way.py --games 5000 --out runs/four_way_5000

Every wall is played 4 times, the table rotated by one seat each time, so all agents get all seats on that wall. Who
sits after whom matters too (chi only from the left), so the walls are split over the 6 circular orders of the table.
One order is one part, played in a process of its own (no GPU state carries over): its ranks and scores are saved to `--out` when it ends, and a rerun with the same settings skips
the parts already there. To extend a run, play new walls (`--seed` past the old ones) into another folder and name the
old one in `--add`: the tables then cover both. Every part records what played (weights, options, code, engine), and parts of
different or unrecorded versions are only pooled with `--mixed`. Statistics: bootstrap over walls (``mjagents.stats``).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

from mjagents import default_env_factory, load_agent, play_match
from mjagents.provenance import describe, engine, package_sha256
from mjagents.stats import format_markdown, json_safe, match_stats

AGENTS = ["epsilon_prism", "miai", "model_s", "pxr"]


def by_agent(x: np.ndarray, seating: np.ndarray) -> np.ndarray:
    """[G, R, 4] values per seat -> per agent index (`seating` [R, 4]: agent index per seat, a permutation)."""
    return np.take_along_axis(x, np.argsort(seating, axis=1)[None], axis=2)


def version_of(path: Path):
    """What played a finished part, as JSON text (None: from before this was recorded)."""
    with np.load(path) as z:
        return str(z["version"]) if "version" in z.files else None


def check_versions(paths, mixed: bool, now=None) -> None:
    """Every part was played by the same versions (and by `now`)."""
    seen = {} if now is None else {now: "this installation"}
    for p in paths:
        seen.setdefault(version_of(p), str(p))
    if len(seen) < 2 or mixed:
        return
    a, b = list(seen)[:2]
    if None in (a, b):
        why = "one of them did not record what played"
    else:
        x, y = json.loads(a), json.loads(b)
        why = "different " + ", ".join([n for n in x["agents"] if x["agents"][n] != y["agents"].get(n)]
                                       + [k for k in ("engine", "mjagents") if x[k] != y[k]])
    raise SystemExit(f"{seen[a]} and {seen[b]} were not played by the same versions ({why}): use another --out, or --mixed "
                     "to pool them anyway")


def play_part(path: Path, config: str, k: int, names, walls: int, seed: int, seating, slots: int, threads: int, others,
              mixed: bool) -> None:
    agents = {n: load_agent(n, device="cuda") for n in names}
    try:
        version = json.dumps({"agents": {n: describe(ag) for n, ag in agents.items()}, "engine": engine(),
                              "mjagents": package_sha256("mjagents")}, sort_keys=True)
        check_versions(others, mixed, version)
        print(f"part {k}: {walls * 4} games, order {[names[i] for i in seating[0]]}", flush=True)
        res = play_match(default_env_factory(threads=threads), agents, [[names[i] for i in s] for s in seating],
                         walls, seed=seed, slots=slots, progress=True)
        for n, ag in agents.items():
            st = getattr(ag, "stats", None)
            if isinstance(st, dict):   # an agent's own counters: fallbacks and mismatches should stay at 0
                print(f"  {n}: { {c: v for c, v in st.items() if isinstance(v, int)} }", flush=True)
    finally:
        for ag in agents.values():
            if hasattr(ag, "close"):
                ag.close()
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, ranks=by_agent(res.ranks, seating), scores=by_agent(res.scores, seating), config=config,
                            version=version)
    os.replace(tmp, path)
    print(f"  {res.n_games} games in {res.seconds:.0f} s ({res.n_games / res.seconds:.2f} games/s); seconds per agent: "
          f"{ {n: round(s) for n, s in res.agent_seconds.items()} }", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("agents", nargs="*", default=AGENTS, help="four agent names (default: %(default)s)")
    ap.add_argument("--games", type=int, default=5000, help="a multiple of 4")
    ap.add_argument("--slots", type=int, default=96,
                    help="games at once (96: about 10 GB of GPU memory; Miai keeps 60 MB per game)")
    ap.add_argument("--threads", type=int, default=8, help="engine threads")
    ap.add_argument("--seed", type=int, default=0, help="seed of the first wall")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--add", type=Path, nargs="+", default=[], help="folders of earlier runs to pool into the tables")
    ap.add_argument("--mixed", action="store_true", help="pool parts even if different (or unrecorded) versions played them")
    ap.add_argument("--part", type=int, default=None, help=argparse.SUPPRESS)   # play this part only (child process)
    a = ap.parse_args(argv)
    names = a.agents
    if len(set(names)) != 4 or a.games % 4 or a.games < 4:
        ap.error("needs four different agents and a number of games that is a multiple of 4")
    a.out.mkdir(parents=True, exist_ok=True)

    orders = [(0, *p) for p in permutations((1, 2, 3))]
    parts, first = [], a.seed
    for k, walls in enumerate(len(w) for w in np.array_split(np.arange(a.games // 4), len(orders))):
        if walls:
            seating = np.array([[orders[k][(s - r) % 4] for s in range(4)] for r in range(4)])
            parts.append((k, walls, first, seating))
        first += walls

    ranks, scores = [], []
    added = [p for d in a.add for p in sorted(d.glob("part*.npz")) or ap.error(f"no parts in {d}")]
    done = [p for k, *_ in parts if (p := a.out / f"part{k}.npz").exists()]
    check_versions(added + done, a.mixed)
    used = set(range(a.seed, a.seed + a.games // 4))
    for path in added:
        with np.load(path) as z:
            c = json.loads(str(z["config"]))
            walls = set(range(c["seed"], c["seed"] + c["walls"]))
            if c["names"] != names or walls & used:
                ap.error(f"{path} has other agents or walls that are already counted")
            used |= walls
            ranks.append(z["ranks"])
            scores.append(z["scores"])
    for k, walls, seed, seating in parts:
        if a.part not in (None, k):
            continue
        path = a.out / f"part{k}.npz"
        want = json.dumps({"names": names, "seed": seed, "walls": walls, "seating": seating.tolist()})
        if a.part is not None:
            play_part(path, want, k, names, walls, seed, seating, a.slots, a.threads, added + done, a.mixed)
            return
        if not path.exists():
            subprocess.run([sys.executable, __file__, *(sys.argv[1:] if argv is None else argv), "--part", str(k)],
                           check=True)
        with np.load(path) as z:
            if str(z["config"]) != want:
                raise SystemExit(f"{path} is from another run: choose another --out")
            ranks.append(z["ranks"])
            scores.append(z["scores"])

    st = match_stats(np.concatenate(ranks), np.concatenate(scores), np.tile(np.arange(4), (4, 1)), names)
    text = format_markdown(st, title=" vs ".join(names))
    (a.out / "result.md").write_text(text + "\n", encoding="utf-8")
    (a.out / "result.json").write_text(json.dumps(json_safe(st), indent=1), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
