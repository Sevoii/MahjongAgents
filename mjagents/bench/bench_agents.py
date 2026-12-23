# SPDX-License-Identifier: MIT
"""Self-play throughput of installed agents: full hanchan games with one agent in all four seats.

    uv run --all-extras python mjagents/bench/bench_agents.py miai model_s epsilon_prism --games 64 --slots 64

Per agent: model load time (not counted), then ``play_match`` on `--games` walls with `--slots` games at once. Reports
games/s, rounds/s (kyoku started, counted from each game's seat-0 stream), decisions/s and the share of wall time
spent inside the agent (the rest is the Rust engine + runner).
"""
from __future__ import annotations

import argparse
import json
import time

from mjagents import default_env_factory, load_agent, play_match


def bench(name: str, games: int, slots: int, device: str, threads, seed: int, agent_args: dict,
          warmup: int = 8, lanes: int = 1) -> dict:
    t = time.perf_counter()
    kw = dict(agent_args)
    if name not in ("random", "first", "passive"):
        kw.setdefault("device", device)
    agent = load_agent(name, **kw)
    load_s = time.perf_counter() - t
    try:
        if warmup:   # first use: CUDA graph captures, cuBLAS / allocator warm-up (not counted)
            play_match(default_env_factory(threads=threads), {name: agent}, [[name] * 4], warmup, seed=seed + 10_000,
                       slots=warmup, lanes=lanes)
        rounds = [0]

        def count_rounds(p, _actions):   # one start_kyoku row per round in every game's seat-0 stream
            ky = p["ky_offsets"]
            rounds[0] += int((ky[1::4] - ky[0:-1:4]).sum())

        res = play_match(default_env_factory(threads=threads), {name: agent}, [[name] * 4], games, seed=seed,
                         slots=slots, on_poll=count_rounds, lanes=lanes)
    finally:
        if hasattr(agent, "close"):
            agent.close()
    s = res.seconds
    return {"agent": name, "device": kw.get("device", "-"), "games": res.n_games, "slots": slots,
            "seconds": round(s, 1), "games_per_s": res.n_games / s, "s_per_game": s / res.n_games,
            "rounds": rounds[0], "rounds_per_s": rounds[0] / s,
            "decisions_per_s": res.n_decisions / s, "agent_share": res.agent_seconds[name] / s,
            "load_s": round(load_s, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("agents", nargs="+")
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--slots", type=int, default=None, help="games at once (default: --games)")
    ap.add_argument("--lanes", type=int, default=1, help="pools the slots are split into, taking turns on the GPU")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--agent-arg", action="append", default=[], metavar="NAME.KEY=VALUE")
    ap.add_argument("--json", default=None)
    ap.add_argument("--warmup", type=int, default=8, help="untimed games first (graph captures etc.); 0 = none")
    a = ap.parse_args(argv)
    cfg = {n: {} for n in a.agents}
    for kv in a.agent_arg:
        key, _, val = kv.partition("=")
        n, _, k = key.partition(".")
        try:
            val = json.loads(val)
        except ValueError:
            pass
        cfg.setdefault(n, {})[k] = val
    rows = []
    for n in a.agents:
        r = bench(n, a.games, a.slots or a.games, a.device, a.threads, a.seed, cfg.get(n, {}), a.warmup, a.lanes)
        rows.append(r)
        print(f"{r['agent']:>14} {r['device']:>5} {r['games']:>4} games / {r['slots']:>3} slots  "
              f"{r['seconds']:>8.1f} s  {r['games_per_s']:>7.3f} games/s  {r['rounds_per_s']:>7.2f} rounds/s "
              f"({r['rounds'] / r['games']:.1f}/game)  {r['s_per_game']:>7.2f} s/game  "
              f"{r['decisions_per_s']:>8.0f} dec/s  agent {100 * r['agent_share']:>4.0f}%  (load {r['load_s']} s)",
              flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
