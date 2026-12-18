# SPDX-License-Identifier: MIT
"""Decision agreement of a fast agent configuration with a reference one, decision by decision.

    uv run python mjagents/bench/agree.py model_s --ref amp=none --cand amp=fp16,kv_cache=true --games 16

The reference agent plays all four seats of every game; the candidate sees exactly the same polls and answers every
row too, but only the reference's answers are committed and played, so both stay on the same game (a candidate
difference never compounds into a different game). Forced rows (one legal action) are skipped. Agreement is reported
per kind of the reference's answer (discard, riichi, chi, pon, kan, win, kyushu, pass, kan select) together with the
exact legal-list pick for agents that set ``exact`` (Miai: which physical copy / which call).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from mjagents import default_env_factory, load_agent
from mjagents.match import answer_poll

KINDS = ["discard"] * 37 + ["riichi", "chi", "chi", "chi", "pon", "kan", "win", "kyushu", "pass"]


def parse_kw(s: str) -> dict:
    out = {}
    for part in filter(None, (s or "").split(",")):
        k, v = part.split("=", 1)
        low = v.lower()
        out[k] = (None if low in ("none", "null") else True if low == "true" else False if low == "false"
                  else int(v) if v.lstrip("-").isdigit() else float(v) if v.replace(".", "", 1).isdigit() else v)
    return out


def agree(name: str, ref_kw: dict, cand_kw: dict, games: int, seed: int, device: str, slots=None):
    ref = load_agent(name, device=device, **ref_kw)
    cand = load_agent(name, device=device, **cand_kw)
    env = default_env_factory()(min(slots or games, games), np.arange(games, dtype=np.uint64) + np.uint64(seed))
    for a in (ref, cand):
        if hasattr(a, "reset"):
            a.reset()
    omni = any(getattr(a, "needs_omniscient", False) for a in (ref, cand))
    tot, same, same_exact, n_exact = {}, {}, {}, {}
    rows_out = []                                       # (kind, ref, cand) of every disagreement
    secs = {"ref": 0.0, "cand": 0.0}
    done = 0
    while True:
        p = env.poll(omniscient=omni) if omni else env.poll()
        done += int(p["done"].sum())
        if p["all_done"]:
            break
        n = int(p["n_decisions"])
        live = p["game_id"] >= 0
        own = np.where(live[:, None], np.zeros((1, 4), int), -1)
        # candidate first (no commit: answer_poll commits to its agent list only)
        cand.controlled = own == 0
        t = time.perf_counter()
        ca = np.asarray(cand.act(p)).astype(np.int16)
        secs["cand"] += time.perf_counter() - t
        cex = getattr(cand, "exact", None)
        cex = None if cex is None else np.asarray(cex).copy()
        exact = np.full(n, -1, np.int32)
        t = time.perf_counter()
        ra, _ = answer_poll(p, ["ref"], [ref], own, exact=exact)
        secs["ref"] += time.perf_counter() - t
        if hasattr(cand, "commit"):
            cand.commit(ra)
        if n:
            mask = p["mask"].astype(np.uint64)
            pop = np.array([bin(int(m)).count("1") for m in mask])
            ks = p["kan_select"].astype(bool)
            for i in np.flatnonzero(pop > 1):
                k = "kan select" if ks[i] else KINDS[int(ra[i])]
                tot[k] = tot.get(k, 0) + 1
                ok = ca[i] == ra[i]
                same[k] = same.get(k, 0) + int(ok)
                if cex is not None and exact[i] >= 0:
                    n_exact[k] = n_exact.get(k, 0) + 1
                    same_exact[k] = same_exact.get(k, 0) + int(ok and cex[i] == exact[i])
                if not ok:
                    rows_out.append((k, int(ra[i]), int(ca[i])))
        if (exact >= 0).any():
            env.step(ra, exact=exact)
        else:
            env.step(ra)
    for a in (ref, cand):
        if hasattr(a, "close"):
            a.close()
    return tot, same, same_exact, n_exact, rows_out, secs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("agent")
    ap.add_argument("--ref", default="", help="reference agent kwargs, k=v,k=v")
    ap.add_argument("--cand", default="", help="candidate agent kwargs, k=v,k=v")
    ap.add_argument("--games", type=int, default=16)
    ap.add_argument("--slots", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    tot, same, se, ne, diff, secs = agree(a.agent, parse_kw(a.ref), parse_kw(a.cand), a.games, a.seed, a.device,
                                          a.slots)
    T, S = sum(tot.values()), sum(same.values())
    print(f"{a.agent}  ref {a.ref or '-'}  vs  cand {a.cand or '-'}  ({a.games} games, ref {secs['ref']:.1f}s, "
          f"cand {secs['cand']:.1f}s)")
    print(f"  all non-forced decisions: {S}/{T} agree ({100 * S / max(T, 1):.3f}%), {T - S} differ")
    for k in sorted(tot, key=lambda k: -tot[k]):
        ex = f"   exact pick {se.get(k, 0)}/{ne[k]}" if ne.get(k) else ""
        print(f"    {k:<10} {same[k]:>7}/{tot[k]:<7} {100 * same[k] / tot[k]:7.3f}%{ex}")
    if diff:
        from collections import Counter
        top = Counter((k, r, c) for k, r, c in diff).most_common(8)
        print("  most common differences (kind, ref action, cand action): " + ", ".join(f"{t}x{n}" for t, n in top))


if __name__ == "__main__":
    main()
