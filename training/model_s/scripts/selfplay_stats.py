# SPDX-License-Identifier: MIT
"""Play-style stats of a self-play output directory (records_*.npz|json), optionally with the Stage 0 mismatch check.

    python scripts/selfplay_stats.py runs/selfplay/try200 [--mismatch runs/round_base_1ep/best_00091000 --mismatch-games 20 --amp fp16]

Per seat-round rates (win, deal-in, riichi, call), round outcomes (tsumo / ron / draw), game length, bust rate, the
starting-seat rank table (all four seats, whoever plays them) and the learner's behaviour entropy (its rows only). Writes <dir>/stats.json.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from mjtrain_model_s.selfplay.records import load_records

EV_CHI, EV_PON, EV_DAIMINKAN, EV_REACH_ACCEPTED, EV_HORA = 4, 5, 6, 11, 12
OC_HORA = 0


def round_stats(r):
    ev, ky, oc = r.ev, r.ky, r.oc
    starts = ky["event_row"].astype(np.int64)
    bounds = np.append(starts, len(ev["type"]))
    c = dict(rounds=0, seat_rounds=0, wins=0, tsumo_rounds=0, ron_rounds=0, draw_rounds=0, deal_ins=0, riichi=0,
             called=0, win_points=0, riichi_wins=0, dealer_wins=0)
    for i in range(len(starts)):
        a, b = bounds[i], bounds[i + 1]
        t, act = ev["type"][a:b], ev["actor"][a:b]
        c["rounds"] += 1
        c["seat_rounds"] += 4
        riichi = set(act[t == EV_REACH_ACCEPTED].tolist())
        c["riichi"] += len(riichi)
        c["called"] += len(set(act[np.isin(t, (EV_CHI, EV_PON, EV_DAIMINKAN))].tolist()))
        rows = np.flatnonzero((oc["event_row"] >= a) & (oc["event_row"] < b))
        hora = [j for j in rows if oc["kind"][j] == OC_HORA]
        if not hora:
            c["draw_rounds"] += 1
            continue
        tsumo = any(oc["actor"][j] == oc["target"][j] for j in hora)
        c["tsumo_rounds" if tsumo else "ron_rounds"] += 1
        if not tsumo:
            c["deal_ins"] += 1
        for j in hora:
            w = int(oc["actor"][j])
            c["wins"] += 1
            c["win_points"] += int(oc["deltas"][j][w])
            c["riichi_wins"] += w in riichi
            c["dealer_wins"] += w == int(ky["oya"][i])
    return c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--mismatch", default=None, help="checkpoint the learner played with")
    ap.add_argument("--mismatch-games", type=int, default=20)
    ap.add_argument("--amp", choices=("bf16", "fp16", "none"), default="fp16", help="autocast the learner played with")
    ap.add_argument("--temperature", type=float, default=1.0)
    a = ap.parse_args(argv)
    recs = [g for p in sorted(glob.glob(str(a.dir / "records_*.npz"))) for g in load_records(p)]
    tot = {}
    rounds_per_game, busts, rank_by_seat = [], 0, np.zeros((4, 4), np.int64)
    ent, forced, n_dec, n_own, final = [], 0, 0, 0, []
    for r in recs:
        for k, v in round_stats(r).items():
            tot[k] = tot.get(k, 0) + v
        rounds_per_game.append(len(r.ky["event_row"]))
        fs = np.asarray(r.meta["final_scores"])
        final.append(fs)
        busts += int((fs < 0).any())
        for s, rk in enumerate(r.meta["final_ranks"]):
            rank_by_seat[s, rk - 1] += 1
        own = r.beh["version"] >= 0          # -1: another agent's row, without recorded probabilities
        f = r.beh["forced"][own]
        forced += int(f.sum())
        n_dec += len(own)
        n_own += len(f)
        ent.append(r.beh["entropy"][own][~f])
    ent = np.concatenate(ent)
    sr, rd = tot["seat_rounds"], tot["rounds"]
    out = {
        "games": len(recs),
        "rounds_per_game": float(np.mean(rounds_per_game)),
        "bust_rate": busts / len(recs),
        "win_rate": tot["wins"] / sr,
        "deal_in_rate": tot["deal_ins"] / sr,
        "riichi_rate": tot["riichi"] / sr,
        "call_rate": tot["called"] / sr,
        "draw_rate": tot["draw_rounds"] / rd,
        "tsumo_share_of_won_rounds": tot["tsumo_rounds"] / max(1, tot["tsumo_rounds"] + tot["ron_rounds"]),
        "avg_win_points": tot["win_points"] / max(1, tot["wins"]),
        "riichi_share_of_wins": tot["riichi_wins"] / max(1, tot["wins"]),
        "dealer_share_of_wins": tot["dealer_wins"] / max(1, tot["wins"]),
        "decisions_per_game": n_dec / len(recs),
        "forced_share": forced / max(1, n_own),
        "entropy_mean_free_rows": float(ent.mean()),
        "entropy_p90_free_rows": float(np.quantile(ent, 0.9)),
        "near_greedy_share_free_rows": float((ent < 0.05).mean()),
        "avg_rank_by_start_seat": (rank_by_seat @ np.arange(1, 5) / rank_by_seat.sum(1)).tolist(),
        "rank_counts_by_start_seat": rank_by_seat.tolist(),
        "final_score_mean_by_seat": np.mean(final, 0).tolist(),
    }
    if a.mismatch:
        from mjtrain_model_s.checkpoint import ModelAgent
        from mjtrain_model_s.selfplay.check import logprob_mismatch
        model = ModelAgent(a.mismatch, device="cuda", greedy=False, kv_cache=True).model
        res = logprob_mismatch(model, recs[: a.mismatch_games], device="cuda", amp=None if a.amp == "none" else a.amp, temperature=a.temperature)
        out[f"mismatch_{a.amp}"] = {k: v for k, v in res.items() if k != "heads"} | {"heads": res["heads"]}
    (a.dir / "stats.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
