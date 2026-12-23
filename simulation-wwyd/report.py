"""Progress so far, safe to run at any time (also while jobs run): `python report.py`.

Every finished problem is its own file, <results_dir>/problems/<source>.json (with the per-simulation data in `raw`).
This collects them into <results_dir>/summary.json:

    {source: {"data": [{tile, mean, var, win, num_sims, epsilon_ev, deal_in, draw, answer}, ...],   # best mean first
              "paired": {tiles, mean_diff, stderr, n, p},     # the two best means, compared on the same walls
              "answers", "picks", "comment_tiles", "n_walls", "n_kept", "dropped": {"early", "abortive"}}}

Only walls that every discard played through count (a round that ended before our turn, or in an abortive draw, drops
that wall for every discard). `var` is the population variance; `epsilon_ev` is Epsilon's own score of the discard at
our decision (expected final utility, 1 unit = 135 Tenhou rank points; from problems.json). Extra batches
(problems-b<k>/, new walls) are added to the same problem's walls when they simulated the same tiles.
"""
import json
import math
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_todo(problems):
    """The problems to simulate: all but those in done.json (sources whose 20,000-wall results we already have)."""
    f = HERE / "done.json"
    done = set(json.loads(f.read_text(encoding="utf-8"))) if f.exists() else set()
    return [p for p in problems if p["source"] not in done]


def p_two_sided(z):
    return math.erfc(abs(z) / math.sqrt(2))   # normal approximation (thousands of walls)


def _bits(s):
    return np.frombuffer(s.encode(), np.uint8) == ord("1")


def _status(s):
    return np.frombuffer(s.encode(), np.uint8) - ord("0")


def combine(raws):
    """Join several batches' raw data (same tiles) wall by wall."""
    raws = [r for r in raws if r]
    tiles = raws[0]["tiles"]
    assert all(r["tiles"] == tiles for r in raws), "batches simulated different tiles"
    out = {"tiles": tiles}
    for k in ("status", "won", "dealt_in", "draw"):
        out[k] = ["".join(r[k][i] for r in raws) for i in range(len(tiles))]
    out["deltas"] = [sum((r["deltas"][i] for r in raws), []) for i in range(len(tiles))]
    return out


def summarize(problem, raw):
    tiles = raw["tiles"]
    status = np.array([_status(s) for s in raw["status"]])
    kept = (status == 0).all(axis=0)
    walls_dropped = ~kept
    early = int((walls_dropped & (status == 1).any(axis=0)).sum())
    n = int(kept.sum())
    deltas = np.array(raw["deltas"], np.float64)[:, kept]
    ev = problem.get("epsilon_ev") or {}
    data = []
    for i, t in enumerate(tiles):
        x = deltas[i]
        e = ev.get(t) or {}
        data.append({"tile": t, "mean": float(x.mean()) if n else None, "var": float(x.var()) if n else None,
                     "win": float(_bits(raw["won"][i])[kept].mean()) if n else None, "num_sims": n,
                     "epsilon_ev": e.get("ev"),
                     "deal_in": float(_bits(raw["dealt_in"][i])[kept].mean()) if n else None,
                     "draw": float(_bits(raw["draw"][i])[kept].mean()) if n else None,
                     "answer": t in problem["answers"]})
        if "ev_riichi" in e:
            data[-1]["epsilon_ev_riichi"] = e["ev_riichi"]
    order = sorted(range(len(tiles)), key=lambda i: -(data[i]["mean"] if n else 0))
    out = {"source": problem["source"], "index": problem["index"], "answers": problem["answers"],
           "picks": problem.get("picks", []), "comment_tiles": problem.get("comment_tiles", []), "model": "epsilon_prism v760",
           "data": [data[i] for i in order], "n_walls": int(status.shape[1]), "n_kept": n,
           "dropped": {"early": early, "abortive": int(walls_dropped.sum()) - early}}
    out["paired"] = paired(tiles, deltas, order[0], order[1]) if len(tiles) > 1 and n > 1 else None
    out["paired_all"] = [paired(tiles, deltas, a, b) for k, a in enumerate(order) for b in order[k + 1:]] \
        if n > 1 else []
    return out


def paired(tiles, deltas, a, b):
    """Discard a minus discard b on the same walls."""
    d = deltas[a] - deltas[b]
    n = len(d)
    se = float(d.std() / math.sqrt(n - 1))
    md = float(d.mean())
    return {"tiles": [tiles[a], tiles[b]], "mean_diff": md, "stderr": se, "n": n,
            "p": p_two_sided(md / se) if se else 1.0}


def collect(res: Path, problems):
    """source -> summary (batches joined), from every problems*/ folder of the results."""
    by_src = {p["source"]: p for p in problems}
    raws = {}
    dirs = sorted(d for d in res.glob("problems*") if d.is_dir())
    meta = {}
    for d in dirs:
        for f in sorted(d.glob("*.json")):
            r = json.loads(f.read_text(encoding="utf-8"))
            raws.setdefault(r["source"], []).append(r["raw"])
            m = meta.setdefault(r["source"], {"seconds": 0.0, "agent_problems": 0})
            m["seconds"] += r.get("seconds", 0.0)
            m["agent_problems"] += sum(r.get("agent_problems", {}).values())
    summary = {}
    for src, rs in raws.items():
        if src in by_src:
            summary[src] = summarize(by_src[src], combine(rs) if len(rs) > 1 else rs[0])
    return summary, meta


def main():
    cfg = json.load(open(os.environ.get("WWYD_CONFIG", HERE / "config.json"), encoding="utf-8"))
    res = Path(cfg["results_dir"].format(netid=cfg["netid"]))
    problems = json.load(open(HERE / "problems.json", encoding="utf-8"))
    summary, meta = collect(res, problems)
    slim = {src: {k: v for k, v in s.items() if k not in ("source",)} for src, s in summary.items()}
    tmp = res / ".summary.json.tmp"
    tmp.write_text(json.dumps(slim, indent=1), encoding="utf-8")
    os.replace(tmp, res / "summary.json")

    claims = [d for c in res.glob("claims*") for d in c.glob("*") if ".stale." not in d.name]
    errors = len(list((res / "errors").glob("*.txt"))) if (res / "errors").exists() else 0
    bad = sum(m["agent_problems"] for m in meta.values())
    secs = sorted(m["seconds"] for m in meta.values())
    todo = {p["source"] for p in load_todo(problems)}
    n_done = len(todo & set(summary))
    print(f"problems done: {n_done}/{len(todo)} ({100 * n_done / max(1, len(todo)):.1f}%; "
          f"{len(problems) - len(todo)} more were finished before), "
          f"running now: {len(claims)}, failed attempts: {errors}")
    if secs:
        print(f"time per problem: median {secs[len(secs) // 2]:.0f} s")
        kept = sum(s["n_kept"] for s in summary.values()) / max(1, sum(s["n_walls"] for s in summary.values()))
        print(f"walls kept: {100 * kept:.1f}%")
    if bad:
        print(f"WARNING: {bad} agent fallbacks / errors recorded (see agent_problems in the problem files)")
    print(f"wrote {res / 'summary.json'}")


if __name__ == "__main__":
    main()
