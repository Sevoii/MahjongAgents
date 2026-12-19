"""Progress so far, safe to run at any time (also while jobs run): `python report.py`.

Every finished problem is its own file, <results_dir>/problems/<source>.json. This also collects them into
<results_dir>/summary.json (source -> result, without the raw per-simulation data).

Result format, as wwyd-bot's naga data: `data` (tile, mean, var, win, num_sims per discard) and `t_test` (Welch test,
first answer vs the alternative), plus deal_in / draw rates, `paired` (each answer vs the alternative on the same walls)
and `raw` (per-simulation results) in the problem files.
"""
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def p_two_sided(z):
    return math.erfc(abs(z) / math.sqrt(2))   # normal approximation (thousands of sims per discard)


def mean_var(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, sum((x - m) ** 2 for x in xs) / n      # population variance, as in the naga data


def summarize(problem, raw):
    tiles = raw["tiles"]
    deltas = raw["deltas"]
    n = len(deltas[0])
    data = []
    for i, t in enumerate(tiles):
        m, v = mean_var(deltas[i])
        data.append({"tile": t, "mean": m, "var": v, "win": raw["won"][i].count("1") / n, "num_sims": n,
                     "deal_in": raw["dealt_in"][i].count("1") / n, "draw": raw["draw"][i].count("1") / n})
    out = {"source": problem["source"], "index": problem["index"], "answers": problem["answers"],
           "alt": problem["alt"], "alt_by": problem["alt_by"], "alt_rank": problem["alt_rank"],
           "model": "epsilon_prism v760", "data": data}
    j = tiles.index(problem["alt"])
    b = data[j]
    a = data[tiles.index(problem["answers"][0])]
    v1, v2 = a["var"] / (n - 1), b["var"] / (n - 1)
    se = math.sqrt(v1 + v2)
    t = (a["mean"] - b["mean"]) / se if se else 0.0
    df = (v1 + v2) ** 2 / (v1 ** 2 / (n - 1) + v2 ** 2 / (n - 1)) if se else float(n - 1)
    out["t_test"] = {"tiles": [a["tile"], b["tile"]], "t": abs(t), "df": df, "p": p_two_sided(t)}
    out["paired"] = []
    for ans in problem["answers"]:
        i = tiles.index(ans)
        md, vd = mean_var([x - y for x, y in zip(deltas[i], deltas[j])])
        sed = math.sqrt(vd / (n - 1))
        out["paired"].append({"tiles": [ans, b["tile"]], "mean_diff": md, "stderr": sed,
                              "p": p_two_sided(md / sed) if sed else 1.0})
    return out


def main():
    cfg = json.load(open(os.environ.get("WWYD_CONFIG", HERE / "config.json"), encoding="utf-8"))
    res = Path(cfg["results_dir"].format(netid=cfg["netid"]))
    problems = json.load(open(HERE / "problems.json", encoding="utf-8"))
    files = sorted((res / "problems").glob("*.json"))
    summary = {}
    for f in files:
        r = json.loads(f.read_text(encoding="utf-8"))
        r.pop("raw", None)
        summary[r["source"]] = r
    tmp = res / ".summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    os.replace(tmp, res / "summary.json")

    running = [d for d in (res / "claims").glob("*") if ".stale." not in d.name] if (res / "claims").exists() else []
    errors = len(list((res / "errors").glob("*.txt"))) if (res / "errors").exists() else 0
    bad = sum(sum(r.get("agent_problems", {}).values()) for r in summary.values())
    secs = sorted(r["seconds"] for r in summary.values())
    print(f"problems done: {len(summary)}/{len(problems)} ({100 * len(summary) / len(problems):.1f}%), "
          f"running now: {len(running)}, failed attempts: {errors}")
    if secs:
        print(f"time per problem: median {secs[len(secs) // 2]:.0f} s")
    if bad:
        print(f"WARNING: {bad} agent fallbacks / errors recorded (see agent_problems in the problem files)")
    print(f"wrote {res / 'summary.json'}")


if __name__ == "__main__":
    main()
