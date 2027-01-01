# SPDX-License-Identifier: MIT
"""Simulate the proposed discards of every "what would you discard" problem that has no 20,000-round result yet.

    python -m mjsim.wwyd C:/Users/a/WebstormProjects/wwyd-bot/src/assets/wwyd.json

wwyd.json is only read. A bot's results are the block under `--key` (default: the bot's name). Problems whose block there already covers every proposed discard with about
`--sims` rounds are skipped. The proposed discards come from ``simulation/wwyd/problems.json``. In `--out`:

* ``problems/<source>.json``: one problem's block, written when the problem is done, with
  ``raw/<source>.npz`` holding its rounds. Stop the script whenever you like (Ctrl+C) and run the same command to go on;
  only the one or two problems in progress start over, and problems whose proposed discards changed since.
* ``wwyd.json``: a copy of the input with the finished problems' block replaced (every other line keeps its
  exact text), rewritten after every `--batch` (50) finished problems and at the end.

All discards of a problem play the same walls. As in the results wwyd.json already holds, a wall is dropped for every
discard when the round of any of them ends before our discard or in an abortive draw, so ``num_sims`` is a little below
`--sims`; ``mean_all`` keeps the abortive draws and ``abortive`` is their share. A discard is always played without riichi (also
where the proposal has an ``ev_riichi``). The simulation always plays our first turn of East 1, whatever the problem's turn is.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from .rounds import RoundSimResult, StartConditions, _bot_arg, simulate_many

PROBLEMS = Path(__file__).resolve().parents[2] / "wwyd" / "problems.json"
KEPT_AT_LEAST = 0.9      # a result counts as `sims` rounds when at least this share is there (dropped walls)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def has_result(entry: dict, problem: dict, sims: int, key: str) -> bool:
    sizes = {d["tile"]: d["num_sims"] for d in entry.get(key, {}).get("data", ())}
    return all(sizes.get(t, 0) >= KEPT_AT_LEAST * sims for t in problem["discards"])


def default_key(bot: str, bot_args: dict) -> str:
    """The block a bot's results go to. ``epsilon_prism`` is Epsilon Prism v760, as in every file written before v4.0 came."""
    if bot == "epsilon_prism" and bot_args.get("version") != "v760":
        return f"{bot}_{bot_args.get('version', 'v4.0')}"
    return bot


def is_done(out: Path, p: dict) -> bool:
    """`out` has this problem's block, for the discards now proposed."""
    f = out / "problems" / f"{p['source']}.json"
    return f.exists() and {d["tile"] for d in load_json(f)["data"]} == set(p["discards"])


def check_problem(entry: dict, p: dict) -> None:
    """The proposal is for exactly this wwyd.json position."""
    ours = (p["hand"], p["draw"], p["dora_indicator"], "ESWN"[p["seat"]], p["round"][0])
    theirs = (entry["hand"], entry["draw"], entry["indicator"], entry["seat"], entry["round"])
    if ours != theirs:
        raise ValueError(f"{p['source']}: the proposed problem {ours} is not wwyd.json's {theirs}")


def starts(p: dict) -> List[StartConditions]:
    s = p["seat"]
    return [StartConditions(p["round"], hands={s: p["hand"]}, draws={s: p["draw"]}, dora_indicator=p["dora_indicator"],
                            discards={s: t}) for t in p["discards"]]


def problem_seed(source: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"mjsim.wwyd:{seed}:{source}".encode()).digest()[:8], "little")


def summarize(p: dict, results: List[RoundSimResult]) -> dict:
    """The problem's result block: best mean first, every pair of discards compared on the same walls."""
    s, tiles = p["seat"], p["discards"]
    reached = np.all([r.forced for r in results], axis=0)
    kept = np.all([r.forced & ~(r.drawn & ~r.exhaustive) for r in results], axis=0)
    n = int(kept.sum())
    if n < 2:
        raise RuntimeError(f"{p['source']}: only {n} walls were played through by every discard")
    deltas = [r.deltas[kept, s].astype(np.float64) for r in results]
    data = []
    for t, r, x in zip(tiles, results, deltas):
        e = p["epsilon_ev"].get(t) or {}
        d = {"tile": t, "mean": float(x.mean()), "var": float(x.var()), "win": float(r.won[kept, s].mean()),
             "num_sims": n, "epsilon_ev": e.get("ev"), "deal_in": float(r.dealt_in[kept, s].mean()),
             "draw": float(r.drawn[kept].mean()), "answer": t in p["answers"],
             "mean_all": float(r.deltas[reached, s].mean()),
             "abortive": float((r.drawn & ~r.exhaustive)[reached].mean())}
        if "ev_riichi" in e:
            d["epsilon_ev_riichi"] = e["ev_riichi"]
        data.append(d)
    order = sorted(range(len(tiles)), key=lambda i: -data[i]["mean"])
    paired = []
    for k, a in enumerate(order):
        for b in order[k + 1:]:
            gap = deltas[a] - deltas[b]
            d, se = float(gap.mean()), float(gap.std(ddof=1) / math.sqrt(n))
            paired.append({"tiles": [tiles[a], tiles[b]], "mean_diff": d, "stderr": se, "n": n,
                           "p": math.erfc(abs(d / se) / math.sqrt(2)) if se else 1.0})
    return {"data": [data[i] for i in order], "paired": paired}


def save_problem(out: Path, p: dict, results: List[RoundSimResult]) -> None:
    s = p["seat"]
    raw = out / "raw" / f"{p['source']}.npz"
    tmp = raw.with_name(raw.name + ".tmp")
    stack = lambda f: np.stack([f(r) for r in results])
    with tmp.open("wb") as f:
        np.savez_compressed(f, tiles=np.array(p["discards"]), deltas=stack(lambda r: r.deltas[:, s]),
                            won=stack(lambda r: r.won[:, s]), dealt_in=stack(lambda r: r.dealt_in[:, s]),
                            riichi=stack(lambda r: r.riichi[:, s]), drawn=stack(lambda r: r.drawn),
                            exhaustive=stack(lambda r: r.exhaustive), reached=stack(lambda r: r.forced))
    os.replace(tmp, raw)
    write_atomic(out / "problems" / f"{p['source']}.json", json.dumps(summarize(p, results)).encode())


def write_merged(src: Path, out: Path, key: str) -> int:
    """`out`/wwyd.json = `src` with the finished problems' blocks; returns how many it holds."""
    text = src.read_bytes().decode("utf-8")
    eol = "\r\n" if "\r\n" in text[:100] else "\n"
    lines = text.rstrip().split(eol)
    entries = json.loads(text)
    if lines[0] != "[" or lines[-1] != "]" or len(lines) != len(entries) + 2:
        raise ValueError(f"{src} is not in the one-entry-per-line layout")
    n = 0
    for i, e in enumerate(entries, 1):
        f = out / "problems" / f"{e['source']}.json"
        if f.exists():
            e[key] = load_json(f)
            lines[i] = "  " + json.dumps(e, ensure_ascii=False, separators=(",", ":")) + ("," if i < len(entries) else "")
            n += 1
    tail = text[len(text.rstrip()):]
    write_atomic(out / "wwyd.json", (eol.join(lines) + tail).encode("utf-8"))
    return n


def keep_awake(on: bool) -> None:
    """Ask Windows not to go to sleep while this process works."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def duration(s: float) -> str:
    return f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m mjsim.wwyd", formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                 description="Simulate the proposed discards of every wwyd problem without a result yet.")
    ap.add_argument("wwyd", type=Path, help="wwyd-bot's wwyd.json (only read)")
    ap.add_argument("--problems", type=Path, default=PROBLEMS, help="the proposed discards")
    ap.add_argument("--out", type=Path, default=Path("runs/wwyd_20k"), help="results folder; the same one resumes")
    ap.add_argument("-n", "--sims", type=int, default=20_000, help="rounds per discard")
    ap.add_argument("--batch", type=int, default=50, help="rewrite the output wwyd.json after this many problems")
    ap.add_argument("--only", nargs="+", metavar="SOURCE", help="just these problems, e.g. 300-290")
    ap.add_argument("--bot", default="epsilon_prism")
    ap.add_argument("--bot-arg", type=_bot_arg, action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--key", help="name of the results' block in wwyd.json (default: the bot's name; for epsilon_prism also its version, but for v760)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--slots", type=int, default=2048, help="rounds played at once")
    ap.add_argument("--lanes", type=int, default=2, help="pools of rounds taking turns on the GPU")
    ap.add_argument("--threads", type=int, default=8, help="engine and encoder threads")
    ap.add_argument("--dry-run", action="store_true", help="only count what is left")
    a = ap.parse_args(argv)
    key = a.key or default_key(a.bot, dict(a.bot_arg))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if a.sims < 2 or a.slots < 1 or a.lanes < 1 or a.threads < 1 or a.batch < 1:
        ap.error("--sims must be >= 2; --slots, --lanes, --threads and --batch >= 1")
    if (a.out / "wwyd.json").resolve() == a.wwyd.resolve():
        ap.error("--out would overwrite the input wwyd.json")

    entries: Dict[str, dict] = {e["source"]: e for e in load_json(a.wwyd)}
    problems = {p["source"]: p for p in load_json(a.problems)}
    if a.only and set(a.only) - set(entries):
        ap.error(f"not in wwyd.json: {sorted(set(a.only) - set(entries))}")
    names = a.only or list(entries)
    lacking = [s for s in names if s not in problems]
    if lacking:
        print(f"no proposed discards for {len(lacking)} problems, skipped: {', '.join(lacking[:10])}")
    chosen = [problems[s] for s in dict.fromkeys(names) if s in problems]
    for p in chosen:
        check_problem(entries[p["source"]], p)
    todo = [p for p in chosen if not has_result(entries[p["source"]], p, a.sims, key)]
    left = [p for p in todo if not is_done(a.out, p)]
    total = a.sims * sum(len(p["discards"]) for p in left)
    print(f"{len(chosen)} problems: {len(chosen) - len(todo)} already in wwyd.json, {len(todo) - len(left)} done in "
          f"{a.out}, {len(left)} to do ({total // a.sims} discards, {total:,} rounds)", flush=True)
    riichi = sum(any("ev_riichi" in e for e in p["epsilon_ev"].values()) for p in left)
    if riichi:
        print(f"{riichi} of them propose a riichi: only the plain discard is simulated", flush=True)
    if a.dry_run:
        return

    settings = {"sims": a.sims, "seed": a.seed, "bot": a.bot, "bot_args": {k: str(v) for k, v in a.bot_arg}}
    run = a.out / "run.json"
    old = load_json(run) if run.exists() else {}

    def check(now):
        differ = {k: (old[k], now[k]) for k in now if k in old and old[k] != now[k]}
        if differ:
            ap.error(f"{a.out} was started with other settings: {differ} (then, now); use another --out")

    settings["key"] = key
    check(settings)
    for d in ("problems", "raw"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    settings = {**old, **settings}
    write_atomic(run, json.dumps(settings).encode())

    if left:
        from mjagents.provenance import describe, engine

        from .discard import _make_agent

        kw = dict(a.bot_arg)
        if a.bot == "epsilon_prism":
            kw = {"encode_threads": a.threads, "batch_size": 1024, **kw}
        agent = _make_agent(a.bot, kw)
        version = {"agent": describe(agent), "engine": engine()}
        check(version)
        if old and "agent" not in old and any((a.out / "problems").iterdir()):
            print("note: the version that played the earlier problems in this folder was not recorded", flush=True)
        write_atomic(run, json.dumps({**settings, **version}).encode())
        owner = [(p, k) for p in left for k in range(len(p["discards"]))]
        jobs = ((s, problem_seed(p["source"], a.seed)) for p in left for s in starts(p))
        parts: Dict[str, dict] = {}
        rounds = finished = 0
        t0 = last = time.perf_counter()

        def tick():
            nonlocal rounds, last
            rounds += 1
            now = time.perf_counter()
            if now - last > 30:
                last = now
                rate = rounds / (now - t0)
                print(f"{finished}/{len(left)} problems, {rounds:,}/{total:,} rounds, {rate:.0f} rounds/s, "
                      f"{duration((total - rounds) / rate)} left", flush=True)

        keep_awake(True)
        try:
            for i, r in simulate_many(jobs, agent, a.sims, slots=min(a.slots, total), threads=a.threads,
                                      lanes=a.lanes, on_round=tick):
                p, k = owner[i]
                got = parts.setdefault(p["source"], {})
                got[k] = r
                if len(got) < len(p["discards"]):
                    continue
                save_problem(a.out, p, [got[k] for k in range(len(got))])
                del parts[p["source"]]
                finished += 1
                if finished % a.batch == 0:
                    n = write_merged(a.wwyd, a.out, key)
                    print(f"batch done: {a.out / 'wwyd.json'} now has {n} problems with new results", flush=True)
        except KeyboardInterrupt:
            print(f"stopped after {finished} problems; run the same command to go on", flush=True)
        finally:
            keep_awake(False)
            if hasattr(agent, "close"):
                agent.close()
        dt = time.perf_counter() - t0
        print(f"{finished} problems, {rounds:,} rounds in {duration(dt)} ({rounds / dt:.0f} rounds/s)")
    n = write_merged(a.wwyd, a.out, key)
    print(f"wrote {a.out / 'wwyd.json'}: {n} problems with new results")


if __name__ == "__main__":
    main()
