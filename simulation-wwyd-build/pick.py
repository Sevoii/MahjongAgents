"""OUR END, step 2 of 3: Sonnet (low effort) picks the 1-2 discards to compare against each problem's answer.

It gets the problem (hand, draw, seat, turn, dora), the answer and the book's comment, and the top 5 of pystyle,
Model S and Epsilon (candidates.json, step 1), and returns 1-2 tiles. Runs the `claude` CLI (your normal Claude login,
no API key) with no tools, no MCP servers and no settings, so each call is small. Resumable: picks.json keeps every
answer as it comes; problems already there are skipped.

    python simulation-wwyd-build/pick.py <wwyd.json> <candidates.json> <picks.json> [--jobs 8] [--only SRC ...]
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SEATS = {"E": "East (dealer)", "S": "South", "W": "West", "N": "North"}
SCHEMA = json.dumps({
    "type": "object",
    "properties": {"tiles": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2},
                   "reason": {"type": "string"}},
    "required": ["tiles", "reason"],
})
SYSTEM = """You help choose discards for a riichi mahjong simulation study. Each problem is a "what would you discard"
puzzle from a strategy book, with the book's answer. The answer will be simulated against 1 or 2 other discards that
you choose; pick the comparisons a strong player would find most instructive.

How to choose:
1. First priority: a tile the book's comment names as the alternative (comments often say "X is also possible", "why
   not X", or compare the answer with another tile). If the comment names one, include it.
2. Otherwise, a genuinely different plan the engines rate highly: a tile in another block or suit, a defensive or
   value-keeping choice, a shape-keeping choice. Engine agreement (pystyle, Model S, Epsilon top 5) is a good sign.
3. Avoid near-duplicates of the answer: a tile next to the answer in the same block (e.g. 3m when the answer is 4m from
   344m, or the other end of the same shape cut in a different order) is usually less interesting, unless the comment
   discusses exactly that choice. The same goes for the two tiles you return: not two tiles of one block (e.g. 2m and
   3m from 23m), since they are the same plan.
4. Return 1 tile, or 2 when there are two clearly different, interesting alternatives. Never return the answer.

Tiles use the notation 1m-9m, 1p-9p, 1s-9s, 0m/0p/0s for red fives, 1z-7z for East, South, West, North, White, Green,
Red. Return only tiles from the 14 tiles held (hand + draw), written exactly as they appear there."""


def comment_text(c):
    if isinstance(c, str):
        return c
    return "".join(x if isinstance(x, str) else "".join(x) for x in c or [])


def prompt_for(e, cand):
    answers = e["answer"] if isinstance(e["answer"], list) else [e["answer"]]
    return "\n".join([
        f"Problem {e['source']}",
        f"Seat: {SEATS[e['seat']]}, round {e['round']}, turn {e['turn']}, dora indicator {e['indicator']}",
        f"Hand: {' '.join(e['hand'])}   Drawn: {e['draw']}",
        f"Book answer: {', '.join(answers)}",
        f"Book comment: {comment_text(e.get('comment')) or '(none)'}",
        f"pystyle top 5 (best first): {', '.join(cand['pystyle']) or '(no data)'}",
        f"Model S top 5: {', '.join(cand['model_s'])}",
        f"Epsilon top 5: {', '.join(cand['epsilon'])}",
        f"Which 1-2 discards (not {', '.join(answers)}) should the answer be compared against?",
    ])


def normalize(tiles, e):
    """The picked tiles as held (red five vs plain resolved), without answers and duplicates; raises if one is not held."""
    held = e["hand"] + [e["draw"]]
    answers = e["answer"] if isinstance(e["answer"], list) else [e["answer"]]
    out = []
    for t in tiles:
        t = t.strip()
        if t not in held:
            alt = ("5" + t[1]) if t[:1] == "0" else (("0" + t[1]) if t[:1] == "5" else None)
            if alt in held:
                t = alt
            else:
                raise ValueError(f"{t} is not held")
        if t in answers:      # the answer itself: dropped (it is simulated anyway)
            continue
        if t not in out:
            out.append(t)
    if not out:
        raise ValueError("only the answer was returned")
    return out[:2]


def run_claude(prompt, system, schema, model="sonnet", effort="low"):
    """One `claude -p` call with no tools, MCP servers or settings: (structured output, list-price cost)."""
    cmd = ["claude", "-p", "--model", model, "--effort", effort, "--tools", "", "--strict-mcp-config",
           "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence",
           "--output-format", "json", "--json-schema", schema, "--system-prompt", system]
    if sys.platform == "win32":
        cmd[0] = "claude.cmd"
    p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", timeout=300)
    try:
        d = json.loads(p.stdout)
        return d.get("structured_output") or json.loads(d["result"]), d.get("total_cost_usd")
    except Exception as ex:
        raise RuntimeError(f"{type(ex).__name__}: {ex}; stdout {p.stdout[:300]!r} stderr {p.stderr[:300]!r}")


def ask(e, cand, model="sonnet", tries=3):
    last = None
    for _ in range(tries):
        try:
            out, cost = run_claude(prompt_for(e, cand), SYSTEM, SCHEMA, model)
            return {"tiles": normalize(out["tiles"], e), "reason": out["reason"], "model": model, "cost_usd": cost}
        except Exception as ex:   # bad JSON, a tile not held, the CLI failing: ask again
            last = f"{type(ex).__name__}: {ex}"
    raise RuntimeError(last)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wwyd")
    ap.add_argument("candidates")
    ap.add_argument("picks")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--model", default="sonnet")
    a = ap.parse_args()
    wwyd = json.load(open(a.wwyd, encoding="utf-8"))
    cands = json.load(open(a.candidates, encoding="utf-8"))
    path = Path(a.picks)
    picks = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [e for e in wwyd if e["source"] not in picks and e["source"] in cands
            and (not a.only or e["source"] in a.only)]
    missing = [e["source"] for e in wwyd if e["source"] not in cands]
    if missing:
        print(f"{len(missing)} problems have no candidates yet (run candidates.py): {missing[:5]}")
    print(f"{len(picks)} picked already, {len(todo)} to ask", flush=True)
    lock = threading.Lock()
    t0, n, cost, failed = time.time(), 0, 0.0, []

    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(picks, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    with ThreadPoolExecutor(a.jobs) as pool:
        futs = {pool.submit(ask, e, cands[e["source"]], a.model): e for e in todo}
        for f in as_completed(futs):
            e = futs[f]
            try:
                r = f.result()
            except Exception as ex:
                failed.append(e["source"])
                print(f"  {e['source']}: FAILED {ex}", flush=True)
                continue
            with lock:
                picks[e["source"]] = r
                n += 1
                cost += r.get("cost_usd") or 0
                if n % 20 == 0 or n == len(todo):
                    save()
                    print(f"  {n}/{len(todo)}  {time.time() - t0:.0f} s  (list-price estimate ${cost:.2f})", flush=True)
    save()
    if failed:
        print(f"{len(failed)} failed (run again to retry): {failed[:10]}")


if __name__ == "__main__":
    main()
