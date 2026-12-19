"""OUR END, step 2b: for problems whose picks (pick.py) include none of the tiles the book's comment names, Sonnet
reads the comment and says which of those named tiles (if any) the book presents as an alternative to the answer.
Comments also name tiles only to describe shapes; those are not wanted. Result in named.json, used by prepare.py.
Resumable like pick.py.

    python simulation-wwyd-build/pick_named.py <wwyd.json> <picks.json> <named.json> [--jobs 8]
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pick import SEATS, comment_text, run_claude

SCHEMA = json.dumps({
    "type": "object",
    "properties": {"reason": {"type": "string"},
                   "tiles": {"type": "array", "items": {"type": "string"}, "maxItems": 2}},
    "required": ["reason", "tiles"],
})
SYSTEM = """You read the comment of a riichi mahjong "what would you discard" puzzle from a strategy book. The comment
names some tiles. Some are discards the book compares with its answer (an alternative it considers, rejects, or says is
also possible); others are named only to describe the hand (a shape, a wait, an accepted tile, a dora). Return the
named tiles, from the list given, that the comment treats as alternative DISCARDS to the answer: usually 1, at most 2,
or none if the comment discusses no alternative discard. A tile the comment says to keep (as the pair, for a shape,
for yaku) is not an alternative unless the comment also weighs discarding it. Never return the book's answer. Give your
reason first, then the tiles; the tiles must agree with the reason. Write tiles exactly as listed."""


def comment_tiles(e, answers):
    """Held, non-answer tiles named in the book's comment, in order (red five vs plain resolved to the held copy)."""
    held = e["hand"] + [e["draw"]]
    out = []
    for x in e.get("comment") or []:
        if not isinstance(x, list):
            continue
        for t in x:
            if t not in held and t[:1] in "05":
                t = ("5" if t[0] == "0" else "0") + t[1]
            if t in held and t not in answers and t not in out:
                out.append(t)
    return out


def answers_of(e):
    return list(dict.fromkeys(e["answer"] if isinstance(e["answer"], list) else [e["answer"]]))


def needs_named(e, picks):
    """The comment's named tiles when the picks include none of them, else []."""
    named = comment_tiles(e, answers_of(e))
    return named if named and not set(named) & set(picks[e["source"]]["tiles"]) else []


def prompt_for(e, named):
    return "\n".join([
        f"Problem {e['source']}",
        f"Seat: {SEATS[e['seat']]}, turn {e['turn']}, dora indicator {e['indicator']}",
        f"Hand: {' '.join(e['hand'])}   Drawn: {e['draw']}",
        f"Book answer: {', '.join(answers_of(e))}",
        f"Book comment: {comment_text(e.get('comment'))}",
        f"Named tiles to choose from: {', '.join(named)}",
        f"Which of the named tiles ({', '.join(named)}) does the comment treat as alternative discards to "
        f"{', '.join(answers_of(e))}?",
    ])


def ask(e, named, model="sonnet", tries=3):
    last = None
    for _ in range(tries):
        try:
            out, cost = run_claude(prompt_for(e, named), SYSTEM, SCHEMA, model)
            tiles = [t.strip() for t in out["tiles"]]
            bad = [t for t in tiles if t not in named]
            if bad:
                raise ValueError(f"{bad} not among the named tiles {named}")
            return {"named": named, "tiles": list(dict.fromkeys(tiles))[:2], "reason": out["reason"],
                    "model": model, "cost_usd": cost}
        except Exception as ex:
            last = f"{type(ex).__name__}: {ex}"
    raise RuntimeError(last)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wwyd")
    ap.add_argument("picks")
    ap.add_argument("named")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--model", default="sonnet")
    a = ap.parse_args()
    wwyd = json.load(open(a.wwyd, encoding="utf-8"))
    picks = json.load(open(a.picks, encoding="utf-8"))
    path = Path(a.named)
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [(e, n) for e in wwyd if e["source"] in picks and e["source"] not in done
            for n in [needs_named(e, picks)] if n]
    print(f"{len(done)} answered already, {len(todo)} to ask", flush=True)
    lock, failed, cost = threading.Lock(), [], 0.0

    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    t0 = time.time()
    with ThreadPoolExecutor(a.jobs) as pool:
        futs = {pool.submit(ask, e, n, a.model): e for e, n in todo}
        for f in as_completed(futs):
            e = futs[f]
            try:
                r = f.result()
            except Exception as ex:
                failed.append(e["source"])
                print(f"  {e['source']}: FAILED {ex}", flush=True)
                continue
            with lock:
                done[e["source"]] = r
                cost += r.get("cost_usd") or 0
    save()
    print(f"done in {time.time() - t0:.0f} s (list-price estimate ${cost:.2f})")
    if failed:
        print(f"{len(failed)} failed (run again to retry): {failed[:10]}")
        sys.exit(1)


if __name__ == "__main__":
    main()
