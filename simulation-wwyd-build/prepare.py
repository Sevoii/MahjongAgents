"""OUR END, step 3 of 3: write simulation-wwyd/problems.json from wwyd.json, candidates.json and picks.json.

Each problem simulates its answer(s) first, then Sonnet's 1-2 picks, then, when none of the picks is a tile the book's
comment names, the named tiles Sonnet says the comment treats as alternatives (pick_named.py, named.json;
`comment_tiles`); `epsilon_ev` holds Epsilon's own score of every
discard (candidates.py) and the engines' top 5 are kept for reference.

    python simulation-wwyd-build/prepare.py <wwyd.json> <candidates.json> <picks.json> <named.json> simulation-wwyd/problems.json
"""
import json
import sys

from pick_named import needs_named

WINDS = "ESWN"


def main(src, cand_path, picks_path, named_path, dst):
    wwyd = json.load(open(src, encoding="utf-8"))
    cands = json.load(open(cand_path, encoding="utf-8"))
    picks = json.load(open(picks_path, encoding="utf-8"))
    named = json.load(open(named_path, encoding="utf-8"))
    out, seen, missing = [], set(), []
    for i, e in enumerate(wwyd):
        s = e["source"]
        assert s not in seen, f"duplicate source {s}"
        seen.add(s)
        if s not in cands or s not in picks:
            missing.append(s)
            continue
        answers = list(dict.fromkeys(e["answer"] if isinstance(e["answer"], list) else [e["answer"]]))
        alts = [t for t in picks[s]["tiles"] if t not in answers]
        if needs_named(e, picks) and s not in named:
            missing.append(s)
            continue
        extra = [t for t in named[s]["tiles"] if t not in alts] if needs_named(e, picks) else []
        discards = answers + alts + extra
        held = e["hand"] + [e["draw"]]
        for t in discards:
            assert t in held, (s, t, held)
        c = cands[s]
        out.append({
            "index": i, "source": s, "hand": e["hand"], "draw": e["draw"],
            "seat": WINDS.index(e["seat"]),           # absolute seat; East 1 is assumed, so the dealer is seat 0
            "round": e["round"] + "1", "dora_indicator": e["indicator"],
            "turn": int(e["turn"]),                   # informational: the simulation always plays our first turn
            "answers": answers, "picks": alts, "pick_reason": picks[s]["reason"], "comment_tiles": extra,
            "discards": discards,
            "epsilon_ev": {t: c["epsilon_ev"].get(t) for t in discards},
            "top5": {"pystyle": c["pystyle"], "model_s": c["model_s"], "epsilon": c["epsilon"]},
        })
    if missing:
        sys.exit(f"{len(missing)} problems lack candidates or picks (run candidates.py / pick.py / pick_named.py): {missing[:10]}")
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.write("[\n" + ",\n".join(json.dumps(p, ensure_ascii=False) for p in out) + "\n]\n")
    n2 = sum(len(p["picks"]) == 2 for p in out)
    nc = [len(p["comment_tiles"]) for p in out if p["comment_tiles"]]
    print(f"{len(out)} problems, {sum(len(p['discards']) for p in out)} discards; {n2} with 2 picks, "
          f"{len(out) - n2} with 1; comment tiles added to {len(nc)} problems ({sum(nc)} tiles)")


if __name__ == "__main__":
    main(*sys.argv[1:6])
