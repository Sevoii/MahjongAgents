"""OUR END: add the cluster results to wwyd-bot's wwyd.json, under "epsilon_prism" (next to "naga" / "pystyle").

    python simulation-wwyd-build/merge_into_wwyd.py <results> C:/Users/a/WebstormProjects/wwyd-bot/src/assets/wwyd.json

<results> is the summary.json sent back from the cluster, or the unpacked wwyd-results folder (its problems*/ folders
are summarized again with this worktree's simulation-wwyd/problems.json, batches joined). Each entry gets
{"data": [...best mean first, with epsilon_ev], "paired": [the two best means, paired]}: `paired` stays a list, as
wwyd-bot's epsilon_prism.js reads it. Run it as often as results come in: problems already merged are updated, every
other line of the file keeps its exact text (one entry per line, line endings kept).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEY = "epsilon_prism"


def load_results(src: Path):
    if src.is_file():
        return json.loads(src.read_text(encoding="utf-8"))
    sys.path.insert(0, str(HERE.parent / "simulation-wwyd"))
    from report import collect

    problems = json.loads((HERE.parent / "simulation-wwyd" / "problems.json").read_text(encoding="utf-8"))
    return collect(src, problems)[0]


def block(r):
    out = {"data": r["data"], "paired": [r["paired"]] if r.get("paired") else []}
    for k in ("picks", "n_kept", "dropped"):
        if k in r:
            out[k] = r[k]
    return out


def main(src, wwyd_path):
    results = load_results(Path(src))
    text = Path(wwyd_path).read_bytes().decode("utf-8")
    eol = "\r\n" if "\r\n" in text[:100] else "\n"     # keep the file's line endings
    wwyd = json.loads(text)
    lines = text.split(eol)[1:-1]                    # one entry per line between "[" and "]"
    if len(lines) != len(wwyd):
        sys.exit("wwyd.json is not in the one-entry-per-line layout; refusing to rewrite it")
    n_new = n_upd = 0
    for k, e in enumerate(wwyd):
        r = results.get(e["source"])
        if r is None:
            continue
        b = block(r)
        if KEY in e:
            n_upd += e[KEY] != b
        else:
            n_new += 1
        e[KEY] = b
        lines[k] = "  " + json.dumps(e, ensure_ascii=False, separators=(",", ":")) + ("," if k < len(wwyd) - 1 else "")
    unknown = set(results) - {e["source"] for e in wwyd}
    with open(wwyd_path, "w", encoding="utf-8", newline="") as f:
        f.write(eol.join(["["] + lines + ["]"]))
    print(f"{n_new} added, {n_upd} updated, {sum(KEY in e for e in wwyd)}/{len(wwyd)} problems have results"
          + (f"; {len(unknown)} results match no problem: {sorted(unknown)[:5]}" if unknown else ""))


if __name__ == "__main__":
    main(*sys.argv[1:3])
