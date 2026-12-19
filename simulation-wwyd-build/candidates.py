"""OUR END, step 1 of 3: each problem's candidate discards from three engines, cached in candidates.json.

  * pystyle: its top 5 by `value` (from wwyd.json)
  * Model S: its top 5 at our first turn of East 1 (first choice, then the best with the earlier ones masked out)
  * Epsilon Prism: its score of every discard at our decision, averaged over the positions of the first 32 simulated
    walls of the problem (the same walls the cluster plays; for a non-dealer the seats before us have discarded), and
    its top 5 by that score. These scores are also the `epsilon_ev` of the results.

Resumable: problems already in candidates.json are skipped (delete the file to redo everything). Run from the main
checkout's environment (it has Model S and Epsilon; GPU used when there is one):

    uv run --no-sync python <worktree>/simulation-wwyd-build/candidates.py <wwyd.json> <candidates.json>
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent / "simulation-wwyd"
sys.path.insert(0, str(BUNDLE))

WINDS = "ESWN"
MJAI_HONORS = {f"{i}z": n for i, n in zip(range(1, 8), "ESWNPFC")}
N_POSITIONS = 32


def mjai(t):
    if t in MJAI_HONORS:
        return MJAI_HONORS[t]
    return "5" + t[1] + "r" if t[0] == "0" else t


def mortal_id(t):
    """Mortal-46 discard id: 0-8 m, 9-17 p, 18-26 s, 27-33 ESWNPFC, 34-36 red 5m / 5p / 5s."""
    if t[0] == "0":
        return 34 + "mps".index(t[1])
    n, s = int(t[0]), t[1]
    return 27 + n - 1 if s == "z" else "mps".index(s) * 9 + n - 1


def id_tile(i):
    if i >= 34:
        return "0" + "mps"[i - 34]
    if i >= 27:
        return f"{i - 26}z"
    return f"{i % 9 + 1}{'mps'[i // 9]}"


class ModelS:
    def __init__(self, device):
        from mjagents_model_s.seat_bot import ModelSSeatBot

        self.bot = ModelSSeatBot(device=device)

    def choice(self, e, seat, exclude=()):
        import riichienv_ext as X

        tk = X.Tokenizer(seat=seat, format="round")
        tehais = [["?"] * 13 for _ in range(4)]
        tehais[seat] = [mjai(t) for t in e["hand"]]
        tk.push_mjai({"type": "start_game", "names": ["a", "b", "c", "d"]})
        tk.push_mjai({"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0, "kyotaku": 0, "oya": 0,
                      "dora_marker": mjai(e["indicator"]), "scores": [25000] * 4, "tehais": tehais})
        tk.push_mjai({"type": "tsumo", "actor": seat, "pai": mjai(e["draw"])})
        mask = 0
        for t in e["hand"] + [e["draw"]]:
            if t not in exclude:
                mask |= 1 << mortal_id(t)
        if not mask:
            return None
        return id_tile(self.bot._decide(tk, mask))

    def top(self, e, seat, k=5):
        out = []
        for _ in range(k):
            t = self.choice(e, seat, exclude=out)
            if t is None:
                break
            out.append(t)
        return out


def main(src, dst):
    import torch

    from worker import make_agent, problem_seed
    from wwydsim import epsilon_scores, simulate

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wwyd = json.load(open(src, encoding="utf-8"))
    dst = Path(dst)
    cache = json.loads(dst.read_text(encoding="utf-8")) if dst.exists() else {}
    model_s = ModelS(device)
    agent = make_agent("gpu" if device == "cuda" else "cpu")
    t0 = time.time()
    todo = [e for e in wwyd if e["source"] not in cache]
    print(f"{len(cache)} cached, {len(todo)} to do ({device})", flush=True)
    for k, e in enumerate(todo):
        seat = WINDS.index(e["seat"])
        answers = list(dict.fromkeys(e["answer"] if isinstance(e["answer"], list) else [e["answer"]]))
        ranked = sorted(e.get("pystyle") or [], key=lambda p: -p["value"])
        r = simulate(e["hand"], e["draw"], [answers[0]], seat, e["round"] + "1", e["indicator"], N_POSITIONS, agent,
                     seed=problem_seed({"source": e["source"]}), slots=N_POSITIONS, capture=N_POSITIONS)
        scores = epsilon_scores(r.captured, seat, device=device)
        eps_top = sorted((t for t in scores if scores[t]["ev"] is not None), key=lambda t: -scores[t]["ev"])
        cache[e["source"]] = {
            "pystyle": [p["tile"] for p in ranked[:5]],
            "model_s": model_s.top(e, seat),
            "epsilon": eps_top[:5],
            "epsilon_ev": scores,
        }
        if (k + 1) % 25 == 0 or k + 1 == len(todo):
            tmp = dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache, indent=None), encoding="utf-8")
            os.replace(tmp, dst)
            print(f"  {k + 1}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
