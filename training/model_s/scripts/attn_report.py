# SPDX-License-Identifier: MIT
"""One self-contained HTML page for exploring the round model's attention heads (docs/attention_viz.md, "Report").

Embeds the `scripts/attn_stats.py` head statistics and a few example rounds captured here. No game or shard ids are
written to the page.

    python scripts/attn_report.py --stats runs/analysis/attn/stats_round.json --ckpt runs/round_base_1ep \
        --out runs/analysis/attn/report.html
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch

from riichienv_ext import KINDS

from mjtrain_model_s.train.pretrain import default_data_root
from mjtrain_model_s.viz.attention import KIND_NAMES, capture, decision_rows, make_sample, token_label

KEEP = ("riichi_tokens", "same_tile_as_offered", "same_tile_as_played", "kind:ACT_PON", "kind:ACT_CHI",
        "riichi_player_discards", "other_opp_discards_when_riichi", "offerer_tokens", "kind:SEAT", "kind:SELF_DRAW",
        "kind:ACT_DISCARD", "kind:OPP_TURN", "kind:OPP_CALL", "kind:DORA")
# (button name, val game, seat, round, where to open: "riichi" | "response" | "first")
EXAMPLES = [("Opponent riichi", 2, 0, 1, "riichi"), ("Calls", 0, 0, 3, "response"), ("Long round", 3, 0, 0, "first")]


def r4(a):
    return np.round(np.asarray(a, dtype=np.float64), 4).tolist()


def trim(path):
    s = json.loads(Path(path).read_text())
    if s["format"] != "round":
        raise ValueError(f"{path} is not a round-format statistics file")
    m = {k: dict(n=v["n"], base=round(v["base"], 4), enrich=r4(v["enrich"]), weight=r4(v["weight"]))
         for k, v in s["metrics"].items() if k in KEEP}
    return dict(games=s["games"], samples=s["samples"], decisions=s["decisions"], layers=s["layers"],
                per_head={k: r4(v) for k, v in s["per_head"].items() if k in ("sink", "dist")}, metrics=m)


def example(ckpt, index, name, game, seat, rnd, open_at, device):
    sample, queries, info = make_sample(index, "val", game, seat, "round", 128, rnd)
    model, cfg, _, attn, names, out = capture(ckpt, sample, queries, device)
    decisions = decision_rows(model, out, sample)
    kind = np.asarray(sample["kind"])
    ri = np.flatnonzero(kind == KINDS["RIICHI_ACCEPTED"])
    resp = [d["pos"] for d, m in zip(decisions, np.asarray(sample["dec_resp_m"])) if m]
    start = decisions[0]["pos"]
    if open_at == "riichi" and len(ri):
        start = next((d["pos"] for d in decisions if d["pos"] > ri[0]), start)
    elif open_at == "response" and resp:
        start = resp[0]
    n_calls = int(np.isin(kind, [KINDS["ACT_CHI"], KINDS["ACT_PON"], KINDS["OPP_CALL"]]).sum())
    desc = (f"{name}: one round of a validation game from our seat, {len(queries)} tokens and {len(decisions)} decisions"
            + (f"; riichi at token {', '.join('#' + str(int(i)) for i in ri)}" if len(ri) else "")
            + (f"; {n_calls} calls" if n_calls else "") + ".")
    q8 = (attn.clamp(0, 1).sqrt() * 255).round().to(torch.uint8).numpy()
    tokens = []
    for i in range(attn.shape[-1]):
        label, detail = token_label(sample, i)
        tokens.append(dict(l=label, d=detail, k=KIND_NAMES.get(int(kind[i]), "?")))
    return dict(name=name, desc=desc, start=int(start), layers=names, heads=cfg.n_heads, queries=[int(q) for q in queries],
                n_keys=int(attn.shape[-1]), tokens=tokens, decisions=decisions,
                attn=base64.b64encode(np.ascontiguousarray(q8).tobytes()).decode("ascii"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True, help="scripts/attn_stats.py output of the round model")
    ap.add_argument("--ckpt", required=True, help="round-format checkpoint for the example rounds")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    index = default_data_root() / "index" / "games.npz"
    data = dict(stats=trim(a.stats), ex=[example(a.ckpt, index, *e, a.device) for e in EXAMPLES])
    template = (Path(__import__("mjtrain_model_s.viz", fromlist=["x"]).__file__).parent / "attention_report.html").read_text(encoding="utf-8")
    html = template.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    Path(a.out).write_text(html, encoding="utf-8")
    print(f"{a.out}: {len(html) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
