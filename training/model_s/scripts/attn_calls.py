# SPDX-License-Identifier: MIT
"""How the round model treats opponents by the number of calls they have made (docs/attention_viz.md, "Opponents with
calls").

At each of our discard decisions, every opponent is put in a group: in riichi, or by the calls (OPP_CALL tokens) they
have made this round so far: 0, 1, 2, 3+. Per group:
  - attention: per layer and head, the sink-removed weight on that opponent's discards and on their call tokens,
    divided by those tokens' share of the visible keys (enrichment, as scripts/attn_stats.py);
  - the model's tenpai head for that opponent (mean predicted probability) next to the true tenpai rate.

    python scripts/attn_calls.py --ckpt runs/round_base_1ep --games 300 --out runs/analysis/attn/calls_round.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from riichienv_ext import KINDS, tokenize_game

from mjtrain_model_s.checkpoint import load_model
from mjtrain_model_s.data.pretrain import PretrainDataset, collate_pretrain
from mjtrain_model_s.train.pretrain import default_data_root
from mjtrain_model_s.viz.attention import layer_names, load_game, record_attention

K = KINDS
GROUPS = ("calls0", "calls1", "calls2", "calls3+", "riichi")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    index = default_data_root() / "index" / "games.npz"
    model, cfg, raw = load_model(a.ckpt, a.device)
    if cfg.format != "round":
        raise SystemExit("round-format checkpoints only")
    names = layer_names(cfg)
    shape = (len(names), cfg.n_heads)
    att = {f"{g}/{t}": [np.zeros(shape), 0.0, 0] for g in GROUPS for t in ("discards", "calls")}  # weight, base, n
    ten = {g: [0.0, 0.0, 0] for g in GROUPS}  # predicted, true, n
    ds = PretrainDataset.__new__(PretrainDataset)
    ds.max_len, ds._drops = int(raw.get("data", {}).get("max_len", 128)), torch.zeros(1, 4, dtype=torch.int64)
    n_dec = 0
    for game in range(a.games):
        g, shard, _, _ = load_game(index, a.split, game)
        seat = game % 4
        try:
            o = tokenize_game(g, seat=seat, aux=True, format="round", suit_perm=None, dragon_rot=None, seed=0)
            samples = ds._round_samples(o, 0)
        finally:
            shard.close()
        for s in samples:
            dec_pos = np.asarray(s["dec_pos"], dtype=np.int64)
            batch = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in collate_pretrain([s], 1).items()}
            with torch.inference_mode(), record_attention(model, dec_pos) as store:
                out = model(batch, next_token=False)
            p = torch.stack([x[0] for x in store]).numpy()  # [nl, H, Q, K]
            pt = torch.sigmoid(out["tenpai"].float()).cpu().numpy()  # [D, 3], opponent i = relative seat i + 1
            true_t = np.asarray(s["aux_opp_tenpai"])
            kind, actor = np.asarray(s["kind"]).astype(np.int64), np.asarray(s["actor"]).astype(np.int64)
            resp = np.asarray(s["dec_resp_m"]) != 0
            ks = np.asarray(s.get("dec_kan_select", np.zeros(len(dec_pos), bool))).astype(bool)
            for j, q in enumerate(dec_pos):
                if resp[j] or ks[j] or q < 2:
                    continue  # our discards (and turn actions) only
                n_dec += 1
                w = p[:, :, j, :q + 1].copy()
                w[..., 0] = 0
                w /= w.sum(-1, keepdims=True) + 1e-12
                vis = np.arange(q + 1) >= 1
                kq, aq = kind[:q + 1], actor[:q + 1]
                for i in range(3):
                    opp = i + 1  # token actors are relative to us (0 = our seat), as the tenpai labels
                    mine = vis & (aq == opp)
                    if (mine & (kq == K["RIICHI_ACCEPTED"])).any():
                        grp = "riichi"
                    else:
                        grp = GROUPS[min(int((mine & (kq == K["OPP_CALL"])).sum()), 3)]
                    ten[grp][0] += float(pt[j, i])
                    ten[grp][1] += float(true_t[j, i])
                    ten[grp][2] += 1
                    for t, keys in (("discards", mine & (kq == K["OPP_TURN"])), ("calls", mine & (kq == K["OPP_CALL"]))):
                        if keys.any():
                            acc = att[f"{grp}/{t}"]
                            acc[0] += w[..., keys].sum(-1)
                            acc[1] += keys.sum() / q
                            acc[2] += 1
    res = dict(ckpt=a.ckpt, games=a.games, decisions=n_dec, layers=names,
               tenpai={g: dict(n=v[2], predicted=v[0] / max(v[2], 1), true=v[1] / max(v[2], 1)) for g, v in ten.items()},
               attention={k: dict(n=v[2], base=v[1] / max(v[2], 1), weight=(v[0] / max(v[2], 1)).tolist(),
                                  enrich=(v[0] / max(v[1], 1e-12)).tolist()) for k, v in att.items() if v[2]})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res))
    print(f"{a.out}: {n_dec} discard decisions")
    for g, v in res["tenpai"].items():
        print(f"  {g:8s} n={v['n']:6d}  tenpai predicted {v['predicted']:.3f}  true {v['true']:.3f}")
    for k, v in res["attention"].items():
        e = np.asarray(v["enrich"])
        print(f"  {k:18s} n={v['n']:6d} share {v['base']:.3f}  enrich by layer (head mean) "
              + " ".join(f"{x:.2f}" for x in e.mean(1)) + f"  max head {e.max():.1f}")


if __name__ == "__main__":
    main()
