# SPDX-License-Identifier: MIT
"""Per-head attention statistics over many validation rounds (docs/attention_viz.md, "Head statistics").

For every layer application and head, at decision queries, with the sink (token 0) removed and the rest renormalised:
weight on a token class divided by that class's share of the visible keys (enrichment; 1 = no preference).

    python scripts/attn_stats.py --ckpt runs/round_base_1ep --games 120 --out runs/analysis/attn/stats_round.json
    python scripts/attn_stats.py --ckpt runs/base_dense_1ep --games 120 --out runs/analysis/attn/stats_game.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from riichienv_ext import KINDS, tokenize_game

from mjtrain_model_s.checkpoint import load_model, resolve_checkpoint
from mjtrain_model_s.data.pretrain import PretrainDataset, collate_pretrain
from mjagents_model_s.model.actions import TYPE_OF
from mjtrain_model_s.train.pretrain import default_data_root
from mjtrain_model_s.viz.attention import layer_names, load_game, record_attention

K = KINDS
NAMES = {v: k for k, v in K.items()}


def tile_types(tile):
    t = tile.astype(np.int64)
    out = np.full(len(t), -1)
    ok = t < 37
    out[ok] = TYPE_OF[t[ok]]
    return out


class Acc:
    """sum of weight and sum of baseline share per metric, each [n_layers, H]."""

    def __init__(self, shape):
        self.shape, self.m, self.b, self.n = shape, defaultdict(lambda: np.zeros(shape)), defaultdict(lambda: np.zeros(shape)), defaultdict(int)

    def add(self, name, w, keys, q):
        """w [nl, H, q + 1] renormalised weights of keys 0..q (index 0 = sink, zero); keys bool [q + 1]."""
        if not keys[1:].any():
            return
        self.m[name] += w[..., keys].sum(-1)
        self.b[name] += keys[1:].sum() / q
        self.n[name] += 1

    def table(self):
        return {k: dict(n=self.n[k], weight=(self.m[k] / self.n[k]).tolist(), base=float(self.b[k][0, 0] / self.n[k]),
                        enrich=(self.m[k] / self.b[k]).tolist()) for k in self.m}


def sample_stats(acc, extra, p, s, dec_pos, dec_target, dec_resp, round_start, fmt):
    """p [nl, H, Q, Kk] for queries = dec_pos (in order)."""
    kind, actor, tt, flags = s["kind"].astype(np.int64), s["actor"].astype(np.int64), tile_types(s["tile"]), s["flags"].astype(np.int64)
    rounds = np.cumsum(kind == K["ROUND_START"])  # round id per token (game format; 1 everywhere for round format)
    for j, q in enumerate(dec_pos):
        if q < 2:
            continue
        w = p[:, :, j, :q + 1].copy()
        extra["sink"] += w[..., 0]
        extra["n"] += 1
        w[..., 0] = 0
        w /= w.sum(-1, keepdims=True) + 1e-12
        idx = np.arange(q + 1)
        dist = ((q - idx) * w).sum(-1)
        extra["dist"] += dist
        extra["prev"] += w[..., q - 1]
        extra["self"] += w[..., q]
        vis = idx >= 1
        same_round = rounds[:q + 1] == rounds[q]
        for kname in ("SEAT", "DORA", "OPP_TURN", "ACT_DISCARD", "SELF_DRAW", "OPP_CALL", "RIICHI_ACCEPTED", "ROUND_END",
                      "REVEAL", "ACT_PASS", "ACT_CHI", "ACT_PON"):
            acc.add("kind:" + kname, w, vis & (kind[:q + 1] == K[kname]), q)
        if fmt == "game" and rounds[q] > 1:
            acc.add("prev_rounds", w, vis & ~same_round, q)
            acc.add("prev_round_ends", w, vis & ~same_round & np.isin(kind[:q + 1], [K["ROUND_END"], K["REVEAL"], K["URA"]]), q)
        cur = vis & same_round
        # discard decisions: tokens carrying the tile type that was played
        tgt = int(dec_target[j])
        if not dec_resp[j] and tgt < 37:
            played = TYPE_OF[tgt]
            acc.add("same_tile_as_played", w, cur & (tt[:q + 1] == played), q)
            acc.add("dora_indicator", w, cur & (kind[:q + 1] == K["DORA"]), q)
        # response decisions: earlier tokens of the offered tile type (query token = the opponent's discard)
        if dec_resp[j] and kind[q] == K["OPP_TURN"]:
            acc.add("same_tile_as_offered", w, cur & (tt[:q + 1] == tt[q]) & (idx < q), q)
            acc.add("offerer_tokens", w, cur & (actor[:q + 1] == actor[q]) & (idx < q), q)
        # opponents in riichi: all their discards in this round (the safe tiles against them)
        ri = np.flatnonzero(cur & (kind[:q + 1] == K["RIICHI_ACCEPTED"]))
        riichi_actors = {int(actor[i]) for i in ri if actor[i] != 255}
        if riichi_actors and not dec_resp[j]:
            disc = cur & (kind[:q + 1] == K["OPP_TURN"]) & np.isin(actor[:q + 1], list(riichi_actors))
            acc.add("riichi_player_discards", w, disc, q)
            other = cur & (kind[:q + 1] == K["OPP_TURN"]) & ~np.isin(actor[:q + 1], list(riichi_actors))
            acc.add("other_opp_discards_when_riichi", w, other, q)
            acc.add("riichi_tokens", w, cur & (kind[:q + 1] == K["RIICHI_ACCEPTED"]), q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--games", type=int, default=120)
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    index = default_data_root() / "index" / "games.npz"
    model, cfg, raw = load_model(a.ckpt, a.device)
    fmt, max_len = cfg.format, int(raw.get("data", {}).get("max_len", 2048))
    names = layer_names(cfg)
    shape = (len(names), cfg.n_heads)
    acc = Acc(shape)
    extra = dict(sink=np.zeros(shape), dist=np.zeros(shape), prev=np.zeros(shape), self=np.zeros(shape), n=0)
    ds = PretrainDataset.__new__(PretrainDataset)
    ds.max_len, ds._drops = max_len, torch.zeros(1, 4, dtype=torch.int64)
    n_samples = 0
    for game in range(a.games):
        g, shard, _, _ = load_game(index, a.split, game)
        seat = game % 4
        try:
            if fmt == "round":
                o = tokenize_game(g, seat=seat, aux=True, format="round", suit_perm=None, dragon_rot=None, seed=0)
                samples = ds._round_samples(o, 0)
            else:
                samples = [tokenize_game(g, seat=seat, aux=True, suit_perm=None, history_dropout=0.0, max_len=max_len, seed=0)]
        finally:
            shard.close()
        for s in samples:
            dec_pos = np.asarray(s["dec_pos"], dtype=np.int64)
            batch = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in collate_pretrain([s], 1).items()}
            with torch.inference_mode(), record_attention(model, dec_pos) as store:
                model(batch, next_token=False)
            p = torch.stack([x[0] for x in store]).numpy()  # [nl, H, Q, Kk]
            dec_resp = (np.asarray(s["dec_resp_m"]) != 0) if "dec_resp_m" in s else \
                (np.asarray(s["dec_mask"]).view(np.int64) >> 45 & 1).astype(bool)
            ks = np.asarray(s.get("dec_kan_select", np.zeros(len(dec_pos), bool)))
            dec_resp = dec_resp & ~ks
            target = np.where(ks, 255, np.asarray(s["dec_target"]))
            sample_stats(acc, extra, p, s, dec_pos, target, dec_resp, None, fmt)
            n_samples += 1
    n = extra.pop("n")
    res = dict(ckpt=a.ckpt, format=fmt, games=a.games, samples=n_samples, decisions=n, layers=names,
               per_head={k: (v / n).tolist() for k, v in extra.items()}, metrics=acc.table())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res))
    print(f"{a.out}: {n_samples} samples, {n} decisions")


if __name__ == "__main__":
    main()
