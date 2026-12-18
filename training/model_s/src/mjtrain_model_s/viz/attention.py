# SPDX-License-Identifier: MIT
"""Attention viewer: run one checkpoint on one game, capture the attention weights of every layer application and head,
and write a self-contained HTML page to explore them (docs/attention_viz.md).

    python -m mjtrain_model_s.viz.attention --ckpt runs/round_base_1ep --game 0 --round 3 --out runs/analysis/attn_round.html
    python -m mjtrain_model_s.viz.attention --ckpt runs/base_dense_1ep --game 0 --round 3 --out runs/analysis/attn_game.html

Works for both formats. Round format: the sample is one round (about 60 tokens), every token is a query. Game format:
the sample is the whole game prefix; the queries are the tokens of the chosen round, the keys everything before them.
The same ``--game/--seat/--round`` picks the same round in both formats, so the two pages can be compared side by side.

The capture recomputes softmax(q k^T / sqrt(hd)) in fp32 next to the unchanged SDPA call (the model output is not
affected). Weights are stored as uint8 of sqrt(p) to keep small weights visible: p = (v / 255)^2.
"""

import argparse
import base64
import contextlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from riichienv_ext import KINDS, tokenize_game

from mjtrain_model_s.checkpoint import load_model
from mjtrain_model_s.data.index import SPLITS, load_index, shards_root
from mjtrain_model_s.data.pretrain import PretrainDataset, collate_pretrain
from mjagents_model_s.model.backbone import Attention
from mjagents_model_s.model.actions import RESPONSE, TURN

KIND_NAMES = {v: k for k, v in KINDS.items()}
TILE_NAMES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + list("ESWNPFC") + ["0m", "0p", "0s"]
OUTCOME = ["tsumo", "ron", "exhaustive", "nagashi", "kyuushu", "suufon", "suucha", "suukaikan", "sanchahou"]
CALL = ["chi", "pon", "daiminkan", "kakan", "ankan"]
FLAG_NAMES = [(1, "tsumogiri"), (2, "riichi"), (4, "rinshan"), (8, "last"), (16, "chankan"), (32, "trunc"),
              (64, "aftercall"), (128, "omni"), (1 << 13, "update")]
FLAT = TILE_NAMES[:37] + ["riichi", "chi_low", "chi_mid", "chi_high", "pon", "kan", "agari", "kyuushu", "pass"]
WINDS = "ESWN"


# ---- capture ---------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def record_attention(model, queries=None):
    """Within the block, every attention call of ``model`` appends its weights [B, H, Q, K] (fp32, CPU) to the yielded
    list, in call order (prelude, core x loops, coda). ``queries``: positions to keep (default all); K = last query + 1."""
    store, mods = [], [m for m in model.modules() if isinstance(m, Attention)]

    def wrap(mod):
        orig = mod._attend

        def attend(q, k, v, *, causal):
            L = q.size(2)
            qi = torch.arange(L, device=q.device) if queries is None else torch.as_tensor(queries, device=q.device)
            kk = k.repeat_interleave(mod.h // mod.kv, dim=1) if mod.kv != mod.h else k
            n_keys = int(qi.max()) + 1
            s = q[:, :, qi].float() @ kk[:, :, :n_keys].float().transpose(-1, -2) / math.sqrt(q.size(-1))
            if causal:
                s = s.masked_fill(torch.arange(n_keys, device=q.device)[None] > qi[:, None], float("-inf"))
            store.append(s.softmax(-1).cpu())
            return orig(q, k, v, causal=causal)
        return attend

    for m in mods:
        m._attend = wrap(m)
    try:
        yield store
    finally:
        for m in mods:
            del m._attend  # back to the class method


def layer_names(cfg):
    names = [f"prelude {i}" for i in range(cfg.n_prelude)]
    names += [f"core {j} · loop {r}" for r in range(cfg.n_loops) for j in range(cfg.n_core)]
    return names + [f"coda {i}" for i in range(cfg.n_coda)]


# ---- token labels ----------------------------------------------------------------------------------------------------
def tn(t):
    t = int(t)
    return "-" if t >= len(TILE_NAMES) else TILE_NAMES[t]


def hand_str(h):
    """Counts [37] (types 0-33, red copies 34-36 counted in their type too) -> '123m0p55s E'."""
    h = np.asarray(h, dtype=np.int64)
    if not h[:34].any():
        return ""
    parts = []
    for s, suit in enumerate("mps"):
        digits = ""
        for n in range(9):
            c = int(h[9 * s + n])
            if n == 4 and c and h[34 + s]:
                digits += "0" + "5" * (c - 1)
            else:
                digits += str(n + 1) * c
        if digits:
            parts.append(digits + suit)
    honors = "".join("ESWNPFC"[i] * int(h[27 + i]) for i in range(7))
    return " ".join(parts + ([honors] if honors else []))


def token_label(s, i):
    """(short label, detail line) of token ``i`` of tokenizer dict ``s``."""
    k = int(s["kind"][i])
    name = KIND_NAMES.get(k, f"K{k}")
    a, tg, t, t2, sub = (int(s[x][i]) for x in ("actor", "target", "tile", "tile2", "sub"))
    short = name.replace("ACT_", "").replace("OPP_", "o.").replace("_", " ").lower()
    parts = []
    if a != 255:
        parts.append(f"p{a}")
    if name == "ROUND_END" and sub < len(OUTCOME):
        parts.append(OUTCOME[sub])
    elif name in ("OPP_CALL", "ACT_KAN_SELECT") and sub < len(CALL):
        parts.append(CALL[sub])
    if t != 255:
        parts.append(tn(t))
    if t2 != 255:
        parts.append("/" + tn(t2))
    meld = [tn(x) for x in s["meld"][i] if x != 255]
    if meld:
        parts.append("[" + "".join(meld) + "]")
    if name == "SEAT" and "cat" in s:
        c = s["cat"][i]
        parts.append(f"{WINDS[c[0]] if c[0] < 4 else '?'}{' dealer' if c[1] == 1 else ''} rank{int(c[3]) + 1 if c[3] < 4 else '?'}")
    if name == "ROUND_START":
        r = int(s["round_idx"][i])
        parts.insert(0, f"{WINDS[r // 4] if r < 16 else '?'}{r % 4 + 1}")
    fl = int(s["flags"][i])
    flags = [n for b, n in FLAG_NAMES if fl & b]
    label = short + (" " + " ".join(parts) if parts else "")
    detail = [f"#{i} {name}", f"round {int(s['round_idx'][i])} turn {int(s['turn'][i])}"]
    if tg != 255:
        detail.append(f"target p{tg}")
    if flags:
        detail.append("flags: " + ",".join(flags))
    hand = hand_str(s["hand"][i])
    if hand:
        detail.append("hand: " + hand)
    if "cat" in s and (s["cat"][i] != 255).any():
        detail.append("cat: " + " ".join("-" if c == 255 else str(int(c)) for c in s["cat"][i]))
    return label, " · ".join(detail)


# ---- sample ----------------------------------------------------------------------------------------------------------
def load_game(index_path, split, game):
    """(Shard game object, shard name, local id) of the ``game``-th kept game of ``split`` in index order."""
    from mjtrain_model_s.shards import Shard
    index = load_index(index_path)
    rows = np.flatnonzero(index["keep"] & (index["split"] == SPLITS[split]))
    if not 0 <= game < len(rows):
        raise ValueError(f"--game must be in [0, {len(rows)}) for split {split}")
    row = rows[game]
    name = str(index["shards"][index["shard"][row]])
    shard = Shard(shards_root(index, index_path) / name)
    return shard.game(int(index["local"][row])), shard, name, int(index["local"][row])


def make_sample(index_path, split, game, seat, fmt, max_len, round_k):
    """(sample dict, query positions, info) for one seat of one game. ``round_k``: index of the round (among those
    kept by the tokenizer / dataset filters); negative counts from the end."""
    g, shard, name, local = load_game(index_path, split, game)
    try:
        if fmt == "round":
            o = tokenize_game(g, seat=seat, aux=True, format="round", suit_perm=None, dragon_rot=None, seed=0)
            ds = PretrainDataset.__new__(PretrainDataset)  # only for _round_samples (needs max_len and the drop counters)
            ds.max_len, ds._drops = max_len, torch.zeros(1, 4, dtype=torch.int64)
            rounds = ds._round_samples(o, 0)
            if not rounds:
                raise ValueError("no usable round in this game")
            sample = rounds[round_k]
            queries = np.arange(len(sample["kind"]))
            n_rounds = len(rounds)
        else:
            o = tokenize_game(g, seat=seat, aux=True, suit_perm=None, history_dropout=0.0, max_len=max_len, seed=0)
            sample = {k: v for k, v in o.items()}
            starts = np.flatnonzero(sample["kind"] == KINDS["ROUND_START"])
            n_rounds = len(starts)
            r = range(n_rounds)[round_k]
            end = int(starts[r + 1]) if r + 1 < n_rounds else len(sample["kind"])
            queries = np.arange(int(starts[r]), end)
    finally:
        shard.close()
    info = dict(shard=name, local=local, seat=seat, round=round_k, n_rounds=n_rounds)
    return sample, queries, info


# ---- predictions -----------------------------------------------------------------------------------------------------
def _top(logits, names, k=3):
    p = torch.softmax(logits.float(), -1)
    v, i = p.topk(min(k, p.numel()))
    return [[names[j], round(float(x), 3)] for x, j in zip(v, i.tolist()) if x > 0.005]


def decision_rows(model, out, sample):
    """Per decision: position, label (the recorded action) and the model's top choices per head."""
    rows = []
    for d, pos in enumerate(np.asarray(sample["dec_pos"]).tolist()):
        tgt = int(sample["dec_target"][d])
        ks = bool(sample["dec_kan_select"][d]) if "dec_kan_select" in sample else False
        label = ("kan " + tn(tgt)) if ks else (FLAT[tgt] if tgt < len(FLAT) else str(tgt))
        preds = {}
        if model.cfg.format == "game":
            if ks:
                preds["kan_select"] = _top(out["kan_select"][d], TILE_NAMES[:34])
            else:
                preds["policy"] = _top(out["policy"][d], FLAT)
        elif ks:
            preds["kan_select"] = _top(out["kan_select"][d], TILE_NAMES[:34])
        elif int(sample["dec_resp_m"][d]):
            preds["response"] = _top(out["response"][d], RESPONSE)
        else:
            if bin(int(sample["dec_turn_m"][d]) & 31).count("1") > 1:
                preds["turn"] = _top(out["turn_action"][d], TURN)
            preds["discard"] = _top(out["discard"][d], TILE_NAMES[:34])
        rows.append(dict(pos=int(pos), label=label, preds=preds))
    return rows


# ---- main ------------------------------------------------------------------------------------------------------------
def capture(ckpt, sample, queries, device):
    model, cfg, raw = load_model(ckpt, device)
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in collate_pretrain([sample], 1).items()}
    with torch.inference_mode(), record_attention(model, queries) as store:
        out = model(batch, next_token=False)
    names = layer_names(cfg)
    if len(store) != len(names):
        raise RuntimeError(f"captured {len(store)} attention calls for {len(names)} layer applications")
    attn = torch.stack([a[0] for a in store])  # [n_layers, H, Q, K]
    return model, cfg, raw, attn, names, out


def build_page(path, *, title, ckpt, cfg, names, attn, sample, queries, decisions, info):
    n_keys = attn.shape[-1]
    q8 = (attn.clamp(0, 1).sqrt() * 255).round().to(torch.uint8).numpy()
    tokens = []
    for i in range(n_keys):
        label, detail = token_label(sample, i)
        tokens.append(dict(l=label, d=detail, k=KIND_NAMES.get(int(sample["kind"][i]), "?")))
    data = dict(title=title, ckpt=str(ckpt), format=cfg.format, layers=names, heads=cfg.n_heads,
                kv_heads=cfg.n_kv_heads, queries=[int(q) for q in queries], n_keys=n_keys, tokens=tokens,
                decisions=decisions, info=info,
                attn=base64.b64encode(np.ascontiguousarray(q8).tobytes()).decode("ascii"))
    template = (Path(__file__).with_name("attention_viewer.html")).read_text(encoding="utf-8")
    html = template.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(html, encoding="utf-8")
    return len(html)


def main(argv=None):
    from mjtrain_model_s.checkpoint import resolve_checkpoint
    from mjtrain_model_s.train.pretrain import default_data_root
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="run dir, export dir, ckpt_* dir or model.safetensors")
    ap.add_argument("--index", default=None, help="games.npz (default: <data root>/index/games.npz)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--game", type=int, default=0, help="n-th kept game of the split")
    ap.add_argument("--seat", type=int, default=0)
    ap.add_argument("--round", type=int, default=0, help="round index (negative: from the end)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True, help="output .html")
    a = ap.parse_args(argv)
    index = Path(a.index) if a.index else default_data_root() / "index" / "games.npz"
    _, raw = resolve_checkpoint(a.ckpt)
    fmt = raw.get("model", raw).get("format", "game")
    max_len = int(raw.get("data", {}).get("max_len", 2048))
    sample, queries, info = make_sample(index, a.split, a.game, a.seat, fmt, max_len, a.round)
    info.update(game=a.game, split=a.split)
    model, cfg, raw, attn, names, out = capture(a.ckpt, sample, queries, a.device)
    decisions = decision_rows(model, out, sample)
    title = f"{Path(a.ckpt).name} · {fmt} · game {a.game} seat {a.seat} round {a.round}"
    size = build_page(a.out, title=title, ckpt=a.ckpt, cfg=cfg, names=names, attn=attn, sample=sample,
                      queries=queries, decisions=decisions, info=info)
    print(f"{a.out}: {len(names)} layers x {cfg.n_heads} heads, {len(queries)} queries x {attn.shape[-1]} keys, "
          f"{len(decisions)} decisions, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
