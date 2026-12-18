"""Score round- and game-format checkpoints on the SAME validation decisions (paired per game).
Run with PYTHONPATH = fullrun/.ext;fullrun from the main checkout."""
import argparse, json, sys, time
import numpy as np, torch
import mjtrain_model_s.data.pretrain as P
from mjtrain_model_s.data.pretrain import PretrainDataset, collate_pretrain
from mjtrain_model_s.checkpoint import resolve_checkpoint, model_config_from_json
from mjtrain_model_s.train import ckpt as C
from mjtrain_model_s.train.pretrain import to_device
from mjagents_model_s.model.model import MahjongModel
from mjtrain_model_s.loss import policy_terms, round_head_terms
from mjtrain_model_s.shards import Shard

ap = argparse.ArgumentParser()
ap.add_argument("--round", nargs="+"); ap.add_argument("--game", nargs="+")
ap.add_argument("--games", type=int, default=800); ap.add_argument("--out")
a = ap.parse_args()
dev = "cuda"; IDX = "data/index/games.npz"; tok = P.tokenize_game; BASE = 10000

def load(p):
    q, raw = resolve_checkpoint(p); cfg = model_config_from_json(raw)
    sd = {k.removeprefix("_orig_mod."): v for k, v in C.load_model_weights(q).items()}
    m = MahjongModel(cfg); m.load_state_dict(sd); return m.to(dev).eval(), cfg.format

@torch.no_grad()
def nll(model, fmt, b):
    b = to_device(b, dev)
    with torch.autocast("cuda", torch.bfloat16):
        out = model(b, next_token=False)
    if fmt == "round":
        h, parts = round_head_terms(out, b)
        x = sum(h[k][0] for k in ("turn_action", "discard", "response", "kan_select")) + parts["red"]
    else:
        x = policy_terms(out, b)[0]
    return torch.where(b["dec_weight"] > 0, x.float(), 0.0).cpu().numpy()

def batches(samples, mult, budget=32768):
    samples = sorted(samples, key=lambda s: len(s["kind"])); cur = []
    for s in samples:
        if cur and (len(cur) + 1) * P._padded(len(s["kind"]), mult) > budget:
            yield collate_pretrain(cur, mult); cur = []
        cur.append(s)
    if cur: yield collate_pretrain(cur, mult)

rds = PretrainDataset(IDX, "val", seat="all", max_len=128, format="round")
def both(game, seat, call):
    """(round samples, game sample) with a shared uid per decision."""
    r = tok(game, seat=seat, aux=True, format="round", suit_perm=None, dragon_rot=None, seed=0, tonpuusen=False)
    g = tok(game, seat=seat, aux=True, suit_perm=None, history_dropout=0.0, max_len=2048, seed=0)
    n = len(r["dec_target"])
    assert n == len(g["dec_target"]) and all((r[k] == g[k]).all() for k in ("dec_target", "dec_mask", "dec_kan_select", "dec_weight"))
    uid = call * BASE + np.arange(n, dtype=np.int64); r["dec_uid"] = uid; g["dec_uid"] = uid
    return rds._round_samples(r, 0), g

def own_val(fmt):
    """The trainer's fixed validation batches, with (game, seat) of every sequence recorded through uids."""
    calls = []
    def wrap(game, seat=None, **kw):
        o = tok(game, seat=seat, **kw); calls.append((game, seat))
        o["dec_uid"] = (len(calls) - 1) * BASE + np.arange(len(o["dec_target"]), dtype=np.int64); return o
    P.tokenize_game = wrap
    if fmt == "round":
        ds = PretrainDataset(IDX, "val", seat="all", max_len=128, seed=0, format="round"); ld = P.make_loader(ds, 16384, 0, 16, 1024, pin_memory=False)
    else:
        ds = PretrainDataset(IDX, "val", seat="random", max_len=2048, seed=0); ld = P.make_loader(ds, 16384, 0, 64, 128, pin_memory=False)
    ld.generator = torch.Generator().manual_seed(12345)
    it = iter(ld); bs = [next(it) for _ in range(16)]
    P.tokenize_game = tok
    uids = np.concatenate([b["dec_uid"].numpy() for b in bs])
    rs, gs = [], []
    for c in np.unique(uids // BASE):
        r, g = both(*calls[c], int(c)); rs += r; gs.append(g)
    return bs, uids, rs, gs, {int(c): id(calls[c][0]) for c in np.unique(uids // BASE)}

models = [(p, *load(p)) for p in a.round + a.game]
res = {}
def run(name, rs, gs, keep=None, own=None, group=None):
    info = {}; per = {}
    for s in (*rs,):
        for u, w, cl, ks, m in zip(s["dec_uid"], s["dec_weight"], s["dec_class"], s["dec_kan_select"], s["dec_mask"]): info[int(u)] = (float(w), bool(int(m) >> 45 & 1 and not ks))
    ids = np.array(sorted(info)); 
    if keep is not None: ids = np.intersect1d(ids, keep)
    w = np.array([info[int(u)][0] for u in ids]); resp = np.array([info[int(u)][1] for u in ids])
    for p, m, fmt in models:
        U, X = [], []
        for b in batches(rs if fmt == "round" else gs, 16 if fmt == "round" else 64):
            U.append(b["dec_uid"].numpy()); X.append(nll(m, fmt, b))
        U, X = np.concatenate(U), np.concatenate(X); o = np.argsort(U); U, X = U[o], X[o]
        j = np.searchsorted(U, ids); assert (U[j] == ids).all(); per[p] = X[j]
        assert np.isfinite(per[p]).all()
    pos = w > 0; g = group(ids)
    out = {"n_decisions": len(ids), "n_weighted": int(pos.sum()), "n_games": len(np.unique(g)), "models": {}}
    _, gi = np.unique(g, return_inverse=True); gw = np.bincount(gi, w)
    ref = models[0][0]
    for p, _, fmt in models:
        x = per[p]; d = per[ref] - x; mean = (d * w).sum() / w.sum()
        e = np.bincount(gi, d * w) - mean * gw; se = np.sqrt((e ** 2).sum()) / w.sum()
        f = np.bincount(gi, x * w) - (x * w).sum() / w.sum() * gw
        out["models"][p] = dict(nll=(x * w).sum() / w.sum(), se=np.sqrt((f ** 2).sum()) / w.sum(), unweighted=x[pos].mean(),
            turn=(x * w)[~resp].sum() / w[~resp].sum(), response=(x * w)[resp].sum() / w[resp].sum(), ref_minus_this=mean, paired_se=se)
    res[name] = out; print(name, json.dumps(out, indent=1, default=float), flush=True)

t = time.time()
for fmt in ("round", "game"):
    bs, uids, rs, gs, gid = own_val(fmt)
    for p, m, f in models:  # reproduce the recorded number on the trainer's own batches
        if f == fmt:
            x = np.concatenate([nll(m, f, b) for b in bs]); w = np.concatenate([b["dec_weight"].numpy() for b in bs])
            print(f"reproduced own-val {p}: {(x * w).sum() / w.sum():.5f} over {len(w)} decisions", flush=True)
    run(f"{fmt}_own_val", rs, gs, keep=uids, group=lambda ids: np.array([gid[int(u // BASE)] for u in ids]))
rng = np.random.default_rng(2026)
where = [(i, int(l)) for i, (_, rows) in enumerate(rds.shards) for l in rows]
pick = sorted(where[i] for i in rng.choice(len(where), a.games, replace=False))
rs, gs, call, si, sh = [], [], 0, None, None
for i, l in pick:
    if i != si:
        if sh: sh.close()
        sh, si = Shard(rds.root / rds.shards[i][0]), i
    game = sh.game(l)
    for s in range(4):
        r, g = both(game, s, call); rs += r; gs.append(g); call += 1
print("drops", rds.drop_stats(), "load s", round(time.time() - t), flush=True)
run("random_games", rs, gs, group=lambda ids: ids // BASE // 4)
if a.out: json.dump(res, open(a.out, "w"), indent=1, default=float)
print("total s", round(time.time() - t))
