"""Per-call-type and call/no-call breakdown of the round-format response head on validation decisions.

Uses the trainer's validation stream (same dataset / loader seed as ``Trainer.val_batches``), optionally more batches.
Only response decisions with at least two legal options count (forced passes say nothing).
Run from the main checkout with PYTHONPATH = fullrun/.ext;fullrun, e.g.
  python training/model_s/scripts/response_breakdown.py --ckpt runs/round_base_1ep/best_00070000 --batches 64 --device cpu
"""
import argparse, json, time
from itertools import islice
import numpy as np, torch
from mjtrain_model_s.data.pretrain import PretrainDataset, make_loader
from mjtrain_model_s.checkpoint import resolve_checkpoint, model_config_from_json
from mjtrain_model_s.train import ckpt as C
from mjtrain_model_s.train.pretrain import to_device
from mjagents_model_s.model.model import MahjongModel, expand_bits
from mjagents_model_s.model.actions import RESPONSE

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--config", default=None, help="run config.json (default: next to ckpt)")
ap.add_argument("--batches", type=int, default=16); ap.add_argument("--device", default="cpu")
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--out")
a = ap.parse_args()
torch.set_num_threads(a.threads)

q, raw = resolve_checkpoint(a.ckpt); mcfg = model_config_from_json(raw)
sd = {k.removeprefix("_orig_mod."): v for k, v in C.load_model_weights(q).items()}
model = MahjongModel(mcfg); model.load_state_dict(sd); model.to(a.device).eval()
import pathlib
cfg_path = pathlib.Path(a.config) if a.config else pathlib.Path(a.ckpt).parent / "config.json"
d = json.loads(cfg_path.read_text())["data"]
ds = PretrainDataset("data/index/games.npz", d["val_split"], seat=d["seat"], max_len=d["max_len"], seed=0,
                     format="round", block_games=d["block_games"], dragon_rot=d["dragon_rot"])
ld = make_loader(ds, d["tokens_per_batch"], 0, d["pad_to_multiple"], d["bucket_size"], pin_memory=False)
ld.generator = torch.Generator().manual_seed(12345)

P, T, M = [], [], []
t0 = time.time()
with torch.no_grad():
    for cpu in islice(iter(ld), a.batches):
        b = to_device(cpu, a.device)
        out = model(b, next_token=False)
        t = b["dec_resp_t"].long(); m = expand_bits(b["dec_resp_m"], 7)
        keep = (t >= 0) & (m.sum(-1) >= 2) & (b["dec_weight"] > 0)
        lg = out["response"].float().masked_fill(~m, float("-inf"))
        P.append(torch.softmax(lg[keep], -1).cpu()); T.append(t[keep].cpu()); M.append(m[keep].cpu())
P, T, M = torch.cat(P).numpy(), torch.cat(T).numpy(), torch.cat(M).numpy()
n = len(T); pred = P.argmax(-1); pt = P[np.arange(n), T]
print(f"{n} response decisions with a choice ({a.batches} batches, {time.time() - t0:.0f}s)")

rows = []
for c, name in enumerate(RESPONSE):
    leg = M[:, c]; hum = T == c; prd = pred == c
    if not leg.any(): continue
    rows.append({"class": name, "legal_n": int(leg.sum()), "human_n": int(hum.sum()),
                 "human_rate_when_legal": float(hum[leg].mean()), "model_prob_when_legal": float(P[leg, c].mean()),
                 "model_argmax_rate_when_legal": float(prd[leg].mean()),
                 "recall": float((prd & hum).sum() / max(hum.sum(), 1)), "precision": float((prd & hum).sum() / max(prd.sum(), 1)),
                 "nll_when_human_chose": float(-np.log(np.maximum(pt[hum], 1e-12)).mean()) if hum.any() else None})

# call vs no-call: rows where some call (chi/pon/daiminkan) is legal and the human did not ron
cl = M[:, 1:6].any(-1) & (T != 6)
pc = P[cl, 1:6].sum(-1) / np.maximum(P[cl, 0] + P[cl, 1:6].sum(-1), 1e-12)  # renormalised without ron
hc = (T[cl] >= 1) & (T[cl] <= 5); mc = pc > 0.5
bnll = -np.log(np.maximum(np.where(hc, pc, 1 - pc), 1e-12))
cn = {"n": int(cl.sum()), "human_call_rate": float(hc.mean()), "model_mean_p_call": float(pc.mean()),
      "model_argmax_call_rate": float(mc.mean()), "recall_call": float(mc[hc].mean()), "recall_pass": float((~mc)[~hc].mean()),
      "balanced_acc": float((mc[hc].mean() + (~mc)[~hc].mean()) / 2), "nll_call": float(bnll[hc].mean()),
      "nll_pass": float(bnll[~hc].mean()), "nll_all": float(bnll.mean()), "nll_balanced": float((bnll[hc].mean() + bnll[~hc].mean()) / 2)}
# which call, given the human called (and the model's call mass renormalised over legal calls)
wc = cl.copy(); wc[cl] = hc
q = P[wc, 1:6] / np.maximum(P[wc, 1:6].sum(-1, keepdims=True), 1e-12)
tt = T[wc] - 1
which = {"n": int(wc.sum()), "acc": float((q.argmax(-1) == tt).mean()), "nll": float(-np.log(np.maximum(q[np.arange(len(tt)), tt], 1e-12)).mean())}

res = {"ckpt": a.ckpt, "n": n, "per_class": rows, "call_vs_pass": cn, "which_call_given_call": which}
print(f"\n{'class':10s} {'legal':>7s} {'human':>6s} {'hum%':>6s} {'p%':>6s} {'argmax%':>7s} {'recall':>6s} {'prec':>6s} {'nll':>6s}")
for r in rows:
    nl = f"{r['nll_when_human_chose']:.3f}" if r["nll_when_human_chose"] is not None else "-"
    print(f"{r['class']:10s} {r['legal_n']:7d} {r['human_n']:6d} {100*r['human_rate_when_legal']:6.1f} {100*r['model_prob_when_legal']:6.1f} "
          f"{100*r['model_argmax_rate_when_legal']:7.1f} {r['recall']:6.3f} {r['precision']:6.3f} {nl:>6s}")
print("\ncall vs pass:", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in cn.items()}))
print("which call | called:", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in which.items()}))
if a.out:
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
