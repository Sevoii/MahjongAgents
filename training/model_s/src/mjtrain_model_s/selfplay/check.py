# SPDX-License-Identifier: MIT
"""Stage 0 mismatch check: behaviour log-probs of KV-cached play vs a teacher-forced forward.

``logprob_mismatch(model, records)`` re-tokenizes every learner seat of the records in the player round format, slices
the rounds the way training does (one sample per round and seat), runs the normal full forward (no KV cache, no
sampling) and scores the *recorded* actions with the same factorisation as the behaviour policy
(``heads.head_logprobs``). The differences to the recorded ``beh_logp_heads`` / ``beh_logp`` / ``beh_entropy`` are
the mismatch between the data-collection path and the training path. fp32 on CPU agrees to ~1e-5; bf16 autocast
gives small, visible differences.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

from mjtrain_model_s.data.pretrain import TOKEN_FIELDS, collate_pretrain
from mjagents_model_s.model import actions as A

from mjagents_model_s import heads as H
from .records import GameRecord, tokenize_record


def _round_samples(o: dict, rec_beh: dict, max_len: Optional[int]):
    """One sample per round of a seat's tokenization (as ``PretrainDataset._round_samples``) with the recorded
    behaviour rows attached. Returns (samples, number of rows skipped for a too long round)."""
    offs = o["round_offsets"].astype(np.int64)
    bounds = np.searchsorted(o["dec_round"].astype(np.int64), np.arange(len(offs)))
    dec = {k: v for k, v in o.items() if k.startswith(("dec_", "aux_")) and k != "dec_round"}
    dec.update(A.derive_head_targets(o))
    out, skipped = [], 0
    for r in range(len(offs) - 1):
        a, b, da, db = int(offs[r]), int(offs[r + 1]), int(bounds[r]), int(bounds[r + 1])
        if db == da:
            continue
        if max_len is not None and b - a > max_len:
            skipped += db - da
            continue
        s = {k: o[k][a:b] for k in TOKEN_FIELDS if k in o}
        s.update({k: v[da:db] for k, v in dec.items()})
        s["dec_pos"] = (o["dec_pos"][da:db].astype(np.int64) - a).astype(np.int32)
        s["_beh"] = {k: v[da:db] for k, v in rec_beh.items()}
        out.append(s)
    return out, skipped


@torch.inference_mode()
def logprob_mismatch(model, records: Sequence[GameRecord], device="cpu", amp: Optional[str] = None, batch_size: int = 16,
                     temperature: float = 1.0, max_len: Optional[int] = 2048, max_rows: Optional[int] = None,
                     only_version: Optional[int] = None) -> dict:
    """Compare recorded behaviour log-probs with a teacher-forced forward of `model` (round format, eval mode).

    Rows without a choice (forced: one legal action) are excluded from the statistics (both sides are exactly 0).
    `temperature` must be the one the learner sampled with. `only_version`: compare only the rows sampled by that policy
    version (pass the model holding those weights; rows of other versions are ignored, as forced ones). Rounds longer than `max_len` tokens are skipped (counted).
    Returns ``{"n_rows", "n_forced", "n_skipped", "max_abs_joint", "mean_abs_joint", "max_abs_entropy", "heads": {head:
    {"n", "max_abs", "mean_abs"}}, "worst": (game_id, seat, row)}``.
    """
    model.eval()
    dev = torch.device(device)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)
    samples, skipped = [], 0
    for rec in records:
        for seat in rec.learner_seats:
            o = tokenize_record(rec, seat, "player")
            beh = {k: o[k] for k in ("beh_action", "beh_logp_heads", "beh_used", "beh_logp", "beh_entropy", "beh_forced",
                                     "beh_version")}
            smp, sk = _round_samples(o, beh, max_len)
            for s in smp:
                s["_id"] = (rec.meta.get("game_id"), seat)
            samples += smp
            skipped += sk
    diffs = {h: [] for h in H.HEADS}
    joint, ent = [], []
    n_forced = n_rows = 0
    worst = (-1.0, None)
    order = sorted(range(len(samples)), key=lambda j: len(samples[j]["kind"]))
    for a in range(0, len(order), batch_size):
        idx = order[a:a + batch_size]
        batch_s = [samples[j] for j in idx]
        batch = collate_pretrain([{k: v for k, v in s.items() if k not in ("_beh", "_id")} for s in batch_s],
                                 pad_to_multiple=64)
        batch = {k: v.to(dev) for k, v in batch.items()}
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(batch, next_token=False, with_q=False)
        beh = {k: np.concatenate([s["_beh"][k] for s in batch_s]) for k in batch_s[0]["_beh"]}
        masks = batch["dec_mask"].cpu().numpy()
        ksel = batch["dec_kan_select"].cpu().numpy()
        lp, used, en = H.head_logprobs(out, masks, ksel, beh["beh_action"], temperature)
        lp, used, en = lp.numpy(), used.numpy(), en.numpy()
        forced = beh["beh_forced"]
        n_forced += int(forced.sum())
        keep = ~forced
        if only_version is not None:
            keep &= beh["beh_version"] == only_version
        n_rows += int(keep.sum())
        if not (used[keep] == beh["beh_used"][keep]).all():
            raise AssertionError("teacher-forced head usage differs from the recorded one (tokenization mismatch)")
        d = np.abs(lp - beh["beh_logp_heads"])
        for h, name in enumerate(H.HEADS):
            m = keep & used[:, h]
            if m.any():
                diffs[name].append(d[m, h])
        dj = np.abs(lp.sum(1) - beh["beh_logp"])[keep]
        joint.append(dj)
        ent.append(np.abs(en - beh["beh_entropy"])[keep])
        if len(dj) and float(dj.max()) > worst[0]:
            k = int(np.argmax(np.where(keep, np.abs(lp.sum(1) - beh["beh_logp"]), -1)))
            sid = np.repeat(np.arange(len(batch_s)), [len(s["dec_pos"]) for s in batch_s])[k]
            worst = (float(dj.max()), (*batch_s[int(sid)]["_id"], int(k)))
        if max_rows and n_rows >= max_rows:
            break
    joint = np.concatenate(joint) if joint else np.zeros(0)
    ent = np.concatenate(ent) if ent else np.zeros(0)
    heads = {}
    for h, v in diffs.items():
        v = np.concatenate(v) if v else np.zeros(0)
        heads[h] = {"n": int(len(v)), "max_abs": float(v.max()) if len(v) else 0.0,
                    "mean_abs": float(v.mean()) if len(v) else 0.0}
    return {"n_rows": n_rows, "n_forced": n_forced, "n_skipped": skipped,
            "max_abs_joint": float(joint.max()) if len(joint) else 0.0,
            "mean_abs_joint": float(joint.mean()) if len(joint) else 0.0,
            "max_abs_entropy": float(ent.max()) if len(ent) else 0.0, "heads": heads, "worst": worst[1]}
