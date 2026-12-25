# SPDX-License-Identifier: MIT
"""Round-format heads -> Mortal-46 actions (and behaviour log-probs), vectorised on the device the logits live on.

One definition of what ``ModelAgent._round_pick`` does row by row (kept there as the reference):

* kan-select row -> ``kan_select`` head (34 tile types);
* response row (pass legal) -> ``response`` head -> ``actions.FLAT_OF_RESPONSE``;
* turn row -> ``turn_action`` when the mask offers more than discards, then for a discard the ``discard`` head; a 5 whose
  red and normal copy are both legal takes the red bit (logit > 0 greedy, Bernoulli(sigmoid(logit / T)) sampled); with
  one legal copy, that copy.

Sampling uses one uniform per (row, head) given by the caller (``dec_u`` [N, 5]: turn, discard, response, kan-select, red
bit) and inverse-CDF sampling of ``softmax(logits / T)``, so the draws belong to the *rows* (poll order) and do not depend
on how rows are batched or ordered inside the forward. The result of a whole batch comes back as ONE float32 tensor
``[N, 1 (+ 11)]`` (action, then with ``with_logp`` the 5 head log-probs, 5 used flags and the entropy), i.e. a single
device-to-host copy.
"""
import numpy as np
import torch

from .model import actions as A
from . import heads as H

_TABLES = {}


def _tables(dev):
    t = _TABLES.get(dev)
    if t is None:
        red_idx = torch.full((34,), -1, dtype=torch.int64)
        for k, ty in enumerate(A.RED_TYPE):
            red_idx[ty] = k
        t = {"red_idx": red_idx.to(dev),
             "flat_turn": torch.tensor([0 if f is None else f for f in A.FLAT_OF_TURN], dtype=torch.int64, device=dev),
             "flat_resp": torch.tensor(A.FLAT_OF_RESPONSE, dtype=torch.int64, device=dev)}
        _TABLES[dev] = t
    return t


def sample_logits(logits, u, temperature):
    """Index drawn from ``softmax(logits / T)`` by inverse CDF at uniform ``u`` [N] (never lands on a zero-probability entry)."""
    c = torch.softmax(logits / temperature, -1).cumsum(-1)
    top = c[:, -1:]
    x = torch.minimum(u[:, None] * top, torch.nextafter(top, torch.zeros_like(top)))
    return torch.searchsorted(c, x, right=True)[:, 0].clamp_(max=logits.size(-1) - 1)


def row_flags(mask, ks, turn_m):
    """(is_turn, is_resp, turn_applies) bool [N] from the engine mask rows (the ``actions.head_legal`` groups)."""
    is_resp = ((mask >> 45) & 1).bool() & ~ks
    is_turn = ~ks & ~is_resp
    return is_turn, is_resp, is_turn & ((turn_m & ~1) != 0)


@torch.no_grad()    # (not inference_mode: torch.compile cannot trace into that)
def pick_round(out, d, temperature=1.0, greedy=True, with_logp=False):
    """Masked head outputs ``out`` of N decision rows + the rows' ``d`` (``dec_mask`` int64, ``dec_kan_select`` bool,
    ``dec_turn_m``, and ``dec_u`` float32 [N, 5] unless greedy; all on the logits' device) -> float32 ``[N, 1]`` /
    ``[N, 12]`` (see the module docstring)."""
    dev = out["discard"].device
    tb = _tables(dev)
    mask, ks, turn_m = d["dec_mask"].long(), d["dec_kan_select"].bool(), d["dec_turn_m"].long()
    is_turn, is_resp, ta = row_flags(mask, ks, turn_m)
    heads = [out["turn_action"], out["discard"], out["response"], out["kan_select"]]
    red = out["discard_copy"][:, :3].float()
    if greedy:
        turn, disc, resp, kan = (h.argmax(-1) for h in heads)
    else:
        u = d["dec_u"].float()
        turn, disc, resp, kan = (sample_logits(h, u[:, i], temperature) for i, h in enumerate(heads))
    tc = torch.where(ta, turn, torch.zeros_like(turn))
    k = tb["red_idx"][disc]                                  # red 5 index of the discard type, -1 for other types
    kc = k.clamp(min=0)
    red_ok = ((mask >> (34 + kc)) & 1).bool() & (k >= 0)
    norm_ok = ((mask >> disc) & 1).bool()
    x = red.gather(1, kc[:, None])[:, 0]
    bit = x > 0 if greedy else d["dec_u"][:, 4].float() < torch.sigmoid(x / temperature)
    a_disc = torch.where(red_ok & (~norm_ok | bit), 34 + kc, disc)
    action = torch.where(ks, kan, torch.where(is_resp, tb["flat_resp"][resp],
                                              torch.where(tc != 0, tb["flat_turn"][tc], a_disc)))
    # a row whose deciding head has no finite maximum (NaN / inf logits) comes back as NaN: `unpack` raises
    top = [h.amax(-1).float() for h in heads]
    ok = torch.isfinite(torch.where(ks, top[3], torch.where(is_resp, top[2], torch.where(ta, top[0], top[1])))) & \
        (~is_turn | (tc != 0) | torch.isfinite(top[1]))
    action = torch.where(ok, action.float(), torch.nan)
    if not with_logp:
        return action[:, None]
    used_disc = is_turn & (tc == 0)
    used_copy = used_disc & red_ok & norm_ok
    choice = torch.stack([turn, disc, bit.long(), resp, kan], 1)
    used = torch.stack([ta, used_disc, used_copy, is_resp, ks], 1)
    lp, ent = H.logprobs_of_choices(out, choice, used, (is_turn, is_resp, ks, ta), temperature)
    return torch.cat([action[:, None], lp, used.float(), ent[:, None]], 1)


def unpack(res, with_logp):
    """Host copy of ``pick_round``'s result -> (actions int16 [N], logp_heads [N,5], used [N,5], entropy [N])."""
    res = res.numpy() if isinstance(res, torch.Tensor) else res
    if np.isnan(res[:, 0]).any():
        raise RuntimeError("model_s: the network returned non-finite outputs")
    act = res[:, 0].astype(np.int16)
    if not with_logp:
        return act, None, None, None
    return act, res[:, 1:6], res[:, 6:11] > 0.5, res[:, 11]
