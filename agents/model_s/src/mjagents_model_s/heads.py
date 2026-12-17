# SPDX-License-Identifier: MIT
"""Factored log-probabilities of an executed Mortal-46 action under the round-format heads.

One definition shared by the behaviour policy (``LearnerAgent``, KV-cached play) and the mismatch check
(``check.logprob_mismatch``, teacher-forced forward), so a difference between the two can only come from the forward
pass itself.

Factorisation (exactly ``ModelAgent._round_pick``):

* kan-select row   -> ``kan_select`` (34 tile types);
* response row     -> ``response`` (7 options, ``actions.RESPONSE``);
* turn row         -> ``turn_action`` (5 options) when the mask offers more than discards, then, if the choice is
  "discard", the ``discard`` head (34 types);
* a discard of a 5 whose red and normal copy are both legal additionally draws the ``discard_copy`` red bit of that suit
  (Bernoulli, ``sigmoid(logit / T)``); with only one legal copy nothing is drawn.

Head order of the arrays: ``HEADS = (turn_action, discard, discard_copy, response, kan_select)``. A head that was not
used for the row has ``used = False`` and log-prob 0. The joint log-prob of the executed action is the sum over used heads.
The entropy is the joint entropy of the factored choice, ``H(turn) + P(discard) H(discard)`` at a turn row with
``turn_action``, the head's own entropy otherwise; the copy bit is not included.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .model import actions as A

HEADS = ("turn_action", "discard", "discard_copy", "response", "kan_select")
H_TURN, H_DISC, H_COPY, H_RESP, H_KAN = range(5)
_RED_SUIT = torch.zeros(34, dtype=torch.int64)  # discard type -> red 5 index (m, p, s); 0 for other types
for _k, _t in enumerate(A.RED_TYPE):
    _RED_SUIT[_t] = _k


_RED_DEV = {}


def _red_suit(dev):
    """``_RED_SUIT`` on `dev`, copied once (no host-to-device copy inside a CUDA graph capture)."""
    if dev not in _RED_DEV:
        _RED_DEV[dev] = _RED_SUIT.to(dev)
    return _RED_DEV[dev]


def decompose(actions, masks, kan_select):
    """Head choices of executed actions (numpy, vectorised).

    Returns ``choice`` int64 [N, 5] (turn index / discard type / red bit (0 or 1) / response index / kan tile; -1 when
    the head was not used) and ``used`` bool [N, 5]. `masks` are the engine masks of the rows (kan-select rows: bits 0-33).
    """
    actions = np.asarray(actions).astype(np.int64)
    masks = np.asarray(masks).astype(np.int64)
    ks = np.asarray(kan_select).astype(bool)
    n = len(actions)
    leg = A.head_legal(masks, ks)
    choice = np.full((n, 5), -1, np.int64)
    a = np.clip(actions, 0, 45)
    # kan-select
    choice[ks, H_KAN] = actions[ks]
    # response
    resp = leg["is_resp"]
    choice[resp, H_RESP] = A.RESPONSE_OF_FLAT[a[resp]]
    # turn / discard
    turn = leg["is_turn"]
    tc = A.TURN_OF_FLAT[a]
    ta = leg["turn_applies"]
    choice[ta, H_TURN] = tc[ta]
    disc = turn & (a <= 36) & (~ta | (tc == 0))
    choice[disc, H_DISC] = A.TYPE_OF[np.clip(a, 0, 36)][disc]
    # red copy: only when both copies of that suit's 5 are legal
    for k, ty in enumerate(A.RED_TYPE):
        both = disc & (choice[:, H_DISC] == ty) & (((masks >> (34 + k)) & 1) == 1) & (((masks >> ty) & 1) == 1)
        choice[both, H_COPY] = (a[both] == 34 + k).astype(np.int64)
    used = choice >= 0
    if (turn & ~(used[:, H_DISC] | used[:, H_TURN])).any() or (resp & ~used[:, H_RESP]).any():
        raise ValueError("actions do not decompose into the round heads (action outside the row's group)")
    return choice, used


def _entropy(logp):
    p = logp.exp()
    return -torch.where(p > 0, p * logp, torch.zeros_like(p)).sum(-1)


def logprobs_of_choices(out, ch, used, flags, temperature=1.0):
    """Log-probs / entropy of per-head choices (torch, on the logits' device).

    ``ch`` int64 [N, 5] and ``used`` bool [N, 5] in ``HEADS`` order (the copy "choice" is the red bit 0 / 1; unused
    entries are ignored), ``flags = (is_turn, is_resp, is_kan, turn_applies)`` bool [N]. Returns ``logp`` float32 [N, 5]
    (0 where unused) and ``entropy`` float32 [N]. Shared by ``head_logprobs`` (executed actions, numpy decomposition) and
    ``pick.pick_round`` (the choices the sampler just made)."""
    dev = out["discard"].device
    t = float(temperature or 1.0)
    n = len(ch)
    zero = torch.zeros((), device=dev)
    lp = torch.zeros(n, 5, dtype=torch.float32, device=dev)
    ls = {}
    for h, key in ((H_TURN, "turn_action"), (H_DISC, "discard"), (H_RESP, "response"), (H_KAN, "kan_select")):
        ls[h] = F.log_softmax(out[key].float() / t, -1)
        idx = ch[:, h].clamp(min=0)
        lp[:, h] = torch.where(used[:, h], ls[h].gather(1, idx[:, None])[:, 0], zero)
    # copy bit
    red_logit = out["discard_copy"][:, :3].float() / t
    k = _red_suit(dev)[ch[:, H_DISC].clamp(min=0)]
    x = red_logit.gather(1, k[:, None])[:, 0]
    lp[:, H_COPY] = torch.where(used[:, H_COPY], torch.where(ch[:, H_COPY] == 1, -F.softplus(-x), -F.softplus(x)), zero)
    # entropy of the factored (turn, discard | turn) / response / kan-select choice
    is_turn, is_resp, is_kan, ta = flags
    h_turn, h_disc = _entropy(ls[H_TURN]), _entropy(ls[H_DISC])
    ent = torch.zeros(n, dtype=torch.float32, device=dev)
    ent = torch.where(is_turn, torch.where(ta, h_turn + ls[H_TURN][:, 0].exp() * h_disc, h_disc), ent)
    ent = torch.where(is_resp, _entropy(ls[H_RESP]), ent)
    ent = torch.where(is_kan, _entropy(ls[H_KAN]), ent)
    return lp, ent


def head_logprobs(out, masks, kan_select, actions, temperature=1.0):
    """Log-probs / entropy of executed `actions` under masked round-head outputs `out` (``MahjongModel`` decision output).

    ``out`` holds the masked ``turn_action`` [N,5], ``discard`` [N,34], ``response`` [N,7], ``kan_select`` [N,34] logits
    and ``discard_copy`` [N,4] (first three: red 5m/5p/5s), rows aligned with `masks`, `kan_select`, `actions`.
    The behaviour policy is ``softmax(logits / temperature)`` (the copy bit ``sigmoid(logit / temperature)``).
    Returns torch (cpu) ``logp`` float32 [N, 5] (``HEADS`` order, 0 where unused), ``used`` bool [N, 5],
    ``entropy`` float32 [N].
    """
    choice, used_np = decompose(actions, masks, kan_select)
    leg = A.head_legal(np.asarray(masks).astype(np.int64), np.asarray(kan_select).astype(bool))
    dev = out["discard"].device
    flags = tuple(torch.from_numpy(leg[k]).to(dev) for k in ("is_turn", "is_resp", "is_kan", "turn_applies"))
    lp, ent = logprobs_of_choices(out, torch.from_numpy(choice).to(dev), torch.from_numpy(used_np).to(dev), flags,
                                  temperature)
    return lp.cpu(), torch.from_numpy(used_np), ent.cpu()
