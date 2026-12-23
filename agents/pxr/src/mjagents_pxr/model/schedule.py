"""The reader's event bookkeeping: what follows from a kyoku's public events alone, computed in numpy (no parameters).
Events are features.events rows plus type 9, the kyoku's start; ctx (10,) as features.events.start_ctx.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from mjagents_pxr.game.tiles import dora_kind
from mjagents_pxr.model.layers import SEATS, TILES

NMAX = 96                                                       # river capacity (cells per kyoku)
GROW = 16                                                       # the event loop's cache grows by this many cells
DORA = np.array([dora_kind(i) for i in range(TILES)], np.int64)    # indicator kind -> dora kind
CELL_KEYS = ("ci", "kc", "taker", "take_step", "create")       # per cell (B, N)
NOW_KEYS = ("n", "riichi", "meld_k", "meld_t", "meld_f", "dora")  # the running state the read-out reads


def schedule_init_np(ctx: np.ndarray, N: int = NMAX) -> dict:
    """The bookkeeping state of B kyokus at their start (ctx (B, 10))."""
    B = len(ctx)
    z = lambda *s, v=0: np.full(s, v, dtype=np.int64)  # noqa: E731
    dora = np.zeros((B, TILES), dtype=bool)
    dora[np.arange(B), DORA[ctx[:, 9]]] = True
    return {"n": z(B), "nd": z(B, 4), "riichi": z(B, 4), "decl": z(B, 4), "rat": z(B, 4, v=-1), "called_last": z(B, 4),
            "meld_k": z(B, 4, TILES), "meld_t": z(B, 4, 6), "meld_f": z(B, 4, 5), "dora": dora,
            "ci": z(B, N, 10), "kc": z(B, N, v=-1), "taker": z(B, N, v=-1), "take_step": z(B, N, v=-1),
            "create": z(B, N, v=-1)}


def schedule_run_np(st: dict, e_all: np.ndarray, t0: np.ndarray | int = 0) -> dict:
    """Step st in place over e_all (B, T, 9) starting at step t0; per step (T, B, ...) the state before and after."""
    B, T, _ = e_all.shape
    N = st["ci"].shape[1]
    bi, seats = np.arange(B), np.arange(SEATS)
    z = lambda *s, v=0: np.full(s, v, dtype=np.int64)  # noqa: E731
    eye34, eye6, eye5 = np.eye(TILES, dtype=np.int64), np.eye(6, dtype=np.int64), np.eye(5, dtype=np.int64)
    n, nd, riichi, decl, rat, called_last = (st[k] for k in ("n", "nd", "riichi", "decl", "rat", "called_last"))
    meld_k, meld_t, meld_f, dora = st["meld_k"], st["meld_t"], st["meld_f"], st["dora"]
    ci, kc, taker, take_step, create = (st[k] for k in CELL_KEYS)
    t0 = np.broadcast_to(np.asarray(t0, np.int64), (B,))
    out = {k: z(T, B) for k in ("n_b", "nd_a", "decl_a", "riichi_a", "called_a", "after_a", "dora_k", "n")}
    out.update({k: z(T, B, 4) for k in ("riichi_b", "rat_b", "riichi")}, write=np.zeros((T, B), dtype=bool),
               meld_k=z(T, B, 4, TILES), meld_t=z(T, B, 4, 6), meld_f=z(T, B, 4, 5),
               dora=np.zeros((T, B, TILES), dtype=bool))
    for t in range(T):
        e = e_all[:, t]
        typ, a, k = e[:, 0], np.maximum(e[:, 1], 0), e[:, 2]
        valid, kk, cons = typ > 0, np.maximum(k, 0), e[:, 6:9]
        is_dahai, is_call, is_reach = typ == 1, (typ >= 2) & (typ <= 4), typ == 7
        after_a = (meld_t[bi, a].sum(-1) > 0).astype(np.int64)
        nd_a, decl_a, riichi_a, called_a = nd[bi, a], decl[bi, a], riichi[bi, a], called_last[bi, a]
        o = out
        o["n_b"][t], o["nd_a"][t], o["decl_a"][t] = n, nd_a, decl_a
        o["riichi_a"][t], o["called_a"][t] = riichi_a, called_a
        o["after_a"][t], o["dora_k"][t], o["riichi_b"][t], o["rat_b"][t] = after_a, dora[bi, kk] & (k >= 0), riichi, rat
        dahai = valid & is_dahai & (n < N)
        o["write"][t] = dahai
        r = np.nonzero(dahai)[0]
        if len(r):
            ci[r, n[r]] = np.stack([a, e[:, 3], e[:, 4], decl_a, riichi_a, called_a, after_a, nd_a, n,
                                    np.zeros_like(a)], -1)[r]
            kc[r, n[r]], create[r, n[r]] = k[r], t0[r] + t
        r = np.nonzero(valid & is_call & (n >= 1))[0]
        if len(r):
            taker[r, n[r] - 1], take_step[r, n[r] - 1] = a[r], t0[r] + t
        hit = (seats[None] == a[:, None]) & valid[:, None]
        reach_hit, dahai_hit = hit & is_reach[:, None], hit & is_dahai[:, None]
        rat = np.where(reach_hit, n[:, None], rat)
        n = n + dahai
        nd = nd + dahai_hit
        riichi = np.where(reach_hit, 1, riichi)
        decl = np.where(reach_hit, 1, np.where(dahai_hit, 0, decl))
        called_last = np.where(hit & is_call[:, None], 1, np.where(dahai_hit, 0, called_last))
        add = np.where(is_call[:, None], (eye34[np.maximum(cons, 0)] * (cons >= 0)[..., None]).sum(1) + eye34[kk], 0)
        ank = cons[:, 0]                                                    # a closed kan's kind
        add = add + np.where(((typ == 5) & (ank >= 0))[:, None], 4 * eye34[np.maximum(ank, 0)], 0)
        add = add + np.where(((typ == 6) & (k >= 0))[:, None], eye34[kk], 0)
        meld_k = meld_k + add[:, None] * hit[..., None]
        mt = np.where(((typ >= 2) & (typ <= 5))[:, None], eye6[np.clip(typ - 1, 0, 5)], 0)
        mt = mt + np.where((typ == 6)[:, None], eye6[5] - eye6[2], 0)        # an added kan: a pon becomes a kan
        meld_t = meld_t + mt[:, None] * hit[..., None]
        src = np.where(is_call, (np.maximum(e[:, 5], 0) - a) % 4 + 1, np.where(typ == 5, 1, 0))
        meld_f = meld_f + (eye5[src] * (src > 0)[:, None])[:, None] * hit[..., None]
        dora = dora | (eye34[DORA[kk]].astype(bool) & (valid & (typ == 8))[:, None])
        o["n"][t], o["riichi"][t], o["meld_k"][t] = n, riichi, meld_k
        o["meld_t"][t], o["meld_f"][t], o["dora"][t] = meld_t, meld_f, dora
    st.update(n=n, nd=nd, riichi=riichi, decl=decl, rat=rat, called_last=called_last, meld_k=meld_k, meld_t=meld_t,
              meld_f=meld_f, dora=dora)
    return out


def schedule_np(ctx: Tensor, ev: Tensor, N: int = NMAX) -> dict:
    """schedule_run_np's outputs and the final CELL_KEYS of a batch from the kyoku's start (CPU tensors)."""
    st = schedule_init_np(ctx.numpy(), N)
    out = schedule_run_np(st, ev.numpy())
    out.update({k: st[k] for k in CELL_KEYS})
    return {k: torch.from_numpy(v) for k, v in out.items()}
