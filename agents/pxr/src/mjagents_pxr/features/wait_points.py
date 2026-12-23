"""Wait points: per tenpai discard slot, the mean points of a win on its waits by riichienv's scorer (ron and tsumo,
as now and declaring riichi), weighted by unseen copies; no ura, ippatsu, honba or sticks."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import riichienv as rv

from mjagents_pxr.game.melds import MELD_NAMES
from mjagents_pxr.game.rules import NOT_YAKU, Meld, rv_melds, take_copy
from mjagents_pxr.game.tiles import FIVES, IdAllocator

WP_F = 4                                    # ron, tsumo as now; ron, tsumo declaring riichi
SCALE = 10_000.0


def _concealed(hand: np.ndarray, reds: Sequence[bool]) -> list[tuple[int, bool]]:
    """The concealed tiles (kind, red) of 34 counts and the red fives held."""
    out = []
    for k, n in enumerate(np.asarray(hand, np.int64)):
        r = k in FIVES and bool(reds[FIVES.index(k)]) and n > 0
        out += [(k, True)] * int(r) + [(k, False)] * (int(n) - int(r))
    return out


def _points(ev: rv.HandEvaluator, alloc: IdAllocator, win: int, dora: list[int], cond: rv.Conditions,
            dealer: bool) -> float:
    """The points the winner receives for a win on kind `win` (0 without a yaku or a free copy)."""
    a = alloc.copy()
    wid = take_copy(a, win)
    if wid is None:
        return 0.0
    ind = [i for i in (take_copy(a, k) for k in dora) if i is not None]
    res = ev.calc(wid, ind, cond)
    if not (res.is_win and any(y not in NOT_YAKU for y in (res.yaku or []))):
        return 0.0
    if cond.tsumo:
        return float(3 * res.tsumo_agari_ko if dealer else res.tsumo_agari_oya + 2 * res.tsumo_agari_ko)
    return float(res.ron_agari)


def slot_wait_points(hand: np.ndarray, reds: Sequence[bool], melds: Sequence, f: dict, unseen: np.ndarray,
                     winds: tuple[int, int], indicators: Sequence[int], riichi_ok: bool = True,
                     in_riichi: bool = False) -> np.ndarray:
    """(37, WP_F) float32 wait points / SCALE of one root (f: its analytic features; riichi_ok False after a call)."""
    out = np.zeros((37, WP_F), np.float32)
    sh = np.asarray(f["shanten_after"]).reshape(37)
    legal = np.asarray(f["slot_discard"]).reshape(37) > 0
    ri = np.asarray(f["slot_riichi"]).reshape(37) > 0
    tenpai = np.flatnonzero((sh == 0) & (legal | ri))
    if not len(tenpai):
        return out
    waits_all = np.asarray(f["waits_after"]).reshape(37, 34)
    furi = np.asarray(f["furiten_after"]).reshape(37) > 0
    unseen = np.asarray(unseen, np.float64)
    ms = [Meld(MELD_NAMES[t] if isinstance(t, (int, np.integer)) else str(t), [(int(k), bool(r)) for k, r in tl])
          for t, tl in melds]
    sw, rw = int(winds[0]) - 27, int(winds[1]) - 27
    dealer = sw == 0
    dora = [int(k) for k in indicators]
    for s in tenpai:
        h, rd = np.asarray(hand, np.int64).copy(), list(map(bool, reds))
        k = s if s < 34 else FIVES[s - 34]
        h[k] -= 1
        if s >= 34:
            rd[s - 34] = False
        elif k in FIVES and rd[FIVES.index(k)] and h[k] == 0:
            rd[FIVES.index(k)] = False                         # the last copy was the red one
        waits = np.flatnonzero(waits_all[s] > 0)
        w = unseen[waits]
        if w.sum() <= 0:
            continue
        w = w / w.sum()
        alloc = IdAllocator()
        rv_m = rv_melds(ms, alloc)
        ev = rv.HandEvaluator(alloc.ids(_concealed(h, rd)), rv_m)
        for j, (declare, tsumo) in enumerate(((False, False), (False, True), (True, False), (True, True))):
            riichi = declare or in_riichi
            if declare and not (riichi_ok and ri[s]):
                continue
            if not tsumo and furi[s]:
                continue
            cond = rv.Conditions(tsumo=tsumo, riichi=riichi, player_wind=sw, round_wind=rw)
            out[s, j] = sum(wt * _points(ev, alloc, int(t), dora, cond, dealer) for t, wt in zip(waits, w)) / SCALE
    return out
