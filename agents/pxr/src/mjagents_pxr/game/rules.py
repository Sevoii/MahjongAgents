"""riichienv helpers (melds, shanten and waits, ron evaluation, action types as ints) and batched shanten (pxr_rs)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import riichienv as rv

import pxr_rs
from mjagents_pxr.game.tiles import IdAllocator, Tile

NOT_YAKU = {31, 32, 33, 34}                    # riichienv ids of dora, red dora, ura dora, nuki dora
_RV_MELD = {"chi": rv.MeldType.Chi, "pon": rv.MeldType.Pon, "daiminkan": rv.MeldType.Daiminkan,
            "ankan": rv.MeldType.Ankan, "kakan": rv.MeldType.Kakan}

# riichienv's action types as ints (not the meld codes of melds.py)
_AT = rv.ActionType
DISCARD, RIICHI, PASS = int(_AT.DISCARD), int(_AT.RIICHI), int(_AT.PASS)
CHI, PON, DAIMINKAN, ANKAN, KAKAN = int(_AT.CHI), int(_AT.PON), int(_AT.DAIMINKAN), int(_AT.ANKAN), int(_AT.KAKAN)
TSUMO, RON, KYUSHU = int(_AT.TSUMO), int(_AT.RON), int(_AT.KYUSHU_KYUHAI)


@dataclass
class Meld:
    """One exposed (or closed-kan) group of a seat."""

    kind: str                                           # "chi", "pon", "daiminkan", "ankan" or "kakan"
    tiles: list[Tile] = field(default_factory=list)     # every tile, the called one included
    from_seat: int = -1                                 # absolute seat called from; -1 for ankan


class Ron(NamedTuple):
    """riichienv's evaluation of a ron (yaku ids without dora)."""

    is_win: bool
    yaku: tuple[int, ...]
    han: int
    fu: int
    yakuman: int


def rv_melds(melds: Sequence[Meld], alloc: IdAllocator) -> list:
    """The melds as riichienv melds, their tiles' ids taken from alloc."""
    return [rv.Meld(_RV_MELD[m.kind], alloc.ids(m.tiles), m.kind != "ankan", m.from_seat) for m in melds]


def take_copy(alloc: IdAllocator, kind: int) -> int | None:
    """A free black copy of the kind, else the red one, else None."""
    for red in (False, True):
        try:
            return alloc.take((kind, red))
        except ValueError:
            continue
    return None


def hand_status(concealed: Sequence[Tile], melds: Sequence[Meld]) -> tuple[int, list[int]]:
    """Shanten (-1 = complete) and, when tenpai, the shape waits (34 kinds; karaten and yaku-less included)."""
    alloc = IdAllocator()
    rv_m = rv_melds(melds, alloc)
    ids = alloc.ids(concealed)
    sh = rv.calculate_shanten(ids)
    waits = list(rv.HandEvaluator(ids, rv_m).get_waits()) if sh == 0 else []
    return sh, waits


def evaluate_ron(concealed: Sequence[Tile], melds: Sequence[Meld], win: int, riichi: bool, seat_wind: int,
                 round_wind: int, indicators: Sequence[int] = ()) -> Ron | None:
    """riichienv's evaluation of a ron on kind `win` (no chance yaku); None if every copy of it is held."""
    alloc = IdAllocator()
    rv_m = rv_melds(melds, alloc)
    ev = rv.HandEvaluator(alloc.ids(concealed), rv_m)
    win_id = take_copy(alloc, win)
    if win_id is None:
        return None
    dora_ids = [i for i in (take_copy(alloc, k) for k in indicators) if i is not None]
    cond = rv.Conditions(tsumo=False, riichi=riichi, player_wind=seat_wind, round_wind=round_wind)
    res = ev.calc(win_id, dora_ids, cond)
    return Ron(bool(res.is_win), tuple(y for y in (res.yaku or []) if y not in NOT_YAKU), res.han, res.fu,
               int(bool(res.yakuman)))


def shanten_i8(hands: np.ndarray, sets: int | Sequence[int] | np.ndarray) -> np.ndarray:
    """Shanten (B,) int8 of concealed hands (B, 34) or (34,), -1 if complete; sets (4 - melds): one or per hand."""
    hands = np.ascontiguousarray(hands, dtype=np.uint8)
    n = hands.size // 34
    sets = np.asarray(sets, dtype=np.uint8)
    sets = np.ascontiguousarray(sets).reshape(n) if sets.size == n else np.broadcast_to(sets, (n,)).copy()
    return np.frombuffer(pxr_rs.shanten_batch(hands.tobytes(), sets.tobytes()), np.int8)
