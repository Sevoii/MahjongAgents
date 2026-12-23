"""Tile notation: 34 kinds (0-8 1m-9m, 9-17 1p-9p, 18-26 1s-9s, 27-33 E S W N P F C) and a red flag, as mjai names
("5mr"), riichienv's 136 ids (ids 16 / 52 / 88 are red) and 37 discard slots (34..36 the red fives).
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

NUM_KINDS = 34
FIVES = (4, 13, 22)                 # kinds that have a red copy (5m, 5p, 5s)
RED_IDS = (16, 52, 88)              # their red copies as 136 ids (copy 0 of each five)
DRAGONS = (31, 32, 33)              # P F C
SLOT_KINDS = tuple(range(NUM_KINDS)) + FIVES     # the 37 discard slots' kinds (34..36: the red fives)
_HONORS = {"E": 27, "S": 28, "W": 29, "N": 30, "P": 31, "F": 32, "C": 33}
_SUIT_BASE = {"m": 0, "p": 9, "s": 18}
_WIND_KIND = {"E": 0, "S": 1, "W": 2, "N": 3}

Tile = tuple[int, bool]             # (kind, red)


def dora_kind(indicator: int) -> int:
    """Dora kind indicated by `indicator` (9 -> 1, N -> E, C -> P)."""
    if indicator < 27:
        return indicator - indicator % 9 + (indicator % 9 + 1) % 9
    if indicator < 31:
        return 27 + (indicator - 26) % 4
    return 31 + (indicator - 30) % 3


def parse_pai(pai: str) -> Tile:
    """Parse an mjai tile string, e.g. "5mr" -> (4, True), "C" -> (33, False)."""
    if pai in _HONORS:
        return _HONORS[pai], False
    return _SUIT_BASE[pai[1]] + int(pai[0]) - 1, pai.endswith("r")


def wind_index(wind: str) -> int:
    """mjai wind letter -> 0..3 (east = 0)."""
    return _WIND_KIND[wind]


def seat_wind(seat: int, oya: int) -> int:
    """The seat wind 0..3 (east = 0) of a seat when `oya` is the dealer."""
    return (seat - oya) % 4


def red_flags(tiles: Iterable[Tile]) -> np.ndarray:
    """Whether the red 5m / 5p / 5s is among the tiles (3,) bool."""
    out = np.zeros(len(FIVES), dtype=bool)
    for k, red in tiles:
        if red:
            out[FIVES.index(k)] = True
    return out


# the ids a tile may take, in order (copy 0 of a five is red)
_ID_ORDER = {(k, red): tuple(k * 4 + c for c in ((0,) if red else ((1, 2, 3) if k in FIVES else (1, 2, 3, 0))))
             for k in range(NUM_KINDS) for red in (False, True)}


class IdAllocator:
    """Distinct 136 ids for the tiles of one seat (a red five takes copy 0, as riichienv reads it)."""

    def __init__(self) -> None:
        self._used: set[int] = set()

    def take(self, tile: Tile) -> int:
        """Return a free id for `tile` and mark it used."""
        for tid in _ID_ORDER[tile]:
            if tid not in self._used:
                self._used.add(tid)
                return tid
        raise ValueError(f"no free id for tile {tile}")

    def copy(self) -> IdAllocator:
        """An allocator with the same ids taken."""
        out = IdAllocator()
        out._used = set(self._used)
        return out

    def ids(self, tiles: Iterable[Tile]) -> list[int]:
        """Ids for several tiles, in order."""
        return [self.take(t) for t in tiles]


def kind_red(pai: str) -> Tile:
    """(kind, red) of an mjai tile name ("?", a masked tile: (-1, False))."""
    return (-1, False) if pai == "?" else parse_pai(pai)


def kind_red_of_id(tile: int) -> Tile:
    """(kind, red) of a 136 id."""
    return tile // 4, tile in RED_IDS


def _slot_of(kind: int, red: bool) -> int:
    return 34 + FIVES.index(kind) if red else kind


def slot_of_id(tile: int) -> int:
    """The 37-slot index of a 136 id."""
    return _slot_of(tile // 4, tile in RED_IDS)


def slot_of_pai(pai: str) -> int:
    """The 37-slot index of an mjai tile name."""
    return _slot_of(*kind_red(pai))


def kind_name(k: int, red: bool = False) -> str:
    """The mjai name of a kind (red: the red five)."""
    if k >= 27:
        return "ESWNPFC"[k - 27]
    return f"{k % 9 + 1}{'mps'[k // 9]}" + ("r" if red else "")


def counts_of_ids(ids: Iterable[int]) -> np.ndarray:
    """(34,) int64 copies per kind of 136 ids."""
    return np.bincount(np.asarray(list(ids), np.int64) // 4, minlength=NUM_KINDS)


def red_flags_of_ids(ids: Iterable[int]) -> list[bool]:
    """Whether the red 5m / 5p / 5s is among the 136 ids."""
    ids = list(ids)
    return [r in ids for r in RED_IDS]
