# SPDX-License-Identifier: MIT
"""Tile notation for simulation inputs, and assignment of physical tile ids (0-135).

Accepted notations (mixable in a list):

* MJAI names: ``"1m" .. "9s"``, ``"E" "S" "W" "N" "P" "F" "C"`` (haku, hatsu, chun), red fives ``"5mr" "5pr" "5sr"``;
* compact strings: ``"123m406p11z"`` (digits then a suit letter; ``0`` is a red five; ``z`` 1-7 = E S W N P F C).

A tile *kind* is 0-33 (1m..9m, 1p..9p, 1s..9s, E S W N P F C). Physical ids are ``4 * kind + copy``; the red fives are
copy 0 of the fives (ids 16, 52, 88), as in riichienv's red-five game modes.
"""
from __future__ import annotations

import re
from typing import Iterable, List, Sequence, Union

HONORS = "ESWNPFC"
SUITS = "mps"
RED_IDS = {16: "5mr", 52: "5pr", 88: "5sr"}
TileSpec = Union[str, Sequence[str]]


def tile_name(kind: int, red: bool = False) -> str:
    if kind >= 27:
        return HONORS[kind - 27]
    n, s = kind % 9 + 1, SUITS[kind // 9]
    return f"{n}{s}r" if red else f"{n}{s}"


def id_name(t: int) -> str:
    """MJAI name of physical tile id `t`."""
    return RED_IDS.get(t) or tile_name(t // 4)


def _parse_one(name: str) -> tuple:
    """MJAI name -> (kind, red)."""
    if len(name) == 1 and name in HONORS:
        return 27 + HONORS.index(name), False
    m = re.fullmatch(r"([1-9])([mps])(r?)", name)
    if not m:
        raise ValueError(f"unknown tile {name!r}")
    n, s, r = int(m.group(1)), m.group(2), bool(m.group(3))
    if r and n != 5:
        raise ValueError(f"only fives can be red: {name!r}")
    return SUITS.index(s) * 9 + n - 1, r


def parse_tiles(spec: TileSpec) -> List[tuple]:
    """Tiles as ``[(kind, red), ...]`` from a list of names, one name, or a compact string (see module docstring)."""
    if isinstance(spec, str):
        s = spec.replace(" ", "")
        if re.fullmatch(r"(\d+[mpsz])+", s):
            out = []
            for digits, suit in re.findall(r"(\d+)([mpsz])", s):
                for ch in digits:
                    d = int(ch)
                    if suit == "z":
                        if not 1 <= d <= 7:
                            raise ValueError(f"honor digit must be 1-7, got {d}z")
                        out.append((26 + d, False))
                    else:
                        out.append((SUITS.index(suit) * 9 + (4 if d == 0 else d - 1), d == 0))
            return out
        return [_parse_one(s)]
    return [t for x in spec for t in parse_tiles(x)]


def parse_tile(spec: TileSpec) -> tuple:
    tiles = parse_tiles(spec)
    if len(tiles) != 1:
        raise ValueError(f"expected one tile, got {spec!r}")
    return tiles[0]


class TileAllocator:
    """Hands out physical ids for (kind, red) requests: a red five gets its red copy, a plain tile the next free plain
    copy. Raises when a request exceeds what the 136-tile set holds."""

    def __init__(self, red_fives: bool = True):
        self.red_fives = red_fives
        self.used = set()

    def take(self, kind: int, red: bool) -> int:
        reds = {4 * k for k in (4, 13, 22)} if self.red_fives else set()
        if red:
            if not self.red_fives:
                raise ValueError("this game mode has no red fives")
            t = 4 * kind
            if t in self.used:
                raise ValueError(f"only one {tile_name(kind, True)} exists")
            self.used.add(t)
            return t
        for t in range(4 * kind, 4 * kind + 4):
            if t not in reds and t not in self.used:
                self.used.add(t)
                return t
        n = 3 if 4 * kind in reds else 4
        raise ValueError(f"more than {n} plain {tile_name(kind)} requested")

    def take_all(self, tiles: Iterable[tuple]) -> List[int]:
        return [self.take(k, r) for k, r in tiles]

    def remaining(self) -> List[int]:
        return [t for t in range(136) if t not in self.used]
