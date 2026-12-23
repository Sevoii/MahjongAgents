"""A kyoku's public events (discards, calls, riichi, new dora indicators) as rows of 9 integers.

    ctx, ev = kyoku_arrays(events)      # ctx (10,), ev (E, 9): type, actor, kind, red, tsumogiri, target, 3 consumed
"""
from __future__ import annotations

import numpy as np

from mjagents_pxr.game.tiles import kind_red

TYPES = {"dahai": 1, "chi": 2, "pon": 3, "daiminkan": 4, "ankan": 5, "kakan": 6, "reach": 7, "dora": 8}
WIND = {"E": 0, "S": 1, "W": 2, "N": 3}


def start_ctx(start: dict) -> list[int]:
    """The kyoku's context: round wind, kyoku, honba, sticks, dealer, 4 scores, dora indicator."""
    return [WIND[start["bakaze"]], start["kyoku"], start["honba"], start["kyotaku"], start["oya"], *start["scores"],
            kind_red(start["dora_marker"])[0]]


def event_row(e: dict) -> list[int]:
    """The 9 integers of a public event (-1 for none or padding)."""
    t = e["type"]
    k, red = kind_red(e["pai"]) if "pai" in e else (kind_red(e["dora_marker"]) if t == "dora" else (-1, False))
    cons = [kind_red(p)[0] for p in e.get("consumed", [])][:3]
    return [TYPES[t], e.get("actor", -1), k, int(red), int(bool(e.get("tsumogiri", False))), e.get("target", -1),
            *cons, *[-1] * (3 - len(cons))]


def kyoku_arrays(events: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """(ctx (10,) int32, the public events (E, 9) int16) of one kyoku's events (start_kyoku first)."""
    ev = [event_row(e) for e in events[1:] if e["type"] in TYPES]
    return np.array(start_ctx(events[0]), np.int32), np.array(ev, np.int16).reshape(-1, 9)
