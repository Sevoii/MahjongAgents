"""Meld types: mjai names, the codes shared by riichienv and pxr_rs, and riichienv melds as (code, [(kind, red)])."""
from __future__ import annotations

from collections.abc import Iterable

from mjagents_pxr.game.tiles import kind_red_of_id

MELD_NAMES = ("chi", "pon", "daiminkan", "ankan", "kakan")          # code = index (riichienv MeldType)
MELD_CODE = {name: i for i, name in enumerate(MELD_NAMES)}
MELD_CHI, MELD_PON, MELD_ANKAN = MELD_CODE["chi"], MELD_CODE["pon"], MELD_CODE["ankan"]   # not action types
OPEN_CALLS = ("chi", "pon", "daiminkan")


def dp_melds(melds: Iterable) -> list[tuple[int, list[tuple[int, bool]]]]:
    """riichienv melds as (code, [(kind, red), ...]) with every tile, the called one included."""
    return [(int(m.meld_type), [kind_red_of_id(int(t)) for t in m.tiles]) for m in melds]

