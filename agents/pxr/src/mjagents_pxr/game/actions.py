"""The 121-index action space and its conversion from and to riichienv actions: 0..36 discard, 37..73 riichi, 74..107
kan of a kind, 108 tsumo, 109 kyushu, 110 pass, 111 ron, 112 daiminkan, 113..118 chi (113 + 2 * called-tile position
+ red used), 119..120 pon (119 + red used)."""
from __future__ import annotations

import base64
import json

import riichienv as rv

from mjagents_pxr.game.rules import ANKAN, CHI, DAIMINKAN, DISCARD, KAKAN, KYUSHU, PASS, PON, RIICHI, RON, TSUMO
from mjagents_pxr.game.tiles import slot_of_id

N_SLOTS, N_KINDS = 37, 34
DISCARD0, RIICHI0, KAN0 = 0, 37, 74
TSUMO_I, KYUSHU_I, PASS_I, RON_I, DAIMINKAN_I = 108, 109, 110, 111, 112
CHI0, PON0 = 113, 119
N_ACTIONS = 121


def _red_used(a: rv.Action) -> int:
    return int(any(slot_of_id(x) >= N_KINDS for x in a.consume_tiles))


def index_of(a: rv.Action, riichi_discard: int | None = None) -> int:
    """The action index of an env action; a riichi declaration needs the slot of the discard after it."""
    t = int(a.action_type)
    if t == DISCARD:
        return DISCARD0 + slot_of_id(a.tile)
    if t == RIICHI:
        if riichi_discard is None:
            raise ValueError("a riichi declaration needs the slot of its discard")
        return RIICHI0 + riichi_discard
    if t in (ANKAN, KAKAN):
        return KAN0 + a.tile // 4
    if t == CHI:
        position = sum(x // 4 < a.tile // 4 for x in a.consume_tiles)
        return CHI0 + 2 * position + _red_used(a)
    if t == PON:
        return PON0 + _red_used(a)
    single = {TSUMO: TSUMO_I, KYUSHU: KYUSHU_I, PASS: PASS_I, RON: RON_I, DAIMINKAN: DAIMINKAN_I}
    if t in single:
        return single[t]
    raise ValueError(f"unknown action type {a.action_type}")


def riichi_discards_obs(obs: rv.Observation) -> list[int]:
    """The legal discard slots that leave the seat's 13 tiles tenpai (yamawake.is_tenpai)."""
    from yamawake import is_tenpai
    d = json.loads(base64.b64decode(obs.serialize_to_base64()))
    d["events"], d["_legal_actions"] = [], []
    s = int(d["player_id"])
    hand = list(d["hands"][s])
    tiles = list(dict.fromkeys(int(a.tile) for a in obs.legal_actions() if int(a.action_type) == DISCARD))
    if not tiles:
        return []
    obs13 = []
    for t in tiles:
        d["hands"][s] = [x for x in hand if x != t]
        obs13.append(base64.b64encode(json.dumps(d).encode()).decode())
    return sorted({slot_of_id(t) for t, ok in zip(tiles, is_tenpai(obs13)) if ok})


def env_actions(obs: rv.Observation, i: int) -> tuple[rv.Action, int | None]:
    """The env action of index i and, for a riichi, the discard slot to play at the next observation (else None)."""
    acts = obs.legal_actions()
    if RIICHI0 <= i < KAN0:
        return next(a for a in acts if int(a.action_type) == RIICHI), i - RIICHI0
    if DISCARD0 <= i < RIICHI0:
        return discard_of(acts, i - DISCARD0, obs.drawn_tile), None
    for a in acts:
        if int(a.action_type) != RIICHI and index_of(a) == i:
            return a, None
    raise ValueError(f"action {i} is not legal here")


def discard_of(acts: list[rv.Action], slot: int, drawn: int | None) -> rv.Action:
    """The legal discard of a slot, preferring the drawn copy."""
    picks = [a for a in acts if int(a.action_type) == DISCARD and slot_of_id(a.tile) == slot]
    if not picks:
        raise ValueError(f"no legal discard of slot {slot}")
    return next((a for a in picks if a.tile == drawn), picks[0])
