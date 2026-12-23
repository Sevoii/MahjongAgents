"""A decision's computed inputs from the seat's events and riichienv Observation (prepare, then finish in batches)."""
from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from mjagents_pxr.features.analytic import analytic_features_batch
from mjagents_pxr.features.hand_value import hand_value_rows_batch
from mjagents_pxr.game.actions import CHI0, DAIMINKAN_I, PASS_I, PON0
from mjagents_pxr.game.calls import C_CHI, C_DAIMINKAN, C_DISCARD, C_PASS, C_PON, C_RIICHI, Candidate, call_candidates
from mjagents_pxr.game.melds import MELD_NAMES, OPEN_CALLS
from mjagents_pxr.game.seat_view import SeatView
from mjagents_pxr.game.tiles import DRAGONS, FIVES, SLOT_KINDS, dora_kind, parse_pai, slot_of_id, slot_of_pai, wind_index

if TYPE_CHECKING:
    import riichienv as rv

LIVE_WALL = 70                              # draws in a kyoku
DP_T = 17                                   # DP curve entries kept (own draws)
DP_EXP_SCALE = 10_000.0                     # DP points are divided by this
DP_HAND = ("tenpai", "win", "exp", "best_exp")   # dp_hand's columns
SLOT_KIND = np.array(SLOT_KINDS)
REACT_ACTIONS = (PASS_I, DAIMINKAN_I, *range(CHI0, CHI0 + 6), PON0, PON0 + 1)   # the reaction rows' actions
GLOBAL_FIELDS = ("bakaze", "kyoku", "honba", "sticks", "seat_wind", "dealer_rel", "drawable", "junme",
                 "score_self", "score_shimocha", "score_toimen", "score_kamicha",
                 "riichi_shimocha", "riichi_toimen", "riichi_kamicha", "same_turn_furiten",
                 "south", "west", "all_last", "reaction", "target_shimocha", "target_toimen", "target_kamicha",
                 "target_kakan")

# name: (shape, dtype, meaning)
SCHEMA = {
    # own hand and the tiles (37 slots)
    "hand": ((37,), "i1", "concealed copies (black copies per kind, the red fives on their slots)"),
    "melds": ((5, 37), "i1", "own meld tiles per type (chi, pon, daiminkan, ankan, kakan)"),
    "drawn": ((37,), "i1", "the tile just drawn (own turn after a draw)"),
    "river": ((37,), "i1", "own discards per slot"),
    "unseen": ((37,), "i1", "copies the seat has not seen (black / red)"),
    "dora": ((37,), "i1", "dora value of a copy of the slot (indicators shown; a red five + 1)"),
    "yakuhai": ((34,), "i1", "han of a triplet of the kind (dragons 1, round wind + 1, seat wind + 1)"),
    "target": ((37,), "i1", "a reaction's target tile (the discard, or the kan's tile)"),
    "glob": ((len(GLOBAL_FIELDS),), "f4", "GLOBAL_FIELDS: the situation (scores in points) and the context"),
    "legal": ((121,), "?", "the legal actions (game.actions)"),
    # analytic (features.analytic)
    "slot_discard": ((37,), "i1", "a legal discard without riichi (own turn)"),
    "slot_riichi": ((37,), "i1", "a legal riichi-declaring discard (own turn)"),
    "shanten_after": ((37,), "i1", "shanten after discarding the slot (99 off the hand)"),
    "eff_after": ((37, 34), "i1", "effective kinds after the discard"),
    "improve_after": ((37, 34), "i1", "improving kinds after the discard"),
    "waits_after": ((37, 34), "i1", "the waits when tenpai after the discard"),
    "waits_yaku": ((37, 34), "i1", "the waits a ron completes with a yaku"),
    "furiten_after": ((37,), "i1", "tenpai after the discard with a wait in the own river"),
    "ukeire_vis": ((37,), "f4", "unseen copies of the effective kinds after the discard"),
    "hv_slot": ((37, 6), "f4", "hand-value summary after the discard (dora, yakuhai pairs / sets, tanyao, "
                               "terminals and honors, one-suit share)"),
    "shanten_now": ((), "i1", "shanten of the concealed hand (14 or 13 tiles)"),
    "eff_now": ((34,), "i1", "effective kinds of the 13 tiles (reaction: the waits when shanten_now is 0)"),
    "react": ((len(REACT_ACTIONS), 5), "f4", "per REACT_ACTIONS row: shanten, unseen ukeire, wall ukeire, a sure "
                                            "yaku after the call and its best discard (pass: now), and 1 if legal"),
    "react_hv": ((len(REACT_ACTIONS), 6), "f4", "the hand-value summary after the call and its best discard"),
}
FIELDS = [(k, shape, np.dtype(dt)) for k, (shape, dt, _) in SCHEMA.items()]


@dataclass
class Prepared:
    """A decision's inputs before finish."""
    seat: int
    f: dict                     # SCHEMA fields filled so far
    sv: SeatView
    winds: tuple[int, int]      # (seat wind, round wind) kinds
    since_own: np.ndarray       # (34,) kinds others discarded since the seat's last discard
    cands: np.ndarray           # (n, 4) int16 analytic candidates (game.calls.Candidate.encode)
    react_rows: list[int]       # per candidate: its REACT_ACTIONS row (-1 none)
    dp: dict | None = None      # the DP arguments (prepare(dp=True))


def events_of(lines: list) -> list[dict]:
    """The events as dicts (JSON lines parsed)."""
    return [json.loads(e) if isinstance(e, str) else e for e in lines]


def reaction_target(evs: list[dict]) -> tuple[dict, str]:
    """The event a reaction answers (the last discard, kakan or ankan) and its tile."""
    e = next(e for e in reversed(evs) if e["type"] in ("dahai", "kakan", "ankan"))
    return e, e["pai"] if "pai" in e else e["consumed"][0]


def _slot37(ids: Iterable[int]) -> np.ndarray:
    out = np.zeros(37, np.int8)
    for t in ids:
        out[slot_of_id(t)] += 1
    return out


def _react_row(c: Candidate) -> int:
    if c.code == C_PASS:
        return REACT_ACTIONS.index(PASS_I)
    if c.code == C_DAIMINKAN:
        return REACT_ACTIONS.index(DAIMINKAN_I)
    red = int(any(u >= 34 for u in c.used))
    if c.code == C_PON:
        return REACT_ACTIONS.index(PON0 + red)
    if c.code == C_CHI:
        called = SLOT_KIND[c.tile]
        pos = int(sum(SLOT_KIND[u] < called for u in c.used))
        return REACT_ACTIONS.index(CHI0 + 2 * pos + red)
    return -1


class SeatTracker:
    """A seat's own river and melds and whether anyone has called, from the mjai events of its kyoku."""

    def __init__(self, seat: int) -> None:
        self.seat = seat
        self.melds: list = []                       # (type name, [(kind, red), ...]) with every tile
        self.river: list[int] = []
        self.opened = self.any_call = False

    def feed(self, e: dict) -> None:
        """Absorb one mjai event."""
        t, own = e["type"], e.get("actor") == self.seat
        if t == "start_kyoku":
            self.__init__(self.seat)
        elif t == "dahai" and own:
            self.river.append(parse_pai(e["pai"])[0])
        elif t in MELD_NAMES:
            self.any_call = True
            if not own:
                return
            if t == "kakan":
                k, r = parse_pai(e["pai"])
                j = next(j for j, (tt, tl) in enumerate(self.melds) if tt == "pon" and tl[0][0] == k)
                self.melds[j] = ("kakan", self.melds[j][1] + [(k, r)])
            else:
                tiles = [parse_pai(x) for x in e["consumed"]] + ([parse_pai(e["pai"])] if t != "ankan" else [])
                self.melds.append((t, tiles))
            self.opened |= t in OPEN_CALLS


def _dp_args(seat: int, evs: list[dict], obs: rv.Observation, sv: SeatView, reaction: bool, dora34: np.ndarray,
             winds: tuple, drawable: int, tr: SeatTracker | None = None) -> dict:
    """The DP arguments of the seat's hand (a reaction: its 13 tiles); tr: a SeatTracker already fed with evs."""
    if tr is None:
        tr = SeatTracker(seat)
        for e in evs:
            tr.feed(e)
    prev = reaction_target(evs)[0]["actor"] if reaction else seat
    pool = drawable - (seat - prev) % 4
    menzen = not tr.opened
    return dict(hand=sv.hand, reds=sv.reds, unseen=sv.unseen, unseen_reds=[not x for x in sv.red_seen],
                draws_left=max(pool // 4, 0), own_turn=not reaction,
                haitei=pool >= 0 and pool % 4 == 0,
                double_riichi=not reaction and len(tr.river) == 0 and not tr.any_call,
                riichi_when_tenpai=menzen and obs.scores[seat] >= 1000 and drawable >= 4, is_menzen=menzen,
                seat_wind=winds[0], round_wind=winds[1], dora_indicators=[t // 4 for t in obs.dora_indicators],
                meld_dora_han=int(sum(int(dora34[k]) + int(r) for _, tl in tr.melds for k, r in tl)),
                melds=[(MELD_NAMES.index(t), tl) for t, tl in tr.melds])


def prepare(seat: int, lines: list, obs: rv.Observation, legal: np.ndarray, dp: bool = False,
            track: SeatTracker | None = None, known: dict | None = None) -> Prepared:
    """A decision's CPU inputs; track and known (start, reach, draws, since_own) skip rescanning the lines."""
    evs = events_of(lines)
    start = known["start"] if known else next(e for e in reversed(evs) if e["type"] == "start_kyoku")
    reaction = bool(legal[PASS_I])
    f = {k: np.zeros(shape, dt) for k, shape, dt in FIELDS}
    sv = SeatView.from_obs(obs)
    black = sv.hand.copy()
    for i, k in enumerate(FIVES):
        black[k] -= int(sv.reds[i])
    f["hand"][:34], f["hand"][34:] = black, sv.reds
    for m in obs.melds[seat]:
        f["melds"][int(m.meld_type)] += _slot37(m.tiles)
    if not reaction and obs.drawn_tile is not None:
        f["drawn"][slot_of_id(obs.drawn_tile)] = 1
    f["river"] = _slot37(obs.discards[seat])
    unseen = sv.unseen.copy()
    for i, k in enumerate(FIVES):
        red_unseen = int(not sv.red_seen[i])
        f["unseen"][34 + i] = red_unseen
        unseen[k] = max(unseen[k] - red_unseen, 0)
    f["unseen"][:34] = unseen
    dora34 = np.zeros(34, np.int8)
    for ind in obs.dora_indicators:
        dora34[dora_kind(ind // 4)] += 1
    f["dora"] = dora34[SLOT_KIND] + np.array([0] * 34 + [1] * 3, np.int8)
    oya, bakaze = int(start["oya"]), wind_index(start["bakaze"])
    sw, rw = 27 + (seat - oya) % 4, 27 + bakaze
    f["yakuhai"][list(DRAGONS)] = 1
    f["yakuhai"][sw] += 1
    f["yakuhai"][rw] += 1

    rel = [(seat + j) % 4 for j in range(4)]
    if known:
        riichi = [s in known["reach"] for s in rel[1:]]
        since_own = np.asarray(known["since_own"], bool)
    else:
        riichi = [any(e["type"] == "reach" and e.get("actor") == s for e in evs) for s in rel[1:]]
        last_own = max((i for i, e in enumerate(evs) if e["type"] == "dahai" and e.get("actor") == seat), default=-1)
        since_own = np.zeros(34, bool)
        end = len(evs) - 1 if reaction else len(evs)          # excludes a reaction's target
        for e in evs[last_own + 1:end]:
            if e["type"] == "dahai" and e.get("actor") != seat:
                since_own[SLOT_KIND[slot_of_pai(e["pai"])]] = True
    target = [0, 0, 0, 0]
    if reaction:
        last, pai = reaction_target(evs)
        f["target"][slot_of_pai(pai)] = 1
        target[(last["actor"] - seat) % 4 - 1] = 1
        target[3] = int(last["type"] in ("kakan", "ankan"))         # a kan tile to rob
    scores = list(obs.scores)
    kyoku = int(start["kyoku"])
    g = {"bakaze": bakaze, "kyoku": kyoku, "honba": int(start["honba"]), "sticks": int(obs.riichi_sticks),
         "seat_wind": sw - 27, "dealer_rel": (oya - seat) % 4,
         "drawable": LIVE_WALL - (known["draws"] if known else sum(e["type"] == "tsumo" for e in evs)),
         "junme": len(obs.discards[seat]),
         "south": int(bakaze >= 1), "west": int(bakaze >= 2), "all_last": int(bakaze >= 1 and kyoku == 4),
         "reaction": int(reaction), "same_turn_furiten": 0.0}
    for j, name in enumerate(("self", "shimocha", "toimen", "kamicha")):
        g[f"score_{name}"] = scores[rel[j]]
    for j, name in enumerate(("shimocha", "toimen", "kamicha")):
        g[f"riichi_{name}"] = int(riichi[j])
        g[f"target_{name}"] = target[j]
    g["target_kakan"] = target[3]
    f["glob"] = np.array([g[k] for k in GLOBAL_FIELDS], np.float32)
    f["legal"] = np.asarray(legal, bool)

    if reaction:
        cl = call_candidates(obs)
    else:
        cl = [Candidate(C_DISCARD, t) for t in np.flatnonzero(legal[:37])]
        cl += [Candidate(C_RIICHI, t) for t in np.flatnonzero(legal[37:74])]
    cands = np.array([c.encode() for c in cl], np.int16).reshape(-1, 4)
    rows = [_react_row(c) for c in cl] if reaction else [-1] * len(cl)
    dpa = _dp_args(seat, evs, obs, sv, reaction, dora34, (sw, rw), g["drawable"], track) if dp else None
    return Prepared(seat, f, sv, (sw, rw), since_own, cands, rows, dpa)


def dp_cols(res: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """The DP columns rows (37, 56) and hand (4,) float32 of yamawake.run_sp's candidates (all 0 when complete)."""
    rows, hand = np.zeros((37, 1 + 3 * DP_T + 4), np.float32), np.zeros(len(DP_HAND), np.float32)
    best = 0.0
    for c in res:
        exp = np.asarray(c["exp"], np.float64)
        if exp.size:
            best = max(best, float(exp[0]))
        t = int(c["tile"])
        if t < 0:                                   # a reaction: the 13 tiles
            if exp.size:
                hand[:3] = (c["tenpai"][0], c["win"][0], exp[0] / DP_EXP_SCALE)
            continue
        slot = 34 + FIVES.index(t) if c["discard_is_red"] else t
        n = min(exp.size, DP_T)
        rows[slot, 0] = 1
        rows[slot, 1:1 + n] = c["tenpai"][:n]
        rows[slot, 1 + DP_T:1 + DP_T + n] = c["win"][:n]
        rows[slot, 1 + 2 * DP_T:1 + 2 * DP_T + n] = exp[:n] / DP_EXP_SCALE
        if c.get("riichi") is not None and len(c["riichi"]["exp"]) and len(c["dama"]["exp"]):
            rows[slot, 1 + 3 * DP_T:3 + 3 * DP_T] = (c["riichi"]["win"][0], c["riichi"]["exp"][0] / DP_EXP_SCALE)
            rows[slot, 3 + 3 * DP_T:5 + 3 * DP_T] = (c["dama"]["win"][0], c["dama"]["exp"][0] / DP_EXP_SCALE)
    hand[3] = best / DP_EXP_SCALE
    return rows, hand


def finish(pre: list[Prepared]) -> list[dict]:
    """One dict of SCHEMA's arrays per prepared decision (the analytic fields in one Rust call)."""
    args = []
    for p in pre:
        f, sv = p.f, p.sv
        reaction = bool(f["glob"][GLOBAL_FIELDS.index("reaction")])
        drawn = -1 if reaction or not f["drawn"].any() else int(SLOT_KIND[np.flatnonzero(f["drawn"])[0]])
        river = {int(SLOT_KIND[s]) for s in np.flatnonzero(f["river"])}
        args.append((sv.hand, sv.reds, sv.sets, sv.unseen, np.asarray(sv.unseen, np.float64), river, drawn, sv.melds,
                     p.winds[0], p.winds[1], not reaction, p.cands))
    flats = analytic_features_batch(args)
    hvs = hand_value_rows_batch([
        (a[0], np.array(a[1], np.int8), a[7], p.winds, p.f["dora"][:34].astype(np.float64), int(not a[10]), p.cands,
         fl["cand_best_discard"]) for a, p, fl in zip(args, pre, flats)])
    out = []
    for p, fl, hv in zip(pre, flats, hvs):
        f = p.f
        for k in ("slot_discard", "slot_riichi", "shanten_after", "furiten_after", "ukeire_vis", "eff_now"):
            f[k] = fl[k]
        for k in ("eff_after", "improve_after", "waits_after", "waits_yaku"):
            f[k] = fl[k].reshape(37, 34)
        f["shanten_now"] = fl["shanten_now"][0]
        f["hv_slot"] = hv["hv_slot"]
        for i, r in enumerate(p.react_rows):
            if r >= 0:
                f["react"][r] = (fl["cand_shanten"][i], fl["cand_ukeire_vis"][i], fl["cand_ukeire_wall"][i],
                                 fl["cand_has_yaku"][i], 1.0)
                f["react_hv"][r] = hv["hv_cand"][i]
        if f["glob"][GLOBAL_FIELDS.index("reaction")] and f["shanten_now"] == 0:
            f["glob"][GLOBAL_FIELDS.index("same_turn_furiten")] = float((p.since_own & (fl["eff_now"] > 0)).any())
        out.append({k: np.asarray(f[k]).astype(dt, copy=False) for k, _, dt in FIELDS})
    return out
