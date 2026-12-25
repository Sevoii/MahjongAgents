# SPDX-License-Identifier: MIT
"""Bridge for agents that speak mjai, one seat at a time, onto the batched raw ``poll()`` protocol.

The engine streams of ``VecEnv.poll()`` are converted back to mjai events (python dicts, the de-facto protocol of
most mahjong AIs) per controlled (game, seat); a subclass keeps whatever state it needs per stream and answers the decision
rows with Mortal-46 ids.  ``mjai_to_action`` maps an mjai move (the answer format of mjai bots) to a Mortal-46
id inside the engine mask.

Protocol (``mjagents.protocol``): ``act(poll) -> int16[n_decisions]`` (-1 on rows of other agents), settable
``controlled`` (bool[n_games, 4]).  Subclasses implement

* ``new_stream(key, seat)``       -> per-stream state (called on ``new_game`` of a controlled stream);
* ``on_events(key, st, events)``  -> feed the new mjai events of that stream (may be empty);
* ``decide(reqs)``                -> list of Mortal-46 ids, one per ``Request`` (only non-forced rows).

Every answer is checked against the engine mask; an illegal answer is replaced by a fallback (win > pass > lowest
legal bit) and counted in ``stats["fallback"]`` (``strict=True`` raises instead).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

TILES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + list("ESWNPFC") + ["5mr", "5pr", "5sr"]
TILE_ID = {t: i for i, t in enumerate(TILES)}
BAKAZE = ["E", "S", "W", "N"]
NONE = 255
(T_START_GAME, T_START_KYOKU, T_TSUMO, T_DAHAI, T_CHI, T_PON, T_DAIMINKAN, T_KAKAN, T_ANKAN, T_DORA, T_REACH,
 T_REACH_ACC, T_HORA, T_RYUKYOKU, T_END_KYOKU, T_END_GAME) = range(16)


def tname(x: int) -> str:
    """Tile id (0-33 normal, 34-36 red 5m/5p/5s, 255 hidden) -> mjai name ('?' when hidden)."""
    return TILES[x] if x < len(TILES) else "?"


def kind(x: int) -> int:
    """Tile id -> type 0-33 (red fives -> their five)."""
    return (4, 13, 22)[x - 34] if 34 <= x <= 36 else x


def name_kind(t: str) -> int:
    return kind(TILE_ID[t])


@dataclass
class Request:
    row: int          # index in the poll's decision arrays
    key: tuple        # (game, seat)
    seat: int
    mask: int         # engine mask (Mortal-46 bits, or kannable types 0-33 on kan-select rows)
    kan_select: bool
    state: object     # the subclass' stream state


class ScoreTracker:
    """Scores through a round, so mjai events can carry ``scores`` like a real mjai server's."""

    def __init__(self):
        self.scores = [25000] * 4

    def start(self, scores):
        self.scores = list(scores)

    def reach(self, actor):
        self.scores[actor] -= 1000

    def apply(self, deltas):
        self.scores = [a + b for a, b in zip(self.scores, deltas)]


def poll_events(batch, k: int, cache: dict, scores: Optional[ScoreTracker] = None) -> List[dict]:
    """The new rows of perspective stream `k` of a poll as mjai event dicts.  `cache` holds the poll's arrays as python
    lists (fill it once per poll with ``poll_lists``).  With a `scores` tracker, ``reach_accepted`` / ``hora`` /
    ``ryukyoku`` carry ``scores`` (after the event) and ``deltas`` like a mjai server's."""
    c = cache
    r0, r1 = c["evo"][k], c["evo"][k + 1]
    out = []
    ki, oi = c["kyo"][k], c["oco"][k]
    et, ea, eg, ep, ef, ec = c["et"], c["ea"], c["eg"], c["ep"], c["ef"], c["ec"]
    for r in range(r0, r1):
        t = et[r]
        if t == T_TSUMO:
            e = {"type": "tsumo", "actor": ea[r], "pai": tname(ep[r])}
        elif t == T_DAHAI:
            e = {"type": "dahai", "actor": ea[r], "pai": tname(ep[r]), "tsumogiri": bool(ef[r] & 1)}
        elif t == T_START_KYOKU:
            e = {"type": "start_kyoku", "bakaze": BAKAZE[c["kb"][ki]], "dora_marker": tname(c["kd"][ki]),
                 "kyoku": c["kk"][ki], "honba": c["kh"][ki], "kyotaku": c["kt"][ki], "oya": c["ko"][ki],
                 "scores": list(c["ks"][ki]), "tehais": [[tname(x) for x in h] for h in c["kth"][ki]]}
            if scores is not None:
                scores.start(e["scores"])
            ki += 1
        elif t in (T_CHI, T_PON, T_DAIMINKAN):
            e = {"type": ("chi", "pon", "daiminkan")[t - T_CHI], "actor": ea[r], "target": eg[r],
                 "pai": tname(ep[r]), "consumed": [tname(x) for x in ec[r] if x != NONE]}
        elif t == T_KAKAN:
            e = {"type": "kakan", "actor": ea[r], "pai": tname(ep[r]),
                 "consumed": [tname(x) for x in ec[r] if x != NONE]}
        elif t == T_ANKAN:
            e = {"type": "ankan", "actor": ea[r], "consumed": [tname(x) for x in ec[r] if x != NONE]}
        elif t == T_DORA:
            e = {"type": "dora", "dora_marker": tname(ep[r])}
        elif t == T_REACH:
            e = {"type": "reach", "actor": ea[r]}
        elif t == T_REACH_ACC:
            e = {"type": "reach_accepted", "actor": ea[r]}
            if scores is not None:
                scores.reach(ea[r])
                e["deltas"] = [-1000 if i == ea[r] else 0 for i in range(4)]
                e["scores"] = list(scores.scores)
        elif t == T_HORA:
            e = {"type": "hora", "actor": ea[r], "target": eg[r], "deltas": list(c["ocd"][oi]),
                 "ura_markers": [tname(x) for x in c["ocu"][oi] if x != NONE]}
            oi += 1
            if scores is not None:
                scores.apply(e["deltas"])
                e["scores"] = list(scores.scores)
        elif t == T_RYUKYOKU:
            e = {"type": "ryukyoku", "deltas": list(c["ocd"][oi])}
            oi += 1
            if scores is not None:
                scores.apply(e["deltas"])
                e["scores"] = list(scores.scores)
        elif t == T_START_GAME:
            e = {"type": "start_game", "names": ["p0", "p1", "p2", "p3"]}
        elif t == T_END_KYOKU:
            e = {"type": "end_kyoku"}
        elif t == T_END_GAME:
            e = {"type": "end_game"}
        else:
            raise ValueError(f"unknown event type {t}")
        out.append(e)
    return out


def poll_lists(batch) -> dict:
    """One python-list conversion of a poll's event arrays (shared by all streams of that poll)."""
    return {
        "evo": batch["ev_offsets"].tolist(), "kyo": batch["ky_offsets"].tolist(), "oco": batch["oc_offsets"].tolist(),
        "et": batch["ev_type"].tolist(), "ea": batch["ev_actor"].tolist(), "eg": batch["ev_target"].tolist(),
        "ep": batch["ev_pai"].tolist(), "ef": batch["ev_flags"].tolist(), "ec": batch["ev_consumed"].tolist(),
        "kb": batch["ky_bakaze"].tolist(), "kk": batch["ky_kyoku"].tolist(), "kh": batch["ky_honba"].tolist(),
        "kt": batch["ky_kyotaku"].tolist(), "ko": batch["ky_oya"].tolist(), "kd": batch["ky_dora_marker"].tolist(),
        "ks": batch["ky_scores"].tolist(), "kth": batch["ky_tehais"].tolist(),
        "ocd": batch["oc_deltas"].tolist(), "ocu": batch["oc_ura_markers"].tolist(),
    }


def bits(m: int) -> List[int]:
    return [i for i in range(64) if m >> i & 1]


def fallback(mask: int, kan_select: bool = False) -> int:
    if not kan_select:
        for pref in (43, 45):
            if mask >> pref & 1:
                return pref
    return (mask & -mask).bit_length() - 1


def fallback_entry(idx, tsumogiri) -> int:
    """Place in a row's legal list (its ``leg_idx`` / ``leg_tsumogiri`` values) to play without an answer: win, else pass,
    else the drawn tile, else the lowest Mortal-46 id."""
    idx, tsumogiri = list(idx), list(tsumogiri)
    for pref in (43, 45):
        if pref in idx:
            return idx.index(pref)
    for i, (a, t) in enumerate(zip(idx, tsumogiri)):
        if t and a < 37:
            return i
    return idx.index(min(idx))


def chi_index(called: str, consumed: List[str]) -> int:
    """Mortal-46 chi id from an mjai chi: 38 = the called tile is the lowest, 39 middle, 40 highest."""
    k = name_kind(called)
    lo = min(name_kind(t) for t in consumed)
    hi = max(name_kind(t) for t in consumed)
    return 38 if k < lo else (40 if k > hi else 39)


def discard_index(pai: str, mask: int) -> Optional[int]:
    """Mortal-46 discard id for mjai tile `pai`; if that exact copy (red / normal) is not offered but the other copy
    of the same five is, use it (the engine decides copies itself in some states)."""
    i = TILE_ID.get(pai)
    if i is None:
        return None
    if mask >> i & 1:
        return i
    alt = {4: 34, 13: 35, 22: 36, 34: 4, 35: 13, 36: 22}.get(i)
    if alt is not None and mask >> alt & 1:
        return alt
    return None


def mjai_to_action(move: dict, mask: int) -> Optional[int]:
    """Mortal-46 id for an mjai move (own turn or response), or None if it does not fit the mask.  Kans map to 42; the
    caller remembers the kan tile for the kan-select row that follows."""
    t = move.get("type")
    if t == "dahai":
        return discard_index(move["pai"], mask)
    a = {"reach": 37, "pon": 41, "daiminkan": 42, "ankan": 42, "kakan": 42, "hora": 43, "ryukyoku": 44,
         "none": 45}.get(t)
    if t == "chi":
        a = chi_index(move["pai"], move["consumed"])
    if a is None or not mask >> a & 1:
        return None
    return a


def kan_kind(move: dict) -> Optional[int]:
    t = move.get("type")
    if t in ("ankan",):
        return name_kind(move["consumed"][0])
    if t in ("kakan", "daiminkan"):
        return name_kind(move["pai"])
    return None


class StreamAgent:
    """Base class: event feeding per controlled (game, seat), forced-move shortcut, mask checks, stats."""

    name = "external"
    track_scores = True

    def __init__(self, controlled=None, skip_forced: bool = True, strict: bool = False):
        self.controlled = controlled
        self.skip_forced = skip_forced
        self.strict = strict
        self._streams: Dict[tuple, object] = {}
        self._scores: Dict[tuple, ScoreTracker] = {}
        self.stats = {"decisions": 0, "forced": 0, "asked": 0, "fallback": 0, "fallback_examples": [],
                      "events": 0, "new_games": 0, "t_decide": 0.0, "t_events": 0.0}

    # -- subclass hooks
    def new_stream(self, key, seat):
        return None

    def on_events(self, key, st, events):  # pragma: no cover - overridden
        pass

    def decide(self, reqs: List[Request]) -> List[Optional[int]]:  # pragma: no cover - overridden
        raise NotImplementedError

    def close(self):
        pass

    def reset(self):
        """Drop every stream (the next poll may come from a different VecEnv)."""
        self._streams.clear()
        self._scores.clear()

    # -- protocol
    def act(self, poll) -> np.ndarray:
        n_games = len(poll["new_game"])
        ctrl = self.controlled(poll) if callable(self.controlled) else self.controlled
        ctrl = np.ones((n_games, 4), bool) if ctrl is None else np.asarray(ctrl, bool)
        newg = poll["new_game"].tolist()
        t0 = time.perf_counter()
        cache = poll_lists(poll)
        for g, s in zip(*np.nonzero(ctrl)):
            g, s = int(g), int(s)
            key = (g, s)
            if newg[g] or key not in self._streams:
                if newg[g]:
                    self.stats["new_games"] += 1
                self._streams[key] = self.new_stream(key, s)
                self._scores[key] = ScoreTracker()
            evs = poll_events(poll, g * 4 + s, cache, self._scores[key] if self.track_scores else None)
            self.stats["events"] += len(evs)
            self.on_events(key, self._streams[key], evs)
        self.stats["t_events"] += time.perf_counter() - t0

        n = int(poll["n_decisions"])
        out = np.full(n, -1, np.int16)
        if n == 0:
            return out
        gi, se = poll["game_idx"].tolist(), poll["seat"].tolist()
        masks, ksel = poll["mask"].tolist(), poll["kan_select"].tolist()
        reqs = []
        for i in range(n):
            g, s = gi[i], se[i]
            if not ctrl[g, s]:
                continue
            self.stats["decisions"] += 1
            m = masks[i]
            if self.skip_forced and m & (m - 1) == 0 and not self.must_ask(self._streams[(g, s)]):
                out[i] = m.bit_length() - 1
                self.stats["forced"] += 1
                self.on_forced((g, s), self._streams[(g, s)], out[i], bool(ksel[i]))
                continue
            reqs.append(Request(i, (g, s), s, m, bool(ksel[i]), self._streams[(g, s)]))
        if reqs:
            t0 = time.perf_counter()
            ans = self.decide(reqs)
            self.stats["t_decide"] += time.perf_counter() - t0
            self.stats["asked"] += len(reqs)
            for rq, a in zip(reqs, ans):
                if a is None or a < 0 or not rq.mask >> int(a) & 1:
                    self.stats["fallback"] += 1
                    ex = self.stats["fallback_examples"]
                    if len(ex) < 20:
                        ex.append({"key": rq.key, "answer": a, "legal": bits(rq.mask), "kan_select": rq.kan_select,
                                   "detail": getattr(rq.state, "last_detail", None)})
                    if self.strict:
                        raise RuntimeError(f"{self.name}: answer {a} outside mask {bits(rq.mask)} at {rq.key}")
                    a = fallback(rq.mask, rq.kan_select)
                out[rq.row] = a
        return out

    def must_ask(self, st) -> bool:
        """True if this stream's next decision must reach ``decide`` even when it is forced (single legal answer)."""
        return False

    def on_forced(self, key, st, action, kan_select):
        """A forced row was answered without asking (subclasses may need to know, e.g. to drop a cached plan)."""

    __call__ = act
