# SPDX-License-Identifier: GPL-3.0-or-later
"""Epsilon-Prism (v4.0 or v760) as a player in a batched riichienv ``VecEnv`` (``riichienv_ext``, raw ``poll()`` protocol).

    from mjagents_epsilon_prism.vecenv import EpsilonVecEnvAgent, play
    agent = EpsilonVecEnvAgent(device="cpu")             # Rust service in-process + PyTorch network
    actions = agent.act(env.poll())                      # Mortal-46 id per decision row (-1: seats it does not control)
    env.step(actions, exact=agent.exact)                 # ... and the exact engine action of Epsilon's move
    stats = play(n_games=64, seed=0)                     # Epsilon in every seat, games run to the end

Ported via EpsilonPrismPort so this package can drive a ``VecEnv`` on its own. It plays Epsilon's exact move instead of a Mortal-46 id (needs a riichienv_ext
whose poll has the ``leg_*`` legal lists).

With the Rust backend (the default) the whole poll -> decision path runs in Rust (``epsilon_rs.NativeAgent``, a port
of this module's Python path, which is kept for ``native=False`` and the Java backend): the poll's arrays go in as
bytes, the requests' view blocks come out merged, and only the network runs in Python.

How a poll becomes Epsilon decisions:

* The engine streams of a poll are converted back to the mjai events each seat sees (others' draws hidden as "?"), with
  scores and deltas on ``reach_accepted`` / ``hora`` / ``ryukyoku`` as an mjai server sends them.
* Events are buffered per (game, seat) and sent when the seat has to decide. The service stops at every decision
  window, so windows the engine answered itself are stepped through; the reply to the last one is used.
* **Epsilon's exact move is played.** Every decision row of a poll comes with the engine's legal actions (``leg_*``
  arrays: type, tile, consumed tiles, tsumogiri); the agent answers with the index of the entry that is exactly
  Epsilon's mjai move (which copy of a tile, tsumogiri or tedashi, which red five a call uses) and the env plays that
  action (``env.step(actions, exact=agent.exact)``). The Mortal-46 id returned by ``act`` is that entry's id, for match
  runners and other consumers; it alone would lose Epsilon's choice (the engine's own tie-break would decide tsumogiri
  over tedashi and red over plain variants). A kan is exact too, so there is no kan-select row for Epsilon.
* A row is answered without asking only when the engine has a single legal action.
* Epsilon's riichi is declare + discard in one move: after ``reach`` the discard row is always asked and answered with
  the stored discard (its exact tile and tsumogiri flag), without another forward pass.
* Every discard and executed call comes back in the next poll's events; the agent checks that it is exactly the move it
  sent (``stats["moves_checked"]`` / ``["move_mismatch"]``).
* A move without a matching engine action (should not happen) is replaced by win > pass > lowest legal bit and counted
  in ``stats["fallback"]`` (``strict=True`` raises instead).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from mjagents.stream import ScoreTracker, fallback_entry

TILES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + list("ESWNPFC") + ["5mr", "5pr", "5sr"]
TILE_ID = {t: i for i, t in enumerate(TILES)}
BAKAZE = ["E", "S", "W", "N"]
HIDDEN = 255
# VecEnv event row types
(T_START_GAME, T_START_KYOKU, T_TSUMO, T_DAHAI, T_CHI, T_PON, T_DAIMINKAN, T_KAKAN, T_ANKAN, T_DORA, T_REACH,
 T_REACH_ACC, T_HORA, T_RYUKYOKU, T_END_KYOKU, T_END_GAME) = range(16)
# Mortal-46 ids used here
A_RIICHI, A_PON, A_KAN, A_WIN, A_RYUKYOKU, A_PASS = 37, 41, 42, 43, 44, 45


def tname(x: int) -> str:
    """Tile id (0-33 normal, 34-36 red 5m/5p/5s, 255 hidden) -> mjai name ('?' when hidden)."""
    return TILES[x] if x < len(TILES) else "?"


def kind(x: int) -> int:
    """Tile id -> type 0-33 (red fives -> their five)."""
    return (4, 13, 22)[x - 34] if 34 <= x <= 36 else x


def name_kind(t: str) -> int:
    return kind(TILE_ID[t])


def poll_lists(poll) -> dict:
    """One python-list conversion of a poll's event arrays (shared by all streams of that poll)."""
    return {
        "evo": poll["ev_offsets"].tolist(), "kyo": poll["ky_offsets"].tolist(), "oco": poll["oc_offsets"].tolist(),
        "et": poll["ev_type"].tolist(), "ea": poll["ev_actor"].tolist(), "eg": poll["ev_target"].tolist(),
        "ep": poll["ev_pai"].tolist(), "ef": poll["ev_flags"].tolist(), "ec": poll["ev_consumed"].tolist(),
        "kb": poll["ky_bakaze"].tolist(), "kk": poll["ky_kyoku"].tolist(), "kh": poll["ky_honba"].tolist(),
        "kt": poll["ky_kyotaku"].tolist(), "ko": poll["ky_oya"].tolist(), "kd": poll["ky_dora_marker"].tolist(),
        "ks": poll["ky_scores"].tolist(), "kth": poll["ky_tehais"].tolist(),
        "ocd": poll["oc_deltas"].tolist(), "ocu": poll["oc_ura_markers"].tolist(),
    }


def poll_events(c: dict, k: int, scores: Optional[ScoreTracker] = None) -> List[dict]:
    """The new rows of perspective stream `k` (= game * 4 + seat) of a poll as mjai event dicts; `c` is
    ``poll_lists(poll)``. With a `scores` tracker, ``reach_accepted`` / ``hora`` / ``ryukyoku`` carry ``scores`` (after
    the event) and ``deltas`` like a mjai server's."""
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
                 "pai": tname(ep[r]), "consumed": [tname(x) for x in ec[r] if x != HIDDEN]}
        elif t == T_KAKAN:
            e = {"type": "kakan", "actor": ea[r], "pai": tname(ep[r]),
                 "consumed": [tname(x) for x in ec[r] if x != HIDDEN]}
        elif t == T_ANKAN:
            e = {"type": "ankan", "actor": ea[r], "consumed": [tname(x) for x in ec[r] if x != HIDDEN]}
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
                 "ura_markers": [tname(x) for x in c["ocu"][oi] if x != HIDDEN]}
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


# ---------------------------------------------------------------------------------------------- mjai -> engine action
# riichienv ActionType codes of the poll's legal lists (leg_type)
L_DISCARD, L_CHI, L_PON, L_DAIMINKAN, L_RON, L_RIICHI, L_TSUMO, L_PASS, L_ANKAN, L_KAKAN, L_KYUSHU = range(11)
_MJAI_TYPES = {"dahai": (L_DISCARD,), "chi": (L_CHI,), "pon": (L_PON,), "daiminkan": (L_DAIMINKAN,), "ankan": (L_ANKAN,),
               "kakan": (L_KAKAN,), "reach": (L_RIICHI,), "hora": (L_RON, L_TSUMO), "ryukyoku": (L_KYUSHU,),
               "none": (L_PASS,)}
_RED136 = {16: 34, 52: 35, 88: 36}


def name136(t: int) -> str:
    """136-id -> mjai tile name (red fives 16 / 52 / 88 -> 5mr / 5pr / 5sr)."""
    return TILES[_RED136.get(t, t // 4)]


def legal_entry(move: dict, legal: List[tuple]) -> Optional[int]:
    """Index of the engine action in `legal` that is exactly the mjai `move`, or None. `legal` holds (type, tile name,
    sorted consumed names, tsumogiri) per entry (``EpsilonVecEnvAgent._legal``). Exact means: a discard by tile name
    (red five distinct) and tsumogiri flag; a chi / pon by called tile and consumed tiles (red fives distinct); a kan by
    its tile kind (a kan takes every copy); riichi, win, kyushu kyuhai and pass by type. Copies that are the same tile
    in every respect (two plain 3m in hand, neither just drawn) are interchangeable: the first one is taken."""
    types = _MJAI_TYPES.get(move.get("type"))
    if types is None:
        return None
    t = move["type"]
    for i, (lt, tile, cons, tsumogiri) in enumerate(legal):
        if lt not in types:
            continue
        if t == "dahai":
            if tile == move["pai"] and tsumogiri == bool(move.get("tsumogiri", False)):
                return i
        elif t in ("chi", "pon"):
            if tile == move["pai"] and cons == tuple(sorted(move["consumed"])):
                return i
        elif t in ("daiminkan", "kakan"):
            if name_kind(tile) == name_kind(move["pai"]):
                return i
        elif t == "ankan":
            if cons and name_kind(cons[0]) == name_kind(move["consumed"][0]):
                return i
        else:
            return i
    return None


def mortal_pick(legal: List[tuple], lidx: List[int], lkan: List[int], e: int) -> int:
    """The entry riichienv_ext's Mortal-46 path (``codec::resolve``) would play for entry `e`'s Mortal-46 answer: among
    the entries with the same id (and kan tile), the most red fives, then tsumogiri, first one on ties."""
    best, score = None, None
    for i, (_, tile, cons, tsumogiri) in enumerate(legal):
        if lidx[i] != lidx[e] or lkan[i] != lkan[e]:
            continue
        sc = (sum(t.endswith("r") for t in cons + ((tile,) if tile else ())), tsumogiri)
        if score is None or sc > score:
            best, score = i, sc
    return best


def _same_move(move: dict, ev: dict, opening: bool = False) -> bool:
    """The engine's event for our move shows exactly what was sent (tile, tsumogiri, consumed tiles). `opening`: the seat's first
    move of the round, where Mahjong Soul's rule shows the dealer's drawn tile as tedashi."""
    if move["type"] == "dahai":
        sent, seen = bool(move.get("tsumogiri")), bool(ev.get("tsumogiri"))
        return ev.get("pai") == move["pai"] and (sent == seen or (opening and sent))
    return ev.get("pai") == move.get("pai") and sorted(ev.get("consumed", [])) == sorted(move.get("consumed", []))


# ---------------------------------------------------------------------------------------------- agent
@dataclass
class Request:
    row: int          # index in the poll's decision arrays
    key: tuple        # (game, seat)
    seat: int
    mask: int         # engine mask (Mortal-46 bits, or kannable types 0-33 on kan-select rows)
    kan_select: bool
    legal: list       # the row's legal engine actions: [(type, tile name, sorted consumed names, tsumogiri)]
    state: object     # the stream state


class _Stream:
    def __init__(self, sid, seat):
        self.sid = sid
        self.seat = seat
        self.events: List[dict] = []
        self.riichi_pending = False
        self.sent: Optional[dict] = None    # our last discard / call, checked against the engine's next own event
        self.opening = False                # nothing played yet this round
        self.last_detail = None


class EpsilonVecEnvAgent:
    """Epsilon for the (game, seat) streams it controls. ``controlled``: bool[n_games, 4], a callable of the poll, or
    None for every seat; the match runner may set it before every ``act``. ``backend``: the encoding service (None =
    $EPSILON_BACKEND or "rust"; "java" only for parity checks). ``agent``: an existing ``BatchedAgent`` to share.

    ``act(poll)`` returns Mortal-46 ids (for the runner's checks and other consumers) and sets ``self.exact``
    (int32[n_decisions]): for each of its rows the index of Epsilon's exact move in the row's legal list, which must be
    passed on: ``env.step(actions, exact=agent.exact)``. ``encode_threads``: CPU threads encoding a poll's decisions (one is
    the default; more is faster with many games at once). ``version``: "v4.0" (the default) or "v760"."""

    name = "epsilon"

    def __init__(self, device="cpu", batch_size: int = 256, controlled=None, strict: bool = False, backend=None,
                 agent=None, graphs: bool = True, native: Optional[bool] = None, amp="fp16", encode_threads: int = 1,
                 version=None):
        from .agent import BatchedAgent
        from .model import check_version, load_model
        from .service import EpsilonService
        self.controlled = controlled
        self.strict = strict
        if agent is None:
            device = str(device or "cpu")
            model = load_model(version, device=device)
            agent = BatchedAgent(model, EpsilonService(backend=backend, version=model.version), device=device, max_batch=batch_size,
                                 graphs=graphs, amp=amp)
            agent.encode_threads = int(encode_threads)
            self._own_agent = True
        else:
            check_version(version, agent.version)
            self._own_agent = False
        self.agent = agent
        self.native = None
        if (native is None or native) and agent.service.backend == "rust":
            import epsilon_rs
            self.native = epsilon_rs.NativeAgent(strict, v4=agent.version == "v4.0")
            self._fields = epsilon_rs.NativeAgent.poll_fields()
        elif native:
            raise ValueError("native=True needs the rust backend")
        self.exact = np.zeros(0, np.int32)
        self._streams: Dict[tuple, _Stream] = {}
        self._scores: Dict[tuple, ScoreTracker] = {}
        self._gen = 0
        self._lanes: List["EpsilonVecEnvAgent"] = []
        self._submitted = None              # (poll, what is queued for it)
        self.stats = {"decisions": 0, "forced": 0, "asked": 0, "fallback": 0, "fallback_examples": [], "events": 0,
                      "new_games": 0, "t_decide": 0.0, "t_events": 0.0, "errors": 0, "error_examples": [],
                      "stale_windows": 0, "no_window": 0, "kan_select": 0, "inexact": 0, "moves_checked": 0,
                      "move_mismatch": 0, "mismatch_examples": [], "beyond_mortal": 0, "beyond_mortal_examples": []}

    # -- streams
    @property
    def weights_path(self):
        prefix = self.agent.model.prefix
        return None if prefix is None else Path(f"{prefix}.safetensors")

    def _new_stream(self, key, seat):
        old = self._streams.get(key)
        if old is not None:
            self.agent.close_stream(old.sid)
        self._gen += 1
        st = _Stream(f"{key[0]}_{key[1]}_{self._gen}", seat)
        self.agent.open(st.sid, seat)
        return st

    def _check_moves(self, st, events):
        """Our last discard / call must come back as exactly that event (a call may be preempted: then the seat's
        next own event is something else and nothing is checked)."""
        opening = st.opening
        for ev in events:
            if ev["type"] == "start_kyoku":
                st.opening = True
            elif ev.get("actor") == st.seat and ev["type"] not in ("tsumo", "reach", "reach_accepted"):
                st.opening = False
        if st.sent is None:
            return
        for ev in events:
            if ev.get("actor") != st.seat or ev["type"] in ("reach", "reach_accepted"):
                continue
            if ev["type"] == st.sent["type"]:
                self.stats["moves_checked"] += 1
                if not _same_move(st.sent, ev, opening):
                    self.stats["move_mismatch"] += 1
                    if len(self.stats["mismatch_examples"]) < 10:
                        self.stats["mismatch_examples"].append({"sent": st.sent, "event": ev})
                    if self.strict:
                        raise RuntimeError(f"{self.name}: sent {st.sent}, engine played {ev}")
            st.sent = None
            return

    @staticmethod
    def _legal(poll_cache, k):
        a, b = poll_cache["lo"][k], poll_cache["lo"][k + 1]
        lt, ltile, lcons, lts = poll_cache["lt"], poll_cache["ltile"], poll_cache["lcons"], poll_cache["lts"]
        return [(lt[i], name136(ltile[i]) if ltile[i] != HIDDEN else None,
                 tuple(sorted(name136(c) for c in lcons[i] if c != HIDDEN)), bool(lts[i])) for i in range(a, b)]

    # -- protocol
    def lane(self, k: int):
        """The agent for another VecEnv (pool ``k`` >= 1 of games) that takes turns with this one on the same network;
        lane 0 is this agent. Each has its own streams and ``stats`` (``total_stats``: of all of them)."""
        while len(self._lanes) < k:
            self._lanes.append(EpsilonVecEnvAgent(agent=self.agent, strict=self.strict, native=self.native is not None))
        return self._lanes[k - 1] if k else self

    def total_stats(self) -> dict:
        out = dict(self.stats)
        for a in self._lanes:
            for key, v in a.stats.items():
                out[key] = out[key] + v if key in out else v
        return out

    def submit(self, poll):
        """Start on a poll without waiting for the network; ``act`` with the same poll then finishes it. (The Python path
        has nothing to overlap: it does everything in ``act``.)"""
        if self.native is not None:
            self._submitted = poll, self._submit_native(poll, groups=1)

    def act(self, poll) -> np.ndarray:
        if self.native is None:
            return self._act_python(poll)
        if self._submitted is None:
            self._submitted = poll, self._submit_native(poll)
        (submitted, job), self._submitted = self._submitted, None
        if submitted is not poll:
            raise RuntimeError("act() got another poll than submit()")
        return self._collect_native(job)

    def _submit_native(self, poll, groups=None):
        """``act`` with the poll handled in Rust: events, forced rows, the service steps and the exact moves."""
        if "leg_offsets" not in poll:
            raise RuntimeError("this riichienv_ext has no legal lists in its poll (leg_offsets): rebuild it")
        n_games = len(poll["new_game"])
        ctrl = self.controlled(poll) if callable(self.controlled) else self.controlled
        ctrl = np.ones((n_games, 4), bool) if ctrl is None else np.asarray(ctrl, bool)
        t0 = time.perf_counter()
        arrays = [np.ascontiguousarray(ctrl if name == "controlled" else poll[name], np.dtype("<" + dt)).tobytes()
                  for name, dt in self._fields]
        n_req = self.native.observe(arrays)
        self.stats["t_events"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        job = self.agent.submit_native(self.native, n_req, groups) if n_req else None
        self.stats["t_decide"] += time.perf_counter() - t0
        return n_req, job

    def _collect_native(self, submitted) -> np.ndarray:
        n_req, job = submitted
        if n_req:
            t0 = time.perf_counter()
            self.native.finish(self.agent.collect_native(job))
            self.stats["t_decide"] += time.perf_counter() - t0
        out = np.frombuffer(self.native.out(), "<i2").copy()
        self.exact = np.frombuffer(self.native.exact(), "<i4").copy()
        import json
        self.stats.update(json.loads(self.native.stats()))
        return out

    def _act_python(self, poll) -> np.ndarray:
        """int16[n_decisions]: the Mortal-46 id of Epsilon's move (or a tile type on kan-select rows) per controlled row,
        -1 elsewhere; ``self.exact`` gets the exact legal-list index of each answered main-stage row (-1 elsewhere)."""
        if "leg_offsets" not in poll:
            raise RuntimeError("this riichienv_ext has no legal lists in its poll (leg_offsets): rebuild it")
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
                self._streams[key] = self._new_stream(key, s)
                self._scores[key] = ScoreTracker()
            evs = poll_events(cache, g * 4 + s, self._scores[key])
            self.stats["events"] += len(evs)
            st = self._streams[key]
            self._check_moves(st, evs)
            st.events += evs
        self.stats["t_events"] += time.perf_counter() - t0

        n = int(poll["n_decisions"])
        out = np.full(n, -1, np.int16)
        self.exact = np.full(n, -1, np.int32)
        if n == 0:
            return out
        gi, se = poll["game_idx"].tolist(), poll["seat"].tolist()
        masks, ksel = poll["mask"].tolist(), poll["kan_select"].tolist()
        lc = {"lo": poll["leg_offsets"].tolist(), "lt": poll["leg_type"].tolist(), "ltile": poll["leg_tile"].tolist(),
              "lcons": poll["leg_consumed"].tolist(), "lts": poll["leg_tsumogiri"].tolist()}
        lidx, lkan = poll["leg_idx"].tolist(), poll["leg_kan_tile"].tolist()
        reqs = []
        for i in range(n):
            g, s = gi[i], se[i]
            if not ctrl[g, s]:
                continue
            self.stats["decisions"] += 1
            st = self._streams[(g, s)]
            legal = [] if ksel[i] else self._legal(lc, i)
            if ksel[i] or (len(legal) == 1 and not st.riichi_pending):   # one engine action: nothing to choose
                if ksel[i]:   # only reached by Mortal-46 answers; ours are exact and skip the kan-select stage
                    self.stats["kan_select"] += 1
                    out[i] = (masks[i] & -masks[i]).bit_length() - 1
                else:
                    out[i], self.exact[i] = lidx[lc["lo"][i]], 0
                self.stats["forced"] += 1
                continue
            reqs.append(Request(i, (g, s), s, masks[i], False, legal, st))
        if reqs:
            t0 = time.perf_counter()
            ans = self._decide(reqs)
            self.stats["t_decide"] += time.perf_counter() - t0
            self.stats["asked"] += len(reqs)
            for rq, e in zip(reqs, ans):
                if e is None:
                    self.stats["fallback"] += 1
                    ex = self.stats["fallback_examples"]
                    if len(ex) < 20:
                        ex.append({"key": rq.key, "legal": rq.legal, "detail": rq.state.last_detail})
                    if self.strict:
                        raise RuntimeError(f"{self.name}: no legal engine action for {rq.state.last_detail} at {rq.key}")
                    a, b = lc["lo"][rq.row], lc["lo"][rq.row + 1]
                    e = fallback_entry(lidx[a:b], lc["lts"][a:b])
                lo = lc["lo"][rq.row]
                out[rq.row] = lidx[lo + e]
                self.exact[rq.row] = e
                m = mortal_pick(rq.legal, lidx[lo:], lkan[lo:], e)
                if rq.legal[m][1:] != rq.legal[e][1:]:   # Mortal-46 would have played a different move
                    self.stats["beyond_mortal"] += 1
                    if len(self.stats["beyond_mortal_examples"]) < 10:
                        self.stats["beyond_mortal_examples"].append({"epsilon": rq.state.last_detail["action"],
                                                                     "mortal46": rq.legal[m]})
        return out

    __call__ = act

    def _decide(self, reqs: List[Request]) -> List[Optional[int]]:
        """The exact legal-list index of Epsilon's move for every request (None: no such engine action)."""
        todo = {}
        for rq in reqs:
            todo[rq.state.sid] = rq.state.events
            rq.state.events = []
        final = {}
        while todo:
            replies = self.agent.step(todo)
            for sid, r in replies.items():
                if r.held:
                    self.stats["stale_windows"] += 1
                else:
                    final[sid] = r
            todo = {sid: [] for sid, r in replies.items() if r.held}
        out = []
        for rq in reqs:
            st = rq.state
            r = final[st.sid]
            st.riichi_pending = False
            st.last_detail = {"kind": r.kind, "action": r.action, "error": r.error}
            if r.kind in ("error", "none"):   # "none": the engine asked where Epsilon sees no decision
                self.stats["errors" if r.kind == "error" else "no_window"] += 1
                if r.kind == "error" and len(self.stats["error_examples"]) < 10:
                    self.stats["error_examples"].append({"key": rq.key, "error": r.error})
                out.append(None)
                continue
            e = legal_entry(r.action, rq.legal)
            if e is None:
                self.stats["inexact"] += 1
            else:
                st.riichi_pending = r.action["type"] == "reach"
                st.sent = r.action if r.action["type"] in ("dahai", "chi", "pon") else None
            out.append(e)
        return out

    def reset(self):
        """Close every stream (the next poll may come from a different VecEnv)."""
        self._submitted = None
        if self.native is not None:
            self.native.reset()
        for st in self._streams.values():
            self.agent.close_stream(st.sid)
        self._streams.clear()
        self._scores.clear()
        for a in self._lanes:
            a.reset()

    def close(self):
        if self._own_agent:
            self.agent.close()


# ---------------------------------------------------------------------------------------------- self-play
def play(n_games=64, seed=0, slots=None, device="cpu", backend=None, agent=None, threads=None, rule=None,
         progress=False) -> dict:
    """Epsilon in every seat of `n_games` hanchan (game seeds seed .. seed + n_games - 1) on a ``riichienv_ext.VecEnv``.
    Returns {"games", "seconds", "decisions", "final_scores": int[n_games, 4] by game seed order, "ranks", "stats"}."""
    import riichienv_ext as X
    seeds = np.arange(seed, seed + n_games, dtype=np.uint64)
    slots = min(slots or n_games, n_games)
    env = X.VecEnv(slots, seeds, rule=rule, threads=threads)
    own = agent is None
    agent = agent or EpsilonVecEnvAgent(device=device, backend=backend)
    scores, ranks = {}, {}
    t0 = time.perf_counter()
    try:
        while True:
            p = env.poll(False)
            for g in np.nonzero(p["done"])[0]:
                gid = int(p["game_id"][g])
                scores[gid], ranks[gid] = p["final_scores"][g].tolist(), p["final_ranks"][g].tolist()
                if progress:
                    print(f"  game {len(scores)}/{n_games} done", flush=True)
            if p["all_done"]:
                break
            actions = agent.act(p)
            env.step(actions, exact=agent.exact)
    finally:
        if own:
            agent.close()
    order = sorted(scores)
    return {"games": len(scores), "seconds": time.perf_counter() - t0, "decisions": agent.stats["decisions"],
            "game_ids": order, "final_scores": np.array([scores[g] for g in order]),
            "ranks": np.array([ranks[g] for g in order]), "stats": dict(agent.stats)}
