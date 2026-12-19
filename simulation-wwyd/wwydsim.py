# SPDX-License-Identifier: MIT
"""The wwyd simulation: ``mjsim.run_discard_simulation`` with whole games dropped instead of replaced.

Everything is as in mjsim (same walls from the seed, same stable wall, our seat declines every call before its
decision, then plays the forced discard; the agent plays all four seats afterwards; points = our round delta minus
1000 per riichi of ours), except:

* simulation j of every discard uses wall j, and no wall is ever replaced. If the round of simulation j ends before
  our decision (a win or an abortive draw before our first turn), or ends in an abortive draw after it, simulation j
  is DROPPED for every discard: the comparison stays paired, and nothing is conditioned on one discard alone.
* an abortive draw is a ryukyoku before the wall is used up: fewer than 70 draws in the round (live wall + rinshan;
  an exhaustive draw always comes after exactly 70).
* once simulation j is dropped, its remaining discards are not played (jobs run wall by wall, so that is most of them).
* ``capture``: for the first `capture` walls, the mjai events our seat has seen at its decision are returned (one list
  per wall), to score the position with Epsilon (``epsilon_scores``).
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from mjsim.discard import (T_END_KYOKU, T_HORA, T_REACH_ACC, T_RYUKYOKU, Position, WallMaker, _force_ours,
                           stable_rule)
from mjsim.tiles import id_name

T_TSUMO = 2
FULL_WALL_DRAWS = 70
KEPT, EARLY, ABORTIVE, SKIPPED = 0, 1, 2, 3       # status of a (discard, simulation)


@dataclass
class SimResult:
    discards: List[str]
    deltas: np.ndarray        # int32 [D, N]
    won: np.ndarray           # bool [D, N]
    dealt_in: np.ndarray      # bool [D, N]
    exhaustive: np.ndarray    # bool [D, N]: exhaustive draw (ryukyoku after 70 draws)
    status: np.ndarray        # int8 [D, N]: KEPT / EARLY / ABORTIVE / SKIPPED
    seconds: float = 0.0
    agent_stats: Dict = field(default_factory=dict)
    captured: List[list] = field(default_factory=list)

    @property
    def kept(self) -> np.ndarray:
        """bool [N]: simulations kept (every discard played them through, none ended early or in an abortive draw)."""
        return (self.status == KEPT).all(axis=0)


class _Slot:
    __slots__ = ("job", "prefix", "delta", "won", "dealt_in", "draw", "draws", "events", "tracker")

    def __init__(self):
        self.job = -1

    def start(self, job: int, capture: bool):
        self.job, self.prefix = job, True
        self.delta, self.won, self.dealt_in, self.draw, self.draws = 0, False, False, False, 0
        self.events = [] if capture else None
        self.tracker = None
        if capture:
            from mjagents_epsilon_prism.vecenv import ScoreTracker
            self.tracker = ScoreTracker()


def simulate(hand, draw, discards, seat, round="E1", dora_indicator=None, n_sims=100, agent=None, *, seed=None,
             slots=256, threads=None, capture=0, rule=None, game_mode="4p-red-half", progress=False) -> SimResult:
    import riichienv_ext as X

    pos = Position(hand, draw, seat, round, dora_indicator)
    maker = WallMaker(pos, red_fives="red" in game_mode)
    targets = [maker.discard_id(d) for d in discards]
    names = [id_name(t) for t in targets]
    D, N = len(targets), int(n_sims)
    rng = np.random.default_rng(seed)
    walls = [maker.layout(rng) for _ in range(N)]     # wall j: every discard's simulation j (same draws as mjsim)
    if hasattr(agent, "reset"):
        agent.reset()
    omni = bool(getattr(agent, "needs_omniscient", False))
    S = min(int(slots), D * N)
    env = X.VecEnv(S, np.zeros(0, np.uint64), rule=stable_rule(rule), threads=threads, game_mode=game_mode)
    # job = j * D + d: wall by wall, so a dropped wall's other discards are usually still queued and get skipped
    queue = deque(range(D * N))
    state = [_Slot() for _ in range(S)]
    deltas = np.zeros((D, N), np.int32)
    won, dealt, exh = (np.zeros((D, N), bool) for _ in range(3))
    status = np.full((D, N), -1, np.int8)
    dropped = np.zeros(N, bool)
    captured = [None] * min(capture, N)
    done = 0
    lists = None
    if capture:
        from mjagents_epsilon_prism.vecenv import poll_events, poll_lists

    def start(g: int):
        nonlocal done
        while queue:
            job = queue.popleft()
            j, d = divmod(job, D)
            if dropped[j]:
                status[d, j] = SKIPPED
                done += 1
                continue
            state[g].start(job, d == 0 and j < len(captured))
            env.start_game_from_round(g, walls[j], pos.scores, pos.bakaze, pos.oya, pos.honba, pos.kyotaku,
                                      seed=int(rng.integers(1 << 63)))
            return
        state[g].job = -1

    for g in range(S):
        start(g)
    me = pos.seat
    t0 = last = time.perf_counter()
    while done < D * N:
        p = env.poll(omniscient=True) if omni else env.poll()
        if capture:
            lists = poll_lists(p)
        finished = []
        evo, oco = p["ev_offsets"], p["oc_offsets"]
        et, ea, eg, ocd = p["ev_type"], p["ev_actor"], p["ev_target"], p["oc_deltas"]
        for g, st in enumerate(state):
            if st.job < 0:
                continue
            k = 4 * g + me
            if st.events is not None and st.prefix:
                st.events.extend(poll_events(lists, k, st.tracker))
            oi = int(oco[k])
            for r in range(int(evo[k]), int(evo[k + 1])):
                t = et[r]
                if t == T_TSUMO:
                    st.draws += 1
                elif t == T_REACH_ACC and ea[r] == me:
                    st.delta -= 1000
                elif t == T_HORA or t == T_RYUKYOKU:
                    st.delta += int(ocd[oi][me])
                    if t == T_HORA:
                        st.won |= int(ea[r]) == me
                        st.dealt_in |= int(eg[r]) == me and int(ea[r]) != me
                    else:
                        st.draw = True
                    oi += 1
                elif t == T_END_KYOKU:
                    j, d = divmod(st.job, D)
                    if st.prefix:
                        s = EARLY
                    elif st.draw and st.draws < FULL_WALL_DRAWS:
                        s = ABORTIVE
                    else:
                        s = KEPT
                        deltas[d, j], won[d, j], dealt[d, j] = st.delta, st.won, st.dealt_in
                        exh[d, j] = st.draw
                    status[d, j] = s
                    if s != KEPT:
                        dropped[j] = True
                    done += 1
                    finished.append(g)
                    st.job = -1
                    break
        if done >= D * N:
            break
        n = int(p["n_decisions"])
        ctrl = np.zeros((S, 4), bool)
        ctrl[[g for g, st in enumerate(state) if st.job >= 0]] = True
        agent.controlled = ctrl
        actions = np.asarray(agent.act(p)).astype(np.int16)
        ex = getattr(agent, "exact", None)
        exact = np.full(n, -1, np.int32) if ex is None else np.array(ex, np.int32)
        if n:
            gi, se = p["game_idx"], p["seat"]
            mine = ctrl[gi, se]
            if not mine.all():
                rnd = env.random_actions(int(rng.integers(1 << 63)))
                actions[~mine] = rnd[~mine]
                exact[~mine] = -1
            if captured:
                # our decision rows: the events so far are exactly what our seat saw when it decided
                for i in np.flatnonzero(se == me):
                    st = state[int(gi[i])]
                    if st.job >= 0 and st.prefix and st.events is not None:
                        captured[st.job // D] = list(st.events)
        # _force_ours wants job = discard * N + simulation: give it a view with that numbering
        _force_ours(p, _Remap(state, D, N), pos, targets, N, maker.drawn_id, actions, exact)
        env.step(actions, exact=exact)
        for g in finished:
            start(g)
        if progress and time.perf_counter() - last > 10:
            last = time.perf_counter()
            print(f"[wwydsim] {done}/{D * N} simulations, {last - t0:.0f} s", flush=True)
    assert (status >= 0).all()
    return SimResult(names, deltas, won, dealt, exh, status, time.perf_counter() - t0,
                     dict(getattr(agent, "stats", {}) or {}), [c for c in captured if c is not None])


class _Remap:
    """``state`` as ``_force_ours`` reads it (``state[g].job`` = discard * N + simulation, ``.prefix`` writable)."""

    class _V:
        __slots__ = ("s", "D", "N")

        def __init__(self, s, D, N):
            self.s, self.D, self.N = s, D, N

        @property
        def job(self):
            if self.s.job < 0:
                return -1
            j, d = divmod(self.s.job, self.D)
            return d * self.N + j

        @property
        def prefix(self):
            return self.s.prefix

        @prefix.setter
        def prefix(self, v):
            self.s.prefix = v

    def __init__(self, state, D, N):
        self.v = [self._V(s, D, N) for s in state]

    def __getitem__(self, g):
        return self.v[g]


# ------------------------------------------------------------------------------------------- Epsilon's own scores
def _tile(mjai_name: str) -> str:
    """mjai tile -> wwyd notation (red five 0m, honors 1z-7z)."""
    if mjai_name in "ESWNPFC" and len(mjai_name) == 1:
        return f"{'ESWNPFC'.index(mjai_name) + 1}z"
    if mjai_name.endswith("r"):
        return "0" + mjai_name[1]
    return mjai_name


def epsilon_scores(event_lists, seat, device="cpu") -> Dict[str, dict]:
    """Epsilon's scores for every discard at our decision, averaged over positions (``simulate(capture=K)``).

    Returns {tile: {"ev": mean score of discarding it (no riichi), "ev_riichi": mean score of riichi with it (when
    offered), "n": positions}}. Scores are Epsilon's expected final utility (1 unit = 135 Tenhou rank points); a tile
    offered both tsumogiri and tedashi takes the better of the two."""
    from mjagents_epsilon_prism.agent import BatchedAgent

    agent = BatchedAgent(device=device, return_scores=True, graphs=False)
    sums: Dict[str, dict] = {}
    try:
        for k, events in enumerate(event_lists):
            sid = f"ev{k}"
            agent.open(sid, seat)
            evs = events if events and events[0]["type"] == "start_game" else \
                [{"type": "start_game", "names": ["p0", "p1", "p2", "p3"]}] + events
            r = agent.step({sid: evs}, reach_allowed={sid})[sid]
            while r.kind != "error" and r.held:
                r = agent.step({sid: []}, reach_allowed={sid})[sid]
            if r.kind != "decision" or r.scores is None:
                raise RuntimeError(f"position {k}: expected a decision with scores, got {r.kind} {r.error or ''}")
            best: Dict[tuple, float] = {}
            for e, s in zip(r.legal, r.scores):
                m = e.mjai
                if m["type"] == "dahai":
                    key = (_tile(m["pai"]), "ev")
                elif m["type"] == "reach" and e.followup is not None:
                    key = (_tile(e.followup["pai"]), "ev_riichi")
                else:
                    continue
                best[key] = max(best.get(key, -1e9), float(s))
            for (t, kind), s in best.items():
                d = sums.setdefault(t, {"ev": 0.0, "ev_riichi": 0.0, "n": 0, "n_riichi": 0})
                d[kind] += s
                d["n" if kind == "ev" else "n_riichi"] += 1
            agent.close_stream(sid)
    finally:
        agent.close()
    out = {}
    for t, d in sums.items():
        out[t] = {"ev": d["ev"] / d["n"] if d["n"] else None, "n": d["n"]}
        if d["n_riichi"]:
            out[t]["ev_riichi"] = d["ev_riichi"] / d["n_riichi"]
    return out
