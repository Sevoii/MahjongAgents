# SPDX-License-Identifier: MIT
"""Generic multi-agent duplicate match runner on ``riichienv_ext.VecEnv`` (raw ``poll()`` protocol).

Agents implement ``act(poll) -> int16[n_decisions]`` (``-1`` for rows they do not answer), expose a settable
``controlled`` attribute (``bool[n_games, 4]``: the (slot, seat) streams they own; the runner sets it before every call)
and optionally

* ``needs_omniscient = True``  -> the runner polls with ``omniscient=True``;
* ``commit(actions)``          -> called with the merged action array right before ``env.step`` (live tokenizers);
* ``lane(k)`` and ``submit(poll)`` -> for ``play_match(lanes=...)``: ``lane(k)`` is the agent of pool ``k`` of the games
  (0: itself), and ``submit`` starts on a poll without waiting for the GPU; ``act`` with that poll finishes it.

The protocol is spelled out in ``mjagents.protocol``; ``mjagents.baseline.RandomAgent`` is a legal-uniform
reference.

Duplicate format
----------------
A *wall* is one game seed. For every wall, every **seating** (a 4-tuple of agent names, index = seat) is played, so each
agent sits in each seat on the same walls. ``seating="1v3"`` (two agents, the first is the challenger): the challenger
at seat 0, 1, 2, 3 against three copies of the other (4 games per wall). ``"2v2"``: ``A B A B`` and ``B A B A`` (2 games
per wall; every agent sits at every seat in the pair, in 2 seats at a time). Custom seatings are lists of 4-tuples.

Walls: ``VecEnv`` seeds per round, the wall of a round being a pure function of ``(game_seed, round_wind, kyoku,
honba)``; all games of a wall share ``game_seed``, so they have identical deals (haipai, dora indicators, the whole
wall) for as long as they reach the same ``(wind, kyoku, honba)``. The dealer changes with who wins, so the games of a
wall start identical and diverge in the later rounds; draws within a round follow the same wall order but go to
different players once calls differ. Duplication therefore reduces, but does not remove, the luck of the deal; the
statistics treat the *wall* as the unit of independence (bootstrap over walls) so the remaining correlation is
accounted for. Games of different walls use seeds ``seed + i``.
"""
from __future__ import annotations

import time
import warnings
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np

from . import stats as _stats
from .provenance import describe, engine

Seating = Union[str, Sequence[Sequence[str]]]


def make_seating(fmt: Seating, names: Sequence[str]) -> List[List[str]]:
    """Seatings of `fmt` ('1v3', '2v2' or an explicit list of 4-tuples of names). For '1v3' / '2v2' `names` are the two
    agents (challenger first)."""
    if not isinstance(fmt, str):
        out = [list(s) for s in fmt]
        if not out or any(len(s) != 4 or any(n not in names for n in s) for s in out):
            raise ValueError("seating needs 4-tuples of known agent names")
        return out
    if len(names) != 2:
        raise ValueError(f"format {fmt!r} needs exactly two agents, got {list(names)}")
    a, b = names
    if fmt == "1v3":
        return [[a if s == v else b for s in range(4)] for v in range(4)]
    if fmt == "2v2":
        return [[a, b, a, b], [b, a, b, a]]
    raise ValueError(f"unknown format {fmt!r} (1v3, 2v2 or a list of seatings)")


def default_env_factory(threads: Optional[int] = None, rule=None, **kw) -> Callable:
    """``env_factory(n_slots, seed_schedule) -> VecEnv`` with the given thread count / rule."""
    def make(n_slots, seeds):
        import riichienv_ext as X
        return X.VecEnv(n_slots, np.asarray(seeds, dtype=np.uint64), rule=rule, threads=threads, **kw)
    return make


@dataclass
class MatchResult:
    names: List[str]
    seating: np.ndarray            # [R, 4] agent index per (rotation, seat)
    seeds: np.ndarray              # [G] wall seeds
    ranks: np.ndarray              # [G, R, 4] final rank (1-4) per seat
    scores: np.ndarray             # [G, R, 4] final score per seat
    n_decisions: int = 0
    n_polls: int = 0
    seconds: float = 0.0
    agent_seconds: Dict[str, float] = field(default_factory=dict)
    agent_decisions: Dict[str, int] = field(default_factory=dict)
    agent_counters: Dict[str, Dict[str, int]] = field(default_factory=dict)   # integers of ``agent.stats``, this match only
    provenance: Dict = field(default_factory=dict)     # what played: ``mjagents.provenance`` of every agent and the engine

    @property
    def n_games(self) -> int:
        return int(self.ranks.shape[0] * self.ranks.shape[1])

    def stats(self, weights=_stats.HOUOU_WEIGHTS, n_boot: int = 2000, seed: int = 0, ci: float = 0.95) -> dict:
        return _stats.match_stats(self.ranks, self.scores, self.seating, self.names, weights, n_boot, seed, ci)

    def to_dict(self, include_raw: bool = False, **stat_kw) -> dict:
        d = {"names": self.names, "seating": self.seating.tolist(), "n_walls": int(len(self.seeds)),
             "n_games": self.n_games, "n_decisions": self.n_decisions, "n_polls": self.n_polls,
             "seconds": self.seconds, "games_per_s": self.n_games / max(self.seconds, 1e-9),
             "decisions_per_s": self.n_decisions / max(self.seconds, 1e-9),
             "agent_seconds": self.agent_seconds, "agent_decisions": self.agent_decisions,
             "agent_counters": self.agent_counters, "provenance": self.provenance,
             "stats": self.stats(**stat_kw)}
        if include_raw:
            d.update(seeds=self.seeds.tolist(), ranks=self.ranks.tolist(), scores=self.scores.tolist())
        return d


def answer_poll(p, names, objs, own, check_legal: bool = True, seconds: Optional[Dict[str, float]] = None,
                decisions: Optional[Dict[str, int]] = None, exact: Optional[np.ndarray] = None):
    """Collect the answers of one poll: every decision row is answered by exactly one agent, the owner of that (slot,
    seat) stream (``own[slot, seat]`` = index into `objs`, -1 for none).

    Sets ``agent.controlled = own == i``, calls ``act(poll)`` of every agent, validates its answer (shape, integer
    dtype, ids -1 or 0..63, exactly the owned rows answered, inside the engine mask when `check_legal`), merges them and
    calls ``commit(actions)`` of every agent that has it. Returns ``(actions int16[n], row_owner int[n])``; the caller
    does ``env.step(actions)``. `seconds` / `decisions` (dicts by agent name) accumulate time and row counts.
    `exact` (int32[n], filled with -1 by the caller): an agent that sets ``agent.exact`` after ``act`` (an index into
    each row's legal list, ``leg_offsets``) has those entries merged in for its own rows; the caller then does
    ``env.step(actions, exact=exact)`` so the engine plays exactly that action instead of its Mortal-46 tie-break.
    """
    n = int(p["n_decisions"])
    row_owner = own[p["game_idx"], p["seat"]]
    actions = np.full(n, -1, np.int16)
    for i, (name, a) in enumerate(zip(names, objs)):
        a.controlled = own == i
        ts = time.perf_counter()
        ans = np.asarray(a.act(p))
        if seconds is not None:
            seconds[name] += time.perf_counter() - ts
        if ans.shape != (n,):
            raise RuntimeError(f"agent {name!r} returned shape {ans.shape}, expected ({n},)")
        # validate before narrowing: integer dtype only (no 1.9 -> 1, no bool), ids in [0, 63] or exactly -1
        if ans.dtype.kind not in "iu":
            raise RuntimeError(f"agent {name!r} returned dtype {ans.dtype}, expected integer action ids")
        if n and (ans.min() < -1 or ans.max() > 63):
            raise RuntimeError(f"agent {name!r}: action ids must be -1 (not mine) or in 0..63, got "
                               f"min {int(ans.min())} max {int(ans.max())}")
        ans = ans.astype(np.int16)
        mine = row_owner == i
        answered = ans >= 0
        if not np.array_equal(answered, mine):
            bad = np.flatnonzero(answered != mine)
            raise RuntimeError(f"agent {name!r}: {int((answered & ~mine).sum())} foreign rows answered, "
                               f"{int((~answered & mine).sum())} own rows unanswered (first rows {bad[:5].tolist()})")
        actions[mine] = ans[mine]
        ex = getattr(a, "exact", None)
        if exact is not None and ex is not None:
            ex = np.asarray(ex)
            if ex.shape != (n,):
                raise RuntimeError(f"agent {name!r}: exact has shape {ex.shape}, expected ({n},)")
            exact[mine] = ex[mine]
        if decisions is not None:
            decisions[name] += int(mine.sum())
    if n:
        if (actions < 0).any():
            raise RuntimeError("decision rows left unanswered")  # unreachable: rows partition by owner
        if check_legal:
            bit = (p["mask"] >> actions.astype(np.uint64)) & np.uint64(1)
            if not bit.all():
                k = int(np.flatnonzero(bit == 0)[0])
                raise RuntimeError(f"illegal action {int(actions[k])} of agent {names[int(row_owner[k])]!r} "
                                   f"(mask {int(p['mask'][k]):#x}, kan_select={bool(p['kan_select'][k])})")
    for name, a in zip(names, objs):
        c = getattr(a, "commit", None)
        if c is not None:
            ts = time.perf_counter()
            c(actions)
            if seconds is not None:
                seconds[name] += time.perf_counter() - ts
    return actions, row_owner


def _counters(objs) -> Dict[str, int]:
    """The integer ``stats`` of an agent's lanes, added up."""
    out: Dict[str, int] = {}
    for a in {id(o): o for o in objs}.values():
        st = getattr(a, "stats", None)
        for k, v in (st.items() if isinstance(st, dict) else ()):
            if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                out[k] = out.get(k, 0) + int(v)
    return out


def _count_since(names, lane_objs, before) -> Dict[str, Dict[str, int]]:
    """Counters of this match per agent, with a warning for the ones that mean an agent did not play its own moves."""
    out = {}
    for i, n in enumerate(names):
        now = _counters([objs[i] for objs in lane_objs])
        out[n] = {k: v - before[n].get(k, 0) for k, v in now.items()}
        bad = {k: out[n][k] for k in ("fallback", "errors", "move_mismatch") if out[n].get(k, 0) > 0}
        if bad:
            warnings.warn(f"agent {n!r} did not always play its own move: {bad} of {out[n].get('decisions', '?')} decisions "
                          "(agent.stats has examples)", RuntimeWarning, stacklevel=3)
    return out


def play_match(env_factory: Callable, agents: Dict[str, object], seating: Seating, n_walls: int, seed: int = 0,
               slots: Optional[int] = None, progress: bool = False, on_poll: Optional[Callable] = None,
               check_legal: bool = True, lanes: int = 1) -> MatchResult:
    """Play `n_walls` walls x every seating and return the per-game ranks / scores.

    `env_factory(n_slots, seed_schedule)` builds the VecEnv (see ``default_env_factory``). `agents` maps names to
    agent objects (protocol in the module docstring); `seating` is '1v3' / '2v2' (needs two agents, challenger first) or a
    list of 4-tuples of names. Wall `i` has game seed ``seed + i``. Every decision row is answered by exactly one agent
    (the owner of that seat in that game): an agent answering a foreign row, not answering an owned one, or an answer
    outside the legal mask raises ``RuntimeError``. `slots`: games running concurrently (default: all, at most 512).
    `lanes`: split the slots into this many VecEnvs that take turns, so that one's engine step and encoding run while the
    GPU works on another's decisions; every agent needs ``lane`` and ``submit`` (module docstring) for more than one.
    """
    names = list(agents)
    seats = make_seating(seating, names)
    idx = {n: i for i, n in enumerate(names)}
    seat_idx = np.array([[idx[n] for n in s] for s in seats], dtype=np.int8)  # [R, 4]
    R, G = len(seats), int(n_walls)
    if G < 1:
        raise ValueError("n_walls must be >= 1")
    seeds = (np.arange(G, dtype=np.uint64) + np.uint64(seed))
    schedule = np.repeat(seeds, R)                      # job j = wall * R + rotation = game_id
    owner = np.tile(seat_idx, (G, 1))                   # [n_jobs, 4]
    n_jobs = G * R
    ranks = np.zeros((G, R, 4), np.int8)
    scores = np.zeros((G, R, 4), np.int32)
    finished = np.zeros(n_jobs, bool)
    slots = min(slots or 512, n_jobs)
    L = max(1, min(int(lanes), slots))
    if L > 1:
        for n in names:
            if not (hasattr(agents[n], "lane") and hasattr(agents[n], "submit")):
                raise ValueError(f"agent {n!r} cannot play in lanes (no lane() / submit())")
    lane_objs = [[agents[n] if l == 0 else agents[n].lane(l) for n in names] for l in range(L)]
    omni = any(getattr(agents[n], "needs_omniscient", False) for n in names)
    # lane l plays jobs l, l + L, ...
    envs = [env_factory(slots // L + (l < slots % L), schedule[l::L].copy()) for l in range(L)]
    for a in {id(o): o for objs in lane_objs for o in objs}.values():  # a new env: drop per-stream state of the last one
        r = getattr(a, "reset", None)
        if r is not None:
            r()
    before = {n: _counters([objs[i] for objs in lane_objs]) for i, n in enumerate(names)}
    provenance = {"agents": {n: describe(agents[n]) for n in names}, "engine": engine()}
    secs = {n: 0.0 for n in names}
    ndec = {n: 0 for n in names}
    n_decisions = n_polls = 0
    t0 = last = time.perf_counter()

    def next_poll(l):
        """Poll lane `l`, note finished games, and let its agents start: (poll, owners), or None when it is done."""
        p = envs[l].poll(omniscient=omni) if omni else envs[l].poll()
        gid = np.where(p["game_id"] >= 0, p["game_id"] * L + l, -1)
        for slot in np.flatnonzero(p["done"]):
            j = int(gid[slot])
            ranks[j // R, j % R] = p["final_ranks"][slot]
            scores[j // R, j % R] = p["final_scores"][slot]
            finished[j] = True
        if p["all_done"]:
            return None
        live = gid >= 0
        own = np.where(live[:, None], owner[np.where(live, gid, 0)], -1)  # [slots, 4] agent index of every stream
        if L > 1:
            for i, (name, a) in enumerate(zip(names, lane_objs[l])):
                a.controlled = own == i
                ts = time.perf_counter()
                a.submit(p)
                secs[name] += time.perf_counter() - ts
        return p, own

    turns = deque((l, next_poll(l)) for l in range(L))
    while turns:
        l, turn = turns.popleft()
        if turn is None:
            continue
        (p, own), env, objs = turn, envs[l], lane_objs[l]
        n = int(p["n_decisions"])
        exact = np.full(n, -1, np.int32)
        actions, _ = answer_poll(p, names, objs, own, check_legal=check_legal, seconds=secs, decisions=ndec,
                                 exact=exact)
        if on_poll is not None:  # observational: a read-only copy, the engine gets `actions`
            view = actions.copy()
            view.flags.writeable = False
            on_poll(p, view)
        if (exact >= 0).any():
            env.step(actions, exact=exact)
        else:
            env.step(actions)
        n_decisions += n
        n_polls += 1
        turns.append((l, next_poll(l)))
        if progress and time.perf_counter() - last > 10:
            last = time.perf_counter()
            print(f"  {int(finished.sum())}/{n_jobs} games, {last - t0:.0f}s", flush=True)
    if not finished.all():
        raise RuntimeError(f"{int((~finished).sum())} of {n_jobs} games did not finish")
    return MatchResult(names=names, seating=seat_idx, seeds=seeds.astype(np.int64), ranks=ranks, scores=scores,
                       n_decisions=n_decisions, n_polls=n_polls, seconds=time.perf_counter() - t0,
                       agent_seconds=secs, agent_decisions=ndec, agent_counters=_count_since(names, lane_objs, before),
                       provenance=provenance)


def main(argv=None) -> None:
    """CLI: ``python -m mjagents model_s random --format 1v3 --walls 500 --agent-arg model_s.checkpoint=...``."""
    import argparse
    import json

    from .registry import agent_labels, agent_options, available, load_agent

    ap = argparse.ArgumentParser(prog="python -m mjagents", description="Duplicate match between agents.")
    ap.add_argument("agents", nargs="*", help="agent names (challenger first); see --list")
    ap.add_argument("--list", action="store_true", help="list installed agents and exit")
    ap.add_argument("--format", default="1v3", help="1v3 or 2v2 (two agents)")
    ap.add_argument("--walls", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--slots", type=int, default=None)
    ap.add_argument("--lanes", type=int, default=1, help="pools of games taking turns on the GPU (agents with lanes)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--agent-arg", action="append", default=[], metavar="NAME.KEY=VALUE",
                    help="keyword for an agent's factory (VALUE parsed as JSON when possible). To compare two settings of "
                         "one agent, name it twice; NAME#1 is the second copy: x x --agent-arg x#1.checkpoint=B")
    ap.add_argument("--json", default=None, help="write the result as JSON here")
    ap.add_argument("--progress", action="store_true")
    a = ap.parse_args(argv)
    if a.list:
        for k, v in sorted(available().items()):
            print(f"{k:20s} {v}")
        return
    if len(a.agents) < 1:
        ap.error("give at least one agent")
    names = a.agents if len(a.agents) > 1 else a.agents * 2
    try:
        cfg = agent_options(names, a.agent_arg)
    except ValueError as e:
        ap.error(str(e))
    agents = {label: load_agent(n, **cfg[label]) for label, n in zip(agent_labels(names), names)}
    try:
        res = play_match(default_env_factory(threads=a.threads), agents, a.format, a.walls, seed=a.seed,
                         slots=a.slots, progress=a.progress, lanes=a.lanes)
    finally:
        for ag in agents.values():
            if hasattr(ag, "close"):
                ag.close()
    print(_stats.format_markdown(res.stats(), title=" vs ".join(agents)))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(_stats.json_safe(res.to_dict(include_raw=True)), f, indent=1)

