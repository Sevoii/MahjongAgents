# SPDX-License-Identifier: MIT
"""Self-play data collection: hundreds of concurrent tables on one ``VecEnv``, finished games out as ``GameRecord``s.

The loop is the one of ``mjagents.match.play_match`` (``poll(omniscient=True)`` -> every agent answers its own rows
-> ``commit`` -> ``step``; the shared part is ``match.answer_poll``), with two differences:

* **Endless slot refill.** The env is built with exactly one seed per slot (``seeds_remaining == 0``), so a finished slot
  goes idle after the poll that reports it (``done``); right after the step the runner starts the next game of the queue
  in that slot, either a full game (``reset_game``) or a mid-game start (``start_game_from_round``, see ``starts``).
  Both set ``new_game`` for the next poll, which makes the live tokenizers (and the KV cache) of every agent start that
  slot's stream over; the cache is per (game, seat) and dropped at every round start anyway. Rounds of different tables
  end at different polls, so the tables desynchronise by themselves. ``auto_reset`` can stay on: with an empty schedule it
  never fires.
* **Recording.** The omniscient event rows, kyoku / outcome rows and the decisions of every seat are accumulated per game
  (``records.GameBuilder``) in the shard schema, together with the learner's behaviour log-probs.

The learner is any agent exposing ``behaviour`` after ``act`` (``LearnerAgent``); opponents are any poll-protocol agents
(``ModelAgent``, ``mjagents.RandomAgent``, any agent of the ``mjagents`` registry); agents that set ``exact``
(Epsilon Prism) have their exact engine moves played. Seats are assigned per game by ``seat_sampler(rng) -> 4 names``.

With ``lanes`` > 1 the slots are split into that many ``VecEnv``s that take turns, as in ``play_match``: the engine step,
the encoding and the recording of one run while the GPU works on the decisions of another.
"""
from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Sequence

import numpy as np

from mjagents.match import answer_poll

from .records import GameBuilder, GameRecord, SlotLog
from .starts import StartSampler, StartSpec, start_game

LEARNER = "learner"


class MixtureSeatSampler:
    """All four seats draw an agent name from `mix` (weights, any scale), tables without a learner seat are rejected and
    redrawn (the learner's weight must be positive). The learner's share of the seats is therefore slightly above its
    mix probability p: ``p / (1 - (1 - p)^4)``, e.g. 61.6% for p = 0.6 (the realised share is in
    ``SelfPlayRunner.summary()["learner_seat_share"]``). Seats are exchangeable, so no shuffling is needed."""

    def __init__(self, mix: Dict[str, float], learner_name: str = LEARNER):
        if not mix or any(w < 0 for w in mix.values()) or sum(mix.values()) <= 0:
            raise ValueError("mixture needs non-negative weights with a positive sum")
        if mix.get(learner_name, 0) <= 0:
            raise ValueError(f"mixture needs a positive weight for {learner_name!r}")
        self.names = list(mix)
        w = np.array([mix[n] for n in self.names], float)
        self.p = w / w.sum()
        self.learner_name = learner_name

    def __call__(self, rng: np.random.Generator) -> List[str]:
        while True:
            seats = [self.names[i] for i in rng.choice(len(self.names), size=4, p=self.p)]
            if self.learner_name in seats:
                return seats


@dataclass
class Job:
    job_id: int
    seed: int
    start: StartSpec
    seat_names: List[str]


class _Lane:
    """One pool of slots: its ``VecEnv``, the agents that play in it and the recording of its games."""

    def __init__(self, env, objs, slots: int, vector_records: bool):
        self.env, self.objs = env, objs
        self.owner = np.full((slots, 4), -1, np.int8)
        self.vec = SlotLog(slots) if vector_records else None
        self.builders: List[Optional[GameBuilder]] = [None] * slots
        self.fresh = [True] * slots        # next poll must carry new_game
        self.to_start: List[int] = []      # slots whose game ended in the last poll
        self.poll = None

    def start(self, slot: int, meta: dict, owner) -> None:
        self.owner[slot] = owner
        if self.vec is not None:
            self.vec.start(slot, meta)
        else:
            self.builders[slot] = GameBuilder(meta)
        self.fresh[slot] = True

    def next_poll(self) -> List[GameRecord]:
        """Poll the env and record what the last step did; the records of the games that ended."""
        p, vec, builders = self.env.poll(omniscient=True), self.vec, self.builders
        self.poll = p
        if vec is not None:
            vec.resolve(p["res_game"], p["res_seat"], p["res_outcome"])
        else:
            for k in range(len(p["res_game"])):
                slot = int(p["res_game"][k])
                if builders[slot] is None:
                    raise RuntimeError(f"slot {slot}: a resolution for a slot without a game")
                builders[slot].resolve(int(p["res_seat"][k]), int(p["res_outcome"][k]))
        ev_off = p["om_ev_offsets"]
        # every kyoku / outcome row is an event row of its own (start_kyoku, hora, ryukyoku): they cannot come alone
        if ((np.diff(p["om_ky_offsets"]) > 0) | (np.diff(p["om_oc_offsets"]) > 0))[np.diff(ev_off) == 0].any():
            raise RuntimeError("kyoku / outcome rows without event rows in a poll")
        if vec is not None:
            ev_slots = np.flatnonzero(np.diff(ev_off) > 0)
            if any(vec.meta[int(x)] is None for x in ev_slots):
                raise RuntimeError("events for a slot without a game")
            vec.add_events(p)
        else:
            for slot in np.flatnonzero(np.diff(ev_off) > 0):
                b = builders[slot]
                if b is None:
                    raise RuntimeError(f"slot {slot}: events for a slot without a game")
                b.add_events(p, int(slot))
        if not np.array_equal(np.asarray(p["new_game"]), np.array(self.fresh)):  # exactly the just-started slots
            raise RuntimeError("new_game flags do not match the games the runner started")
        self.fresh = [False] * len(self.fresh)
        self.to_start, done = [], []
        for slot in np.flatnonzero(p["done"]):
            done.append(vec.finish(int(slot), p["final_scores"][slot], p["final_ranks"][slot]) if vec is not None
                        else builders[slot].finish(p["final_scores"][slot], p["final_ranks"][slot]))
            builders[slot] = None
            self.owner[slot] = -1
            self.to_start.append(int(slot))
        return done


class SelfPlayRunner:
    """``run(n_games=..., max_seconds=...)`` -> list of ``GameRecord``; ``iter_games`` yields them as they finish.

    env_factory   ``f(n_slots, seed_schedule) -> VecEnv`` (``arena.default_env_factory(threads=4)``).
    learner       agent with ``name``-less poll protocol and a ``behaviour`` dict after ``act`` (``LearnerAgent``); it
                  plays every seat named `learner_name` (default "learner").
    opponents     {name: agent} for the other names the seat sampler may return.
    seat_sampler  ``f(rng) -> [name x4]`` (at least one learner seat); default ``MixtureSeatSampler(mixture)``.
    mixture       dict for the default sampler; default: the learner on all seats (pure self-play).
    start_sampler ``f(rng, seed) -> StartSpec``; default full games only.
    slots         concurrent games (at most `n_games` when that is given).
    vector_records  record with ``records.SlotLog`` (vectorised per poll, default) instead of one ``GameBuilder`` per game
                  (the per-row reference; both produce identical records).
    seed          base seed; game ``j`` (counting over the runner's life) draws seat names, seed and start from
                  ``default_rng([seed, j])``, independent of timing.
    lanes         split the slots into this many pools that take turns on the GPU (default 1). Every agent needs ``lane``
                  and ``submit`` for more than one (``ModelAgent`` with kv_cache has them); about 256 slots per lane.
    Games in flight when the budget (`n_games` started / `max_seconds` elapsed) is reached are played to the end, so every
    record is a complete game.
    """

    def __init__(self, env_factory: Callable, learner, opponents: Optional[Dict[str, object]] = None,
                 seat_sampler: Optional[Callable] = None, start_sampler: Optional[Callable] = None, slots: int = 256,
                 seed: int = 0, mixture: Optional[Dict[str, float]] = None, learner_name: str = LEARNER,
                 check_legal: bool = True, progress: bool = False,
                 vector_records: bool = True, lanes: int = 1):
        self.env_factory, self.learner, self.learner_name = env_factory, learner, learner_name
        self.opponents = dict(opponents or {})
        if learner_name in self.opponents:
            raise ValueError(f"opponent name {learner_name!r} is the learner's")
        self.names = [learner_name] + list(self.opponents)
        self.objs = [learner] + [self.opponents[n] for n in self.opponents]
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.seat_sampler = seat_sampler or MixtureSeatSampler(mixture or {learner_name: 1.0}, learner_name)
        self.start_sampler = start_sampler or StartSampler(p_full=1.0)
        self.slots, self.seed, self.check_legal, self.progress = int(slots), int(seed), check_legal, progress
        self.vector_records = vector_records
        self.lanes = int(lanes)
        if self.lanes < 1:
            raise ValueError("lanes must be >= 1")
        if self.lanes > 1:
            for n, a in zip(self.names, self.objs):
                if not (hasattr(a, "lane") and hasattr(a, "submit")):
                    raise ValueError(f"agent {n!r} cannot play in lanes (no lane() / submit())")
        self._job_counter = 0
        self._done: List[GameRecord] = []
        self.stats = self._new_stats()

    @staticmethod
    def _new_stats():
        return {"games": 0, "polls": 0, "decisions": 0, "learner_rows": 0, "learner_forced": 0, "seconds": 0.0,
                "agent_seconds": {}, "agent_decisions": {}, "starts": Counter(), "seat_names": Counter(),
                "learner_ranks": [0, 0, 0, 0], "preempted": 0, "aborted": 0}

    def pop_finished(self) -> List[GameRecord]:
        """Records finished since the last call (``iter_games`` / ``run`` already deliver them; this is for stepwise use)."""
        out, self._done = self._done, []
        return out

    def _job(self, j: int) -> Job:
        rng = np.random.default_rng([self.seed, j])
        seats = list(self.seat_sampler(rng))
        if len(seats) != 4 or any(n not in self.idx for n in seats):
            raise ValueError(f"seat sampler returned {seats}; known agents: {self.names}")
        if self.learner_name not in seats:
            raise ValueError(f"seat sampler returned no learner seat: {seats}")
        seed = int(rng.integers(1, 1 << 62))
        return Job(j, seed, self.start_sampler(rng, seed), seats)

    def run(self, n_games: Optional[int] = None, max_seconds: Optional[float] = None) -> List[GameRecord]:
        return list(self.iter_games(n_games, max_seconds))

    def iter_games(self, n_games: Optional[int] = None, max_seconds: Optional[float] = None) -> Iterator[GameRecord]:
        if n_games is None and max_seconds is None:
            raise ValueError("give n_games and / or max_seconds")
        slots = self.slots if n_games is None else max(1, min(self.slots, int(n_games)))
        first_job = self._job_counter
        jobs = [self._job(first_job + i) for i in range(slots)]
        self._job_counter += slots
        L = min(self.lanes, slots)
        lanes = []
        for l in range(L):  # lane l starts with jobs l, l + L, ...
            seeds = np.array([j.seed for j in jobs[l::L]], np.uint64)
            env = self.env_factory(len(seeds), seeds)
            if getattr(env, "seeds_remaining", 0) != 0:
                raise RuntimeError("the env must be built with exactly the given seeds (slots are refilled by the runner)")
            objs = self.objs if l == 0 else [a.lane(l) for a in self.objs]
            lanes.append(_Lane(env, objs, len(seeds), self.vector_records))
        for lane in lanes:
            for a in lane.objs:
                if hasattr(a, "reset"):
                    a.reset()
        self.env = lanes[0].env
        omni_agents = [getattr(a, "needs_omniscient", False) for a in self.objs]
        if not any(omni_agents):
            raise ValueError("recording needs omniscient polls: the learner must set needs_omniscient")
        st = self.stats
        for n in self.names:
            st["agent_seconds"].setdefault(n, 0.0)
            st["agent_decisions"].setdefault(n, 0)
        started = slots
        t0 = time.perf_counter()
        last = t0

        def begin(lane: _Lane, slot: int, job: Job, initial: bool = False):
            start_game(lane.env, slot, job.start, initial=initial)
            meta = {"game_id": job.job_id, "seed": job.seed, "start": job.start.to_json(),
                    "seat_names": list(job.seat_names),
                    "learner_seats": [s for s, n in enumerate(job.seat_names) if n == self.learner_name]}
            lane.start(slot, meta, [self.idx[n] for n in job.seat_names])
            st["starts"][job.start.kind] += 1
            for n in job.seat_names:
                st["seat_names"][n] += 1

        for l, lane in enumerate(lanes):
            for slot, job in enumerate(jobs[l::L]):
                begin(lane, slot, job, initial=True)

        def may_start() -> bool:
            if n_games is not None and started >= n_games:
                return False
            return max_seconds is None or time.perf_counter() - t0 < max_seconds

        def next_turn(lane: _Lane):
            """Poll `lane`, yield its finished games and let its agents start; True when it has nothing left to play."""
            for rec in lane.next_poll():
                self._account(rec)
                self._done.append(rec)
            st["polls"] += 1
            if self._done:
                done, self._done = self._done, []
                yield from done
            if lane.poll["all_done"] and not (lane.to_start and may_start()):
                return True
            if L > 1:
                for i, (name, a) in enumerate(zip(self.names, lane.objs)):
                    a.controlled = lane.owner == i
                    ts = time.perf_counter()
                    a.submit(lane.poll)
                    st["agent_seconds"][name] += time.perf_counter() - ts
            return False

        turns = deque()
        for lane in lanes:
            if not (yield from next_turn(lane)):
                turns.append(lane)
        while turns:
            lane = turns.popleft()
            p = lane.poll
            n = int(p["n_decisions"])
            exact = np.full(n, -1, np.int32)
            actions, row_owner = answer_poll(p, self.names, lane.objs, lane.owner.astype(np.int64),
                                             check_legal=self.check_legal, seconds=st["agent_seconds"],
                                             decisions=st["agent_decisions"], exact=exact)
            if n:
                beh = getattr(lane.objs[0], "behaviour", None)
                gi, se, mk, ks = p["game_idx"], p["seat"], p["mask"], p["kan_select"]
                lrows = np.flatnonzero(row_owner == 0)
                if len(lrows) and beh is None:
                    raise RuntimeError("the learner agent has no `behaviour` after act()")
                is_l = np.zeros(n, bool)
                is_l[lrows] = True
                if lane.vec is not None:
                    lane.vec.ask(gi, se, actions, mk, ks, is_l, beh)
                else:
                    for i in range(n):
                        row = None
                        if is_l[i]:
                            row = (beh["logp_heads"][i], beh["used"][i], float(beh["logp"][i]), float(beh["entropy"][i]),
                                   int(beh["version"][i]))
                        lane.builders[int(gi[i])].ask(int(se[i]), int(actions[i]), int(mk[i]), bool(ks[i]), row)
                st["decisions"] += n
                st["learner_rows"] += len(lrows)
                st["learner_forced"] += int(beh["forced"][lrows].sum()) if len(lrows) else 0
                self._ask_exact_kans(lane, p, actions, exact)
            if (exact >= 0).any():
                lane.env.step(actions, exact=exact)
            else:
                lane.env.step(actions)
            for slot in lane.to_start:
                if may_start():
                    job = self._job(self._job_counter)
                    self._job_counter += 1
                    started += 1
                    begin(lane, slot, job)
            if not (yield from next_turn(lane)):
                turns.append(lane)
            if self.progress and time.perf_counter() - last > 10:
                last = time.perf_counter()
                print(f"  {st['games']} games, {last - t0:.0f}s", flush=True)
        st["seconds"] += time.perf_counter() - t0

    @staticmethod
    def _ask_exact_kans(lane, p, actions, exact) -> None:
        """A kan answered exactly skips the engine's kan-select poll: record the select row it stands for, as if it had been
        asked (the shards and the tokenizers have one for every kan)."""
        rows = np.flatnonzero((np.asarray(exact) >= 0) & (np.asarray(actions) == 42) & ~np.asarray(p["kan_select"], bool))
        if not len(rows):
            return
        tiles, masks = np.zeros(len(rows), np.int16), np.zeros(len(rows), np.uint64)
        for k, i in enumerate(rows):
            lo, hi = p["leg_offsets"][i:i + 2]
            kinds = (np.asarray(p["leg_tile"][lo:hi]) // 4).astype(int)
            tiles[k] = kinds[exact[i]]
            for t in set(kinds[np.asarray(p["leg_idx"][lo:hi]) == 42].tolist()):
                masks[k] |= np.uint64(1 << t)
        gi, se = p["game_idx"][rows], p["seat"][rows]
        if lane.vec is not None:
            lane.vec.ask(gi, se, tiles, masks, np.ones(len(rows), bool))
        else:
            for g, s, t, m in zip(gi, se, tiles, masks):
                lane.builders[int(g)].ask(int(s), int(t), int(m), True, None)

    def _account(self, rec: GameRecord) -> None:
        st = self.stats
        st["games"] += 1
        st["preempted"] += rec.meta["n_preempted"]
        st["aborted"] += rec.meta["n_aborted"]
        for s in rec.learner_seats:
            st["learner_ranks"][rec.meta["final_ranks"][s] - 1] += 1

    def summary(self) -> dict:
        st = self.stats
        sec = max(st["seconds"], 1e-9)
        lr = st["learner_ranks"]
        n_l = max(sum(lr), 1)
        return {"games": st["games"], "seconds": st["seconds"], "polls": st["polls"], "decisions": st["decisions"],
                "learner_rows": st["learner_rows"], "learner_forced_rows": st["learner_forced"],
                "games_per_s": st["games"] / sec, "decisions_per_s": st["decisions"] / sec,
                "learner_rows_per_s": st["learner_rows"] / sec, "agent_seconds": dict(st["agent_seconds"]),
                "agent_decisions": dict(st["agent_decisions"]), "starts": dict(st["starts"]),
                "seat_names": dict(st["seat_names"]),
                "learner_seat_share": st["seat_names"].get(self.learner_name, 0) / max(sum(st["seat_names"].values()), 1),
                "learner_rank_counts": lr,
                "learner_avg_rank": sum((i + 1) * c for i, c in enumerate(lr)) / n_l,
                "preempted_windows": st["preempted"], "aborted_windows": st["aborted"]}
