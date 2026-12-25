# SPDX-License-Identifier: MIT
"""Discard what-if: roll a hand out many times after each candidate discard and compare the point results.

    from mjsim import simulate_discards
    ev = simulate_discards(hand="23456m34p678s115z", draw="7p", discards=["1z", "5z", "2m"],
                           seat=1, round="E2", dora_indicators=["4p"], n_sims=200)
    # ev[i] = mean point change of `seat` over the round after discarding discards[i]

How a simulation is set up
--------------------------
Every simulation is one ``riichienv_ext.VecEnv`` slot started with ``start_game_from_round`` from a wall built here:
our seat's haipai is `hand`, the live-wall tile our seat draws next is `draw`, the first dora indicator is the given
one, and everything else (the other three hands, the rest of the live wall, rinshan, kan dora, ura dora) is a random
permutation of the remaining tiles, drawn fresh for each simulation. With ``common_walls=True`` (default) simulation
``n`` uses the same random wall for every discard (common random numbers: the comparison between discards is not
blurred by different deals); each simulation still gets its own wall.

The engine deals a round from its start, and the seats before ours in turn order play their first turns normally
(the model plays them; they may also call). The wall alone makes our draw exactly `draw`: simulations run with the
fork's ``GameRule.stable_wall``, where every seat draws from its own queue of the live wall, so the other seats' calls
never change which tile a seat draws. Our own seat declines every call or ron it is offered before its decision, so
the hand stays exactly `hand`. If the round ends before our decision (a win or an abortive draw before our first
turn), that wall is replaced by a fresh one and the simulation is run again (``DiscardSimResult.rerolls`` counts them;
with ``common_walls`` the replacement is shared by every discard that hit the same wall). Our decision is always the
first go-around, so a riichi there is a double riichi.

At our decision the chosen discard is played; from then on `model` (default ``"miai"``, any ``mjagents`` agent) plays
all four seats, our seat included, until the round ends (``end_kyoku``). The result per simulation is our seat's
point change over that round: outcome deltas (hora / ryukyoku, honba and riichi sticks included) minus 1000 per riichi
of ours. The slot then starts the next simulation; slots without work play on with random moves (cheap, no network).

Limits: one dora indicator (a round dealt from its start shows exactly one; more need kans, i.e. a mid-round resume
from events that the VecEnv does not expose), our first turn of the round only (no melds or rivers of our own),
4-player red-five rules (``game_mode``).
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from .tiles import TileAllocator, TileSpec, id_name, parse_tile, parse_tiles, tile_name

WINDS = "ESWN"
LIVE = 70
A_PASS = 45
# mjagents.stream event types
T_START_KYOKU, T_REACH_ACC, T_HORA, T_RYUKYOKU, T_END_KYOKU = 1, 11, 12, 13, 14
DISCARD_BITS = (1 << 37) - 1
AT_DISCARD = 0   # riichienv ActionType.DISCARD (the poll's leg_type)


def parse_round(round_) -> tuple:
    """``"E1"`` / ``"S3"`` / ``(bakaze 0-3, kyoku 1-4)`` -> (bakaze, kyoku)."""
    if isinstance(round_, str):
        s = round_.strip().upper()
        if len(s) != 2 or s[0] not in WINDS or s[1] not in "1234":
            raise ValueError(f"round must look like 'E1'..'N4', got {round_!r}")
        return WINDS.index(s[0]), int(s[1])
    b, k = round_
    if not (0 <= b < 4 and 1 <= k <= 4):
        raise ValueError(f"round needs bakaze 0-3 and kyoku 1-4, got {round_!r}")
    return int(b), int(k)


@dataclass
class Position:
    """The decision to simulate: our 13-tile `hand`, the tile `draw` drawn into it, our absolute `seat` (0-3; the dealer is
    seat ``kyoku - 1``), the round, the visible dora indicator and the scores."""
    hand: TileSpec
    draw: TileSpec
    seat: int
    round: Union[str, tuple] = "E1"
    dora_indicators: Union[TileSpec, None] = None
    honba: int = 0
    kyotaku: int = 0
    scores: Optional[Sequence[int]] = None

    def __post_init__(self):
        self.bakaze, self.kyoku = parse_round(self.round)
        self.oya = self.kyoku - 1
        if not 0 <= self.seat < 4:
            raise ValueError(f"seat must be 0-3, got {self.seat}")
        self.hand_tiles = parse_tiles(self.hand)
        if len(self.hand_tiles) != 13:
            raise ValueError(f"hand needs 13 tiles (the drawn tile separately), got {len(self.hand_tiles)}")
        self.drawn_tile = parse_tile(self.draw)
        inds = [] if self.dora_indicators is None else parse_tiles(self.dora_indicators)
        if len(inds) > 1:
            raise ValueError("only one dora indicator is supported: a round dealt from its start shows one, more "
                             "need kans (a mid-round resume, which the VecEnv does not expose)")
        self.dora_tiles = inds
        self.scores = [25000] * 4 if self.scores is None else [int(x) for x in self.scores]
        if len(self.scores) != 4:
            raise ValueError("scores needs 4 values (absolute seats)")
        # seats before ours in turn order; also the index of our first draw in the live wall (plain draw order, which
        # the stable wall turns into our seat's queue: live[d] belongs to seat (oya + d % 4) % 4)
        self.offset = (self.seat - self.oya) % 4


class WallMaker:
    """Physical ids of the fixed tiles of a `Position` and random walls around them."""

    def __init__(self, pos: Position):
        self.pos = pos
        alloc = TileAllocator()       # every VecEnv game mode has red fives
        self.hand_ids = alloc.take_all(pos.hand_tiles)
        self.drawn_id = alloc.take(*pos.drawn_tile)
        self.dora_ids = alloc.take_all(pos.dora_tiles)
        self.free = np.array(alloc.remaining(), np.int64)

    def discard_id(self, spec: TileSpec) -> int:
        """The physical id our seat discards for `spec`: the drawn tile if it is that tile (tsumogiri), else a copy of
        it from the hand."""
        kind, red = parse_tile(spec)
        d = self.drawn_id
        if d // 4 == kind and (d in (16, 52, 88)) == red:
            return d
        for t in self.hand_ids:
            if t // 4 == kind and (t in (16, 52, 88)) == red:
                return t
        raise ValueError(f"discard {tile_name(kind, red)} is not in the hand or the drawn tile")

    def layout(self, rng: np.random.Generator) -> dict:
        pos = self.pos
        pool = list(rng.permutation(self.free))
        live: List[Optional[int]] = [None] * LIVE
        live[pos.offset] = self.drawn_id
        haipai = []   # haipai[j] = seat (oya + j) % 4
        for s in range(4):
            haipai.append(list(self.hand_ids) if s == pos.offset else [pool.pop() for _ in range(13)])
        for j in range(LIVE):
            if live[j] is None:
                live[j] = pool.pop()
        rinshan = [pool.pop() for _ in range(4)]
        dora = list(self.dora_ids) + [pool.pop() for _ in range(5 - len(self.dora_ids))]
        ura = [pool.pop() for _ in range(5)]
        assert not pool
        return {"haipai": haipai, "live": [int(t) for t in live], "rinshan": [int(t) for t in rinshan],
                "dora_ind": [int(t) for t in dora], "ura_ind": [int(t) for t in ura]}


@dataclass
class DiscardSimResult:
    discards: List[str]
    deltas: np.ndarray        # int32 [n_discards, n_sims]: our point change over the round
    won: np.ndarray           # bool [n_discards, n_sims]: we won (tsumo or ron)
    dealt_in: np.ndarray      # bool: another seat won by ron off us
    exhaustive: np.ndarray    # bool: the round ended in a draw (ryukyoku)
    seconds: float = 0.0
    rerolls: int = 0          # walls replaced because the round ended before our decision
    agent_stats: Dict = field(default_factory=dict)

    @property
    def mean(self) -> np.ndarray:
        return self.deltas.mean(axis=1)

    @property
    def stderr(self) -> np.ndarray:
        n = self.deltas.shape[1]
        return self.deltas.std(axis=1, ddof=1) / np.sqrt(n) if n > 1 else np.full(len(self.discards), np.nan)

    def paired_stderr(self, ref: int = 0) -> np.ndarray:
        """Standard error of ``mean - mean[ref]`` with the walls paired (valid with ``common_walls=True``)."""
        diff = self.deltas - self.deltas[ref]
        n = diff.shape[1]
        return diff.std(axis=1, ddof=1) / np.sqrt(n) if n > 1 else np.full(len(self.discards), np.nan)

    def table(self) -> str:
        se = self.stderr
        rows = [f"{'discard':>8} {'mean':>9} {'stderr':>8} {'win%':>6} {'dealin%':>8} {'draw%':>6}"]
        for i, d in enumerate(self.discards):
            rows.append(f"{d:>8} {self.mean[i]:>9.1f} {se[i]:>8.1f} {100 * self.won[i].mean():>6.1f} "
                        f"{100 * self.dealt_in[i].mean():>8.1f} {100 * self.exhaustive[i].mean():>6.1f}")
        return "\n".join(rows)


class _Slot:
    __slots__ = ("job", "attempt", "prefix", "delta", "won", "dealt_in", "draw")

    def __init__(self):
        self.job = -1      # job index, -1 = no work (random play)

    def start(self, job: int, attempt: int):
        self.job, self.attempt, self.prefix = job, attempt, True   # prefix: our decision has not come yet
        self.delta, self.won, self.dealt_in, self.draw = 0, False, False, False


def stable_rule(rule=None) -> dict:
    """`rule` (None / "tenhou" / "mjsoul" / dict of ``GameRule`` fields / ``riichienv.GameRule``) as a dict of
    ``GameRule`` fields for ``VecEnv``, with ``stable_wall`` on."""
    from riichienv import GameRule

    if isinstance(rule, dict):
        known = {k for k in dir(GameRule) if not k.startswith("_") and not callable(getattr(GameRule, k))}
        if set(rule) - known:
            raise ValueError(f"unknown GameRule fields: {sorted(set(rule) - known)}")
        out = dict(rule)
    else:
        base = GameRule.default_tenhou() if rule is None or rule == "tenhou" else (
            GameRule.default_mjsoul() if rule == "mjsoul" else rule)
        if isinstance(base, str):
            raise ValueError(f"unknown rule preset {rule!r}")
        out = {k: getattr(base, k) for k in dir(base)
               if not k.startswith("_") and isinstance(getattr(base, k), bool)}
    out["stable_wall"] = True
    return out


def default_device() -> str:
    """"cuda" when torch sees a GPU, else "cpu"."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _make_agent(model, model_kwargs):
    """An agent object as is; an agent name through ``mjagents.load_agent``, with ``device`` set to CUDA if available
    (``default_device``) unless `model_kwargs` gives one, for factories that take a ``device`` argument."""
    if not isinstance(model, str):
        return model
    import inspect

    from mjagents import load_agent
    from mjagents.registry import factory

    kw = dict(model_kwargs or {})
    if "device" not in kw:
        if "device" in inspect.signature(factory(model)).parameters:
            kw["device"] = default_device()
    return load_agent(model, **kw)


def run_discard_simulation(hand: TileSpec, draw: TileSpec, discards: Sequence[TileSpec], seat: int,
                           round: Union[str, tuple] = "E1", dora_indicators: Optional[TileSpec] = None,
                           n_sims: int = 100, model="miai", model_kwargs: Optional[dict] = None, *, honba: int = 0,
                           kyotaku: int = 0, scores: Optional[Sequence[int]] = None,
                           common_walls: bool = True, seed: Optional[int] = None, slots: Optional[int] = None,
                           threads: Optional[int] = None, rule=None, game_mode: str = "4p-red-half",
                           progress: bool = False, max_rerolls: int = 50) -> DiscardSimResult:
    """Simulate `n_sims` rounds per discard in `discards`; see the module docstring. `model`: an ``mjagents`` agent
    name (``load_agent(model, **model_kwargs)``; ``device`` defaults to "cuda" when available, else "cpu") or an agent
    object. `slots`: games run at once (default ``min(jobs, 256)``). `seed`: walls (None = fresh entropy). `rule`:
    see ``stable_rule`` (``stable_wall`` is always switched on). `max_rerolls`: per simulation."""
    import riichienv_ext as X

    pos = Position(hand, draw, seat, round, dora_indicators, honba, kyotaku, scores)
    if not discards:
        raise ValueError("discards is empty")
    if n_sims < 1:
        raise ValueError("n_sims must be >= 1")
    if slots is not None and slots < 1:
        raise ValueError("slots must be >= 1")
    maker = WallMaker(pos)
    targets = [maker.discard_id(d) for d in discards]
    names = [id_name(t) for t in targets]
    D, N = len(targets), int(n_sims)
    entropy = np.random.SeedSequence(seed).entropy
    rng = np.random.default_rng(entropy)      # slots without work only

    def wall_of(job: int, attempt: int) -> dict:
        """The wall of a job's `attempt` (> 0: a replacement). It depends on nothing else, so not on `slots` or the model."""
        return maker.layout(np.random.default_rng([entropy, job % N if common_walls else job, attempt]))

    agent = _make_agent(model, model_kwargs)
    if hasattr(agent, "reset"):
        agent.reset()
    omni = bool(getattr(agent, "needs_omniscient", False))
    n_jobs = D * N
    S = min(int(slots or 256), n_jobs)
    env = X.VecEnv(S, np.zeros(0, np.uint64), rule=stable_rule(rule), threads=threads, game_mode=game_mode)
    queue = deque((job, 0) for job in range(n_jobs))
    state = [_Slot() for _ in range(S)]
    deltas = np.zeros((D, N), np.int32)
    won, dealt, draw = (np.zeros((D, N), bool) for _ in range(3))
    done = rerolls = 0

    def start(g: int):
        if not queue:
            state[g].job = -1
            return
        job, attempt = queue.popleft()
        state[g].start(job, attempt)
        env.start_game_from_round(g, wall_of(job, attempt), pos.scores, pos.bakaze, pos.oya, pos.honba, pos.kyotaku,
                                  seed=job)

    for g in range(S):
        start(g)
    seat_ = pos.seat
    t0 = last = time.perf_counter()
    while done < n_jobs:
        p = env.poll(omniscient=True) if omni else env.poll()
        # 1. round ends (our seat's stream)
        finished = []
        evo, oco = p["ev_offsets"], p["oc_offsets"]
        et, ea, eg, ocd = p["ev_type"], p["ev_actor"], p["ev_target"], p["oc_deltas"]
        for g, st in enumerate(state):
            if st.job < 0:
                continue
            k = 4 * g + seat_
            oi = int(oco[k])
            for r in range(int(evo[k]), int(evo[k + 1])):
                t = et[r]
                if t == T_REACH_ACC and ea[r] == seat_:
                    st.delta -= 1000
                elif t == T_HORA or t == T_RYUKYOKU:
                    st.delta += int(ocd[oi][seat_])
                    if t == T_HORA:
                        st.won |= int(ea[r]) == seat_
                        st.dealt_in |= int(eg[r]) == seat_ and int(ea[r]) != seat_
                    else:
                        st.draw = True
                    oi += 1
                elif t == T_END_KYOKU:
                    finished.append(g)
                    if st.prefix:    # the round ended before our decision: run it again on a new wall
                        if st.attempt >= max_rerolls:
                            raise RuntimeError(f"simulation {st.job}: the round ended before our decision on "
                                               f"{st.attempt + 1} walls in a row")
                        queue.appendleft((st.job, st.attempt + 1))
                        rerolls += 1
                        st.job = -1
                        break
                    d, j = divmod(st.job, N)   # job = discard * N + simulation
                    deltas[d, j], won[d, j], dealt[d, j], draw[d, j] = st.delta, st.won, st.dealt_in, st.draw
                    done += 1
                    st.job = -1
                    break
        if done >= n_jobs:
            break
        # 2. answers: the model for slots with work, random moves elsewhere, our seat forced until its decision
        n = int(p["n_decisions"])
        ctrl = np.zeros((S, 4), bool)
        ctrl[[g for g, st in enumerate(state) if st.job >= 0]] = True
        agent.controlled = ctrl
        actions = np.asarray(agent.act(p)).astype(np.int16)
        ex = getattr(agent, "exact", None)
        exact = np.full(n, -1, np.int32) if ex is None else np.array(ex, np.int32)
        gi, se = p["game_idx"], p["seat"]
        mine = ctrl[gi, se] if n else np.zeros(0, bool)
        if n and not mine.all():
            rnd = env.random_actions(int(rng.integers(1 << 63)))
            actions[~mine] = rnd[~mine]
            exact[~mine] = -1
        _force_ours(p, state, pos, targets, N, maker.drawn_id, actions, exact)
        if hasattr(agent, "commit"):
            agent.commit(actions)
        env.step(actions, exact=exact)
        for g in finished:
            start(g)
        if progress and time.perf_counter() - last > 10:
            last = time.perf_counter()
            print(f"[mjsim] {done}/{n_jobs} simulations, {last - t0:.0f} s", flush=True)
    stats = dict(getattr(agent, "stats", {}) or {})
    if agent is not model and hasattr(agent, "close"):
        agent.close()
    return DiscardSimResult(names, deltas, won, dealt, draw, time.perf_counter() - t0, rerolls, stats)


def simulate_discards(hand: TileSpec, draw: TileSpec, discards: Sequence[TileSpec], seat: int,
                      round: Union[str, tuple] = "E1", dora_indicators: Optional[TileSpec] = None, n_sims: int = 100,
                      model="miai", model_kwargs: Optional[dict] = None, **kw) -> np.ndarray:
    """float64[len(discards)]: our seat's mean point change over the round after each discard. Arguments as in
    ``run_discard_simulation`` (which also returns the per-simulation deltas, win / deal-in rates and standard errors)."""
    return run_discard_simulation(hand, draw, discards, seat, round, dora_indicators, n_sims, model, model_kwargs,
                                  **kw).mean


def _force_ours(p, state, pos: Position, targets, n_sims: int, drawn_id: int, actions, exact):
    """Our seat's rows until its decision: decline every call / ron, then play the simulation's discard exactly. The
    other seats are left to the model."""
    n = int(p["n_decisions"])
    if not n:
        return
    gi, se, masks = p["game_idx"], p["seat"], p["mask"]
    bounds, ltype, ltile, lts, lidx = p["leg_offsets"], p["leg_type"], p["leg_tile"], p["leg_tsumogiri"], p["leg_idx"]
    for i in np.flatnonzero(se == pos.seat):
        st = state[int(gi[i])]
        if st.job < 0 or not st.prefix:
            continue
        if not int(masks[i]) & DISCARD_BITS:     # a call / ron window before our turn: decline
            actions[i], exact[i] = A_PASS, -1
            continue
        lo, hi = int(bounds[i]), int(bounds[i + 1])
        drawn = next((j for j in range(lo, hi) if ltype[j] == AT_DISCARD and lts[j]), None)
        if drawn is None or int(ltile[drawn]) != drawn_id:
            got = "nothing" if drawn is None else id_name(int(ltile[drawn]))
            raise RuntimeError(f"simulation {st.job}: our draw is {got}, expected {id_name(drawn_id)} "
                               "(is GameRule.stable_wall reaching the engine?)")
        want = targets[st.job // n_sims]
        e = next((j for j in range(lo, hi) if ltype[j] == AT_DISCARD and int(ltile[j]) == want), None)
        if e is None:
            raise RuntimeError(f"simulation {st.job}: discard {id_name(want)} is not legal")
        actions[i], exact[i] = lidx[e], e - lo
        st.prefix = False
