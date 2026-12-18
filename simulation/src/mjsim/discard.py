# SPDX-License-Identifier: MIT
"""Discard what-if: roll a hand out many times after each candidate discard and compare the point results.

    from mjsim import simulate_discards
    ev = simulate_discards(hand="23456m34p678s1155z", draw="7p", discards=["1z", "5z", "2m"],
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

The engine deals a round from its start, so the seats before ours in turn order (and, with ``turn > 0``, whole
go-arounds before that) play a scripted *prefix*: every draw is discarded straight away (tsumogiri) and every call,
ron, tsumo or kyuushu offered in the prefix is declined. Hands stay exactly as dealt, our draw is exactly `draw`, and
the rivers hold random tiles (our own prefix discards avoid every tile kind that could be a wait of our hand, so we are
not in furiten from our own river). ``turn = 0`` is the first go-around, where a riichi is a double riichi and a
complete hand a chiihou/tenhou; ``turn >= 1`` avoids those first-turn effects.

At our decision the chosen discard is played; from then on `model` (default ``"miai"``, any ``mjagents`` agent) plays
all four seats, our seat included, until the round ends (``end_kyoku``). The result per simulation is our seat's
point change over that round: outcome deltas (hora / ryukyoku, honba and riichi sticks included) minus 1000 per riichi
of ours. The slot then starts the next simulation; slots without work play on with random moves (cheap, no network).

Limits: one dora indicator (a round dealt from its start shows exactly one; more need kans, i.e. a mid-round resume
from events that the VecEnv does not expose), no melds or rivers of our own, 4-player red-five rules (``game_mode``).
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


def wait_kinds(kinds: Sequence[int]) -> set:
    """Tile kinds that could be a wait of a hand made of `kinds` (same kind, or within two in the same suit; all
    terminals and honors when the hand leans towards kokushi)."""
    out = set()
    for k in set(kinds):
        out.add(k)
        if k < 27:
            for j in range(max(k - 2, k // 9 * 9), min(k + 2, k // 9 * 9 + 8) + 1):
                out.add(j)
    yao = {0, 8, 9, 17, 18, 26, *range(27, 34)}
    if len(yao & set(kinds)) >= 8:
        out |= yao
    return out


@dataclass
class Position:
    """The decision to simulate: our 13-tile `hand`, the tile `draw` drawn into it, our absolute `seat` (0-3; the dealer is
    seat ``kyoku - 1``), the round, the visible dora indicator and the scores. `turn`: how many discards our seat has
    already made (scripted, see the module docstring)."""
    hand: TileSpec
    draw: TileSpec
    seat: int
    round: Union[str, tuple] = "E1"
    dora_indicators: Union[TileSpec, None] = None
    honba: int = 0
    kyotaku: int = 0
    scores: Optional[Sequence[int]] = None
    turn: int = 0

    def __post_init__(self):
        self.bakaze, self.kyoku = parse_round(self.round)
        self.oya = self.kyoku - 1
        if not 0 <= self.seat < 4:
            raise ValueError(f"seat must be 0-3, got {self.seat}")
        self.hand_tiles = parse_tiles(self.hand)
        if len(self.hand_tiles) != 13:
            raise ValueError(f"hand needs 13 tiles (the drawn tile separately), got {len(self.hand_tiles)}")
        self.drawn_tile = parse_tile(self.draw) if isinstance(self.draw, str) else parse_tiles(self.draw)[0]
        inds = [] if self.dora_indicators is None else parse_tiles(self.dora_indicators)
        if len(inds) > 1:
            raise ValueError("only one dora indicator is supported: a round dealt from its start shows one, more "
                             "need kans (a mid-round resume, which the VecEnv does not expose)")
        self.dora_tiles = inds
        self.scores = [25000] * 4 if self.scores is None else [int(x) for x in self.scores]
        if len(self.scores) != 4:
            raise ValueError("scores needs 4 values (absolute seats)")
        self.offset = (self.seat - self.oya) % 4   # draws before our first one in a go-around
        self.draw_pos = 4 * self.turn + self.offset  # index of our draw in the live wall
        if not 0 <= self.turn or self.draw_pos >= LIVE - 4:
            raise ValueError(f"turn {self.turn} is out of range")


class WallMaker:
    """Physical ids of the fixed tiles of a `Position` and random walls around them."""

    def __init__(self, pos: Position, red_fives: bool = True):
        self.pos = pos
        alloc = TileAllocator(red_fives)
        self.hand_ids = alloc.take_all(pos.hand_tiles)
        self.drawn_id = alloc.take(*pos.drawn_tile)
        self.dora_ids = alloc.take_all(pos.dora_tiles)
        self.free = np.array(alloc.remaining(), np.int64)
        kinds = [t // 4 for t in self.hand_ids + [self.drawn_id]]
        self.unsafe = wait_kinds(kinds)
        d = pos.offset
        self.our_prefix = [d + 4 * t for t in range(pos.turn)]

    def discard_id(self, spec: TileSpec) -> int:
        """The physical id our seat discards for `spec`: the drawn tile if it is that tile (tsumogiri), else a copy of
        it from the hand."""
        kind, red = parse_tile(spec) if isinstance(spec, str) else parse_tiles(spec)[0]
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
        live[pos.draw_pos] = self.drawn_id
        for j in self.our_prefix:   # our own river: nothing that could be a wait
            k = next((i for i, t in enumerate(pool) if t // 4 not in self.unsafe), None)
            if k is None:
                raise ValueError("no safe tiles left for our prefix discards")
            live[j] = pool.pop(k)
        haipai = []   # haipai[j] = seat (oya + j) % 4
        for s in range(4):
            haipai.append(list(self.hand_ids) if s == pos.offset else [pool.pop() for _ in range(13)])
        for j in range(LIVE):
            if live[j] is None:
                live[j] = pool.pop()
        if pos.turn >= 1:   # no four-winds abort in the scripted first go-around
            first = [live[j] // 4 for j in range(4)]
            if first[0] in range(27, 31) and len(set(first)) == 1:
                fix = next(j for j in range(4) if j not in self.our_prefix)
                swap = next(j for j in range(pos.draw_pos + 1, LIVE) if not 27 <= live[j] // 4 <= 30)
                live[fix], live[swap] = live[swap], live[fix]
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
    __slots__ = ("job", "prefix", "own_turns", "delta", "won", "dealt_in", "draw")

    def __init__(self):
        self.job = -1      # job index, -1 = no work (random play)

    def start(self, job: int):
        self.job, self.prefix, self.own_turns = job, True, 0
        self.delta, self.won, self.dealt_in, self.draw = 0, False, False, False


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
        params = inspect.signature(factory(model)).parameters
        if "device" in params or any(p.kind is p.VAR_KEYWORD for p in params.values()):
            kw["device"] = default_device()
    return load_agent(model, **kw)


def run_discard_simulation(hand: TileSpec, draw: TileSpec, discards: Sequence[TileSpec], seat: int,
                           round: Union[str, tuple] = "E1", dora_indicators: Optional[TileSpec] = None,
                           n_sims: int = 100, model="miai", model_kwargs: Optional[dict] = None, *, honba: int = 0,
                           kyotaku: int = 0, scores: Optional[Sequence[int]] = None, turn: int = 0,
                           common_walls: bool = True, seed: Optional[int] = None, slots: Optional[int] = None,
                           threads: Optional[int] = None, rule=None, game_mode: str = "4p-red-half",
                           progress: bool = False) -> DiscardSimResult:
    """Simulate `n_sims` rounds per discard in `discards`; see the module docstring. `model`: an ``mjagents`` agent
    name (``load_agent(model, **model_kwargs)``; ``device`` defaults to "cuda" when available, else "cpu") or an agent
    object. `slots`: games run at once (default
    ``min(jobs, 256)``). `seed`: walls (None = fresh entropy)."""
    import riichienv_ext as X

    pos = Position(hand, draw, seat, round, dora_indicators, honba, kyotaku, scores, turn)
    if not discards:
        raise ValueError("discards is empty")
    if n_sims < 1:
        raise ValueError("n_sims must be >= 1")
    maker = WallMaker(pos, red_fives="red" in game_mode)
    targets = [maker.discard_id(d) for d in discards]
    names = [id_name(t) for t in targets]
    D, N = len(targets), int(n_sims)
    rng = np.random.default_rng(seed)
    if common_walls:
        walls = [maker.layout(rng) for _ in range(N)]
        wall_of = lambda job: walls[job % N]  # noqa: E731
    else:
        walls = [maker.layout(rng) for _ in range(D * N)]
        wall_of = lambda job: walls[job]  # noqa: E731

    agent = _make_agent(model, model_kwargs)
    if hasattr(agent, "reset"):
        agent.reset()
    omni = bool(getattr(agent, "needs_omniscient", False))
    n_jobs = D * N
    S = min(int(slots or 256), n_jobs)
    env = X.VecEnv(S, np.zeros(0, np.uint64), rule=rule, threads=threads, game_mode=game_mode)
    queue = deque(range(n_jobs))
    state = [_Slot() for _ in range(S)]
    deltas = np.zeros((D, N), np.int32)
    won, dealt, draw = (np.zeros((D, N), bool) for _ in range(3))
    done = 0

    def start(g: int):
        if not queue:
            state[g].job = -1
            return
        job = queue.popleft()
        state[g].start(job)
        env.start_game_from_round(g, wall_of(job), pos.scores, pos.bakaze, pos.oya, pos.honba, pos.kyotaku,
                                  seed=int(rng.integers(1 << 63)))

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
                    d, j = divmod(st.job, N)   # job = discard * N + simulation
                    deltas[d, j], won[d, j], dealt[d, j], draw[d, j] = st.delta, st.won, st.dealt_in, st.draw
                    done += 1
                    finished.append(g)
                    st.job = -1
                    break
        if done >= n_jobs:
            break
        # 2. answers: the model for slots with work, random moves elsewhere, scripted rows on top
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
        _script(p, state, pos, targets, N, maker.drawn_id, actions, exact)
        env.step(actions, exact=exact)
        for g in finished:
            start(g)
        if progress and time.perf_counter() - last > 10:
            last = time.perf_counter()
            print(f"[mjsim] {done}/{n_jobs} simulations, {last - t0:.0f} s", flush=True)
    return DiscardSimResult(names, deltas, won, dealt, draw, time.perf_counter() - t0,
                            dict(getattr(agent, "stats", {}) or {}))


def simulate_discards(hand: TileSpec, draw: TileSpec, discards: Sequence[TileSpec], seat: int,
                      round: Union[str, tuple] = "E1", dora_indicators: Optional[TileSpec] = None, n_sims: int = 100,
                      model="miai", model_kwargs: Optional[dict] = None, **kw) -> np.ndarray:
    """float64[len(discards)]: our seat's mean point change over the round after each discard. Arguments as in
    ``run_discard_simulation`` (which also returns the per-simulation deltas, win / deal-in rates and standard errors)."""
    return run_discard_simulation(hand, draw, discards, seat, round, dora_indicators, n_sims, model, model_kwargs,
                                  **kw).mean


def _script(p, state, pos: Position, targets, n_sims: int, drawn_id: int, actions, exact):
    """Overwrite the answers of slots still in the prefix: tsumogiri / decline everything, then our forced discard."""
    n = int(p["n_decisions"])
    if not n:
        return
    gi, se, masks = p["game_idx"], p["seat"], p["mask"]
    bounds, ltype, ltile, lts, lidx = p["leg_offsets"], p["leg_type"], p["leg_tile"], p["leg_tsumogiri"], p["leg_idx"]
    for i in range(n):
        st = state[int(gi[i])]
        if st.job < 0 or not st.prefix:
            continue
        s, lo, hi = int(se[i]), int(bounds[i]), int(bounds[i + 1])
        if not int(masks[i]) & DISCARD_BITS:     # a call / ron window: decline
            actions[i], exact[i] = A_PASS, -1
            continue
        drawn = next((j for j in range(lo, hi) if ltype[j] == AT_DISCARD and lts[j]), None)
        if drawn is None:
            raise RuntimeError(f"simulation {st.job}: seat {s} has no drawn tile in the scripted prefix")
        if s == pos.seat and st.own_turns == pos.turn:
            if int(ltile[drawn]) != drawn_id:
                raise RuntimeError(f"simulation {st.job}: our draw is {id_name(int(ltile[drawn]))}, expected "
                                   f"{id_name(drawn_id)} (the scripted prefix went off course)")
            want = targets[st.job // n_sims]
            e = next((j for j in range(lo, hi) if ltype[j] == AT_DISCARD and int(ltile[j]) == want), None)
            if e is None:
                raise RuntimeError(f"simulation {st.job}: discard {id_name(want)} is not legal")
            actions[i], exact[i] = lidx[e], e - lo
            st.prefix = False
            continue
        actions[i], exact[i] = lidx[drawn], drawn - lo
        if s == pos.seat:
            st.own_turns += 1
