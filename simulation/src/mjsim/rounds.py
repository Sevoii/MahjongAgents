# SPDX-License-Identifier: MIT
"""Play one round many times from given starting conditions with one bot in all four seats.

    python -m mjsim.rounds epsilon_prism --round S3 --scores 32000 18000 27000 23000 --honba 1 \\
        --hand 2=234567m345p678s5z --draw 2=5z --dora 4p --out runs/s3.csv

Everything not given (other hands, missing tiles of a partial hand, the rest of the wall, ura dora) is shuffled anew for
every simulation. Seats are absolute (0-3); the dealer is seat ``kyoku - 1``. Simulation ``n`` depends only on
``(seed, n)``, so two bots run with the same seed and conditions are compared on the same walls.

``--discard 3=9p`` forces seat 3's first discard, ``3=9p1z`` its first two; ``3=9p,5m`` plays each choice on the same
walls and compares them. Until its forced discards are made, a seat declines every call and win and does not riichi, so
its hand stays as given; then the bot takes over. Rounds that end before that (another seat wins first) still count.

Rounds run with the fork's ``GameRule.stable_wall`` (every seat draws from its own queue), so ``--draw`` tiles reach
their seat whatever calls are made. A point change covers the whole round: win / draw payments, honba, riichi sticks
won, minus 1000 per accepted riichi. When the game ends on the round (all-last, a bust), sticks left on the table are not
credited to the top seat.
"""
from __future__ import annotations

import argparse
import ast
import csv
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from .discard import (A_PASS, AT_DISCARD, DISCARD_BITS, LIVE, T_END_KYOKU, T_HORA, T_REACH_ACC, T_RYUKYOKU, WINDS,
                      _make_agent, parse_round, stable_rule)
from .tiles import RED_IDS, TileAllocator, TileSpec, parse_tiles, tile_name

T_TSUMO = 2


@dataclass
class StartConditions:
    """The start of a round. `hands[seat]`: up to 13 tiles (the rest is random). `draws[seat]`: that seat's first
    draws, in order. `dora_indicator`: the first indicator (None = random). `discards[seat]`: that seat's forced first
    discards, in order; each must be in its given hand and draws by then."""
    round: Union[str, tuple] = "E1"
    honba: int = 0
    kyotaku: int = 0
    scores: Sequence[int] = (25000,) * 4
    hands: Dict[int, TileSpec] = field(default_factory=dict)
    draws: Dict[int, TileSpec] = field(default_factory=dict)
    dora_indicator: Optional[TileSpec] = None
    discards: Dict[int, TileSpec] = field(default_factory=dict)

    def __post_init__(self):
        self.bakaze, kyoku = parse_round(self.round)
        self.oya = kyoku - 1
        self.scores = [int(x) for x in self.scores]
        if len(self.scores) != 4:
            raise ValueError("scores needs 4 values (seats 0-3)")
        if not 0 <= self.honba <= 255 or self.kyotaku < 0:
            raise ValueError("honba must be 0-255 and kyotaku >= 0")
        for seat in (*self.hands, *self.draws, *self.discards):
            if seat not in range(4):
                raise ValueError(f"seat must be 0-3, got {seat}")
        alloc = TileAllocator()
        self.hand_ids = {s: alloc.take_all(parse_tiles(h)) for s, h in self.hands.items()}
        self.draw_ids = {s: alloc.take_all(parse_tiles(d)) for s, d in self.draws.items()}
        self.dora_ids = [] if self.dora_indicator is None else alloc.take_all(parse_tiles(self.dora_indicator))
        for s, h in self.hand_ids.items():
            if len(h) > 13:
                raise ValueError(f"seat {s}: a hand has at most 13 tiles, got {len(h)} (put drawn tiles in draws)")
        for s, d in self.draw_ids.items():
            if (s - self.oya) % 4 + 4 * (len(d) - 1) >= LIVE:
                raise ValueError(f"seat {s}: more draws than the live wall holds")
        if len(self.dora_ids) > 1:
            raise ValueError("a round starts with one dora indicator")
        self.forced = {s: parse_tiles(d) for s, d in self.discards.items()}
        for s, tiles in self.forced.items():
            held = parse_tiles(self.hands.get(s, ()))
            draws = parse_tiles(self.draws.get(s, ()))
            for i, t in enumerate(tiles):
                held += draws[i:i + 1]
                if t not in held:
                    raise ValueError(f"seat {s}: forced discard {tile_name(*t)} is not in its given hand and draws "
                                     f"at turn {i + 1}")
                held.remove(t)
        self.free = np.array(alloc.remaining(), np.int64)

    def layout(self, rng: np.random.Generator) -> dict:
        """A random wall around the fixed tiles, for ``VecEnv.start_game_from_round``."""
        pool = rng.permutation(self.free).tolist()

        def fill(fixed, n):
            return list(fixed) + [pool.pop() for _ in range(n - len(fixed))]

        haipai = [fill(self.hand_ids.get((self.oya + j) % 4, ()), 13) for j in range(4)]
        live = [None] * LIVE     # live[d] belongs to seat (oya + d) % 4
        for s, ids in self.draw_ids.items():
            for i, t in enumerate(ids):
                live[(s - self.oya) % 4 + 4 * i] = t
        live = [pool.pop() if t is None else t for t in live]
        out = {"haipai": haipai, "live": live, "rinshan": fill((), 4), "dora_ind": fill(self.dora_ids, 5),
               "ura_ind": fill((), 5)}
        assert not pool
        return out


@dataclass
class RoundSimResult:
    start: StartConditions
    deltas: np.ndarray       # int32 [n, 4]: point change of every seat over the round
    won: np.ndarray          # bool [n, 4] (several seats on a double ron)
    tsumo: np.ndarray        # bool [n]: won by tsumo
    dealt_in: np.ndarray     # bool [n, 4]
    riichi: np.ndarray       # bool [n, 4]: riichi accepted
    drawn: np.ndarray        # bool [n]: no winner
    exhaustive: np.ndarray   # bool [n]: no winner and the live wall ran out (else an abortive draw)
    seconds: float
    forced: np.ndarray       # bool [n]: every forced discard was made (all True without forced discards)

    def summary(self) -> str:
        n = len(self.deltas)
        pct = lambda x: 100 * float(np.mean(x))
        se = self.deltas.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.full(4, np.nan)
        ron = self.won.any(axis=1) & ~self.tsumo
        rows = [f"{n} rounds in {self.seconds:.1f} s ({n / self.seconds:.1f} rounds/s)",
                f"tsumo {pct(self.tsumo):.1f}%   ron {pct(ron):.1f}%   exhaustive draw {pct(self.exhaustive):.1f}%   "
                f"abortive draw {pct(self.drawn & ~self.exhaustive):.1f}%",
                *([f"forced discards made in {pct(self.forced):.1f}% of rounds (the others ended first)"]
                  if self.start.forced else []), "",
                f"{'seat':<7}{'start':>7}{'mean change':>13}{'95% CI':>9}{'win%':>7}{'tsumo%':>8}{'deal-in%':>10}"
                f"{'riichi%':>9}{'avg win':>9}"]
        for s in range(4):
            w = self.won[:, s]
            avg = f"{self.deltas[w, s].mean():.0f}" if w.any() else "-"
            rows.append(f"{s} ({WINDS[(s - self.start.oya) % 4]})  {self.start.scores[s]:>7}"
                        f"{self.deltas[:, s].mean():>+13.1f}{'+-%.1f' % (1.96 * se[s]):>9}{pct(w):>7.1f}"
                        f"{pct(w & self.tsumo):>8.1f}{pct(self.dealt_in[:, s]):>10.1f}{pct(self.riichi[:, s]):>9.1f}"
                        f"{avg:>9}")
        return "\n".join(rows)

    def save_csv(self, path) -> None:
        """One row per simulation; seat lists are space separated."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        seats = lambda row: " ".join(map(str, np.flatnonzero(row)))
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sim", "result", "winners", "dealt_in", "riichi", *(f"delta{s}" for s in range(4)),
                        *(f"score{s}" for s in range(4))])
            for i, d in enumerate(self.deltas):
                kind = ("exhaustive_draw" if self.exhaustive[i] else "abortive_draw") if self.drawn[i] else (
                    "tsumo" if self.tsumo[i] else "ron")
                w.writerow([i, kind, seats(self.won[i]), seats(self.dealt_in[i]), seats(self.riichi[i]), *d.tolist(),
                            *(d + self.start.scores).tolist()])


def _force(p, work, made, actions, exact) -> None:
    """Overwrite the answers of seats that still owe forced discards: decline calls and wins, then discard the tile."""
    owe = np.array([w.owed if w is not None else np.zeros(4, np.int64) for w in work]) > made
    if not owe.any():
        return
    gi, se, masks, bounds = p["game_idx"], p["seat"], p["mask"], p["leg_offsets"]
    ltype, ltile, lts, lidx = p["leg_type"], p["leg_tile"], p["leg_tsumogiri"], p["leg_idx"]
    for i in np.flatnonzero(owe[gi, se]).tolist():
        g, s = int(gi[i]), int(se[i])
        if not int(masks[i]) & DISCARD_BITS:     # a call / ron window
            actions[i], exact[i] = A_PASS, -1
            continue
        want = work[g].start.forced[s][made[g, s]]
        lo, hi = int(bounds[i]), int(bounds[i + 1])
        legs = [j for j in range(lo, hi)
                if ltype[j] == AT_DISCARD and (int(ltile[j]) // 4, int(ltile[j]) in RED_IDS) == want]
        if not legs:
            raise RuntimeError(f"forced discard {tile_name(*want)} of seat {s} is not legal")
        j = max(legs, key=lambda k: bool(lts[k]))     # the drawn tile when it is that tile
        actions[i], exact[i] = lidx[j], j - lo
        made[g, s] += 1


class _Pool:
    """One VecEnv of slots playing (condition, simulation) jobs; see ``simulate_many``."""

    def __init__(self, agent, slots: int, threads, rule, next_job, finish):
        import riichienv_ext as X

        self.agent, self.next_job, self.finish = agent, next_job, finish
        self.omni = bool(getattr(agent, "needs_omniscient", False))
        self.env = X.VecEnv(slots, np.zeros(0, np.uint64), rule=stable_rule(rule), threads=threads,
                            game_mode="4p-red-half")
        self.rng = np.random.default_rng(0)      # idle slots only
        self.work = [None] * slots               # the slot's _Work, None = idle (random play, no network cost)
        self.sim = np.zeros(slots, np.int64)     # its simulation number
        self.made = np.zeros((slots, 4), np.int64)     # forced discards made in the current simulation
        self.poll, self.ended = None, []
        for g in range(slots):
            self.begin(g)

    def begin(self, g: int):
        job = self.next_job()
        if job is None:
            return
        w, n = job
        self.work[g], self.sim[g], self.made[g] = w, n, 0
        c = w.start
        self.env.start_game_from_round(g, c.layout(np.random.default_rng([w.seed, n])), c.scores, c.bakaze, c.oya,
                                       c.honba, c.kyotaku, seed=n)

    def observe(self) -> bool:
        """Poll, record finished rounds and hand the decisions to the agent; False when no slot has work left."""
        p = self.poll = self.env.poll(omniscient=True) if self.omni else self.env.poll()
        self.ended = []
        evo, oco, et = p["ev_offsets"], p["oc_offsets"], p["ev_type"]
        ea, eg, ocd = p["ev_actor"], p["ev_target"], p["oc_deltas"]
        for g, w in enumerate(self.work):
            if w is None:
                continue
            r_, j, oi = w.result, self.sim[g], int(oco[4 * g])      # seat 0's stream: the events used here are public
            lo, hi = int(evo[4 * g]), int(evo[4 * g + 1])
            for r, t in enumerate(et[lo:hi].tolist(), lo):
                if t == T_TSUMO:
                    w.draws[j] += 1
                elif t == T_REACH_ACC:
                    r_.deltas[j, ea[r]] -= 1000
                    r_.riichi[j, ea[r]] = True
                elif t == T_HORA:
                    r_.deltas[j] += ocd[oi]
                    oi += 1
                    r_.won[j, ea[r]] = True
                    if ea[r] == eg[r]:
                        r_.tsumo[j] = True
                    else:
                        r_.dealt_in[j, eg[r]] = True
                elif t == T_RYUKYOKU:
                    r_.deltas[j] += ocd[oi]
                    oi += 1
                    r_.drawn[j] = True
                elif t == T_END_KYOKU:
                    r_.forced[j] = (self.made[g] >= w.owed).all()
                    self.ended.append(g)
                    self.work[g] = None
                    self.finish(w)
                    break
        self.ctrl = np.repeat(np.array([w is not None for w in self.work])[:, None], 4, axis=1)
        self.agent.controlled = self.ctrl
        if not self.ctrl.any() and not self.ended:
            return False
        if hasattr(self.agent, "submit"):
            self.agent.submit(p)
        return True

    def step(self):
        """Answer the last poll, then start new rounds in the slots that finished one."""
        p, agent = self.poll, self.agent
        actions = np.array(agent.act(p), np.int16)
        ex = getattr(agent, "exact", None)
        exact = np.full(len(actions), -1, np.int32) if ex is None else np.array(ex, np.int32)
        idle = ~self.ctrl[p["game_idx"], p["seat"]]
        if idle.any():
            actions[idle] = self.env.random_actions(int(self.rng.integers(1 << 63)))[idle]
            exact[idle] = -1
        _force(p, self.work, self.made, actions, exact)
        if hasattr(agent, "commit"):
            agent.commit(actions)
        self.env.step(actions, exact=exact)
        for g in self.ended:
            self.begin(g)


class _Work:
    """One starting condition being played."""

    def __init__(self, index: int, start: StartConditions, seed: int, n: int):
        self.index, self.start, self.seed, self.left = index, start, seed, n
        self.owed = np.array([len(start.forced.get(s, ())) for s in range(4)])
        self.draws = np.zeros(n, np.int32)
        self.t0 = time.perf_counter()
        seats = lambda: np.zeros((n, 4), bool)
        flags = lambda: np.zeros(n, bool)
        self.result = RoundSimResult(start, np.zeros((n, 4), np.int32), seats(), flags(), seats(), seats(), flags(),
                                     flags(), 0.0, flags())


def simulate_many(jobs: Iterable[Tuple[StartConditions, int]], agent, n_sims: int, *, slots: int = 256,
                  threads: Optional[int] = None, rule=None, lanes: int = 1,
                  on_round: Optional[Callable[[], None]] = None) -> Iterator[Tuple[int, RoundSimResult]]:
    """Play `n_sims` rounds from every ``(start, seed)`` of `jobs` and yield ``(index, result)`` as each is complete. The
    rounds of all jobs share one queue, so slots never wait for the last rounds of a job. `lanes`: pools of
    `slots` // `lanes` rounds that take turns on the network (agents with ``lane`` / ``submit``; others use one).
    `on_round` is called after every finished round."""
    if n_sims < 1 or slots < 1:
        raise ValueError("n_sims and slots must be >= 1")
    works = (_Work(i, start, seed, n_sims) for i, (start, seed) in enumerate(jobs))
    queue = ((w, n) for w in works for n in range(n_sims))
    complete: List[_Work] = []

    def finish(w: _Work):
        w.left -= 1
        if on_round is not None:
            on_round()
        if not w.left:
            r = w.result
            r.exhaustive = r.drawn & (w.draws >= LIVE) & ~r.riichi.all(1)     # four riichi on the last tile: abortive
            r.seconds = time.perf_counter() - w.t0
            complete.append(w)

    lanes = min(lanes, slots) if hasattr(agent, "lane") and hasattr(agent, "submit") else 1
    agents = [agent] if lanes == 1 else [agent.lane(k) for k in range(lanes)]
    for a in {id(a): a for a in (agent, *agents)}.values():     # every lane: the last run's streams are gone
        if hasattr(a, "reset"):
            a.reset()
    pools = [_Pool(a, slots // lanes, threads, rule, lambda: next(queue, None), finish) for a in agents]
    pools = [p for p in pools if p.observe()]
    while pools:
        for p in list(pools):
            p.step()
            if not p.observe():
                pools.remove(p)
            while complete:
                w = complete.pop(0)
                yield w.index, w.result


def simulate_rounds(start: StartConditions, bot, n_sims: int = 20_000, *, bot_kwargs: Optional[dict] = None,
                    seed: int = 0, slots: int = 256, threads: Optional[int] = None, rule=None,
                    lanes: int = 2, progress: bool = False) -> RoundSimResult:
    """Play `n_sims` rounds from `start`. `bot`: an ``mjagents`` agent name (built with `bot_kwargs`; CUDA when
    available) or an agent object. `slots`: rounds played at once, in `lanes` pools that take turns on the network (see
    ``simulate_many``). `rule`: see ``stable_rule``."""
    t0 = last = time.perf_counter()
    done = 0

    def tick():
        nonlocal last, done
        done += 1
        now = time.perf_counter()
        if now - last > 5:
            last = now
            print(f"{done}/{n_sims} rounds, {now - t0:.0f} s, about {(now - t0) * (n_sims - done) / done:.0f} s left",
                  file=sys.stderr, flush=True)

    agent = _make_agent(bot, bot_kwargs)
    try:
        (_, result), = simulate_many([(start, seed)], agent, n_sims, slots=min(slots, max(1, n_sims)), threads=threads,
                                     rule=rule, lanes=lanes, on_round=tick if progress else None)
    finally:
        if agent is not bot and hasattr(agent, "close"):
            agent.close()
    return result


def t_pvalue(t: float, df: int) -> float:
    """Two-sided p-value of Student's t (the density integrated from 0 to |t|)."""
    t = abs(t)
    x = np.linspace(0, math.atan(t / math.sqrt(df)), 20_001)     # t = sqrt(df) * tan(x): no long tail to integrate
    y = np.cos(x) ** (df - 1) * math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi)
    area = float(((y[1:] + y[:-1]) / 2).sum() * (x[1] - x[0]))
    return min(1.0, max(0.0, 1 - 2 * area))


def compare(results: Dict[str, RoundSimResult], seat: int) -> str:
    """`seat`'s EV per choice, then a paired t-test of every later choice against the first one (the choices were played
    on the same walls)."""
    w = max(len(name) for name in results) + 2
    rows = [f"{'':<{w}}{'EV':>6}{'SE':>6}{'95% CI':>16}{'Win %':>8}{'Sims':>8}"]
    deltas = {name: r.deltas[:, seat] for name, r in results.items()}
    n = len(next(iter(deltas.values())))
    se = lambda x: float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    for name, x in deltas.items():
        ev, e = float(x.mean()), se(x)
        ci = f"({ev - 1.96 * e:.0f},{ev + 1.96 * e:.0f})"
        rows.append(f"{name:<{w}}{ev:>6.0f}{e:>6.0f}{ci:>16}{100 * results[name].won[:, seat].mean():>7.1f}%{n:>8}")
    first, *others = deltas
    for name in others:
        gap = deltas[name] - deltas[first]
        d, e = float(gap.mean()), se(gap)
        p = t_pvalue(d / e, n - 1) if e > 0 else float("nan")
        rows += ["", "2 Sample Paired T-Test", f"H_α: EV {name} ≠ {first}", f"d={d:.2f}, s={e:.2f}",
                 "p<0.0001" if p < 1e-4 else f"p={p:.4f}"]
    return "\n".join(rows)


def _seat_tiles(text: str) -> tuple:
    seat, sep, tiles = text.partition("=")
    if not sep or seat not in ("0", "1", "2", "3"):
        raise argparse.ArgumentTypeError(f"expected SEAT=TILES with seat 0-3, got {text!r}")
    return int(seat), tiles


def _bot_arg(text: str) -> tuple:
    key, sep, value = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    try:
        return key, ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return key, value


def main(argv=None) -> None:
    from mjagents.registry import available

    ap = argparse.ArgumentParser(
        prog="python -m mjsim.rounds", formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Play one round many times from given starting conditions with one bot in all four seats.",
        epilog="Tiles: 123m406p11z (0 = red five, 1-7z = E S W N P F C). Seats are 0-3; the dealer is seat 0 in E1, "
               "1 in E2, ... Anything not given is random in every simulation.")
    ap.add_argument("bot", help=f"installed: {', '.join(sorted(available()))}; or module:factory")
    ap.add_argument("-n", "--sims", type=int, default=20_000, help="rounds to play")
    ap.add_argument("--round", default="E1", help="E1 .. N4")
    ap.add_argument("--honba", type=int, default=0, help="repeat counters")
    ap.add_argument("--kyotaku", type=int, default=0, help="riichi sticks on the table")
    ap.add_argument("--scores", type=int, nargs=4, default=[25000] * 4, metavar=("S0", "S1", "S2", "S3"),
                    help="starting scores of seats 0-3")
    ap.add_argument("--hand", type=_seat_tiles, action="append", default=[], metavar="SEAT=TILES",
                    help="starting hand of a seat, up to 13 tiles (repeatable)")
    ap.add_argument("--draw", type=_seat_tiles, action="append", default=[], metavar="SEAT=TILES",
                    help="first draw(s) of a seat, in order (repeatable)")
    ap.add_argument("--discard", type=_seat_tiles, action="append", default=[], metavar="SEAT=TILES",
                    help="force the first discard(s) of a seat, in order, from its given hand and draws; commas "
                         "separate choices to compare on the same walls, e.g. 3=9p,5m (repeatable)")
    ap.add_argument("--dora", metavar="TILE", help="first dora indicator (the indicator, not the dora)")
    ap.add_argument("--seed", type=int, default=0, help="same seed = same walls, for any bot")
    ap.add_argument("--slots", type=int, default=256, help="rounds played at once; lower it if the GPU runs out of memory")
    ap.add_argument("--lanes", type=int, default=2,
                    help="pools the slots are split into, taking turns on the GPU (bots without lanes use one)")
    ap.add_argument("--bot-arg", type=_bot_arg, action="append", default=[], metavar="KEY=VALUE",
                    help="option for the bot, e.g. device=cpu or checkpoint=PATH (repeatable)")
    ap.add_argument("--out", metavar="FILE.csv", help="also write every simulated round to a CSV")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")     # output piped in a legacy code page: "?" instead of a crash
    if a.sims < 1 or a.slots < 1 or a.lanes < 1 or a.seed < 0:
        ap.error("--sims, --slots and --lanes must be >= 1, --seed >= 0")
    if a.bot not in available() and ":" not in a.bot:
        ap.error(f"unknown bot {a.bot!r}; installed: {', '.join(sorted(available()))}")
    for name in ("hand", "draw", "discard"):
        seats = [s for s, _ in getattr(a, name)]
        if len(seats) != len(set(seats)):
            ap.error(f"--{name} given twice for one seat")
    choices = {s: t.split(",") for s, t in a.discard}
    several = [s for s, c in choices.items() if len(c) > 1]
    if len(several) > 1:
        ap.error("only one seat can have several --discard choices")
    seat = several[0] if several else None
    names = choices[seat] if several else [""]
    if len(names) != len(set(names)):
        ap.error("--discard lists the same choice twice")
    fixed = {s: c[0] for s, c in choices.items()}
    try:
        starts = {name: StartConditions(a.round, a.honba, a.kyotaku, a.scores, dict(a.hand), dict(a.draw), a.dora,
                                        {**fixed, seat: name} if several else fixed) for name in names}
    except ValueError as e:
        ap.error(str(e))
    agent = _make_agent(a.bot, dict(a.bot_arg))
    results = {}
    for name, start in starts.items():
        if several:
            print(f"playing {name} ...", file=sys.stderr, flush=True)
        r = results[name] = simulate_rounds(start, agent, a.sims, seed=a.seed, slots=a.slots, lanes=a.lanes,
                                            progress=True)
        if not several:
            print(r.summary() + "\n")
        if a.out:
            out = Path(a.out)
            out = out.with_name(f"{out.stem}_{name}{out.suffix}") if several else out
            r.save_csv(out)
            print(f"wrote {out}\n")
    if several:
        print(compare(results, seat))


if __name__ == "__main__":
    main()
