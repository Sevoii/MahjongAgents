# SPDX-License-Identifier: MIT
"""Discard what-if simulation: tile parsing, wall construction, the scripted prefix, and a short miai run."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from mjagents.baseline import RandomAgent
from mjsim import Position, WallMaker, parse_tiles, run_discard_simulation, simulate_discards
from mjsim.discard import stable_rule
from mjsim.tiles import TileAllocator

HAND, DRAW = "23456m34p678s155z", "7p"


def test_parse_tiles():
    assert parse_tiles("123m0p7z") == [(0, False), (1, False), (2, False), (13, True), (33, False)]
    assert parse_tiles(["1m", "5sr", "E", "C"]) == [(0, False), (22, True), (27, False), (33, False)]
    assert parse_tiles("5mr") == [(4, True)]
    with pytest.raises(ValueError):
        parse_tiles("8z")
    with pytest.raises(ValueError):
        parse_tiles("4mr")


def test_allocator_red_fives():
    a = TileAllocator()
    assert a.take(4, True) == 16 and a.take(4, False) == 17
    a.take(4, False), a.take(4, False)
    with pytest.raises(ValueError):
        a.take(4, False)    # only 3 plain 5m with red fives
    with pytest.raises(ValueError):
        a.take(4, True)


@pytest.mark.parametrize("seat,round_", [(1, "E2"), (3, "E1"), (0, "S3"), (2, "E4")])
def test_layout(seat, round_):
    pos = Position(HAND, DRAW, seat, round_, "4p")
    m = WallMaker(pos)
    lay = m.layout(np.random.default_rng(seat))
    tiles = sum(lay["haipai"], []) + lay["live"] + lay["rinshan"] + lay["dora_ind"] + lay["ura_ind"]
    assert sorted(tiles) == list(range(136))
    assert lay["haipai"][(seat - pos.oya) % 4] == m.hand_ids     # haipai is indexed from the dealer
    assert lay["live"][(seat - pos.oya) % 4] == m.drawn_id
    assert lay["dora_ind"][0] // 4 == 12    # 4p


def test_stable_rule():
    assert stable_rule()["stable_wall"] and stable_rule("mjsoul")["stable_wall"]
    assert stable_rule("mjsoul")["dealer_first_discard_is_tedashi"]
    assert stable_rule({"sanchaho_is_draw": False}) == {"sanchaho_is_draw": False, "stable_wall": True}


def test_walls_differ_per_simulation():
    m = WallMaker(Position(HAND, DRAW, 0))
    rng = np.random.default_rng(0)
    assert m.layout(rng)["live"] != m.layout(rng)["live"]


def test_bad_inputs():
    with pytest.raises(ValueError):
        Position("123m", DRAW, 0)                      # not 13 tiles
    with pytest.raises(ValueError):
        Position(HAND, DRAW, 0, dora_indicators="4p1z")  # one indicator only
    with pytest.raises(ValueError):
        WallMaker(Position(HAND, DRAW, 0)).discard_id("9m")
    with pytest.raises(ValueError):
        WallMaker(Position("5555m123p456s111z", DRAW, 0))  # four plain 5m in a red-five set


class Probe(RandomAgent):
    """Random play (it calls a lot) that also records, per slot, the events up to our seat's first discard."""

    needs_omniscient = True

    def __init__(self, pos):
        super().__init__(seed=0)
        self.pos, self.rows, self.done, self.fresh = pos, {}, [], set()

    def act(self, poll):
        p, pos = poll, self.pos
        eo = p["om_ev_offsets"]
        for g in range(len(p["new_game"])):
            for r in range(int(eo[g]), int(eo[g + 1])):
                t, a, pai = int(p["om_ev_type"][r]), int(p["om_ev_actor"][r]), int(p["om_ev_pai"][r])
                if t == 0:      # start_game: a new simulation in this slot
                    self.fresh.add(g)
                elif t == 1:    # start_kyoku: record the first round of a simulation only
                    self.rows.pop(g, None)
                    if g in self.fresh:
                        self.fresh.discard(g)
                        self.rows[g] = []
                elif g in self.rows:
                    self.rows[g].append((t, a, pai))
                    if t == 3 and a == pos.seat:
                        self.done.append(self.rows.pop(g))
        return super().act(poll)


@pytest.mark.parametrize("seat,round_", [(0, "E1"), (1, "E1"), (3, "E1"), (1, "S3")])
def test_wall_reaches_our_draw(seat, round_):
    discards = ["1z", "5z", "2m", DRAW]
    n = 12
    probe = Probe(Position(HAND, DRAW, seat, round_, "4p"))
    r = run_discard_simulation(HAND, DRAW, discards, seat, round_, "4p", n_sims=n, model=probe, seed=1, slots=16,
                               threads=2)
    assert r.deltas.shape == (4, n) and (r.deltas % 100 == 0).all()
    assert len(probe.done) == 4 * n      # rounds that ended before our turn were re-rolled, not recorded
    hits, calls = Counter(), 0
    for rows in probe.done:
        ours = [(t, pai) for t, a, pai in rows if a == seat and t not in (9, 14)]
        assert ours[0] == (2, 15) and len(ours) == 2, rows           # our only events: draw 7p, then the discard
        calls += any(t in (4, 5, 6) for t, _, _ in rows)             # chi / pon / daiminkan by the others
        hits[rows[-1][2]] += 1
    assert hits == Counter({27: n, 31: n, 1: n, 15: n})               # E, P, 2m, 7p: every discard N times
    if (seat - (int(round_[1]) - 1)) % 4 >= 2:
        assert calls, "no call before our turn: the stable wall was not exercised"


def test_common_walls_pair_simulations():
    kw = dict(n_sims=4, seed=3, slots=8, threads=2, model=RandomAgent(seed=0))
    a = run_discard_simulation(HAND, DRAW, ["1z", "5z"], 0, "E1", "4p", **kw)
    assert a.deltas.shape == (2, 4) and a.mean.shape == (2,) and a.paired_stderr().shape == (2,)
    assert "discard" in a.table()


WEIGHTS = Path(__file__).resolve().parents[2] / "agents" / "miai" / "weights" / "riichi-4p-2613.safetensors"


@pytest.mark.skipif(not WEIGHTS.exists(), reason="Mikiri weights not present")
def test_miai_default_model():
    pytest.importorskip("mjagents_miai")
    ev = simulate_discards(HAND, DRAW, ["1z", "2m"], seat=0, round="E1", dora_indicators="4p", n_sims=2, seed=0,
                           model_kwargs={"device": "cpu"})
    assert ev.shape == (2,) and np.isfinite(ev).all()
