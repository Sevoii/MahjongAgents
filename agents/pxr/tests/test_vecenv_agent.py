# SPDX-License-Identifier: MIT
"""The pxr agent on riichienv_ext.VecEnv.

* ``test_seats_take_poll_legal_lists``: ``pxr_rs.Seats`` takes a row's legal list as the poll has it and answers a
  one-action row at once (no weights needed).
* ``test_observe_equals_mjai_lines``: a poll's arrays (``Seats.observe``) give the very batches that its events as mjai
  lines (``Seats.add``, upstream's way) give (no weights needed).
* ``test_plan_covers_every_row``: the micro-batches of several sizes hold every decision and event once.
* ``test_lanes``: two pools of games taking turns on one network (CPU).
* ``test_conformance_with_exact_moves``: vs random and four-seat self-play through ``check_agent`` (``play_match``
  passes ``agent.exact`` to ``env.step``, and ``pxr_rs.Seats`` checks every seat's events against the game's).

Parity with upstream pxr-mahjong (its own pxr_rs built on yamawake, its runner) was checked once, locally: see
``agents/pxr/README.md``.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("torch")
pxr_rs = pytest.importorskip("pxr_rs")
pytest.importorskip("riichienv_ext")

from mjagents.testing import check_agent  # noqa: E402
from mjagents_pxr import make_agent  # noqa: E402
from mjagents_pxr.paths import MODELS, default_model, models  # noqa: E402

START = [json.dumps({"type": "start_game", "names": ["a", "b", "c", "d"]}),
         json.dumps({"type": "start_kyoku", "bakaze": "E", "dora_marker": "1m", "kyoku": 1, "honba": 0, "kyotaku": 0,
                     "oya": 0, "scores": [25000] * 4,
                     "tehais": [["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p"]]
                     + [["?"] * 13] * 3}),
         json.dumps({"type": "tsumo", "actor": 0, "pai": "5p"})]


def test_seats_take_poll_legal_lists():
    seats = pxr_rs.Seats(4, 1)
    # one legal action (a discard of the drawn 5p, 136-id 4 * 13 + 1): played without the policy, place 0
    assert seats.add(0, 0, START, [(0, 53, [])], 53) == 0


@pytest.mark.parametrize("seats", ["all", "two"])
def test_observe_equals_mjai_lines(seats):
    import riichienv_ext as X
    from mjagents_pxr.play.engine import Buffers, room_for
    from mjagents_pxr.play.seats import Seats
    from mjagents_pxr.vecenv import PxrVecEnvAgent

    class Path(PxrVecEnvAgent):                      # the agent's two ways to feed its seats, without a network
        def __init__(self):
            self.seats, self.buf, self._lines = Seats(n, 1), Buffers(room_for(2 * n, 2 * n)), {}

    n, rng = 8, np.random.default_rng(0)
    ctrl = np.ones((n, 4), bool)
    if seats == "two":
        ctrl[::2, ::2] = ctrl[1::2, 1::2] = False
    a, b = Path(), Path()
    env, decisions = X.VecEnv(n, np.arange(4 * n, dtype=np.uint64)), 0
    for _ in range(600):
        p = env.poll()
        if p["all_done"]:
            break
        (rows, ka), (rb, kb) = a._observe(p, ctrl), b._observe_json(p, ctrl)
        assert (rows == rb).all() and (ka == kb).all()
        exact = np.array([rng.integers(hi - lo) for lo, hi in zip(p["leg_offsets"], p["leg_offsets"][1:])], np.int32)
        while (na := a.seats.collect(a.buf)) is not None:
            assert na == b.seats.collect(b.buf)
            xa, xb = a.buf.batch(na), b.buf.batch(na)
            assert all(xa[k].tobytes() == xb[k].tobytes() for k in xa if k != "c_slots")
            pick = np.array([rng.choice(np.flatnonzero(m)) for m in xa["legal"]], np.int32)
            done = a.seats.apply(pick)
            assert done == b.seats.apply(pick)
            for j, k in done:
                ka[j] = k
        assert b.seats.collect(b.buf) is None
        exact[rows] = ka
        decisions += len(rows)
        env.step(p["leg_idx"][p["leg_offsets"][:-1] + exact].astype(np.int16), exact=exact)
    assert decisions > 1000


def test_plan_covers_every_row():
    from mjagents_pxr.accel.plan import plan
    rng = np.random.default_rng(0)
    for m in (1, 16, 17, 97, 170, 171, 250, 340, 505):
        e = 3 * m
        x = {"n_n": rng.integers(0, 96, m), "c_slots": rng.permutation(m), "c_fresh": np.arange(0), "rb": np.arange(m),
             "t_dec": np.arange(0), "e_row": rng.integers(0, m, e), "e_pos": np.sort(rng.integers(0, 4, e)),
             "e_n_b": rng.integers(0, 96, e)}
        steps = plan(x, 999, 256, 170, lambda n: n, 64, sizes=(16, 32, 64, 96), event_sizes=(16, 48, 112))
        rows, events = [], []
        for kind, river, ix in steps:
            if kind.startswith("main"):
                assert len(ix) == int(kind[4:] or 170) and river >= x["n_n"][ix].max()
                rows += np.unique(ix).tolist()
            elif kind.startswith("event"):
                (i, slot), size = ix.reshape(2, -1), int(kind[5:] or 256)
                assert len(i) == size and river >= x["e_n_b"][i].max()
                assert (x["c_slots"][x["e_row"][i[slot != 999]]] == slot[slot != 999]).all()
                assert not events or x["e_pos"][events].max() <= x["e_pos"][i].min()
                events += i[slot != 999].tolist()
        assert sorted(rows) == list(range(m)) and sorted(events) == list(range(e))


def _weights_present() -> bool:
    return (MODELS / models()[default_model()]["path"]).exists()


@pytest.mark.skipif(not _weights_present(), reason="pxr weights absent (agents/pxr/weights/README.md)")
def test_conformance_with_exact_moves():
    agent_box = {}

    def make():
        agent_box["a"] = make_agent(device="cpu")
        return agent_box["a"]

    res = check_agent(make, n_walls=1)
    stats = agent_box["a"].stats
    assert stats["decisions"] > 0 and stats["asked"] > 0
    assert res["vs_random"].ranks.shape[-1] == 4


@pytest.mark.skipif(not _weights_present(), reason="pxr weights absent (agents/pxr/weights/README.md)")
def test_lanes():
    import riichienv_ext as X
    a = make_agent(device="cpu")
    agents = [a, a.lane(1)]
    envs = [X.VecEnv(2, np.array([2 * l, 2 * l + 1], np.uint64)) for l in range(2)]
    alone = make_agent(device="cpu")                 # the first pool again, played by itself
    env0, moves = X.VecEnv(2, np.array([0, 1], np.uint64)), []
    polls = [e.poll() for e in envs]
    for g, p in zip(agents, polls):
        g.submit(p)
    for _ in range(40):
        for l, (g, e) in enumerate(zip(agents, envs)):
            actions = g.act(polls[l])
            if l == 0:
                moves.append(g.exact.tolist())
            e.step(actions, exact=g.exact)
            polls[l] = e.poll()
            g.submit(polls[l])
    for want in moves:
        actions = alone.act(env0.poll())
        assert alone.exact.tolist() == want
        env0.step(actions, exact=alone.exact)
    assert agents[1].net is a.net and a._range[0] != agents[1]._range[0]
