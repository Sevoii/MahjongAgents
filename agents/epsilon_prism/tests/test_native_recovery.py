# SPDX-License-Identifier: GPL-3.0-or-later
"""``NativeAgent`` without a network (random picks): error recovery and Mahjong Soul's first-discard rule."""
import json

import numpy as np
import pytest

X = pytest.importorskip("riichienv_ext")
epsilon_rs = pytest.importorskip("epsilon_rs")


def play(rule=None, spoil_at=None, n=4, seed=0, v4=False):
    """Final counters after `n` games with random picks; at poll `spoil_at` one stream's first drawn tile is unreadable."""
    rng = np.random.default_rng(seed)
    env = X.VecEnv(n, np.arange(seed, seed + n, dtype=np.uint64), rule=rule, threads=2)
    agent, fields = epsilon_rs.NativeAgent(False, v4=v4), epsilon_rs.NativeAgent.poll_fields()
    ctrl = np.ones((n, 4), bool)
    polls, errors = 0, []
    while True:
        p = env.poll(False)
        if p["all_done"]:
            return json.loads(agent.stats()), errors
        if polls == spoil_at:
            off, pai = p["ev_offsets"], p["ev_pai"].copy()
            row = next(r for k in range(4 * n) for r in range(off[k], off[k + 1])
                       if p["ev_type"][r] == 2 and p["ev_actor"][r] == k % 4)
            pai[row] = 200
            p = {**p, "ev_pai": pai}
        nr = agent.observe([np.ascontiguousarray(ctrl if k == "controlled" else p[k], np.dtype("<" + d)).tobytes()
                            for k, d in fields])
        picks = []
        if nr:
            block, rows = agent.encode(0, nr, 1)
            if rows:
                counts = np.frombuffer(block, "<i4", 15 * rows, 16).reshape(rows, 15)[:, 10]
                picks = [int(rng.integers(c)) for c in counts]
        agent.finish(picks)
        errors.append(json.loads(agent.stats())["errors"])
        env.step(np.frombuffer(agent.out(), "<i2"), exact=np.frombuffer(agent.exact(), "<i4"))
        polls += 1


@pytest.mark.parametrize("v4", [False, True])
def test_a_broken_stream_plays_again_from_the_next_round(v4):
    s, errors = play(spoil_at=10, v4=v4)
    assert 0 < errors[-1] and errors[-1] == errors[len(errors) // 2]     # no more of them later in the game
    assert s["error_examples"][0]["error"] and 0 < s["fallback"] < 40 and s["fallback_examples"]


@pytest.mark.parametrize("v4", [False, True])
def test_first_discard_shown_as_tedashi_is_no_mismatch(v4):
    s, errors = play(rule={"dealer_first_discard_is_tedashi": True}, v4=v4)
    assert errors[-1] == 0 and s["moves_checked"] > 100 and s["move_mismatch"] == 0, s["mismatch_examples"]
