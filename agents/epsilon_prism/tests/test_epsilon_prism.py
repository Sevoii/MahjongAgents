# SPDX-License-Identifier: GPL-3.0-or-later
from pathlib import Path

import pytest

from mjagents_epsilon_prism.model import VERSIONS

versions = pytest.mark.parametrize("version", [
    pytest.param(v, marks=pytest.mark.skipif(not Path(f"{prefix}.safetensors").is_file(),
                                             reason=f"{v} weights not converted yet (see weights/README.md)"))
    for v, prefix in VERSIONS.items()])


@versions
def test_conformance_with_exact_moves(version):
    """vs random and self-play through mjagents.play_match; play_match passes agent.exact to env.step."""
    from mjagents import load_agent
    from mjagents.testing import check_agent

    holder = {}

    def make():
        holder["a"] = load_agent("epsilon_prism", version=version)
        return holder["a"]

    check_agent(make, n_walls=1, slots=8)
    s = holder["a"].stats
    assert s["fallback"] == 0 and s["inexact"] == 0 and s["move_mismatch"] == 0
    assert s["moves_checked"] > 0


@versions
def test_seat_bot_local_game(version):
    from mjagents_epsilon_prism import make_seat_bot
    from mjagents_epsilon_prism.seat_bot import test_local

    bot = make_seat_bot(version=version)
    try:
        scores, ranks, _ = test_local(bot, seed=3)
    finally:
        bot.close()
    assert sorted(ranks) == [1, 2, 3, 4]
    assert bot.stats["unmatched"] == 0 and bot.stats["inexact"] == 0
