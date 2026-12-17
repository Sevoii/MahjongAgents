# SPDX-License-Identifier: MIT
import pytest

from mjagents_model_s.paths import WEIGHTS_DIR, DEFAULT_NAME

pytestmark = pytest.mark.skipif(not (WEIGHTS_DIR / DEFAULT_NAME / "model.safetensors").is_file(),
                                reason="Model S weights not present (see weights/README.md)")


def test_conformance():
    from mjagents import load_agent
    from mjagents.testing import check_agent

    check_agent(lambda: load_agent("model_s"), n_walls=1, slots=8)


def test_seat_bot_local_game():
    from mjagents_model_s import make_seat_bot
    from mjagents_model_s.seat_bot import test_local

    scores, ranks, _ = test_local(make_seat_bot(device="cpu"), seed=7)
    assert sum(scores) + 0 >= 0 and sorted(ranks) == [1, 2, 3, 4]
