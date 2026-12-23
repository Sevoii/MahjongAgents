# SPDX-License-Identifier: MIT
import pytest

from mjagents_model_s.paths import DEFAULT_NAME, WEIGHTS_DIR

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not (WEIGHTS_DIR / DEFAULT_NAME / "model.safetensors").is_file(),
                                reason="Model S weights not present (see weights/README.md)")


def _bot_failing_at(n, error):
    from mjagents_model_s import make_seat_bot
    bot = make_seat_bot(device="cpu")
    decide, calls = bot.agent._decide, []

    def failing(samples):
        calls.append(1)
        if len(calls) == n:
            raise error
        return decide(samples)

    bot.agent._decide = failing
    return bot


def test_goes_on_after_a_gpu_error():
    from mjagents_model_s import make_seat_bot
    from mjagents_model_s.seat_bot import test_local
    bot = _bot_failing_at(20, torch.OutOfMemoryError("CUDA out of memory"))
    failed = bot.agent
    with pytest.warns(RuntimeWarning, match="continuing on the CPU"):
        got = test_local(bot, game_mode=0, seed=7)[:2]
    assert bot.agent is not failed and got == test_local(make_seat_bot(device="cpu"), game_mode=0, seed=7)[:2]


def test_other_errors_are_raised():
    from mjagents_model_s.seat_bot import test_local
    with pytest.raises(RuntimeError, match="a bug"):
        test_local(_bot_failing_at(5, RuntimeError("a bug")), game_mode=0, seed=7)
