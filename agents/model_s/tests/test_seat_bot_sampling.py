# SPDX-License-Identifier: MIT
"""The seat bot's ``temperature``: sampled moves, repeatable by seed, unchanged by a switch to the CPU."""
import pytest

from mjagents_model_s.paths import DEFAULT_NAME, WEIGHTS_DIR

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not (WEIGHTS_DIR / DEFAULT_NAME / "model.safetensors").is_file(),
                                reason="Model S weights not present (see weights/README.md)")


def _play(fail_at=None, **kw):
    from mjagents_model_s import make_seat_bot
    from mjagents_model_s.seat_bot import test_local
    bot = make_seat_bot(device="cpu", **kw)
    decide, moves = bot.agent._decide, []

    def failing(samples):
        moves.append(1)
        if len(moves) == fail_at:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return decide(samples)

    bot.agent._decide = failing
    return test_local(bot, game_mode=0, seed=7)[:2]


def test_sampling_is_repeatable_and_not_the_top_move():
    a = _play(temperature=1.0, seed=1)
    assert a == _play(temperature=1.0, seed=1)
    assert len({str(x) for x in (a, _play(temperature=1.0, seed=2), _play())}) > 1


def test_low_temperature_plays_the_top_move():
    assert _play(temperature=1e-4, seed=1) == _play()


def test_gpu_error_keeps_the_draws():
    with pytest.warns(RuntimeWarning, match="continuing on the CPU"):
        got = _play(fail_at=10, temperature=1.0, seed=1)
    assert got == _play(temperature=1.0, seed=1)


def test_temperature_must_be_positive():
    from mjagents_model_s import make_seat_bot
    with pytest.raises(ValueError, match="temperature"):
        make_seat_bot(device="cpu", temperature=0)
