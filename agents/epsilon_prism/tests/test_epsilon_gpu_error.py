# SPDX-License-Identifier: GPL-3.0-or-later
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("epsilon_rs")
from mjagents_epsilon_prism.model import DEFAULT_WEIGHTS  # noqa: E402

pytestmark = pytest.mark.skipif(not DEFAULT_WEIGHTS.with_suffix(".safetensors").is_file() or not torch.cuda.is_available(),
                                reason="needs the weights and a GPU")


@pytest.mark.parametrize("where", ["add", "finish"])
def test_goes_on_after_a_gpu_error(where, monkeypatch):
    from mjagents_epsilon_prism import make_seat_bot
    from mjagents_epsilon_prism.seat_bot import test_local
    bot = make_seat_bot(device="cuda")
    net = bot.agent.graphs.net
    calls, real = [], getattr(net, where)

    def failing(*a):
        calls.append(1)
        if len(calls) == 20:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(*a)

    monkeypatch.setattr(net, where, failing)
    with pytest.warns(RuntimeWarning, match="continuing on the CPU"):
        _, ranks, _ = test_local(bot, game_mode=0, seed=7)
    assert sorted(ranks) == [1, 2, 3, 4] and not bot.agent.graphs.cuda and bot.stats["unmatched"] == 0
    assert len(calls) == 20
