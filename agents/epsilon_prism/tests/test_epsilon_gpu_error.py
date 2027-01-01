# SPDX-License-Identifier: GPL-3.0-or-later
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("epsilon_rs")
from mjagents_epsilon_prism.model import VERSIONS  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("version", list(VERSIONS))
@pytest.mark.parametrize("where", ["add", "finish"])
def test_goes_on_after_a_gpu_error(where, version, monkeypatch):
    if not Path(f"{VERSIONS[version]}.safetensors").is_file():
        pytest.skip(f"needs the {version} weights")
    from mjagents_epsilon_prism import make_seat_bot
    from mjagents_epsilon_prism.seat_bot import test_local
    bot = make_seat_bot(device="cuda", version=version)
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
    assert sorted(ranks) == [1, 2, 3, 4] and not bot.agent.graphs.cuda and bot.agent.graphs.model.version == version and bot.stats["unmatched"] == 0
    assert len(calls) == 20
