# SPDX-License-Identifier: MIT
"""Model S: a round-format transformer policy over riichienv_ext token streams.

    from mjagents_model_s import make_agent
    agent = make_agent()                      # VecEnv agent (mjagents protocol)
    bot = make_seat_bot()                     # one seat at a time: bot.act(seat, riichienv.Observation) -> Action
"""
from .paths import default_checkpoint


def make_agent(checkpoint=None, device=None, **kw):
    """``ModelAgent`` for ``riichienv_ext.VecEnv``. Keywords are those of ``ModelAgent`` (greedy, temperature, amp,
    batch_size, kv_cache, ...). On CPU the default autocast is turned off."""
    import torch

    from .agent import ModelAgent

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not str(device).startswith("cuda"):
        kw.setdefault("amp", None)
    kw.setdefault("name", "model_s")
    return ModelAgent(str(checkpoint or default_checkpoint()), device=device, **kw)


def make_seat_bot(checkpoint=None, device=None):
    from .seat_bot import ModelSSeatBot

    return ModelSSeatBot(checkpoint=checkpoint, device=device)


__all__ = ["default_checkpoint", "make_agent", "make_seat_bot"]
