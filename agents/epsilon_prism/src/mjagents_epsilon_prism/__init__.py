# SPDX-License-Identifier: GPL-3.0-or-later
"""Epsilon-Prism v760 (KoutaChan/Epsilon) ported to Rust + PyTorch / native CUDA: VecEnv agent, seat bot and network."""

__all__ = ["Batch", "collate", "EpsilonPrism", "greedy_pick", "make_agent", "make_seat_bot"]


def __getattr__(name: str):
    if name in ("Batch", "collate"):
        from . import batch
        return getattr(batch, name)
    if name in ("EpsilonPrism", "greedy_pick"):
        from . import model
        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def make_agent(device="cpu", batch_size: int = 256, **kw):
    """``EpsilonVecEnvAgent`` for ``riichienv_ext.VecEnv`` (mjagents protocol; sets ``exact`` after every ``act``)."""
    from .vecenv import EpsilonVecEnvAgent

    name = kw.pop("name", "epsilon_prism")
    agent = EpsilonVecEnvAgent(device=device, batch_size=batch_size, **kw)
    agent.name = name
    return agent


def make_seat_bot(device="cpu"):
    """Seat bot for one-seat-at-a-time servers: ``act(seat, riichienv.Observation) -> riichienv.Action``."""
    from .seat_bot import EpsilonSeatBot

    return EpsilonSeatBot(device=device)
