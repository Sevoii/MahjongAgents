# SPDX-License-Identifier: GPL-3.0-or-later
"""Epsilon-Prism v760 (KoutaChan/Epsilon) ported to Rust + PyTorch: VecEnv agent, seat bot and the network itself."""
from .batch import Batch, collate
from .model import EpsilonPrism, greedy_pick

__all__ = ["Batch", "collate", "EpsilonPrism", "greedy_pick", "make_agent", "make_seat_bot"]


def make_agent(device=None, batch_size: int = 256, **kw):
    """``EpsilonVecEnvAgent`` for ``riichienv_ext.VecEnv`` (mjagents protocol; sets ``exact`` after every ``act``).
    ``device`` None = cuda if available else cpu."""
    import torch

    from .vecenv import EpsilonVecEnvAgent

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    name = kw.pop("name", "epsilon_prism")
    agent = EpsilonVecEnvAgent(device=device, batch_size=batch_size, **kw)
    agent.name = name
    return agent


def make_seat_bot(device="cpu"):
    """Seat bot for one-seat-at-a-time servers: ``act(seat, riichienv.Observation) -> riichienv.Action``."""
    from .seat_bot import EpsilonSeatBot

    return EpsilonSeatBot(device=device)
