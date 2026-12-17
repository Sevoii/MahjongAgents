# SPDX-License-Identifier: MIT
"""Shared agent contract, reference agents, mjai bridge and duplicate match runner for riichienv_ext.VecEnv."""
from .baseline import FirstLegalAgent, PassiveAgent, RandomAgent
from .match import MatchResult, answer_poll, default_env_factory, make_seating, play_match
from .protocol import Agent, controlled_mask, controlled_rows, mask_bits
from .registry import available, load_agent, load_seat_bot
from .stream import Request, StreamAgent, kan_kind, mjai_to_action

__all__ = [
    "Agent", "FirstLegalAgent", "MatchResult", "PassiveAgent", "RandomAgent", "Request", "StreamAgent",
    "answer_poll", "available", "controlled_mask", "controlled_rows", "default_env_factory", "kan_kind",
    "load_agent", "load_seat_bot", "make_seating", "mask_bits", "mjai_to_action", "play_match",
]
