# SPDX-License-Identifier: MIT
"""Simulation on riichienv / riichienv_ext with any mjagents agent.

``simulate_discards`` / ``run_discard_simulation``: roll a hand + drawn tile out many times after each candidate discard
(walls randomized per simulation around the given tiles) and compare our seat's point change over the round.
"""
from .discard import DiscardSimResult, Position, WallMaker, run_discard_simulation, simulate_discards
from .tiles import parse_tiles

__all__ = ["DiscardSimResult", "Position", "WallMaker", "parse_tiles", "run_discard_simulation", "simulate_discards"]
