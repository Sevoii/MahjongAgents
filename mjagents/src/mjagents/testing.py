# SPDX-License-Identifier: MIT
"""Conformance checks every agent package runs in its own tests.

    from mjagents.testing import check_agent
    def test_conformance():
        check_agent(lambda: make_agent(...), n_walls=2)

``play_match`` already rejects wrong shapes / dtypes, foreign or missing rows and illegal actions, so finishing the
games is most of the check. On top of that the agent's ``stats["fallback"]`` (``StreamAgent`` subclasses) must stay 0.
"""
from __future__ import annotations

from typing import Callable

from .baseline import RandomAgent
from .match import default_env_factory, play_match


def check_agent(make: Callable[[], object], n_walls: int = 2, seed: int = 0, slots: int = 16, threads: int = 1,
                self_play: bool = True) -> dict:
    """Play the agent 1v3 against random (all four seats) and, with `self_play`, four copies of one agent instance
    against each other. Returns the two ``MatchResult`` objects."""
    env = default_env_factory(threads=threads)
    out = {}
    agent = make()
    try:
        out["vs_random"] = play_match(env, {"agent": agent, "random": RandomAgent(seed)}, "1v3", n_walls,
                                      seed=seed, slots=slots)
        _no_fallbacks(agent)
        if self_play:
            out["self_play"] = play_match(env, {"agent": agent}, [["agent"] * 4], n_walls, seed=seed + 1000,
                                          slots=slots)
            _no_fallbacks(agent)
    finally:
        close = getattr(agent, "close", None)
        if close is not None:
            close()
    return out


def _no_fallbacks(agent) -> None:
    stats = getattr(agent, "stats", None)
    if isinstance(stats, dict) and stats.get("fallback", 0):
        raise AssertionError(f"{stats['fallback']} illegal answers replaced by fallbacks; first: "
                             f"{stats.get('fallback_examples', [])[:3]}")
