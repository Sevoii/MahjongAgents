# SPDX-License-Identifier: MIT
"""Find agents by name through the ``mjagents.agents`` entry point group.

An agent package declares, in its ``pyproject.toml``::

    [project.entry-points."mjagents.agents"]
    model_s = "mjagents_model_s:make_agent"

and ``load_agent("model_s", checkpoint=...)`` then builds it. Runners (``mjagents.match``, ``riichilab``) only ever go
through this registry, so they never import an agent's code (or its license) themselves. ``module:factory`` strings
work too, for agents that are not installed as packages.
"""
from __future__ import annotations

import importlib
from importlib.metadata import entry_points
from typing import Callable, Dict

GROUP = "mjagents.agents"
SEAT_GROUP = "mjagents.seat_bots"   # one seat at a time: act(seat, riichienv.Observation) -> riichienv.Action


def available(group: str = GROUP) -> Dict[str, str]:
    """Registered names -> ``module:factory`` (VecEnv agents, or seat bots with ``group=SEAT_GROUP``)."""
    return {ep.name: ep.value for ep in entry_points(group=group)}


def factory(name: str, group: str = GROUP) -> Callable:
    for ep in entry_points(group=group):
        if ep.name == name:
            return ep.load()
    if ":" in name:
        mod, _, attr = name.partition(":")
        return getattr(importlib.import_module(mod), attr)
    raise KeyError(f"unknown name {name!r} in {group}; installed: {sorted(available(group))} (or pass 'module:factory')")


def load_agent(name: str, **config):
    """Build agent `name` with keyword `config` (each agent documents its own options)."""
    agent = factory(name)(**config)
    if not getattr(agent, "name", None):
        agent.name = name
    return agent


def load_seat_bot(name: str, **config):
    """Build seat bot `name` (entry point group ``mjagents.seat_bots``): ``act(seat, obs) -> Action``."""
    bot = factory(name, SEAT_GROUP)(**config)
    if not getattr(bot, "name", None):
        bot.name = name
    return bot
