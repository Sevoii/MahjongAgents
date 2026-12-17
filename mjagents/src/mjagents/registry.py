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


def available() -> Dict[str, str]:
    """Registered agent names -> ``module:factory``."""
    return {ep.name: ep.value for ep in entry_points(group=GROUP)}


def factory(name: str) -> Callable:
    for ep in entry_points(group=GROUP):
        if ep.name == name:
            return ep.load()
    if ":" in name:
        mod, _, attr = name.partition(":")
        return getattr(importlib.import_module(mod), attr)
    raise KeyError(f"unknown agent {name!r}; installed: {sorted(available())} (or pass 'module:factory')")


def load_agent(name: str, **config):
    """Build agent `name` with keyword `config` (each agent documents its own options)."""
    agent = factory(name)(**config)
    if not getattr(agent, "name", None):
        agent.name = name
    return agent
