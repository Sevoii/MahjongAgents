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
import json
from importlib.metadata import entry_points
from typing import Callable, Dict, List, Sequence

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
    agent.options = dict(config)       # for mjagents.provenance
    return agent


def parse_option(text: str) -> tuple:
    """``KEY=VALUE`` -> (key, value), the value parsed as JSON when it is JSON."""
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise ValueError(f"expected KEY=VALUE, got {text!r}")
    try:
        return key, json.loads(value)
    except ValueError:
        return key, value


def agent_labels(names: Sequence[str]) -> List[str]:
    """Unique labels for a table of agents: the name, or ``name#i`` (i = its position) for a repeated one."""
    return [n if n not in names[:i] else f"{n}#{i}" for i, n in enumerate(names)]


def agent_options(names: Sequence[str], specs: Sequence[str]) -> Dict[str, dict]:
    """``NAME.KEY=VALUE`` options -> factory keywords per ``agent_labels`` label. NAME is an agent's name (every copy of it)
    or the label of one copy, which wins. ValueError if NAME is none of them."""
    labels = agent_labels(names)
    shared = {n: {} for n in names}
    own = {label: {} for label in labels}
    for text in specs:
        key, value = parse_option(text)
        for table, known in ((own, [x for x in labels if x not in shared]), (shared, names)):
            hit = max((n for n in known if key.startswith(n + ".")), key=len, default=None)
            if hit is not None and len(key) > len(hit) + 1:
                table[hit][key[len(hit) + 1:]] = value
                break
        else:
            raise ValueError(f"{text!r}: expected NAME.KEY=VALUE with NAME one of {sorted({*labels, *names})}")
    return {label: {**shared[n], **own[label]} for label, n in zip(labels, names)}


def load_seat_bot(name: str, **config):
    """Build seat bot `name` (entry point group ``mjagents.seat_bots``): ``act(seat, obs) -> Action``."""
    bot = factory(name, SEAT_GROUP)(**config)
    if not getattr(bot, "name", None):
        bot.name = name
    return bot
