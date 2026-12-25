# SPDX-License-Identifier: MIT
"""The agent contract every package under ``agents/`` implements.

An agent plays some of the seats of a ``riichienv_ext.VecEnv`` through its raw ``poll()`` dict:

* ``act(poll) -> int16[n_decisions]``: one answer per decision row of the poll. Rows of seats the agent does not
  control are ``-1``. An answer is a Mortal-46 action id (0-33 discard, 34-36 red-five discard, 37 riichi,
  38-40 chi low/mid/high, 41 pon, 42 kan, 43 win, 44 kyuushu, 45 pass) inside the row's ``mask``; on a
  ``kan_select`` row it is the tile type 0-33 to kan.
* ``controlled``: settable attribute, ``None`` (all seats), ``bool[n_games, 4]`` or ``callable(poll) -> bool[n_games,
  4]``. Match runners set it before every ``act`` call.

Optional:

* ``needs_omniscient = True``: the runner polls with ``env.poll(omniscient=True)`` (live tokenizers need the full
  stream; the agent itself must still only use its own seats' view).
* ``commit(actions)``: called with the merged answers of all agents right before ``env.step(actions)``.
* ``exact``: after ``act``, an ``int32[n_decisions]`` attribute (-1 = none) picking one entry of each row's legal
  engine-action list (``leg_offsets``); runners then call ``env.step(actions, exact=exact)`` so the engine plays that
  exact action (e.g. tedashi vs tsumogiri, a call with or without the red five) instead of its Mortal-46 tie-break.
* ``lane(k)`` and ``submit(poll)``: several VecEnvs taking turns on one network. ``lane(k)`` is the agent of VecEnv ``k`` (0:
  the agent itself) with its own streams; ``submit`` starts on a poll without waiting for the GPU and ``act`` with the same
  poll finishes it.
* ``reset()``: forget all per-stream state. Runners call it before each new VecEnv: first on the agent, then on every lane
  they use. On the agent itself it also covers its lanes.
* ``close()``: release engines / threads.
* ``weights_path``: the weights file, for ``mjagents.provenance``.
* ``stats``: a dict of counters. ``play_match`` reports the integers and warns when ``fallback``, ``errors`` or
  ``move_mismatch`` went up.

A stream can only start with a game: turning ``controlled`` on for a seat in the middle of one, after its events were
skipped, is an error.
* ``name``: a short label used in match tables.

Each agent package exposes a factory ``make_agent(**config) -> Agent`` and registers it under the entry point group
``mjagents.agents`` (see ``mjagents.registry``), so runners load agents by name and never import them directly.
That keeps differently licensed agents out of the MIT code that drives them.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Protocol, Union, runtime_checkable

import numpy as np

Poll = Mapping[str, Any]
Controlled = Union[None, np.ndarray, Callable[[Poll], np.ndarray]]

N_ACTIONS = 46
A_RIICHI, A_CHI_LOW, A_CHI_MID, A_CHI_HIGH, A_PON, A_KAN, A_WIN, A_KYUUSHU, A_PASS = range(37, 46)


@runtime_checkable
class Agent(Protocol):
    controlled: Controlled

    def act(self, poll: Poll) -> np.ndarray: ...


def controlled_mask(agent, poll: Poll) -> Optional[np.ndarray]:
    """The agent's ``controlled`` resolved for this poll: ``bool[n_games, 4]`` or None (= every seat)."""
    c = agent.controlled
    if callable(c):
        c = c(poll)
    return None if c is None else np.asarray(c, bool)


def controlled_rows(agent, poll: Poll) -> np.ndarray:
    """``bool[n_decisions]``: the decision rows of this poll the agent must answer."""
    n = int(poll["n_decisions"])
    ctrl = controlled_mask(agent, poll)
    if ctrl is None:
        return np.ones(n, bool)
    return ctrl[poll["game_idx"], poll["seat"]]


def mask_bits(mask: np.ndarray) -> np.ndarray:
    """``uint64[n]`` legal masks -> ``bool[n, 64]``."""
    m = np.asarray(mask, dtype=np.uint64)
    return ((m[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(bool)
