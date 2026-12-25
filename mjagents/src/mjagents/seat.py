# SPDX-License-Identifier: MIT
"""Local games for seat bots (``act(seat, riichienv.Observation) -> riichienv.Action``)."""
from __future__ import annotations

import json
from typing import Callable, List


def player_view(e: dict, seat: int) -> dict:
    """Mask an omniscient mjai event the way a server does for `seat`: others' draws and starting hands."""
    e = dict(e)
    if e["type"] == "tsumo" and e["actor"] != seat:
        e["pai"] = "?"
    elif e["type"] == "start_kyoku":
        e["tehais"] = [h if s == seat else ["?"] * len(h) for s, h in enumerate(e["tehais"])]
    return e


def round_events(events: List[dict]) -> List[dict]:
    """The events a fresh stream needs to take part in the current round: ``start_game`` and everything from the last
    ``start_kyoku`` on (which carries the full state between rounds)."""
    games = [i for i, e in enumerate(events) if e["type"] == "start_game"]
    events = events[games[-1]:] if games else events
    rounds = [i for i, e in enumerate(events) if e["type"] == "start_kyoku"]
    if not rounds:
        return list(events)
    return [e for e in events[:1] if e["type"] == "start_game"] + list(events[rounds[-1]:])


def default_action(obs):
    """What to play when a bot has no usable answer: win, else pass, else discard the drawn tile."""
    from riichienv import Action, ActionType

    legal = obs.legal_actions()
    for t in (ActionType.Tsumo, ActionType.Ron, ActionType.Pass):
        for a in legal:
            if a.action_type == t:
                return a
    discards = [a for a in legal if a.action_type == ActionType.Discard]
    drawn = getattr(obs, "drawn_tile", None)
    return next((a for a in discards if a.tile == drawn), (discards or legal or [Action(ActionType.Pass)])[-1])


def play_local(answer: Callable, game_mode=2, seed=42):
    """One local game: ``answer(seat, obs, new_events)`` plays all four seats. All seats asked at once are answered in one
    step, so competing calls and wins are resolved as on a server. RiichiEnv's local ``obs.new_events()`` leaves out the
    acting seat's own events, so `new_events` (dicts) come from the omniscient log, masked to the seat's view. Raises on
    an illegal action. Returns ``(scores, ranks, env)``."""
    from riichienv import RiichiEnv

    env = RiichiEnv(game_mode=game_mode, seed=seed)
    seen = [0] * 4
    while not env.done():
        observations = env.get_observations()
        log = [json.loads(e) if isinstance(e, str) else e for e in env.mjai_log]
        actions = {}
        for pid, obs in observations.items():
            if obs.legal_actions():
                actions[pid] = answer(pid, obs, [player_view(e, pid) for e in log[seen[pid]:]])
                seen[pid] = len(log)
        env.step(actions)
        if env.last_error:
            raise RuntimeError(f"illegal action in {actions}: {env.last_error}")
    return env.scores(), env.ranks(), env
