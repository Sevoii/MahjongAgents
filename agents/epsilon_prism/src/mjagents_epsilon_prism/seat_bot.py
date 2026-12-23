# SPDX-License-Identifier: GPL-3.0-or-later
"""Epsilon-Prism as a seat bot: ``act(seat, riichienv.Observation) -> riichienv.Action`` (RiichiLab, mjai servers).

The new mjai events of each request go to a ``BatchedAgent`` stream of that seat; Epsilon's mjai move is matched to the
legal ``riichienv`` action with the same type, tile, consumed tiles and tsumogiri flag, so the exact copy of a tile
(red five or not, tedashi or tsumogiri) is played. Epsilon's riichi is declare + discard: the agent answers ``reach``
and sends the stored discard when the server echoes the reach.
"""
from __future__ import annotations

import json

import numpy as np
from mjagents.cuda import abandon, is_cuda_error
from riichienv import Action, ActionType, Observation

from .agent import BatchedAgent


def _norm(pai, red: bool = True):
    return pai if red or not isinstance(pai, str) else pai[:2]


def _key(m: dict, red: bool = True):
    """What identifies a move, per type (riichienv and Epsilon fill different optional fields: e.g. Epsilon's hora has
    ``pai`` and riichienv's ankan has ``pai``; neither may be compared)."""
    t = m.get("type")
    cons = tuple(sorted(_norm(c, red) for c in m.get("consumed") or []))
    if t in ("chi", "pon", "daiminkan"):
        return (t, _norm(m.get("pai"), red), cons)
    if t == "ankan":
        return (t, cons)
    if t in ("dahai", "kakan"):
        return (t, _norm(m.get("pai"), red))
    return (t,)  # hora, reach, ryukyoku, none


def match_action(move: dict, legal: list, drawn_tile=None):
    """The legal action that is `move` (mjai dict), else the same move with red fives ignored, else None. For a dahai,
    Epsilon's ``tsumogiri`` flag picks the drawn copy (tsumogiri) or another copy of that tile (tedashi)."""
    cands = [(a, json.loads(a.to_mjai())) for a in legal]
    for red in (True, False):
        want = _key(move, red)
        hits = [a for a, m in cands if _key(m, red) == want]
        if not hits:
            continue
        if move.get("type") == "dahai" and drawn_tile is not None and len(hits) > 1:
            tsumo = [a for a in hits if a.tile == drawn_tile]
            other = [a for a in hits if a.tile != drawn_tile]
            pref = tsumo if move.get("tsumogiri") else other
            if pref:
                return pref[0]
        return hits[0]
    return None


class _CpuFallback:
    """``GraphNet`` of a GPU agent that answers from a CPU one once the GPU fails, starting with the step that failed."""

    def __init__(self, net):
        self.net, self.blocks, self.error = net, [], None

    def __getattr__(self, name):
        return getattr(self.net, name)

    def reset(self):
        self.blocks, self.error = [], None
        self.net.reset()

    def add(self, block, max_rows=None):
        self.blocks.append((bytes(block), max_rows))    # the encoder's streams have moved on: a retry needs the block
        if self.error is None:
            try:
                self.net.add(block, max_rows)
            except Exception as e:
                self._failed(e)

    def finish(self) -> np.ndarray:
        if self.error is None:
            try:
                return self.net.finish()
            except Exception as e:
                self._failed(e)
        from .graphs import GraphNet
        from .model import EpsilonPrism

        abandon(EpsilonSeatBot.name, self.error, self.net)
        self.net = GraphNet(EpsilonPrism.load(device="cpu"))
        for block, max_rows in self.blocks:
            self.net.add(block, max_rows)
        self.error = None
        return self.net.finish()

    def _failed(self, error):
        if not self.net.cuda or not is_cuda_error(error):
            raise error
        self.error = error


class EpsilonSeatBot:
    name = "epsilon_prism"

    def __init__(self, device: str = "cpu", agent: BatchedAgent | None = None):
        try:
            self.agent = agent or BatchedAgent(device=device)
        except Exception as e:
            if not is_cuda_error(e):
                raise
            abandon(self.name, e)
            self.agent = BatchedAgent(device="cpu")
        if self.agent.graphs is not None and self.agent.graphs.cuda:
            self.agent.graphs = _CpuFallback(self.agent.graphs)
        self.streams: dict[int, str] = {}
        self._gen = 0
        self.stats = {"decisions": 0, "inexact": 0, "unmatched": 0, "unmatched_examples": []}

    def _stream(self, seat: int, events: list) -> str:
        if seat not in self.streams or any(e["type"] == "start_game" for e in events):
            if seat in self.streams:
                self.agent.close_stream(self.streams[seat])
            self._gen += 1
            self.streams[seat] = f"seat{seat}-{self._gen}"
            self.agent.open(self.streams[seat], seat)
        return self.streams[seat]

    def act(self, seat: int, obs: Observation) -> Action:
        return self.choose(seat, obs, obs.new_events())

    def choose(self, seat: int, obs: Observation, new_events) -> Action:
        events = [json.loads(e) if isinstance(e, str) else e for e in new_events]
        legal = obs.legal_actions()
        sid = self._stream(seat, events)
        reach_ok = any(a.action_type == ActionType.Riichi for a in legal)
        allowed = {sid} if reach_ok else ()
        r = self.agent.step({sid: events}, reach_allowed=allowed)[sid]
        while r.kind != "error" and r.held:  # events spanning several windows: answer up to the current one
            r = self.agent.step({sid: []}, reach_allowed=allowed)[sid]
        if r.kind == "error":
            raise RuntimeError(r.error)
        self.stats["decisions"] += 1
        move = r.action or {"type": "none"}
        if move.get("type") == "none":
            return next((a for a in legal if a.action_type == ActionType.Pass), legal[0] if legal else Action(ActionType.Pass))
        a = match_action(move, legal, getattr(obs, "drawn_tile", None))
        if a is None:
            self.stats["unmatched"] += 1
            if len(self.stats["unmatched_examples"]) < 10:
                self.stats["unmatched_examples"].append({"move": move, "legal": [a.to_mjai() for a in legal]})
            return next((x for x in legal if x.action_type == ActionType.Pass), legal[0])
        if _key(json.loads(a.to_mjai())) != _key(move):
            self.stats["inexact"] += 1  # red five differs
        return a

    def close(self) -> None:
        for sid in self.streams.values():
            self.agent.close_stream(sid)
        self.streams.clear()
        self.agent.close()


def _player_view(e: dict, seat: int) -> dict:
    e = dict(e)
    if e["type"] == "tsumo" and e["actor"] != seat:
        e["pai"] = "?"
    elif e["type"] == "start_kyoku":
        e["tehais"] = [h if s == seat else ["?"] * len(h) for s, h in enumerate(e["tehais"])]
    return e


def test_local(bot: EpsilonSeatBot, game_mode=2, seed=42):
    """One local game, all four seats played by `bot`. RiichiEnv's local ``new_events()`` leaves out the acting seat's
    own events, so each seat's stream is built from the omniscient ``env.mjai_log`` (masked to that seat's view)."""
    from riichienv import RiichiEnv

    env = RiichiEnv(game_mode=game_mode, seed=seed)
    seen = [0] * 4
    while not env.done():
        observations = env.get_observations()
        log = [json.loads(e) if isinstance(e, str) else e for e in env.mjai_log]
        for pid in range(4):  # one seat per step; the others get their events when they are asked
            obs = observations.get(pid)
            if obs is not None and obs.legal_actions():
                new = [_player_view(e, pid) for e in log[seen[pid]:]]
                seen[pid] = len(log)
                env.step({pid: bot.choose(pid, obs, new)})
                break
    return env.scores(), env.ranks(), env
