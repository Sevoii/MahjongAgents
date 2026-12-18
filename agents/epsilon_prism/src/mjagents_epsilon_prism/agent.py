# SPDX-License-Identifier: GPL-3.0-or-later
"""Epsilon-Prism v760 as an mjai agent: the Rust service tracks state and encodes (mjagents_epsilon_prism.service), PyTorch scores.

    agent = BatchedAgent(device="cpu", max_batch=256)          # starts the Rust service, loads the weights
    agent.open("t1-s0", seat=0); agent.open("t2-s3", seat=3)
    replies = agent.step({"t1-s0": new_events_a, "t2-s3": new_events_b})     # one service step + one forward pass
    replies["t1-s0"].action                                    # mjai dict ({"type": "none"} when there is nothing to do)

    bot = EpsilonBot(seat=2)                                   # single-stream wrapper
    bot.react(events) -> mjai action

Per step: one service step for all streams, then every decision is collated into one batch per `max_batch`
decisions (chunks beyond it), one forward each, and greedy_pick (GreedyPlayer rule: best score, ties -> lowest legal
index).  Riichi: Epsilon's RIICHI_DAHAI is one move; the agent answers {"type":"reach"} and keeps the discard, which is
sent when the server's echo of our reach arrives (the service then reports reach_followup).  A server that does not
echo `reach` must be served with `deliver_followup(stream)` (the pending discard is otherwise never sent).

Events that cross a decision window: the service answers the first window and does not apply the rest; the agent holds
the remainder (`AgentReply.held`) and applies it at the next `step` for that stream (streams with held events are stepped
even if the caller gives them no new events, and are included in the result).  Windows can therefore never be lost.
"""
import itertools
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .batch import collate
from .model import EpsilonPrism, greedy_pick
from .service import EpsilonService, StepItem

NONE = {"type": "none"}


@dataclass
class AgentReply:
    stream: str
    action: dict                  # mjai message to send ({"type": "none"} = pass / nothing to do)
    kind: str                     # none | forced | decision | reach_followup | error
    index: int | None = None      # index into the legal list (decision / forced)
    code: int | None = None       # Action.toIndex() of the chosen action
    dkind: str | None = None
    cause_event: int | None = None         # index (in this stream's event list) of the event that caused the decision
    scores: np.ndarray | None = None       # return_scores: network scores in legal order
    embedding: np.ndarray | None = None    # return_embeddings: round_state y_G [256]
    legal: list = field(default_factory=list)
    error: str | None = None
    held: int = 0                          # events of this stream still held back (resent by the next step)
    repairs: int = 0                       # own tedashi flags repaired so far (service)
    possible_mismatch: dict | None = None  # difference between the service's legal set and the server's possible_actions


class BatchedAgent:
    _ids = itertools.count()

    def __init__(self, model=None, service=None, device="cpu", max_batch=256, return_scores=False,
                 return_embeddings=False, threads=None, followup_timeout=None, ryukyoku_actor=True, ryukyoku_reason=None):
        """followup_timeout: seconds after which a pending riichi discard is forgotten (None = never).
        ryukyoku_actor / ryukyoku_reason shape the kyushu kyuhai reply: the service sends {"type":"ryukyoku","actor":seat};
        `ryukyoku_actor=False` drops the actor, `ryukyoku_reason="kyushu_kyuhai"` adds a reason field."""
        if threads:
            torch.set_num_threads(threads)
        self.device = device
        self.model = model or EpsilonPrism.load(device=device)
        self.service = service or EpsilonService()
        self._own_service = service is None
        self.max_batch = max_batch
        self.return_scores = return_scores
        self.return_embeddings = return_embeddings
        self.followup_timeout = followup_timeout
        self.ryukyoku_actor, self.ryukyoku_reason = ryukyoku_actor, ryukyoku_reason
        self.pending_discard = {}      # stream -> (dahai message, time) to send after our reach is echoed
        self.held = {}                 # stream -> events not yet applied (a window was answered first)
        self.timing = dict(collate=0.0, forward=0.0, decisions=0, steps=0)

    # ------------------------------------------------------------------ streams
    def open(self, stream, seat, **kw):
        self.service.open(stream, seat, **kw)

    def close_stream(self, stream):
        self.pending_discard.pop(stream, None)
        self.held.pop(stream, None)
        self.service.close_stream(stream)

    def close(self):
        if self._own_service:
            self.service.close()

    # ------------------------------------------------------------------ riichi follow-up
    def pending_followup(self, stream):
        """The riichi discard waiting for the reach echo of `stream` (None if none or expired)."""
        p = self.pending_discard.get(stream)
        if p is None:
            return None
        if self.followup_timeout is not None and time.monotonic() - p[1] > self.followup_timeout:
            del self.pending_discard[stream]
            return None
        return p[0]

    def deliver_followup(self, stream):
        """For servers that do not echo `reach`: take the pending dahai now (None if nothing is pending)."""
        m = self.pending_followup(stream)
        self.pending_discard.pop(stream, None)
        return m

    # ------------------------------------------------------------------ step
    def step(self, events, reach_allowed=(), possible_actions=None, assume_reach_accepted=()):
        """events: {stream: [new mjai events]}.  Returns {stream: AgentReply} for the streams in `events` and for streams
        with held events.  possible_actions: {stream: server's possible actions (mjai)}."""
        possible_actions = possible_actions or {}
        todo_streams = list(events) + [s for s in self.held if s not in events]
        sent, items = {}, []
        for s in todo_streams:
            evs = self.held.pop(s, []) + list(events.get(s, []))
            sent[s] = evs
            items.append(StepItem(s, evs, s in reach_allowed, possible_actions.get(s), s in assume_reach_accepted))
        replies = self.service.step(items)
        out, todo = {}, []
        for r in replies:
            rest = sent[r.stream][r.consumed:] if r.kind != "error" else []
            if rest:
                self.held[r.stream] = rest
            common = dict(held=len(rest), repairs=r.repairs, possible_mismatch=r.possible_mismatch)
            if r.kind == "error":
                self.pending_discard.pop(r.stream, None)
                self.held.pop(r.stream, None)
                out[r.stream] = AgentReply(r.stream, NONE, "error", error=r.error, **common)
            elif r.kind == "none":
                pend = self.deliver_followup(r.stream) if r.reach_followup else None
                if pend is not None:
                    out[r.stream] = AgentReply(r.stream, pend, "reach_followup", **common)
                else:
                    out[r.stream] = AgentReply(r.stream, NONE, "none", **common)
            elif r.kind == "forced":
                self.pending_discard.pop(r.stream, None)
                out[r.stream] = self._reply(r, 0, None, None, common)
            else:
                todo.append((r, common))
        for i in range(0, len(todo), self.max_batch):
            chunk = todo[i:i + self.max_batch]
            t0 = time.perf_counter()
            batch = collate([r.decision for r, _ in chunk]).to(self.device)
            t1 = time.perf_counter()
            with torch.inference_mode():
                res = self.model(batch)
                picks = res["greedy"].cpu().numpy()
                scores = [s.cpu().numpy() for s in res["scores_ragged"]] if self.return_scores else None
                emb = res["round_state"].cpu().numpy() if self.return_embeddings else None
            self.timing["collate"] += t1 - t0
            self.timing["forward"] += time.perf_counter() - t1
            self.timing["decisions"] += len(chunk)
            for j, (r, common) in enumerate(chunk):
                out[r.stream] = self._reply(r, int(picks[j]), scores[j] if scores else None, emb[j] if emb is not None else None, common)
        self.timing["steps"] += 1
        return out

    def _reply(self, r, pick, scores, emb, common):
        entry = r.legal[pick]
        if entry.followup is not None:
            self.pending_discard[r.stream] = (entry.followup, time.monotonic())
        else:
            self.pending_discard.pop(r.stream, None)
        action = entry.mjai
        if action["type"] == "ryukyoku":
            action = dict(action)
            if not self.ryukyoku_actor:
                action.pop("actor", None)
            if self.ryukyoku_reason:
                action["reason"] = self.ryukyoku_reason
        return AgentReply(r.stream, action, r.kind, index=pick, code=entry.code, dkind=r.dkind,
                          cause_event=r.decision.meta["cause_event"] if r.decision is not None else None, scores=scores,
                          embedding=emb, legal=r.legal, **common)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class EpsilonBot:
    """One seat of one game: react(new events) -> the mjai message to send."""

    def __init__(self, seat, agent=None, **agent_kwargs):
        self.agent = agent or BatchedAgent(**agent_kwargs)
        self._own_agent = agent is None
        self.stream = f"bot-{next(BatchedAgent._ids)}"
        self.agent.open(self.stream, seat)
        self.last = None

    def react(self, events, reach_allowed=False):
        r = self.agent.step({self.stream: events}, reach_allowed={self.stream} if reach_allowed else ())[self.stream]
        if r.kind == "error":
            raise RuntimeError(r.error)
        self.last = r
        return r.action

    def close(self):
        self.agent.close_stream(self.stream)
        if self._own_agent:
            self.agent.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
