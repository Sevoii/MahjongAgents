# SPDX-License-Identifier: GPL-3.0-or-later
"""Epsilon-Prism (v4.0 or v760) as an mjai agent: the Rust service tracks state and encodes (mjagents_epsilon_prism.service), PyTorch scores.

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

from . import tables as T
from .batch import collate, collate_view
from .model import Precision, check_version, load_model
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
                 return_embeddings=False, threads=None, followup_timeout=None, ryukyoku_actor=True, ryukyoku_reason=None,
                 graphs=True, amp="fp16", version=None):
        """version: "v4.0" (the default, unless $EPSILON_WEIGHTS names other weights) or "v760"; or pass a loaded ``model``.
        followup_timeout: seconds after which a pending riichi discard is forgotten (None = never).
        ryukyoku_actor / ryukyoku_reason shape the kyushu kyuhai reply: the service sends {"type":"ryukyoku","actor":seat};
        `ryukyoku_actor=False` drops the actor, `ryukyoku_reason="kyushu_kyuhai"` adds a reason field.
        graphs: run the fused network (graphs.GraphNet: CUDA graphs on a GPU; max_batch <= 256), not the reference (v760 only).
        amp: "fp16" | "bf16" | "tf32" | "fp32" / None (``model.Precision``; CUDA only: the CPU always runs fp32)."""
        if threads:
            torch.set_num_threads(threads)
        self.device = device
        self.model = model or load_model(version, device=device)
        self.version = self.model.version
        if model is not None:
            check_version(version, self.version)
        v760 = self.version == "v760"
        if not v760 and (return_embeddings or not graphs):
            raise ValueError("Epsilon-Prism v4.0 has one network implementation (no graphs=False) and returns no embeddings")
        self.graphs = None
        self.prec = Precision(amp if str(device).startswith("cuda") else None)
        if v760 and str(device).startswith("cuda"):   # id checks on the host batch: on the device each one is a sync
            self.model.check_ids, self.model.check_ids_on_host = False, True
        if graphs:
            from .graphs import GraphNet
            self.graphs = GraphNet(self.model, amp=self.prec.amp)
            max_batch = min(max_batch, self.graphs.max_rows())
        self.service = service or EpsilonService(version=self.version)
        self._own_service = service is None
        if self.service.version != self.version:
            raise ValueError(f"the service encodes for {self.service.version}, the network is {self.version}")
        self.max_batch = max_batch
        self.return_scores = return_scores
        self.return_embeddings = return_embeddings
        self.followup_timeout = followup_timeout
        self.ryukyoku_actor, self.ryukyoku_reason = ryukyoku_actor, ryukyoku_reason
        self.pending_discard = {}      # stream -> (dahai message, time) to send after our reach is echoed
        self.held = {}                 # stream -> events not yet applied (a window was answered first)
        self.timing = dict(collate=0.0, forward=0.0, decisions=0, steps=0)
        self.merged = True             # rust service: one multi-decision block per step (collate_view), no per-decision parse
        self.pipeline = 2              # CUDA graphs: split a step into up to this many groups (service || GPU) ...
        self.pipeline_min = 16         # ... of at least this many streams each
        self.encode_threads = 1        # `submit_native`: threads that encode a group (streams share nothing)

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
        # pipelined: the service encodes group g+1 while the GPU runs group g's network; one sync at the end
        k = max(1, min(self.pipeline, len(items) // self.pipeline_min)) if self._gpu_graphs() else 1
        out, launched = {}, []
        if self.version != "v760" or (self.graphs is not None and self.merged and self.service.backend == "rust" and not (
                self.return_scores or self.return_embeddings)):
            self._step_graphs(items, sent, out, k)
            self.timing["steps"] += 1
            return out
        for g in range(k):
            grp = items[g * len(items) // k:(g + 1) * len(items) // k]
            todo = self._service_step(grp, sent, out)
            for i in range(0, len(todo), self.max_batch):
                launched.append(self._launch(todo[i:i + self.max_batch]))
        t1 = time.perf_counter()
        if launched:
            with torch.inference_mode(), self.prec:
                picks = torch.cat([res["greedy"] for _, res in launched]).cpu().numpy()   # waits for the GPU once
            p0 = 0
            for chunk, res in launched:
                scores = [x.cpu().numpy() for x in res["scores_ragged"]] if self.return_scores else None
                emb = res["round_state"].cpu().numpy() if self.return_embeddings else None
                for j, (r, common) in enumerate(chunk):
                    out[r.stream] = self._reply(r, int(picks[p0 + j]), scores[j] if scores else None,
                                                emb[j] if emb is not None else None, common)
                p0 += len(chunk)
        self.timing["forward"] += time.perf_counter() - t1
        self.timing["steps"] += 1
        return out

    def _gpu_graphs(self):
        return self.graphs is not None and self.graphs.cuda

    def _step_graphs(self, items, sent, out, k):
        """Fused network: per group of streams, the service step (CPU) then the backbone graph replay (GPU, queued,
        so it runs while the next group is encoded); then one head pass over every decision of the step and a single
        wait for the picks."""
        decided = []
        self.graphs.reset()
        for g in range(k):
            todo = self._service_step(items[g * len(items) // k:(g + 1) * len(items) // k], sent, out)
            if not todo:
                continue
            view = todo[0][0].view
            order = sorted(range(len(todo)), key=lambda i: todo[i][0].row)
            if [todo[i][0].row for i in order] != list(range(view.D)) or any(r.view is not view for r, _ in todo):
                raise RuntimeError("merged decisions are not the rows of one view")
            t0 = time.perf_counter()
            self.graphs.add(view.block, self.max_batch)
            self.timing["forward"] += time.perf_counter() - t0
            decided += [todo[i] for i in order]
        t0 = time.perf_counter()
        scores = None
        if self.return_scores:          # (v4.0: here; v760's come from the reference head)
            picks, scores = self.graphs.finish(scores=True)
        else:
            picks = self.graphs.finish()
        self.timing["forward"] += time.perf_counter() - t0
        self.timing["decisions"] += len(decided)
        for j, (r, common) in enumerate(decided):
            out[r.stream] = self._reply(r, int(picks[j]), scores[j] if scores else None, None, common)

    def decide_native(self, native, n_req):
        """The network's pick (Epsilon legal-list index) of every request of an ``epsilon_rs.NativeAgent`` poll that needs
        one: requests are encoded in groups (Rust), each group's backbone queued on the GPU (CUDA graphs) while the next is
        encoded, then one head pass over all of them and one wait. Returns int64 picks in row order."""
        return self.collect_native(self.submit_native(native, n_req))

    def submit_native(self, native, n_req, groups=None):
        """``decide_native`` up to the wait: everything is encoded and queued. The result goes to ``collect_native``; other
        steps (of other ``NativeAgent``s) may be submitted before that. ``groups``: instead of up to ``pipeline`` (1: when
        the GPU has another step to work on meanwhile, one large batch is cheaper than starting early)."""
        from .encoded import View
        k = max(1, min(groups or self.pipeline, n_req // self.pipeline_min)) if self._gpu_graphs() else 1
        picks = []
        if self.graphs is not None:
            self.graphs.reset()
        for g in range(k):
            t0 = time.perf_counter()
            block, rows = native.encode(g * n_req // k, (g + 1) * n_req // k, self.encode_threads)
            t1 = time.perf_counter()
            self.timing["service"] = self.timing.get("service", 0.0) + t1 - t0
            if not rows:
                continue
            self.timing["decisions"] += rows
            if self.graphs is not None:
                self.graphs.add(block, self.max_batch)      # (its range checks replace check_view_ids)
            else:                                           # reference network: whole forward per chunk
                view = View(self.service._shard, None, block, raw=True)
                if self.model.check_ids_on_host:
                    self.model.check_view_ids(view)
                for r0 in range(0, rows, self.max_batch):
                    with torch.inference_mode(), self.prec:
                        batch = collate_view(view, r0, min(rows, r0 + self.max_batch)).to(self.device)
                        picks.append(self.model(batch)["greedy"])
            self.timing["forward"] += time.perf_counter() - t1
        t0 = time.perf_counter()
        job = self.graphs.submit() if self.graphs is not None else picks
        self.timing["forward"] += time.perf_counter() - t0
        return job

    def collect_native(self, job):
        t0 = time.perf_counter()
        if self.graphs is not None:
            out = self.graphs.collect(job)
        else:
            out = torch.cat(job).cpu().numpy().astype(np.int64) if job else np.zeros(0, np.int64)
        self.timing["forward"] += time.perf_counter() - t0
        return out

    def _service_step(self, items, sent, out):
        """One service step for `items`; non-decisions go to `out`, decisions are returned as (reply, common)."""
        todo = []
        if not items:
            return todo
        for r in self.service.step(items, merged=self.merged):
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
        return todo

    def _launch(self, chunk):
        """Collate a chunk of decisions and queue its forward pass (no wait for the GPU). Returns (chunk, outputs)."""
        t0 = time.perf_counter()
        if chunk[0][0].view is not None:      # merged step: the chunk is a run of consecutive rows of one view
            r0 = chunk[0][0].row
            if [r.row for r, _ in chunk] != list(range(r0, r0 + len(chunk))):
                raise RuntimeError("merged decisions are not consecutive rows")
            batch = collate_view(chunk[0][0].view, r0, r0 + len(chunk))
        else:
            batch = collate([r.decision for r, _ in chunk])
        if self.model.check_ids_on_host:
            self.model.check_batch_ids(batch)        # on the CPU: the device-side check would sync every pack
        view, states = chunk[0][0].view, None
        if self.graphs is not None and view is not None:
            states = self.graphs.states(view.block, r0, r0 + len(chunk))
        batch = batch.to(self.device)
        t1 = time.perf_counter()
        with torch.inference_mode(), self.prec:
            res = self.model(batch, states=states)
        self.timing["collate"] += t1 - t0
        self.timing["forward"] += time.perf_counter() - t1
        self.timing["decisions"] += len(chunk)
        return chunk, res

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
                          cause_event=_cause_event(r), scores=scores,
                          embedding=emb, legal=r.legal, **common)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _cause_event(r):
    if r.view is not None:
        return int(r.view.meta["cause_event"][r.row])
    return r.decision.meta["cause_event"] if r.decision is not None else None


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
