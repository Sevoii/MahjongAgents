# SPDX-License-Identifier: MIT
"""pxr (PxR policy, Shintaro Minami's pxr-mahjong) as a player on a batched ``riichienv_ext.VecEnv``.

    from mjagents import load_agent
    agent = load_agent("pxr")                        # pxr_rs seats + the PxR runner; the published weights by default
    actions = agent.act(env.poll())                  # Mortal-46 id per decision row (-1 on seats it does not control)
    env.step(actions, exact=agent.exact)             # the engine then plays exactly the move pxr chose

Upstream's player reads, per decision, the seat's masked mjai events since its last decision, its riichienv legal
actions and the tile it has just drawn (``PxrPlayer.act_batch``). The poll carries all three, and ``pxr_rs.Seats``
takes them from its arrays as they are (``observe``, ``pxr_rs/src/play/poll.rs``):

* the events: each controlled (game, seat) perspective stream;
* the legal actions: the row's legal list (``leg_type``, ``leg_tile``, ``leg_consumed``: riichienv action types and
  136-ids);
* the drawn tile: the tile of the row's tsumogiri discard (the engine's ``drawn_tile``; none after a call or on a
  reaction).

``pxr_rs.Seats`` answers every row with a place in its legal list, so ``exact`` is that place and ``actions`` its
Mortal-46 id (``leg_idx``). Forced moves (one legal action, the discard that pxr chose with its riichi) come back
at once; the rest go through the policy in one batch (more only if one game after another brings a whole round's
events).

``play_match(lanes=2)`` splits the games into pools that take turns: ``submit`` queues a poll's work on the GPU and
returns, ``act`` with the same poll waits for it. The pools (``lane``) share one network, each with its own games'
states in it. ``json=True`` hands the events over as mjai lines instead (``Seats.add``, upstream's own way: the
reference for ``observe``).
"""
from __future__ import annotations

import json as jsonlib
import os
import time
from typing import Dict, List, Optional

import numpy as np

from mjagents.protocol import controlled_mask
from mjagents.stream import poll_events, poll_lists

SLOTS = 256                 # games held at first (the runner's carried states; grown when more are held)
ROWS = 512                  # decisions a batch has room for at first (grown when a poll brings more)
SMALL = (16, 32, 64, 96)    # micro-batches beside the runner's 170 on the CUDA kernels, for what is left over
SMALL_EVENTS = (16, 48, 112)                     # and beside its 256 events
NO_TILE = 255
SAMPLES = ("deterministic", "stochastic")


def default_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class _Net:
    """The runner that the pools of games share, with a range of its games' states for each."""

    def __init__(self, path, device: str, threads: int):
        self.path, self.device, self.threads = path, device, threads
        self.slots, self.rows, self.used, self.run = SLOTS, ROWS, 0, None
        self.run = self._load()

    def _load(self):
        from .model.runner import kernels_missing, load_runner
        cuda = self.device.startswith("cuda") and kernels_missing() is None
        return load_runner(self.path, self.slots, self.rows, fallback=True, device=self.device, inductor=False,
                           threads=self.threads, **(dict(sizes=SMALL, event_sizes=SMALL_EVENTS) if cuda else {}))

    def ensure(self, slots: int = 0, rows: int = 0):
        """Room for this many games' states and decisions a batch: a new runner if it is more than ever, the states
        kept."""
        if slots <= self.slots and rows <= self.rows:
            return
        self.slots = max(self.slots, slots)
        while self.rows < rows:
            self.rows *= 2
        old = self.run
        if old.f.dev.type == "cuda":
            import torch
            torch.cuda.synchronize()                 # another pool's work may still run on the old one's graphs
        self.run = self._load()
        self.run.f.take_slots(old.f)

    def reserve(self, n: int) -> int:
        """States for n games: the first one's number."""
        at, self.used = self.used, self.used + n
        if self.used > self.slots:
            self.ensure(slots=max(self.used, 2 * self.slots))     # doubled: every growth builds the runner again
        return at


class PxrVecEnvAgent:
    """pxr for the (game, seat) streams it controls. ``controlled``: bool[n_games, 4], a callable of the poll, or None
    for every seat. After ``act`` the attribute ``exact`` (int32[n_decisions]) holds, per answered row, the index in
    the row's legal list of pxr's move: pass it on as ``env.step(actions, exact=agent.exact)``.

    Args:
        weights: A registered model's name (``mjagents_pxr.paths.models()``; default: the catalogue's "default",
            downloaded into ``agents/pxr/weights`` the first time) or a ``.pt`` path.
        device: "cuda", "mps" or "cpu" (default: a GPU if there is one).
        sample: "deterministic" (the legal action with the highest probability) or "stochastic" (drawn by the
            policy's probabilities, seeded by ``seed``).
        threads: On the CPU, torch's threads (0: by each batch's size, as upstream) and the seats' writer threads (0:
            one on the CPU, else up to 16).
        json: Hand the events to the seats as mjai lines (slow; the reference for the direct way).
    """

    name = "pxr"

    def __init__(self, weights=None, device: Optional[str] = None, sample: str = "deterministic", seed: int = 0,
                 threads: int = 0, controlled=None, name: str = "pxr", json: bool = False, _of=None):
        import torch

        from .accel.stage import Mirror
        from .paths import checkpoint, default_model
        if sample not in SAMPLES:
            raise ValueError(f"sample={sample!r}: one of {SAMPLES}")
        self.name, self.controlled, self.json = name, controlled, json
        self.weights = weights or default_model()
        self.path = self.weights_path = checkpoint(self.weights) if _of is None else _of.path
        self.device = device or default_device()
        self.sample, self.threads, self.seed = sample, threads, seed
        self.gen = torch.Generator().manual_seed(seed)
        self.net = _of.net if _of is not None else _Net(self.path, self.device, threads)
        dev = self.net.run.f.dev.type
        self._writers = threads or (1 if dev == "cpu" else min(16, os.cpu_count() or 1))
        self.buf, self.mirror = None, Mirror()
        self._range = (0, 0)                         # its games' states in the network: the first one and how many
        self._lanes: List[PxrVecEnvAgent] = []
        self._root = _of is None
        self.exact = np.zeros(0, np.int32)
        self.reset()

    @property
    def run(self):
        return self.net.run

    def reset(self):
        """Forget every game (the next poll may come from another VecEnv), the lanes' too."""
        self._forget()
        self._range = (0, 0)
        self.gen.manual_seed(self.seed)
        if self._root:
            self.net.used = 0
            for a in self._lanes:
                a.reset()

    def _forget(self):
        self.seats, self._submitted = None, None
        self._lines: Dict[tuple, List[str]] = {}
        self.stats = {"decisions": 0, "forced": 0, "asked": 0, "new_games": 0, "t_events": 0.0, "t_decide": 0.0}

    def close(self):
        self.seats, self._submitted, self.buf = None, None, None        # (`stats` stay readable)

    def describe(self) -> dict:
        f = self.run.f
        return {"kind": "pxr", "weights": str(self.weights), "path": str(self.path), "device": self.device,
                "kernels": self.run.kernels is not None, "dtype": str(f.dt).split(".")[-1], "sample": self.sample}

    def lane(self, k: int):
        """The agent for another VecEnv (pool ``k`` >= 1 of games) that takes turns with this one on the same network;
        lane 0 is this agent. Each has its own games and ``stats``."""
        while len(self._lanes) < k:
            self._lanes.append(PxrVecEnvAgent(self.weights, self.device, self.sample, self.seed + len(self._lanes) + 1,
                                              self.threads, name=self.name, json=self.json, _of=self))
        return self._lanes[k - 1] if k else self

    # -- protocol -------------------------------------------------------------------------------------------------
    def submit(self, poll):
        """Start on a poll without waiting for the network; ``act`` with the same poll then finishes it."""
        if self._submitted is not None:
            raise RuntimeError("submit() again before act()")
        if "leg_offsets" not in poll:
            raise RuntimeError("the poll has no legal lists (leg_offsets): this riichienv_ext is too old")
        t0 = time.perf_counter()
        n_games = len(poll["new_game"])
        ctrl = controlled_mask(self, poll)
        ctrl = np.ones((n_games, 4), bool) if ctrl is None else np.asarray(ctrl, bool)
        if self.seats is None:
            running = ctrl.any(1) & ~np.asarray(poll["new_game"], bool) & (np.diff(poll["ev_offsets"][::4]) > 0)
            if running.any():
                raise RuntimeError(f"pxr: game {int(running.argmax())} is already running (after an error or a reset(), go on "
                                   "with a new VecEnv)")
            self._begin(n_games)
        self.stats["new_games"] += int((np.asarray(poll["new_game"], bool) & ctrl.any(1)).sum())
        try:
            rows, picks = (self._observe_json if self.json else self._observe)(poll, ctrl)
            self.stats["t_events"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            self.stats["decisions"] += len(rows)
            self.stats["forced"] += int((picks >= 0).sum())
            batch = self._batch(int((picks < 0).sum()))
        except BaseException:
            self._forget()                           # the seats stop after an error: every game has to start again
            raise
        self._submitted = poll, rows, picks, batch
        self.stats["t_decide"] += time.perf_counter() - t0

    def act(self, poll) -> np.ndarray:
        """int16[n_decisions]: the Mortal-46 id of pxr's move per controlled row, -1 elsewhere; ``self.exact`` gets the
        legal-list index of that move on every answered row (-1 elsewhere)."""
        if self._submitted is None:
            self.submit(poll)
        (submitted, rows, picks, batch), self._submitted = self._submitted, None
        if submitted is not poll:
            raise RuntimeError("act() got another poll than submit()")
        t0 = time.perf_counter()
        try:
            while batch is not None:
                for j, k in self.seats.apply(self._wait(batch)):
                    picks[j] = k
                batch = self._batch()
        except BaseException:
            self._forget()
            raise
        n = int(poll["n_decisions"])
        out, self.exact = np.full(n, -1, np.int16), np.full(n, -1, np.int32)
        if (picks < 0).any():
            raise RuntimeError(f"pxr: decision row {rows[picks < 0][0]} got no action")
        self.exact[rows] = picks
        out[rows] = poll["leg_idx"][poll["leg_offsets"][rows] + picks]
        self.stats["t_decide"] += time.perf_counter() - t0
        return out

    __call__ = act

    # -- the seats ------------------------------------------------------------------------------------------------
    def _begin(self, n_games: int):
        """Seats for a VecEnv of n_games."""
        from .play.seats import Seats
        if n_games > self._range[1]:
            self._range = self.net.reserve(n_games), n_games
        self.seats = Seats(self._range[1], self._writers, self._range[0])

    def _observe(self, poll, ctrl):
        """The poll into the seats: the controlled decision rows and their moves without a choice (-1: asked)."""
        arrays = [np.ascontiguousarray(ctrl if k == "controlled" else poll[k], np.dtype("<" + ty)).tobytes()
                  for k, ty in self.seats.FIELDS]
        return self.seats.observe(arrays)

    def _observe_json(self, poll, ctrl):
        """``_observe`` through mjai lines and ``Seats.add``."""
        for g in np.nonzero(np.asarray(poll["new_game"], bool) & ctrl.any(1))[0].tolist():
            self.seats.end(g)
            for s in range(4):
                self._lines.pop((g, s), None)
        cache = poll_lists(poll)
        for g, s in np.argwhere(ctrl).tolist():
            evs = poll_events(poll, g * 4 + s, cache)
            if evs:
                self._lines.setdefault((g, s), []).extend(jsonlib.dumps(e, separators=(",", ":")) for e in evs)
        gi, se, ksel, at, lt, ltile, lcons, lts = (poll[k].tolist() for k in (
            "game_idx", "seat", "kan_select", "leg_offsets", "leg_type", "leg_tile", "leg_consumed", "leg_tsumogiri"))
        rows, picks = [], []
        for i in range(int(poll["n_decisions"])):
            g, s = gi[i], se[i]
            if not ctrl[g, s]:
                continue
            if ksel[i]:
                raise RuntimeError(f"pxr: a kan-select row at game {g} seat {s} (pxr answers kans exactly)")
            row = range(at[i], at[i + 1])
            legal = [(lt[k], None if ltile[k] == NO_TILE else ltile[k], [t for t in lcons[k] if t != NO_TILE])
                     for k in row]
            rows.append(i)
            picks.append(self.seats.add(g, s, self._lines.pop((g, s), []), legal,
                                        next((ltile[k] for k in row if lts[k]), None)))
        return np.array(rows, np.int64), np.array(picks, np.int64)

    # -- the policy -----------------------------------------------------------------------------------------------
    def _batch(self, rows: int = 0):
        """The decisions waiting (at most `rows` of them) on their way through the policy; None when none is left,
        which ends the seats' round."""
        import torch

        from .accel.pinned import pinned
        from .play.engine import Buffers, aligned, batch_tensors, room_for
        if self.buf is None or rows > self.buf.room.rows:
            self.net.ensure(rows=rows)
            n = self.net.rows
            self.buf = Buffers(room_for(n, n), pinned if self.run.f.dev.type == "cuda" else aligned)
        n = self.seats.collect(self.buf)
        if n is None:
            return None
        self.stats["asked"] += n.rows
        with torch.no_grad():
            x = batch_tensors(self.buf, n)
            lg = self.run(self.run.stage(x, self.mirror))
            if self.sample == "stochastic":
                return lg, x["legal"], None
            top, pick = lg.max(1)
            pick = pick.where(top.isfinite(), -1)             # NaN / inf: `_wait` raises
            if pick.device.type != "cuda":
                return pick, None, None
            host = torch.empty(len(pick), dtype=pick.dtype, pin_memory=True)
            host.copy_(pick, non_blocking=True)
            done = torch.cuda.Event()
            done.record()
        return host, None, done

    def _wait(self, batch) -> np.ndarray:
        """The action index of each of the batch's rows."""
        import torch
        out, legal, done = batch
        if legal is not None:
            p = torch.softmax(out.float().cpu().masked_fill(~legal.bool(), float("-inf")), -1)
            return torch.multinomial(p, 1, generator=self.gen)[:, 0].numpy()
        if done is not None:
            done.synchronize()
        out = out.cpu().numpy()
        if (out < 0).any():
            raise RuntimeError("pxr: the network returned non-finite values")
        return out
