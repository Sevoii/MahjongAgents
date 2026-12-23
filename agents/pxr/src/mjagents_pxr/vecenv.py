# SPDX-License-Identifier: MIT
"""pxr (PxR policy, Shintaro Minami's pxr-mahjong) as a player on a batched ``riichienv_ext.VecEnv``.

    from mjagents import load_agent
    agent = load_agent("pxr")                        # pxr_rs seats + the PxR runner; the published weights by default
    actions = agent.act(env.poll())                  # Mortal-46 id per decision row (-1 on seats it does not control)
    env.step(actions, exact=agent.exact)             # the engine then plays exactly the move pxr chose

Upstream's player reads, per decision, the seat's masked mjai events since its last decision, its riichienv legal
actions and the tile it has just drawn (``PxrPlayer.act_batch``). The poll carries all three:

* the events: each controlled (game, seat) perspective stream as mjai lines (``mjagents.stream.poll_events``), kept
  per stream until the seat's next decision;
* the legal actions: the row's legal list (``leg_type``, ``leg_tile``, ``leg_consumed``: riichienv action types and
  136-ids, as ``pxr_rs.Seats.add`` takes them);
* the drawn tile: the tile of the row's tsumogiri discard (the engine's ``drawn_tile``; none after a call or on a
  reaction).

``pxr_rs.Seats`` answers every row with a place in its legal list, so ``exact`` is that place and ``actions`` its
Mortal-46 id (``leg_idx``). Forced moves (one legal action, the discard that pxr chose with its riichi) come back from
``Seats.add`` at once; the rest go through the policy in batches (``Seats.collect`` / ``apply``), every controlled
decision of the poll in one round.
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

import numpy as np

from mjagents.protocol import controlled_mask
from mjagents.stream import poll_events, poll_lists

SLOTS = 256                 # games held at first (the runner's carried states; grown when more are held)
ROWS = 512                  # decisions per batch (more go into the next batch of the same round)
NO_TILE = 255
SAMPLES = ("deterministic", "stochastic")


def default_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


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
    """

    name = "pxr"

    def __init__(self, weights=None, device: Optional[str] = None, sample: str = "deterministic", seed: int = 0,
                 threads: int = 0, controlled=None, name: str = "pxr"):
        import torch

        from .accel.pinned import pinned
        from .accel.stage import Mirror
        from .paths import checkpoint, default_model
        from .play.engine import Buffers, aligned, room_for
        if sample not in SAMPLES:
            raise ValueError(f"sample={sample!r}: one of {SAMPLES}")
        self.name, self.controlled = name, controlled
        self.weights = weights or default_model()
        self.path = checkpoint(self.weights)
        self.device = device or default_device()
        self.sample, self.threads = sample, threads
        self.gen = torch.Generator().manual_seed(seed)
        self.run = self._runner(SLOTS)
        dev = self.run.f.dev.type
        self._writers = threads or (1 if dev == "cpu" else min(16, os.cpu_count() or 1))
        self.buf = Buffers(room_for(ROWS, ROWS), pinned if dev == "cuda" else aligned)
        self.mirror = Mirror()
        self.exact = np.zeros(0, np.int32)
        self.reset()

    def _runner(self, slots: int):
        from .model.runner import load_runner
        return load_runner(self.path, slots, ROWS, fallback=True, device=self.device, inductor=False,
                           threads=self.threads)

    def reset(self):
        """Forget every game (the next poll may come from another VecEnv)."""
        from .play.seats import Seats
        self.seats = Seats(SLOTS, self._writers)
        self._lines: Dict[tuple, List[str]] = {}
        self.stats = {"decisions": 0, "forced": 0, "asked": 0, "new_games": 0, "t_events": 0.0, "t_decide": 0.0}

    def close(self):
        pass

    def describe(self) -> dict:
        f = self.run.f
        return {"kind": "pxr", "weights": str(self.weights), "path": str(self.path), "device": self.device,
                "kernels": self.run.kernels is not None, "dtype": str(f.dt).split(".")[-1], "sample": self.sample}

    # -- protocol -------------------------------------------------------------------------------------------------
    def act(self, poll) -> np.ndarray:
        """int16[n_decisions]: the Mortal-46 id of pxr's move per controlled row, -1 elsewhere; ``self.exact`` gets the
        legal-list index of that move on every answered row (-1 elsewhere)."""
        if "leg_offsets" not in poll:
            raise RuntimeError("the poll has no legal lists (leg_offsets): this riichienv_ext is too old")
        t0 = time.perf_counter()
        n_games = len(poll["new_game"])
        ctrl = controlled_mask(self, poll)
        if ctrl is None:
            ctrl = np.ones((n_games, 4), bool)
        newg = poll["new_game"].tolist()
        for g in np.nonzero(np.asarray(newg, bool) & ctrl.any(1))[0].tolist():
            self.seats.end(g)                        # its slot freed; the new game's start_game begins it again
            self.stats["new_games"] += 1
            for s in range(4):
                self._lines.pop((g, s), None)
        cache = poll_lists(poll)
        for g, s in zip(*np.nonzero(ctrl)):
            g, s = int(g), int(s)
            evs = poll_events(poll, g * 4 + s, cache)
            if evs:
                self._lines.setdefault((g, s), []).extend(json.dumps(e, separators=(",", ":")) for e in evs)

        n = int(poll["n_decisions"])
        out = np.full(n, -1, np.int16)
        self.exact = np.full(n, -1, np.int32)
        if n == 0:
            self.stats["t_events"] += time.perf_counter() - t0
            return out
        gi, se = poll["game_idx"].tolist(), poll["seat"].tolist()
        ksel = poll["kan_select"].tolist()
        bounds = poll["leg_offsets"].tolist()
        lt, ltile = poll["leg_type"].tolist(), poll["leg_tile"].tolist()
        lcons, lts, lidx = poll["leg_consumed"].tolist(), poll["leg_tsumogiri"].tolist(), poll["leg_idx"].tolist()

        rows, picks = [], []
        for i in range(n):
            g, s = gi[i], se[i]
            if not ctrl[g, s]:
                continue
            if ksel[i]:
                raise RuntimeError(f"pxr: a kan-select row at game {g} seat {s} (pxr answers kans exactly)")
            lo, hi = bounds[i], bounds[i + 1]
            legal = [(lt[k], None if ltile[k] == NO_TILE else ltile[k], [t for t in lcons[k] if t != NO_TILE])
                     for k in range(lo, hi)]
            drawn = next((ltile[k] for k in range(lo, hi) if lts[k]), None)
            lines = self._lines.pop((g, s), [])
            rows.append(i)
            picks.append(self.seats.add(g, s, lines, legal, drawn))
        self.stats["t_events"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        self.stats["decisions"] += len(rows)
        self.stats["forced"] += sum(p >= 0 for p in picks)
        self._decide(picks)                          # also when every move was forced: collect ends the round
        self.stats["t_decide"] += time.perf_counter() - t0
        for i, k in zip(rows, picks):
            if k < 0:
                raise RuntimeError(f"pxr: decision row {i} got no action")
            out[i], self.exact[i] = lidx[bounds[i] + k], k
        return out

    def _decide(self, picks: List[int]):
        """The round's batches through the policy; each chosen action's place in its row's legal list into picks."""
        import torch
        if self.seats.top > self.run.f.slots:
            self._grow()
        try:
            with torch.no_grad():
                while (n := self.seats.collect(self.buf)) is not None:
                    self.stats["asked"] += n.rows
                    for j, k in self.seats.apply(self._choose(n)):
                        picks[j] = k
        except BaseException:
            self.reset()                             # the seats stop after an error: start every game again
            raise

    def _choose(self, n) -> np.ndarray:
        import torch

        from .play.engine import batch_tensors
        x = batch_tensors(self.buf, n)
        lg = self.run(self.run.stage(x, self.mirror))
        if self.sample == "deterministic":
            return lg.argmax(1).cpu().numpy()
        p = torch.softmax(lg.float().cpu().masked_fill(~x["legal"].bool(), float("-inf")), -1)
        return torch.multinomial(p, 1, generator=self.gen)[:, 0].numpy()

    def _grow(self):
        """Room for the games held: the runner again with twice the slots (or as many as needed), their states
        kept."""
        old = self.run
        self.run = self._runner(max(2 * old.f.slots, self.seats.top))
        self.run.f.take_slots(old.f)

    __call__ = act
