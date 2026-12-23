"""The policy as an observation-lane player: each decision's masked mjai events and legal actions go through play.seats
into the policy's batch, which model.runner's Runner runs as arena.duel does (on a CUDA GPU on the hand-written kernels
and CUDA graphs, else on plain PyTorch on the player's device), and the legal action with the highest probability comes
back, or one sampled by the policy's probabilities.  Settings by argument, else PXR_CKPT, PXR_DEVICE, PXR_SAMPLE,
PXR_SEED and PXR_THREADS.

    p = PxrPlayer("pxr", "<weights>")
    actions = p.act_batch(decisions)        # yamawake's Decisions of any games: one legal action each
    action = p.act(obs)                     # one riichienv Observation, as in RiichiEnv's step loop

The player keeps each game's state from the events it is given, so it must see every decision of its seats, in order
(one player per table in RiichiEnv's loop, where every game is game 0).
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from yamawake.context import Decision

    from mjagents_pxr.model.runner import Runner
    from mjagents_pxr.play.engine import Counts

SLOTS = 256                 # games held at first (the runner's carried states; doubled when more are held)
ROWS = 512                  # decisions per batch (more go into the next batch of the same call)


SAMPLES = ("deterministic", "stochastic")                 # the highest-probability action, or a drawn one


def default_device() -> str:
    """The torch device of a player given none: a CUDA GPU, else Apple's MPS, else the CPU, saying so."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    warnings.warn("pxr: no GPU (CUDA or MPS) found, so the player runs on the CPU", stacklevel=2)
    return "cpu"


def _lines(d: Decision) -> list[str]:
    """A decision's mjai lines since its seat's last decision: the caller's `extra["new_events"]`, else the
    observation's."""
    lines = getattr(d, "extra", {}).get("new_events")
    return d.obs.new_events() if lines is None else lines


class PxrPlayer:
    """A checkpoint's policy as an observation-lane player.

    Args:
        name: The player's name in the logs.
        ckpt: A registered model's name or a checkpoint's path (None: PXR_CKPT).
        device: The torch device (None: PXR_DEVICE, else `default_device()`: a CUDA GPU, else MPS, else the CPU).
        sample: How the actions are chosen: "deterministic" (the one with the highest probability) or
            "stochastic" (drawn by the policy's probabilities) (None: PXR_SAMPLE, else "deterministic").
        seed: The sampling's seed (None: PXR_SEED, else 0).
        threads: On the CPU, torch's threads for the policy (0: by each batch's size, model.runner.Runner's), and the
            threads that write the batch (0: one on the CPU, else up to 16) (None: PXR_THREADS, else 0).
    """

    lane = "observation"

    def __init__(self, name: str = "pxr", ckpt: str | Path | None = None, *, device: str | None = None,
                 sample: str | None = None, seed: int | None = None, threads: int | None = None) -> None:
        import torch

        from mjagents_pxr.accel.pinned import pinned
        from mjagents_pxr.accel.stage import Mirror
        from mjagents_pxr.paths import checkpoint
        from mjagents_pxr.play.engine import Buffers, aligned, room_for
        from mjagents_pxr.play.seats import Seats
        self.name, self.ckpt = name, ckpt or os.environ["PXR_CKPT"]
        self.device = device or os.environ.get("PXR_DEVICE") or default_device()
        self.path = checkpoint(self.ckpt)
        self.step = int(torch.load(self.path, map_location="cpu", weights_only=False, mmap=True).get("step", -1))
        self.sample = sample or os.environ.get("PXR_SAMPLE") or "deterministic"
        if self.sample not in SAMPLES:
            raise ValueError(f"sample={self.sample!r}: one of {SAMPLES}")
        self.gen = torch.Generator().manual_seed(int(os.environ.get("PXR_SEED", "0")) if seed is None else seed)
        self.threads = int(os.environ.get("PXR_THREADS", "0")) if threads is None else threads
        self.run = self._runner(SLOTS)
        dev = self.run.f.dev.type
        self._seats = lambda: Seats(SLOTS, self.threads or (1 if dev == "cpu" else min(16, os.cpu_count() or 1)))
        self.seats = self._seats()
        self.buf = Buffers(room_for(ROWS, ROWS), pinned if dev == "cuda" else aligned)
        self.mirror = Mirror()

    def _runner(self, slots: int) -> Runner:
        """The policy's runner with room for `slots` games, as arena.duel loads it (no torch.compile: it starts in
        seconds)."""
        from mjagents_pxr.model.runner import load_runner
        return load_runner(self.path, slots, ROWS, fallback=True, device=self.device, inductor=False,
                           threads=self.threads)

    def describe(self) -> dict:
        """The player's settings for the logs."""
        f = self.run.f
        return {"kind": "pxr", "name": self.name, "ckpt": str(self.ckpt), "path": str(self.path), "step": self.step,
                "device": self.device, "kernels": self.run.kernels is not None, "dtype": str(f.dt).split(".")[-1],
                "sample": self.sample}

    def act(self, obs: Any) -> Any:
        """One action for a riichienv Observation, as in RiichiEnv's step loop (its events since the seat's last
        decision: `obs.new_events()`)."""
        return self._act([(0, obs.player_id, obs, obs.new_events())])[0]

    def act_mjai(self, obs: Any) -> dict:
        """`act`'s move in mjai form, for an environment that speaks mjai: the seat as `actor`, and `tsumogiri` on a
        discard."""
        import json
        action = self.act(obs)
        ev = action.to_mjai()
        ev = dict(json.loads(ev) if isinstance(ev, str) else ev)
        ev.setdefault("actor", obs.player_id)
        if ev.get("type") == "dahai":
            ev["tsumogiri"] = obs.drawn_tile is not None and action.tile == obs.drawn_tile
        return ev

    def act_batch(self, decisions: list) -> list:
        """One action per decision (yamawake's Decision: game, seat, obs), from its `obs.legal_actions()`.  A seat's
        events are its observation's new ones (`obs.new_events()`: all since its last decision), or the mjai lines
        that the caller put in `d.extra["new_events"]` (e.g. from a server's own stream)."""
        return self._act([(d.game, d.seat, d.obs, _lines(d)) for d in decisions])

    def end_game(self, game: int) -> None:
        """Forget a finished game (arena.stream_match says so; else it is dropped after 500 calls without it)."""
        self.seats.end(game)

    def _act(self, turns: list[tuple[int, int, Any, list[str]]]) -> list:
        """One legal action per (game, seat, observation, the seat's mjai lines since its last decision).  On an error
        the player forgets every game: each starts again at its next start_game (a caller that keeps a game's lines
        can send them again from there)."""
        try:
            return self._turns(turns)
        except BaseException:                       # Ctrl-C too: the seats may wait for actions that never come
            self.seats = self._seats()
            raise

    def _turns(self, turns: list[tuple[int, int, Any, list[str]]]) -> list:
        """_act without its recovery."""
        import torch
        acts = [obs.legal_actions() for _, _, obs, _ in turns]
        picks = [self.seats.add(g, s, lines, a, obs.drawn_tile) for (g, s, obs, lines), a in zip(turns, acts)]
        if self.seats.top > self.run.f.slots:
            self._grow()
        with torch.no_grad():
            while (n := self.seats.collect(self.buf)) is not None:
                for i, k in self.seats.apply(self._choose(n)):
                    picks[i] = k
        if -1 in picks:
            raise RuntimeError("a decision got no action")
        return [a[k] for a, k in zip(acts, picks)]

    def _choose(self, n: Counts) -> np.ndarray:
        """The batch's action indices: each row's legal action with the highest probability, or one sampled by the
        probabilities."""
        import torch

        from mjagents_pxr.play.engine import batch_tensors
        x = batch_tensors(self.buf, n)
        lg = self.run(self.run.stage(x, self.mirror))
        if self.sample == "deterministic":
            return lg.argmax(1).cpu().numpy()
        p = torch.softmax(lg.float().cpu().masked_fill(~x["legal"].bool(), float("-inf")), -1)
        return torch.multinomial(p, 1, generator=self.gen)[:, 0].numpy()

    def _grow(self) -> None:
        """Room for the games held: the runner again with twice the slots (or as many as needed), their states
        kept."""
        old = self.run
        self.run = self._runner(max(2 * old.f.slots, self.seats.top))
        self.run.f.take_slots(old.f)
