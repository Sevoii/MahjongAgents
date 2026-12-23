"""The policy's batch from the seats' own views, for games played elsewhere (yamawake's observation lane): per decision
the seat's masked mjai events since its last decision and its legal actions; the batch in play.engine's layout (so
model.runner's Runner takes it as it takes the engine's), and the chosen index back as the legal action's place.

    seats = Seats(slots=512, threads=2)                 # a slot per game held (its carried state in the runner)
    buf = Buffers(room_for(rows=len(decisions), games=len(decisions)))         # play.engine
    picks = [seats.add(d.game, d.seat, d.obs.new_events(), acts, d.obs.drawn_tile) for d, acts in ...]
    while (n := seats.collect(buf)) is not None:        # -1 in picks: a row of a batch
        for i, k in seats.apply(choose(buf.batch(n))):  # the arrays by name -> one action index per row
            picks[i] = k                                # the decision's action: its legal_actions()[k]

Moves that need no choice are the engine's (the discard after a riichi, one legal action): `add` gives their place at
once.  A game's public events come from whichever of its seats shows them first, so several seats of one game may be
played (each with its own stream); its decisions in one batch must be at one point of the game.  A game that does not
fit into the buffer waits for the next `collect`.  A seat's start_game event begins its lines again: it joins the game
under that index if its lines from there on hold all of the game's so far (another of its seats started it), else a
new game starts there (an index used again, by whichever seats).  A game without a decision for `evict` rounds (a
round ends when `collect` gives None) is dropped (or `end` it).  More games held at once than `slots` take the next
slot numbers: the runner's carried states need room for the slots below `top`.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

import pxr_rs
from mjagents_pxr.play.engine import Buffers, Counts


class Seats:
    """Decisions of seats played elsewhere, their batch and their actions."""

    FIELDS = pxr_rs.Seats.poll_fields()                 # the poll's arrays that `observe` takes: (name, numpy type)

    def __init__(self, slots: int, threads: int = 1, slot0: int = 0, evict: int = 500) -> None:
        """slots: the games held at once at first (their carried states in slots slot0 .. slot0 + slots; more take
        the next numbers, `top`); threads: write the batch (1: on the caller's thread); evict: the rounds without a
        decision after which a game is dropped."""
        self._s = pxr_rs.Seats(slots, threads, slot0, evict)
        self.slots = range(slot0, slot0 + slots)

    def add(self, game: int, seat: int, events: Sequence[str], legal: Sequence, drawn: int | None) -> int:
        """A decision: the seat's mjai lines since its last decision (`obs.new_events()`), its legal actions
        (`obs.legal_actions()`, or their (action type, tile, consumed tiles)) and the tile it has just drawn
        (`obs.drawn_tile`).  The place in `legal` of the action it plays without a choice, else -1 (a row of a batch);
        the round's decisions are numbered in this order.  After an error here or in `collect` or `apply` the seats stay
        stopped."""
        return self._s.add(game, seat, list(events), list(legal), drawn)

    def observe(self, arrays: Sequence[bytes]) -> tuple[np.ndarray, np.ndarray]:
        """A whole VecEnv poll (FIELDS as little-endian bytes) instead of `add` per decision: the controlled decision
        rows and, per row, the place in its legal list of a move without a choice (-1: a row of a batch)."""
        r = np.frombuffer(self._s.observe(list(arrays)), "<i4").reshape(-1, 2).astype(np.int64)
        return r[:, 0], r[:, 1]

    def collect(self, buf: Buffers) -> Counts | None:
        """Write the decisions waiting for a batch into buf (as many games as it has room for); None when none is
        left, which ends the round."""
        r = self._s.collect(buf.raw, buf.room)
        return None if r is None else Counts(*r[0], *r[1:])

    def apply(self, actions: np.ndarray) -> list[tuple[int, int]]:
        """Give the batch's rows their action indices (0..120), in their order: per row, its decision's number in the
        round and its action's place in the decision's legal actions."""
        return self._s.apply(np.ascontiguousarray(np.asarray(actions), np.int32))

    def end(self, game: int) -> bool:
        """Drop a finished game (its slot freed): whether it was held."""
        return self._s.end(game)

    @property
    def games(self) -> int:
        """The games held."""
        return self._s.games

    @property
    def top(self) -> int:
        """One past the highest slot given out: the carried states need room for the slots below it."""
        return self._s.top
