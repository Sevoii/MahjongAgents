"""The policy's batch in one buffer: what a buffer has room for (`room_for`), a batch's counts and its arrays by name
(`Buffers`), as `play.seats.Seats` writes them and model.runner's Runner reads them.  (Upstream's self-play `Engine`,
which wrote the same batch from its own games, is not ported: the VecEnv plays the games.)

The arrays (little-endian; M = n.rows decisions, U = n.games game rows, E = n.events public events, T = n.trans discards
after a call; everything beyond is left as it was).  They hold the feature code's values in small types:

    f4  rows (M,37,21)  dp_rows (M,37,56)  dp_hand (M,4)  own_static (M,34,19)  react (M,10,5)  react_hv (M,10,6)
        glob_pre (M,35)  seat5 (M,3,5)                                          features.decision, features.batch
    i1  hand_rel (M,34,34,4)
    u1  eff_after (M,37,34)  react_eff (M,10,34)  legal (M,121): 0 / 1
    i4  rb (M)           the decision's game row (ascending; the decisions of one game's tick follow each other)
    u1  ro (M)           the deciding seat
    i2  rt (M)           the last public event's number in the kyoku
    u1  own, vis (M,34)  live (M)  dkind (M)  melds (M,3)      i1  drawn (M): kind or -1
    i4  game (M)         the game's index in `games`
    i2  n_lines (M)      the mjai log's lines of the kyoku so far (with game, kyoku and ro it names a decision)

    f4  t_rows (T,21)    i4  t_dec (T): the decision    u1  t_row, t_slot (T)  t_eff (T,34)

    i4  ctx (U,10)       features.events.start_ctx
    i4  c_slots (U)      the slot of the row's carried state (the seats' slot of its game)
    i4  c_fresh (U)      the first n.fresh entries: the game rows whose kyoku is new (their state starts from ctx)
    i2  c_len (U)        its new events
    u1  n_n (U)  n_ci (U,96,10)  n_riichi (U,4)  n_meld_k (U,4,34)  n_meld_t (U,4,6)  n_meld_f (U,4,5)  n_dora (U,34)
    i1  n_kc, n_taker (U,96)     i2  n_take_step, n_create (U,96)      model.schedule's state after the new events

The events since each game row's last batch, ordered by their position in the row's window, then by the row:

    i4  e_row (E)        the game row
    i4  e_pos (E)        the position (0 .. n.window - 1)
    i2  e_tstep (E)      the event's number in the kyoku
    i1  e_win (E,9)      features.events.event_row (the kyoku's start: type 9)
    u1  e_n_b  e_nd_a  e_decl_a  e_riichi_a  e_called_a  e_after_a  e_dora_k  e_write (E)  e_riichi_b (E,4)
    i1  e_rat_b (E,4)    (with the line above) model.schedule's state before the event
"""
from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

import pxr_rs
from mjagents_pxr.model.runner import ONE_GAME_ROWS, room_per



class Room(NamedTuple):
    """What a buffer has room for: decisions, game rows, public events, discards after a call."""
    rows: int
    games: int
    events: int
    trans: int


def room_for(rows: int, games: int) -> Room:
    """A buffer for this many decisions of this many games (and what model.runner.load_runner's runner takes): rows at
    least model.runner.ONE_GAME_ROWS, the room for events and for discards after calls at least one game's most."""
    if rows < ONE_GAME_ROWS:
        raise ValueError(f"rows {rows}: a batch needs room for one game's {ONE_GAME_ROWS} decisions")
    return Room(rows, games, room_per(rows), room_per(rows))


class Counts(NamedTuple):
    """What a batch holds; fresh: new kyoku rows, window: the most new events of a game row."""
    rows: int
    games: int
    events: int
    trans: int
    fresh: int
    window: int


def aligned(n: int) -> np.ndarray:
    """n bytes aligned to 64 (Buffers' default memory)."""
    raw = np.zeros(n + 64, np.uint8)
    at = -raw.ctypes.data % 64
    return raw[at:at + n]


class Buffers:
    """One batch's arrays in one block of memory, reused from batch to batch.

    raw: the block (uint8); x: the arrays in it by name, at their full room.
    """

    # the layout of the block (`batch_table(room) -> (bytes, arrays)`)
    _table = staticmethod(pxr_rs.batch_table)

    def __init__(self, room: Room, alloc: Callable[[int], np.ndarray] = aligned) -> None:
        """alloc(bytes) -> a writable uint8 array aligned to 4 bytes.

        For the GPU: lambda n: torch.empty(n, dtype=torch.uint8, pin_memory=True).numpy().
        """
        self.room, self.alloc = Room(*map(int, room)), alloc
        size, table = self._table(tuple(self.room))
        self.raw = alloc(size)
        self.x = {name: self.raw[at:at + int(np.prod(shape)) * np.dtype(ty).itemsize].view(ty).reshape(shape)
                  for name, ty, at, shape, _ in table}
        self._axis = {name: axis for name, *_, axis in table}

    def batch(self, n: Counts) -> dict[str, np.ndarray]:
        """The arrays cut to a batch's rows (views)."""
        return {k: v[:n.fresh if k == "c_fresh" else n[self._axis[k]]] for k, v in self.x.items()}


def batch_tensors(buf: Buffers, n: Counts) -> dict[str, Tensor]:
    """A batch's arrays as tensors on the same memory."""
    return {k: torch.from_numpy(v) for k, v in buf.batch(n).items()}
