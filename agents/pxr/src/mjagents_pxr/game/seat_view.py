"""A seat's own facts from its riichienv Observation: the concealed hand, red fives, melds and the copies seen."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from mjagents_pxr.game.melds import MELD_ANKAN, dp_melds
from mjagents_pxr.game.tiles import counts_of_ids, red_flags_of_ids

if TYPE_CHECKING:
    import riichienv as rv


def seen_ids(obs: rv.Observation) -> list[int]:
    """The 136 ids the seat has seen: its hand, every river, the melds less their called tiles, the dora indicators."""
    ids = list(obs.hand)
    for s in range(4):
        ids += list(obs.discards[s])
        for m in obs.melds[s]:
            tiles = list(m.tiles)
            if int(m.meld_type) != MELD_ANKAN and m.called_tile is not None:
                tiles.remove(m.called_tile)
            ids += tiles
    ids += list(obs.dora_indicators)
    return ids


def seen_of(obs: rv.Observation) -> tuple[np.ndarray, list[bool]]:
    """The copies seen per kind (34,), at most 4, and whether the red 5m / 5p / 5s were seen."""
    ids = seen_ids(obs)
    return np.minimum(counts_of_ids(ids), 4), red_flags_of_ids(ids)


@dataclass
class SeatView:
    """A seat's own facts."""
    seat: int
    hand: np.ndarray                                # (34,) concealed copies
    reds: list[bool]                                # red 5m / 5p / 5s in the concealed hand
    melds: list[tuple[int, list[tuple[int, bool]]]]   # (code, [(kind, red), ...])
    seen: np.ndarray                                # (34,) copies seen (seen_of)
    red_seen: list[bool]

    @classmethod
    def from_obs(cls, obs: rv.Observation) -> SeatView:
        """The view of obs.player_id."""
        seat = int(obs.player_id)
        ids = list(obs.hand)
        seen, red_seen = seen_of(obs)
        return cls(seat, counts_of_ids(ids), red_flags_of_ids(ids), dp_melds(obs.melds[seat]), seen, red_seen)

    @property
    def unseen(self) -> np.ndarray:
        """(34,) copies not seen."""
        return 4 - self.seen

    @property
    def sets(self) -> int:
        """Sets the concealed hand still has to make (4 - melds)."""
        return 4 - len(self.melds)
