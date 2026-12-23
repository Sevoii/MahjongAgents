"""Candidate actions of a decision as pxr_rs's analytic features take them: (code, tile, used1, used2) over the 37
slots, -1 for none."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import riichienv as rv

from mjagents_pxr.game.rules import CHI, DAIMINKAN, PON
from mjagents_pxr.game.tiles import slot_of_id

C_DISCARD, C_RIICHI, C_PASS, C_CHI, C_PON, C_DAIMINKAN = 0, 1, 2, 3, 4, 6     # 5: a kan of a kind, not made here


@dataclass(frozen=True)
class Candidate:
    """One candidate action."""
    code: int
    tile: int = -1
    used: tuple[int, ...] = ()

    def encode(self) -> tuple[int, int, int, int]:
        """(code, tile, used1, used2), -1 padding."""
        u = tuple(self.used) + (-1, -1)
        return self.code, self.tile, u[0], u[1]

    @classmethod
    def decode(cls, row: Iterable[int]) -> Candidate:
        """The candidate of an encoded row."""
        c, t, u1, u2 = (int(x) for x in row)
        return cls(c, t, tuple(u for u in (u1, u2) if u >= 0))


def call_candidates(obs: rv.Observation) -> list[Candidate]:
    """The candidates of a reaction: pass, the daiminkan, then each distinct pon and chi."""
    seen: dict[tuple, Candidate] = {}
    kan = []
    for a in obs.legal_actions():
        t = int(a.action_type)
        if t in (PON, CHI):
            c = Candidate(C_PON if t == PON else C_CHI, slot_of_id(a.tile),
                          tuple(sorted(slot_of_id(x) for x in a.consume_tiles)))
            seen.setdefault((c.code, c.used), c)
        elif t == DAIMINKAN and not kan:
            kan = [Candidate(C_DAIMINKAN, slot_of_id(a.tile))]
    calls = sorted(seen.values(), key=lambda c: (-c.code, c.used))
    return [Candidate(C_PASS)] + kan + calls
