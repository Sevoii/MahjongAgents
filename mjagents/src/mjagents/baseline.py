# SPDX-License-Identifier: MIT
"""Reference agents on the raw ``poll()`` protocol: no model, no setup. Used as opponents and in tests."""
from __future__ import annotations

import numpy as np

from .protocol import A_PASS, controlled_rows, mask_bits


class RandomAgent:
    """Uniformly random legal action per controlled row (kan-select rows: uniform over kannable tile types)."""

    def __init__(self, seed: int = 0, controlled=None, name: str = "random"):
        self.rng = np.random.default_rng(seed)
        self.controlled = controlled
        self.name = name

    def act(self, poll) -> np.ndarray:
        n = int(poll["n_decisions"])
        out = np.full(n, -1, np.int16)
        if n == 0:
            return out
        sel = controlled_rows(self, poll)
        bits = mask_bits(poll["mask"][sel])
        out[sel] = (self.rng.random(bits.shape) * bits).argmax(1).astype(np.int16)
        return out


class FirstLegalAgent:
    """Lowest legal id: discards the lowest tile and takes every call; never riichi or win unless forced."""

    def __init__(self, controlled=None, name: str = "first"):
        self.controlled = controlled
        self.name = name

    def act(self, poll) -> np.ndarray:
        n = int(poll["n_decisions"])
        out = np.full(n, -1, np.int16)
        if n == 0:
            return out
        sel = controlled_rows(self, poll)
        out[sel] = mask_bits(poll["mask"][sel]).argmax(1).astype(np.int16)
        return out


class PassiveAgent:
    """Weak but legal: passes on every call / ron, otherwise discards the highest legal tile id."""

    def __init__(self, controlled=None, name: str = "passive"):
        self.controlled = controlled
        self.name = name

    def act(self, poll) -> np.ndarray:
        n = int(poll["n_decisions"])
        out = np.full(n, -1, np.int16)
        sel = controlled_rows(self, poll)
        for i in np.flatnonzero(sel):
            m = int(poll["mask"][i])
            if not poll["kan_select"][i] and m >> A_PASS & 1:
                out[i] = A_PASS
            elif m & 0x1FFFFFFFFF and not poll["kan_select"][i]:
                out[i] = (m & 0x1FFFFFFFFF).bit_length() - 1
            else:
                out[i] = (m & -m).bit_length() - 1
        return out


def make_random(**kw):
    return RandomAgent(**kw)


def make_first(**kw):
    return FirstLegalAgent(**kw)


def make_passive(**kw):
    return PassiveAgent(**kw)
