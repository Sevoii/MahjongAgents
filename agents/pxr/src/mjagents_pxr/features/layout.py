"""Column layouts shared by features.batch and model.policy: red-five slots, per-slot rows and global fields."""
from __future__ import annotations

import numpy as np

from mjagents_pxr.features.decision import DP_T, GLOBAL_FIELDS
from mjagents_pxr.game.tiles import FIVES

N_KINDS = 34
RED_SLOT = np.full(N_KINDS, -1)             # each kind's red slot (34..36), -1 for kinds without a red copy
RED_SLOT[list(FIVES)] = (34, 35, 36)
HAS_RED = RED_SLOT >= 0
DP_SLOT_F = 1 + 3 * DP_T + 2 + 2            # DP columns per slot: on, tenpai / win / points curves, riichi, dama
G = {k: i for i, k in enumerate(GLOBAL_FIELDS)}     # a global field's column in the "glob" field


def black_red(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(black, red) per kind (..., 34) of a slot axis (..., 37); red is 0 on kinds without a red copy."""
    red = np.where(HAS_RED, x[..., np.maximum(RED_SLOT, 0)], 0)
    return x[..., :N_KINDS], red


def slot_rows(st: dict) -> np.ndarray:
    """The per-discard-slot rows (B, 37, 17) of the stacked analytic fields st."""
    on = st["shanten_after"] != 99
    sh = np.where(on, np.clip(st["shanten_after"], 0, 6) / 6.0, 0.0)
    cols = [st["slot_discard"], st["slot_riichi"], on, sh, st["furiten_after"], st["ukeire_vis"] / 20.0,
            st["ukeire_wall"] / 20.0]
    cols = [np.asarray(c, np.float32)[..., None] for c in cols]
    counts = [st[k].sum(-1, dtype=np.float32)[..., None] / d
              for k, d in (("eff_after", 20.0), ("improve_after", 20.0), ("waits_after", 10.0), ("waits_yaku", 10.0))]
    return np.concatenate(cols + [st["hv_slot"].astype(np.float32)] + counts, -1)
