"""Analytic features of decision roots in one Rust call: shanten, effective and improving kinds, ukeire, waits, yaku
and furiten per discard slot, and per-candidate rows."""
from __future__ import annotations

import numpy as np

import pxr_rs

# the outputs in order as (name, size); size 0: one per candidate
I8_LAYOUT = (("slot_discard", 37), ("slot_riichi", 37), ("shanten_after", 37), ("eff_after", 37 * 34),
             ("improve_after", 37 * 34), ("waits_after", 37 * 34), ("waits_yaku", 37 * 34), ("furiten_after", 37),
             ("eff_now", 34), ("shanten_now", 1), ("cand_shanten", 0), ("cand_has_yaku", 0), ("cand_best_discard", 0))
F8_LAYOUT = (("ukeire_vis", 37), ("ukeire_wall", 37), ("cand_ukeire_vis", 0), ("cand_ukeire_wall", 0))


def analytic_features_batch(items: list[tuple]) -> list[dict[str, np.ndarray]]:
    """Per root {field: flat array} of the layouts' fields.

    A root is (hand (34,), reds, sets, unseen (34,), expected wall (34,), own river kinds, drawn kind or -1, melds,
    seat wind, round wind, own turn, candidates (n, 4) int16).
    """
    if not items:
        return []
    hand, reds, sets, unseen, wall, river, drawn, melds, sw, rw, disc, cands = zip(*items)
    n = np.array([len(c) for c in cands], np.int64)
    i8, f8 = pxr_rs.root_features_batch(
        np.stack(hand).astype(np.uint8).tobytes(), np.array([[bool(x) for x in r] for r in reds], np.uint8).tobytes(),
        np.array(sets, np.int64).tobytes(), np.stack(unseen).astype(np.uint8).tobytes(),
        np.ascontiguousarray(np.stack(wall), np.float64).tobytes(),
        np.array([sum(1 << k for k in r) for r in river], np.uint64).tobytes(), np.array(drawn, np.int64).tobytes(),
        list(melds), np.array(list(zip(sw, rw)), np.uint8).tobytes(), np.array(disc, np.uint8).tobytes(),
        np.concatenate([np.asarray(c, np.int16).reshape(-1, 4) for c in cands]).tobytes(), n.tobytes())
    bufs = {"i": np.frombuffer(i8, np.int8), "f": np.frombuffer(f8, np.float64)}
    off = {"i": 0, "f": 0}
    out = []
    for k in n:
        d = {}
        for b, layout in (("i", I8_LAYOUT), ("f", F8_LAYOUT)):
            for name, size in layout:
                size = size or int(k)
                d[name] = bufs[b][off[b]:off[b] + size]
                off[b] += size
        out.append(d)
    return out
