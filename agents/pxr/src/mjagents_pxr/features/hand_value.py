"""Hand-value summary (6 numbers: dora, yakuhai pairs and triplets, tanyao, terminals and honors, largest suit share)
after each discard slot and candidate, from pxr_rs."""
from __future__ import annotations

import numpy as np

import pxr_rs

HV_N = 6


def hand_value_rows_batch(items: list[tuple]) -> list[dict[str, np.ndarray]]:
    """Per decision {"hv_slot": (37, HV_N), "hv_cand": (n, HV_N)}.

    An item is (hand (34,), hand_red (3,), melds, (seat wind, round wind), dora (34,), 0 own turn or 1 reaction,
    cands (n, 4), best_discard (n,)).
    """
    if not items:
        return []
    hand, red, melds, winds, dora, kind, cands, best = zip(*items)
    cands = [np.asarray(c, np.int16).reshape(-1, 4) for c in cands]
    n = np.array([len(c) for c in cands], np.int64)
    slots, cand = pxr_rs.hand_value_rows_batch(
        np.stack(hand).astype(np.uint8).tobytes(), np.stack(red).astype(np.uint8).tobytes(), list(melds),
        np.array(winds, np.uint8).tobytes(), np.ascontiguousarray(np.stack(dora), np.float64).tobytes(),
        np.array([int(k) == 0 for k in kind], np.uint8).tobytes(), np.concatenate(cands).tobytes(), n.tobytes(),
        np.concatenate([np.asarray(b, np.int64).reshape(-1) for b in best]).tobytes())
    hs = np.frombuffer(slots, np.float32).reshape(len(items), 37, HV_N)
    hc = np.frombuffer(cand, np.float32).reshape(-1, HV_N)
    starts = np.concatenate([[0], np.cumsum(n)])
    return [{"hv_slot": hs[i].copy(), "hv_cand": hc[starts[i]:starts[i + 1]].copy()} for i in range(len(items))]
