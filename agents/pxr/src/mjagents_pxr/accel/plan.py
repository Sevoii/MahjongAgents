"""A tick's micro-batches: which rows each fixed-shape graph takes, in their order (pure numpy, deterministic).

    steps = plan(x, slots=S, emb=256, mb=170, river=run._river, cap_trans=T)
    for kind, size, index in steps: ...         # "start", "event" ..., "main" ..., "tail"

The new kyokus' rows go by START at a time (padded with the spare slot S), the events by their position in the rows'
windows and then by the river they need (`emb` at a time, padded), the decisions by their river (`mb` at a time,
padded with their first), and one "tail" step for the rows after calls, sized by TAILS.  The sorts are stable, so the
same batch always gives the same plan.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

TAILS = (1024, 2048, 4096, 1 << 30)                       # the sizes of the graphs for the after-call rows
START = 64                                                # the new kyokus a graph


def _pad(v: np.ndarray, n: int, fill: int) -> np.ndarray:
    return np.concatenate([v, np.full(n - len(v), fill)])


def plan(
    x: dict[str, np.ndarray],
    slots: int,
    emb: int,
    mb: int,
    river: Callable[[int], int],
    cap_trans: int,
    only: np.ndarray | None = None,
    sizes: tuple[int, ...] = (),
    event_sizes: tuple[int, ...] = (),
) -> list[tuple[str, int, np.ndarray]]:
    """The steps (kind, size, the graph's input) of a batch.

    Args:
        x: the batch's arrays (`n_n`, `c_slots`, `c_fresh`, `rb`, `t_dec`; `e_row`, `e_pos`, `e_n_b` when it has
            events).
        slots: the spare slot (padding of the rows that change the games' states).
        emb: events per "event" step; mb: decisions per "main" step.
        river: the river size of a step from the most cells one of its rows needs.
        cap_trans: the room for after-call rows (the largest "tail" step).
        only: the decisions wanted (None: all; the games' states go on all the same).
        sizes: smaller "main" steps there are (ascending; kinds "main<n>"): what is left over of mb goes first, into
            the smallest that holds it.
        event_sizes: the same for the "event" steps (kinds "event<n>"; what is left over of a position's events).

    Returns:
        The steps in their order; each input as the graph of its kind takes it, flat.
    """
    S, n_n, c_slots, steps = slots, x["n_n"], x["c_slots"], []
    fresh = x["c_fresh"]
    steps += [
        ("start", 0, np.concatenate([_pad(g, START, 0), _pad(c_slots[g], START, S)]))
        for g in (fresh[i:i + START] for i in range(0, len(fresh), START))
    ]
    if len(x.get("e_row", ())):
        pos, nb, slot = x["e_pos"], x["e_n_b"], c_slots[x["e_row"]]
        order = np.lexsort((nb, pos))
        for at in np.split(order, np.flatnonzero(np.diff(pos[order])) + 1):
            for e in (at[i:i + emb] for i in range(0, len(at), emb)):
                small = next((s for s in event_sizes if s >= len(e)), None)
                kind, size = ("event", emb) if small is None else (f"event{small}", small)
                steps.append((kind, river(int(nb[e[-1]])),
                              np.concatenate([_pad(e, size, e[0]), _pad(slot[e], size, S)])))
    n = n_n[x["rb"]]
    order = n.argsort(kind="stable") if only is None else only[n[only].argsort(kind="stable")]
    left = len(order) % mb
    small = next((s for s in sizes if s >= left), None) if left else None
    if small is not None:
        i, order = order[:left], order[left:]
        steps.append((f"main{small}", river(int(n[i[-1]])), _pad(i, small, i[0])))
    steps += [
        ("main", river(int(n[i[-1]])), _pad(i, mb, i[0]))
        for i in (order[i:i + mb] for i in range(0, len(order), mb))
    ]
    T = len(x["t_dec"])
    cap = max(T, cap_trans)
    steps.append(("tail", next((q for q in TAILS if T <= q < cap), cap), np.array([T])))
    return steps


def packed(steps: list[tuple[str, int, np.ndarray]], block: Callable[[int], object]) -> list[tuple[str, int, object]]:
    """The steps with their inputs as views of one int64 block (`block(n)`: a tensor of at least n, e.g. page-locked:
    one copy to the GPU per step, the host never waiting)."""
    at = np.cumsum([0] + [len(v) for *_, v in steps])
    ix = block(int(at[-1]))
    np.concatenate([v for *_, v in steps], out=ix.numpy()[:at[-1]], casting="unsafe")
    return [(kind, N, ix[a:b]) for (kind, N, _), a, b in zip(steps, at, at[1:])]
