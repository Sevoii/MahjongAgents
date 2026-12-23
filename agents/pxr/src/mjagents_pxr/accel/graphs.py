"""CUDA graph capture: warm up (compiling what is compiled), put back what the warm-up changed, capture.

    gs = capture(lambda: fn(N), saved=sums, fill=[(slots, spare)], copies=3, pool=pool)
    gs[0].replay()
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor


def capture(
    fn: Callable[[], None],
    warm: int = 2,
    saved: Sequence[Tensor] = (),
    fill: Sequence[tuple[Tensor, float]] = (),
    copies: int = 1,
    pool: tuple | None = None,
    stream: torch.cuda.Stream | None = None,
    errors: str = "global",
) -> list[torch.cuda.CUDAGraph]:
    """Graphs of fn.  First run fn `warm` times with each tensor in `fill` set to its value (state-changing runs touch
    only a spare slot); then restore those tensors and `saved` to their previous values, and capture `copies` graphs
    (launched in turn: launching a graph that still runs would make the host wait).  pool, stream,
    errors: torch.cuda.graph's pool, stream and capture_error_mode ("thread_local": other threads go on meanwhile)."""
    keep = [t.clone() for t in saved]
    held = [(t, t.clone()) for t, _ in fill]
    for t, v in fill:
        t.fill_(v)
    for _ in range(warm):
        fn()
    for t, v in held:
        t.copy_(v)
    if keep:
        torch._foreach_copy_(list(saved), keep)
    out = []
    for _ in range(copies):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool, stream=stream, capture_error_mode=errors):
            fn()
        out.append(g)
    return out
