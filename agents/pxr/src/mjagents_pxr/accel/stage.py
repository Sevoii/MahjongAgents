"""A batch's copies on their way to the GPU, beside what is being computed.

    mirror = Mirror()                               # one per batch in the making (kept by its caller)
    gpu = mirror.put(x, cap)                        # x's tensors (page-locked) copied on the mirror's stream
    mirror.event.wait()                             # (the copies are done for the waiting stream)
"""
from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from mjagents_pxr.accel.ops import Ops, event


class Mirror:
    """The GPU copies of a batch's arrays, put there on a stream of their own; a page-locked index block for the graphs'
    inputs (`block`); the addresses that graphs captured on them read (`hold`, `check`).  Neither the batch nor the
    copies may be used again until what reads them is done."""

    def __init__(self) -> None:
        self.t: dict[str, Tensor] = {}
        self.stream: torch.cuda.Stream | None = None
        self.event: torch.cuda.Event | None = None
        self.index: Tensor | None = None
        self.held: list[tuple[str, Tensor, int]] = []

    def __getitem__(self, k: str) -> Tensor:
        return self.t[k]

    def put(self, x: dict[str, Tensor], cap: Callable[[str], int], dev: torch.device | str = "cuda") -> dict:
        """Start x's copies on the mirror's stream (from any thread): a key's tensor is made, at least cap(key) rows,
        when it is not there or too small.  Returns the copies' views of x's lengths."""
        if self.stream is None:
            self.stream, self.event = torch.cuda.Stream(), event()
        ops, new = Ops(), False
        for k, v in x.items():
            m = self.t.get(k)
            if m is None or len(m) < len(v):
                m = self.t[k] = torch.empty(max(len(v), cap(k)), *v.shape[1:], dtype=v.dtype, device=dev)
                new = True
            ops.copy(m, v)
        if new:
            # new memory comes from this thread's stream, where kernels that used it before may still be queued: the
            # copies on the mirror's stream wait for them
            self.stream.wait_stream(torch.cuda.current_stream())
        ops.record(self.event)
        ops.run(self.stream)
        return {k: self.t[k][: len(v)] for k, v in x.items()}

    def block(self, n: int) -> Tensor:
        """A page-locked int64 block of at least n (the same until a larger one is needed)."""
        if self.index is None or len(self.index) < n:
            self.index = torch.empty(2 * n, dtype=torch.long, pin_memory=True)
        return self.index

    def hold(self) -> None:
        """Graphs now read the copies where they are: `check` that they stay."""
        self.held = [(k, t, t.data_ptr()) for k, t in self.t.items() if t.is_cuda]

    def check(self, who: str = "") -> None:
        """Raise if a held copy has moved."""
        moved = [k for k, _, ptr in self.held if self.t[k].data_ptr() != ptr]
        if moved:
            raise RuntimeError(f"{who}the batch's GPU copies {moved} moved after the graphs' capture")
