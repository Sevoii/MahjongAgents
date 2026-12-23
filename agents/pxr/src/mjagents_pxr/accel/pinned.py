"""Page-locked host memory: the GPU copies from it without making the host wait.

    buf = Buffers(room, pinned)                     # an engine's batch buffer on page-locked memory
    ring = Ring()
    ix = ring.take(n)                               # n int64 for a call's graph inputs; ring.done() after its copies
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


def pinned(n: int) -> np.ndarray:
    """A page-locked block of n bytes."""
    return torch.empty(n, dtype=torch.uint8, pin_memory=True).numpy()


class Ring:
    """Page-locked int64 blocks for the graphs' inputs of a call, reused in turn once the GPU has read what was copied
    from them: `take` a block, queue its copies, then `done` (an event recorded after them).  Without CUDA: ordinary
    memory."""

    def __init__(self, cuda: bool = True, size: int = 4) -> None:
        self.cuda, self.size = cuda, size
        self.blocks: list[tuple[Tensor, torch.cuda.Event]] = []

    def take(self, n: int) -> Tensor:
        """n int64 of the next block (it waits for the GPU's last read of it: long done, as a rule)."""
        if not self.cuda:
            return torch.empty(n, dtype=torch.long)
        if len(self.blocks) < self.size:
            self.blocks.append((torch.empty(0, dtype=torch.long), torch.cuda.Event()))
        else:
            self.blocks.append(self.blocks.pop(0))
        block, ev = self.blocks[-1]
        ev.synchronize()
        if len(block) < n:
            block = torch.empty(max(n, 2 * len(block), 4096), dtype=torch.long, pin_memory=True)
            self.blocks[-1] = block, ev
        return block[:n]

    def done(self) -> None:
        """The copies from the last block are queued on the current stream."""
        if self.cuda:
            self.blocks[-1][1].record()
