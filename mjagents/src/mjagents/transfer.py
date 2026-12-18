# SPDX-License-Identifier: MIT
"""Host -> device in one copy: pack many small CPU tensors into one pinned byte buffer, copy it asynchronously, and
return views of the device copy with the original dtypes and shapes.

Many small ``.to(device)`` calls each pay a launch and (unpinned) a synchronous staging copy; one pinned copy of the
concatenated bytes pays that once. Returned tensors are views into one device buffer: do not resize them in place.
"""
from __future__ import annotations

from typing import List, Sequence

import torch

_ALIGN = 16      # every part starts on a 16-byte boundary, so any dtype view of it is aligned


def to_device_packed(tensors: Sequence[torch.Tensor], device) -> List[torch.Tensor]:
    """``[t.to(device) for t in tensors]`` with a single host-to-device copy (CUDA). Tensors already on `device`
    are returned as they are; on a CPU `device` this is the identity."""
    device = torch.device(device)
    if device.type != "cuda":
        return [t.to(device) for t in tensors]
    out = list(tensors)
    todo = []
    for i, t in enumerate(tensors):
        if t.device == device:
            continue
        if t.numel() == 0:           # nothing to copy (and an empty tensor may not have a byte view)
            out[i] = torch.empty(t.shape, dtype=t.dtype, device=device)
        else:
            todo.append(i)
    if not todo:
        return out
    parts, offs, total = [], [], 0
    for i in todo:
        b = tensors[i].detach().contiguous().cpu().reshape(-1).view(torch.uint8)
        offs.append(total)
        parts.append(b)
        total += (b.numel() + _ALIGN - 1) // _ALIGN * _ALIGN
    host = torch.empty(max(total, _ALIGN), dtype=torch.uint8, pin_memory=True)
    for o, b in zip(offs, parts):
        host[o:o + b.numel()].copy_(b)
    dev = host.to(device, non_blocking=True)     # the caching host allocator keeps `host` alive until the copy ends
    for i, o, b in zip(todo, offs, parts):
        t = tensors[i]
        out[i] = dev[o:o + b.numel()].view(t.dtype).view(t.shape)
    return out
