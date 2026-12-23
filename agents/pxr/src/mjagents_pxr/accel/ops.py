"""Copies, graph launches, waits and records for a stream, queued by one native call that does without Python's lock.

    ops = Ops()
    ops.copy(dst, src)                      # src contiguous; on the host it must stay until the copy is done
    ops.launch(graph)
    ops.record(ev)
    ops.run(torch.cuda.current_stream())
"""
from __future__ import annotations

import ctypes
import functools

import numpy as np
import torch
from torch import Tensor

from mjagents_pxr.accel.build import CUDA, library

SRC = CUDA / "ops.cu"


@functools.cache
def _ops() -> ctypes._CFuncPtr:
    return library(SRC).pxr_ops


class Ops:
    """Copies and graph launches for a stream, put into its queue by one call that does without Python's lock."""

    def __init__(self) -> None:
        self.v: list[tuple[int, int, int, int]] = []

    def copy(self, dst: Tensor, src: Tensor) -> None:
        """src (contiguous; on the host it must stay as it is until the copy is done) over dst's first elements."""
        if dst.dtype != src.dtype or src.numel() > dst.numel() or not (src.is_contiguous() and dst.is_contiguous()):
            raise ValueError(f"a copy of {tuple(src.shape)} {src.dtype} over {tuple(dst.shape)} {dst.dtype}")
        self.v.append((0, dst.data_ptr(), src.data_ptr(), src.numel() * src.element_size()))

    def launch(self, graph: torch.cuda.CUDAGraph) -> None:
        """Queue a launch of a captured graph."""
        self.v.append((1, graph.raw_cuda_graph_exec(), 0, 0))

    def wait(self, ev: torch.cuda.Event) -> None:
        """Queue a wait for an event."""
        self.v.append((2, ev.cuda_event, 0, 0))

    def record(self, ev: torch.cuda.Event) -> None:
        """Queue a record of an event."""
        self.v.append((3, ev.cuda_event, 0, 0))

    def run(self, stream: torch.cuda.Stream) -> None:
        """Submit the queued operations to `stream` in one native call."""
        v = np.array(self.v, np.int64)
        if len(v) and _ops()(v.ctypes.data_as(ctypes.c_void_p), len(v), ctypes.c_void_p(stream.cuda_stream)):
            raise RuntimeError("CUDA error in pxr_ops")


def event(blocking: bool = False) -> torch.cuda.Event:
    """An event that exists on the GPU already (PyTorch makes it at its first record); blocking: who waits for it
    sleeps."""
    ev = torch.cuda.Event(blocking=blocking)
    ev.record()
    return ev
