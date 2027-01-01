# SPDX-License-Identifier: GPL-3.0-or-later
"""The network (``fused.py`` for v760, ``v4.py`` for v4.0) run on merged view blocks: their greedy picks. On a GPU it is
replayed as CUDA graphs.

Even fused, the network is ~150 GPU kernels of a few microseconds each, so launching them from Python would cost more
than running them. ``GraphNet`` captures the backbone once per shape bucket (rows padded to a row bucket, events to ``E``
with ``39 + E`` tokens a multiple of ``event_step``) and the head once per bucket of their sizes, and
replays them. Rust writes the inputs straight into pinned buffers laid out like the graphs' static inputs, which go to the
GPU in one copy each.

    net.add(block)        # queue the backbone of a merged block's rows (while the next block is encoded)
    picks = net.finish()  # one head pass over every row added, one wait for the GPU
                          # (or job = net.submit(), other work, picks = net.collect(job))

Padding keeps the math of the real rows: padded event tokens are masked out as keys, the last layer queries only the 39
fixed tokens, and rows never interact. Padded rows see their 39 fixed tokens (so no all-masked softmax).

On the CPU the same functions run directly, on exact shapes.
"""
from __future__ import annotations

import gc
from typing import Dict, List, Tuple

import numpy as np
import torch

from . import tables as T

_ALIGN = 16
ROW_BUCKETS = (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256)   # padded rows cost GPU time


def _bucket(n: int, least: int, eighths: bool = False) -> int:
    """``n`` rounded up to a power of two, or (`eighths`) to a multiple of an eighth of the one below; >= ``least``."""
    if n <= least:
        return least
    step = 1 << max((n - 1).bit_length() - 4, 0) if eighths else 1 << (n - 1).bit_length()
    return -(-n // step) * step


def _views(layout):
    """(total bytes, [(name, dtype, shape, offset)]) of a layout's 16-byte aligned arrays."""
    out, total = [], 0
    for name, dt, shape in layout:
        dt = torch.from_numpy(np.empty(0, dt)).dtype
        out.append((name, dt, shape, total))
        total += -(-int(np.prod(shape)) * dt.itemsize // _ALIGN) * _ALIGN
    return total, out


def _split_buffer(buf, views):
    return {name: buf[o:o + int(np.prod(shape)) * dt.itemsize].view(dt).view(shape) for name, dt, shape, o in views}


def _run(layout, fn, write):
    """``fn`` on the inputs ``write`` fills in, on the CPU."""
    size, views = _views(layout)
    buf = torch.empty(size, dtype=torch.uint8)
    write(buf.numpy())
    return fn(_split_buffer(buf, views))


class _Graph:
    """One captured function of static inputs with the given layout."""

    MAX_STAGING = 4

    def __init__(self, layout, fn, device, pool, stream, amp=None):
        from .model import Precision
        self.size, views = _views(layout)
        self.dev = torch.zeros(self.size, dtype=torch.uint8, device=device)
        d = _split_buffer(self.dev, views)
        self._staging, self._next = [], 0           # [(pinned tensor, its numpy view, event of its last copy)]
        prec = Precision("tf32" if amp == "tf32" else None)     # `fused` casts for itself: no autocast
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream), torch.no_grad(), prec:
            for _ in range(2):                      # warm-up: cuBLAS handles, static bias tables
                fn(d)
        torch.cuda.current_stream(device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        # no garbage collection meanwhile: it may free another network's graphs, which invalidates a capture
        collecting = gc.isenabled()
        gc.disable()
        try:
            with torch.no_grad(), prec, torch.cuda.graph(self.graph, pool=pool, stream=stream):
                self.out = fn(d)
        finally:
            if collecting:
                gc.enable()

    def replay(self, write):
        """``write(numpy uint8 buffer)`` the inputs, queue their copy and the graph. The output is overwritten by the next
        replay of any graph of the pool."""
        k = next((i for i, s in enumerate(self._staging) if s[2].query()), None)    # a buffer the GPU is done with
        if k is None and len(self._staging) < self.MAX_STAGING:
            host = torch.zeros(self.size, dtype=torch.uint8, pin_memory=True)
            k = len(self._staging)
            self._staging.append((host, host.numpy(), torch.cuda.Event()))
        elif k is None:
            k, self._next = self._next, (self._next + 1) % self.MAX_STAGING
            self._staging[k][2].synchronize()
        host, array, copied = self._staging[k]
        write(array)
        self.dev.copy_(host, non_blocking=True)
        copied.record()
        self.graph.replay()
        return self.out


class _Pending:
    """A queued head pass: what ``GraphNet.collect`` needs to turn its output into picks."""

    def __init__(self, inputs):
        self.inputs, self.out, self.done = inputs, None, torch.cuda.Event() if torch.cuda.is_available() else None
        self.size = self.transitions = 0


class GraphNet:
    """Greedy picks of merged view blocks (module docstring). Graphs are captured on first use of a bucket. The backbones share
    one memory pool and the heads another: head graphs are dropped when the buffers they read grow, and graphs of a pool
    can only be dropped together (freeing some releases memory that the others still use)."""

    def __init__(self, model, row_buckets=ROW_BUCKETS, event_step: int = 8, amp=None):
        self.model, self.rows, self.step = model, tuple(row_buckets), int(event_step)
        self.amp = amp
        self.net = model.net({"fp16": torch.float16, "bf16": torch.bfloat16}.get(amp, torch.float32))
        self.cuda = self.net.device.type == "cuda"
        self.inputs = self.net.inputs()
        self._backbones: Dict[Tuple[int, int], _Graph] = {}
        self._heads: Dict[Tuple[int, ...], _Graph] = {}
        self._pools: Dict[str, tuple] = {}
        self._streams: Dict[str, torch.cuda.Stream] = {}
        self._outputs: tuple = ()                   # the backbone's, of every row added: what the head reads
        self._idle: List[_Pending] = []             # collected ones, for reuse
        self._blocks: List[bytes] = []
        self._n = 0                                 # rows added since the last finish

    def max_rows(self) -> int:
        return self.rows[-1]

    # replay cost model for ``split``, seconds: fixed + rows * (S * per_token + S^2 * per_pair), S = 39 + padded events;
    # fitted on an RTX 3060 (within 10%), the split is not sensitive to it
    COST = {torch.float32: (2.7e-4, 4.9e-7, 8.7e-10)}
    COST_HALF = (1.4e-4, 1.9e-7, 0.0)
    COST_CPU = (8e-4, 8e-6, 1.1e-7)      # one thread
    CPU_ROWS = 32                        # per backbone call: bounds the bias and activations (cache)

    def split(self, n_events, max_rows=None):
        """Replay boundaries for rows sorted by event count: [(r0, r1)] covering ``0 .. len(n_events)``, the cheapest by the
        cost model. Every replay but the first fills a row bucket exactly, so only the first has padded rows; more replays
        mean fewer padded events."""
        n_events = np.asarray(n_events)
        R = len(n_events)
        if R == 0:
            return []
        if (np.diff(n_events) < 0).any():
            raise ValueError("rows are not sorted by event count")
        top = min(max_rows or self.rows[-1], self.rows[-1], *(() if self.cuda else (self.CPU_ROWS,)))
        fixed, per_token, per_pair = self.COST.get(self.net.dtype, self.COST_HALF) if self.cuda else self.COST_CPU
        sizes = [r for r in self.rows if r <= max(top, self.rows[0]) and r % self.rows[0] == 0]
        return self.inputs.split((T.FIXED_TOKENS + self._padded(n_events)).tolist(), sizes, fixed, per_token, per_pair)

    def _padded(self, events):
        """Events padded so that 39 + E is a multiple of ``event_step`` (E >= 1)."""
        fx, step = T.FIXED_TOKENS, self.step if self.cuda else 1
        return -(-(fx + np.maximum(events, 1)) // step) * step - fx

    def _padded_rows(self, n: int) -> int:
        return next(r for r in self.rows if r >= n) if self.cuda else n

    def _capture(self, pool: str, layout, fn):
        if pool not in self._pools:
            self._pools[pool] = torch.cuda.graph_pool_handle()
        if pool not in self._streams:
            # warm-up and capture on streams of this object's own: cuBLAS keeps one workspace per stream, a graph replays with
            # the workspace it was captured with, and torch frees a stream's workspace when a graph captured on it is
            # destroyed. So graphs that go at different times (heads when the buffers grow, other networks') need their own.
            self._streams[pool] = torch.cuda.Stream(self.net.device)
        return _Graph(layout, fn, self.net.device, self._pools[pool], self._streams[pool], self.amp)

    def _backbone(self, block, events, r0: int, r1: int):
        """Queue the backbone of rows ``r0 .. r1-1``: its outputs, valid until the next replay."""
        Rb, most = self._padded_rows(r1 - r0), int(max(events[r0:r1]))
        if most > T.T["eventCapacity"]:
            raise ValueError(f"{most} events > eventCapacity")
        key = Rb, int(self._padded(most))
        write = lambda a: self.inputs.backbone(block, r0, r1, *key, a)      # noqa: E731
        if not self.cuda:
            return _run(self.net.layout(*key), lambda d: self.net.backbone(d, *key), write)
        g = self._backbones.get(key)
        if g is None:
            g = self._backbones[key] = self._capture("backbone", self.net.layout(*key), lambda d: self.net.backbone(d, *key))
        return tuple(x[:r1 - r0] for x in g.replay(write))

    def states(self, block, r0: int, r1: int):
        """Final backbone states [R, 39, H] of rows ``r0 .. r1-1`` (<= ``max_rows``) of a merged block, as a copy (v760)."""
        with torch.inference_mode():
            block = bytes(block)
            return self._backbone(block, self.inputs.row_events(block), r0, r1)[0].clone()

    def _reserve(self, n: int):
        """Room for the backbone outputs of ``n`` rows (kept contents; the head graphs read these buffers)."""
        have = len(self._outputs[0]) if self._outputs else 0
        if n <= have:
            return
        if self._heads:
            torch.cuda.synchronize()                # a submitted head graph may still be running
            self._heads.clear()
            del self._pools["head"]
        old, self._outputs = self._outputs, self.net.outputs(_bucket(n, 512))
        for a, b in zip(old, self._outputs):
            b[:self._n].copy_(a[:self._n])

    def add(self, block: bytes, max_rows=None):
        """Queue the backbone of every row of a merged block (cheapest with the rows sorted by event count)."""
        block = bytes(block)
        events = np.asarray(self.inputs.row_events(block))
        self._reserve(self._n + len(events))
        with torch.inference_mode():
            for r0, r1 in self.split(np.maximum.accumulate(events), max_rows):      # (unsorted: as if padded so)
                for x, out in zip(self._backbone(block, events, r0, r1), self._outputs):
                    out[self._n + r0:self._n + r1].copy_(x)
        self._blocks.append(block)
        self._n += len(events)

    def reset(self):
        """Forget the rows added since the last ``finish``."""
        self._blocks, self._n = [], 0

    def finish(self, scores: bool = False):
        """The greedy pick (legal-list index) of every row added since the last call, in order: int64. ``scores``: see ``collect``."""
        return self.collect(self.submit(), scores)

    def submit(self):
        """Queue the head pass over every row added since the last call, for ``collect``. Rows of another step may be
        added and submitted before this one is collected: the GPU runs everything in the order it was queued."""
        blocks = self._blocks
        self.reset()
        if not blocks:
            return None
        job = self._idle.pop() if self._idle else _Pending(self.net.inputs())
        inputs = job.inputs
        key = inputs.head_prepare(blocks)           # transitions, groups of them; v760: also gates and their width
        if not self.cuda:
            with torch.inference_mode():
                out = _run(self.net.head_layout(*key), lambda d: self.net.head(d, *self._outputs),
                           lambda a: inputs.head_write(*key, a))
            job.out, job.size, job.transitions = out, len(out), key[0]
            return job
        key = tuple(_bucket(x, least, eighths=least > 4) for x, least in zip(key, (64, 32, 32, 4)))
        h = self._heads.get(key)
        with torch.inference_mode():
            if h is None:
                h = self._heads[key] = self._capture("head", self.net.head_layout(*key),
                                                     lambda d: self.net.head(d, *self._outputs))
            out = h.replay(lambda a: inputs.head_write(*key, a))
            if job.out is None or len(job.out) < len(out):
                job.out = torch.zeros(2 * len(out), pin_memory=True)
            job.out[:len(out)].copy_(out, non_blocking=True)
            job.done.record()
        job.size, job.transitions = len(out), key[0]
        return job

    def collect(self, job, scores: bool = False):
        """The picks of a ``submit`` (each is collected once); with ``scores`` (v4.0) also every row's action values."""
        if job is None:
            return (np.zeros(0, np.int64), []) if scores else np.zeros(0, np.int64)
        if self.cuda:
            job.done.synchronize()                  # the one wait for the GPU
        out = job.out[:job.size].numpy()
        picks = np.asarray(job.inputs.picks(out, job.transitions), np.int64)
        if scores:
            values, sizes = job.inputs.scores(out, job.transitions)
            picks = picks, np.split(np.asarray(values, np.float32), np.cumsum(sizes)[:-1])
        self._idle.append(job)
        return picks
