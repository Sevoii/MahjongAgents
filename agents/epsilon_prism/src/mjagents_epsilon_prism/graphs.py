# SPDX-License-Identifier: GPL-3.0-or-later
"""The encoder backbone (token embedding, relation codes, encoder layers, final norm) replayed as CUDA graphs.

The eager backbone issues several hundred small kernels per forward (``relation_codes`` alone ~70 per row chunk), so
on a GPU it is bound by kernel launches, not by math. ``BackboneGraphs`` captures it once per shape bucket
(rows ``R`` padded to a row bucket, events padded to a multiple of ``event_step``, so tokens ``S = 39 + E``) and replays
it. Inputs are written on the host straight into a pinned buffer laid out like the graph's static inputs and go to the
GPU in one copy.

Padding keeps the math of the real rows: padded event tokens of a row are masked out as keys exactly like the eager
path's per-batch padding (``token_mask``), the last layer queries only the 39 fixed tokens, and rows never interact in
the encoder. Padded rows see only their 39 fixed tokens (so no all-masked softmax).
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, Tuple

import numpy as np
import torch

from . import tables as T

_ALIGN = 16
ROW_BUCKETS = (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256)   # padded rows cost GPU time


def _layout(Rb: int, Eb: int):
    """(name, dtype, shape) of the static inputs of one bucket, in buffer order."""
    W = {k: v["width"] for k, v in T.TENSORS.items()}
    fx = T.FIXED_TOKENS
    return [
        ("ROUND_CATEGORY", torch.uint8, (Rb, W["ROUND_CATEGORY"])),
        ("ROUND_SCALAR", torch.float32, (Rb, W["ROUND_SCALAR"])),
        ("SEAT_CATEGORY", torch.uint8, (Rb * 4, W["SEAT_CATEGORY"])),
        ("SEAT_SCALAR", torch.float32, (Rb * 4, W["SEAT_SCALAR"])),
        ("TILE_CATEGORY", torch.uint8, (Rb * 34, W["TILE_CATEGORY"])),
        ("EVENT_CATEGORY", torch.uint8, (Rb * Eb, W["EVENT_CATEGORY"])),
        ("EVENT_SCALAR", torch.float32, (Rb * Eb, W["EVENT_SCALAR"])),
        ("attrs", torch.uint8, (Rb, fx + Eb, W["RELATION"])),
        ("present", torch.bool, (Rb, fx + Eb)),
    ]


class _Graph:
    def __init__(self, model, Rb: int, Eb: int, pool, amp=None, stream=None):
        from .model import Precision
        dev = model.p["01stateEmbedding_tableG"].device
        self.Rb, self.Eb, self.S = Rb, Eb, T.FIXED_TOKENS + Eb
        lay = _layout(Rb, Eb)
        offs, total = [], 0
        for _, dt, shape in lay:
            n = int(np.prod(shape)) * torch.empty((), dtype=dt).element_size()
            offs.append(total)
            total += (n + _ALIGN - 1) // _ALIGN * _ALIGN
        self.host = torch.zeros(total, dtype=torch.uint8, pin_memory=True)
        self.dev = torch.zeros(total, dtype=torch.uint8, device=dev)
        self.h, self.d = {}, {}
        for (name, dt, shape), o in zip(lay, offs):
            n = int(np.prod(shape)) * torch.empty((), dtype=dt).element_size()
            self.h[name] = self.host[o:o + n].view(dt).view(shape).numpy()
            self.d[name] = self.dev[o:o + n].view(dt).view(shape)
        self.copied = torch.cuda.Event()
        types = np.array([T.TOKEN_TYPES.index(_type_at(j)) for j in range(self.S)], np.int64)
        self.ns = SimpleNamespace(
            rows=Rb, tokens=self.S, max_events=Eb, tensors=self.d,
            index={"token_types": torch.from_numpy(types).to(dev),
                   "tile_relations": torch.from_numpy(T.TILE_RELATIONS).to(dev)})
        self._pad_rows(0)
        self.dev.copy_(self.host)
        s = stream or torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad(), Precision(amp):
            for _ in range(2):                      # warm-up: cuBLAS handles, model constants
                model.backbone_static(self.ns)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), Precision(amp), torch.cuda.graph(self.graph, pool=pool, stream=s):
            self.states, self.layer0 = model.backbone_static(self.ns)

    def _pad_rows(self, R: int):
        """Rows R.. of the host buffer: zero inputs, only the 39 fixed tokens present."""
        h = self.h
        for name in ("ROUND_CATEGORY", "ROUND_SCALAR"):
            h[name][R:] = 0
        for name in ("SEAT_CATEGORY", "SEAT_SCALAR"):
            h[name][4 * R:] = 0
        h["TILE_CATEGORY"][34 * R:] = 0
        h["attrs"][R:] = 0
        h["present"][R:] = False
        h["present"][R:, :T.FIXED_TOKENS] = True

    def load(self, x):
        """Write rows ``x`` (``_Rows``) into the static inputs (one host-to-device copy)."""
        self.copied.synchronize()                   # the last copy out of `host` is done
        R, Eb, S, fx = x.rows, self.Eb, self.S, T.FIXED_TOKENS
        h = self.h
        h["ROUND_CATEGORY"][:R] = x.round_cat
        h["ROUND_SCALAR"][:R] = x.round_sc
        h["SEAT_CATEGORY"][:4 * R] = x.seat_cat
        h["SEAT_SCALAR"][:4 * R] = x.seat_sc
        h["TILE_CATEGORY"][:34 * R] = x.tile_cat
        self._pad_rows(R)
        n_ev = x.n_ev
        E = int(n_ev.sum())
        row_of_event = np.repeat(np.arange(R), n_ev)
        j = np.arange(E) - np.repeat(np.cumsum(n_ev) - n_ev, n_ev)
        h["EVENT_CATEGORY"][:] = 0
        h["EVENT_SCALAR"][:] = 0
        h["EVENT_CATEGORY"][row_of_event * Eb + j] = x.ev_cat
        h["EVENT_SCALAR"][row_of_event * Eb + j] = x.ev_sc
        at = h["attrs"]                             # RELATION -> [Rb, S, 9]: 39 fixed tokens, then the events
        at[:R] = 0
        at[:R, :fx] = x.rel_fixed
        at[row_of_event, fx + j] = x.rel_ev
        h["present"][:R] = np.arange(S)[None, :] < (fx + n_ev)[:, None]
        self.dev.copy_(self.host, non_blocking=True)
        self.copied.record()

    def replay(self, R: int, S: int):
        self.graph.replay()
        return self.states[:R], self.layer0[:R, :S]


class BackboneGraphs:
    """``load(b)`` then ``run(b)`` -> (states [R, 39, H], layer0 [R, S, H]) for a batch of at most ``ROW_BUCKETS[-1]``
    rows. Graphs are captured on first use of a bucket and share one memory pool."""

    def __init__(self, model, row_buckets=ROW_BUCKETS, event_step: int = 16, amp=None):
        self.model, self.rows, self.step = model, tuple(row_buckets), int(event_step)
        self.amp = amp
        self._g: Dict[Tuple[int, int], _Graph] = {}
        self._pool = None
        self._cur = None

    def max_rows(self) -> int:
        return self.rows[-1]

    # replay cost model for ``split``: a fixed cost per replay (host collate + load + launch) and GPU time per padded
    # row x S^2 (attention over S = 39 + padded events tokens); measured on an RTX 3060, the split is not sensitive to it
    REPLAY_COST = 6e-4
    ROW_S2_COST = 1.2e-8

    def split(self, n_events, max_rows=None):
        """Replay boundaries for rows sorted by event count: [(r0, r1)] covering ``0 .. len(n_events)``, cutting only
        between event buckets (and at the row limit) where the padding saved outweighs another replay."""
        n_events = np.asarray(n_events)
        R = len(n_events)
        if R == 0:
            return []
        top = min(max_rows or self.rows[-1], self.rows[-1])
        eb = np.maximum(self.step, -(-n_events // self.step) * self.step)
        if (np.diff(eb) < 0).any():
            raise ValueError("rows are not sorted by event count")
        cuts = sorted(set([0, R] + (np.flatnonzero(np.diff(eb)) + 1).tolist()))
        # also allow a cut every `top` rows inside long runs
        pts = []
        for a, b in zip(cuts, cuts[1:]):
            pts += list(range(a, b, top))
        pts.append(R)
        fx = T.FIXED_TOKENS

        def cost(i, j):          # one replay of rows pts[i] .. pts[j]
            n = pts[j] - pts[i]
            if n > top:
                return float("inf")
            Rb = next(r for r in self.rows if r >= n)
            S = fx + int(eb[pts[j] - 1])
            return self.REPLAY_COST + self.ROW_S2_COST * Rb * S * S

        m = len(pts)
        best, prev = [0.0] + [float("inf")] * (m - 1), [0] * m
        for j in range(1, m):
            for i in range(j - 1, -1, -1):
                if pts[j] - pts[i] > top:
                    break
                c = best[i] + cost(i, j)
                if c < best[j]:
                    best[j], prev[j] = c, i
        out, j = [], m - 1
        while j > 0:
            out.append((pts[prev[j]], pts[j]))
            j = prev[j]
        return out[::-1]

    def _key(self, b):
        Rb = next((r for r in self.rows if r >= b.rows), None)
        if Rb is None:
            raise ValueError(f"{b.rows} rows > the largest row bucket {self.rows[-1]}")
        Eb = max(self.step, -(-b.max_events // self.step) * self.step)
        if Eb > T.T["eventCapacity"]:
            raise ValueError(f"{b.max_events} events > eventCapacity")
        return Rb, Eb

    def load(self, b):
        """Stage a collated ``Batch`` (still on the CPU) for ``run``."""
        self._load(_Rows.of_batch(b))

    def load_view(self, view, r0: int, r1: int):
        """Stage rows ``r0 .. r1-1`` of a merged View straight from its arrays (no collate, no index)."""
        self._load(_Rows.of_view(view, r0, r1))

    def _load(self, b):
        key = self._key(b)
        g = self._g.get(key)
        if g is None:
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
                # warm-up and capture on this object's own stream: cuBLAS keeps one workspace per stream, and a graph replays
                # with the workspace it was captured with. On torch's shared default capture stream that workspace can live in
                # another library's graph pool (e.g. a Model S graph captured earlier in the process) and be freed under us.
                self._stream = torch.cuda.Stream()
            g = self._g[key] = _Graph(self.model, *key, self._pool, self.amp, self._stream)
        g.load(b)
        self._cur = (g, b.rows, b.tokens)

    def run(self):
        g, R, S = self._cur
        self._cur = None
        return g.replay(R, S)


class _Rows:
    """The backbone inputs of R rows: categories / scalars (BF16 widened), RELATION as [R, 39, 9] fixed tokens and
    [E, 9] events, events per row."""
    __slots__ = ("rows", "max_events", "tokens", "n_ev", "round_cat", "round_sc", "seat_cat", "seat_sc", "tile_cat",
                 "ev_cat", "ev_sc", "rel_fixed", "rel_ev")

    @classmethod
    def of_batch(cls, b):
        x, t, R, fx = cls(), b.tensors, b.rows, T.FIXED_TOKENS
        x.rows, x.max_events, x.tokens = R, b.max_events, b.tokens
        x.n_ev = b.row_columns[:, T.ROW_COL["EVENTS"]].astype(np.int64)
        x.round_cat, x.round_sc = t["ROUND_CATEGORY"].numpy(), t["ROUND_SCALAR"].numpy()
        x.seat_cat, x.seat_sc = t["SEAT_CATEGORY"].numpy(), t["SEAT_SCALAR"].numpy()
        x.tile_cat, x.ev_cat, x.ev_sc = t["TILE_CATEGORY"].numpy(), t["EVENT_CATEGORY"].numpy(), t["EVENT_SCALAR"].numpy()
        rel = t["RELATION"].numpy()                 # Java's TOKEN layout [round R | seats 4R | tiles 34R | events E]
        x.rel_fixed = np.concatenate([rel[0:R][:, None], rel[R:5 * R].reshape(R, 4, -1),
                                      rel[5 * R:fx * R].reshape(R, 34, -1)], axis=1)
        x.rel_ev = rel[fx * R:]
        return x

    @classmethod
    def of_view(cls, view, r0, r1):
        from .batch import bf16_to_f32
        x, a, R, fx = cls(), view.arrays, r1 - r0, T.FIXED_TOKENS
        if R <= 0:
            raise ValueError("empty batch")
        m = view.meta
        x.n_ev = m["n_event"][r0:r1].astype(np.int64)
        ev0 = int(m["event_start"][r0])
        ev1 = ev0 + int(x.n_ev.sum())
        if r1 < view.D and int(m["event_start"][r1]) != ev1:
            raise ValueError("event_start is not cumulative (not a merged block?)")
        x.rows, x.max_events = R, int(x.n_ev.max())
        x.tokens = fx + x.max_events
        x.round_cat, x.round_sc = a["ROUND_CATEGORY"][r0:r1], bf16_to_f32(a["ROUND_SCALAR"][r0:r1])
        x.seat_cat, x.seat_sc = a["SEAT_CATEGORY"][4 * r0:4 * r1], bf16_to_f32(a["SEAT_SCALAR"][4 * r0:4 * r1])
        x.tile_cat = a["TILE_CATEGORY"][34 * r0:34 * r1]
        x.ev_cat, x.ev_sc = a["EVENT_CATEGORY"][ev0:ev1], bf16_to_f32(a["EVENT_SCALAR"][ev0:ev1])
        x.rel_fixed = a["RELATION"][fx * r0:fx * r1].reshape(R, fx, -1)
        x.rel_ev = view.ev_rel[ev0:ev1]
        return x


def _type_at(j):
    if j < T.TYPE_FIRST["SEAT"]:
        return "ROUND"
    if j < T.TYPE_FIRST["TILE"]:
        return "SEAT"
    return "TILE" if j < T.TYPE_FIRST["EVENT"] else "EVENT"
