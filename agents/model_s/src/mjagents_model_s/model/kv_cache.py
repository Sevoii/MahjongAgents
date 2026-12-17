# SPDX-License-Identifier: MIT
"""Attention cache shared by many independent streams of different lengths (batched inference of dense models), and the
packed-batch layout that drives a forward over it."""

import numpy as np
import torch


class KVCache:
    """One ``[rows, length, 2 (k, v), kv_heads, head_dim]`` buffer per layer application; a stream owns a row.

    A position holds its k and v side by side, so a row's first positions are one contiguous slab (cheap to gather) and a
    token is written with a single indexed store. The buffers only hold values. The caller tracks how many positions of a
    row are valid, so positions past that length (tentative tokens, an old round) are garbage that a later write
    replaces. Buffers are allocated at the first write, in the dtype of the projections, and grow on demand.
    """

    def __init__(self, n_layers, fixed=None):
        """``fixed=(n_rows, length)``: allocate exactly that (at the first write) and never move the buffers, so CUDA
        graphs can keep their addresses; ``reserve`` then only checks."""
        self.layers = [None] * n_layers
        self.n_rows = self.length = 0
        self.fixed = fixed
        if fixed is not None:
            self.n_rows, self.length = fixed

    def reserve(self, n_rows, length):
        """Make room for rows < n_rows and positions < length."""
        if self.fixed is not None:
            if n_rows > self.n_rows or length > self.length:
                raise RuntimeError(f"fixed KV cache of {self.n_rows} rows x {self.length} positions, batch needs "
                                   f"{n_rows} x {length}")
            return
        if n_rows > self.n_rows:
            self.n_rows = max(n_rows, 2 * self.n_rows, 16)
        if length > self.length:
            self.length = max(length, self.length * 3 // 2, 64)

    def _buffer(self, layer, like):
        old = self.layers[layer]
        if old is None or old.size(0) < self.n_rows or old.size(1) < self.length:
            new = torch.zeros(self.n_rows, self.length, 2, like.size(1), like.size(2), dtype=like.dtype, device=like.device)
            if old is not None:
                new[:old.size(0), :old.size(1)] = old
            self.layers[layer] = new
        return self.layers[layer]

    def write(self, layer, rows, positions, k, v):
        """Store the k, v [N, kv_heads, head_dim] of N tokens at (rows[i], positions[i]) (both [N])."""
        buf = self._buffer(layer, k)
        buf[rows, positions] = torch.stack((k, v), 1)

    def window(self, layer, rows, width):
        """Cached positions [0, width) of ``rows`` [B]: [B, width, 2, kv_heads, head_dim]."""
        return self.layers[layer][rows, :width]


def _ceil(n, multiple):
    return -(-n // multiple) * multiple


class AttnGroup:
    """Consecutive packed rows that attend together: queries padded to ``S`` per row, keys to ``width`` positions.

    tok0 / n_tok: the group's tokens in the packed sequence; rows / past [B_g]: cache rows and cached lengths;
    q_idx [B_g, S] (packed index within the group of each padded query slot, padding repeats the row's last token) and
    real [n_tok] (flat index into the padded [B_g * S] layout of the real queries) exist only when S > 1.
    """

    def __init__(self, tok0, n_tok, S, width, rows, past, q_idx, real):
        self.tok0, self.n_tok, self.S, self.width = tok0, n_tok, S, width
        self.rows, self.past, self.q_idx, self.real = rows, past, q_idx, real
        self._masks = {}

    @property
    def B(self):
        return self.rows.numel()

    def reset_masks(self):
        self._masks = {}

    def mask(self, dtype, rep):
        """Additive mask [B_g, 1, rep * S, width]: row b's query j (slot of ``S``) sees positions <= past_b + j. Query
        order is head-in-kv-group major, then slot (the layout attention uses). Built once per forward."""
        key = (dtype, rep)
        if key not in self._masks:
            dev = self.past.device
            allowed = (torch.arange(self.width, device=dev)[None, None]
                       <= self.past[:, None, None] + torch.arange(self.S, device=dev)[None, :, None])
            bias = torch.zeros(allowed.shape, dtype=dtype, device=dev).masked_fill_(~allowed, float("-inf"))
            self._masks[key] = bias.repeat(1, rep, 1)[:, None]
        return self._masks[key]


class PackedPlan:
    """Layout of one packed forward: the suffixes of B streams as one sequence of N = sum(lens) real tokens, no padding.

    rows [B] cache row of each stream, past [B] its valid cached positions, lens [B] suffix lengths (host integer arrays,
    in any order). The plan sorts the rows by suffix length: ``order[i]`` is the input row at packed row i, and the
    caller must lay the tokens out in that order (row i's tokens start at ``starts[i]``).

    For the attention call the rows form groups: all one-token rows are one group (their queries need no padding);
    longer suffixes are grouped by a cost rule that trades padded query slots against the kernels of another group
    (``GROUP_COST`` slots). Within a group the queries are padded to the longest suffix and
    the keys to the widest ``past + len`` (rounded up to ``pad_multiple``); everything else in the forward (embedding,
    projections, norms, FFN, RoPE) runs on the N real tokens.
    """

    GROUP_COST = 2048

    def __init__(self, rows, past, lens, device, pad_multiple=8, defer=False):
        rows, past, lens = (np.asarray(x, np.int64) for x in (rows, past, lens))
        if not len(rows) or (lens < 1).any() or (past < 0).any():
            raise ValueError("a packed batch needs rows with suffixes of at least one token")
        if len(set(rows.tolist())) != len(rows):
            raise ValueError("a packed batch needs distinct cache rows (one stream per row)")
        self.order = order = np.argsort(lens, kind="stable")
        rows, past, lens = rows[order], past[order], lens[order]
        self.B, self.N = len(rows), int(lens.sum())
        self.n_rows = int(rows.max()) + 1
        self.starts = starts = np.cumsum(lens) - lens
        tok_row = np.repeat(np.arange(self.B), lens)
        pos = past[tok_row] + np.arange(self.N) - starts[tok_row]

        arrays = [rows[tok_row], pos, starts + lens - 1]
        spans, a = [], 0
        while a < self.B:
            b = int(np.searchsorted(lens, 1, side="right")) if lens[a] == 1 else a + 1
            # A longer suffix joins the group while padding the shorter rows up to it costs fewer query slots than the
            # extra group (its own attention kernels per layer) would.
            while lens[a] > 1 and b < self.B and (b - a) * (lens[b] - lens[b - 1]) <= self.GROUP_COST:
                b += 1
            S, width = int(lens[b - 1]), _ceil(int((past[a:b] + lens[a:b]).max()), pad_multiple)
            q_idx = real = None
            if S > 1:
                slot = np.arange(S)[None]
                q_idx = starts[a:b, None] - starts[a] + np.minimum(slot, lens[a:b, None] - 1)
                real = (np.arange(b - a)[:, None] * S + slot)[slot < lens[a:b, None]]
            group = [rows[a:b], past[a:b]] + ([q_idx, real] if S > 1 else [])
            spans.append((int(starts[a]), int(lens[a:b].sum()), S, width, group))
            arrays += group
            a = b
        # one host-to-device copy for every index array of the plan (``defer``: the caller uploads ``self.host`` itself,
        # e.g. inside a ``HostStage``, and calls ``bind`` with the device copy)
        self.host = np.concatenate([x.ravel() for x in arrays])
        self._arrays = [x.shape for x in arrays]
        self._spans = spans
        self.length = max(sp[3] for sp in spans)              # cache positions the forward reads
        self.q_slots = sum(sp[4][0].size * sp[2] for sp in spans)   # padded query slots of the attention calls
        self.kv_read = sum(sp[4][0].size * sp[3] for sp in spans)   # key positions the attention calls read
        self.kv_needed = int((past + lens).sum())
        self.groups = []
        if not defer:
            self.bind(torch.from_numpy(self.host).to(device))

    def bind(self, flat):
        """Attach the device copy `flat` (int64 [len(self.host)]) of the plan's index arrays."""
        parts, o = [], 0
        for shape in self._arrays:
            n = int(np.prod(shape))
            parts.append(flat[o:o + n].view(shape))
            o += n
        self.tok_rows, self.tok_pos, self.last = parts[:3]
        parts, self.groups = parts[3:], []
        for tok0, n_tok, S, width, group in self._spans:
            mine, parts = parts[:len(group)], parts[len(group):]
            self.groups.append(AttnGroup(tok0, n_tok, S, width, *mine, *([None] * (4 - len(mine)))))
