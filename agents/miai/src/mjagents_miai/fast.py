# SPDX-License-Identifier: MIT
"""Fast GPU stepping for MikiriNet: TF32 / fp16 matrix math, in-place KV ring, no host syncs, CUDA graphs per batch bucket.

``MikiriNet.step`` (model.py) is the reference: fp32 throughout, verified against the C++ oracle. ``FastMikiri`` runs
the same network with

* ``precision="tf32"`` (default): fp32 activations with TF32 tensor-core GEMMs, as accurate as the reference against
  the oracle; ``"fp16"``: the matrix inputs in fp16 (same 10-bit mantissa as TF32, half the memory traffic; the
  range is checked by ``tests/test_fast.py``); norms, softmax and the residual stream stay fp32 either way. Fresh k / v
  are rounded to bf16 as the model itself does (the C++ engine and ``MikiriNet.step``); the ring stores them as bf16
  (tf32) or as fp16 (fp16: every bf16-rounded value is exact in fp16, and attention then reads it without a cast);
* the cell embedding as one ``embedding_bag`` (sum) instead of materializing ``[B, keys, slots, width]``;
* a ring of ``window`` slots: the fresh k / v are written first, then each stream's history is gathered and attended
  with two batched matmuls (GQA), so it is never concatenated or converted to fp32;
* residual linears as one in-place ``addmm`` into the fp32 residual (accumulated in fp32, no separate cast and add);
  the FFN's relu^2 stays in the GEMM dtype (on the fp16 path the down projection reads fp16 anyway, and the square of
  an fp16 value rounds the same either way);
* fp16 only: the embedding, the norms, the split into heads (with rotation and ring writes) and the temporal attention
  are CUDA kernels (``kernels.py``; ``kernels=False`` runs the torch versions). The attention reads each stream's
  history where it lies in the ring instead of copying all ``window`` slots of it out first;
* ``cublas=True`` (experimental, fp16 only, off by default): the blocks' matrix products also sum in fp16
  (``mjagents.cublas``), twice the rate on GeForce tensor cores for about twice the rounding error;
* no host synchronization inside ``step`` (resets via ``torch.where``), so it can be captured;
* ``step(..., n_out=n)`` returns logits for the first ``n`` rows only: the other rows (frames whose logits nobody
  reads) stop after the last layer has written its k / v, skipping the rest of that layer and the readout;
* ``FastMikiri.step`` replays a CUDA graph captured for the smallest bucket ``>= B`` (padding rows step private dummy
  streams), so a step costs a few kernel launches instead of ~900.

``tests/test_fast.py`` measures the greedy agreement with the oracle on its decision frames.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from mjagents.cuda import without_kernels

from .model import MASKED_LOGIT, MikiriNet, Outcome, _rotate


def _rms(x, eps, w=None):
    return F.rms_norm(x, (x.shape[-1],), w, eps)

class _tf32:
    """Allow TF32 GEMMs inside the block only (eager steps and graph capture; replays reuse the captured kernels)."""

    def __init__(self, on: bool):
        self.on = on

    def __enter__(self):
        self.prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = self.on or self.prev

    def __exit__(self, *exc):
        torch.backends.cuda.matmul.allow_tf32 = self.prev


# larger steps run in chunks; compute bound from ~16 rows, so the steps above that are spaced to keep padding low
BUCKETS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256)
OUT_BUCKETS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)   # rows that need logits, capped at the batch bucket


class FastMikiri:
    """``step(cells, stream_idx, reset, mask)`` over ``n_streams`` streams (call ``ensure(n)`` to grow; the ring is
    kept). ``graphs=False`` runs eagerly (on CPU use the reference instead). With the value and temperature heads (a net
    loaded with ``outcome=True``) ``step`` returns ``(logits, Outcome)``; they run in fp32 here too."""

    def __init__(self, net: MikiriNet, n_streams: int = 0, graphs: Optional[bool] = None,
                 buckets=BUCKETS, precision: str = "tf32", kernels: bool = True, cublas: bool = False):
        if precision not in ("tf32", "fp16"):
            raise ValueError(f"precision must be 'tf32' or 'fp16', got {precision!r}")
        if cublas and (precision != "fp16" or net.device.type != "cuda"):
            raise ValueError("cublas=True needs precision='fp16' and a CUDA device")
        self.precision = precision
        self.net, self.a = net, net.spec
        a = self.a
        self.dev = net.device
        self.graphs = (self.dev.type == "cuda") if graphs is None else graphs
        self.buckets = tuple(buckets)
        mdt = torch.float16 if precision == "fp16" else torch.float32   # tf32: fp32 activations, TF32 tensor-core GEMMs
        self.mdt = mdt
        # residual stream dtype: fp16 on the fp16 path (its largest value over the oracle streams is ~2.6e3, far below
        # fp16's 65504; norms and GEMMs accumulate in fp32), fp32 on tf32
        self.xdt = mdt
        self.wb = {k: v.to(mdt).contiguous() for k, v in net.w.items() if v.dim() == 2 and not k.startswith("actor.embed")}
        self.w = net.w
        V, D = a["cell_vocab"], a["width"]
        # embedding table with a zero padding row at index V (absent cells). The fixed entry rotation is linear, so it
        # is applied to the table and the key embedding once here instead of to every frame
        ec, es = net.entry_cos, net.entry_sin
        self.table = _rotate(torch.cat((net.w["actor.embed.cell"], torch.zeros(1, D, device=self.dev)), 0),
                             ec, es).contiguous()
        self.key_emb = _rotate(net.w["actor.embed.key"], ec, es).contiguous()
        # per-head q / k norm gains in the GEMM dtype (fused into F.rms_norm)
        self.gain = {k: v.to(mdt) for k, v in net.w.items() if k.endswith("_norm") and v.dim() == 1
                     and k != "actor.output_norm"}
        self.cap = a["window"]
        self.kernels = bool(kernels) and precision == "fp16" and self.dev.type == "cuda"
        if self.kernels:
            try:
                from .kernels import Embed, Heads, RingAttention, RmsNorm
                K, eps, Hq, Hk = a["keys"], a["rms_eps"], a["temporal_heads"], a["temporal_kv_heads"]
                self.ring_attention = RingAttention(K * Hk, Hq // Hk, self.cap, a["temporal_head_dim"])
                self.norm = RmsNorm(D, eps)
                self.spatial_heads = Heads(K, a["spatial_heads"], a["spatial_heads"], a["spatial_head_dim"], eps)
                self.temporal_heads = Heads(K, Hq, Hk, a["temporal_head_dim"], eps, self.cap)
                self.embed = Embed(K, a["slots"], D)
            except (OSError, RuntimeError) as e:
                without_kernels("miai", e)
                self.kernels = False
        self.gemm = None
        if cublas:
            from mjagents.cublas import HalfGemm
            self.gemm = HalfGemm()
        self.columns = a["actions"] + (0 if net.outcome is None else 2 + len(net.outcome.bins))    # of ``_forward``
        self.n_streams = 0
        self.kv = None
        self.pos = None
        self._graphs: Dict[int, tuple] = {}
        self._pool = None
        self.ensure(n_streams)

    # -- cache ----------------------------------------------------------------------------------------------------
    def ensure(self, n_streams: int):
        """At least `n_streams` real streams, plus one dummy row that every padding row of a bucket steps (their
        writes collide harmlessly). Growing keeps the ring contents and drops the captured graphs."""
        if self.kv is not None and n_streams <= self.n_streams:
            return
        a = self.a
        rows = n_streams + 1
        kh = a["keys"] * a["temporal_kv_heads"]
        # the model rounds fresh k / v to bf16; fp16 holds every such value exactly (10-bit mantissa), so the fp16 path
        # keeps its ring in fp16 and attends without converting the history every step
        rdt = torch.float16 if self.precision == "fp16" else torch.bfloat16
        kv = torch.zeros(a["layers"], 2, rows, kh, self.cap, a["temporal_head_dim"], dtype=rdt, device=self.dev)
        pos = torch.zeros(rows, dtype=torch.long, device=self.dev)
        if self.kv is not None:
            if self.dev.type == "cuda":
                torch.cuda.synchronize()    # another lane's steps may still run on the graphs dropped below
            kv[:, :, :self.n_streams] = self.kv[:, :, :self.n_streams]
            pos[:self.n_streams] = self.pos[:self.n_streams]
        self.kv, self.pos, self.n_streams = kv, pos, n_streams
        self._graphs.clear()
        self._pool = None

    def reset_streams(self, idx):
        self.pos[torch.as_tensor(idx, device=self.dev, dtype=torch.long)] = 0

    # -- network --------------------------------------------------------------------------------------------------
    def _lin(self, x, name):
        return (x.to(self.mdt) @ self.wb[name].t()).float()

    def _mul(self, x, name):
        """``x @ W^T`` in the GEMM dtype."""
        w = self.wb[name]
        return x @ w.t() if self.gemm is None else self.gemm(x, w)

    def _norm(self, x):
        """Pre-norm (no gain), in the residual dtype (= the GEMM input dtype)."""
        return self.norm(x) if self.kernels else _rms(x, self.a["rms_eps"])

    def _res(self, x, h, name):
        """x += h @ W^T in place, one GEMM with fp32 accumulation (the sum is rounded to the residual dtype; with
        ``cublas`` it accumulates in fp16)."""
        if self.gemm is not None:
            return self.gemm.add_(x, h.contiguous(), self.wb[name])
        x2 = x.view(-1, x.shape[-1])
        x2.addmm_(h.reshape(-1, h.shape[-1]), self.wb[name].t())
        return x

    def _spatial(self, x, p, tap=None):
        a, w = self.a, self.w
        B, K, D = x.shape
        H, d = a["spatial_heads"], a["spatial_head_dim"]
        g = self.gain
        qkv = self._mul(self._norm(x), p + ".qkv.weight")
        q, k, v = qkv.unflatten(-1, (3, H, d)).unbind(2)
        if self.kernels:
            self.spatial_heads.spatial(qkv, w[p + ".q_norm"], w[p + ".k_norm"])
        else:
            q, k = _rms(q, a["rms_eps"], g[p + ".q_norm"]), _rms(k, a["rms_eps"], g[p + ".k_norm"])
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))                  # [B, H, K, d]
        if tap is not None:
            tap.append((k, v))
        o = F.scaled_dot_product_attention(q, k, v)
        return self._res(x, o.transpose(1, 2).reshape(B, K, H * d), p + ".output.weight")

    def _ffn(self, x, p):
        h = torch.relu_(self._mul(self._norm(x), p + ".up.weight"))
        return self._res(x, h.mul_(h), p + ".down.weight")

    def _temporal(self, x, p, layer, idx, slot, rope, count, n=None):
        a, g = self.a, self.gain
        B, K, D = x.shape
        Hq, Hk, d = a["temporal_heads"], a["temporal_kv_heads"], a["temporal_head_dim"]
        G = Hq // Hk                                                      # q head h uses kv head h // G
        qkv = self._mul(self._norm(x), p + ".qkv.weight")
        if self.kernels:
            keys, values = self.kv[layer, 0], self.kv[layer, 1]
            q = self.temporal_heads.temporal_(qkv, self.w[p + ".q_norm"], self.w[p + ".k_norm"], rope, keys, values, idx, slot)
            if n is not None:
                x, q, idx, count, B = x[:n], q[:n], idx[:n], count[:n], n
            if B == 0:
                return x
            o = self.ring_attention(q.view(B, K * Hk, G, d), keys, values, idx, count)
            return self._res(x, o.view(B, K, Hq * d), p + ".output.weight")
        q = _rms(qkv[..., :Hq * d].unflatten(-1, (Hq, d)), a["rms_eps"], g[p + ".q_norm"])
        k = _rms(qkv[..., Hq * d:(Hq + Hk) * d].unflatten(-1, (Hk, d)), a["rms_eps"], g[p + ".k_norm"])
        v = qkv[..., (Hq + Hk) * d:]
        k = self._rotate_heads(k.view(B, K * Hk, d), rope)                # temporal RoPE
        ring_k, ring_v = self.kv[layer, 0], self.kv[layer, 1]          # [rows, K*Hk, cap, d]
        heads = torch.arange(K * Hk, device=x.device)
        rdt, bf = ring_k.dtype, torch.bfloat16
        ring_k[idx[:, None], heads[None], slot[:, None]] = k.to(bf).to(rdt)                         # bf16-rounded
        ring_v[idx[:, None], heads[None], slot[:, None]] = v.reshape(B, K * Hk, d).to(bf).to(rdt)
        if n is not None:   # only the first n rows go on (their leading slice is a view): the others stop here
            x, q, idx, count, B = x[:n], q[:n], idx[:n], count[:n], n
            rope = tuple(r[:n] for r in rope)
            if n == 0:
                return x
        q = self._rotate_heads(q.view(B, K * Hq, d), rope).view(B, K * Hk, G, d)
        valid = torch.arange(self.cap, device=x.device)[None] < count[:, None]
        hk, hv = ring_k[idx], ring_v[idx]                                 # [B, K*Hk, cap, d]
        md = self.mdt
        if hk.dtype != md:
            hk, hv = hk.to(md), hv.to(md)                                 # tf32: the bf16 ring widened (as the reference)
        if md == torch.float16:
            # the G query heads of a kv head are the query length: one fused attention per (row, key, kv head)
            o = F.scaled_dot_product_attention(q, hk, hv, attn_mask=valid[:, None, None, :])   # [B, K*Hk, G, d]
        else:   # fp32 SDPA has no tensor-core kernel: TF32 matmuls are faster here
            sc = torch.matmul(q, hk.transpose(-1, -2)) * (1.0 / math.sqrt(d))                    # [B, K*Hk, G, cap]
            sc = sc.masked_fill(~valid[:, None, None, :], float("-inf"))
            o = torch.matmul(torch.softmax(sc, dim=-1), hv)
        return self._res(x, o.reshape(B, K, Hq * d), p + ".output.weight")

    def _rope(self, pos):
        """Temporal RoPE at ``pos`` for ``_rotate_heads``. fp16: ``([B, d, d],)`` rotation matrices, so ``x @ R``
        rotates the half-split pairs ``(x[j], x[j + d/2])`` by ``pos * inv_freq[j]`` in one batched GEMM. tf32:
        ``(cos, sin)`` ``[B, d/2]`` for the exact fp32 elementwise rotation (a TF32 GEMM would round q / k to 10 bits,
        past the reference's tolerance)."""
        ang = pos.float()[:, None] * self.net.t_inv[None]                  # [B, d/2]
        c, s = torch.cos(ang), torch.sin(ang)
        if self.kernels or self.mdt != torch.float16:
            return c, s
        h = c.shape[1]
        r = torch.zeros(pos.shape[0], 2 * h, 2 * h, device=pos.device)
        j = torch.arange(h, device=pos.device)
        r[:, j, j] = c
        r[:, j + h, j + h] = c
        r[:, j + h, j] = -s
        r[:, j, j + h] = s
        return (r.to(self.mdt),)

    @staticmethod
    def _rotate_heads(xh, rope):
        """xh [B, n, d] rotated per row by ``rope`` (see ``_rope``)."""
        if len(rope) == 1:
            return torch.bmm(xh, rope[0])
        c, s = rope
        return _rotate(xh, c[:, None, :], s[:, None, :])

    def _forward(self, cells, idx, reset, mask, n_out=None):
        """Graph-safe step: cells [B, K, S] long, idx [B] long, reset [B] bool, mask [B, A] bool -> logits [n_out, A]
        of the first ``n_out`` rows (default all); every row's k / v is committed either way. With the outcome heads their
        numbers follow in the same rows: value, temperature, value_probs."""
        a, w = self.a, self.w
        B, K, S = cells.shape
        V = a["cell_vocab"]
        pos = torch.where(reset, torch.zeros_like(idx), self.pos[idx])
        if self.kernels:
            x = self.embed(cells, self.table, self.key_emb)
        else:
            flat = torch.where(cells >= 0, cells, torch.full_like(cells, V)).view(B * K, S)
            x = (F.embedding_bag(flat, self.table, mode="sum", padding_idx=V).view(B, K, -1)
                 + self.key_emb[None]).to(self.xdt)
        rope = self._rope(pos)
        slot = pos % self.cap
        count = torch.clamp(pos + 1, max=self.cap)                         # slots of the ring in use, this frame's included
        L = a["layers"]
        n = B if n_out is None else n_out
        dec = self.net.outcome if n else None
        spatial = None if dec is None else []                              # the post-spatial k / v it attends to
        for i in range(L):
            p = f"actor.blocks.{i}"
            x = self._spatial(x, p + ".pre_spatial")
            x = self._ffn(x, p + ".pre_ffn")
            x = self._temporal(x, p + ".temporal", i, idx, slot, rope, count, n if i == L - 1 else None)
            if n == 0 and i == L - 1:      # not before: every layer has to write its k / v
                break
            x = self._ffn(x, p + ".mid_ffn")
            x = self._spatial(x, p + ".post_spatial", spatial)
            x = self._ffn(x, p + ".post_ffn")
        self.pos[idx] = pos + 1
        if n == 0:
            return torch.empty(0, self.columns, device=self.dev)
        y = _rms(x.float(), a["rms_eps"], w["actor.output_norm"])
        tk, tf = a["tile_keys"], a["tile_families"]
        tile = (self._lin(y[:, :tk], "actor.readout.tile.weight") + w["actor.readout.tile.bias"]).reshape(n, tk * tf)
        glob = self._lin(y[:, K - 1], "actor.readout.global.weight") + w["actor.readout.global.bias"]
        raw = torch.cat((tile, glob), dim=1)
        out = torch.where(mask[:n], raw, torch.full_like(raw, MASKED_LOGIT))
        if dec is None:
            return out
        valid = torch.arange(self.cap, device=self.dev)[None] < count[:n, None]
        first = (K - 1) * a["temporal_kv_heads"]                           # the register's heads in the ring, k and v
        o = dec(cells[:n], pos[:n], valid, (kv[:, idx[:n], first:].float() for kv in self.kv),
                [(k[:n], v[:n]) for k, v in spatial])
        return torch.cat((out, o.value[:, None], o.temperature[:, None], o.value_probs), dim=1)

    # -- graphs ---------------------------------------------------------------------------------------------------
    def _bucket(self, B: int) -> int:
        for b in self.buckets:
            if b >= B:
                return b
        raise ValueError(f"batch {B} is larger than the largest bucket {self.buckets[-1]}")

    @staticmethod
    def _out_bucket(n: int, Bb: int) -> int:
        return min(next(b for b in OUT_BUCKETS + (Bb,) if b >= n), Bb)

    def _graph(self, Bb: int, Nb: int):
        g = self._graphs.get((Bb, Nb))
        if g is not None:
            return g
        a = self.a
        cells = torch.full((Bb, a["keys"], a["slots"]), -1, dtype=torch.long, device=self.dev)
        idx = torch.full((Bb,), self.n_streams, dtype=torch.long, device=self.dev)    # the dummy row until filled
        reset = torch.ones(Bb, dtype=torch.bool, device=self.dev)
        mask = torch.ones(Bb, a["actions"], dtype=torch.bool, device=self.dev)
        saved = self.pos.clone()
        # warm-up and capture on this object's own stream: cuBLAS keeps one workspace per stream, and a graph replays
        # with the workspace it was captured with. On torch's shared default capture stream that workspace can live in
        # another library's graph pool (e.g. a Model S graph captured earlier in the process) and be freed under us.
        if getattr(self, "_stream", None) is None:
            self._stream = torch.cuda.Stream(self.dev)
        s = self._stream
        s.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(s), torch.no_grad(), _tf32(self.precision == "tf32"):
            for _ in range(2):
                self._forward(cells, idx, reset, mask, Nb)
        torch.cuda.current_stream(self.dev).wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        with torch.no_grad(), _tf32(self.precision == "tf32"), torch.cuda.graph(graph, pool=self._pool, stream=s):
            out = self._forward(cells, idx, reset, mask, Nb)
        self.pos.copy_(saved)
        g = self._graphs[(Bb, Nb)] = (graph, cells, idx, reset, mask, out)
        return g

    def step(self, cells, stream_idx, reset=None, mask=None, n_out: Optional[int] = None):
        """Advance ``B`` distinct streams one frame each; returns masked logits ``[n_out, actions]`` of the first
        ``n_out`` rows (default all ``B``) on the device (only valid until the next ``step`` when graphs are used: copy
        or consume it first). Put the rows whose logits you need first. With the outcome heads: ``(logits, Outcome)``, both
        of those rows and just as short-lived."""
        out = self._step(cells, stream_idx, reset, mask, n_out)
        if self.net.outcome is None:
            return out
        A = self.a["actions"]
        return out[:, :A], Outcome(out[:, A], out[:, A + 1], out[:, A + 2:])

    @torch.no_grad()
    def _step(self, cells, stream_idx, reset, mask, n_out) -> torch.Tensor:
        dev = self.dev
        cells = torch.as_tensor(cells).to(dev, non_blocking=True)
        idx = torch.as_tensor(stream_idx).to(dev, non_blocking=True)
        B = cells.shape[0]
        reset = (torch.zeros(B, dtype=torch.bool) if reset is None else torch.as_tensor(reset)).to(dev)
        mask = (torch.ones(B, self.a["actions"], dtype=torch.bool) if mask is None
                else torch.as_tensor(mask)).to(dev, non_blocking=True)
        n_out = B if n_out is None else min(int(n_out), B)
        if not self.graphs:    # (the copies into a graph's inputs convert the dtypes themselves)
            cells, idx, reset, mask = cells.long(), idx.long(), reset.bool(), mask.bool()
            with _tf32(self.precision == "tf32"):
                return self._forward(cells, idx, reset, mask, n_out)
        top = self.buckets[-1]
        if B > top:   # larger than the biggest graph: consecutive chunks (distinct streams, so the order is free)
            return torch.cat([self._step(cells[i:i + top], idx[i:i + top], reset[i:i + top], mask[i:i + top],
                                         max(0, min(n_out - i, top))).clone() for i in range(0, B, top)])
        Bb = self._bucket(B)
        graph, g_cells, g_idx, g_reset, g_mask, out = self._graph(Bb, self._out_bucket(n_out, Bb))
        g_cells[:B].copy_(cells)
        g_idx[:B].copy_(idx)
        g_reset[:B].copy_(reset)
        g_mask[:B].copy_(mask)
        if Bb > B:   # padding rows: dummy streams, reset every time
            g_cells[B:].fill_(-1)
            g_idx[B:].fill_(self.n_streams)
            g_reset[B:].fill_(True)
        graph.replay()
        return out[:n_out]
