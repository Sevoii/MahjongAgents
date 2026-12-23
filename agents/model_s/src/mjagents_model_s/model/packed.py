# SPDX-License-Identifier: MIT
"""The packed forward of a dense round-format model (``MahjongModel.decide_packed`` over a static plan) with its small
operations folded away. Plain PyTorch with static shapes, so it can be captured as a CUDA graph or compiled.

Same function as the module it is built from, up to rounding:

* **Residual stream in the matrix dtype, divided by ``SCALE``.** Everything that reads the stream normalises it first, so a
  constant factor cancels; it keeps the large values some channels grow to (~2e4) well inside fp16's range (65504).
  No casts, and a layer's output projection adds into the stream (``addmm``) with fp32 accumulation.
* **Norm gains folded into the matrices** that read the normalised values.
* **Rotary embedding as one batched product** with a ``[hd, hd]`` rotation per token, built once per forward.
* **Queries and attention outputs reordered with one gather each**, by indices built once per forward.
* **Embedding:** the token's 22 table lookups are one ``embedding_bag`` over one table; the MLPs of the dense fields and
  the flags are two matrix products.
* **Policy heads:** one shared first product instead of one per head.
"""
import torch
import torch.nn.functional as F
from torch import nn

from riichienv_ext import CAT_SIZE

from .embed import CATEGORICAL, N_TILES
from .heads import ROUND_HEADS

FIELDS = ("kind", "actor", "target", "sub", "round_idx", "turn", "tile", "tile2")


class PackedNet(nn.Module):
    SCALE = 16.0

    @staticmethod
    def supports(cfg):
        return cfg.format == "round" and not cfg.moe and not cfg.omniscient

    def __init__(self, model, dtype=torch.float16):
        super().__init__()
        cfg = model.cfg
        if not self.supports(cfg):
            raise ValueError("PackedNet needs a dense round-format model without omniscient inputs")
        self.cfg, self.dtype = cfg, dtype
        self.h, self.kv, self.hd = cfg.n_heads, cfg.n_kv_heads, cfg.d_model // cfg.n_heads
        self.mask_round_heads = model.mask_round_heads
        bb = model.backbone
        blocks = [*bb.prelude, *bb.core, *bb.coda]
        self.n_blocks = len(blocks)
        p, c = cfg.n_prelude, cfg.n_core
        self.order = [*range(p), *(p + j for _ in range(cfg.n_loops) for j in range(c)), *range(p + c, len(blocks))]
        self._lookup(model.embed)
        for k, v in self._weights(model).items():
            self.register_buffer(k, v.contiguous(), persistent=False)
        inv = 1.0 / cfg.rope_base ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd)
        self.register_buffer("inv_freq", inv.to(self.table.device), persistent=False)

    @torch.no_grad()
    def refresh(self, model):
        """Take over the current weights of ``model`` in place (graphs keep their addresses)."""
        for k, v in self._weights(model).items():
            getattr(self, k).copy_(v)

    def _lookup(self, e):
        """Which table row each byte of a token selects: ``rows[256 * place + byte]``, where ``place`` [kind, 22] says what the
        slot holds for tokens of that kind (the meaning of the `cat` slots depends on it). Row 0 of the table is zero."""
        dev = e.meld_slot.device
        rows, first = [], 1

        def add(n, sentinel):
            nonlocal first
            r = torch.zeros(256, dtype=torch.long)
            r[:n] = first + torch.arange(n)
            if sentinel:
                r[n:] = first + n
            rows.append(r)

        for k, n in CATEGORICAL.items():
            add(n, True)
            first += n + 1
        for _ in range(2):          # tile, tile2: the same rows
            add(N_TILES, True)
        first += N_TILES + 1
        for _ in range(4):          # meld slots; no tile: nothing
            add(N_TILES, False)
            first += N_TILES
        base, size = e.cat_base.tolist(), e.cat_size.tolist()
        for g in range(len(base)):
            for s in range(CAT_SIZE):
                r = torch.zeros(256, dtype=torch.long)
                r[:size[g][s]] = first + base[g][s] + torch.arange(size[g][s])
                rows.append(r)
        place = torch.cat([torch.arange(12).expand(256, 12),
                           12 + e.cat_group.cpu()[:, None] * CAT_SIZE + torch.arange(CAT_SIZE)], 1)
        self.register_buffer("rows", torch.cat(rows).to(dev), persistent=False)
        self.register_buffer("place", 256 * place.to(dev), persistent=False)
        self.register_buffer("bits", torch.arange(16, device=dev), persistent=False)

    @torch.no_grad()
    def _weights(self, model):
        e, bb, hd, dt = model.embed, model.backbone, model.heads, self.dtype
        d, dev, w = self.cfg.d_model, e.meld_slot.device, {}
        tile = e.tile.weight.float()
        w["table"] = torch.cat([tile.new_zeros(1, d), *(e.cat[k].weight.float() for k in CATEGORICAL), tile,
                                *(tile[:N_TILES] + e.meld_slot[s].float() for s in range(4)), e.cat_table.weight.float()])
        mlps = (e.numeric, e.hand, e.reveal)
        sizes = [m[0].in_features for m in mlps]
        up, bias, a = torch.zeros(sum(sizes) + 16, 4 * d, device=dev), torch.zeros(4 * d, device=dev), 0
        for i, (m, n) in enumerate(zip(mlps, sizes)):
            up[a:a + n, i * d:(i + 1) * d] = m[0].weight.t().float() * (0.25 if i else 1.0)
            bias[i * d:(i + 1) * d] = m[0].bias
            a += n
        up[a:, 3 * d:] = e.flags.weight.t()
        w["in_up"], w["in_bias"] = up.to(dt), bias.to(dt)
        w["in_down"] = torch.cat([m[2].weight.t() for m in mlps]).to(dt)
        w["in_shift"] = sum(m[2].bias.float() for m in mlps)
        w["in_gain"] = e.norm.weight.float() / self.SCALE
        for i, b in enumerate([*bb.prelude, *bb.core, *bb.coda]):
            w[f"qkv{i}"] = (b.attn.qkv.weight.float() * b.n1.weight.float()).t().to(dt)
            w[f"o{i}"] = (b.attn.o.weight.float() / self.SCALE).t().to(dt)
            w[f"up{i}"] = (b.ffn.up.weight.float() * b.n2.weight.float()).t().to(dt)
            w[f"down{i}"] = (b.ffn.down.weight.float() / self.SCALE).t().to(dt)
        w["loop"] = (bb.loop_embed.weight.float() / self.SCALE).to(dt)
        heads = [getattr(hd, k) for k in ROUND_HEADS]
        w["head_up"] = torch.cat([m[0].weight.float() * bb.norm.weight.float() for m in heads]).t().to(dt)
        w["head_bias"] = torch.cat([m[0].bias for m in heads]).to(dt)
        for k, m in zip(ROUND_HEADS, heads):
            w[f"head_{k}"], w[f"shift_{k}"] = m[2].weight.t().to(dt), m[2].bias.to(dt)
        return w

    def _norm(self, x):
        return F.rms_norm(x, (x.size(-1),), None, 1e-9)

    def _embed(self, b):
        n = b["kind"].numel()
        raw = torch.cat([*(b[k].view(n, 1) for k in FIELDS), b["meld"].view(n, 4), b["cat"].view(n, CAT_SIZE)], 1)
        x = F.embedding_bag(self.rows[self.place[raw[:, 0].long()] + raw], self.table, mode="sum")
        flags = (b["flags"].view(n, 1).long() >> self.bits) & 1
        dense = torch.cat([b[k].view(n, -1).to(self.dtype) for k in ("numeric", "hand", "reveal")] + [flags.to(self.dtype)], 1)
        up = torch.addmm(self.in_bias, dense, self.in_up)
        d = x.size(1)
        x = x + up[:, 3 * d:] + F.silu(up[:, :3 * d]) @ self.in_down + self.in_shift
        return F.rms_norm(x, (d,), self.in_gain, 1e-6).to(self.dtype)

    def _rotation(self, pos):
        """[N, hd, hd]: ``x @ R`` rotates the pairs (x[j], x[j + hd / 2]) by ``pos * inv_freq[j]``."""
        a = pos.float()[:, None] * self.inv_freq
        c, s = torch.diag_embed(a.cos()), torch.diag_embed(a.sin())
        return torch.cat([torch.cat([c, s], 2), torch.cat([-s, c], 2)], 1).to(self.dtype)

    def decide_packed(self, batch, cache, plan):
        """``MahjongModel.decide_packed`` for a static plan (one ``gather`` over the padded outputs of all groups)."""
        with torch.autocast(batch["kind"].device.type, enabled=False):
            return self.mask_round_heads(self._decide(batch, cache, plan), batch)

    def _decide(self, batch, cache, plan):
        cache.reserve(plan.n_rows, plan.length)
        H, K, hd, S = self.h, self.kv, self.hd, plan.groups[0].S
        rep, HK = H // K, H + K
        x = self._embed(batch)
        N = x.size(0)
        rot = self._rotation(plan.tok_pos)
        dev = x.device
        # query slot (row, kv head, head in the group, slot) <- (token, head); token's head <- the same layout
        head = torch.arange(H, device=dev)
        q_idx = torch.cat([g.q_idx for g in plan.groups])                                               # [Bq, S]
        take = (q_idx[:, None, None] * HK + head.view(1, K, rep, 1)).view(-1)
        row, slot = plan.gather // S, plan.gather % S
        back = ((row[:, None] * H + head) * S + slot[:, None]).view(-1)
        masks = [g.mask(self.dtype, rep) for g in plan.groups]
        first, loops, n_core = self.cfg.n_prelude, self.cfg.n_loops, self.cfg.n_core
        for layer, i in enumerate(self.order):
            at = layer - first
            if 0 <= at < loops * n_core and at % n_core == 0:
                x = x + self.loop[at // n_core]
            qkv = self._norm(x) @ getattr(self, f"qkv{i}")
            qk = torch.bmm(qkv[:, :HK * hd].view(N, HK, hd), rot)
            cache.write(layer, plan.tok_rows, plan.tok_pos, qk[:, H:], qkv[:, HK * hd:].view(N, K, hd))
            q = qk.view(N * HK, hd)[take].view(-1, K, rep * S, hd)
            ys = []
            for g, qg, m in zip(plan.groups, q.split([g.rows.numel() for g in plan.groups]), masks):
                win = cache.window(layer, g.rows, g.width)                                             # [B, width, 2, kv, hd]
                ys.append(F.scaled_dot_product_attention(qg, win[:, :, 0].transpose(1, 2), win[:, :, 1].transpose(1, 2),
                                                         attn_mask=m))
            y = (ys[0] if len(ys) == 1 else torch.cat(ys)).reshape(-1, hd)[back].view(N, H * hd)
            x = torch.addmm(x, y, getattr(self, f"o{i}"))
            g, u = (self._norm(x) @ getattr(self, f"up{i}")).chunk(2, -1)
            x = torch.addmm(x, F.silu(g) * u, getattr(self, f"down{i}"))
        up = F.silu(torch.addmm(self.head_bias, self._norm(x[plan.last]), self.head_up))
        out, a = {}, 0
        for k in ROUND_HEADS:
            w = getattr(self, f"head_{k}")
            out[k] = torch.addmm(getattr(self, f"shift_{k}"), up[:, a:a + w.size(0)], w)
            a += w.size(0)
        return out
