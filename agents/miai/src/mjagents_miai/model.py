# SPDX-License-Identifier: MIT
"""PyTorch port of the Mikiri actor network forward pass (4-player ``riichi-4p-2613`` weights).

Port of Mikiri's forward pass (https://github.com/nanomena/mikiri, MIT, Copyright (c) 2026 nanomena); see
the upstream spec ``spec/format_v1.md`` sections 2-4 and ``core/runtime.cpp`` (tag v2612). The weights are under the
Miai Model License 1.0 and are never committed; they are read directly from the release ``.safetensors``.

Facts resolved from the C++ (the spec leaves them open):

* ``alpha`` is the constant ``kAlpha = 0.003`` (``core/runtime.hpp``). It is NOT bot conditioning: the bot (A/B/C/H)
  only enters through the reward-weight cells written by the projector, so the network itself takes cells only.
* Entry rotation: ``angle_j = log(alpha) * inv_freq_j`` with ``inv_freq_j = base^(-j/(D/2))``; half-split pairs
  ``(x[j], x[j + D/2])``: ``(a*c - b*s, b*c + a*s)``. Applied to every key row after ``sum(cell emb) + key emb``.
* Temporal RoPE: same half-split rotation per head (pairs ``(i, i + d/2)``) on q and k at the *absolute* frame
  position since the last reset (not clamped by the window); v is not rotated. Per-head RMSNorm (with gain) happens
  before RoPE. Fresh k AND v are rounded to bf16 (RNE) when the weights are bf16; q stays fp32.
* qkv layout: ``[q (H_q*d) | k (H_kv*d) | v (H_kv*d)]``, heads contiguous. GQA: q head ``h`` uses kv head
  ``h // (H_q/H_kv)``. Spatial qkv: ``[q | k | v]``, each ``H_s*d_s``.
* Ring stream index for key ``k``, kv head ``m`` is ``k * H_kv + m``. A query at position ``p`` attends to the
  last ``min(p, W-1)`` stored steps plus itself (``W = window = 128``, ring capacity ``W-1``), softmax over fp32 scores.
* Readout: rows ``[0, tile_keys)`` -> tile weight ``[20, D]`` gives 34*20 tile-major logits; row ``keys-1`` -> global
  weight gives the last 4 actions (PASS, KYUUSHU, DUMMY, NOOP).

The outcome decoder is not needed to play and off by default. ``outcome=True`` loads its value and temperature heads
(:class:`OutcomeDecoder`); the ending and danger heads are not implemented.

API for batched streaming: :class:`MikiriCache` holds the per-stream ring; ``MikiriNet.step`` advances a batch of
*different* streams by one frame each.
"""
from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Optional

import torch
import torch.nn.functional as F

PACKAGE_DIR = Path(__file__).resolve().parents[2]   # agents/miai
DEFAULT_WEIGHTS = Path(os.environ.get("MIAI_WEIGHTS", PACKAGE_DIR / "weights" / "riichi-4p-2613.safetensors"))
ALPHA = 0.003
MASKED_LOGIT = -1.0e30
_DT = {"BF16": torch.bfloat16, "F32": torch.float32}


def _read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        buf = f.read()
    meta = json.loads(header.pop("__metadata__")["mikiri"])
    tensors = {}
    for name, e in header.items():
        b, en = e["data_offsets"]
        t = torch.frombuffer(bytearray(buf[b:en]), dtype=_DT[e["dtype"]]).reshape(e["shape"])
        tensors[name] = t
    return meta, tensors


def read_meta(path) -> dict:
    """The ``mikiri`` metadata of a weights file (release, game, network shape), without its tensors."""
    with open(path, "rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    return json.loads(header["__metadata__"]["mikiri"])


def _inv_freq(dim: int, base: float) -> torch.Tensor:
    half = dim // 2
    return torch.tensor([1.0 / (base ** (i / half)) for i in range(half)], dtype=torch.float32)


def _rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _rotate(x, cos, sin):
    """Half-split rotation over the last dim; cos/sin broadcast against x[..., :half]."""
    h = x.shape[-1] // 2
    a, b = x[..., :h], x[..., h:]
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class MikiriCache:
    """Per-stream temporal K/V ring: ``kv[L]`` is ``[2, n_streams, keys*kv_heads, W-1, d]`` plus ``pos[n_streams]``."""

    def __init__(self, net: "MikiriNet", n_streams: int, device=None):
        a = net.spec
        device = device or net.device
        self.n_streams = n_streams
        self.cap = a["window"] - 1
        dt = torch.bfloat16 if net.ring_bf16 else torch.float32
        self.kv = [torch.zeros(2, n_streams, a["keys"] * a["temporal_kv_heads"], self.cap, a["temporal_head_dim"],
                               dtype=dt, device=device) for _ in range(a["layers"])]
        self.pos = torch.zeros(n_streams, dtype=torch.long, device=device)

    def reset(self, stream_idx):
        self.pos[torch.as_tensor(stream_idx, device=self.pos.device)] = 0


class Outcome(NamedTuple):
    """What the decoder says about each frame, fp32, in units of the reward the bot plays for."""
    value: torch.Tensor          # [B] the viewer's expected final reward: the mean of ``value_probs``
    temperature: torch.Tensor    # [B] reward per nat, for gaps between log-probabilities
    value_probs: torch.Tensor    # [B, value_bins] over ``OutcomeDecoder.bins``


class OutcomeDecoder:
    """Value and temperature of the outcome decoder (spec sections 2-4, ``MikiriRunner::run_outcome_decoder``).

    A narrow transformer over the same cells whose block ``i`` has no k / v of its own: it attends to the actor's temporal
    history (this frame's bf16-rounded k / v included) and then to its post-spatial k / v, both of layer ``i``. Its keys
    never see each other and both heads read the last one, the register, so only that key is computed. fp32 throughout.
    """

    def __init__(self, actor: dict, spec: dict, tensors: dict, device):
        if spec["ffn_kind"] != "relu2" or not spec["qk_norm"]:
            raise ValueError(f"unsupported outcome decoder: ffn_kind={spec['ffn_kind']!r}, qk_norm={spec['qk_norm']}")
        self.a, self.unit = actor, spec["temperature_unit"]
        self.w = {k: v.to(device=device, dtype=torch.float32) for k, v in tensors.items()
                  if k.startswith(("outcome.embed.", "outcome.blocks.", "outcome.output_norm", "outcome.value.",
                                   "outcome.temperature."))}
        self.bins = torch.linspace(*spec["value_support"], spec["value_bins"], device=device)
        ang = torch.tensor(ALPHA, dtype=torch.float32).log() * _inv_freq(spec["width"], actor["rope_base"])
        self.entry_cos, self.entry_sin = torch.cos(ang).to(device), torch.sin(ang).to(device)
        self.t_inv = _inv_freq(actor["temporal_head_dim"], actor["rope_base"]).to(device)

    def _lin(self, x, name):
        return x @ self.w[name].t()

    def _query(self, x, p, d):
        eps = self.a["rms_eps"]
        q = self._lin(_rms(x, eps), p + ".query.weight").view(len(x), -1, d)
        return _rms(q, eps) * self.w[p + ".q_norm"]

    def __call__(self, cells, pos, valid, temporal, spatial) -> Outcome:
        """``cells`` [B, keys, slots] at frame positions ``pos`` [B]. Per layer: ``temporal``, the register's (k, v)
        [B, kv_heads, steps, d], of which ``valid`` [B, steps] count, and ``spatial``, all keys' (k, v) [B, heads, keys, d]."""
        a, w, eps = self.a, self.w, self.a["rms_eps"]
        ids, B = cells[:, -1], len(cells)
        x = (w["outcome.embed.cell"][ids.clamp(min=0)] * (ids >= 0).unsqueeze(-1)).sum(1) + w["outcome.embed.key"][-1]
        x = _rotate(x, self.entry_cos, self.entry_sin)
        ang = pos.float()[:, None, None] * self.t_inv
        cos, sin, valid = torch.cos(ang), torch.sin(ang), valid[:, None, None, :]
        for i, ((tk, tv), (sk, sv)) in enumerate(zip(temporal, spatial)):
            p = f"outcome.blocks.{i}"
            q = _rotate(self._query(x, p + ".temporal", a["temporal_head_dim"]), cos, sin)
            q = q.view(B, a["temporal_kv_heads"], -1, q.shape[-1])         # q head h uses kv head h // (H_q/H_kv)
            o = F.scaled_dot_product_attention(q, tk.float(), tv.float(), attn_mask=valid)
            x = x + self._lin(o.reshape(B, -1), p + ".temporal.output.weight")
            q = self._query(x, p + ".spatial", a["spatial_head_dim"]).unsqueeze(2)
            o = F.scaled_dot_product_attention(q, sk.float(), sv.float())
            x = x + self._lin(o.reshape(B, -1), p + ".spatial.output.weight")
            h = torch.relu(self._lin(_rms(x, eps), p + ".ffn.up.weight"))
            x = x + self._lin(h * h, p + ".ffn.down.weight")
        y = _rms(x, eps) * w["outcome.output_norm"]
        probs = torch.softmax(self._lin(y, "outcome.value.weight") + w["outcome.value.bias"], dim=-1)
        raw = self._lin(y, "outcome.temperature.weight") + w["outcome.temperature.bias"]
        return Outcome(probs @ self.bins, self.unit * torch.exp(raw[:, 0]), probs)


class MikiriNet(torch.nn.Module):
    def __init__(self, spec: dict, tensors: dict, device="cpu", dtype=torch.float32, matrix_dtype="bf16",
                 outcome: Optional[dict] = None):
        super().__init__()
        self.spec = spec
        self.device_ = torch.device(device)
        self.ring_bf16 = matrix_dtype == "bf16"
        self.dtype = dtype
        if dtype != torch.float32:
            raise ValueError("only float32 compute is supported (matches the oracle's FP32 accumulation)")
        self.w = {k: v.to(device=self.device_, dtype=torch.float32) for k, v in tensors.items()
                  if k.startswith("actor.")}
        D = spec["width"]
        self.entry_inv = _inv_freq(D, spec["rope_base"]).to(self.device_)
        self.t_inv = _inv_freq(spec["temporal_head_dim"], spec["rope_base"]).to(self.device_)
        la = torch.tensor(math.log(torch.tensor(ALPHA, dtype=torch.float32).item()), dtype=torch.float32)
        ang = la * self.entry_inv.cpu()
        self.entry_cos = torch.cos(ang).to(self.device_)
        self.entry_sin = torch.sin(ang).to(self.device_)
        self.outcome = None if outcome is None else OutcomeDecoder(spec, outcome, tensors, self.device_)

    @property
    def device(self):
        return self.device_

    @classmethod
    def from_safetensors(cls, path=None, device="cpu", dtype=torch.float32, outcome: bool = False) -> "MikiriNet":
        """``outcome=True`` also loads the value and temperature heads; ``step`` then returns their :class:`Outcome` too."""
        path = DEFAULT_WEIGHTS if path is None else path
        meta, tensors = _read_safetensors(path)
        if meta["game"] != "riichi_4p":
            raise ValueError("only riichi_4p is supported")
        if outcome and not meta.get("outcome"):
            raise ValueError(f"outcome=True: {path} has no outcome decoder (values and temperature)")
        return cls(meta["actor"], tensors, device, dtype, meta["matrix_dtype"], meta["outcome"] if outcome else None)

    def new_cache(self, n_streams: int) -> MikiriCache:
        return MikiriCache(self, n_streams)

    # -- sublayers --------------------------------------------------------------------------------------------------
    def _lin(self, x, name):
        return x @ self.w[name].t()

    def _spatial(self, x, p, tap=None):
        a = self.spec
        B, K, D = x.shape
        H, d = a["spatial_heads"], a["spatial_head_dim"]
        qkv = self._lin(_rms(x, a["rms_eps"]), p + ".qkv.weight")
        q, k, v = qkv.split(H * d, dim=-1)
        q = (_rms(q.reshape(B, K, H, d), a["rms_eps"]) * self.w[p + ".q_norm"]).transpose(1, 2)
        k = (_rms(k.reshape(B, K, H, d), a["rms_eps"]) * self.w[p + ".k_norm"]).transpose(1, 2)
        v = v.reshape(B, K, H, d).transpose(1, 2)
        if tap is not None:
            tap.append((k, v))
        o = F.scaled_dot_product_attention(q, k, v)  # scale 1/sqrt(d)
        return x + self._lin(o.transpose(1, 2).reshape(B, K, H * d), p + ".output.weight")

    def _ffn(self, x, p):
        h = torch.relu(self._lin(_rms(x, self.spec["rms_eps"]), p + ".up.weight"))
        return x + self._lin(h * h, p + ".down.weight")

    def _temporal(self, x, p, kv_layer, idx, pos, cap, cos, sin, valid, tap=None):
        a = self.spec
        B, K, D = x.shape
        Hq, Hk, d = a["temporal_heads"], a["temporal_kv_heads"], a["temporal_head_dim"]
        qkv = self._lin(_rms(x, a["rms_eps"]), p + ".qkv.weight")
        q, k, v = qkv.split([Hq * d, Hk * d, Hk * d], dim=-1)
        q = (_rms(q.reshape(B, K, Hq, d), a["rms_eps"]) * self.w[p + ".q_norm"])
        k = (_rms(k.reshape(B, K, Hk, d), a["rms_eps"]) * self.w[p + ".k_norm"])
        v = v.reshape(B, K, Hk, d)
        c, s = cos[:, None, None, :], sin[:, None, None, :]
        q, k = _rotate(q, c, s), _rotate(k, c, s)
        if self.ring_bf16:
            k = k.bfloat16().float()
            v = v.bfloat16().float()
        # history [B, K, Hk, cap, d] + the fresh step
        hk = kv_layer[0][idx].reshape(B, K, Hk, cap, d).to(q.dtype)
        hv = kv_layer[1][idx].reshape(B, K, Hk, cap, d).to(q.dtype)
        kk = torch.cat((hk, k.unsqueeze(3)), dim=3)
        vv = torch.cat((hv, v.unsqueeze(3)), dim=3)
        if tap is not None:
            tap.append((kk[:, -1].clone(), vv[:, -1].clone()))      # (a view would keep all keys' history)
        G = Hq // Hk
        qg = q.reshape(B, K, Hk, G, d)
        sc = torch.einsum("bkmgd,bkmcd->bkmgc", qg, kk) * (1.0 / math.sqrt(d))
        sc = sc.masked_fill(~valid[:, None, None, None, :], float("-inf"))
        o = torch.einsum("bkmgc,bkmcd->bkmgd", torch.softmax(sc, dim=-1), vv).reshape(B, K, Hq * d)
        # commit fresh k/v at slot pos % cap
        slot = pos % cap
        kv_layer[0][idx, :, slot] = k.reshape(B, K * Hk, d).to(kv_layer[0].dtype)
        kv_layer[1][idx, :, slot] = v.reshape(B, K * Hk, d).to(kv_layer[1].dtype)
        return x + self._lin(o, p + ".output.weight")

    # -- forward ----------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def step(self, cells, cache: MikiriCache, stream_idx, reset=None, mask=None, return_raw=False):
        """Advance ``B`` distinct streams by one frame each.

        cells ``[B, keys, slots]`` int (``-1`` = absent), stream_idx ``[B]`` distinct rows of ``cache``,
        reset ``[B]`` bool: reset that stream's ring *before* this frame, mask ``[B, actions]`` bool/uint8 legal mask.
        Returns masked logits ``[B, actions]`` (illegal = -1e30), or ``(masked, raw)`` with ``return_raw``; a net loaded
        with ``outcome=True`` appends the frames' :class:`Outcome`.
        """
        a = self.spec
        dev = self.device_
        cells = torch.as_tensor(cells, device=dev).long()
        idx = torch.as_tensor(stream_idx, device=dev).long()
        B, K, S = cells.shape
        if idx.numel() != B or idx.unique().numel() != B:
            raise ValueError("stream_idx must hold one distinct stream per row (one frame per stream per step)")
        if reset is not None:
            r = torch.as_tensor(reset, device=dev).bool()
            cache.pos[idx[r]] = 0
        pos = cache.pos[idx]
        cap = cache.cap
        # embedding: sum of cell embeddings over present slots (+ key embedding)
        tab = self.w["actor.embed.cell"]
        present = cells >= 0
        emb = tab[cells.clamp(min=0)] * present.unsqueeze(-1)
        x = emb.sum(2) + self.w["actor.embed.key"][None]
        x = _rotate(x, self.entry_cos, self.entry_sin)
        # temporal rope tables per stream
        ang = pos.float()[:, None] * self.t_inv[None]
        cos, sin = torch.cos(ang), torch.sin(ang)
        valid = torch.cat((torch.arange(cap, device=dev)[None] < torch.clamp(pos, max=cap)[:, None],
                           torch.ones(B, 1, dtype=torch.bool, device=dev)), dim=1)
        # what the outcome decoder attends to: every layer's temporal and post-spatial k / v
        temporal, spatial = (None, None) if self.outcome is None else ([], [])
        for i in range(a["layers"]):
            p = f"actor.blocks.{i}"
            x = self._spatial(x, p + ".pre_spatial")
            x = self._ffn(x, p + ".pre_ffn")
            x = self._temporal(x, p + ".temporal", [cache.kv[i][0], cache.kv[i][1]], idx, pos, cap, cos, sin, valid, temporal)
            x = self._ffn(x, p + ".mid_ffn")
            x = self._spatial(x, p + ".post_spatial", spatial)
            x = self._ffn(x, p + ".post_ffn")
        cache.pos[idx] = pos + 1
        y = _rms(x, a["rms_eps"]) * self.w["actor.output_norm"]
        tk, tf = a["tile_keys"], a["tile_families"]
        tile = (y[:, :tk] @ self.w["actor.readout.tile.weight"].t() + self.w["actor.readout.tile.bias"]).reshape(B, tk * tf)
        glob = y[:, K - 1] @ self.w["actor.readout.global.weight"].t() + self.w["actor.readout.global.bias"]
        raw = torch.cat((tile, glob), dim=1)
        extra = () if self.outcome is None else (self.outcome(cells, pos, valid, temporal, spatial),)
        if mask is None:
            return (raw, *extra) if extra else raw
        m = torch.as_tensor(mask, device=dev).bool()
        out = torch.where(m, raw, torch.full_like(raw, MASKED_LOGIT))
        res = (out, raw, *extra) if return_raw else (out, *extra)
        return res if len(res) > 1 else out
