# SPDX-License-Identifier: GPL-3.0-or-later
"""Epsilon-Prism v760 inference forward pass in PyTorch (FLOAT32, the CPU `FrozenNetwork.scores` path).

Port of PrismNetwork.forward with Pass.inference(FLOAT32, null): TokenEmbedding -> EncoderLayer x2 (last layer queries
= the 39 fixed tokens) -> finalNorm -> CandidateLayer -> DiscardValue -> ValueGraphHead.scores. Weights are loaded only from
the safetensors file and its JSON sidecar (never pickle). See docs/pytorch-port.md for shapes and numeric notes.
"""
import hashlib
import os
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import tables as T
from .batch import Batch, Aggregation

HEAD = 16                      # PrismShape.HEAD_WIDTH
SCALE = 1.0 / 4.0              # EncoderLayer.SCALE = 1/sqrt(16)
DEFAULT_WEIGHTS = Path(os.environ.get("EPSILON_WEIGHTS",
                                      Path(__file__).resolve().parents[2] / "weights" / "epsilon-prism-v760"))



class Precision:
    """Inference precision context: None (fp32), "tf32" (fp32 with TF32 GEMMs), "fp16" / "bf16" (autocast: GEMMs and
    attention in 16 bit, softmax / norms / reductions in fp32 by autocast's rules)."""

    def __init__(self, amp=None):
        if amp in ("none", "fp32"):
            amp = None
        if amp not in (None, "tf32", "fp16", "bf16"):
            raise ValueError(f"amp must be None, 'tf32', 'fp16' or 'bf16', got {amp!r}")
        self.amp = amp

    def __enter__(self):
        self.prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = self.amp == "tf32"
        self.ac = None
        if self.amp in ("fp16", "bf16"):
            self.ac = torch.autocast("cuda", dtype=torch.float16 if self.amp == "fp16" else torch.bfloat16,
                                     cache_enabled=False)   # no weight-cast cache: CUDA graph capture
            self.ac.__enter__()
        return self

    def __exit__(self, *exc):
        if self.ac is not None:
            self.ac.__exit__(*exc)
        torch.backends.cuda.matmul.allow_tf32 = self.prev

def greedy_pick(scores, n_actions):
    """GreedyPlayer / Greedy.argmax(scores, prior=null, n): highest score, ties -> lowest index. NaN as in Java: a NaN
    never replaces the current best, so NaN scores at index > 0 are skipped, but a NaN at index 0 is kept (pick 0).

    scores: [R, cap] (padding ignored); n_actions: [R]. Returns int64 [R] index into each row's legal list.
    """
    s = scores.clone()
    cap = s.shape[1]
    valid = torch.arange(cap, device=s.device)[None, :] < torch.as_tensor(n_actions).to(s.device)[:, None]
    s = torch.where(valid & ~torch.isnan(s), s, torch.full_like(s, float("-inf")))
    top = s.max(dim=1, keepdim=True).values
    idx = torch.arange(cap, device=s.device)[None, :].expand_as(s)
    pick = torch.where((s == top) & valid, idx, torch.full_like(idx, cap)).min(dim=1).values  # lowest index among the maxima
    # Java: best starts at index 0 and only a strictly greater score replaces it, so a NaN at index 0 stays the pick
    return torch.where(torch.isnan(scores[:, 0]), torch.zeros_like(pick), pick)


def _rms_norm(x, gain, eps):
    """Context.norm: FP32 input/stat/gain, y = x * rsqrt(mean(x^2) + eps) * gain."""
    return F.rms_norm(x, (x.shape[-1],), gain, eps)


class EpsilonPrism(torch.nn.Module):
    """The v760 network (inference parameters only; reading/outcome heads are auxiliary and not loaded)."""

    def __init__(self, params, shape):
        super().__init__()
        self.shape = dict(shape)
        self.hidden, self.ffn, self.gate_width = shape["hidden"], shape["ffn"], shape["gate"]
        self.depth = shape["depth"]
        if shape.get("frontier"):
            raise NotImplementedError("frontier arm not in v760")
        self.attention = self.hidden // 2
        self.heads = self.attention // HEAD
        self.eps = 1e-5 * 256 / self.hidden
        self.check_ids = True      # range-check embedding ids / key codes (one device sync per call; set False to skip)
        self.check_ids_on_host = False  # BatchedAgent: run those checks on the CPU batch instead (check_batch_ids)
        self.row_chunk = 64        # rows per encoder chunk (bounds the [R,S,S] relation intermediates)
        self.transition_chunk = 1024   # transitions per candidate-attention chunk (bounds [T,39,2A])
        self.p = torch.nn.ParameterDict({k: torch.nn.Parameter(v, requires_grad=False) for k, v in params.items()})
        self._consts = {}          # (name, device) -> small constant tensors, uploaded once (an upload waits for the GPU)

    def _const(self, name, values, device, dtype=torch.int64):
        key = (name, str(device))
        t = self._consts.get(key)
        if t is None:
            t = self._consts[key] = torch.as_tensor(values, dtype=dtype, device=device)
        return t

    def check_batch_ids(self, b):
        """The id range checks of ``check_ids`` on a batch that is still on the CPU (no device sync). Raises ValueError."""
        for pack, name in (("ROUND", "ROUND_CATEGORY"), ("SEAT", "SEAT_CATEGORY"), ("TILE", "TILE_CATEGORY"),
                           ("EVENT", "EVENT_CATEGORY"), ("TRANSITION", "TRANSITION_CATEGORY")):
            cat = b.tensors[name]
            if cat.numel() == 0:
                continue
            voc = torch.as_tensor(T.VOCAB[pack])
            bad = cat.to(torch.int64) >= voc[None, :]
            if bool(bad.any()):
                c = int(bad.any(dim=0).nonzero()[0])
                raise ValueError(f"{pack} category column {c} has id {int(cat[:, c].max())} >= vocabulary {int(voc[c])}")
        if bool((b.tensors["TRANSITION_CODE"].to(torch.int64) >= T.CODE_COUNT).any()):
            raise ValueError(f"TRANSITION_CODE has a code >= {T.CODE_COUNT}")

    @staticmethod
    def check_view_ids(view):
        """``check_batch_ids`` on every decision of a View at once (its raw arrays, before any collate)."""
        a = view.arrays
        for pack, name in (("ROUND", "ROUND_CATEGORY"), ("SEAT", "SEAT_CATEGORY"), ("TILE", "TILE_CATEGORY"),
                           ("EVENT", "EVENT_CATEGORY"), ("TRANSITION", "TRANSITION_CATEGORY")):
            cat = a[name]
            if cat.size == 0:
                continue
            voc = np.asarray(T.VOCAB[pack])
            bad = cat >= voc[None, :]
            if bad.any():
                c = int(np.flatnonzero(bad.any(axis=0))[0])
                raise ValueError(f"{pack} category column {c} has id {int(cat[:, c].max())} >= vocabulary {int(voc[c])}")
        if a["TRANSITION_CODE"].size and int(a["TRANSITION_CODE"].max()) >= T.CODE_COUNT:
            raise ValueError(f"TRANSITION_CODE has a code >= {T.CODE_COUNT}")

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, prefix=DEFAULT_WEIGHTS, device="cpu", verify_sha=True):
        """Load `<prefix>.safetensors` + `<prefix>.json` (sidecar). Only safetensors/JSON are read, never pickle."""
        prefix = Path(prefix)
        st, js = prefix.with_suffix(".safetensors"), prefix.with_suffix(".json")
        with open(js, encoding="utf-8") as f:
            side = json.load(f)
        if side["inputSchema"] != T.INPUT_SCHEMA:
            raise ValueError("sidecar input schema != tables.json input schema")
        if verify_sha:
            h = hashlib.sha256(st.read_bytes()).hexdigest()
            if h != side["safetensors"]["sha256"]:
                raise ValueError("safetensors sha256 differs from the sidecar")
        params = {}
        with safe_open(str(st), framework="pt", device="cpu") as f:
            for t in side["tensors"]:
                if not t["inference"]:
                    continue
                a = f.get_tensor(t["name"])
                if list(a.shape) != t["shape"] or a.dtype != torch.float32:
                    raise ValueError(f"{t['name']}: shape/dtype {tuple(a.shape)} {a.dtype} != sidecar {t['shape']}")
                params[t["name"]] = a
        net = cls(params, side["shape"])
        if sum(p.numel() for p in params.values()) != side["inferenceParameterCount"]:
            raise ValueError("inference parameter element count != sidecar inferenceParameterCount")
        return net.to(device).eval()

    # ------------------------------------------------------------------ pieces
    def _pack(self, pack, category, scalars, table, idx, extra_dense=()):
        """FieldPack.pack -> embeddingFeaturePack: [N, k*d + flags + scalars] (embedding rows table[id + namespace offset])."""
        cfg = T.PACKS[pack]
        dev = category.device
        emb_cols = self._const(pack + ".embedded", cfg["embedded"], dev)
        offs = self._const(pack + ".offsets", cfg["offsets"], dev)
        flag_cols = self._const(pack + ".flags", cfg["flags"], dev)
        cat = category.to(torch.int64)
        if self.check_ids:                                            # ids of column c must be < vocabulary[c] (own namespace)
            voc = self._const(pack + ".vocab", T.VOCAB[pack], dev)
            bad = cat >= voc[None, :]
            if bool(bad.any()):
                c = int(bad.any(dim=0).nonzero()[0])
                raise ValueError(f"{pack} category column {c} has id {int(cat[:, c].max())} >= vocabulary {int(voc[c])}")
        ids = cat[:, emb_cols] + offs[None, :]                       # [N, k]
        emb = table[ids].reshape(cat.shape[0], -1)                   # [N, k*d]
        dense = [cat[:, flag_cols].to(table.dtype)] + list(scalars)
        return torch.cat([emb] + dense, dim=1)

    def _embed(self, b, kind, suffix, category, scalar):
        p = self.p
        table, w = p[f"01stateEmbedding_table{suffix}"], p[f"01stateEmbedding_project{suffix}"]
        bias = p[f"01stateEmbedding_project{suffix}Bias"]
        packed = self._pack(kind, b.tensors[category], [b.tensors[scalar]] if scalar else [], table, b.index)
        return F.linear(packed, w, bias)

    def embed_tokens(self, b):
        """TokenEmbedding for all types, scattered into [R, S, H] (padding positions are 0)."""
        R, S, H = b.rows, b.tokens, self.hidden
        parts = [
            self._embed(b, "ROUND", "G", "ROUND_CATEGORY", "ROUND_SCALAR").reshape(R, 1, H),
            self._embed(b, "SEAT", "P", "SEAT_CATEGORY", "SEAT_SCALAR").reshape(R, 4, H),
            self._embed(b, "TILE", "T", "TILE_CATEGORY", None).reshape(R, 34, H)]
        if b.max_events > 0:
            ev = self._embed(b, "EVENT", "E", "EVENT_CATEGORY", "EVENT_SCALAR")
            full = torch.zeros(R * b.max_events, H, dtype=ev.dtype, device=ev.device)
            full[b.index["event_slots"]] = ev                                   # NDArrays.scatterRows
            parts.append(full.reshape(R, b.max_events, H))
        return torch.cat(parts, dim=1)

    # --- RelationClass.codes: the 7 four-bit segment codes of every (query i, key j) pair, [R, 7, S, S] int64 ---
    def relation_attributes(self, b):
        """RELATION attributes scattered to [R, S, 9] (NDArrays.scatterRows by tokenSlots; padding attributes = 0)."""
        R, S = b.rows, b.tokens
        rel = b.tensors["RELATION"].to(torch.int32)
        attrs = torch.zeros(R * S, rel.shape[1], dtype=torch.int32, device=rel.device)
        attrs[b.index["token_slots"]] = rel
        return attrs.reshape(R, S, -1)

    def relation_codes(self, b, attrs):
        """Codes for the rows in `attrs` ([r, S, 9] slice of relation_attributes)."""
        R, S = attrs.shape[0], b.tokens
        types = b.index["token_types"]
        col = lambda name, rep=0: attrs[:, :, T.REL[name] + rep]
        q = lambda c: c[:, :, None]                                              # query side [R, S, 1]
        k = lambda c: c[:, None, :]                                              # key side   [R, 1, S]
        tq, tk = types.view(1, S, 1), types.view(1, 1, S)
        EV, SE, TI = T.TOKEN_TYPES.index("EVENT"), T.TOKEN_TYPES.index("SEAT"), T.TOKEN_TYPES.index("TILE")
        i32 = lambda c: c.to(torch.int32)      # integer codes: int32 is exact here and half the traffic of int64
        select = lambda cond, v: v * i32(cond)
        tile, owner, event = col("TILE"), col("OWNER"), col("EVENT")
        riichi, last_discard, link = col("OWNER_RIICHI_EVENT"), col("OWNER_LAST_DISCARD_EVENT"), col("LINK")
        now = attrs[:, 0, T.REL["EVENT"]].reshape(R, 1, 1)

        type_pair = (tq * 4 + tk).expand(R, S, S)
        # 1, 2: tile relations
        tileQ, tileK = q(tile), k(tile)
        both = (tileQ > 0) & (tileK > 0)
        rel_idx = (tileQ - 1).clamp(min=0) * 34 + (tileK - 1).clamp(min=0)
        relation = b.index["tile_relations"][rel_idx.reshape(-1)].reshape(R, S, S).to(torch.int32)
        first_half = relation < T.ENTRIES - 1
        tile_first = select(both & first_half, relation + 1)
        tile_second = select(both & ~first_half, relation - (T.ENTRIES - 1 - 1))
        # 3: seats
        ownerQ, ownerK = q(owner), k(owner)
        hasQ, hasK = ownerQ > 0, ownerK > 0
        seat = (select(hasQ & hasK, torch.remainder(ownerK - ownerQ + 4, 4) + 1)
                + select(hasK & ~hasQ, ownerK + 4) + select(hasQ & ~hasK, ownerQ + 8))
        # 4: riichi
        eventQ, eventK, riichiK, discardQ = q(event), k(event), k(riichi), q(last_discard)
        key_event, query_event = (tk == EV), (tq == EV)

        def phase(number, r_):
            return i32(r_ > 0) * (i32(number >= r_) + i32(number > r_) + 1)

        after_discard = (discardQ > 0) & (eventK > discardQ)
        riichi_code = (select(key_event, phase(eventK, riichiK) + 1 + i32(after_discard) * 4)
                       + select(query_event & (tk == SE), phase(eventQ, riichiK) + 9))
        # 5: time
        both_events = query_event & key_event
        delta = eventK - eventQ
        mag = delta.abs()
        step = i32(mag >= 1) + i32(mag >= 2) + i32(mag >= 4) + i32(mag >= 8)
        age = now - eventK
        age_step = i32(age >= 5) + i32(age >= 9) + i32(age >= 17) + 10
        time = select(both_events, torch.sign(delta) * step + 5) + select(~query_event & key_event, age_step)
        # 6: links and safety
        linkQ, linkK = q(link), k(link)
        forward = (linkQ > 0) & (linkQ == eventK)
        backward = (linkK > 0) & (linkK == eventQ) & ~forward
        link_code = i32(both_events & forward) + i32(both_events & backward) * 2

        def opponent_safety(seat_owner, tile_is_key):
            res = 0
            for o in range(T.SAFETY_REPEATS):
                s = col("SAFETY", o)
                side = k(s) if tile_is_key else q(s)
                res = res + select(seat_owner == 1 + 1 + o, side)           # SELF = 1
            return res

        seat_to_tile = (tq == SE) & (tk == TI) & (ownerQ > 1)
        tile_to_seat = (tq == TI) & (tk == SE) & (ownerK > 1)
        safety_code = (link_code + select(seat_to_tile, opponent_safety(ownerQ, True) + 3)
                       + select(tile_to_seat, opponent_safety(ownerK, False) + 7))
        segs = [type_pair, tile_first, tile_second, seat, riichi_code, time, safety_code]
        codes = torch.stack([s.expand(R, S, S).to(torch.int32) for s in segs], dim=1)   # [R, 7, S, S] int32
        return codes

    def encoder_layer(self, layer, x, present, codes, queries):
        """EncoderLayer.forward. x [R,S,H]; returns the first `queries` tokens updated [R,queries,H]."""
        p, A, nh = self.p, self.attention, self.heads
        n = f"{layer + 2:02d}encoder{layer}_"
        norm = _rms_norm(x, p[n + "attentionNorm"], self.eps)
        qkv_w, qkv_b = p[n + "qkv"], p[n + "qkvBias"]
        kv = F.linear(norm, qkv_w[A:3 * A], qkv_b[A:3 * A])                         # [R,S,2A]
        qry = F.linear(norm[:, :queries], qkv_w[0:A], qkv_b[0:A])                   # [R,Q,A]
        R, S = x.shape[0], x.shape[1]
        Q = queries
        qh = qry.reshape(R, Q, nh, HEAD).permute(0, 2, 1, 3)                        # [R,h,Q,16]
        kh = kv[..., :A].reshape(R, S, nh, HEAD).permute(0, 2, 1, 3)
        vh = kv[..., A:].reshape(R, S, nh, HEAD).permute(0, 2, 1, 3)
        logits = torch.matmul(qh, kh.transpose(-1, -2)) * SCALE                     # [R,h,Q,S]
        rho = p[n + "relation"]                                                     # [112, heads]
        # sum over the 7 segments of rho[s * ENTRIES + code_s], as one embedding_bag (no [R,Q,S,h] per segment)
        seg = self._const("segment_offsets", [s * T.ENTRIES for s in range(T.SEGMENTS)], codes.device, codes.dtype)
        bag = (codes[:, :, :Q] + seg[None, :, None, None]).permute(0, 2, 3, 1).reshape(-1, T.SEGMENTS)
        bias = F.embedding_bag(bag, rho, mode="sum").reshape(R, Q, S, -1)          # [R,Q,S,h]
        logits = logits + bias.permute(0, 3, 1, 2)
        logits = logits.masked_fill(~present[:, None, None, :], float("-inf"))
        pr = torch.softmax(logits, dim=-1)
        attended = torch.matmul(pr, vh).permute(0, 2, 1, 3).reshape(R, Q, A)
        proj = F.linear(attended, p[n + "output"], p[n + "outputBias"])
        residual = x[:, :Q] + proj
        h = F.silu(F.linear(_rms_norm(residual, p[n + "ffnNorm"], self.eps), p[n + "up"], p[n + "upBias"]))
        return residual + F.linear(h, p[n + "down"], p[n + "downBias"])

    def backbone(self, b):
        tokens0 = self.embed_tokens(b)
        attrs = self.relation_attributes(b)
        present = b.index["token_mask"] > 0
        outs = [[] for _ in range(self.depth)]
        for r0 in range(0, b.rows, self.row_chunk):      # rows are independent in the encoder: chunk to bound memory
            r1 = min(r0 + self.row_chunk, b.rows)
            codes = self.relation_codes(b, attrs[r0:r1])
            tokens = tokens0[r0:r1]
            for layer in range(self.depth):
                q = T.FIXED_TOKENS if layer == self.depth - 1 else b.tokens
                tokens = self.encoder_layer(layer, tokens, present[r0:r1], codes, q)
                outs[layer].append(tokens)
        layer_outputs = [torch.cat(o, 0) for o in outs]
        states = _rms_norm(layer_outputs[-1], self.p[f"{self.depth + 2:02d}finalNorm_gain"], self.eps)
        return states, layer_outputs

    def backbone_static(self, st):
        """``backbone`` on fixed shapes (graphs.BackboneGraphs): `st` has rows R, tokens S = 39 + max_events, the
        category / scalar tensors with events padded per row ([R * max_events, w]), ``attrs`` [R, S, 9] and ``present``
        [R, S]. Returns (states [R, 39, H], layer0 [R, S, H]); no host synchronization."""
        R, H, E = st.rows, self.hidden, st.max_events
        tokens0 = torch.cat([
            self._embed(st, "ROUND", "G", "ROUND_CATEGORY", "ROUND_SCALAR").reshape(R, 1, H),
            self._embed(st, "SEAT", "P", "SEAT_CATEGORY", "SEAT_SCALAR").reshape(R, 4, H),
            self._embed(st, "TILE", "T", "TILE_CATEGORY", None).reshape(R, 34, H),
            self._embed(st, "EVENT", "E", "EVENT_CATEGORY", "EVENT_SCALAR").reshape(R, E, H)], dim=1)
        attrs = st.tensors["attrs"].to(torch.int32)
        present = st.tensors["present"]
        outs = [[] for _ in range(self.depth)]
        for r0 in range(0, R, self.row_chunk):
            r1 = min(r0 + self.row_chunk, R)
            codes = self.relation_codes(st, attrs[r0:r1])
            tokens = tokens0[r0:r1]
            for layer in range(self.depth):
                q = T.FIXED_TOKENS if layer == self.depth - 1 else st.tokens
                tokens = self.encoder_layer(layer, tokens, present[r0:r1], codes, q)
                outs[layer].append(tokens)
        layer_outputs = [torch.cat(o, 0) for o in outs]
        states = _rms_norm(layer_outputs[-1], self.p[f"{self.depth + 2:02d}finalNorm_gain"], self.eps)
        return states, layer_outputs[0]

    def candidate_layer(self, b, states):
        """CandidateLayer.forward: z [T,H] per transition."""
        p, A, nh = self.p, self.attention, self.heads
        n = "05candidate_"
        category = b.tensors["TRANSITION_CATEGORY"]
        packed = self._pack("TRANSITION", category,
                            [b.tensors["TRANSITION_SCALAR"], b.tensors["DISCARD_EXACT"]], p[n + "table"], b.index)
        # tileStates: y_T[tau(t)], tau = discard after a call, else the main tile (0 = none)
        cat = category.to(torch.int64)
        call_discard, main_tile = cat[:, T.CALL_DISCARD_COL], cat[:, T.MAIN_TILE_COL]
        tile = torch.where(call_discard > 0, call_discard, main_tile)
        rows = b.index["transition_rows"]
        position = rows * T.FIXED_TOKENS + (T.TYPE_FIRST["TILE"] - 1) + tile.clamp(min=1)
        flat = states.reshape(-1, states.shape[-1])
        tile_states = flat[position] * (tile > 0).to(flat.dtype)[:, None]
        start = F.linear(packed, p[n + "project"], p[n + "projectBias"]) + F.linear(tile_states, p[n + "tileEntry"])

        queries = F.linear(_rms_norm(start, p[n + "queryNorm"], self.eps), p[n + "query"], p[n + "queryBias"])
        queries = queries.reshape(-1, nh, HEAD)                                   # [T,h,16]
        memory = F.linear(states, p[n + "keyValue"], p[n + "keyValueBias"])       # [R,39,2A]
        codes_tab = torch.cat([p[n + "codeKey"], p[n + "codeValue"]], dim=1)      # [109, 2A]
        code_idx = b.tensors["TRANSITION_CODE"].to(torch.int64)                   # [T,39]
        if self.check_ids and bool((code_idx >= T.CODE_COUNT).any()):
            raise ValueError(f"TRANSITION_CODE has a code >= {T.CODE_COUNT}")
        chunks = []
        for t0 in range(0, queries.shape[0], self.transition_chunk):      # bounds the [t,39,2A] intermediates
            t1 = t0 + self.transition_chunk
            mem = memory[rows[t0:t1]]                                         # [t,39,2A]
            ek_ev = codes_tab[code_idx[t0:t1]]                                # [t,39,2A]
            key = (mem[..., :A] + ek_ev[..., :A]).reshape(-1, T.FIXED_TOKENS, nh, HEAD)
            val = (mem[..., A:] + ek_ev[..., A:]).reshape(-1, T.FIXED_TOKENS, nh, HEAD)
            logits = torch.einsum("thd,tjhd->thj", queries[t0:t1], key) * SCALE
            pr = torch.softmax(logits, dim=-1)
            chunks.append(torch.einsum("thj,tjhd->thd", pr, val).reshape(-1, A))
        attended = torch.cat(chunks, 0)
        residual = start + F.linear(attended, p[n + "output"], p[n + "outputBias"])
        hid = F.silu(F.linear(_rms_norm(residual, p[n + "ffnNorm"], self.eps), p[n + "up"], p[n + "upBias"]))
        return residual + F.linear(hid, p[n + "down"], p[n + "downBias"])

    def discard_value(self, b, z):
        """DiscardValue.forward: B [T] (FP32)."""
        p, n = self.p, "06discardValue_"
        units = F.linear(_rms_norm(z, p[n + "norm"], self.eps), p[n + "hidden"], p[n + "hiddenBias"])
        value = (F.silu(units) * p[n + "output"]).sum(1)
        return value + (b.tensors["DISCARD_EXACT"] * p[n + "exact"]).sum(1)

    @staticmethod
    def aggregate(z, values, agg: Aggregation):
        """ValueGraphHead.aggregate: e_m = sum_t softmax_t(B(t)/tau) z_t (1 transition: z_t exactly)."""
        direct = z[agg.direct_transitions] if agg.direct_count else None
        if agg.spread_count == 0:
            return direct
        chosen = agg.spread_transitions
        logits = values[chosen].reshape(agg.spread_count, agg.width) / float(T.TAU)
        mask = agg.spread_mask > 0
        w = torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=1)          # NDArrays.maskedSoftmax
        rows = z[chosen].reshape(agg.spread_count, agg.width, z.shape[1])
        spread = (rows * w[:, :, None]).sum(1)
        if direct is None:
            return spread
        return torch.cat([direct, spread], 0)[agg.order]

    def gate(self, b, chosen, base, states_rows, kinds, exact):
        """ValueGraphHead.gate: Delta [G]."""
        p, n = self.p, "07gates_"
        inp = torch.cat([_rms_norm(chosen, p[n + "norm"], self.eps), _rms_norm(base, p[n + "norm"], self.eps), states_rows], 1)
        units = (F.linear(inp, p[n + "hidden"], p[n + "hiddenBias"]) + p[n + "kindOffset"][kinds]
                 + (p[n + "exactProjection"][kinds] * exact[:, None, :]).sum(2))
        delta = (F.silu(units) * p[n + "output"][kinds]).sum(1)
        return delta + p[n + "outputBias"][kinds] + (exact * p[n + "exactOutput"][kinds]).sum(1)

    def compose(self, b, values, delta):
        """ValueGraphHead.compose: s [R, cap] (padding slots 0)."""
        ix, R, cap = b.index, b.rows, b.action_capacity
        A = ix["action_slots"].numel()
        slots = R * cap
        # each index list holds distinct actions (one category each): index_add_ sums exactly as index_put(accumulate),
        # in one kernel instead of a sort
        sm = torch.zeros(A, dtype=values.dtype, device=values.device)
        if ix["discard_count"]:
            sm.index_add_(0, ix["discard_actions"], values[ix["discard_transitions"]])
        if ix["riichi_count"]:
            dama = values[ix["riichi_base_transitions"]]
            sm.index_add_(0, ix["riichi_actions"], dama + delta[ix["riichi_gates"]])
        if ix["response_count"]:
            sm.index_add_(0, ix["response_actions"], delta[ix["response_gates"]])
        if ix["turn_count"]:
            dense = torch.zeros(slots, dtype=values.dtype, device=values.device)
            dense[ix["action_slots"]] = sm
            dense = dense.reshape(R, cap)
            cand = torch.where(ix["pivot_mask"], dense, torch.full_like(dense, float(T.FLOOR)))
            pivot = cand.argmax(1, keepdim=True)
            peak = dense.gather(1, pivot) * ix["pivot_present"]
            turn = peak.reshape(R)[ix["turn_rows"]] + delta[ix["turn_gates"]]
            sm.index_add_(0, ix["turn_actions"], turn)
        out = torch.zeros(slots, dtype=values.dtype, device=values.device)
        out[ix["action_slots"]] = sm
        return out.reshape(R, cap)

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def forward(self, b: Batch, graphs=None, states=None, greedy_only=False):
        """Run the network on a collated batch (already on the model's device). Returns a dict (documented in docs/pytorch-port.md).
        `graphs`: a ``graphs.BackboneGraphs`` already ``load``-ed with this batch (on the host): the backbone is replayed.
        `states`: the backbone's final states [R, 39, H] computed already (then ``tokens_layer0`` is None).
        `greedy_only`: return only ``scores`` and ``greedy`` (the self-play path: skips the per-row slices and the
        all-action aggregation, whose launches cost more than the arithmetic)."""
        if b.tensors["RELATION"].device != self.p[f"{self.depth + 2:02d}finalNorm_gain"].device:
            raise ValueError("batch and model are on different devices; call batch.to(device)")
        if states is not None:
            layer_outputs = [None]
        elif graphs is not None:
            states, layer0 = graphs.run()
            layer_outputs = [layer0]
        else:
            states, layer_outputs = self.backbone(b)
        decision = states[:, T.TYPE_FIRST["ROUND"]]                                  # [R,H] y_G
        z = self.candidate_layer(b, states)                                         # [T,H]
        values = self.discard_value(b, z)                                           # [T]
        delta = None
        if b.index["gate_count"]:
            ix = b.index
            delta = self.gate(
                b,
                self.aggregate(z, values, b.aggs["gateChosen"]),
                self.aggregate(z, values, b.aggs["gateBase"]),
                decision[ix["gate_rows"]], ix["gate_kinds"],
                b.tensors["ACTION_EXACT"][ix["gate_actions"]])
        scores = self.compose(b, values, delta)
        n_act = b.index["row_actions"]
        if greedy_only:
            return {"scores": scores, "greedy": greedy_pick(scores, n_act)}
        return {
            "scores": scores,                                  # [R, cap] padded (padding = 0), column k = row's k-th legal action
            "scores_ragged": [scores[r, :int(n)] for r, n in enumerate(b.row_actions)],
            "legal_mask": b.index["legal"],                    # [R, cap] bool
            "n_actions": n_act,                                # [R]
            "greedy": greedy_pick(scores, n_act),              # [R] index into each row's legal list
            "round_state": decision,                           # [R, H]     finalNorm output of the round token (y_G, 'h' of the value head)
            "seat_states": states[:, 1:5],                     # [R, 4, H]  relative seats, self first
            "tile_states": states[:, 5:39],                    # [R, 34, H] canonical tile order
            "states": states,                                  # [R, 39, H] = round|seats|tiles after finalNorm
            "tokens_layer0": layer_outputs[0],                 # [R, S, H] all tokens incl. events, input of the last layer (pre-norm)
            "token_mask": b.index["token_mask"],               # [R, S] 1 for real tokens (39 fixed + n_event), 0 padding
            "transition_repr": z,                              # [T, H]  candidate-layer output z_t per transition
            "transition_rows": b.index["transition_rows"],     # [T]     row of each transition
            "discard_value": values,                           # [T]     B(t)
            "action_repr": self.aggregate(z, values, b.aggs["all"]),   # [A, H] e_a for every legal action (batch order)
            "action_rows": b.index["action_rows"],             # [A]
            "gate_delta": delta,                               # [G] or None; gate actions: b.index['gate_actions']
        }
