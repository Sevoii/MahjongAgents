# SPDX-License-Identifier: GPL-3.0-or-later
"""The network in few, larger operations, on padded inputs: ``Fused`` = ``EpsilonPrism.backbone``, ``FusedHead`` = the
candidate layer, discard values and gates. ``EpsilonPrism`` is the reference (``tests/test_fused.py`` compares them).

``EpsilonPrism.relation_codes`` derives 7 codes for every (query, key) pair and looks 7 bias rows up per pair. Most of
that is known per token, not per pair, because of how the encoder numbers tokens (``epsilon_rs`` checks it on every row):

* the 39 fixed tokens always carry the same tile and owner; only the 4 seats have riichi / last-discard events;
* event token ``j`` of a row is public event ``j + 1``, so event-to-event time codes depend on positions only.

So a pair's bias depends on few combinations of inputs, all summed beforehand in one table: ``bias`` computes the row of
every pair from per-token values, looks it up once, and adds the event distance. Padded keys get -inf from the same table,
so there is no separate mask. Attention is one
``scaled_dot_product_attention`` call per layer.

On a GPU ``kernels.py`` replaces three parts by CUDA kernels of our own (``bias``, ``pack``, ``FusedHead._attend``).

The head returns one value per transition and one delta per gate; ``epsilon_rs.GraphInputs`` writes the inputs
(``layout`` / ``head_layout``; Rust, ``batch.rs``) and composes those values into scores and picks on the host.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from mjagents.cuda import without_kernels

from . import tables as T

FX = T.FIXED_TOKENS
SEAT0, TILE0 = T.TYPE_FIRST["SEAT"], T.TYPE_FIRST["TILE"]
N_TILE_OWNER = 35 * 5                    # tile (0 = none) * 5 + owner (0 = none)
PAD_KEY = 16                             # `ev_key` of a padded event
_FIXED_TILE_OWNER = np.array([0] + [s for s in range(1, 5)] + [5 * t for t in range(1, 35)], np.int64)
_KINDS = (("ROUND", "G", 1), ("SEAT", "P", 4), ("TILE", "T", 34), ("EVENT", "E", None))
_SCALARS = {"ROUND": 1, "SEAT": 2, "TILE": 0, "EVENT": 1}


def layout(R: int, E: int):
    """(name, numpy dtype, shape) of the inputs for ``R`` rows padded to ``E`` events."""
    out = []
    for kind, _, per_row in _KINDS:
        n = R * (E if per_row is None else per_row)
        out.append((kind + "_category", np.uint8, (n, len(T.VOCAB[kind]))))
        out.append((kind + "_scalar", np.uint16, (n, _SCALARS[kind])))                      # bfloat16 bits
    return out + [
        ("safety", np.uint8, (R, 34, 3)),        # RELATION.SAFETY of the tile tokens
        ("ev_tile_owner", np.uint8, (R, E)),     # tile * 5 + owner
        ("ev_key", np.uint8, (R, E)),            # riichi phase * 4 + age step, PAD_KEY for padding
        ("ev_discard", np.int16, (R, E)),        # event number of the owner's last discard (large: none)
        ("ev_link", np.int16, (R, E)),           # event number the event links to (-1: none)
        ("seat_key", np.uint8, (R, 4, E)),       # key event's riichi phase * 2 + (after the seat's last discard)
        ("seat_phase", np.uint8, (R, E, 4)),     # riichi phase of each seat at a query event
    ]


def _wide(table):
    """[n, w] table as 16-byte elements for ``_pick``."""
    return table.contiguous().view(torch.complex128).view(-1)


def _pick(table, index, dtype):
    """``table[index]`` for short rows. Every row is moved as one or two 16-byte elements: torch's row gather
    (``F.embedding``) copies through a slower generic path, 6x the time for the 16-byte rows of 8 bf16 heads."""
    if dtype == torch.float32:
        index = torch.stack([index * 2, index * 2 + 1], -1)
        return table[index].view(dtype)
    return table[index][..., None].view(dtype)


def head_layout(Tb: int, Kb: int, Gb: int, width: int):
    """(name, numpy dtype, shape) of the head's inputs: ``Tb`` transitions in ``Kb`` groups of up to 8 of the same row, ``Gb``
    gates over <= ``width`` transitions."""
    import epsilon_rs
    W = T.TENSORS
    return [
        ("category", np.uint8, (Tb, len(T.VOCAB["TRANSITION"]))),
        ("scalar", np.uint16, (Tb, W["TRANSITION_SCALAR"]["width"])),       # bfloat16 bits
        ("exact", np.float32, (Tb, W["DISCARD_EXACT"]["width"])),
        ("row", np.int32, (Tb,)),
        ("tile", np.int32, (Tb,)),               # discard after a call, else the main tile (0: none)
        ("code", np.uint8, (Tb, FX)),
        ("group_row", np.int32, (Kb,)),
        ("members", np.int32, (Kb, epsilon_rs.GraphInputs.GROUP)),   # the group's transitions
        ("slot", np.int32, (Tb,)),               # where a transition is in `members`
        ("gate_kind", np.int32, (Gb,)),
        ("gate_row", np.int32, (Gb,)),
        ("gate_exact", np.float32, (Gb, W["ACTION_EXACT"]["width"])),
        ("chosen", np.int32, (Gb, width)),       # transitions of the gate's action (-1: none)
        ("base", np.int32, (Gb, width)),         # ... and of what it is compared with
    ]


def graph_inputs():
    """The Rust filler of ``layout`` / ``head_layout`` buffers."""
    import epsilon_rs
    packs = [(T.PACKS[k]["embedded"], T.PACKS[k]["offsets"], T.PACKS[k]["flags"], T.VOCAB[k].tolist())
             for k in ("ROUND", "SEAT", "TILE", "EVENT", "TRANSITION")]
    return epsilon_rs.GraphInputs(packs, T.CODE_COUNT, T.CALL_DISCARD_COL, T.MAIN_TILE_COL)


class Fused:
    """The backbone on ``fill``-ed inputs. ``dtype``: float32, bfloat16 or float16, for everything (norms sum their squares in
    float32 inside)."""

    def __init__(self, model, dtype=torch.float32, kernels: bool = True):
        if model.depth != 2:
            raise NotImplementedError("written for 2 encoder layers")
        self.m, self.dtype, self.device = model, dtype, model.p["04finalNorm_gain"].device
        p = {k: v.detach() for k, v in model.p.items()}
        self.p = p
        self.r = {k: v.to(dtype) for k, v in p.items()}     # everything in `dtype`
        self.h = model.heads
        self._static = None
        rho = torch.cat([p["02encoder0_relation"], p["03encoder1_relation"]], 1).cpu()      # [112, 2h]
        seg = lambda s, code: rho[s * T.ENTRIES + torch.as_tensor(code)]                    # noqa: E731
        self._seg = seg
        # tile relation + seats of a (query, key) pair of tile * 5 + owner values
        tile, owner = torch.arange(N_TILE_OWNER) // 5, torch.arange(N_TILE_OWNER) % 5
        tq, tk, oq, ok = tile[:, None], tile[None], owner[:, None], owner[None]
        rel = torch.from_numpy(T.TILE_RELATIONS)[(tq - 1).clamp(min=0) * 34 + (tk - 1).clamp(min=0)]
        both, half = (tq > 0) & (tk > 0), T.ENTRIES - 1
        first, second = both & (rel < half), both & (rel >= half)
        seat = torch.where((oq > 0) & (ok > 0), (ok - oq) % 4 + 1,
                           torch.where(ok > 0, ok + 4, torch.where(oq > 0, oq + 8, 0)))
        self._pair = seg(1, first * (rel + 1)) + seg(2, second * (rel - half + 1)) + seg(3, seat)   # [175, 175, 2h]
        self._tables(torch.from_numpy(_FIXED_TILE_OWNER))
        self.columns = {k: [torch.tensor(T.PACKS[k][c], device=self.device) for c in ("embedded", "offsets", "flags")]
                        for k in ("ROUND", "SEAT", "TILE", "EVENT", "TRANSITION")}
        self.bias_kernel = self.attend_kernel = self.pack_kernel = None
        if kernels and self.device.type == "cuda" and dtype != torch.bfloat16:
            from .kernels import AttendKernel, BiasKernel, PackKernel
            try:
                self.bias_kernel, self.attend_kernel, self.pack_kernel = BiasKernel(self), AttendKernel(self), PackKernel(self)
            except (OSError, RuntimeError) as e:
                without_kernels("epsilon_prism", e)

    def _tables(self, fx):
        """One table with the bias of every kind of token pair, all but the distance between two events: a row of 2h (layers 0
        and 1) per combination of the inputs it depends on. ``bias`` looks each pair up once."""
        seg, pair, h, inf = self._seg, self._pair, self.h, float("-inf")
        ph, v, TO = torch.arange(4), torch.arange(4), N_TILE_OWNER
        kind = torch.tensor([0] + [1] * 4 + [2] * 34)
        # fixed x fixed: (query * 39 + key) * 4 + safety
        ff = (seg(0, kind[:, None] * 4 + kind[None]) + pair[fx][:, fx] + seg(4, 0) + seg(5, 0) + seg(6, 0))[:, :, None].repeat(1, 1, 4, 1)
        ff[SEAT0 + 1:TILE0, TILE0:] += seg(6, v + 3) - seg(6, 0)
        ff[TILE0:, SEAT0 + 1:TILE0] += seg(6, v + 7) - seg(6, 0)
        # fixed query x event key: [seat_key *] tile owner * 17 + ev_key
        key = torch.cat([(seg(4, ph + 1)[:, None] + seg(5, ph + 10)[None]).reshape(16, 2 * h), torch.full((1, 2 * h), inf)])
        fe = seg(0, kind * 4 + 3)[:, None, None] + seg(6, 0) + pair[fx][:, :, None] + key       # [39, 175, 17, 2h]
        after = seg(4, ph + 5) - seg(4, ph + 1)
        after = torch.stack([torch.zeros_like(after), after], 1).reshape(8, 1, 1, 2 * h)        # by seat_key
        # event query x fixed key: [seat_phase *] tile owner (layer 0 only, as event x event: layer 1 has no event queries)
        ef = (seg(0, 12 + kind)[:, None] + seg(4, 0) + seg(5, 0) + seg(6, 0) + pair[:, fx].transpose(0, 1))     # [39, 175, 2h]
        phase = (seg(4, ph + 9) - seg(4, 0))[:, None]
        # event x event: (tile owner, tile owner) * 40 + riichi phase of the key (PAD: -inf) * 8 + after the query's last
        # discard + 2 * link + 4 * back link
        bits = torch.arange(8)
        a, fwd, bwd = bits & 1, (bits >> 1) & 1, bits >> 2
        small = seg(4, ph[:, None] + 1 + 4 * a[None]) + seg(6, torch.where(fwd > 0, 1, 2 * bwd))[None]
        small = torch.cat([small.reshape(32, -1), torch.full((8, 2 * h), inf)])
        ee = seg(0, 15) + pair[:, :, None] + small
        self.parts = dict(ff=ff, fe=seg(0, kind * 4 + 3)[:, None] + seg(6, 0) + pair[fx], key=key, after=after[:, 0], ef=ef,
                          phase=phase, ee=seg(0, 15) + pair, small=small)      # the summands, for `kernels.BiasKernel`
        rows, at = [], 0

        def put(x):
            nonlocal at
            rows.append(x.reshape(-1, 2 * h))
            at += len(rows[-1])
            return at - len(rows[-1])

        seat = lambda q: SEAT0 <= q < TILE0                                                 # noqa: E731
        i32 = lambda x: torch.as_tensor(x, dtype=torch.int32, device=self.device)           # noqa: E731
        put(ff)
        self.at_ff = i32(torch.arange(FX * FX).view(1, FX, FX) * 4)
        self.at_fe = i32([put(fe[q] + after if seat(q) else fe[q]) for q in range(FX)])[None, :, None]
        self.at_ef = i32([put(ef[k] + phase if seat(k) else ef[k]) for k in range(FX)])[None, None]
        self.at_ee = put(ee)
        table = torch.cat(rows).to(self.dtype).to(self.device)
        self.rows0, self.rows1 = _wide(table[:, :h]), _wide(table[:self.at_ef[0, 0, 0], h:])

    def _bias_static(self, E: int):
        """What depends on positions only, for up to ``E`` events (shorter rows use a corner of the longest): the distance bias
        of layer 0 [1, h, S, S] (0 but for two events) and the event numbers [E]."""
        if self._static is None or len(self._static[1]) < E:
            n = max(E, T.T["eventCapacity"] + 8)
            i = torch.arange(n)
            delta = i[None] - i[:, None]
            step = sum((delta.abs() >= s).long() for s in (1, 2, 4, 8))
            b = torch.zeros(FX + n, FX + n, self.h)
            b[FX:, FX:] = self._seg(5, torch.sign(delta) * step + 5)[..., :self.h]
            self._static = (b.permute(2, 0, 1)[None].to(self.dtype).to(self.device).contiguous(),
                            torch.arange(1, n + 1, dtype=torch.int32, device=self.device))
        b, number = self._static
        return b[:, :, :FX + E, :FX + E], number[:E]

    def bias(self, d, R: int, E: int):
        """The attention biases of both layers: [R, h, S, S] and [R, h, 39, S] (-inf at padded keys)."""
        distance, number = self._bias_static(E)
        d = {k: d[k].int() for k in ("ev_tile_owner", "ev_key", "ev_discard", "ev_link", "seat_key", "seat_phase", "safety")}
        to, key, safety = d["ev_tile_owner"], d["ev_key"], d["safety"]
        at = torch.empty(R, FX + E, FX + E, dtype=torch.int32, device=self.device)          # rows of the table
        at[:, :FX, :FX] = self.at_ff
        at[:, SEAT0 + 1:TILE0, TILE0:FX] += safety.transpose(1, 2)
        at[:, TILE0:FX, SEAT0 + 1:TILE0] += safety
        at[:, :FX, FX:] = self.at_fe + (to * 17 + key)[:, None]
        at[:, SEAT0:TILE0, FX:].add_(d["seat_key"], alpha=N_TILE_OWNER * 17)
        at[:, FX:, :FX] = self.at_ef + to[:, :, None]
        at[:, FX:, SEAT0:TILE0].add_(d["seat_phase"], alpha=N_TILE_OWNER)
        ee = torch.add((to * (N_TILE_OWNER * 40) + self.at_ee)[:, :, None], (to * 40 + (key >> 2) * 8)[:, None])
        ee += number > d["ev_discard"][:, :, None]
        # links: at most one per event, the rest add 0
        link = d["ev_link"].long()
        to_event, there = (link - 1).clamp_(min=0), (link > 0).int()
        ee.scatter_add_(2, to_event[:, :, None], there[:, :, None] * 2)
        ee.scatter_add_(1, to_event[:, None], there[:, None] * 4)
        at[:, FX:, FX:] = ee
        # (into a contiguous tensor: the sum of permuted ones would keep their layout, which the attention kernels refuse)
        b0 = torch.empty(R, self.h, FX + E, FX + E, dtype=self.dtype, device=self.device)
        torch.add(_pick(self.rows0, at, self.dtype).permute(0, 3, 1, 2), distance, out=b0)
        b1 = _pick(self.rows1, at[:, :FX], self.dtype).permute(0, 3, 1, 2).contiguous()
        return b0, b1

    def pack(self, kind: str, table, category, scalar, exact=None):
        """What a token's (transition's) embedding projects: the table rows of its embedded columns, its flags and scalars."""
        embedded, offsets, flags = self.columns[kind]
        parts = [F.embedding(category[:, embedded].int() + offsets, table).flatten(1), category[:, flags], scalar.view(torch.bfloat16)]
        return torch.cat([x.to(self.dtype) for x in parts + ([] if exact is None else [exact])], 1)

    def embed(self, d, R: int, E: int):
        out = []
        for kind, suffix, per_row in _KINDS:
            x = (self.pack_kernel or self.pack)(kind, self.r["01stateEmbedding_table" + suffix], d[kind + "_category"], d[kind + "_scalar"])
            w = "01stateEmbedding_project" + suffix
            out.append(F.linear(x, self.r[w], self.r[w + "Bias"]).view(R, per_row or E, -1))
        return torch.cat(out, 1)

    def layer(self, n: str, x, bias, Q: int):
        from .model import HEAD, _rms_norm
        w, A, h, eps = self.r, self.m.attention, self.h, self.m.eps
        R, S = x.shape[:2]
        norm = _rms_norm(x, w[n + "attentionNorm"], eps)
        qkv, qb = w[n + "qkv"], w[n + "qkvBias"]
        if Q == S:
            q, k, v = F.linear(norm, qkv, qb).view(R, S, 3, h, HEAD).permute(2, 0, 3, 1, 4).unbind(0)
        else:
            q = F.linear(norm[:, :Q], qkv[:A], qb[:A]).view(R, Q, h, HEAD).transpose(1, 2)
            k, v = F.linear(norm, qkv[A:], qb[A:]).view(R, S, 2, h, HEAD).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)             # scale 1 / sqrt(HEAD) = model.SCALE
        a = a.transpose(1, 2).reshape(R, Q, A)
        x = x[:, :Q] + F.linear(a, w[n + "output"], w[n + "outputBias"])
        y = F.silu(F.linear(_rms_norm(x, w[n + "ffnNorm"], eps), w[n + "up"], w[n + "upBias"]), inplace=True)
        return F.linear(y, w[n + "down"], w[n + "downBias"]).add_(x)

    def __call__(self, d, R: int, E: int):
        """Final states [R, 39, H] and the head's keys and values of them [R, 39, 2A], in ``dtype``."""
        from .model import _rms_norm
        b0, b1 = (self.bias_kernel or self.bias)(d, R, E)
        x = self.layer("02encoder0_", self.embed(d, R, E), b0, FX + E)
        x = self.layer("03encoder1_", x, b1, FX)
        states = _rms_norm(x, self.r["04finalNorm_gain"], self.m.eps)
        return states, F.linear(states, self.r["05candidate_keyValue"], self.r["05candidate_keyValueBias"])


class FusedHead:
    """Transition values and gate deltas of ``GraphInputs.head_write``-n inputs."""

    def __init__(self, fused: Fused):
        self.f = fused
        p = fused.p
        code = lambda n: p[n].to(fused.dtype).view(-1, fused.h, p[n].shape[1] // fused.h).transpose(0, 1)   # noqa: E731
        self.code_key, self.code_value = code("05candidate_codeKey"), code("05candidate_codeValue")         # [h, codes, 16]

    def _attend(self, q, d, memory):
        """Attention of every transition [T, A] over its row's 39 states, whose keys and values are the row's own plus those of
        the (transition, state) code. The two parts are multiplied separately: the row's with all queries of a group at
        once, the codes' through the table of codes, so nothing of size [T, 39, A] is made."""
        from .model import HEAD, SCALE
        T_, h = len(q), self.f.h
        q = q.view(T_, h, HEAD)
        members, slot = d["members"], d["slot"]
        K, G = members.shape
        k, v = F.embedding(d["group_row"], memory.flatten(1)).view(K, FX, 2, h, HEAD).permute(2, 0, 3, 1, 4).unbind(0)
        code = d["code"].long()[None].expand(h, -1, -1)                                     # [h, T, 39]

        def grouped(x):             # [T, h, n] -> [K, h, G, n]
            return x[members].transpose(1, 2)

        def single(x):              # and back, as [h, T, n]
            return x.transpose(1, 2).reshape(K * G, h, -1)[slot].transpose(0, 1)

        # (k @ q^T is a 3x faster kernel than q @ k^T)
        logits = single((k @ grouped(q).transpose(2, 3)).transpose(2, 3)).float()
        logits = logits + (q.transpose(0, 1) @ self.code_key.transpose(1, 2)).gather(2, code)
        w = torch.softmax(logits * SCALE, 2)
        by_code = torch.zeros(h, T_, self.code_value.shape[1], device=w.device).scatter_add_(2, code, w).to(v.dtype)
        a = single(grouped(w.to(v.dtype).transpose(0, 1)) @ v) + by_code @ self.code_value
        return a.transpose(0, 1).reshape(T_, -1)

    def __call__(self, d, states, memory):
        """``states`` / ``memory``: the backbone's outputs of all rows. Returns float32 [Tb + Gb]: values, then deltas."""
        from .model import _rms_norm
        # sums over transitions (softmax weights, values, deltas) in float32, the rest in `dtype`
        p, w, dt, eps, c = self.f.p, self.f.r, self.f.dtype, self.f.m.eps, "05candidate_"
        row, tile, exact = d["row"], d["tile"], d["exact"]
        packed = (self.f.pack_kernel or self.f.pack)("TRANSITION", w[c + "table"], d["category"], d["scalar"], exact)
        own = F.embedding(row * FX + TILE0 - 1 + tile.clamp(min=1), states.flatten(0, 1)) * (tile > 0)[:, None]
        z = F.linear(packed, w[c + "project"], w[c + "projectBias"]) + F.linear(own, w[c + "tileEntry"])
        q = F.linear(_rms_norm(z, w[c + "queryNorm"], eps), w[c + "query"], w[c + "queryBias"])
        z = z + F.linear((self.f.attend_kernel or self._attend)(q, d, memory), w[c + "output"], w[c + "outputBias"])
        y = F.silu(F.linear(_rms_norm(z, w[c + "ffnNorm"], eps), w[c + "up"], w[c + "upBias"]))
        z = z + F.linear(y, w[c + "down"], w[c + "downBias"])
        n = "06discardValue_"
        units = F.linear(_rms_norm(z, w[n + "norm"], eps), w[n + "hidden"], w[n + "hiddenBias"])
        values = F.silu(units.float()) @ p[n + "output"] + exact @ p[n + "exact"]

        def aggregate(index):       # softmax(value / tau) over the listed transitions
            at = index.clamp(min=0)
            logits = (values[at] / float(T.TAU)).masked_fill(index < 0, float("-inf"))
            return (z[at] * torch.softmax(logits, 1)[:, :, None]).sum(1).to(dt)

        n, kind, gx = "07gates_", d["gate_kind"], d["gate_exact"]
        x = torch.cat([_rms_norm(aggregate(d["chosen"]), w[n + "norm"], eps), _rms_norm(aggregate(d["base"]), w[n + "norm"], eps),
                       states[d["gate_row"], 0]], 1)
        units = (F.linear(x, w[n + "hidden"], w[n + "hiddenBias"]) + p[n + "kindOffset"][kind]
                 + (p[n + "exactProjection"][kind] * gx[:, None, :]).sum(2))
        delta = (F.silu(units) * p[n + "output"][kind]).sum(1) + p[n + "outputBias"][kind] + (gx * p[n + "exactOutput"][kind]).sum(1)
        return torch.cat([values, delta])


class NetV2:
    """What ``graphs.GraphNet`` runs for v760."""

    layout, head_layout, inputs = staticmethod(layout), staticmethod(head_layout), staticmethod(graph_inputs)

    def __init__(self, model, dtype=torch.float32):
        self.backbone = Fused(model, dtype)
        self.head = FusedHead(self.backbone)
        self.device, self.dtype, self._width = self.backbone.device, dtype, (model.hidden, 2 * model.attention)

    def outputs(self, n: int):
        """Buffers for the backbone's states and the head's keys and values of ``n`` rows."""
        return tuple(torch.zeros(n, FX, w, device=self.device, dtype=self.dtype) for w in self._width)
