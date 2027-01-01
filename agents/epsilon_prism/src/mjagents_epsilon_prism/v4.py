# SPDX-License-Identifier: GPL-3.0-or-later
"""Epsilon-Prism v4.0 (four players): the network in PyTorch, on the padded inputs that ``epsilon_rs.GraphInputs4`` writes.

A port of upstream's ``TransitionNetwork`` and the blocks it is made of (their names are the parameters' prefixes). The release holds
several networks of the same shape whose action values are averaged. They run together here: every parameter has the networks
as its first dimension, and so has every activation ([N, rows, tokens, ...]).

* ``Backbone``: embeddings, the opponents' discards on a board of 34 tiles (``river``), mixing between related tiles (``board*``)
  and two attention layers that only update the 39 fixed tokens (round, 4 seats, 34 tiles). Its outputs are per decision.
* ``Head``: a value for every transition (what an action leads to), from those outputs.

The values of an action's transitions are averaged, then the networks, in Rust (``batch.rs``, ``Head4``).
"""
from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from mjagents.cuda import without_kernels
from safetensors import safe_open

from . import tables as T

INPUT_SCHEMA = "b65c2bd1c1cd7181"
ARCHITECTURE = "epsilon-prism-v4"
H, A, HEAD, HEADS = 256, 128, 16, 8       # width of the states and of attention, a head's, and their number
EPS = 1e-5                                # RMS norms
FX, SEAT0, TILE0 = T.FIXED_TOKENS, T.TYPE_FIRST["SEAT"], T.TYPE_FIRST["TILE"]
TILES = FX - TILE0
CELL = 40                                 # a tile of an opponent's river board
N_TILE_OWNER = 35 * 5                     # tile (0 = none) * 5 + owner (0 = none)
KEYS = 17                                 # riichi phase * 4 + age step of an event, 16: padding
_KINDS = (("ROUND", "G", 1, 1), ("SEAT", "P", 4, 2), ("TILE", "T", 34, 0), ("EVENT", "E", None, 1))     # ..., per row, scalars


@functools.lru_cache(1)
def _schema():
    return _inputs()


def _inputs():
    import epsilon_rs
    return epsilon_rs.GraphInputs4()


def tile_relations():
    """The 34 x 34 relations of v760 with suited tiles of different suits told apart by the distance of their numbers."""
    out = T.TILE_RELATIONS.reshape(34, 34).copy()
    q, k = np.indices((34, 34))
    delta = k % 9 - q % 9
    for i, d in enumerate((-2, -1, 1, 2)):
        out[(q < 27) & (k < 27) & (q // 9 != k // 9) & (delta == d)] = T.T["tileRelationCount"] + i
    return out


def neighborhoods():
    """[34 * 11, 34]: for every tile, the members of 11 groups of related tiles (``TileNeighborhood``)."""
    t = np.arange(34)
    q, k = t[:, None], t[None]
    suit = np.where(t < 27, t // 9, np.where(t < 31, 3, 4))
    together, suited = suit[:, None] == suit[None], q < 27
    run = together & suited
    step = lambda d: run & (k == q + d)                                                 # noqa: E731
    groups = [q == k, step(-1), step(1), step(-2), step(2), ~together & suited & (k < 27) & (q % 9 == k % 9), run,
              together & ~suited, np.ones((34, 34), bool), step(-3), step(3)]
    return torch.from_numpy(np.stack(groups, 1).reshape(-1, 34).astype(np.float32))


def layout(R: int, E: int):
    """(name, numpy dtype, shape) of the backbone's inputs for ``R`` rows padded to ``E`` events (as ``fused.layout``)."""
    gi, out = _schema(), []
    for (kind, _, per_row, scalars), pack in zip(_KINDS, gi.packs()):
        n = R * (per_row or E)
        out += [(kind + "_category", np.uint8, (n, len(pack[3]))), (kind + "_scalar", np.uint16, (n, scalars))]
    return out + [
        ("safety", np.uint8, (R, 34, 3)),        # of each tile against each opponent
        ("ev_tile_owner", np.uint8, (R, E)),     # tile * 5 + owner
        ("ev_key", np.uint8, (R, E)),            # riichi phase * 4 + age step, 16 for padding
        ("ev_discard", np.int16, (R, E)),        # (the next two and the last: events do not ask here, so not read)
        ("ev_link", np.int16, (R, E)),
        ("seat_key", np.uint8, (R, 4, E)),       # key event's riichi phase * 2 + (after the seat's last discard)
        ("seat_phase", np.uint8, (R, E, 4)),
    ]


def head_layout(Tb: int, Kb: int):
    """(name, numpy dtype, shape) of the head's inputs: ``Tb`` transitions in ``Kb`` groups of up to 8 of the same row."""
    import epsilon_rs
    w, group = T.TENSORS, epsilon_rs.GraphInputs.GROUP
    gi = _schema()
    return [
        ("category", np.uint8, (Tb, len(gi.packs()[4][3]))),
        ("scalar", np.uint16, (Tb, w["TRANSITION_SCALAR"]["width"])),       # bfloat16 bits
        ("exact", np.float32, (Tb, w["DISCARD_EXACT"]["width"])),
        ("row", np.int32, (Tb,)),
        ("tile", np.int32, (Tb,)),               # discard after a call, else the main tile (0: none)
        ("code", np.uint8, (Tb, FX + len(gi.codes()[1]) * TILES)),          # rows of ``Head.codes``: 39 states, then tiles per segment
        ("group_row", np.int32, (Kb,)),
        ("members", np.int32, (Kb, group)),      # the group's transitions
        ("slot", np.int32, (Tb,)),               # where a transition is in `members`
    ]


class EpsilonPrismV4:
    """The weights: ``p[name]`` = [networks, ...] float32, names as in the release (``river.entry``)."""

    version = "v4.0"

    def __init__(self, p: dict, shape: dict, prefix=None):
        self.p, self.shape, self.prefix = p, dict(shape), prefix
        self.networks = shape["networks"]
        if shape["depth"] != 2:
            raise NotImplementedError("written for 2 encoder layers")

    @classmethod
    def load(cls, prefix, device="cpu", verify_sha=True):
        """``<prefix>.safetensors`` + ``<prefix>.json`` as ``scripts/convert_weights.py`` writes them (float16 in the file)."""
        prefix = Path(prefix)
        side = json.loads(Path(f"{prefix}.json").read_text(encoding="utf-8"))
        file = Path(f"{prefix}.safetensors")
        if (side["architecture"], side["inputSchema"]) != (ARCHITECTURE, INPUT_SCHEMA):
            raise ValueError(f"{prefix}: {side['architecture']} with input {side['inputSchema']} is not Epsilon-Prism v4.0")
        if verify_sha and hashlib.sha256(file.read_bytes()).hexdigest() != side["safetensors"]["sha256"]:
            raise ValueError("safetensors sha256 differs from the sidecar")
        parts: dict = {}
        with safe_open(str(file), framework="pt", device="cpu") as f:
            for t in side["tensors"]:
                a = f.get_tensor(t["name"])
                if list(a.shape) != t["shape"]:
                    raise ValueError(f"{t['name']}: shape {tuple(a.shape)} != sidecar {t['shape']}")
                network, name = t["name"].split(".", 1)
                parts.setdefault(name, {})[int(network.removeprefix("network"))] = a.float()
        n = side["shape"]["networks"]
        return cls({k: torch.stack([v[i] for i in range(n)]).to(device) for k, v in parts.items()}, side["shape"], prefix)

    @property
    def device(self):
        return self.p["finalNorm.gain"].device

    def net(self, dtype=torch.float32, kernels: bool = True):
        return NetV4(self, dtype, kernels)


class _Ops:
    """Weights in the working ``dtype`` and the operations that the two halves share."""

    def __init__(self, model: EpsilonPrismV4, dtype, kernels=None):
        self.kernels = kernels                  # ``kernels.Kernels4``, or None: the torch versions, which are the reference
        self.p, self.dtype, self.device, self.N = model.p, dtype, model.device, model.networks
        self.w = {k: v.to(dtype) for k, v in model.p.items()}

    def linear(self, x, name: str, bias=None, rows=slice(None)):
        """``x`` [N, ..., in] through the weight ``name`` [N, out, in] (its ``rows``) and the bias ``name`` + "Bias"."""
        w = self.w[name][:, rows]
        flat = x.reshape(self.N, -1, x.shape[-1])
        b = self.w.get(name + "Bias") if bias is None else self.w[bias]
        y = torch.bmm(flat, w.mT) if b is None else torch.baddbmm(b[:, None, rows], flat, w.mT)
        return y.view(*x.shape[:-1], w.shape[1])

    def norm(self, x, name: str):
        gain = self.w[name]
        return F.rms_norm(x, (x.shape[-1],), None, EPS) * gain.view(self.N, *[1] * (x.dim() - 2), -1)

    def ffn(self, x, name: str):
        return x + self.linear(F.silu(self.linear(self.norm(x, name + ".ffnNorm"), name + ".up")), name + ".down")

    def packs(self, kinds):
        """Per kind: its embedding table with the networks side by side [rows, N * d], and the columns."""
        gi = _inputs()
        cols = dict(zip(("ROUND", "SEAT", "TILE", "EVENT", "TRANSITION"), zip(gi.packs(), gi.units())))
        out = {}
        for kind, table in kinds:
            (embedded, offsets, dense, _), units = cols[kind]
            t = self.w[table].transpose(0, 1)
            on = lambda x, dt: torch.tensor(x, dtype=dt, device=self.device)            # noqa: E731
            out[kind] = (t.flatten(1), on(embedded, torch.int64), on(offsets, torch.int32), on(dense, torch.int64),
                         1 / on(units, torch.float32))
        return out

    def pack(self, columns, category, scalar, exact=None):
        """What a token's embedding projects, [N, n, width]: the table rows of its embedded columns, its dense ones, scalars."""
        if self.kernels is not None:
            return self.kernels.pack(columns, category, scalar, exact)
        return self.pack_torch(columns, category, scalar, exact)

    def pack_torch(self, columns, category, scalar, exact=None):
        table, embedded, offsets, dense, scale = columns
        n = len(category)
        ids = F.embedding(category[:, embedded].int() + offsets, table).view(n, len(embedded), self.N, -1)
        parts = [category[:, dense] * scale, scalar.view(torch.bfloat16)] + ([] if exact is None else [exact])
        rest = torch.cat([x.to(self.dtype) for x in parts], 1)
        return torch.cat([ids.permute(2, 0, 1, 3).reshape(self.N, n, -1), rest.expand(self.N, -1, -1)], 2)


class Backbone(_Ops):
    """``__call__(d, R, E)`` on ``layout(R, E)`` inputs: what the head reads of each row, see ``outputs``."""

    def __init__(self, model, dtype=torch.float32, kernels=None):
        super().__init__(model, dtype, kernels)
        gi = _inputs()
        self.columns = self.packs([(k, "embedding.table" + s) for k, s, _, _ in _KINDS])
        self.fact = {n: gi.tile_column(n) for n in ("HAND", "UNSEEN", "DORA", "HAND_AKA", "GREEN", "MELDS")}
        sums = neighborhoods().to(self.device)
        self.sums = sums.to(dtype)
        self.average = (sums / sums.sum(1, keepdim=True).clamp(min=1).sqrt()).to(dtype)
        self.groups = len(sums) // TILES
        self.steps = torch.arange(1, 5, dtype=torch.uint8, device=self.device)
        self.meld_bits = torch.tensor([1, 2, 4], dtype=torch.uint8, device=self.device)
        self.cells = torch.arange(3 * TILES, device=self.device)
        self._bias_tables()

    def outputs(self, n: int):
        """Buffers for the outputs of ``n`` rows: of each tile, its state through ``candidate.tileEntry`` and the cost of discarding
        it [n, 34, N, 2H]; keys and values of the 39 states for the two attentions [n, 39, 2, N * A] each; what
        ``product`` reads of the 3 opponents [n, 3, N, 2 * width]."""
        new = lambda *s: torch.zeros(n, *s, dtype=self.dtype, device=self.device)       # noqa: E731
        N = self.N
        return (new(TILES, N, 2 * H), new(FX, 2, N * A), new(FX, 2, N * A), new(3, N, self.w["product.seat"].shape[1]))

    # ---- attention biases
    def _bias_tables(self):
        """The bias of a (query, key) pair is the sum of its 7 relation codes' rows. What they depend on fits two lookups:
        ``base`` by the tokens (and a tile's safety), ``mod`` by an event's riichi phase, age and whether it is after the query
        seat's last discard; -inf there for padding. Rows hold both layers and every network and head."""
        rho = torch.cat([self.p[f"encoder{i}.relation"] for i in range(2)]).cpu()                           # [2N, 112, 8]
        rho = rho.permute(1, 0, 2).flatten(1)
        seg = lambda s, code: rho[s * T.ENTRIES + torch.as_tensor(code)]                                    # noqa: E731
        at = torch.arange(N_TILE_OWNER)
        fixed = torch.tensor([0] + [s for s in range(1, 5)] + [5 * t for t in range(1, 35)])
        q, k = fixed[:, None], at[None]
        tq, tk, oq, ok = q // 5, k // 5, q % 5, k % 5
        rel = torch.from_numpy(tile_relations())[(tq - 1).clamp(min=0), (tk - 1).clamp(min=0)]
        both, half = (tq > 0) & (tk > 0), T.ENTRIES - 1
        seat = torch.where((oq > 0) & (ok > 0), (ok - oq) % 4 + 1,
                           torch.where(ok > 0, ok + 4, torch.where(oq > 0, oq + 8, 0)))
        pair = seg(1, (both & (rel < half)) * (rel + 1)) + seg(2, (both & (rel >= half)) * (rel - half + 1)) + seg(3, seat)
        kind, v, phase, age = torch.tensor([0] + [1] * 4 + [2] * 34), torch.arange(4), torch.arange(4), torch.arange(4)
        ff = (seg(0, kind[:, None] * 4 + kind[None]) + pair[:, fixed] + seg(4, 0) + seg(5, 0) + seg(6, 0))[:, :, None].repeat(1, 1, 4, 1)
        ff[SEAT0 + 1:TILE0, TILE0:] += seg(6, v + 3) - seg(6, 0)
        ff[TILE0:, SEAT0 + 1:TILE0] += seg(6, v + 7) - seg(6, 0)
        fe = seg(0, kind * 4 + 3)[:, None] + seg(6, 0) + pair                                               # [39, 175, w]
        key = lambda after: torch.cat([(seg(4, phase + 1 + 4 * after)[:, None] + seg(5, age + 10)[None]).flatten(0, 1),     # noqa: E731
                                       torch.full((1, rho.shape[1]), float("-inf"))])
        # (seat_key = phase * 2 + after; the phase is in ev_key too)
        mod = torch.cat([torch.zeros(1, rho.shape[1]), key(0), key(1)])
        dtype = self.dtype if self.kernels is None else torch.float32       # (the kernel rounds once, the sum)
        self.base = torch.cat([ff.flatten(0, 2), fe.flatten(0, 1)]).to(dtype).to(self.device).contiguous()
        self.mod = mod.to(dtype).to(self.device).contiguous()
        i32 = lambda x: x.to(torch.int32).to(self.device)                                                   # noqa: E731
        self.at_ff = i32(torch.arange(FX * FX).view(1, FX, FX) * 4)
        self.at_fe = i32(FX * FX * 4 + torch.arange(FX) * N_TILE_OWNER)[None, :, None]

    def bias(self, d, R: int, E: int):
        """[2, N * R, 8, 39, 39 + E]: both layers' biases, -inf at padded keys."""
        if self.kernels is not None:
            return self.kernels.bias(d, R, E, self.base, self.mod)
        return self.bias_torch(d, R, E)

    def bias_torch(self, d, R: int, E: int):
        safety, S = d["safety"].int(), FX + E
        base = torch.empty(R, FX, S, dtype=torch.int32, device=self.device)
        base[:, :, :FX] = self.at_ff
        base[:, SEAT0 + 1:TILE0, TILE0:FX] += safety.transpose(1, 2)
        base[:, TILE0:, SEAT0 + 1:TILE0] += safety
        base[:, :, FX:] = self.at_fe + d["ev_tile_owner"].int()[:, None]
        mod = torch.zeros_like(base)
        mod[:, :, FX:] = 1 + d["ev_key"].int()[:, None]
        mod[:, SEAT0:TILE0, FX:] += (d["seat_key"].int() & 1) * KEYS
        b = F.embedding(base, self.base) + F.embedding(mod, self.mod)                   # [R, 39, S, 2 * N * 8]
        return b.view(R, FX, S, 2, self.N, HEADS).permute(3, 4, 0, 5, 1, 2).reshape(2, self.N * R, HEADS, FX, S).to(self.dtype)

    # ---- blocks; tokens x [N, R, S, H]
    def embed(self, d, R: int, E: int):
        out = []
        for kind, suffix, per_row, _ in _KINDS:
            x = self.pack(self.columns[kind], d[kind + "_category"], d[kind + "_scalar"])
            out.append(self.linear(x, "embedding.project" + suffix).view(self.N, R, per_row or E, H))
        return torch.cat(out, 2)

    def river(self, d, x):
        """``RiverReader``: the board [N, R, 3, 34, CELL] of every opponent's discards, and the tokens with it added."""
        R = x.shape[1]
        seats, tiles, events = x[:, :, SEAT0 + 1:TILE0], x[:, :, TILE0:FX], x[:, :, FX:]
        units = F.silu(self.linear(self.norm(events, "river.eventNorm"), "river.entry"))
        tile, owner = d["ev_tile_owner"].long() // 5, d["ev_tile_owner"].long() % 5
        cell = torch.where((tile > 0) & (owner > 1), (owner - 2) * TILES + tile - 1, -1)
        rivers = ((cell[:, None] == self.cells[:, None]).to(self.dtype) @ units).view(self.N, R, 3, TILES, -1)
        own = self.linear(self.norm(tiles, "river.tileNorm"), "river.shared")
        cells = self.neighbors(torch.cat([rivers, own[:, :, None].expand(-1, -1, 3, -1, -1)], 4), self.average)
        cells = self.linear(cells, "river.near") + self.linear(self.norm(seats, "river.seatNorm"), "river.seat")[:, :, :, None]
        cells = F.silu(cells + self.linear(self.norm(x[:, :, :1], "river.roundNorm"), "river.round")[:, :, :, None])
        tiles = tiles + self.linear(cells.transpose(2, 3).flatten(3), "river.tileOutput")
        seats = seats + self.linear(cells.sum(3) * TILES ** -0.5, "river.seatOutput")
        return cells, torch.cat([x[:, :, :SEAT0 + 1], seats, tiles, events], 2)

    def neighbors(self, x, matrix):
        """[..., 34, n] -> [..., 34, 11 * n]: sums over every tile's groups of related tiles."""
        y = x.transpose(-1, -2) @ matrix.T                                              # [..., n, 34 * 11]
        return y.unflatten(-1, (TILES, self.groups)).movedim(-3, -1).flatten(-2)

    def facts(self, d, R: int):
        """``BoardFacts`` [R, 34, 23]."""
        c, at = d["TILE_category"], self.fact
        melds = c[:, at["MELDS"]:at["MELDS"] + 4, None] & self.meld_bits
        parts = [c[:, at["HAND"], None] >= self.steps, c[:, at["UNSEEN"], None] >= self.steps, c[:, at["DORA"], None] / 4,
                 c[:, at["HAND_AKA"], None], c[:, at["GREEN"], None], melds.flatten(1) > 0]
        return torch.cat([x.to(self.dtype) for x in parts], 1).view(R, TILES, -1)

    def board(self, x, name: str, facts=None):
        """``BoardMix`` of the tile tokens."""
        tiles = x[:, :, TILE0:FX]
        v = self.linear(self.norm(tiles, name + ".norm"), name + ".down")
        if facts is not None:
            v = torch.cat([facts.expand(self.N, -1, -1, -1), v], 3)
        tiles = tiles + self.linear(F.relu(self.linear(self.neighbors(v, self.sums), name + ".mix")), name + ".up")
        return torch.cat([x[:, :, :TILE0], tiles, x[:, :, FX:]], 2)

    def encoder(self, x, name: str, bias):
        """Attention of the fixed tokens over all, and their FFN."""
        N, R, S, _ = x.shape
        norm = self.norm(x, name + ".attentionNorm")
        heads = lambda y: y.reshape(N * R, -1, HEADS, HEAD).transpose(1, 2)             # noqa: E731
        q = heads(self.linear(norm[:, :, :FX], name + ".qkv", rows=slice(0, A)))
        k, v = (heads(y) for y in self.linear(norm, name + ".qkv", rows=slice(A, 3 * A)).chunk(2, 3))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)                     # scale 1 / sqrt(HEAD)
        a = a.transpose(1, 2).reshape(N, R, FX, A)
        fixed = self.ffn(x[:, :, :FX] + self.linear(a, name + ".output"), name)
        return torch.cat([fixed, x[:, :, FX:]], 2)

    def __call__(self, d, R: int, E: int):
        N = self.N
        cells, x = self.river(d, self.embed(d, R, E))
        facts = self.facts(d, R)
        x = self.board(self.board(x, "board0", facts), "board1", facts)
        bias = self.bias(d, R, E)
        x = self.board(self.encoder(x, "encoder0", bias[0]), "board2")
        x = self.board(self.encoder(x, "encoder1", bias[1]), "board3")
        states = self.norm(x[:, :, :FX], "finalNorm.gain")
        seats, tiles = states[:, :, SEAT0 + 1:TILE0], states[:, :, TILE0:]
        # RiverCost, for every tile that a transition might discard
        danger = F.silu(self.linear(cells, "riverCost.board")) * self.linear(seats, "riverCost.seat")[:, :, :, None]
        cost = self.linear(danger.sum(2), "riverCost.output")
        entry = self.linear(tiles, "candidate.tileEntry")
        memory = [self.linear(states, n + ".keyValue").view(N, R, FX, 2, A).permute(1, 2, 3, 0, 4).flatten(3)
                  for n in ("candidate", "reread")]
        # StateProduct, the part without the transition
        product = self.linear(seats, "product.seat")
        width = product.shape[3] // 2
        product = torch.cat([product[..., :width], product[..., width:] + self.linear(states[:, :, :2].flatten(2), "product.state")[:, :, None]], 3)
        return torch.cat([entry, cost], 3).permute(1, 2, 0, 3), *memory, product.permute(1, 2, 0, 3)


class Head(_Ops):
    """Transition values [N * T] (float32) of ``head_layout`` inputs, given the backbone's outputs of all rows."""

    def __init__(self, model, dtype=torch.float32, kernels=None):
        super().__init__(model, dtype, kernels)
        self.columns = self.packs([("TRANSITION", "candidate.table")])["TRANSITION"]
        names = ["ukeireRiver", "ukeireDora"] + [f"waitDiscardSafetyRiichi{s}" for s in range(4)]
        segments = torch.cat([self.w["segments." + n] for n in names], 1)
        codes = [torch.cat([torch.cat([self.w["candidate.codeKey"], self.w["candidate.codeValue"]], 2), segments], 1),
                 torch.cat([self.w["reread.codeKey"], self.w["reread.codeValue"]], 2)]
        self.tables = [c.view(self.N, -1, 2, A).contiguous() for c in codes]
        # per attention, keys and values of the codes [heads, codes, 16], heads of all networks
        self.codes = [c.view(self.N, -1, 2, HEADS, HEAD).permute(2, 0, 3, 1, 4).flatten(1, 2) for c in codes]

    def attend(self, q, d, memory, which: int):
        """The attention of ``candidate`` (``which`` 0) or ``reread`` (1)."""
        if self.kernels is not None:
            return self.kernels.attend(q, d, memory, self.tables[which], 0 if which else d["code"].shape[1] // TILES - 1)
        return self.attend_torch(q, d, memory, self.codes[which], not which)

    def attend_torch(self, q, d, memory, codes, segments: bool):
        """Attention of every transition [N, T, A] over its row's 39 states, whose keys and values are the row's own plus those of
        the (transition, state) codes: one code per state and, with ``segments``, six more per tile. The row's part is
        multiplied with all queries of a group at once, the codes' through their table, so nothing of size [T, 39, A] is made."""
        n, h = q.shape[1], self.N * HEADS
        q = q.view(self.N, n, HEADS, HEAD).transpose(1, 2).flatten(0, 1)                # [h, T, 16]
        members, slot = d["members"], d["slot"]
        K, G = members.shape
        k, v = memory[d["group_row"]].view(K, FX, 2, h, HEAD).permute(2, 0, 3, 1, 4).unbind(0)              # [K, h, 39, 16]
        code = d["code"].long()[None].expand(h, -1, -1)
        if not segments:
            code = code[:, :, :FX]
        grouped = lambda x: x[:, members].transpose(0, 1)                               # noqa: E731  [h, T, n] -> [K, h, G, n]
        single = lambda x: x.transpose(0, 1).reshape(h, K * G, -1)[:, slot]             # noqa: E731  and back
        by_code = (q @ codes[0].transpose(1, 2)).gather(2, code).float()
        logits = single((k @ grouped(q).transpose(2, 3)).transpose(2, 3)).float() + by_code[:, :, :FX]
        if segments:
            logits[:, :, TILE0:] += by_code[:, :, FX:].view(h, n, -1, TILES).sum(2)
        w = torch.softmax(logits * HEAD ** -0.5, 2)
        spread = torch.zeros(h, n, codes.shape[2], device=w.device).scatter_add_(2, code[:, :, :FX], w)
        if segments:
            spread.scatter_add_(2, code[:, :, FX:], w[:, :, TILE0:].repeat(1, 1, code.shape[2] // TILES - 1))
        a = single(grouped(w.to(v.dtype)) @ v) + spread.to(v.dtype) @ codes[1]
        return a.view(self.N, HEADS, n, HEAD).transpose(1, 2).reshape(self.N, n, A)

    def value(self, z):
        """``TransitionValue``, in float32."""
        p = self.p
        lin = lambda x, n: torch.baddbmm(p[n + "Bias"][:, None], x, p[n].mT)            # noqa: E731
        x = z.float()
        x = x / (x.square().mean(2, keepdim=True) + 1e-6).sqrt()
        y = torch.tanh(lin(x, "value.projection"))
        for i in range(2):
            y = y + 0.5 * lin(torch.tanh(lin(y, f"value.inner{i}")), f"value.outer{i}")
        return (x @ p["value.direct"][:, :, None] + y @ p["value.output"][:, :, None]).flatten()

    def __call__(self, d, tiles, memory, reread, product):
        row, tile = d["row"].long(), d["tile"].long()
        at = tiles.flatten(0, 1)[row * TILES + (tile - 1).clamp(min=0)] * (tile > 0)[:, None, None]
        entry, cost = at.transpose(0, 1).chunk(2, 2)                                    # [N, T, H] each
        z = self.linear(self.pack(self.columns, d["category"], d["scalar"], d["exact"]), "candidate.project") + entry
        query = lambda x, n: self.linear(self.norm(x, n + ".queryNorm"), n + ".query")  # noqa: E731
        a = self.attend(query(z, "candidate"), d, memory, 0)
        z = self.ffn(z + self.linear(a, "candidate.output") + cost, "candidate")
        a = self.attend(query(z, "reread"), d, reread, 1)
        z = z + self.linear(a, "reread.output")
        shift, gain = product[row].permute(2, 0, 1, 3).chunk(2, 3)                      # [N, T, 3, width]
        bend, scale = self.linear(self.norm(z, "product.norm"), "product.up").chunk(2, 2)
        mixed = (F.silu(shift + bend[:, :, None]) * (gain + scale[:, :, None])).sum(2) * 3 ** -0.5
        # (float32: the largest activations of the network, a third of what float16 can hold)
        return self.value(z.float() + torch.bmm(mixed.float(), self.p["product.down"].mT))


class NetV4:
    """What ``graphs.GraphNet`` runs (the same interface as ``fused.NetV2``)."""

    layout, head_layout, inputs = staticmethod(layout), staticmethod(head_layout), staticmethod(_inputs)

    def __init__(self, model: EpsilonPrismV4, dtype=torch.float32, kernels: bool = True):
        own = None
        if kernels and model.device.type == "cuda" and dtype != torch.bfloat16:
            from .kernels import Kernels4
            try:
                own = Kernels4(model.networks, dtype, head_layout(1, 1)[5][2][1])
            except (OSError, RuntimeError) as e:
                without_kernels("epsilon_prism", e)
        self.backbone, self.head = Backbone(model, dtype, own), Head(model, dtype, own)
        self.device, self.dtype, self.outputs = model.device, dtype, self.backbone.outputs
