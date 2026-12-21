#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a native WeightPack (.prismpack) and ModelDeclaration (.decl) for Epsilon-Prism v760.

Reads vendor/epsilon-prism-v760/m0/{model.json,weights.bin} (and policy.json) plus mjagents_epsilon_prism/tables.json,
folds embedding groups (and layer-0 QKV in FP64 -> FP32), and writes 256-byte-aligned little-endian binary files
matching the DECLARATION_ABI = 3 layout of KoutaChan/Epsilon commit 107d297de749.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC_PKG = ROOT / "src" / "mjagents_epsilon_prism"
ALIGNMENT = 256
MAX_DEPTH = 3
TOKEN_GROUPS = 3   # ALL, CONTEXT, TILE
MAX_ROLES = 16
MAX_TABLES = 8
MAX_MEMBERS = 8
MAX_DENSE = 24
CANDIDATE_FFN_ENTRY = MAX_DEPTH * TOKEN_GROUPS  # 9
TABLE_ROW_CAPS = (1024, 2048, 4096, 8192)
DECLARATION_MAGIC = 1145918032
DECLARATION_ABI = 3
MAX_EVENT_TOKENS = 110
TILE_KEY_FIRST_CODE = 9  # round (1) + 4 seats (8)

# Exact prism::Section order (weight_pack_format.h / model_schema.h).
SECTIONS = [
    ("ROUND_CATEGORY", 1, 1),   # (name, axis_id, elem_id) ROW=1, SEAT=2, TILE=3, EVENT=4, TOKEN=5, TRANSITION=6, ACTION=7
    ("ROUND_SCALAR", 1, 2),     # U8=1, BF16=2, FP32=3, I32=4
    ("SEAT_CATEGORY", 2, 1),
    ("SEAT_SCALAR", 2, 2),
    ("TILE_CATEGORY", 3, 1),
    ("EVENT_CATEGORY", 4, 1),
    ("EVENT_SCALAR", 4, 2),
    ("RELATION", 5, 1),
    ("TRANSITION_CATEGORY", 6, 1),
    ("TRANSITION_SCALAR", 6, 2),
    ("TRANSITION_CODE", 6, 1),
    ("DISCARD_EXACT", 6, 3),
    ("ACTION_COLUMN", 7, 4),
    ("ACTION_EXACT", 7, 3),
    ("ROW_COLUMN", 1, 4),
]
SECTION_ID = {name: i for i, (name, _, _) in enumerate(SECTIONS)}


def _weight_counts():
    # Exact prism::Weight order and entry counts (weight_pack_format.h).
    single = 1
    layer = MAX_DEPTH
    ffn = CANDIDATE_FFN_ENTRY + 1
    group = TOKEN_GROUPS
    items = [
        ("TILE_RELATION", single),
        ("ATTENTION_NORM", layer), ("QKV", layer), ("QKV_BIAS", layer),
        ("RELATION_BIAS", layer), ("OUTPUT", layer), ("OUTPUT_BIAS", layer),
        ("FFN_NORM", ffn), ("UP", ffn), ("UP_BIAS", ffn), ("DOWN", ffn), ("DOWN_BIAS", ffn),
        ("FINAL_NORM", group),
        ("TILE_ENTRY", single), ("QUERY_NORM", single), ("QUERY", single), ("QUERY_BIAS", single),
        ("KEY_VALUE", single), ("KEY_VALUE_BIAS", single), ("CODE_KEY", single), ("CODE_VALUE", single),
        ("CANDIDATE_OUTPUT", single), ("CANDIDATE_OUTPUT_BIAS", single),
        ("REREAD_QUERY_NORM", single), ("REREAD_QUERY", single), ("REREAD_QUERY_BIAS", single),
        ("REREAD_EVENT_NORM", single), ("REREAD_KEY_VALUE", single), ("REREAD_KEY_VALUE_BIAS", single),
        ("REREAD_CODE_KEY", single), ("REREAD_CODE_VALUE", single),
        ("REREAD_OUTPUT", single), ("REREAD_OUTPUT_BIAS", single),
        ("DISCARD_NORM", single), ("DISCARD_HIDDEN", single), ("DISCARD_HIDDEN_BIAS", single),
        ("DISCARD_OUTPUT", single), ("DISCARD_EXACT", single),
        ("GATE_NORM", single), ("GATE_HIDDEN", single), ("GATE_HIDDEN_BIAS", single),
        ("GATE_KIND_OFFSET", single), ("GATE_EXACT_PROJECTION", single),
        ("GATE_OUTPUT", single), ("GATE_OUTPUT_BIAS", single), ("GATE_EXACT_OUTPUT", single),
    ]
    first = {}
    cursor = 0
    for name, n in items:
        first[name] = cursor
        cursor += n
    return first, cursor


WEIGHT_FIRST, WEIGHT_ENTRIES = _weight_counts()
if WEIGHT_ENTRIES != 105:
    raise RuntimeError(f"expected 105 weight entries, got {WEIGHT_ENTRIES}")

# Role composition ordinals: prism::Composition (0-based) vs model_schema::Composition (1-based).
ROLE_COMP = {
    "DISCARD": (0, 1),   # DISCARD_VALUE
    "RIICHI": (1, 2),    # RIICHI_GATE
    "CALL": (2, 3),      # RESPONSE_GATE
    "KAN": (3, 4),       # TURN_GATE
    "TSUMO": (3, 4),     # TURN_GATE
    "RON": (2, 3),       # RESPONSE_GATE
    "KYUSHU": (3, 4),    # TURN_GATE
    "PASS": (4, 5),      # ZERO
}

# EmbeddingSource::Kind (exact order = prism::EmbeddingSlot).
EMBEDDING_KINDS = [
    ("ROUND", "ROUND_CATEGORY", "ROUND_SCALAR", None, "stateEmbedding", "tableG", "projectG", "projectGBias", True),
    ("SEAT", "SEAT_CATEGORY", "SEAT_SCALAR", None, "stateEmbedding", "tableP", "projectP", "projectPBias", True),
    ("TILE", "TILE_CATEGORY", None, None, "stateEmbedding", "tableT", "projectT", "projectTBias", True),
    ("EVENT", "EVENT_CATEGORY", "EVENT_SCALAR", None, "stateEmbedding", "tableE", "projectE", "projectEBias", True),
    ("TRANSITION", "TRANSITION_CATEGORY", "TRANSITION_SCALAR", "DISCARD_EXACT", "candidate", "table", "project", "projectBias", False),
]


def align(n: int) -> int:
    return (n + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def f32_bits(x: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(x)))[0]


def bf16_from_f32(arr: np.ndarray) -> np.ndarray:
    """Exact Java Bfloat16.fromFloat (round-to-nearest-even, finite only)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError("non-finite weight encountered")
    bits = a.view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    if np.any((rounded & np.uint32(0x7F80)) == np.uint32(0x7F80)):
        raise ValueError("weight overflows bfloat16")
    return rounded.astype(np.uint16)


def bf16_round_f32(arr: np.ndarray) -> np.ndarray:
    u16 = bf16_from_f32(arr)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def fold_column(column: int, attention: int) -> int:
    return 96 * ((column % attention) // 32) + 32 * (column // attention) + (column % 32)


def group_columns(vocabs: list[int]) -> list[list[int]]:
    order = sorted(range(len(vocabs)), key=lambda i: (-vocabs[i], i))
    for cap in TABLE_ROW_CAPS:
        groups: list[list[int]] = []
        products: list[int] = []
        fits = True
        for col in order:
            v = vocabs[col]
            if v > cap:
                fits = False
                break
            target = -1
            for g in range(len(groups)):
                if products[g] * v <= cap and len(groups[g]) < MAX_MEMBERS:
                    target = g
                    break
            if target < 0:
                groups.append([])
                products.append(1)
                target = len(groups) - 1
            groups[target].append(col)
            products[target] *= v
        if fits and len(groups) <= MAX_TABLES:
            return [sorted(g) for g in groups]
    raise RuntimeError("embedding needs more than MAX_TABLES folded tables")


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def load_weights_bin(model_dir: Path):
    """Parse m0/weights.bin using convert_weights.py helpers."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import convert_weights as cw
    meta = json.loads((model_dir / "m0/model.json").read_text(encoding="utf-8"))
    policy = json.loads((model_dir / "policy.json").read_text(encoding="utf-8"))
    cw.validate_model(meta, policy)
    shape = meta["shape"]
    names = cw.child_names(shape["depth"])
    raw_bytes = (model_dir / "m0/weights.bin").read_bytes()
    blocks = cw.parse(raw_bytes)
    expected = cw.expected_structure(shape)
    if len(blocks) != len(names) + 1 or blocks[0]:
        raise RuntimeError("unexpected block layout in weights.bin")
    by_local: dict[tuple[str, int, str], np.ndarray] = {}
    inf_order: list[tuple[str, tuple[int, ...]]] = []
    for idx, child in enumerate(names, start=1):
        got = [(l, shp) for l, shp, _, _ in blocks[idx]]
        if got != expected[idx - 1]:
            raise RuntimeError(f"block {idx:02d}{child} mismatch")
        if child.startswith("encoder"):
            cbase, clayer = "encoder", int(child[len("encoder"):])
        else:
            cbase, clayer = child, 0
        for local, shp, _, raw in blocks[idx]:
            key = f"{idx:02d}{child}_{local}"
            arr = np.frombuffer(raw, dtype="<f4").reshape(shp).copy()
            by_local[(cbase, clayer, local)] = arr
            if child not in cw.AUXILIARY:
                inf_order.append((key, shp))
    return meta, policy, by_local, inf_order


class DeclWriter:
    def __init__(self) -> None:
        self.buf = bytearray()

    def word(self, v: int) -> None:
        self.buf.extend(struct.pack("<i", int(v)))

    def positive(self, v: int) -> None:
        _require(v > 0, f"expected positive integer, got {v}")
        self.word(v)

    def size(self, v: int) -> None:
        _require(v >= 0, f"expected non-negative integer, got {v}")
        self.word(v)

    def scale(self, v: float) -> None:
        _require(v > 0.0 and math.isfinite(v), f"expected finite positive scale, got {v}")
        self.buf.extend(struct.pack("<f", float(v)))

    def text(self, s: str) -> None:
        b = s.encode("ascii")
        _require(len(b) > 0, "empty declaration string")
        self.size(len(b))
        self.buf.extend(b)


def build_declaration(tables: dict, shape: dict, inf_order: list[tuple[str, tuple[int, ...]]]) -> bytes:
    H, F, G, depth = shape["hidden"], shape["ffn"], shape["gate"], shape["depth"]
    A = H // 2
    heads = A // 16
    eps = 1e-5 * 256.0 / H
    attn_scale = 1.0 / math.sqrt(16.0)
    tau = float(tables["tau"])
    vocab_map = {
        "ROUND_CATEGORY": tables["vocab"]["ROUND"],
        "SEAT_CATEGORY": tables["vocab"]["SEAT"],
        "TILE_CATEGORY": tables["vocab"]["TILE"],
        "EVENT_CATEGORY": tables["vocab"]["EVENT"],
        "TRANSITION_CATEGORY": tables["vocab"]["TRANSITION"],
        "RELATION": tables["vocab"]["RELATION"],
    }
    tensor_widths = {t["name"]: int(t["width"]) for t in tables["tensors"]}
    body = DeclWriter()
    body.positive(4)                # seats
    body.positive(34)               # tiles
    body.positive(MAX_EVENT_TOKENS) # maxEvents
    body.positive(H)                # hidden
    body.positive(heads)            # heads
    body.positive(16)               # headWidth
    body.scale(eps)                 # epsilon
    body.scale(attn_scale)          # attentionScale
    body.scale(tau)                 # temperature
    body.positive(G)                # gateWidth
    body.positive(F)                # candidateWidth
    body.positive(int(tables["codeCount"]))   # keyCodes (109)
    body.size(TILE_KEY_FIRST_CODE)            # tileKeyFirstCode (9)
    body.positive(int(tables["tileRelationCount"]))  # tileRelations (23)
    body.positive(2)                # activation = BF16
    body.positive(3)                # accumulation = FP32
    body.positive(3)                # score = FP32
    body.positive(1)                # representativeOrder = LEGAL_ACTION
    body.size(0)                    # countWidth (0: no candidate segments)
    body.positive(int(tables["fixedTokens"])) # codeWidth (39)
    body.size(0)                    # tableRows (0: no candidate segments)

    # inputs (15 sections in exact order)
    body.size(len(SECTIONS))
    for name, axis_id, elem_id in SECTIONS:
        body.text(name)
        body.positive(axis_id)
        body.positive(elem_id)
        body.positive(tensor_widths[name])
        voc = vocab_map.get(name, [])
        body.size(len(voc))
        for v in voc:
            body.positive(int(v))

    # layers: layer 0 ALL_TOKENS, layers 1..depth-1 FIXED_TOKENS
    body.size(depth)
    for l in range(depth):
        body.positive(1 if l == 0 else 2)  # queries: ALL_TOKENS=1, FIXED_TOKENS=2
        body.positive(1)                   # keys: ALL_TOKENS
        body.positive(1)                   # mask: ALL_KEYS
        body.positive(1 if l == 0 else 2)  # source: EMBEDDING=1, PREVIOUS_LAYER=2
        body.positive(1)                   # normalization: PRE_ATTENTION_AND_PRE_FFN
        body.positive(1)                   # ffn: SHARED
        body.positive(F)                   # contextWidth
        body.positive(F)                   # tileWidth

    # segments (empty for v760)
    body.size(0)

    # stages: CANDIDATE_ATTENTION=3, CANDIDATE_FFN=4, DISCARD_VALUE=6, COMPOSE_VALUES=7
    stages = [3, 4, 6, 7]
    body.size(len(stages))
    for st in stages:
        body.positive(st)

    # roles
    roles = tables["roles"]
    body.size(len(roles))
    for r in roles:
        body.text(r["name"])
        body.positive(ROLE_COMP[r["name"]][1])

    # arithmetic (folded=True, causal=False, segments=False)
    # EMBED_COLUMN_FMA=1, BF16_TILE_K_ASCENDING=3, PAIR_BIAS_01_23_45_6=4,
    # RESIDUAL_ROUND_BF16=7, FOLDED_QKV_UNROUNDED_RMS=12, CANDIDATE_KEY_ORDER=10, VALUE_ACTION_ORDER=11
    arith = [1, 3, 4, 7, 12, 10, 11]
    body.size(len(arith))
    for a_id in arith:
        body.positive(a_id)

    # weights (inference parameters in registration order, all FP32 master)
    body.size(len(inf_order))
    for name, shp in inf_order:
        body.text(name)
        body.positive(3)  # FP32
        body.size(len(shp))
        for d in shp:
            body.positive(int(d))

    hdr = DeclWriter()
    hdr.word(DECLARATION_MAGIC)
    hdr.positive(DECLARATION_ABI)
    hdr.size(len(body.buf))
    return bytes(hdr.buf + body.buf)


def build_pack(tables: dict, shape: dict, by_local: dict[tuple[str, int, str], np.ndarray]) -> bytes:
    H, F, G, depth = shape["hidden"], shape["ffn"], shape["gate"], shape["depth"]
    A = H // 2
    eps = 1e-5 * 256.0 / H
    attn_scale = 1.0 / math.sqrt(16.0)
    tau = float(tables["tau"])
    tensor_widths = {t["name"]: int(t["width"]) for t in tables["tensors"]}
    roles = tables["roles"]
    gate_kinds = sum(1 for r in roles if r["gate"])

    # Header int32 arrays.
    arch = [0] * 30
    arch[0] = H
    arch[1] = f32_bits(eps)
    arch[2] = f32_bits(attn_scale)
    arch[3] = f32_bits(tau)
    arch[4] = depth
    idx = 5
    for l in range(MAX_DEPTH):
        if l < depth:
            arch[idx] = 0 if l == 0 else 1  # LayerRole: ALL_TOKENS=0, FIXED_TOKENS=1
            arch[idx + 1] = 0               # typed = 0 (Shared FFN)
            arch[idx + 2] = F               # ffn[ALL]
            arch[idx + 3] = 0               # ffn[CONTEXT]
            arch[idx + 4] = 0               # ffn[TILE]
        else:
            arch[idx] = -1
            arch[idx + 1] = 0
            arch[idx + 2] = 0
            arch[idx + 3] = 0
            arch[idx + 4] = 0
        idx += 5
    arch[idx + 0] = F                        # candidateFfn
    arch[idx + 1] = 0                        # CandidateStages::kOne
    arch[idx + 2] = G                        # gate
    arch[idx + 3] = gate_kinds               # gateKinds (6)
    arch[idx + 4] = len(roles)               # roles (8)
    arch[idx + 5] = 4                        # seats
    arch[idx + 6] = 34                       # tiles
    arch[idx + 7] = int(tables["codeCount"]) # keyCodes (109)
    arch[idx + 8] = int(tables["tileRelationCount"])  # tileRelations (23)
    arch[idx + 9] = MAX_EVENT_TOKENS         # maxEvents (110)

    rel_rows = int(by_local[("encoder", 0, "relation")].shape[0])
    rc = {n: i for i, n in enumerate(tables["rowColumns"])}
    ac = {n: i for i, n in enumerate(tables["actionColumns"])}
    rel_col = tables["relationColumns"]
    tr_col = tables["transitionColumns"]
    schema = [
        rc["FIRST_EVENT"], rc["EVENTS"], rc["FIRST_ACTION"], rc["ACTIONS"], rc["FIRST_TRANSITION"], rc["TRANSITIONS"],
        ac["ROW"], ac["FIRST_TRANSITION"], ac["TRANSITIONS"], ac["ROLE"], ac["BASE"], ac["REPRESENTATIVE"],
        rel_col["TILE"], rel_col["OWNER"], rel_col["EVENT"], rel_col["OWNER_RIICHI_EVENT"],
        rel_col["OWNER_LAST_DISCARD_EVENT"], rel_col["LINK"], rel_col["SAFETY"],
        tr_col["CALL_DISCARD"], tr_col["MAIN_TILE"], rel_rows,
    ]
    _require(len(schema) == 22, f"expected 22 schema fields, got {len(schema)}")

    sec_widths = [tensor_widths[name] for name, _, _ in SECTIONS]
    compositions = [4] * MAX_ROLES  # ZERO
    gates = [-1] * MAX_ROLES
    g_idx = 0
    for i, r in enumerate(roles):
        compositions[i] = ROLE_COMP[r["name"]][0]
        if r["gate"]:
            gates[i] = g_idx
            g_idx += 1

    header_ints = 30 + 22 + 15 + MAX_ROLES + MAX_ROLES + WEIGHT_ENTRIES + 5 * 192
    _require(header_ints == 1164, f"expected 1164 header ints, got {header_ints}")
    header_bytes = align(header_ints * 4)

    weights_tbl = [-1] * WEIGHT_ENTRIES
    emb_specs = [0] * (5 * 192)
    chunks: list[tuple[int, bytes]] = []
    cursor = header_bytes

    def alloc(nbytes: int) -> int:
        nonlocal cursor
        off = cursor
        cursor = align(cursor + nbytes)
        return off

    def put_at(off: int, data: bytes) -> None:
        chunks.append((off, data))

    def place(cbase: str, clayer: int, local: str, wname: str, entry: int, conv: str) -> None:
        arr = by_local[(cbase, clayer, local)]
        if conv == "BF16":
            b = bf16_from_f32(arr).astype("<u2").tobytes()
        elif conv == "ROUNDED":
            b = bf16_round_f32(arr).astype("<f4").tobytes()
        elif conv == "FP32":
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"non-finite in {cbase}{clayer}.{local}")
            b = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        else:
            raise ValueError(conv)
        off = alloc(len(b))
        weights_tbl[WEIGHT_FIRST[wname] + entry] = off
        put_at(off, b)

    # 1. Allocate embedding metadata + tables (WeightLayout order: embeddings FIRST, then TILE_RELATION, layers, ...)
    emb_meta = []
    for slot_idx, (tname, cat_sec, sca_sec, ex_sec, child, tbl_name, proj_name, bias_name, folding) in enumerate(EMBEDDING_KINDS):
        pk = tables["packs"][tname]
        voc_all = tables["vocab"][tname]
        embedded_cols = [int(c) for c in pk["embedded"]]
        flag_cols = [int(c) for c in pk["flags"]]
        ns_offsets = [int(o) for o in pk["offsets"]]
        embedded_vocs = [int(voc_all[c]) for c in embedded_cols]
        scalars = tensor_widths[sca_sec] if sca_sec else 0
        exacts = tensor_widths[ex_sec] if ex_sec else 0
        dense_features = [(0, c) for c in flag_cols] + [(1, s) for s in range(scalars)] + [(2, x) for x in range(exacts)]
        dense_count = len(dense_features)
        _require(dense_count <= MAX_DENSE, f"{tname} dense_count {dense_count} > MAX_DENSE {MAX_DENSE}")
        table_arr = by_local[(child, 0, tbl_name)]
        proj_arr = by_local[(child, 0, proj_name)]
        bias_arr = by_local[(child, 0, bias_name)]
        dim = int(table_arr.shape[1])
        inputs = len(embedded_cols) * dim + dense_count
        _require(proj_arr.shape == (H, inputs), f"{tname} projection shape {proj_arr.shape} != {(H, inputs)}")
        fold_row = 3 * A * 4
        groups = []
        for members in group_columns(embedded_vocs):
            rows = 1
            strides = []
            for m in members:
                strides.append(rows)
                rows *= embedded_vocs[m]
            off = alloc(rows * H * 4)
            foff = alloc(rows * fold_row) if folding else -1
            groups.append((members, strides, rows, off, foff))
        dense_off = 0 if dense_count == 0 else alloc(dense_count * H * 2)
        bias_off = alloc(H * 4)
        fold_off = alloc((dense_count + 2) * fold_row) if folding else -1

        # Encode EmbeddingSpec into header.
        spec = [0] * 192
        spec[0] = SECTION_ID[cat_sec]
        spec[1] = -1 if sca_sec is None else SECTION_ID[sca_sec]
        spec[2] = -1 if ex_sec is None else SECTION_ID[ex_sec]
        spec[3] = len(groups)
        spec[4] = dense_count
        spec[5] = dense_off
        spec[6] = bias_off
        spec[7] = fold_off
        sc = 8
        for t_i, (members, strides, rows, off, foff) in enumerate(groups):
            base = sc + t_i * (4 + 2 * MAX_MEMBERS)
            spec[base] = off
            spec[base + 1] = rows
            spec[base + 2] = len(members)
            for m_i, m in enumerate(members):
                spec[base + 3 + m_i] = embedded_cols[m]
                spec[base + 3 + MAX_MEMBERS + m_i] = strides[m_i]
            spec[base + 3 + 2 * MAX_MEMBERS] = foff
        dc = 8 + MAX_TABLES * (4 + 2 * MAX_MEMBERS)
        for k, (src_ord, col_i) in enumerate(dense_features):
            spec[dc + k] = (src_ord << 16) | col_i
        emb_specs[slot_idx * 192 : (slot_idx + 1) * 192] = spec
        emb_meta.append((tname, embedded_vocs, ns_offsets, dim, table_arr, proj_arr, bias_arr, groups, dense_count, dense_off, bias_off, fold_off, folding))

    # 2. TILE_RELATION
    tr_bytes = np.array(tables["tileRelations"], dtype=np.uint8).tobytes()
    _require(len(tr_bytes) == 34 * 34, f"expected 1156 tileRelation bytes, got {len(tr_bytes)}")
    tr_off = alloc(len(tr_bytes))
    weights_tbl[WEIGHT_FIRST["TILE_RELATION"]] = tr_off
    put_at(tr_off, tr_bytes)

    # 3. Encoder layers
    for l in range(depth):
        place("encoder", l, "attentionNorm", "ATTENTION_NORM", l, "FP32")
        place("encoder", l, "qkv", "QKV", l, "BF16")
        place("encoder", l, "qkvBias", "QKV_BIAS", l, "ROUNDED")
        place("encoder", l, "relation", "RELATION_BIAS", l, "FP32")
        place("encoder", l, "output", "OUTPUT", l, "BF16")
        place("encoder", l, "outputBias", "OUTPUT_BIAS", l, "ROUNDED")
        ent = l * TOKEN_GROUPS + 0  # TokenGroup::kAll
        place("encoder", l, "ffnNorm", "FFN_NORM", ent, "FP32")
        place("encoder", l, "up", "UP", ent, "BF16")
        place("encoder", l, "upBias", "UP_BIAS", ent, "ROUNDED")
        place("encoder", l, "down", "DOWN", ent, "BF16")
        place("encoder", l, "downBias", "DOWN_BIAS", ent, "ROUNDED")

    # 4. finalNorm (TokenGroup::kAll = 0)
    place("finalNorm", 0, "gain", "FINAL_NORM", 0, "FP32")

    # 5. candidate
    place("candidate", 0, "tileEntry", "TILE_ENTRY", 0, "BF16")
    place("candidate", 0, "queryNorm", "QUERY_NORM", 0, "FP32")
    place("candidate", 0, "query", "QUERY", 0, "BF16")
    place("candidate", 0, "queryBias", "QUERY_BIAS", 0, "ROUNDED")
    place("candidate", 0, "keyValue", "KEY_VALUE", 0, "BF16")
    place("candidate", 0, "keyValueBias", "KEY_VALUE_BIAS", 0, "ROUNDED")
    place("candidate", 0, "codeKey", "CODE_KEY", 0, "FP32")
    place("candidate", 0, "codeValue", "CODE_VALUE", 0, "FP32")
    place("candidate", 0, "output", "CANDIDATE_OUTPUT", 0, "BF16")
    place("candidate", 0, "outputBias", "CANDIDATE_OUTPUT_BIAS", 0, "ROUNDED")
    place("candidate", 0, "ffnNorm", "FFN_NORM", CANDIDATE_FFN_ENTRY, "FP32")
    place("candidate", 0, "up", "UP", CANDIDATE_FFN_ENTRY, "BF16")
    place("candidate", 0, "upBias", "UP_BIAS", CANDIDATE_FFN_ENTRY, "ROUNDED")
    place("candidate", 0, "down", "DOWN", CANDIDATE_FFN_ENTRY, "BF16")
    place("candidate", 0, "downBias", "DOWN_BIAS", CANDIDATE_FFN_ENTRY, "ROUNDED")

    # 6. discardValue
    place("discardValue", 0, "norm", "DISCARD_NORM", 0, "FP32")
    place("discardValue", 0, "hidden", "DISCARD_HIDDEN", 0, "BF16")
    place("discardValue", 0, "hiddenBias", "DISCARD_HIDDEN_BIAS", 0, "ROUNDED")
    place("discardValue", 0, "output", "DISCARD_OUTPUT", 0, "FP32")
    place("discardValue", 0, "exact", "DISCARD_EXACT", 0, "FP32")

    # 7. gates
    place("gates", 0, "norm", "GATE_NORM", 0, "FP32")
    place("gates", 0, "hidden", "GATE_HIDDEN", 0, "BF16")
    place("gates", 0, "hiddenBias", "GATE_HIDDEN_BIAS", 0, "ROUNDED")
    place("gates", 0, "kindOffset", "GATE_KIND_OFFSET", 0, "FP32")
    place("gates", 0, "exactProjection", "GATE_EXACT_PROJECTION", 0, "FP32")
    place("gates", 0, "output", "GATE_OUTPUT", 0, "FP32")
    place("gates", 0, "outputBias", "GATE_OUTPUT_BIAS", 0, "FP32")
    place("gates", 0, "exactOutput", "GATE_EXACT_OUTPUT", 0, "FP32")

    # Fold layer-0 projection M = diag(g0) * W_qkv0^T in FP64 with head-pair column permutation.
    width_3a = 3 * A
    perm = np.array([fold_column(c, A) for c in range(width_3a)], dtype=np.int64)
    g0 = by_local[("encoder", 0, "attentionNorm")].astype(np.float64)            # [H]
    qkv0_bf16 = bf16_round_f32(by_local[("encoder", 0, "qkv")]).astype(np.float64)  # [3A, H]
    qkv0_bias = bf16_round_f32(by_local[("encoder", 0, "qkvBias")])               # [3A]
    M = np.zeros((H, width_3a), dtype=np.float64)
    M[:, perm] = qkv0_bf16.T * g0[:, None]
    qkv0_bias_perm = np.zeros((width_3a,), dtype=np.float32)
    qkv0_bias_perm[perm] = qkv0_bias

    # Populate embedding folded tables (matching WeightPack.java FP32 partial sum + FP64 layer-0 fold).
    for (tname, embedded_vocs, ns_offsets, dim, table_arr, proj_arr, bias_arr, groups, dense_count, dense_off, bias_off, fold_off, folding) in emb_meta:
        w_r = bf16_round_f32(proj_arr)             # [H, inputs]
        t_r = bf16_round_f32(table_arr)            # [tableRows, dim]
        b_r = bf16_round_f32(bias_arr)             # [H]
        embedded_width = len(embedded_vocs) * dim
        # Compute P_m[c, h] = sum_k W[h, m*dim + k] * E[ns_m + c, k] in FP32.
        partials = []
        for m, (voc, ns) in enumerate(zip(embedded_vocs, ns_offsets)):
            wm = w_r[:, m * dim : (m + 1) * dim]   # [H, dim]
            em = t_r[ns : ns + voc, :]             # [voc, dim]
            # Exact FP32 sum in ascending k order.
            pm = np.zeros((voc, H), dtype=np.float32)
            for k in range(dim):
                pm += em[:, k : k + 1] * wm[:, k][None, :]
            partials.append(pm)

        for members, strides, rows, off, foff in groups:
            # Build combination indices vectorized (LSB-first strides).
            r_idx = np.arange(rows, dtype=np.int64)
            tbl = np.zeros((rows, H), dtype=np.float32)
            # Match Java loop: sum = partial[0]; for m in 1..: sum += partial[m]
            for m_i, (m, st) in enumerate(zip(members, strides)):
                digit = (r_idx // st) % embedded_vocs[m]
                if m_i == 0:
                    tbl = partials[m][digit].copy()
                else:
                    tbl += partials[m][digit]
            put_at(off, tbl.astype("<f4").tobytes())
            if folding:
                tbl_fold = (tbl.astype(np.float64) @ M).astype("<f4")
                put_at(foff, tbl_fold.tobytes())

        if dense_count > 0:
            wd_f32 = proj_arr[:, embedded_width:].T  # [dense, H]
            wd_u16 = bf16_from_f32(wd_f32)
            put_at(dense_off, wd_u16.astype("<u2").tobytes())
            wd_r = (wd_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        else:
            wd_r = np.zeros((0, H), dtype=np.float32)
        put_at(bias_off, b_r.astype("<f4").tobytes())
        if folding:
            fb = np.vstack([wd_r, b_r[None, :]]).astype(np.float64) @ M
            fb_all = np.vstack([fb.astype(np.float32), qkv0_bias_perm[None, :]])
            put_at(fold_off, fb_all.astype("<f4").tobytes())

    out = bytearray(cursor)
    hdr_all = arch + schema + sec_widths + compositions + gates + weights_tbl + emb_specs
    _require(len(hdr_all) == header_ints, f"header length {len(hdr_all)} != {header_ints}")
    struct.pack_into(f"<{header_ints}i", out, 0, *hdr_all)
    for off, data in chunks:
        out[off : off + len(data)] = data
    return bytes(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Epsilon-Prism WeightPack + ModelDeclaration.")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "vendor/epsilon-prism-v760")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "weights")
    a = ap.parse_args()

    tables = json.loads((SRC_PKG / "tables.json").read_text(encoding="utf-8"))
    meta, policy, by_local, inf_order = load_weights_bin(a.model_dir)
    shape = meta["shape"]
    name = f"epsilon-prism-v{policy['version']}"
    pack = build_pack(tables, shape, by_local)
    decl = build_declaration(tables, shape, inf_order)
    master_bytes = sum(int(np.prod(shp, dtype=np.int64)) * 4 for _, shp in inf_order)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    pack_path = a.out_dir / f"{name}.prismpack"
    decl_path = a.out_dir / f"{name}.decl"
    meta_path = a.out_dir / f"{name}.pack.json"
    pack_path.write_bytes(pack)
    decl_path.write_bytes(decl)
    info = {
        "name": name,
        "version": int(policy["version"]),
        "abi": DECLARATION_ABI,
        "pack_file": pack_path.name,
        "pack_bytes": len(pack),
        "pack_sha256": hashlib.sha256(pack).hexdigest(),
        "decl_file": decl_path.name,
        "decl_bytes": len(decl),
        "decl_sha256": hashlib.sha256(decl).hexdigest(),
        "master_weight_bytes": master_bytes,
        "shape": shape,
        "max_events": MAX_EVENT_TOKENS,
        "fixed_tokens": int(tables["fixedTokens"]),
        "sections": [n for n, _, _ in SECTIONS],
        "section_widths": [int({t["name"]: t["width"] for t in tables["tensors"]}[n]) for n, _, _ in SECTIONS],
    }
    meta_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {pack_path} ({len(pack)} B, sha256={info['pack_sha256'][:12]}) and {decl_path} ({len(decl)} B)")


if __name__ == "__main__":
    main()
