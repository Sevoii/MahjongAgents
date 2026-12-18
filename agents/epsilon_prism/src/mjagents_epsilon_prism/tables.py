# SPDX-License-Identifier: GPL-3.0-or-later
"""Code constants and tables of the v760 network.

`tables.json` is written by java/DumpTables.java straight from the release jar (field-pack columns and namespace offsets,
token types, tensor widths, enum ordinals, constants, the MahjongTileRelation table). EpsilonPrismPort's `scripts/check_tables.py` re-runs the
Java dump and compares it with the committed file. The tile-relation table is additionally *generated here from the rules*
(MahjongTileRelation.between) and asserted equal to the dumped one on import.
"""
import json
from pathlib import Path

import numpy as np

_PATH = Path(__file__).with_name("tables.json")
with open(_PATH, encoding="utf-8") as _f:
    T = json.load(_f)

INPUT_SCHEMA = T["inputSchema"]
FIXED_TOKENS = T["fixedTokens"]                      # 1 round + 4 seats + 34 tiles
KEY_COUNT, CODE_COUNT = T["keyCount"], T["codeCount"]
TAU = np.float32(T["tau"])                           # ValueGraphHead.TAU
FLOOR = np.float32(T["floor"])                       # ValueGraphHead.FLOOR (-1e30)
GATE_KINDS = T["gateKinds"]
SEGMENTS, ENTRIES, RELATION_ROWS = (T["relationClass"][k] for k in ("segments", "entries", "rows"))
ROW_COL = {n: i for i, n in enumerate(T["rowColumns"])}
ACT_COL = {n: i for i, n in enumerate(T["actionColumns"])}
ROLES = [r["name"] for r in T["roles"]]
ROLE_ID = {n: i for i, n in enumerate(ROLES)}
GATE_ROLES = [r["name"] for r in T["roles"] if r["gate"]]       # declaration order == gate kind index
GATE_INDEX = {n: i for i, n in enumerate(GATE_ROLES)}
TOKEN_TYPES = [t["name"] for t in T["tokenTypes"]]              # ROUND, SEAT, TILE, EVENT (ordinals)
TYPE_FIRST = {t["name"]: t["first"] for t in T["tokenTypes"]}
TYPE_PER_ROW = {t["name"]: t["perRow"] for t in T["tokenTypes"]}
TENSORS = {t["name"]: t for t in T["tensors"]}
REL = T["relationColumns"]                                      # column of each RelationAttribute in RELATION
SAFETY_REPEATS = T["safetyRepeats"]
CALL_DISCARD_COL = T["transitionColumns"]["CALL_DISCARD"]
MAIN_TILE_COL = T["transitionColumns"]["MAIN_TILE"]
PACKS = T["packs"]
VOCAB = {k: np.array(v, np.int64) for k, v in T["vocab"].items()}   # TokenLayout.columnVocabularies per token type


def generate_tile_relations():
    """MahjongTileRelation.between for all 34 x 34 tile pairs (tile ids 0-8 m, 9-17 p, 18-26 s, 27-30 winds, 31-33 dragons).

    Enum order (ordinals): SELF 0; SAME_SUIT_DELTA -8..-1 -> 1..8; +1..+8 -> 9..16; CROSS_SUIT_SAME_RANK 17;
    CROSS_SUIT_OTHER 18; WIND_PAIR 19; DRAGON_PAIR 20; WIND_DRAGON 21; NUMBER_HONOR 22.
    """
    def number(t): return t < 27
    def suit(t): return t // 9
    def rank(t): return t % 9
    out = np.zeros((34, 34), np.int64)
    for q in range(34):
        for k in range(34):
            if q == k: r = 0
            elif number(q) and number(k):
                if suit(q) == suit(k):
                    d = rank(k) - rank(q)
                    r = 1 + (d + 8) if d < 0 else 8 + d
                else:
                    r = 17 if rank(q) == rank(k) else 18
            elif number(q) or number(k): r = 22
            elif 27 <= q <= 30 and 27 <= k <= 30: r = 19
            elif q >= 31 and k >= 31: r = 20
            else: r = 21
            out[q, k] = r
    return out.reshape(-1)


TILE_RELATIONS = np.array(T["tileRelations"], np.int64)


def _verify():
    """Explicit checks (not `assert`, so they also run under python -O)."""
    if not np.array_equal(generate_tile_relations(), TILE_RELATIONS):
        raise RuntimeError("generated tile relation table != Java's")
    if (FIXED_TOKENS, KEY_COUNT) != (39, 39) or not (RELATION_ROWS == SEGMENTS * ENTRIES == 112):
        raise RuntimeError("unexpected token/key/relation counts in tables.json")
    for name, cfg in PACKS.items():   # namespace offsets are the cumulative vocabularies of the embedded columns' layout
        voc = VOCAB[name]
        offsets = np.concatenate([[0], np.cumsum(voc)[:-1]])
        if not np.array_equal(offsets[cfg["embedded"]], cfg["offsets"]) or int(voc.sum()) != cfg["tableRows"]:
            raise RuntimeError(f"{name}: namespace offsets / table rows disagree with the column vocabularies")


_verify()
