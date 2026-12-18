# SPDX-License-Identifier: GPL-3.0-or-later
"""Collate encoded decisions (encoded.py) into one multi-row batch and build the forward-pass index.

`collate(decisions)` is the port of what Epsilon's `BatchPlan`/`InputWriter.bind` do when several rows share a HostBatch,
plus `BatchIndex` (model/BatchIndex.java) for the inference pass (`Pass.inference`: no measured flags, no auxiliary labels).
The index building is vectorised (numpy); there is no per-action Python loop.

A decision is the dict returned by `View.decision(d)`: Tensor name -> ndarray of that decision's 1-row HostBatch. Get them with
`load_decisions(view, indices)`, which checks the shard header (input schema, tensor list) and tags each decision with its
schema; `collate` refuses decisions whose schema is unknown or != tables.json (pass `input_schema=` for plain dicts).
Rebasing (docs/encoding-format.md): ACTION_COLUMN.ROW += r, FIRST_TRANSITION += firstTransition(r), BASE += firstAction(r)
unless -1, REPRESENTATIVE += firstAction(r); ROW_COLUMN.FIRST_EVENT/FIRST_ACTION/FIRST_TRANSITION become the running starts.
"""
from dataclasses import dataclass, field

import numpy as np
import torch

from . import tables as T

ROLE_DISCARD, ROLE_PASS = T.ROLE_ID["DISCARD"], T.ROLE_ID["PASS"]
_COMPOSITION = {  # ValueGraphHead.Composition.of
    "DISCARD": "discard", "RIICHI": "riichi", "CALL": "response", "RON": "response",
    "KAN": "turn", "TSUMO": "turn", "KYUSHU": "turn", "PASS": "zero"}
_COMP_OF_ROLE = np.array([["discard", "riichi", "response", "turn", "zero"].index(_COMPOSITION[r]) for r in T.ROLES])
_DTYPE = {"U8": np.uint8, "BF16": np.uint16, "FP32": np.float32, "I32": np.int32}
_AXIS_COUNT = {"ROW": 1, "SEAT": 4, "TILE": 34}   # per-decision row counts of the fixed axes


class Decision(dict):
    """One encoded decision (Tensor name -> ndarray) tagged with the input schema of the shard it came from."""
    schema = None


def load_decisions(view, indices):
    """`View.decision(d)` for each d, after checking the shard header against tables.json (input schema, tensor
    names/axes/dtypes/widths). Returns Decision dicts."""
    h = view.shard.header
    if h["input_schema"] != T.INPUT_SCHEMA:
        raise ValueError(f"encoded input schema {h['input_schema']} != network input schema {T.INPUT_SCHEMA}")
    if h["fixed_tokens"] != T.FIXED_TOKENS:
        raise ValueError("fixed_tokens differ")
    got = [(t["name"], t["axis"], t["dtype"], t["width"]) for t in h["tensors"]]
    want = [(n, t["axis"], t["element"], t["width"]) for n, t in T.TENSORS.items()]
    if got != want:
        raise ValueError(f"encoded tensor list differs from tables.json: {got} vs {want}")
    out = []
    for d in indices:
        x = Decision(view.decision(int(d)))
        x.schema = h["input_schema"]
        out.append(x)
    return out


def bf16_to_f32(a):
    """uint16 bfloat16 bit patterns -> float32 (exact, same as Java's BF16 -> FP32 cast)."""
    a = np.asarray(a)
    if a.dtype != np.uint16:
        raise TypeError(f"bf16_to_f32 needs raw uint16 bf16 bits, got {a.dtype} (already widened?)")
    return (a.astype(np.uint32) << 16).view(np.float32)


def _check_decision(d, i):
    """dtype / width / axis-count validation of one 1-row decision."""
    for name, spec in T.TENSORS.items():
        if name not in d:
            raise ValueError(f"decision {i}: missing tensor {name}")
        a = d[name]
        if a.dtype != _DTYPE[spec["element"]]:
            raise TypeError(f"decision {i}: {name} has dtype {a.dtype}, expected {np.dtype(_DTYPE[spec['element']])} "
                            f"({spec['element']}); BF16 regions must be the raw uint16 bits")
        if a.ndim != 2 or a.shape[1] != spec["width"]:
            raise ValueError(f"decision {i}: {name} has shape {a.shape}, expected [n, {spec['width']}]")
        if spec["axis"] in _AXIS_COUNT and a.shape[0] != _AXIS_COUNT[spec["axis"]]:
            raise ValueError(f"decision {i}: {name} has {a.shape[0]} rows, expected {_AXIS_COUNT[spec['axis']]}")
    ne, nt, na = d["EVENT_CATEGORY"].shape[0], d["TRANSITION_CATEGORY"].shape[0], d["ACTION_COLUMN"].shape[0]
    same = (("EVENT_CATEGORY", "EVENT_SCALAR", ne), ("TRANSITION_CATEGORY", "TRANSITION_SCALAR", nt),
            ("TRANSITION_CATEGORY", "TRANSITION_CODE", nt), ("TRANSITION_CATEGORY", "DISCARD_EXACT", nt),
            ("ACTION_COLUMN", "ACTION_EXACT", na))
    for a_, b_, n in same:
        if d[a_].shape[0] != n or d[b_].shape[0] != n:
            raise ValueError(f"decision {i}: {a_}/{b_} have different counts")
    if d["RELATION"].shape[0] != T.FIXED_TOKENS + ne:
        raise ValueError(f"decision {i}: RELATION has {d['RELATION'].shape[0]} rows, expected {T.FIXED_TOKENS + ne}")
    row = d["ROW_COLUMN"][0]
    for c in ("FIRST_EVENT", "FIRST_ACTION", "FIRST_TRANSITION"):
        if row[T.ROW_COL[c]] != 0:
            raise ValueError(f"decision {i} is not a 1-row batch ({c} = {row[T.ROW_COL[c]]})")
    if (d["ACTION_COLUMN"][:, T.ACT_COL["ROW"]] != 0).any():
        raise ValueError(f"decision {i} is not a 1-row batch (ACTION_COLUMN.ROW != 0)")


@dataclass
class Aggregation:
    """BatchIndex.Aggregation: per-action list of transitions -> padded groups (1 transition = 'direct', else 'spread')."""
    count: int
    direct_count: int
    spread_count: int
    width: int
    direct_transitions: torch.Tensor | None
    spread_transitions: torch.Tensor | None   # [spread_count * width] (padding = the action's first transition)
    spread_mask: torch.Tensor | None          # [spread_count, width] float, 1 for real transitions
    order: torch.Tensor | None                # position of each action in (direct ++ spread); only when both exist


def _aggregation(src, starts, lengths, min_width):
    """Group g = src[starts[g] : starts[g] + lengths[g]] (all lengths >= 1). Vectorised BatchIndex.Aggregation."""
    starts, lengths = np.asarray(starts, np.int64), np.asarray(lengths, np.int64)
    count = len(starts)
    if (lengths < 1).any():
        raise ValueError("aggregated action without transitions")
    is_direct = lengths == 1
    direct_count = int(is_direct.sum())
    spread_count = count - direct_count
    width = int(max([min_width] + ([int(lengths[~is_direct].max())] if spread_count else [])))
    direct = src[starts[is_direct]].astype(np.int64)
    position = np.where(is_direct, np.cumsum(is_direct) - 1, direct_count + np.cumsum(~is_direct) - 1)
    if spread_count:
        s0, ln = starts[~is_direct], lengths[~is_direct]
        j = np.arange(width)[None, :]
        valid = j < ln[:, None]
        idx = s0[:, None] + np.where(valid, j, 0)
        spread = np.where(valid, src[idx], src[s0][:, None]).astype(np.int64).reshape(-1)
        smask = valid.astype(np.float32)
    t = torch.from_numpy
    return Aggregation(
        count, direct_count, spread_count, width,
        t(direct) if direct_count else None,
        t(spread) if spread_count else None,
        t(smask) if spread_count else None,
        t(position.astype(np.int64)) if direct_count and spread_count else None)


@dataclass
class Batch:
    """A multi-row network input plus the index BatchIndex builds. All tensors are on `device` after `.to`.

    `tensors` has Java's NetworkInputs shapes ([count(axis), width]); BF16 sections are already float32 (exact widening),
    U8/I32 sections keep their dtype (cast to int64 where used as indices). The RELATION section is in Java's TOKEN-axis
    layout [round R | seats 4R | tiles 34R | events E].
    """
    rows: int
    events: int
    transitions: int
    actions: int
    tensors: dict
    row_columns: np.ndarray            # [R, 7] int32 (rebased)
    action_columns: np.ndarray         # [A, 6] int32 (rebased)
    row_actions: np.ndarray            # [R] actions per row
    max_events: int
    tokens: int                        # S = 39 + max_events
    action_capacity: int
    index: dict = field(default_factory=dict)
    aggs: dict = field(default_factory=dict)

    def to(self, device):
        """Move every tensor to `device` in one host-to-device copy (``mjagents.transfer.to_device_packed``)."""
        from mjagents.transfer import to_device_packed

        slots = []          # (setter, tensor)
        for k, v in self.tensors.items():
            slots.append((lambda t, k=k: self.tensors.__setitem__(k, t), v))
        for k, v in self.index.items():
            if torch.is_tensor(v):
                slots.append((lambda t, k=k: self.index.__setitem__(k, t), v))
        for a in self.aggs.values():
            for n in ("direct_transitions", "spread_transitions", "spread_mask", "order"):
                v = getattr(a, n)
                if v is not None:
                    slots.append((lambda t, a=a, n=n: setattr(a, n, t), v))
        for (put, _), t in zip(slots, to_device_packed([v for _, v in slots], device)):
            put(t)
        return self


def collate(decisions, input_schema=None):
    """Concatenate 1-row decisions into one batch (validating them and rebasing the index columns) and build the BatchIndex."""
    R = len(decisions)
    if R == 0:
        raise ValueError("empty batch")
    for i, d in enumerate(decisions):
        schema = getattr(d, "schema", None) or input_schema
        if schema is None:
            raise ValueError("unknown input schema: use load_decisions(view, ...) or collate(..., input_schema=header['input_schema'])")
        if schema != T.INPUT_SCHEMA:
            raise ValueError(f"decision {i}: input schema {schema} != network input schema {T.INPUT_SCHEMA}")
        _check_decision(d, i)
    n_ev = np.array([d["EVENT_CATEGORY"].shape[0] for d in decisions])
    n_tr = np.array([d["TRANSITION_CATEGORY"].shape[0] for d in decisions])
    n_ac = np.array([d["ACTION_COLUMN"].shape[0] for d in decisions])

    raw = {}
    for name in T.TENSORS:
        if name != "RELATION":
            raw[name] = np.concatenate([d[name] for d in decisions], axis=0)
    # RELATION: each decision is [39 fixed ; n_event events]; Java's TOKEN axis is [round R | seats 4R | tiles 34R | events E]
    rel = [d["RELATION"] for d in decisions]
    raw["RELATION"] = np.concatenate(
        [np.concatenate([r[0:1] for r in rel]), np.concatenate([r[1:5] for r in rel]),
         np.concatenate([r[5:39] for r in rel]), np.concatenate([r[39:] for r in rel])], axis=0)
    return _assemble(R, n_ev, n_tr, n_ac, raw)


def collate_view(view, r0=0, r1=None):
    """``collate`` of decisions ``r0 .. r1-1`` of a multi-decision View (the service's merged step block), without
    per-decision dicts: every region is one slice of the view (index columns are still per decision and are rebased
    here, exactly as ``collate`` does)."""
    return collate_views([(view, r0, view.D if r1 is None else r1)])


def collate_views(segments):
    """``collate`` of the decisions of several (view, r0, r1) row ranges, in order (one batch across service steps)."""
    parts = [_view_raw(v, r0, r1) for v, r0, r1 in segments]
    if len(parts) == 1:
        n_ev, n_tr, n_ac, raw = parts[0]
    else:
        n_ev, n_tr, n_ac = (np.concatenate([p[i] for p in parts]) for i in range(3))
        raw = {k: (tuple(np.concatenate([p[3][k][i] for p in parts], axis=0) for i in range(4)) if k == "RELATION"
                   else np.concatenate([p[3][k] for p in parts], axis=0)) for k in parts[0][3]}
    raw["RELATION"] = np.concatenate(raw["RELATION"], axis=0)   # [round R | seats 4R | tiles 34R | events E]
    return _assemble(len(n_ev), n_ev, n_tr, n_ac, raw)


def _view_raw(view, r0, r1):
    """Regions of rows r0 .. r1-1 of a merged View; RELATION as its 4 TOKEN-axis sections (round, seats, tiles, events)."""
    R = r1 - r0
    if R <= 0:
        raise ValueError("empty batch")
    if view.shard.header["input_schema"] != T.INPUT_SCHEMA:
        raise ValueError(f"view input schema {view.shard.header['input_schema']} != network input schema {T.INPUT_SCHEMA}")
    m, fx = view.meta, T.FIXED_TOKENS
    n_ev = m["n_event"][r0:r1].astype(np.int64)
    n_tr = m["n_trans"][r0:r1].astype(np.int64)
    n_ac = m["n_act"][r0:r1].astype(np.int64)
    ev0 = int(m["event_start"][r0])
    ev1 = ev0 + int(n_ev.sum())
    if r1 < view.D and int(m["event_start"][r1]) != ev1:
        raise ValueError("event_start is not cumulative (not a merged block?)")
    t0, t1, a0, a1 = (int(x) for x in (view.trans_off[r0], view.trans_off[r1], view.act_off[r0], view.act_off[r1]))
    sl = {"ROW": (r0, r1), "SEAT": (4 * r0, 4 * r1), "TILE": (34 * r0, 34 * r1), "EVENT": (ev0, ev1),
          "TRANSITION": (t0, t1), "ACTION": (a0, a1)}
    a = view.arrays
    raw = {}
    for name, spec in T.TENSORS.items():
        if name == "RELATION":
            f = a[name][fx * r0:fx * r1].reshape(R, fx, -1)
            w = f.shape[2]
            raw[name] = (f[:, 0], f[:, 1:5].reshape(-1, w), f[:, 5:fx].reshape(-1, w), view.ev_rel[ev0:ev1])
        else:
            lo, hi = sl[spec["axis"]]
            raw[name] = np.array(a[name][lo:hi])          # a writable copy (the view is read-only bytes)
    rc0, ac0 = raw["ROW_COLUMN"], raw["ACTION_COLUMN"]
    for c in ("FIRST_EVENT", "FIRST_ACTION", "FIRST_TRANSITION"):
        if (rc0[:, T.ROW_COL[c]] != 0).any():
            raise ValueError(f"a decision of the view is not a 1-row batch ({c} != 0)")
    if (ac0[:, T.ACT_COL["ROW"]] != 0).any():
        raise ValueError("a decision of the view is not a 1-row batch (ACTION_COLUMN.ROW != 0)")
    return n_ev, n_tr, n_ac, raw


def _assemble(R, n_ev, n_tr, n_ac, raw):
    """Rebase the index columns of concatenated 1-row decisions, widen BF16 and build the index."""
    first_ev = np.concatenate([[0], np.cumsum(n_ev)[:-1]]).astype(np.int64)
    first_tr = np.concatenate([[0], np.cumsum(n_tr)[:-1]]).astype(np.int64)
    first_ac = np.concatenate([[0], np.cumsum(n_ac)[:-1]]).astype(np.int64)
    E, Tn, A = int(n_ev.sum()), int(n_tr.sum()), int(n_ac.sum())
    rc = raw["ROW_COLUMN"].astype(np.int32).copy()
    for name, cum in (("FIRST_EVENT", first_ev), ("FIRST_ACTION", first_ac), ("FIRST_TRANSITION", first_tr)):
        rc[:, T.ROW_COL[name]] = cum
    if not ((rc[:, T.ROW_COL["EVENTS"]] == n_ev).all() and (rc[:, T.ROW_COL["ACTIONS"]] == n_ac).all()
            and (rc[:, T.ROW_COL["TRANSITIONS"]] == n_tr).all()):
        raise ValueError("ROW_COLUMN counts disagree with the section sizes")
    ac = raw["ACTION_COLUMN"].astype(np.int32).copy()
    row_of = np.repeat(np.arange(R), n_ac)
    ac[:, T.ACT_COL["ROW"]] += row_of
    ac[:, T.ACT_COL["FIRST_TRANSITION"]] += first_tr[row_of]
    base = ac[:, T.ACT_COL["BASE"]]
    ac[:, T.ACT_COL["BASE"]] = np.where(base != -1, base + first_ac[row_of], -1)
    ac[:, T.ACT_COL["REPRESENTATIVE"]] += first_ac[row_of]
    raw["ROW_COLUMN"], raw["ACTION_COLUMN"] = rc, ac

    tensors = {}
    for name, a in raw.items():
        if T.TENSORS[name]["element"] == "BF16":
            tensors[name] = torch.from_numpy(bf16_to_f32(a))
        else:
            tensors[name] = torch.from_numpy(np.ascontiguousarray(a))
    return _build_index(R, E, Tn, A, tensors, rc, ac)


def _build_index(R, E, Tn, A, tensors, rc, ac):
    """Port of BatchIndex (inference: no measured flags, no labels), vectorised."""
    RC, AC = T.ROW_COL, T.ACT_COL
    fixed = T.FIXED_TOKENS
    first_event, event_count = rc[:, RC["FIRST_EVENT"]].astype(np.int64), rc[:, RC["EVENTS"]].astype(np.int64)
    first_action, action_count = rc[:, RC["FIRST_ACTION"]].astype(np.int64), rc[:, RC["ACTIONS"]].astype(np.int64)
    first_trans_row, trans_count = rc[:, RC["FIRST_TRANSITION"]].astype(np.int64), rc[:, RC["TRANSITIONS"]].astype(np.int64)
    for what, first, count, total, lo, hi in (   # Structure.contiguous
            ("events", first_event, event_count, E, 0, T.T["eventCapacity"]),
            ("actions", first_action, action_count, A, 1, T.T["maxLegalActions"]),
            ("transitions", first_trans_row, trans_count, Tn, 1, T.T["maxTransitions"])):
        nxt = np.concatenate([[0], np.cumsum(count)[:-1]])
        if not (np.array_equal(first, nxt) and (count >= lo).all() and (count <= hi).all() and count.sum() == total):
            raise ValueError(f"{what} are not contiguous / out of range")

    max_events = int(event_count.max())
    S = fixed + max_events

    row_of_event = np.repeat(np.arange(R), event_count)
    j_in_row = np.arange(E) - first_event[row_of_event]
    event_slot = row_of_event * max_events + j_in_row
    token_slot = np.empty(R * fixed + E, np.int64)
    r = np.arange(R)
    token_slot[0:R] = r * S
    token_slot[R:5 * R] = (r[:, None] * S + 1 + np.arange(4)[None]).reshape(-1)
    token_slot[5 * R:fixed * R] = (r[:, None] * S + 5 + np.arange(34)[None]).reshape(-1)
    token_slot[fixed * R:] = row_of_event * S + fixed + j_in_row
    mask = (np.arange(S)[None, :] < (fixed + event_count)[:, None]).astype(np.float32)
    types = np.array([T.TOKEN_TYPES.index(_type_at(j)) for j in range(S)], np.int64)

    trans_row = np.repeat(np.arange(R), trans_count)
    capacity = int(action_count.max())
    row = ac[:, AC["ROW"]].astype(np.int64)
    a_first_t = ac[:, AC["FIRST_TRANSITION"]].astype(np.int64)
    a_ntrans = ac[:, AC["TRANSITIONS"]].astype(np.int64)
    base_action = ac[:, AC["BASE"]].astype(np.int64)
    rep = ac[:, AC["REPRESENTATIVE"]].astype(np.int64)
    if (ac[:, AC["ROLE"]] < 0).any() or (ac[:, AC["ROLE"]] >= len(T.ROLES)).any():
        raise ValueError("action role out of range")
    role = ac[:, AC["ROLE"]].astype(np.int64)
    ar = np.arange(A)
    if not np.array_equal(row, np.repeat(np.arange(R), action_count)):
        raise ValueError("action rows are not contiguous")
    in_row = lambda a, r_: (a >= first_action[r_]) & (a < first_action[r_] + action_count[r_])
    if not in_row(rep, row).all() or not ((base_action == -1) | in_row(np.maximum(base_action, 0), row)).all():
        raise ValueError("representative/base outside its row")
    if not ((rep[rep] == rep).all() and (role[rep] == role).all()):
        raise ValueError("invalid representative")
    is_rep = rep == ar
    if not ((a_ntrans[is_rep] >= 1).all() and (a_ntrans[~is_rep] == 0).all()):
        raise ValueError("transition counts invalid")
    disc = role == ROLE_DISCARD
    if (a_ntrans[is_rep & disc] != 1).any():
        raise ValueError("discard must have one transition")
    rep_first_t = a_first_t[rep]              # Structure.firstTransition(a)
    rep_ntrans = a_ntrans[rep]                # Structure.transitionsOf(a)

    slot = row * capacity + (ar - first_action[row])
    legal = np.zeros(R * capacity, bool)
    legal[slot] = True
    comp = _COMP_OF_ROLE[role]                # 0 discard, 1 riichi, 2 response, 3 turn, 4 zero
    disc_a = np.nonzero(comp == 0)[0]
    riichi_a = np.nonzero(comp == 1)[0]
    resp_a = np.nonzero(comp == 2)[0]
    turn_a = np.nonzero(comp == 3)[0]
    pivot = np.zeros(R * capacity, bool)
    pivot_row = np.zeros(R, np.float32)
    pivot[slot[disc_a]] = True
    pivot[slot[riichi_a]] = True
    pivot_row[row[disc_a]] = 1.0
    pivot_row[row[riichi_a]] = 1.0
    dvs = np.zeros(R * capacity, bool)
    dvs[slot[disc_a]] = True

    def need_base(acts, expected, what):
        b = base_action[acts]
        if (b < 0).any() or (role[np.maximum(b, 0)] != expected).any():
            raise ValueError(f"{what} action needs a {T.ROLES[expected]} base")
        return b

    rb = need_base(riichi_a, ROLE_DISCARD, "RIICHI")
    need_base(resp_a, ROLE_PASS, "response")
    gate_a = np.nonzero((comp >= 1) & (comp <= 3))[0]       # gates in action order (riichi, response, turn mixed)
    gate_pos = np.full(A, -1, np.int64)
    gate_pos[gate_a] = np.arange(len(gate_a))
    gate_kind_of_role = np.array([T.GATE_INDEX.get(n, -1) for n in T.ROLES], np.int64)
    gate_kind = gate_kind_of_role[role[gate_a]]
    gate_row = row[gate_a]
    nonbar = comp[gate_a] != 3                               # riichi/response gates have a base action; turn gates use e-bar
    gate_base_t = np.zeros(len(gate_a), np.int64)
    gate_base_t[nonbar] = rep_first_t[base_action[gate_a[nonbar]]]

    # e-bar: per row, the representative discards' first transitions (row order)
    disc_rep = np.nonzero(disc & is_rep)[0]
    discard_start = np.zeros(R + 1, np.int64)
    np.add.at(discard_start, row[disc_rep] + 1, 1)
    bar = int(discard_start[1:].max())
    discard_start = np.cumsum(discard_start)
    discard_trans = a_first_t[disc_rep]
    turn_rows = row[turn_a]
    if (discard_start[turn_rows + 1] == discard_start[turn_rows]).any():
        raise ValueError("turn gate in a row without discards")

    aggs = {}
    ident = np.arange(max(Tn, 1), dtype=np.int64)
    if len(gate_a):
        aggs["gateChosen"] = _aggregation(ident, rep_first_t[gate_a], rep_ntrans[gate_a], 1)
        src = np.concatenate([discard_trans, gate_base_t[nonbar]])
        starts = np.empty(len(gate_a), np.int64)
        lengths = np.ones(len(gate_a), np.int64)
        starts[nonbar] = len(discard_trans) + np.arange(int(nonbar.sum()))
        starts[~nonbar] = discard_start[gate_row[~nonbar]]
        lengths[~nonbar] = discard_start[gate_row[~nonbar] + 1] - discard_start[gate_row[~nonbar]]
        aggs["gateBase"] = _aggregation(src, starts, lengths, bar)
    aggs["all"] = _aggregation(ident, rep_first_t, rep_ntrans, 1)

    L = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.int64))
    index = dict(
        event_slots=torch.from_numpy(event_slot) if E else None,
        token_slots=torch.from_numpy(token_slot),
        token_mask=torch.from_numpy(mask),
        token_types=torch.from_numpy(types),
        tile_relations=torch.from_numpy(T.TILE_RELATIONS),
        transition_rows=torch.from_numpy(trans_row.astype(np.int64)),
        action_slots=torch.from_numpy(slot.astype(np.int64)),
        legal=torch.from_numpy(legal.reshape(R, capacity)),
        pivot_mask=torch.from_numpy(pivot.reshape(R, capacity)),
        pivot_present=torch.from_numpy(pivot_row.reshape(R, 1)),
        discard_count=len(disc_a), discard_actions=L(disc_a), discard_transitions=L(rep_first_t[disc_a]),
        gate_count=len(gate_a), gate_actions=L(gate_a), gate_kinds=L(gate_kind), gate_rows=L(gate_row),
        riichi_count=len(riichi_a), riichi_actions=L(riichi_a), riichi_base_transitions=L(rep_first_t[rb]),
        riichi_gates=L(gate_pos[riichi_a]),
        response_count=len(resp_a), response_actions=L(resp_a), response_gates=L(gate_pos[resp_a]),
        turn_count=len(turn_a), turn_actions=L(turn_a), turn_gates=L(gate_pos[turn_a]), turn_rows=L(turn_rows),
        discard_value_slots=torch.from_numpy(dvs.reshape(R, capacity)),
        row_actions=L(action_count),                 # (moved with the batch: no upload inside forward)
        action_rows=L(row),
    )
    return Batch(R, E, Tn, A, tensors, rc, ac, action_count.astype(np.int64), max_events, S, capacity, index, aggs)


def _type_at(j):
    """TokenType.at(position): round 0, seats 1-4, tiles 5-38, events 39+."""
    if j < T.TYPE_FIRST["SEAT"]:
        return "ROUND"
    if j < T.TYPE_FIRST["TILE"]:
        return "SEAT"
    return "TILE" if j < T.TYPE_FIRST["EVENT"] else "EVENT"
