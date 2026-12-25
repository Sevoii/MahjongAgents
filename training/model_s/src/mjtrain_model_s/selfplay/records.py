# SPDX-License-Identifier: MIT
"""Finished self-play games as training records (shard schema + a behaviour sidecar), stored as ``.npz`` + ``.json``.

``GameRecord`` holds one game in the layout ``riichienv_ext.tokenize_game`` reads (what ``bot.shard_dataset.Shard.game``
returns, game-local event rows):

    ev_*   type actor target pai flags (uint8 [E]), consumed (uint8 [E, 4])      omniscient mjai event rows
    ky_*   event_row bakaze kyoku honba kyotaku oya dora_marker, scores [K, 4], tehais [K, 4, 13]
    oc_*   event_row kind actor target, deltas [O, 4], ura_markers [O, 5]
    dec_*  event_row (int64) player action (uint8) mask (uint64) kan_select (uint8)   ALL four seats, sorted by
           (event_row, player, kan_select) like the shards

The ``dec`` table is what the live tokenizer used: a decision is a poll row that was *executed* (or aborted by the
sanchahou rule); a row preempted by a higher-priority call or ron is not a decision (no ACT token, no row). An aborted
ron (``triple ron`` with ``sanchaho_is_draw``) is labelled pass (45) in the table like the shards (the tokenizer rewrites it back: ``dec_target`` is 43), the answered action (43) is kept in
``beh_action``. Every seat's decisions are in the table because the tokenizer needs all rons (sanchahou) and the
critic / reward code may want the opponents' too; ``learner_seats`` says which rows are the learner's.

Behaviour sidecar (parallel to ``dec``; NaN / False / -1 on rows the learner did not play):

    beh_action     int16 [D]     answered action (kan-select rows: tile type)
    beh_logp_heads float32 [D,5] log-prob per head (``heads.HEADS``), 0 where unused
    beh_used       bool [D,5]
    beh_logp       float32 [D]   joint log-prob of the executed action (sum over used heads)
    beh_entropy    float32 [D]
    beh_forced     bool [D]      exactly one legal action (log-prob 0), set for every seat
    beh_version    int32 [D]     policy version that sampled the row (-1: not the learner)

Per game metadata (``meta``): ``game_id``, ``seed`` (the game seed: the per-round walls of every round that is not the
start round follow it), ``start`` (``{"kind": "full"}`` or ``{"kind": "round", "ctx": {...}}``), ``seat_names`` (agent
name per seat), ``learner_seats``, ``final_scores`` / ``final_ranks`` (1-4, ties by seat), ``n_preempted``, ``n_aborted`` (resolutions, i.e. per seat: a sanchahou counts 3).
The per-round start context (scores, bakaze, kyoku, oya, honba, kyotaku) is the ``ky_*`` table; ``round_table()`` adds the
round-end scores (next round start, last round: final scores) for GRP-style round rewards.

Storage: ``save_records(path, records)`` writes ``<path>.npz`` (flat arrays + ``g_*_off`` offsets, no object arrays) and
``<path>.json`` (metadata); ``load_records`` needs no pickle.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

OUT_EXECUTED, OUT_PREEMPTED, OUT_ABORTED = 0, 1, 2
FORMAT = "model-s-selfplay-v1"
LEGACY_FORMATS = ("roboichi-selfplay-v1",)  # records written before the monorepo; same schema

EV_FIELDS = {"type": np.uint8, "actor": np.uint8, "target": np.uint8, "pai": np.uint8, "flags": np.uint8,
             "consumed": np.uint8}
KY_FIELDS = {"event_row": np.uint32, "bakaze": np.uint8, "kyoku": np.uint8, "honba": np.uint8, "kyotaku": np.uint8,
             "oya": np.uint8, "dora_marker": np.uint8, "scores": np.int32, "tehais": np.uint8}
OC_FIELDS = {"event_row": np.uint32, "kind": np.uint8, "actor": np.uint8, "target": np.uint8, "deltas": np.int32,
             "ura_markers": np.uint8}
DEC_FIELDS = {"event_row": np.int64, "player": np.uint8, "action": np.uint8, "mask": np.uint64, "kan_select": np.uint8}
BEH_FIELDS = {"action": np.int16, "logp_heads": np.float32, "used": np.bool_, "logp": np.float32,
              "entropy": np.float32, "forced": np.bool_, "version": np.int32}
TABLES = {"ev": EV_FIELDS, "ky": KY_FIELDS, "oc": OC_FIELDS, "dec": DEC_FIELDS, "beh": BEH_FIELDS}
_TRAILING = {("ev", "consumed"): (4,), ("ky", "scores"): (4,), ("ky", "tehais"): (4, 13), ("oc", "deltas"): (4,),
             ("oc", "ura_markers"): (5,), ("beh", "logp_heads"): (5,), ("beh", "used"): (5,)}


@dataclass
class GameRecord:
    ev: Dict[str, np.ndarray]
    ky: Dict[str, np.ndarray]
    oc: Dict[str, np.ndarray]
    dec: Dict[str, np.ndarray]
    beh: Dict[str, np.ndarray]
    meta: dict = field(default_factory=dict)

    @property
    def learner_seats(self) -> List[int]:
        return list(self.meta.get("learner_seats", []))

    @property
    def n_decisions(self) -> int:
        return len(self.dec["player"])

    def game(self) -> dict:
        """The nested dict ``riichienv_ext.tokenize_game`` takes (like ``Shard.game``, without ``meta``)."""
        return {"events": self.ev, "kyoku": self.ky, "outcome": self.oc, "decisions": self.dec}

    def rows(self, seat: int) -> np.ndarray:
        """Indices of the decision table rows of `seat`, in table order."""
        return np.flatnonzero(self.dec["player"] == seat)

    def round_table(self) -> dict:
        """Per round: start context (``scores``, ``bakaze``, ``kyoku``, ``oya``, ``honba``, ``kyotaku``) and
        ``scores_end``: the scores the next round starts with (last round: the final scores of the game)."""
        t = {k: self.ky[k] for k in ("scores", "bakaze", "kyoku", "oya", "honba", "kyotaku")}
        end = np.concatenate([self.ky["scores"][1:], np.asarray(self.meta["final_scores"], np.int32)[None]])
        t["scores_end"] = end.astype(np.int32)
        return t

    def validate(self) -> None:
        n_ev = len(self.ev["type"])
        if self.ev["consumed"].shape != (n_ev, 4):
            raise ValueError("bad consumed shape")
        for name, tab in (("ky", self.ky), ("oc", self.oc)):
            if len(tab["event_row"]) and int(tab["event_row"].max()) >= n_ev:
                raise ValueError(f"{name} event_row beyond the event table")
        d = len(self.dec["player"])
        if any(len(self.beh[k]) != d for k in BEH_FIELDS) or len(self.dec["event_row"]) != d:
            raise ValueError("decision / behaviour tables have different lengths")
        if d and (int(self.dec["event_row"].max()) >= n_ev or int(self.dec["event_row"].min()) < 0):
            raise ValueError("decision event_row outside the event table")


def _cat(parts, fields, prefix):
    out = {}
    for k, dt in fields.items():
        tail = _TRAILING.get((prefix, k), ())
        out[k] = np.concatenate(parts[k]).astype(dt, copy=False) if parts[k] else np.zeros((0, *tail), dt)
    return out


class GameBuilder:
    """Accumulates one game from ``VecEnv.poll(omniscient=True)`` slices (one builder per running game).

    Per poll, in this order: ``resolve`` the previous step's answers, ``add_events``, (``finish`` when the poll says
    ``done``), then ``ask`` for every decision row of the poll once its answer is known.
    """

    def __init__(self, meta: dict):
        self.meta = dict(meta)
        self.parts = {p: {k: [] for k in f} for p, f in (("ev", EV_FIELDS), ("ky", KY_FIELDS), ("oc", OC_FIELDS))}
        self.n_events = 0
        self.held: List[list] = [[], [], [], []]
        self.rows: list = []  # finalised decisions: (event_row, player, action, mask, ks, beh_row)
        self.n_preempted = self.n_aborted = 0

    def add_events(self, p: dict, slot: int) -> None:
        for pre, prefix in (("ev", "om_ev_"), ("ky", "om_ky_"), ("oc", "om_oc_")):
            off = p[prefix + "offsets"]
            a, b = int(off[slot]), int(off[slot + 1])
            if a == b:
                continue
            for k in self.parts[pre]:
                self.parts[pre][k].append(np.array(p[prefix + k][a:b]))
        self.n_events += int(p["om_ev_offsets"][slot + 1] - p["om_ev_offsets"][slot])

    def resolve(self, seat: int, outcome: int) -> None:
        held, self.held[seat] = self.held[seat], []
        if outcome == OUT_PREEMPTED:
            self.n_preempted += 1
            return
        if outcome == OUT_ABORTED:
            self.n_aborted += 1
        for ev, action, mask, ks, beh in held:
            label = 45 if outcome == OUT_ABORTED and action == 43 else action  # shard labelling of a sanchahou window
            self.rows.append((ev, seat, label, action, mask, ks, beh))

    def ask(self, seat: int, action: int, mask: int, kan_select: bool, beh: Optional[tuple]) -> None:
        """A decision row of the current poll with its answer. `beh`: behaviour tuple (logp_heads[5], used[5], logp,
        entropy, version) for the learner's rows, else None."""
        self.held[seat].append((self.n_events - 1, int(action), int(mask), bool(kan_select), beh))

    def finish(self, final_scores, final_ranks) -> GameRecord:
        if any(self.held):
            raise RuntimeError("game finished with unresolved decisions")
        ev, ky, oc = (_cat(self.parts[p], f, p) for p, f in (("ev", EV_FIELDS), ("ky", KY_FIELDS), ("oc", OC_FIELDS)))
        rows = self.rows
        order = sorted(range(len(rows)), key=lambda i: (rows[i][0], rows[i][1], rows[i][5]))
        rows = [rows[i] for i in order]
        d = len(rows)
        dec = {"event_row": np.array([r[0] for r in rows], np.int64), "player": np.array([r[1] for r in rows], np.uint8),
               "action": np.array([r[2] for r in rows], np.uint8), "mask": np.array([r[4] for r in rows], np.uint64),
               "kan_select": np.array([r[5] for r in rows], np.uint8)}
        beh = {"action": np.array([r[3] for r in rows], np.int16),
               "logp_heads": np.full((d, 5), np.nan, np.float32), "used": np.zeros((d, 5), bool),
               "logp": np.full(d, np.nan, np.float32), "entropy": np.full(d, np.nan, np.float32),
               "forced": np.array([r[4] != 0 and r[4] & (r[4] - 1) == 0 for r in rows], bool),
               "version": np.full(d, -1, np.int32)}
        for i, r in enumerate(rows):
            if r[6] is not None:
                beh["logp_heads"][i], beh["used"][i], beh["logp"][i], beh["entropy"][i], beh["version"][i] = r[6]
        meta = dict(self.meta)
        meta.update(final_scores=[int(x) for x in final_scores], final_ranks=[int(x) for x in final_ranks],
                    n_preempted=self.n_preempted, n_aborted=self.n_aborted)
        rec = GameRecord(ev, ky, oc, dec, beh, meta)
        rec.validate()
        return rec


class SlotLog:
    """``GameBuilder`` for all slots at once, vectorised over a poll (the runner's default recorder).

    Per-slot dense buffers (events, decision rows) grow by doubling; every poll costs a handful of numpy calls instead of
    a Python loop over event slices and decision rows. Call order per poll as for ``GameBuilder``: ``resolve``,
    ``add_events``, (``finish`` of the slots reported ``done``), ``ask``; ``start(slot, meta)`` when a game begins in a
    slot. ``finish`` returns the same ``GameRecord`` a ``GameBuilder`` would (tests compare them).
    """

    def __init__(self, n_slots: int, cap_events: int = 2048, cap_rows: int = 1024):
        S = self.S = int(n_slots)
        self.meta: List[Optional[dict]] = [None] * S
        self.ev = {k: np.zeros((S, cap_events) + ((4,) if k == "consumed" else ()), np.uint8) for k in EV_FIELDS}
        self.ev_n = np.zeros(S, np.int64)
        self.ky: List[list] = [[] for _ in range(S)]
        self.oc: List[list] = [[] for _ in range(S)]
        self.d_n = np.zeros(S, np.int64)
        self.upto = np.zeros((S, 4), np.int64)  # first row of the seat that may still be held
        self.n_pre = np.zeros(S, np.int64)
        self.n_abort = np.zeros(S, np.int64)
        self._alloc_rows(cap_rows)

    def _alloc_rows(self, cap, old=None):
        S = self.S
        shapes = {"ev": (np.int64, ()), "seat": (np.uint8, ()), "act": (np.int16, ()), "mask": (np.uint64, ()),
                  "ks": (bool, ()), "status": (np.uint8, ()), "has": (bool, ()), "lp": (np.float32, (5,)),
                  "used": (bool, (5,)), "logp": (np.float32, ()), "ent": (np.float32, ()), "ver": (np.int32, ())}
        new = {k: np.zeros((S, cap) + t, dt) for k, (dt, t) in shapes.items()}
        if old is not None:
            for k in new:
                new[k][:, :old[k].shape[1]] = old[k]
        self.rows = new

    def active(self, slot: int) -> bool:
        return self.meta[slot] is not None

    def start(self, slot: int, meta: dict) -> None:
        self.meta[slot] = dict(meta)
        self.ev_n[slot] = self.d_n[slot] = self.n_pre[slot] = self.n_abort[slot] = 0
        self.upto[slot] = 0
        self.ky[slot], self.oc[slot] = [], []

    def resolve(self, res_game, res_seat, res_outcome) -> None:
        g, s, o = (np.asarray(x).astype(np.int64) for x in (res_game, res_seat, res_outcome))
        if not len(g):
            return
        if any(self.meta[int(x)] is None for x in np.unique(g)):
            raise RuntimeError("a resolution for a slot without a game")
        np.add.at(self.n_pre, g[o == OUT_PREEMPTED], 1)
        np.add.at(self.n_abort, g[o == OUT_ABORTED], 1)
        _, first = np.unique(g * 4 + s, return_index=True)  # a second resolution of the same seat finds nothing held
        g, s, o = g[first], s[first], o[first]
        lo, hi = self.upto[g, s], self.d_n[g]
        length = hi - lo
        rep = np.repeat(np.arange(len(g)), length)
        idx = lo[rep] + np.arange(int(length.sum())) - (np.cumsum(length) - length)[rep]
        hit = self.rows["seat"][g[rep], idx] == s[rep]
        self.rows["status"][g[rep][hit], idx[hit]] = 1 + o[rep][hit]
        self.upto[g, s] = hi

    def add_events(self, p: dict) -> None:
        off = np.asarray(p["om_ev_offsets"], np.int64)
        cnt = np.diff(off)
        E = int(off[-1])
        if E:
            need = int((self.ev_n + cnt).max())
            cap = self.ev["type"].shape[1]
            if need > cap:
                for k, a in self.ev.items():
                    b = np.zeros((self.S, max(need, 2 * cap)) + a.shape[2:], a.dtype)
                    b[:, :cap] = a
                    self.ev[k] = b
            slot = np.repeat(np.arange(self.S), cnt)
            dst = self.ev_n[slot] + np.arange(E) - off[slot]
            for k in EV_FIELDS:
                self.ev[k][slot, dst] = p["om_ev_" + k][:E]
            self.ev_n += cnt
        for pre, prefix in (("ky", "om_ky_"), ("oc", "om_oc_")):
            o = np.asarray(p[prefix + "offsets"])
            for slot in np.flatnonzero(np.diff(o) > 0).tolist():
                a, b = int(o[slot]), int(o[slot + 1])
                (self.ky if pre == "ky" else self.oc)[slot].append({k: np.array(p[prefix + k][a:b]) for k in
                                                                   (KY_FIELDS if pre == "ky" else OC_FIELDS)})

    def ask(self, slot, seat, action, mask, kan_select, learner_rows=None, beh=None) -> None:
        """Rows of the current poll with their answers. `learner_rows`: bool [n]; `beh`: the learner's behaviour dict
        (arrays over the poll rows: logp_heads, used, logp, entropy, version)."""
        slot = np.asarray(slot, np.int64)
        n = len(slot)
        if not n:
            return
        unique = len(np.unique(slot)) == n
        if unique:
            rank = 0
        else:  # several rows of one slot in a poll: consecutive indices in row order
            order = np.argsort(slot, kind="stable")
            sg = slot[order]
            rank = np.empty(n, np.int64)
            rank[order] = np.arange(n) - np.searchsorted(sg, sg, "left")
        idx = self.d_n[slot] + rank
        cap = self.rows["ev"].shape[1]
        if int(idx.max()) >= cap:
            self._alloc_rows(max(int(idx.max()) + 1, 2 * cap), self.rows)
        R = self.rows
        R["ev"][slot, idx] = self.ev_n[slot] - 1
        R["seat"][slot, idx] = seat
        R["act"][slot, idx] = action
        R["mask"][slot, idx] = mask
        R["ks"][slot, idx] = kan_select
        R["status"][slot, idx] = 0
        R["has"][slot, idx] = False
        if learner_rows is not None and learner_rows.any():
            r = np.flatnonzero(learner_rows)
            sl, ix = slot[r], idx[r]
            R["has"][sl, ix] = True
            R["lp"][sl, ix] = beh["logp_heads"][r]
            R["used"][sl, ix] = beh["used"][r]
            R["logp"][sl, ix] = beh["logp"][r]
            R["ent"][sl, ix] = beh["entropy"][r]
            R["ver"][sl, ix] = beh["version"][r]
        if unique:
            self.d_n[slot] += 1
        else:
            np.add.at(self.d_n, slot, 1)

    def finish(self, slot: int, final_scores, final_ranks) -> GameRecord:
        n = int(self.d_n[slot])
        R = {k: v[slot, :n] for k, v in self.rows.items()}
        if (R["status"] == 0).any():
            raise RuntimeError("game finished with unresolved decisions")
        e = int(self.ev_n[slot])
        ev = {k: self.ev[k][slot, :e].copy() for k in EV_FIELDS}

        def cat(parts, fields, prefix):
            out = {}
            for k, dt in fields.items():
                tail = _TRAILING.get((prefix, k), ())
                out[k] = (np.concatenate([x[k] for x in parts]).astype(dt, copy=False) if parts
                          else np.zeros((0, *tail), dt))
            return out

        ky, oc = cat(self.ky[slot], KY_FIELDS, "ky"), cat(self.oc[slot], OC_FIELDS, "oc")
        keep = np.flatnonzero((R["status"] == 1 + OUT_EXECUTED) | (R["status"] == 1 + OUT_ABORTED))
        keep = keep[np.lexsort((R["ks"][keep], R["seat"][keep], R["ev"][keep]))]
        act, mask = R["act"][keep], R["mask"][keep]
        label = np.where((R["status"][keep] == 1 + OUT_ABORTED) & (act == 43), 45, act)
        d = len(keep)
        dec = {"event_row": R["ev"][keep].astype(np.int64), "player": R["seat"][keep].astype(np.uint8),
               "action": label.astype(np.uint8), "mask": mask.astype(np.uint64), "kan_select": R["ks"][keep].astype(np.uint8)}
        has = R["has"][keep]
        beh = {"action": act.astype(np.int16), "logp_heads": np.where(has[:, None], R["lp"][keep], np.nan).astype(np.float32),
               "used": R["used"][keep] & has[:, None], "logp": np.where(has, R["logp"][keep], np.nan).astype(np.float32),
               "entropy": np.where(has, R["ent"][keep], np.nan).astype(np.float32),
               "forced": (mask != 0) & ((mask & (mask - np.uint64(1))) == 0),
               "version": np.where(has, R["ver"][keep], -1).astype(np.int32)}
        meta = dict(self.meta[slot])
        meta.update(final_scores=[int(x) for x in final_scores], final_ranks=[int(x) for x in final_ranks],
                    n_preempted=int(self.n_pre[slot]), n_aborted=int(self.n_abort[slot]))
        self.meta[slot] = None
        rec = GameRecord(ev, ky, oc, dec, beh, meta)
        rec.validate()
        return rec


# ------------------------------------------------------------------------------------------------------- storage
def save_records(path, records: Sequence[GameRecord]) -> Path:
    """Write ``<path>.npz`` + ``<path>.json`` (no pickle). Returns the npz path."""
    path = Path(path)
    stem = path.with_suffix("") if path.suffix in (".npz", ".json") else path
    arrays = {}
    for prefix, fields in TABLES.items():
        n = 0
        offs = [0]
        for r in records:
            n += len(getattr(r, prefix)[next(iter(fields))])
            offs.append(n)
        arrays[f"g_{prefix}_off"] = np.array(offs, np.int64)
        for k, dt in fields.items():
            tail = _TRAILING.get((prefix, k), ())
            parts = [getattr(r, prefix)[k] for r in records]
            arrays[f"{prefix}_{k}"] = (np.concatenate(parts).astype(dt, copy=False) if parts
                                       else np.zeros((0, *tail), dt))
    arrays["g_final_scores"] = np.array([r.meta["final_scores"] for r in records], np.int32).reshape(-1, 4)
    arrays["g_final_ranks"] = np.array([r.meta["final_ranks"] for r in records], np.uint8).reshape(-1, 4)
    stem.parent.mkdir(parents=True, exist_ok=True)
    info = json.dumps({"format": FORMAT, "n_games": len(records), "games": [r.meta for r in records]}, indent=1)
    tmp = stem.with_name(stem.name + ".tmp")
    tmp.write_text(info)
    os.replace(tmp, stem.with_suffix(".json"))
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, stem.with_suffix(".npz"))        # last: readers look for the npz
    return stem.with_suffix(".npz")


def load_records(path) -> List[GameRecord]:
    path = Path(path)
    stem = path.with_suffix("") if path.suffix in (".npz", ".json") else path
    info = json.loads(stem.with_suffix(".json").read_text())
    if info.get("format") != FORMAT and info.get("format") not in LEGACY_FORMATS:
        raise ValueError(f"{stem}: unknown record format {info.get('format')!r}")
    out = []
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    for g, meta in enumerate(info["games"]):
        tabs = {}
        for prefix, fields in TABLES.items():
            a, b = int(data[f"g_{prefix}_off"][g]), int(data[f"g_{prefix}_off"][g + 1])
            tabs[prefix] = {k: data[f"{prefix}_{k}"][a:b] for k in fields}
        out.append(GameRecord(tabs["ev"], tabs["ky"], tabs["oc"], tabs["dec"], tabs["beh"], meta))
    return out


# --------------------------------------------------------------------------------------------------- tokenization
BEH_OUT = {"beh_action": "action", "beh_logp_heads": "logp_heads", "beh_used": "used", "beh_logp": "logp",
           "beh_entropy": "entropy", "beh_forced": "forced", "beh_version": "version"}


def tokenize_record(rec: GameRecord, seat: Optional[int] = None, view: str = "player", **opts) -> dict:
    """``tokenize_game(rec.game(), ..., format="round")`` for one view, checked against the record.

    ``view="player"`` (needs `seat`): the decisions the tokenizer derives for `seat` must be exactly the recorded ones (same
    count and order, ``dec_target`` = the executed action ``beh_action`` (an aborted sanchahou ron is 43 here although the
    ``dec`` table, the tokenizer's input, labels it 45), ``dec_mask`` = recorded mask, kan-select flags); the behaviour sidecar
    of those rows is attached as ``beh_*`` arrays (see the module docstring), row-aligned with ``dec_*``.
    ``view="omniscient"``: the critic view (no decisions); use ``align_omniscient`` to map decisions onto it.
    `opts` go to ``tokenize_game`` (``aux``, ``suit_perm``, ``seed``, ``extra_weights`` is not supported here).
    """
    from riichienv_ext import tokenize_game
    opts.setdefault("max_len", 1 << 30)
    if view == "omniscient":
        return tokenize_game(rec.game(), omniscient=True, format="round", **opts)
    if view != "player" or seat is None or not 0 <= seat < 4:
        raise ValueError("view must be 'omniscient' or 'player' with seat 0-3")
    if "extra_weights" in opts:
        raise ValueError("extra_weights are per decision row of all seats; not supported by tokenize_record")
    out = tokenize_game(rec.game(), seat=seat, format="round", **opts)
    rows = rec.rows(seat)
    d = rec.dec
    got = {k: np.asarray(out[k]) for k in ("dec_target", "dec_mask", "dec_kan_select")}
    if len(got["dec_target"]) != len(rows):
        raise AssertionError(f"seat {seat}: tokenizer found {len(got['dec_target'])} decisions, record has {len(rows)}")
    target = got["dec_target"].astype(np.int64)
    if not np.array_equal(target, rec.beh["action"][rows].astype(np.int64)):
        raise AssertionError(f"seat {seat}: tokenized dec_target differs from the executed actions (beh_action)")
    # the table is the shard input: it differs from the executed action only for the aborted rons (45 vs 43), which the
    # tokenizer rewrites back to 43 (README, "Sanchahou in the shards")
    tab = d["action"][rows].astype(np.int64)
    if not np.array_equal(np.where((tab == 45) & (target == 43), 43, tab), target):
        raise AssertionError(f"seat {seat}: tokenized dec_target differs from the recorded table")
    if not np.array_equal(got["dec_mask"].astype(np.uint64), d["mask"][rows]):
        raise AssertionError(f"seat {seat}: tokenized dec_mask differs from the recorded masks")
    if not np.array_equal(got["dec_kan_select"].astype(bool), d["kan_select"][rows].astype(bool)):
        raise AssertionError(f"seat {seat}: tokenized kan-select flags differ from the recorded ones")
    for name, key in BEH_OUT.items():
        out[name] = rec.beh[key][rows]
    return out


def align_omniscient(player_out: dict, omni_out: dict) -> np.ndarray:
    """Omniscient-view token index of the state before each decision of `player_out` (round_format_plan.md section 14.3):
    the last omniscient token ``t`` with ``ev_count_omni[t] <= ev_count_player[dec_pos]``. Asserts it lies in the
    decision's round. Returns int64 [D]."""
    ev_p = np.asarray(player_out["ev_count"]).astype(np.int64)
    ev_o = np.asarray(omni_out["ev_count"]).astype(np.int64)
    pos = np.asarray(player_out["dec_pos"]).astype(np.int64)
    t = np.searchsorted(ev_o, ev_p[pos], side="right") - 1
    ro = np.asarray(omni_out["round_offsets"]).astype(np.int64)
    rp = np.asarray(player_out["round_offsets"]).astype(np.int64)
    if len(ro) != len(rp):
        raise AssertionError("player and omniscient views have different round counts")
    r_player = np.searchsorted(rp, pos, side="right") - 1
    r_omni = np.searchsorted(ro, t, side="right") - 1
    if (t < 0).any() or not np.array_equal(r_player, r_omni):
        raise AssertionError("aligned omniscient token is outside the decision's round")
    return t
