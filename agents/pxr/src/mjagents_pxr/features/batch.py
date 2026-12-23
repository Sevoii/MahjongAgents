"""The policy's batch: per-decision rows completed from features.decision (finish_decisions) and collated into model
inputs (collate), one code path for every caller."""
from __future__ import annotations

import dataclasses
import time
from typing import Any

import numpy as np

import pxr_rs
from mjagents_pxr.features import decision as I
from mjagents_pxr.features.analytic import analytic_features_batch
from mjagents_pxr.features.hand_value import hand_value_rows_batch
from mjagents_pxr.features.layout import HAS_RED, RED_SLOT, G, black_red, slot_rows
from mjagents_pxr.features.wait_points import WP_F, slot_wait_points
from mjagents_pxr.game.actions import CHI0, PON0
from mjagents_pxr.game.calls import C_CHI, C_DISCARD, C_PON, Candidate
from mjagents_pxr.game.melds import MELD_CHI, MELD_PON
from mjagents_pxr.game.rules import shanten_i8
from mjagents_pxr.game.tiles import RED_IDS, SLOT_KINDS

START = 9                                   # the kyoku's start event (features.events.TYPES are 1..8)
N_KINDS, N_SLOTS, N_REACT = 34, 37, len(I.REACT_ACTIONS)
CALL_ROWS = tuple(range(2, N_REACT))        # REACT_ACTIONS rows of the chis and pons
assert [I.REACT_ACTIONS[r] for r in CALL_ROWS] == [*range(CHI0, CHI0 + 6), PON0, PON0 + 1]
ROW_F = 17                                  # per-slot analytic rows (layout.slot_rows)
UW_COL = 6                                  # the rows' wall-ukeire column, filled on the device
DP_MODE = "tsumo_unseen"                    # the only DP: yamawake's run_sp over the unseen copies
WP_SECONDS = [0.0, 0]                       # seconds in slot_wait_points and its calls (this process)
DKIND = {"draw": 0, "call": 1, "discard": 2, "kan": 3}      # the decision's kind


@dataclasses.dataclass(frozen=True)
class InputSpec:
    """The policy's computed inputs: the wait-point columns on or off, and the DP's source (DP_MODE only)."""
    wait_points: bool = True
    dp_mode: str = DP_MODE

    def __post_init__(self) -> None:
        if self.dp_mode != DP_MODE:
            raise ValueError(f"dp_mode must be {DP_MODE!r}, got {self.dp_mode!r}")

    @property
    def row_f(self) -> int:
        """Columns of the per-slot rows."""
        return ROW_F + WP_F * self.wait_points


def eff_kinds(h: np.ndarray, sets: int) -> np.ndarray:
    """(34,) bool: kinds whose draw lowers the shanten of the 3n+1 hand h."""
    sh0 = int(shanten_i8(h, sets)[0])
    ks = np.flatnonzero(h < 4)
    hs = np.repeat(h[None].astype(np.uint8), len(ks), 0)
    hs[np.arange(len(ks)), ks] += 1
    out = np.zeros(N_KINDS, bool)
    out[ks] = shanten_i8(hs, sets) < sh0
    return out


def _after_call_roots(p: I.Prepared) -> list[tuple]:
    """Per chi / pon candidate of a reaction: (react row, analytic root args, legal discard slots)."""
    sv, out = p.sv, []
    target = int(np.flatnonzero(p.f["target"])[0])
    hand = np.asarray(sv.hand, np.uint8)
    river = {int(SLOT_KINDS[s]) for s in np.flatnonzero(p.f["river"])}
    for i, row in enumerate(p.cands):
        c = Candidate.decode(row)
        if c.code not in (C_CHI, C_PON):
            continue
        slots = pxr_rs.call_discards(hand.tobytes(), list(map(bool, sv.reds)), np.asarray(row, np.int16).tobytes())
        h11, reds = hand.astype(np.int64).copy(), list(map(bool, sv.reds))
        for u in c.used:
            h11[SLOT_KINDS[u]] -= 1
            if u >= N_KINDS:
                reds[u - N_KINDS] = False
        tiles = [(int(SLOT_KINDS[u]), u >= N_KINDS) for u in c.used] + [(int(SLOT_KINDS[target]), target >= N_KINDS)]
        melds = list(sv.melds) + [(MELD_CHI if c.code == C_CHI else MELD_PON, tiles)]
        cands = np.array([Candidate(C_DISCARD, s).encode() for s in slots], np.int16).reshape(-1, 4)
        out.append((p.react_rows[i], (h11, reds, sv.sets - 1, sv.unseen, np.asarray(sv.unseen, np.float64), river, -1,
                                      melds, p.winds[0], p.winds[1], True, cands), slots))
    return out


def to_run_sp(args: dict) -> dict:
    """yamawake.run_sp's input from a decision's DP arguments, with the unseen copies as the pool."""
    unseen = np.asarray(args["unseen"], np.int64)
    held = [bool(x) for x in args["reds"]]
    melds, used = [], set()
    for t, tiles in args["melds"]:
        ids = []
        for k, red in tiles:
            i = RED_IDS[[4, 13, 22].index(k)] if red else next(
                i for i in range(4 * k, 4 * k + 4) if i not in RED_IDS and i not in used)
            used.add(i)
            ids.append(i)
        melds.append((int(t), ids, int(t) != 3, 0))            # an ankan is closed
    return {"hand": [int(x) for x in args["hand"]], "reds_in_hand": held, "seen_counts": (4 - unseen).tolist(),
            "reds_seen": [held[x] or not args["unseen_reds"][x] for x in range(3)],
            "draws_left": int(args["draws_left"]), "own_turn": bool(args["own_turn"]),
            "last_draw_is_haitei": bool(args["haitei"]), "double_riichi_possible": bool(args["double_riichi"]),
            "riichi_when_tenpai": bool(args["riichi_when_tenpai"]),
            "is_menzen": bool(args["is_menzen"]), "jikaze": int(args["seat_wind"]), "bakaze": int(args["round_wind"]),
            "dora_indicators": [int(x) for x in args["dora_indicators"]], "meld_dora_han": int(args["meld_dora_han"]),
            "melds": melds}


def dp_cols_unseen(args: dict) -> tuple[np.ndarray, np.ndarray]:
    """The DP columns dp_rows (37, 56) and dp_hand (4,) of a decision by yamawake.run_sp."""
    import yamawake
    return I.dp_cols(yamawake.run_sp(to_run_sp(args)))


def _wp(*args: Any) -> np.ndarray:
    """slot_wait_points, timed into WP_SECONDS."""
    t = time.perf_counter()
    out = slot_wait_points(*args)
    WP_SECONDS[0] += time.perf_counter() - t
    WP_SECONDS[1] += 1
    return out


def rows_of_batch(fls: list[dict], hvs: list) -> tuple[np.ndarray, np.ndarray]:
    """The per-slot rows (B, 37, ROW_F) float32 and eff_after (B, 37, 34) bool of several roots."""
    B = len(fls)
    st = {k: np.stack([np.asarray(fl[k]).reshape(N_SLOTS) for fl in fls]) for k in (
        "slot_discard", "slot_riichi", "shanten_after", "furiten_after", "ukeire_vis")}
    st["ukeire_wall"] = np.zeros((B, N_SLOTS), np.float32)
    for k in ("eff_after", "improve_after", "waits_after", "waits_yaku"):
        st[k] = np.stack([np.asarray(fl[k]).reshape(N_SLOTS, N_KINDS) for fl in fls])
    st["hv_slot"] = np.stack([np.asarray(hv) for hv in hvs])
    return slot_rows(st).astype(np.float32), st["eff_after"] > 0


STATIC_KEYS = ("hand", "melds", "drawn", "river", "unseen", "target", "dora", "yakuhai", "eff_now", "glob", "react",
               "react_hv", "shanten_now", "eff_after", "improve_after", "waits_after", "waits_yaku", "shanten_after")


def encode_static_batch(st: dict, hand_rel: bool = True) -> dict:
    """own_static (B, 34, 19), glob_pre (B, 35), seat5 (B, 3, 5), react (B, 10, 5), react_hv (B, 10, 6), hand_rel
    (B, 34, 34, 4) of the stacked STATIC_KEYS fields."""
    oh = lambda v, n, lo=0: np.eye(n, dtype=np.float32)[np.clip(v.astype(int) - lo, 0, n - 1)]  # noqa: E731
    hb, hr = black_red(st["hand"])
    mb, mr = black_red(st["melds"])
    db, dr = black_red(st["drawn"])
    rb, rr = black_red(st["river"])
    ub, ur = black_red(st["unseen"])
    tb, tr = black_red(st["target"])
    own = np.concatenate([np.stack([hb / 4, hr], -1), np.moveaxis(mb, 1, 2) / 4, mr.sum(1)[..., None],
                          np.stack([db, dr, rb / 4, rr, ub / 4, ur], -1), (st["dora"][:, :N_KINDS] / 4)[..., None],
                          (st["yakuhai"] / 3)[..., None], np.stack([tb, tr], -1), st["eff_now"][..., None]], -1)
    g = st["glob"]
    react = st["react"].astype(np.float32).copy()
    react[..., 0] = np.where(react[..., 4] > 0, (react[..., 0] + 1) / 8, 0)
    react[..., 1:3] /= 20.0
    react[..., 2] = 0.0                                                      # wall ukeire: filled on the device
    glob = np.concatenate([
        oh(g[:, G["bakaze"]], 4), oh(g[:, G["kyoku"]], 4, 1),
        np.stack([g[:, G["honba"]] / 4, g[:, G["sticks"]] / 4], -1),
        oh(g[:, G["seat_wind"]], 4), oh(g[:, G["dealer_rel"]], 4),
        np.stack([g[:, G["drawable"]] / 70, g[:, G["junme"]] / 24, (g[:, G["score_self"]] - 25000) / 10000] +
                 [g[:, G[k]] for k in ("same_turn_furiten", "south", "west", "all_last", "reaction",
                                       "target_kakan")], -1),
        oh(st["shanten_now"], 8, -1)], -1)
    names = ("shimocha", "toimen", "kamicha")
    score = np.stack([g[:, G[f"score_{n}"]] for n in names], -1)
    seat = np.stack([np.stack([g[:, G[f"riichi_{n}"]] for n in names], -1), (score - 25000) / 10000,
                     (score - g[:, G["score_self"]][:, None]) / 10000,
                     g[:, G["dealer_rel"]][:, None] == np.arange(1, 4),
                     np.stack([g[:, G[f"target_{n}"]] for n in names], -1)], -1)
    out = {"own_static": own.astype(np.float32), "glob_pre": glob.astype(np.float32), "seat5": seat.astype(np.float32)}
    if hand_rel:
        rel = np.stack([st[k] for k in ("eff_after", "improve_after", "waits_after", "waits_yaku")], -1)
        use_red = HAS_RED[None] & ~(st["shanten_after"][:, :N_KINDS] != 99)    # only the red copy held
        out["hand_rel"] = np.where(use_red[..., None, None], rel[:, np.maximum(RED_SLOT, 0)],
                                   rel[:, :N_KINDS]).astype(np.int8)
    out.update(react=react, react_hv=st["react_hv"].astype(np.float32))
    return out


def finish_decisions(pre: list[I.Prepared], rows: list[dict], inds: list, spec: InputSpec,
                     hand_rel: bool = True) -> tuple:
    """Complete the rows in place from prepare's outputs; returns (fields, after-call transitions, best discards)."""
    dps = [p.dp for p in pre]
    for p in pre:
        p.dp = None
    feats = I.finish(pre)
    calls = [(m, r, args, slots) for m, p in enumerate(pre) if bool(p.f["glob"][G["reaction"]])
             for r, args, slots in _after_call_roots(p)]
    tr = []
    if calls:                                         # the after-call transitions
        fls = analytic_features_batch([c[2] for c in calls])
        hvs = hand_value_rows_batch([(a[0], np.array(a[1], np.int8), a[7], (a[8], a[9]),
                                      pre[m].f["dora"][:34].astype(np.float64), 0, a[11], fl["cand_best_discard"])
                                     for (m, _, a, _), fl in zip(calls, fls)])
        crows, ceff = rows_of_batch(fls, [hv["hv_slot"] for hv in hvs])
        for (m, r, a, slots), fl, rws, eff in zip(calls, fls, crows, ceff):
            if spec.wait_points:                     # after a call: dama only
                rws = np.concatenate([rws, _wp(a[0], a[1], a[7], fl, a[3], (a[8], a[9]), inds[m], False)], -1)
            for s in slots:          # best discard: lowest shanten, then most unseen ukeire, then slot
                tr.append((m, r, s, rws[s], eff[s], (int(fl["shanten_after"][s]), -float(fl["ukeire_vis"][s]), s)))
    best = {}                                         # (decision, call row) -> its best discard
    for m, r, s, rws, eff, key in tr:
        if (m, r) not in best or key < best[(m, r)][0]:
            best[(m, r)] = (key, s, rws, eff)
    enc = encode_static_batch({k: np.stack([np.asarray(f[k]) for f in feats]) for k in STATIC_KEYS}, hand_rel)
    brows, beff = rows_of_batch(feats, [f["hv_slot"] for f in feats])
    for m, (f, p, row) in enumerate(zip(feats, pre, rows)):
        row.update({k: v[m] for k, v in enc.items()})
        row["rows"], row["eff_after"] = brows[m], beff[m]
        reaction = bool(f["glob"][G["reaction"]])
        if spec.wait_points:
            wp = (np.zeros((N_SLOTS, WP_F), np.float32) if reaction else
                  _wp(p.sv.hand, p.sv.reds, p.sv.melds, f, p.sv.unseen, p.winds, inds[m], True,
                      bool(row["riichi_self"])))
            row["rows"] = np.concatenate([row["rows"], wp], -1)
        react_eff = np.zeros((N_REACT, N_KINDS), bool)
        if reaction:
            react_eff[0] = f["eff_now"] > 0                                  # pass: the 13 tiles
            for c, r in zip(p.cands, p.react_rows):
                if r == 1:                                                   # daiminkan
                    h = np.asarray(p.sv.hand, np.int64).copy()
                    h[SLOT_KINDS[Candidate.decode(c).tile]] -= 3
                    react_eff[r] = eff_kinds(h, p.sv.sets - 1)
                elif r in CALL_ROWS and (m, r) in best:
                    react_eff[r] = best[(m, r)][3]
        row["react_eff"] = react_eff
        dp = dps[m]
        row["dp"] = None
        if dp is not None and int(f["shanten_now"]) <= 1 and not row["riichi_self"]:
            row["dp"] = dp
    return feats, tr, best


DEC_KEYS = ("rt", "ro", "own", "vis", "live", "drawn", "dkind", "label", "legal", "own_static", "glob_pre", "seat5",
            "hand_rel", "rows", "eff_after", "react", "react_eff", "react_hv", "hand", "melds", "riichi", "ten",
            "waits", "shan", "pay")


def collate(items: list[dict], spec: InputSpec) -> dict:
    """A numpy batch of kyoku items: ctx (B, 10), ev (B, T, 9), per decision the DEC_KEYS, transitions, DP columns."""
    T = max(len(it["ev"]) for it in items)
    ev = np.zeros((len(items), T, 9), np.int64)
    ev[:, :, 1:] = -1
    ev[:, :, 3:5] = 0
    out = {k: [] for k in DEC_KEYS}
    rb, td, trow, tslot, trows, teff, dp = [], [], [], [], [], [], []
    m0 = 0
    for b, it in enumerate(items):
        ev[b, :len(it["ev"])] = it["ev"]
        for m, d in enumerate(it["dec"]):
            for k in DEC_KEYS:
                out[k].append(d[k])
            rb.append(b)
            if d["dp"] is not None:
                dp.append((m0 + m, d["dp"]))
        for m, r, s, rws, eff in it["trans"]:
            td.append(m0 + m), trow.append(r - CALL_ROWS[0]), tslot.append(s), trows.append(rws), teff.append(eff)
        m0 += len(it["dec"])
    bt = {k: np.stack(v) for k, v in out.items()}
    bt["di"] = np.array([d.get("di", -1) for it in items for d in it["dec"]], np.int64)
    bt.update(ctx=np.stack([it["ctx"] for it in items]).astype(np.int64), ev=ev, rb=np.array(rb, np.int64),
              t_dec=np.array(td, np.int64), t_row=np.array(trow, np.int64), t_slot=np.array(tslot, np.int64),
              t_rows=np.array(trows, np.float32).reshape(-1, spec.row_f),
              t_eff=np.array(teff, bool).reshape(-1, N_KINDS))
    if bt["rows"].shape[-1] != spec.row_f:
        raise ValueError(f"the items' rows have {bt['rows'].shape[-1]} columns, {spec} takes {spec.row_f}")
    M = len(rb)
    bt["dp_rows"], bt["dp_hand"] = np.zeros((M, N_SLOTS, 56), np.float32), np.zeros((M, 4), np.float32)
    for m, args in dp:
        bt["dp_rows"][m], bt["dp_hand"][m] = dp_cols_unseen(args)
    bt["_spec"] = spec
    return bt
