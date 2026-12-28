# SPDX-License-Identifier: MIT
"""Mikiri (Miai Mahjong by nanomena) as a player on a batched ``riichienv_ext.VecEnv``.

    from mjagents import load_agent
    agent = load_agent("miai")                       # Rust encoder (miai_rs) + PyTorch network, no external engine
    actions = agent.act(env.poll())                  # Mortal-46 id per decision row (-1 on seats it does not control)
    env.step(actions, exact=agent.exact)             # the engine then plays exactly the move Mikiri chose

Per poll:

1. The event rows of every controlled (game, seat) stream are applied to that seat's encoder, which yields a frame
   (cells, legal mask) for events that change the seat's view, and the move behind every legal policy id for frames
   that offer a decision. ``miai_rs.MikiriSeats`` does this for all seats straight from the poll's arrays.
2. All frames, decision-free ones included, run through ``MikiriNet.step`` in order, batched across streams: step ``t``
   advances the ``t``-th pending frame of every stream that has one. Each stream owns one KV slot.
3. A decision row is answered from the last decision frame of its stream in that poll: argmax of the logits over the
   legal mask (as the engine's own session does), the MJAI move from the frame's table, then the entry of the row's
   engine legal list that is exactly that move (which tile copy, tsumogiri or not, which red five a call uses).
   ``exact`` holds that entry's index. A riichi is declared by the ``reach`` row; the discard that goes with it is
   stored and answered on the next row without another forward pass.
4. Our dahai / chi / pon must come back as that same event in the seat's next own event.

Moves are taken from the frame's own table, so frameless events later in a poll cannot disturb a decision.

``json=True`` runs steps 1, 3 and 4 in Python instead, over MJAI event dicts (``mjagents.stream.poll_events``) and one
``miai_rs.MikiriEncoder`` per stream: the slow, readable reference that the direct path is tested against.

``submit(poll)`` starts on a poll without waiting for the network and ``act`` finishes it; ``lane(k)`` is the agent of
another pool of games on the same network (``play_match(lanes=...)``).
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np
import torch
from mjagents.transfer import to_device_packed
from riichienv import ActionType

from mjagents.protocol import controlled_mask
from mjagents.stream import TILES, ScoreTracker, fallback, fallback_entry, kind, poll_events, poll_lists

from .model import DEFAULT_WEIGHTS, PACKAGE_DIR, MikiriNet, read_meta

AT = {name: int(getattr(ActionType, name)) for name in
      ("DISCARD", "CHI", "PON", "DAIMINKAN", "RON", "RIICHI", "TSUMO", "PASS", "ANKAN", "KAKAN", "KYUSHU_KYUHAI")}
# riichienv ActionType -> the label an engine legal entry shares with an MJAI move (see ``entry_key`` / ``move_key``)
_LABEL_OF_TYPE = {AT["DISCARD"]: "dahai", AT["CHI"]: "chi", AT["PON"]: "pon", AT["DAIMINKAN"]: "daiminkan",
                  AT["ANKAN"]: "ankan", AT["KAKAN"]: "kakan", AT["RIICHI"]: "reach", AT["RON"]: "hora",
                  AT["TSUMO"]: "hora", AT["KYUSHU_KYUHAI"]: "ryukyoku", AT["PASS"]: "none"}
NO_TILE = 255
# 136-tile id -> MJAI tile name (the red fives are 16 / 52 / 88); padding ids -> None
_RED = {16: "5mr", 52: "5pr", 88: "5sr"}
NAME136 = [_RED.get(t, TILES[t // 4]) for t in range(136)] + [None] * 120
KIND_OF_NAME = {name: kind(i) for i, name in enumerate(TILES)}
WEIGHT_FILES = {"4p": "riichi-4p-2613.safetensors", "4p-H": "riichi-4p-H-2612.safetensors"}


def resolve_weights(weights) -> tuple:
    """(path, default bot) for ``weights`` = None (``$MIAI_WEIGHTS``, else "4p") | "4p" | "4p-H" | a path. The bot is the one
    the file's release was made for."""
    path = DEFAULT_WEIGHTS if weights is None else weights
    if weights in WEIGHT_FILES:
        path = PACKAGE_DIR / "weights" / WEIGHT_FILES[weights]
    return path, "H" if "-H-" in read_meta(path).get("release", "") else "B"


def move_key(mv: dict) -> Optional[tuple]:
    """What identifies an MJAI move among a row's legal entries (None for a move type the engine has no entry for):
    a discard is its tile name and tsumogiri flag, a chi / pon the called tile plus the sorted consumed names (red fives
    distinct everywhere), a kan its tile kind, anything else its type alone."""
    t = mv.get("type")
    if t == "dahai":
        return (t, mv["pai"], bool(mv.get("tsumogiri")))
    if t in ("chi", "pon"):
        return (t, mv["pai"], tuple(sorted(mv["consumed"])))
    if t in ("daiminkan", "kakan"):
        return (t, KIND_OF_NAME[mv["pai"]])
    if t == "ankan":
        return (t, KIND_OF_NAME[mv["consumed"][0]])
    if t in ("reach", "hora", "ryukyoku", "none"):
        return (t,)
    return None


def entry_key(typ: int, tile: int, cons: list, tsumogiri) -> Optional[tuple]:
    """``move_key`` of the move that an engine legal entry stands for."""
    label = _LABEL_OF_TYPE.get(typ)
    if label is None:
        return None
    if label == "dahai":
        return (label, NAME136[tile], bool(tsumogiri))
    names = [NAME136[c] for c in cons if c != NO_TILE]
    if label in ("chi", "pon"):
        return (label, NAME136[tile], tuple(sorted(names)))
    if label in ("daiminkan", "kakan"):
        return (label, KIND_OF_NAME[NAME136[tile]])
    if label == "ankan":
        return (label, KIND_OF_NAME[names[0]]) if names else None
    return (label,)


def find_entry(mv: dict, lo: int, hi: int, lt, ltile, lcons, lts) -> Optional[int]:
    """Offset within ``[lo, hi)`` of the first legal entry that is exactly the MJAI move ``mv``, or None. Interchangeable
    copies (same tile, both plain, same tsumogiri flag) are not told apart."""
    want = move_key(mv)
    if want is None:
        return None
    for i in range(lo, hi):
        if entry_key(lt[i], ltile[i], lcons[i], lts[i]) == want:
            return i - lo
    return None


class _Stream:
    __slots__ = ("seat", "slot", "enc", "tracker", "frames", "logits", "table", "pending", "riichi", "sent", "opening",
                 "detail", "pid", "outcome")

    def __init__(self, seat, slot, enc):
        self.seat, self.slot, self.enc = seat, slot, enc
        self.tracker = ScoreTracker()
        self.frames: list = []     # pending (cells, mask, reset, acted, move table or None)
        self.logits = None         # masked logits of the last decision frame since the poll began
        self.table = None          # {policy id: move} of that frame
        self.pending: Optional[dict] = None  # the discard of the riichi we chose, until our own ``reach`` event arrives
        self.riichi: Optional[dict] = None   # that discard once released: answered on the next row
        self.sent: Optional[dict] = None     # our last dahai / chi / pon, to compare with the seat's next own event
        self.opening = False       # nothing played yet this round
        self.detail = None         # the move chosen on the stream's last decision row
        self.pid = None            # its policy id (None for a released riichi discard)
        self.outcome = None        # (value, temperature) of the last decision frame since the poll began


class _Net:
    """The weights and the GPU fast path, shared by an agent and its lanes: every lane owns a range of streams."""

    def __init__(self, net: MikiriNet, precision: str, cublas: bool):
        self.net, self.precision, self.cublas = net, precision, cublas
        self.fast, self.used, self.lanes = None, 0, 1

    def reset(self):
        self.fast, self.used, self.lanes = None, 0, 1

    def reserve(self, n: int, base: Optional[int] = None) -> int:
        """Room for ``n`` streams (more for the range at ``base`` if given): the first one's number."""
        if base is None:
            base = self.used
        elif base + n < self.used:
            raise ValueError("miai: a lane cannot grow while others play; call reset() first")
        self.used = base + n
        # the first lane makes room for all, so that the ring and its graphs are not built again for each
        room = max(self.used, n * self.lanes)
        if self.fast is None:
            from .fast import FastMikiri
            self.fast = FastMikiri(self.net, room, precision=self.precision, cublas=self.cublas)
        elif self.used > self.fast.n_streams:
            self.fast.ensure(room)
        return base


class MiaiVecEnvAgent:
    """Mikiri for the (game, seat) streams it controls. ``controlled``: bool[n_games, 4], a callable of the poll, or
    None for every seat. After ``act`` the attribute ``exact`` (int32[n_decisions]) holds, per answered row, the index
    in the row's legal list of Mikiri's exact move: pass it on as ``env.step(actions, exact=agent.exact)``.
    ``threads``: encoder threads (default 1). ``json``: the dict path (module docstring).
    ``outcome``: also run the network's value and temperature heads. ``act`` then sets ``value`` and ``temperature``
    (float32[n_decisions], NaN on rows the network was not asked about); without it both stay None."""

    name = "miai"

    def __init__(self, device=None, bot=None, weights=None, controlled=None, strict: bool = False, name: str = "miai",
                 fast: Optional[bool] = None, precision: str = "fp16", cublas: bool = False, threads: int = 1,
                 json: bool = False, east_only: bool = False, outcome: bool = False,
                 _of: Optional["MiaiVecEnvAgent"] = None):
        if _of is None:
            self.weights_path, default_bot = resolve_weights(weights)
        else:
            self.weights_path, default_bot = _of.weights_path, _of.bot
        self.name = name
        self.bot = bot or default_bot
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.outcome = bool(outcome)
        self.net = (MikiriNet.from_safetensors(self.weights_path, self.device, outcome=self.outcome) if _of is None
                    else _of.net)
        # fast: the GPU fast path with CUDA graphs (fast.py), default on CUDA; the fp32 reference step otherwise
        self.fast = (self.device.type == "cuda") if fast is None else bool(fast)
        self.precision = precision
        self.cublas = bool(cublas)    # experimental, see mjagents.cublas
        if self.cublas and not (self.fast and precision == "fp16"):
            raise ValueError("miai: cublas=True needs the fp16 GPU path")
        self._shared = _Net(self.net, precision, self.cublas) if _of is None else _of._shared
        self._root = _of is None
        self._lanes: List["MiaiVecEnvAgent"] = []
        self._base: Optional[int] = None    # its first stream on the shared network, and how many it has
        self._slots = 0
        self.threads, self.json, self.east_only = max(1, int(threads)), bool(json), bool(east_only)
        self._seats = None                  # miai_rs.MikiriSeats
        self._submitted = None
        self.controlled = controlled
        self.strict = strict
        self.exact = np.zeros(0, np.int32)
        self.value = self.temperature = None
        self._streams: Dict[tuple, _Stream] = {}
        self._cache = None
        self.stats = {"decisions": 0, "asked": 0, "forced": 0, "fallback": 0, "fallback_examples": [], "inexact": 0,
                      "no_window": 0, "kan_select": 0, "forced_disagree": 0, "forced_no_frame": 0,
                      "moves_checked": 0, "move_mismatch": 0, "mismatch_examples": [], "frames": 0, "forwards": 0,
                      "new_games": 0, "t_events": 0.0, "t_net": 0.0, "t_decide": 0.0}

    @property
    def _fast(self):
        return self._shared.fast

    def lane(self, k: int):
        """The agent for another VecEnv (pool ``k`` >= 1 of games) that takes turns with this one on the same network;
        lane 0 is this agent. Each has its own games and ``stats``."""
        while len(self._lanes) < k:
            self._lanes.append(MiaiVecEnvAgent(self.device, self.bot, controlled=None, strict=self.strict, name=self.name,
                                               fast=self.fast, precision=self.precision, cublas=self.cublas,
                                               threads=self.threads, json=self.json, east_only=self.east_only,
                                               outcome=self.outcome, _of=self))
        return self._lanes[k - 1] if k else self

    # -- streams --------------------------------------------------------------------------------------------------
    def _ensure_cache(self, n_slots: int):
        if self.fast:
            if self._base is None or n_slots > self._slots:
                self._base, self._slots = self._shared.reserve(n_slots, self._base), n_slots
            return
        old = self._cache
        if old is not None and old.n_streams >= n_slots:
            return
        new = self.net.new_cache(n_slots)
        if old is not None:    # grown: carry the running streams over
            for dst, src in zip(new.kv, old.kv):
                dst[:, :old.n_streams] = src
            new.pos[:old.n_streams] = old.pos
        self._cache = new

    def _verify_sent(self, st: _Stream, evs: List[dict]):
        """Our last dahai / chi / pon must reappear unchanged as the seat's next own event (riichi bookkeeping events
        aside). A call that a higher-priority call preempted shows up as another event type and is not counted."""
        opening = st.opening
        for e in evs:
            if e["type"] == "start_kyoku":
                st.opening = True
            elif e.get("actor") == st.seat and e["type"] not in ("tsumo", "reach", "reach_accepted"):
                st.opening = False
        sent = st.sent
        if sent is None:
            return
        own = next((e for e in evs if e.get("actor") == st.seat and e["type"] not in ("reach", "reach_accepted")), None)
        if own is None:
            return    # nothing from this seat yet
        st.sent = None
        if own["type"] != sent["type"]:
            return
        self.stats["moves_checked"] += 1
        if opening and sent.get("tsumogiri"):    # Mahjong Soul's rule shows the dealer's drawn tile as tedashi here
            own = {**own, "tsumogiri": True}
        if move_key(own) != move_key(sent):
            self.stats["move_mismatch"] += 1
            if len(self.stats["mismatch_examples"]) < 10:
                self.stats["mismatch_examples"].append({"sent": sent, "event": own})
            if self.strict:
                raise RuntimeError(f"miai: the engine played {own} after we sent {sent}")

    @staticmethod
    def _feed_all(batch: List[tuple]):
        """Apply each stream's MJAI events to its encoder (all streams in one Rust call, see
        ``miai_rs.apply_batch``) and queue the frames they produce. Our own ``reach`` after a riichi choice releases the
        stored discard."""
        import miai_rs
        if not batch:
            return
        res = miai_rs.apply_batch([st.enc for st, _ in batch], [evs for _, evs in batch])
        for (st, evs), out in zip(batch, res):
            for ev, (fr, reset) in zip(evs, out):
                if st.pending is not None and ev["type"] == "reach" and ev["actor"] == st.seat:
                    st.riichi, st.pending = st.pending, None
                if reset:
                    st.pending = None
                if fr is not None:
                    st.pending = None    # the seat moved on without our riichi (it would have shown up as its own reach)
                    st.frames.append((fr.cells, fr.mask, fr.reset, fr.acted, dict(fr.actions) if fr.acted else None))

    @staticmethod
    def _pick(st: _Stream) -> Optional[dict]:
        """Mikiri's MJAI move for the stream's current decision, or None when its poll held no decision frame."""
        mv, st.pid = None, None
        if st.riichi is not None:    # the discard that goes with our riichi: nothing to compute
            mv, st.riichi = st.riichi, None
        elif st.logits is not None:
            st.pid = int(np.argmax(st.logits))
            mv = st.table[st.pid]
            if mv["type"] == "reach_dahai":
                st.pending = {"type": "dahai", "actor": st.seat, "pai": mv["pai"], "tsumogiri": mv["tsumogiri"]}
                mv = {"type": "reach", "actor": st.seat}
        st.logits = None
        st.detail = mv
        return mv

    def _joined(self, out):
        """A network step's result as one tensor: the logits, with ``outcome`` followed by value and temperature."""
        if not self.outcome:
            return out
        logits, o = out
        return torch.cat((logits, o.value[:, None], o.temperature[:, None]), 1)

    # -- protocol -------------------------------------------------------------------------------------------------
    def submit(self, poll):
        """Start on a poll without waiting for the network; ``act`` with the same poll then finishes it."""
        if self._submitted is not None:
            raise RuntimeError("submit() again before act()")
        if "leg_offsets" not in poll:
            raise RuntimeError("the poll has no legal lists (leg_offsets): this riichienv_ext is too old")
        n_games = len(poll["new_game"])
        ctrl = controlled_mask(self, poll)
        if ctrl is None:
            ctrl = np.ones((n_games, 4), bool)
        self._ensure_cache(4 * n_games)
        self.stats["new_games"] += int(np.count_nonzero(ctrl[np.asarray(poll["new_game"], bool)]))
        if self.json:
            self._submit_json(poll, ctrl)
            self._submitted = poll, ctrl, None
        else:
            self._submitted = poll, ctrl, self._submit_seats(poll, ctrl)

    def act(self, poll) -> np.ndarray:
        """int16[n_decisions]: the Mortal-46 id of Mikiri's move per controlled row, -1 elsewhere; ``self.exact`` gets
        the legal-list index of the exact move on every answered row (-1 elsewhere)."""
        if self._submitted is None:
            self.submit(poll)
        (submitted, ctrl, result), self._submitted = self._submitted, None
        if submitted is not poll:
            raise RuntimeError("act() got another poll than submit()")
        if not self.json:
            return self._act_seats(poll, result)
        n = int(poll["n_decisions"])
        out = np.full(n, -1, np.int16)
        if self.outcome:
            self.value, self.temperature = np.full((2, n), np.nan, np.float32)
        self.exact = np.full(n, -1, np.int32)
        if n:
            t0 = time.perf_counter()
            self._decide(poll, ctrl, out)
            self.stats["t_decide"] += time.perf_counter() - t0
        return out

    __call__ = act

    # -- the direct path ------------------------------------------------------------------------------------------
    def _submit_seats(self, poll, ctrl):
        """Events -> frames -> network steps; returns the decision frames' logits (host tensor, event or None) and, with
        ``outcome``, the row among them of every stream's last one (-1: none)."""
        n_games, stats = len(poll["new_game"]), self.stats
        t0 = time.perf_counter()
        if self._seats is None:
            import miai_rs
            self._seats = miai_rs.MikiriSeats(n_games, self.bot, self.threads, self.east_only)
        elif self._seats.games != n_games:
            raise ValueError(f"miai: a poll of {n_games} games after {self._seats.games}; call reset() between VecEnvs")
        rows, steps, checked, bad = self._seats.observe(poll, np.ascontiguousarray(ctrl).reshape(-1))
        stats["moves_checked"] += checked
        for k, sent, played in bad:
            stats["move_mismatch"] += 1
            if len(stats["mismatch_examples"]) < 10:
                stats["mismatch_examples"].append({"sent": sent, "event": played})
            if self.strict:
                raise RuntimeError(f"miai: the engine played {played} after we sent {sent}")
        K, S, A = self.net.spec["keys"], self.net.spec["slots"], self.net.spec["actions"]
        # one block (4-byte, then 2-byte, then byte columns): one copy to the GPU for the whole poll
        ends = np.cumsum([4 * rows, 2 * K * S * rows, A * rows, rows]).tolist()
        host = torch.empty(ends[-1], dtype=torch.uint8, pin_memory=self.fast and self.device.type == "cuda")
        def columns(t):
            return (t[:ends[0]].view(torch.int32), t[ends[0]:ends[1]].view(torch.int16).view(rows, K, S),
                    t[ends[1]:ends[2]].view(rows, A), t[ends[2]:])
        idx, cells, mask, reset = columns(host)
        self._seats.write(cells.numpy(), mask.numpy(), idx.numpy(), reset.numpy())
        t1 = time.perf_counter()
        stats["t_events"] += t1 - t0
        stats["frames"] += rows
        stats["forwards"] += len(steps)
        out = self._run_steps(host, columns, steps) if rows else (torch.empty(0, A + 2 * self.outcome), None)
        stats["t_net"] += time.perf_counter() - t1
        if not self.outcome:
            return (*out, None)
        last = np.full(4 * n_games, -1)
        streams = np.concatenate([idx[at:at + acted].numpy() for at, _, acted in steps] or [idx.numpy()])
        last[streams] = np.arange(len(streams))    # (a stream's later frame wins)
        return (*out, last)

    def _run_steps(self, host, columns, steps):
        keep = []
        if self.fast:
            idx, cells, mask, reset = columns(host.to(self._fast.dev, non_blocking=True))
            if self._base:
                idx = idx + self._base
            for at, n, acted in steps:
                e = at + n
                lg = self._joined(self._fast.step(cells[at:e], idx[at:e], reset[at:e], mask[at:e], n_out=acted))
                if acted:
                    keep.append(lg.clone())
        else:
            idx, cells, mask, reset = columns(host)
            for at, n, acted in steps:
                e = at + n
                lg = self._joined(self.net.step(cells[at:e].long(), self._cache, idx[at:e].long(), reset[at:e].bool(),
                                                mask[at:e]))
                if acted:
                    keep.append(lg[:acted])
        if not keep:
            return torch.empty(0, self.net.spec["actions"] + 2 * self.outcome), None
        lg = torch.cat(keep).float()
        if lg.device.type != "cuda":
            return lg.cpu(), None
        out = torch.empty(lg.shape, pin_memory=True)
        out.copy_(lg, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        return out, done

    def _act_seats(self, poll, submitted):
        logits, done, last = submitted
        stats = self.stats
        t0 = time.perf_counter()
        if done is not None:
            done.synchronize()
        t1 = time.perf_counter()
        stats["t_net"] += t1 - t0
        if self.outcome:
            rows = last[4 * np.asarray(poll["game_idx"], np.int64) + np.asarray(poll["seat"], np.int64)]
            o = np.full((2, len(rows)), np.nan, np.float32)
            o[:, rows >= 0] = logits[rows[rows >= 0], -2:].numpy().T
            self.value, self.temperature = o
            logits = logits[:, :-2].contiguous()
        out, self.exact, problems, counts = self._seats.decide(poll, logits.numpy())
        for k, v in counts.items():
            stats[k] += v
        for i, kan_select, mv in problems:
            g, s, mask = int(poll["game_idx"][i]), int(poll["seat"][i]), int(poll["mask"][i])
            if kan_select:    # exact answers are expected to make the engine skip the kan-select stage
                if self.strict:
                    raise RuntimeError(f"miai: kan-select row for game {g} seat {s}")
                out[i] = fallback(mask, True)
                continue
            lo, hi = poll["leg_offsets"][i:i + 2].tolist()
            legal = list(zip(*(poll[k][lo:hi].tolist() for k in ("leg_type", "leg_tile", "leg_tsumogiri"))))
            out[i], self.exact[i] = self._fall_back(i, g, s, mv, legal, poll["leg_idx"][lo:hi].tolist())
        stats["t_decide"] += time.perf_counter() - t1
        return out

    def _fall_back(self, row, game, seat, mv, legal, lidx):
        """(id, legal index) for a row whose move ``mv`` (None: no decision frame) has no engine entry."""
        stats = self.stats
        stats["fallback"] += 1
        if len(stats["fallback_examples"]) < 20:
            stats["fallback_examples"].append({"row": row, "game": game, "seat": seat, "move": mv, "legal": legal})
        if self.strict:
            raise RuntimeError(f"miai: no engine action for {mv} at game {game} seat {seat}")
        e = fallback_entry(lidx, [x[2] for x in legal])
        return lidx[e], e

    # -- the dict path (json=True) --------------------------------------------------------------------------------
    def _submit_json(self, poll, ctrl):
        import miai_rs
        stats = self.stats
        for st in self._streams.values():    # a decision never carries over from an earlier poll
            st.logits = st.table = st.outcome = None
        fresh = poll["new_game"].tolist()
        t0 = time.perf_counter()
        lists = poll_lists(poll)
        batch: List[tuple] = []
        for g, s in zip(*np.nonzero(ctrl)):
            g, s = int(g), int(s)
            st = self._streams.get((g, s))
            if st is None or fresh[g]:
                st = self._streams[(g, s)] = _Stream(s, (self._base or 0) + 4 * g + s,
                                                       miai_rs.MikiriEncoder(s, self.bot, self.east_only))
            evs = poll_events(poll, 4 * g + s, lists, st.tracker)
            if evs:
                self._verify_sent(st, evs)
                batch.append((st, evs))
        self._feed_all(batch)
        touched = [st for st, _ in batch if st.frames]
        stats["t_events"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        self._forward(touched)
        stats["t_net"] += time.perf_counter() - t0

    def _forward(self, touched: List[_Stream]):
        """Run every pending frame of ``touched`` through the network in order. The logits and move table of a stream's
        last decision frame are kept."""
        depth, A = max((len(st.frames) for st in touched), default=0), self.net.spec["actions"]
        if self.fast:
            return self._forward_fast(touched, depth)
        for t in range(depth):
            grp = [st for st in touched if len(st.frames) > t]
            frames = [st.frames[t] for st in grp]
            cells = torch.from_numpy(np.stack([f[0] for f in frames]).astype(np.int64))
            mask = torch.from_numpy(np.stack([f[1] for f in frames]))
            reset = torch.tensor([f[2] for f in frames])
            lg = self._joined(self.net.step(cells, self._cache, torch.tensor([st.slot for st in grp]), reset, mask))
            self.stats["forwards"] += 1
            self.stats["frames"] += len(grp)
            acted = [j for j, f in enumerate(frames) if f[3]]
            if acted:
                rows = lg[acted].cpu().numpy()
                for j, row in zip(acted, rows):
                    grp[j].logits, grp[j].outcome, grp[j].table = row[:A], row[A:], frames[j][4]
        for st in touched:
            st.frames = []

    def _forward_fast(self, touched: List[_Stream], depth: int):
        """``_forward`` on ``FastMikiri``: the steps queue on the GPU and the decision logits come back in one copy."""
        fm, A = self._fast, self.net.spec["actions"]
        keep = []    # (streams, frames, logits rows on the device)
        for t in range(depth):
            grp = [st for st in touched if len(st.frames) > t]
            grp.sort(key=lambda st: not st.frames[t][3])   # decision frames first: only those rows get logits
            frames = [st.frames[t] for st in grp]
            n_acted = sum(1 for f in frames if f[3])
            cells = torch.from_numpy(np.stack([f[0] for f in frames]).astype(np.int16))   # ids < 1451: int16 is exact
            mask = torch.from_numpy(np.stack([f[1] for f in frames]))
            reset = torch.tensor([f[2] for f in frames])
            idx = torch.tensor([st.slot for st in grp], dtype=torch.int32)
            cells, idx, reset, mask = to_device_packed([cells, idx, reset, mask], fm.dev)   # one copy
            lg = self._joined(fm.step(cells, idx, reset, mask, n_out=n_acted))
            self.stats["forwards"] += 1
            self.stats["frames"] += len(grp)
            if n_acted:
                keep.append((grp[:n_acted], frames[:n_acted], lg.clone()))
        if keep:
            rows = torch.cat([k[2] for k in keep]).cpu().numpy()
            r = 0
            for sts, frs, _ in keep:    # in step order, so a stream keeps its last decision frame
                for st, fr in zip(sts, frs):
                    st.logits, st.outcome, st.table = rows[r, :A], rows[r, A:], fr[4]
                    r += 1
        for st in touched:
            st.frames = []

    def _decide(self, poll, ctrl, out):
        stats = self.stats
        gi, se = poll["game_idx"].tolist(), poll["seat"].tolist()
        masks, ksel = poll["mask"].tolist(), poll["kan_select"].tolist()
        bounds = poll["leg_offsets"].tolist()
        lt, ltile = poll["leg_type"].tolist(), poll["leg_tile"].tolist()
        lcons, lts = poll["leg_consumed"].tolist(), poll["leg_tsumogiri"].tolist()
        lidx = poll["leg_idx"].tolist()
        for i in range(int(poll["n_decisions"])):
            g, s = gi[i], se[i]
            if not ctrl[g, s]:
                continue
            stats["decisions"] += 1
            if ksel[i]:    # exact answers are expected to make the engine skip the kan-select stage
                stats["kan_select"] += 1
                if self.strict:
                    raise RuntimeError(f"miai: kan-select row for game {g} seat {s}")
                out[i] = fallback(masks[i], True)
                continue
            st = self._streams[(g, s)]
            lo, hi = bounds[i], bounds[i + 1]
            if self.outcome and st.outcome is not None:
                self.value[i], self.temperature[i] = st.outcome
            mv = self._pick(st)
            e = None if mv is None else find_entry(mv, lo, hi, lt, ltile, lcons, lts)
            if hi - lo == 1:    # a single legal action: nothing to choose, but the pick keeps the stream in step
                stats["forced"] += 1
                if mv is None:
                    stats["forced_no_frame"] += 1
                elif e != 0:
                    stats["forced_disagree"] += 1
                elif mv["type"] in ("dahai", "chi", "pon"):
                    st.sent = mv
                out[i], self.exact[i] = lidx[lo], 0
                continue
            stats["asked"] += 1
            if mv is None:
                stats["no_window"] += 1
            elif e is None:
                stats["inexact"] += 1
            if e is None:
                legal = [(lt[j], ltile[j], lts[j]) for j in range(lo, hi)]
                _, e = self._fall_back(i, g, s, mv, legal, lidx[lo:hi])
            elif mv["type"] in ("dahai", "chi", "pon"):
                st.sent = mv
            out[i], self.exact[i] = lidx[lo + e], e

    def reset(self):
        """Forget every stream (the next poll may come from a different VecEnv), those of the lanes too. ``play_match`` resets
        an agent, then each of its lanes in play (which tells how many share the network)."""
        self._forget()
        if self._root:
            for a in self._lanes:
                a._forget()
            self._shared.reset()
        else:
            self._shared.lanes += 1

    def _forget(self):
        self._streams.clear()
        self._cache = None
        self._seats = self._submitted = None
        self._base, self._slots = None, 0

    def close(self):
        self.reset()
