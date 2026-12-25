# SPDX-License-Identifier: MIT
"""Batched policy agent for Model S (`mjagents_model_s.model.MahjongModel`) inside `riichienv_ext.VecEnv`.

Protocol (``mjagents.protocol``): ``act(poll) -> int16[n_decisions]``, ``-1`` for rows the agent
does not control. ``controlled`` is ``None`` (all seats), a ``bool[n_games, 4]`` mask or ``callable(poll) -> mask``.

How the token stream reaches the model
--------------------------------------
``poll()`` does not carry token fields. They come from ``riichienv_ext.LiveTokenizer`` (one tokenizer per
(game, seat), driven by ``VecEnv.poll(omniscient=True)``): ``observe(poll)`` returns the position of every pending
decision and ``tokens(game, seat, max_len)`` rebuilds the *full prefix* of a seat's stream. Round-format agents with
``kv_cache=True`` (the self-play path) skip that: one ``LiveTokenizer.export_packed`` call per poll writes only the
unprocessed suffix of every stream, already packed, into a pinned host buffer that goes to the GPU in one copy (see
``_decide_round_cached``). The live tokenizer must see every poll and the final
merged answers, so the agent needs two calls per step::

    p = env.poll(omniscient=True)        # ModelAgent.needs_omniscient = True
    a = agent.act(p)                     # observe + answer own rows (others -1)
    ... merge with the other agents' answers ...
    agent.commit(actions)                # the array given to env.step (LiveTokenizer.set_actions)
    env.step(actions)

``mjagents.play_match`` does exactly that.

Action mapping: the policy head has the 46 Mortal actions (0-33 discard, 34-36 red-five discard, 37 riichi, 38-40 chi,
41 pon, 42 kan, 43 win, 44 kyuushu, 45 pass), identical to the ``VecEnv.step`` action ids. A kan-select decision
(``poll["kan_select"]`` row, mask bits 0-33) is answered with the tile type 0-33 from the 34-way kan-select head.
Illegal actions are masked with the engine's ``poll["mask"]`` (``-inf``), forced decisions (one legal action) are
answered without the model.

Round-format checkpoints (``model.format = "round"``)
----------------------------------------------------
The model was trained on one round per sequence (``ROUND_START, SEAT x4, DORA, ...``), so the agent runs
``LiveTokenizer(format="round")`` and feeds only the current round: the slice ``[round_offsets[-2], end)`` of the
seat's stream, with the decision position shifted into it. Instead of one 46-way policy the model has factored heads
(``mjagents_model_s.model.actions``); the engine mask is split into their legal sets with ``head_legal`` and the outputs are
converted back to a Mortal-46 action:

* kan-select row -> ``kan_select`` (34 tile types);
* response row (pass legal) -> ``response`` (pass / chi low / mid / high / pon / daiminkan / ron) -> ``response_flat``;
* turn row -> ``turn_action`` when the mask offers more than discards (discard / riichi / tsumo / kan / kyuushu), then
  for a discard the ``discard`` head (34 types). A 5 whose red and normal copies are both legal uses the
  ``discard_copy`` red bit of that suit (logit > 0, or a Bernoulli draw when sampling); when only one copy is legal,
  that copy. The tsumogiri bit and ``call_red`` are not used (the engine picks the physical copy).

With ``kv_cache=True`` the cache is kept per (game, seat) inside a round and dropped when a new round starts
(the round start plays the role of ``pos_shift``).
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn

from . import pick as P
from .graph_runner import CompiledForward, GraphRunner, compile_options
from ._tokens import TOKEN_FIELDS, collate_packed, collate_pretrain
from .model import actions as A
from .model.config import ModelConfig, preset
from .model.kv_cache import KVCache, PackedPlan
from .model.stage import TOKEN_SECTIONS, HostStage
from .model.model import MahjongModel
from .model.packed import PackedNet
from safetensors.torch import load_file

DEFAULT_MAX_LEN = 2048


def resolve_checkpoint(path):
    """(weights file, config dict) of an exported Model S checkpoint: a directory with ``config.json`` and
    ``model.safetensors``, or the ``model.safetensors`` file inside one. (Training checkpoints and run directories are not
    read here: export them first.)"""
    p = Path(path)
    d = p if p.is_dir() else p.parent
    w = d / "model.safetensors" if p.is_dir() else p
    if not (d / "config.json").is_file():
        raise FileNotFoundError(f"no config.json in {d}")
    if not w.is_file():
        raise FileNotFoundError(f"no model.safetensors in {d}")
    return w, json.loads((d / "config.json").read_text())


def model_config_from_json(cfg: dict) -> ModelConfig:
    """`config.json` is either the trainer's full config (``model`` section = preset + overrides, ``moe.balance``) or a
    flat ``ModelConfig`` dict."""
    if "model" in cfg:
        m = dict(cfg["model"])
        m.setdefault("moe_balance", cfg.get("moe", {}).get("balance", "loss"))
        return preset(m.pop("preset"), **m) if "preset" in m else ModelConfig(**m)
    if "d_model" in cfg:
        return ModelConfig(**cfg)
    raise ValueError("config.json has neither a 'model' section nor ModelConfig fields")


def load_model(checkpoint, device="cpu"):
    """(model in eval mode, ModelConfig, trainer config dict) from a safetensors checkpoint (see docs/checkpoints.md)."""
    resolved, raw = resolve_checkpoint(checkpoint)
    mcfg = model_config_from_json(raw)
    if mcfg.format not in ("game", "round"):
        raise NotImplementedError(f"{checkpoint}: unknown model.format={mcfg.format!r}")
    sd = load_file(str(resolved))
    sd = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}
    model = MahjongModel(mcfg)
    model.load_state_dict(sd)
    return model.to(device).eval(), mcfg, raw


class _KVState:
    """Which positions of every stream (id = game * 4 + seat) a ``KVCache`` holds, and the stream's cache row.

    ``shift[id]`` is the round start of the cached positions (-1: nothing), ``len[id]`` their number (the first ``len``
    positions of the round), ``row[id]`` the cache row (-1: none yet; rows are handed out from ``first_row``)."""

    def __init__(self, cache, first_row=0):
        self.cache, self.first_row, self.next = cache, first_row, first_row
        self.shift = self.len = self.row = np.zeros(0, np.int64)

    def grow(self, n):
        if len(self.shift) < n:
            for name, fill in (("shift", -1), ("len", 0), ("row", -1)):
                old = getattr(self, name)
                new = np.full(n, fill, np.int64)
                new[:len(old)] = old
                setattr(self, name, new)

    def invalidate(self):
        self.shift[:] = -1

    def reset(self):
        self.invalidate()
        self.row[:] = -1
        self.next = self.first_row

    def prepare(self, sid, shift, stop):
        """(first position to compute, cache row) of streams `sid` whose round starts at `shift` and whose decision
        needs positions < `stop`; assigns cache rows to new streams."""
        start = np.where((self.shift[sid] == shift) & (self.len[sid] < stop), self.len[sid], 0)
        row = self.row[sid]
        new = row < 0
        if new.any():
            row[new] = self.next + np.arange(int(new.sum()))
            self.row[sid[new]] = row[new]
            self.next += int(new.sum())
        return start, row

    def commit(self, sid, shift, valid):
        self.shift[sid] = shift
        self.len[sid] = valid


class LiveFeed:
    """`riichienv_ext.LiveTokenizer` plus the ordering contract: ``observe(poll)`` once per poll (idempotent for the same
    poll object), ``commit(actions)`` once per poll before the next ``observe``."""

    def __init__(self, aux=False, rule_flags=0, fmt="game"):
        self.aux, self.rule_flags, self.fmt = aux, rule_flags, fmt
        self.live = None
        self.pos = np.zeros(0, np.int32)
        self._poll_id = None
        self._open = False

    def observe(self, poll):
        if self._poll_id is poll:
            return self.pos
        if "om_ev_offsets" not in poll:
            raise ValueError("ModelAgent needs VecEnv.poll(omniscient=True)")
        if self._open:
            raise RuntimeError("previous poll's actions were never committed (call agent.commit(actions) with the "
                               "array passed to VecEnv.step before the next poll)")
        if self.live is None:
            import riichienv_ext as X
            kw = {} if self.fmt == "game" else {"format": self.fmt}
            self.live = X.LiveTokenizer(len(poll["new_game"]), aux=self.aux, rule_flags=self.rule_flags,
                                        omniscient=False, **kw)
        self.pos = self.live.observe(poll)
        self._poll_id, self._open = poll, True
        return self.pos

    def commit(self, actions):
        if self._open:
            self.live.set_actions(np.ascontiguousarray(actions, dtype=np.int16))
            self._open = False


class _Precision:
    def __init__(self, device_type, dtype, tf32):
        self.ac = torch.autocast(device_type, dtype=dtype, enabled=dtype is not None)
        self.tf32 = tf32

    def __enter__(self):
        self.prev = torch.backends.cuda.matmul.allow_tf32
        if self.tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
        return self.ac.__enter__()

    def __exit__(self, *exc):
        torch.backends.cuda.matmul.allow_tf32 = self.prev
        return self.ac.__exit__(*exc)


class ModelAgent:
    """Our policy head as an arena agent. See the module docstring for the protocol.

    checkpoint   run dir (best export), export dir, checkpoint dir or model.safetensors; ModelConfig is read from the
                 neighbouring config.json.
    greedy       argmax of the masked logits; otherwise sample from softmax(logits / (temperature or 1)).
                 A ``temperature`` given with ``greedy=True`` is ignored (greedy wins).
    batch_size   max sequences per forward pass (uncached: length-sorted, so padding stays small).
    amp          "fp16" (default on CUDA: autocast, fp16 matrix math) | "tf32" (fp32 activations, TF32 tensor-core
                 GEMMs) | None (fp32) | "bf16" (kept for training tools; flips ~0.25% of greedy discards against fp32,
                 against ~0.04% for fp16: ``mjagents/bench/agree.py``).
    controlled   None | bool[n_games, 4] | callable(poll) -> bool[n_games, 4].
    max_len      token cap of the exported prefix (earliest rounds are dropped); default: the training ``data.max_len``.
                 Only the reference paths (fast=False, game format, no kv cache) use it: the fast path exports the current
                 round only (``cache_len`` / the variable fallback bound it instead).
    kv_cache     reuse attention for dense eager inference: only the unprocessed suffix of every stream is run, the suffixes
                 of up to ``batch_size`` streams and ``max_tokens`` tokens (default 16 x batch_size) packed into one
                 sequence without padding.
    compile      run the model through ``torch.compile`` (off by default): True, the name of a backend, or a dict of its
                 keywords, e.g. ``{"mode": "max-autotune-no-cudagraphs"}``. With kv_cache it applies to the static-shape
                 forward (needs ``graphs``): every batch shape is compiled when it first comes up (some seconds to a
                 minute each, ~15 shapes in a 256-game run), or all at once with ``{"dynamic": true}``. The default
                 backend needs Triton on CUDA (Linux).
    fast         round format + kv_cache: batched Rust export and device-side sampling (default); False runs the
                 per-row reference path (``tokens()`` per decision, ``collate_packed``), which picks identically.
    graphs       fast path forward: "cuda" = static-shape forward + pick replayed as CUDA graphs (``graph_runner``),
                 "static" = the same static shapes run one by one (CPU tests, graph reference), None = variable-shape
                 ``PackedPlan`` forward; "auto" = "cuda" on a CUDA device with kv_cache + fast, else None. A round longer
                 than ``cache_len`` positions falls back to the variable path for its streams. ``graph_rows`` is the
                 query slots (tokens) per attention row.
    packed       the static-shape forward runs ``model.packed.PackedNet`` (same function, fewer small operations; not for
                 bf16); False: the modules of ``MahjongModel``.
    """

    needs_omniscient = True
    # (checkpoint, device) -> (model, ModelConfig, config dict); training tools swap in a loader for run dirs
    loader = staticmethod(lambda checkpoint, device: load_model(checkpoint, device))

    def __init__(self, checkpoint, device: Optional[str] = None, greedy: bool = True, temperature: Optional[float] = None,
                 batch_size: int = 64, amp: Optional[str] = "fp16", controlled=None, seed: int = 0,
                 max_len: Optional[int] = None, compile=False, skip_forced: bool = True, name: str = "ours",
                 kv_cache: bool = False, max_tokens: Optional[int] = None, fast: bool = True,
                 graphs: Optional[str] = "auto", cache_len: int = 192, graph_rows: int = 8,
                 packed: bool = True):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.mcfg, self.raw_config = self.loader(checkpoint, self.device)
        self.round = self.mcfg.format == "round"
        self.checkpoint = str(checkpoint)
        at = Path(checkpoint)
        at = at / "model.safetensors" if at.is_dir() else at
        self.weights_path = at if at.is_file() else None      # (None: a run dir, which only the training loader reads)
        self.name = name
        self.greedy, self.temperature = greedy, temperature
        if temperature is not None and temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.batch_size = int(batch_size)
        self.tf32 = amp == "tf32"
        if amp in (None, "none", "fp32", "tf32"):
            self.amp_dtype = None
        elif amp in ("bf16", "fp16"):
            self.amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[amp]
        else:
            raise ValueError(f"amp must be None, 'tf32', 'fp16' or 'bf16', got {amp!r}")
        if self.device.type != "cuda" and amp in ("fp16", "tf32"):   # CPU: no fp16 / TF32 tensor cores
            self.amp_dtype, self.tf32 = None, False
        self.controlled = controlled
        self.skip_forced = skip_forced
        self.max_len = int(max_len or self.raw_config.get("data", {}).get("max_len", DEFAULT_MAX_LEN))
        if kv_cache and self.mcfg.moe:
            raise ValueError("KV caching requires a dense checkpoint")
        compiling = compile_options(compile)
        if max_tokens is not None and max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        self.max_tokens = int(16 * self.batch_size if max_tokens is None else max_tokens)  # suffix tokens per packed forward (kv_cache)
        self._kv_cache = KVCache(self.model.backbone.n_layers) if kv_cache else None  # (graphs: replaced by a fixed one)
        self._kv_rows = {}   # (game, seat) -> cache row                          (game format / reference path)
        self._kv_valid = {}  # (game, seat) -> (pos_shift, number of cached positions)
        self.fast = bool(fast) and self.round and kv_cache
        # fast path, per stream id = game * 4 + seat: round start of the cached positions (-1: nothing cached), their
        # number, and the cache row (-1: none yet)
        if graphs == "auto":
            graphs = None if not self.fast else "cuda" if self.device.type == "cuda" else "static" if compiling is not None else None
        if graphs not in (None, "cuda", "static") or (graphs and not self.fast):
            raise ValueError(f"graphs={graphs!r} needs the fast path (round format, kv_cache) and must be None, 'cuda' or 'static'")
        if kv_cache and compiling is not None and not graphs:
            raise ValueError("compile with kv_cache needs the static-shape forward (fast=True, graphs 'cuda' or 'static')")
        self.graphs, self.cache_len, self.graph_rows = graphs, int(cache_len), int(graph_rows)
        # bf16 / fp16 autocast re-casts every fp32 Linear weight on every forward (about 1 ms of a self-play poll on the
        # GPU): the fast path runs a copy whose Linear weights are in the autocast dtype already (the same rounding, so
        # bit-identical results)
        self._shadow = None
        if self.fast and self.amp_dtype is not None and self.device.type == "cuda":
            self._shadow = copy.deepcopy(self.model)
            for m in self._shadow.modules():
                if isinstance(m, nn.Linear):
                    m.to(self.amp_dtype)
        # the static-shape forward runs the folded network (model/packed.py) where it applies; bf16 is too coarse for its
        # residual stream
        self._packed = None
        if graphs and packed and self.amp_dtype != torch.bfloat16 and PackedNet.supports(self.mcfg):
            self._packed = PackedNet(self.model, self.amp_dtype or torch.float32)
        self._kv = _KVState(self._kv_cache, 1 if graphs else 0) if self.fast else None   # graph cache (row 0 = scratch) / variable cache
        self._kv_big = _KVState(KVCache(self.model.backbone.n_layers)) if graphs else None  # rounds longer than cache_len
        self._runner = None
        self._stage = None
        self._fwd, self._compiled = self.model, None
        if compiling is not None:
            if graphs:
                self._compiled = CompiledForward(self.static_model, compiling)      # shared by all lanes
            else:
                self._fwd = torch.compile(self.model, **{"dynamic": True, **compiling})
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.feed = LiveFeed(fmt=self.mcfg.format)
        self._track_rows = False  # subclasses: tag every model sample with its poll row (``dec_row``)
        self._want_logp = False   # subclasses: ``_store_logp`` wants behaviour log-probs of the picked rows
        self._lanes = {}
        self._begun = None        # (poll, answers so far, how to finish them) of ``submit``
        self.stats = {"decisions": 0, "forced": 0, "model_rows": 0, "forward_batches": 0, "kan_select": 0,
                      "t_tokens": 0.0, "t_model": 0.0, "t_total": 0.0}

    def precision(self):
        """Context for a forward pass: the autocast dtype, or TF32 matmuls (restored on exit)."""
        return _Precision(self.device.type, self.amp_dtype, self.tf32)

    # -- protocol ----------------------------------------------------------------------------------------------
    def reset(self) -> None:
        """Forget all stream state (live tokenizer, KV cache), the lanes' too: the next poll may come from a different ``VecEnv``."""
        self.feed = LiveFeed(fmt=self.mcfg.format)
        self._begun = None
        self._kv_rows.clear()
        self._kv_valid.clear()
        for st in (self._kv, self._kv_big):
            if st is not None:
                st.reset()
        for a in self._lanes.values():
            a.reset()

    @property
    def infer_model(self):
        """The module the fast path runs: ``self.model`` or its shadow copy with bf16 / fp16 Linear weights (see ``refresh_inference_model``)."""
        return self._shadow if self._shadow is not None else self.model

    @property
    def static_model(self):
        """What the static-shape forward (``graph_runner``) runs: the folded ``PackedNet``, or ``infer_model``."""
        return self._packed if self._packed is not None else self.infer_model

    @torch.no_grad()
    def refresh_inference_model(self) -> None:
        """Copy the weights of ``self.model`` into the shadow copy in place (CUDA graphs keep their addresses). Call after
        changing ``self.model``'s parameters."""
        if self._shadow is not None:
            for ps, pm in zip(self._shadow.parameters(), self.model.parameters(), strict=True):
                ps.copy_(pm)
        if self._packed is not None:
            self._packed.refresh(self.model)

    def invalidate_cache(self) -> None:
        """Forget which positions of every stream are cached (the next decision of each stream recomputes its round)."""
        self._kv_valid.clear()
        for st in (self._kv, self._kv_big):
            if st is not None:
                st.invalidate()
        for a in self._lanes.values():
            a.invalidate_cache()

    def lane(self, k):
        """The agent of pool ``k`` of the games (0: this one), for several ``VecEnv``s that take turns: same weights and
        settings, its own streams, KV cache, graphs and sampling. See ``submit``."""
        if k == 0:
            return self
        if not self.fast:
            raise ValueError("lanes need the fast path (round format, kv_cache)")
        if k not in self._lanes:
            a = self._lanes[k] = copy.copy(self)
            a._lanes, a._begun, a._runner, a._stage = {}, None, None, None
            a._kv_rows, a._kv_valid = {}, {}
            a.feed = LiveFeed(fmt=self.mcfg.format)
            a._kv_cache = KVCache(self.model.backbone.n_layers)
            a._kv = _KVState(a._kv_cache, 1 if self.graphs else 0)
            a._kv_big = _KVState(KVCache(self.model.backbone.n_layers)) if self.graphs else None
            a.gen = torch.Generator(device="cpu").manual_seed(self.gen.initial_seed() + k)
            a.stats = {n: type(v)() for n, v in self.stats.items()}
        return self._lanes[k]

    def commit(self, actions) -> None:
        """Tell the live tokenizer the merged answers of this poll (the array passed to ``VecEnv.step``)."""
        self.feed.commit(actions)

    def submit(self, poll) -> None:
        """Start on `poll` without waiting for the GPU (with ``graphs``; a round beyond ``cache_len`` still waits);
        ``act`` with the same poll finishes it."""
        self._begun = (poll, *self._begin(poll))

    def act(self, poll) -> np.ndarray:
        t0 = time.perf_counter()
        begun, self._begun = self._begun, None
        out, finish = begun[1:] if begun is not None and begun[0] is poll else self._begin(poll)
        t1 = time.perf_counter()
        if finish is not None:
            finish()
        t2 = time.perf_counter()
        self.stats["t_model"] += t2 - t1
        self.stats["t_total"] += t2 - t1
        return out

    def _begin(self, poll):
        """(answers, function that fills in those still being computed, or None)."""
        t_all = time.perf_counter()
        finish = None
        new_poll = self.feed._poll_id is not poll
        pos = self.feed.observe(poll)
        if new_poll and self._kv_cache is not None:
            ng = np.flatnonzero(poll["new_game"])
            if self.fast:
                self._ensure_kv(4 * len(poll["new_game"]))
                if len(ng):
                    for st in (self._kv, self._kv_big):
                        if st is not None:
                            st.shift[(ng[:, None] * 4 + np.arange(4)).ravel()] = -1
            else:
                for game in ng:
                    for seat in range(4):
                        self._kv_valid.pop((int(game), seat), None)
        n = int(poll["n_decisions"])
        out = np.full(n, -1, np.int16)
        if n == 0:
            return out, None
        gi, se = poll["game_idx"], poll["seat"]
        ctrl = self.controlled(poll) if callable(self.controlled) else self.controlled
        sel = np.ones(n, bool) if ctrl is None else np.asarray(ctrl, bool)[gi, se]
        masks, ksel = np.asarray(poll["mask"]).astype(np.uint64), np.asarray(poll["kan_select"], bool)
        if (masks[sel] == 0).any():
            raise RuntimeError(f"decision row {int(np.flatnonzero(sel & (masks == 0))[0])} has an empty legal mask")
        self.stats["decisions"] += int(sel.sum())
        if self.skip_forced:  # exactly one legal action (or one kannable tile)
            forced = sel & ((masks & (masks - np.uint64(1))) == 0)
            out[forced] = np.frexp(masks[forced].astype(np.float64))[1] - 1  # bit index of a power of two
            self.stats["forced"] += int(forced.sum())
            todo = np.flatnonzero(sel & ~forced)
        else:
            todo = np.flatnonzero(sel)
        if len(todo):
            m_t, ks_t = masks[todo], ksel[todo]
            leg = A.head_legal(m_t.astype(np.int64), ks_t) if self.round else None
            # one uniform per (row, head) in poll order: the draws belong to the rows, not to how they are batched
            u = None if self.greedy or not self.round else torch.rand(len(todo), 5, generator=self.gen).numpy()
            if self.fast:
                picks = self._decide_round_cached(poll, pos, todo, m_t, ks_t, leg, u)

                def finish():
                    out[todo] = picks()
            else:
                t0 = time.perf_counter()
                samples = []
                for j, i in enumerate(todo.tolist()):
                    tok = self.feed.live.tokens(int(gi[i]), int(se[i]), max_len=self.max_len)
                    s = self._round_sample(tok, int(pos[i])) if self.round else self._game_sample(tok, int(pos[i]))
                    s["dec_mask"] = m_t[j:j + 1]
                    s["dec_kan_select"] = ks_t[j:j + 1]
                    if self._track_rows:
                        s["dec_row"] = np.array([i], np.int64)
                    if self.round:
                        s["dec_turn_m"] = leg["turn"][j:j + 1].astype(np.int8)
                        s["dec_disc_m"] = leg["disc"][j:j + 1].astype(np.int64)
                        s["dec_resp_m"] = leg["resp"][j:j + 1].astype(np.int8)
                        if u is not None:
                            s["dec_u"] = u[j:j + 1]
                    samples.append(s)
                self.stats["t_tokens"] += time.perf_counter() - t0
                t0 = time.perf_counter()
                if self._kv_cache is None:
                    out[todo] = self._decide(samples)
                else:
                    streams = [(int(gi[i]), int(se[i])) for i in todo]
                    out[todo] = self._decide_cached(samples, streams)
                self.stats["t_model"] += time.perf_counter() - t0
            self.stats["model_rows"] += len(todo)
            self.stats["kan_select"] += int(ksel[todo].sum())
        self.stats["t_total"] += time.perf_counter() - t_all
        return out, finish

    @staticmethod
    def _game_sample(tok, pos):
        s = {k: tok[k] for k in TOKEN_FIELDS if k in tok}
        s["pos_shift"] = tok["pos_shift"]
        s["dec_pos"] = np.array([pos - int(tok["pos_shift"][0])], np.int64)
        return s

    @staticmethod
    def _round_sample(tok, pos):
        """The current round of a round-format stream. ``pos_shift`` is set to the round start (the KV-cache key)."""
        offs = np.asarray(tok["round_offsets"], np.int64)
        start, end = int(offs[-2]), int(offs[-1])
        if int(tok["pos_shift"][0]) != 0 or end != len(tok["kind"]) or not start <= pos < end:
            raise RuntimeError(f"round slice [{start}, {end}) of {len(tok['kind'])} tokens does not hold decision {pos}")
        s = {k: tok[k][start:] for k in TOKEN_FIELDS if k in tok}
        s["pos_shift"] = np.array([start], np.int64)
        s["dec_pos"] = np.array([pos - start], np.int64)
        return s

    # -- model -------------------------------------------------------------------------------------------------
    @torch.inference_mode()
    def _decide_cached(self, samples, streams):
        jobs = []  # (suffix start, stop, pos_shift, sample index) of every row
        for j, (sample, stream) in enumerate(zip(samples, streams, strict=True)):
            shift, stop = int(sample["pos_shift"][0]), int(sample["dec_pos"][0]) + 1
            old_shift, start = self._kv_valid.get(stream, (shift, 0))
            if old_shift != shift or start >= stop:
                start = 0
            jobs.append((start, stop, shift, j))
        parts, ran, a = [], [], 0
        while a < len(jobs):
            # One packed forward per chunk: at most batch_size streams and max_tokens suffix tokens (a lone long
            # prefill always fits). The suffixes are concatenated without padding.
            b, tokens = a, 0
            while b < len(jobs) and b - a < self.batch_size and (b == a or tokens + jobs[b][1] - jobs[b][0] <= self.max_tokens):
                tokens += jobs[b][1] - jobs[b][0]
                b += 1
            chunk, a = jobs[a:b], b
            lens = np.array([stop - start for start, stop, _, _ in chunk])
            rows = [self._kv_rows.setdefault(streams[job[3]], len(self._kv_rows)) for job in chunk]
            plan = PackedPlan(rows, [job[0] for job in chunk], lens, self.device)
            chunk = [chunk[i] for i in plan.order]  # the plan lays the rows out by suffix length
            batch = collate_packed([samples[job[3]] for job in chunk], [job[:2] for job in chunk])
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with self.precision():
                parts.append(self.model.decide_packed(batch, self._kv_cache, plan))
            ran += [job[3] for job in chunk]
            for _, stop, shift, j in chunk:  # a kan-select row ends with a tentative token: do not keep it
                self._kv_valid[streams[j]] = (shift, stop - int(samples[j]["dec_kan_select"][0]))
            self.stats["forward_batches"] += 1

        # Pick in the order of the uncached path, so a sampled run draws the same numbers with and without the cache.
        out = {k: torch.cat([part[k] for part in parts]) for k in parts[0]}
        where = np.argsort(ran)
        order = sorted(range(len(samples)), key=lambda j: len(samples[j]["kind"]))
        result = np.empty(len(samples), np.int16)
        for a in range(0, len(order), self.batch_size):
            idx = order[a:a + self.batch_size]
            at = torch.from_numpy(where[idx]).to(self.device)
            keys = [("dec_mask", np.int64), ("dec_kan_select", bool)]
            if self.round:
                keys += [("dec_turn_m", np.int64)] + ([("dec_u", np.float32)] if "dec_u" in samples[0] else [])
            dec = {k: torch.from_numpy(np.concatenate([samples[j][k] for j in idx]).astype(t)).to(self.device)
                   for k, t in keys}
            if "dec_row" in samples[0]:
                dec["dec_row"] = np.concatenate([samples[j]["dec_row"] for j in idx])
            result[idx] = self._pick_actions({k: v[at] for k, v in out.items()}, dec)
        return result

    def _pick_actions(self, out, batch) -> np.ndarray:
        """Masked policy heads of decision rows -> action ids (int16 [N]). Round format: ``arena.pick.pick_round`` on the
        device, one device-to-host copy; ``batch`` needs ``dec_mask``, ``dec_kan_select``, ``dec_turn_m`` (and ``dec_u``
        when sampling), plus ``dec_row`` (host rows) when ``_want_logp``."""
        if self.round:
            act, lp, used, ent = P.unpack(self._pick_round(out, batch).cpu(), self._want_logp)
            if self._want_logp:
                rows = batch["dec_row"]
                self._store_logp(rows.cpu().numpy() if isinstance(rows, torch.Tensor) else rows, lp, used, ent)
            return act
        pol, kan = out["policy"], out["kan_select"]
        ks_logits = torch.full_like(pol, float("-inf"))
        ks_logits[:, :kan.shape[1]] = kan
        return self._pick(torch.where(batch["dec_kan_select"][:, None], ks_logits, pol)).numpy()

    def _pick_round(self, out, batch) -> torch.Tensor:
        """``arena.pick.pick_round`` of the agent's sampling settings: float32 [N, 1 (+ 11 with behaviour log-probs)] on the
        device."""
        return P.pick_round(out, batch, self.temperature or 1.0, self.greedy, self._want_logp)

    def _store_logp(self, rows, logp_heads, used, entropy) -> None:
        """Subclass hook: behaviour log-probs of the rows just picked (poll row indices `rows`)."""

    # -- fast path (round format, kv cache) -----------------------------------------------------------------------
    def _chunks(self, lens):
        """Index arrays of the packed forwards of one poll: at most batch_size streams and max_tokens suffix tokens each
        (a lone long prefill always fits)."""
        B = len(lens)
        if B <= self.batch_size and int(lens.sum()) <= self.max_tokens:
            return [np.arange(B)]
        out, a = [], 0
        while a < B:
            b, tokens = a, 0
            while b < B and b - a < self.batch_size and (b == a or tokens + lens[b] <= self.max_tokens):
                tokens += lens[b]
                b += 1
            out.append(np.arange(a, b))
            a = b
        return out

    def _ensure_kv(self, n_streams):
        """Size the per-stream state; with graphs, allocate the fixed KV cache (rows = scratch + 4 per slot) and runner."""
        for st in (self._kv, self._kv_big):
            if st is not None:
                st.grow(n_streams)
        if self.graphs and (self._runner is None or self._runner.cache.n_rows < 1 + n_streams):
            if self._stage is None:
                self._stage = HostStage(self.device, capacity=8 << 20)
            cache = KVCache(self.model.backbone.n_layers, fixed=(1 + n_streams, self.cache_len))
            self._kv.cache = self._kv_cache = cache
            self._kv.invalidate()
            self._kv.next = 1
            self._kv.row[:] = -1
            self._runner = GraphRunner(self, self._stage, cache, S=self.graph_rows, cuda_graph=self.graphs == "cuda",
                                       compiled=self._compiled)

    def _decide_round_cached(self, poll, pos, todo, masks, ks, leg, u):
        """Answers of the model rows `todo` of a poll (round format, KV cache): the unprocessed suffix of every stream is
        exported by ONE Rust call per forward straight into a pinned host buffer (tokens, index arrays, legality masks
        and sampling uniforms), which is uploaded with one copy; the heads are picked on the device and come back as one
        array. ``masks`` / ``ks`` / ``leg`` / ``u`` are the todo rows' (uint64 mask, kan-select, head legality, uniforms
        [B, 5] or None). With ``graphs`` the forward is the static-shape one of ``graph_runner`` (CUDA graph), except for
        streams whose round no longer fits the fixed cache (variable-shape forward on a second cache). Returns a function
        that waits for the answers."""
        t0 = time.perf_counter()
        live = self.feed.live
        g = np.ascontiguousarray(poll["game_idx"][todo], np.int32)
        s = np.ascontiguousarray(poll["seat"][todo], np.uint8)
        B = len(todo)
        shift = live.round_starts(g, s)
        stop = pos[todo].astype(np.int64) - shift + 1
        if (stop < 1).any():
            raise RuntimeError("a decision lies before the start of its round")
        sid = g.astype(np.int64) * 4 + s
        self._ensure_kv(4 * len(poll["new_game"]))
        res = np.empty((B, 12 if self._want_logp else 1), np.float32)
        if self.graphs:
            big = (stop > self.cache_len) | ((self._kv_big.shift[sid] == shift) & (self._kv_big.len[sid] > 0))
            parts = [(self._kv, ~big, True), (self._kv_big, big, False)]
        else:
            parts = [(self._kv, np.ones(B, bool), False)]
        dec = {"mask": masks.astype(np.int64), "turn_m": leg["turn"], "disc_m": leg["disc"], "resp_m": leg["resp"],
               "ks": ks.astype(np.int64)}
        self.stats["t_tokens"] += time.perf_counter() - t0
        waits = []
        for state, sel, graphed in parts:
            idx = np.flatnonzero(sel)
            if not len(idx):
                continue
            t0 = time.perf_counter()
            start_all, row_all = state.prepare(sid[idx], shift[idx], stop[idx])
            lens_all = stop[idx] - start_all
            chunks = self._chunks(lens_all)
            self.stats["t_tokens"] += time.perf_counter() - t0
            for ci in chunks:
                t0 = time.perf_counter()
                w = idx[ci]
                start, lens, row = start_all[ci], lens_all[ci], row_all[ci]
                d = {k: v[w] for k, v in dec.items()}
                uc = None if u is None else u[w]
                if graphed:
                    waits.append((w, self._runner.run(live, g[w], s[w], shift[w], start, lens, row, d, uc)))
                else:
                    res[w] = self._run_variable(state, live, g[w], s[w], shift[w], start, lens, row, d, uc)
                state.commit(sid[w], shift[w], stop[w] - ks[w])  # a kan-select row ends with a tentative token: do not keep it
                self.stats["forward_batches"] += 1
                self.stats["t_model"] += time.perf_counter() - t0

        def finish():
            for w, wait in waits:
                res[w] = wait()
            return self._finish_picks(res, todo)
        return finish

    def _finish_picks(self, res, todo):
        act, lp, used, ent = P.unpack(res, self._want_logp)
        if self._want_logp:
            self._store_logp(todo, lp, used, ent)
        return act

    @torch.inference_mode()
    def _run_variable(self, state, live, g, s, shift, start, lens, row, dec, u):
        """One variable-shape packed forward (``PackedPlan``) over B streams (arrays over the streams); returns the pick
        result [B, 1 or 12] in the streams' order."""
        import riichienv_ext as X
        st = self._stage
        if st is None:
            st = self._stage = HostStage(self.device)
        plan = PackedPlan(row, start, lens, self.device, defer=True)
        Bc, N = plan.B, plan.N
        where = plan.order  # packed row -> stream
        tok_bytes = X.packed_layout(N)[1]
        st.begin(tok_bytes + plan.host.nbytes + 6 * Bc * 8 + Bc * 5 * 4 + 64)
        o_tok, o_plan = st.put(tok_bytes), st.put(plan.host.nbytes)
        o_dec, o_u = st.put(6 * Bc * 8), st.put(Bc * 5 * 4)
        _, offs = live.export_packed(g, s, plan.order, shift + start, shift + start + lens, st.np[o_tok:o_tok + tok_bytes])
        st.np_view(o_plan, np.int64, plan.host.size)[:] = plan.host
        d = st.np_view(o_dec, np.int64, (6, Bc))
        for i, k in enumerate(("mask", "turn_m", "disc_m", "resp_m", "ks")):
            d[i] = dec[k][where]
        d[5] = np.arange(Bc)
        if u is not None:
            st.np_view(o_u, np.float32, (Bc, 5))[:] = u[where]
        st.upload()
        plan.bind(st.dev_view(o_plan, torch.int64, (plan.host.size,)))
        batch = {}
        for (name, dt, tail), off in zip(TOKEN_SECTIONS, offs):
            batch[name] = st.dev_view(off + o_tok, torch.from_numpy(np.empty(0, dt)).dtype, (1, N, *tail))
        dv = st.dev_view(o_dec, torch.int64, (6, Bc))
        batch.update(dec_mask=dv[0], dec_turn_m=dv[1], dec_disc_m=dv[2], dec_resp_m=dv[3], dec_kan_select=dv[4] != 0,
                     dec_batch=dv[5])
        if u is not None:
            batch["dec_u"] = st.dev_view(o_u, torch.float32, (Bc, 5))
        with self.precision():
            out = self.infer_model.decide_packed(batch, state.cache, plan)
        r = self._pick_round(out, batch).cpu().numpy()
        res = np.empty_like(r)
        res[where] = r
        return res

    @torch.inference_mode()
    def _decide(self, samples) -> np.ndarray:
        order = sorted(range(len(samples)), key=lambda j: len(samples[j]["kind"]))
        res = np.empty(len(samples), np.int16)
        for a in range(0, len(order), self.batch_size):
            idx = order[a:a + self.batch_size]
            batch = collate_pretrain([samples[j] for j in idx], pad_to_multiple=64)
            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            with self.precision():
                o = self._fwd(batch, next_token=False, with_q=False)
            res[idx] = self._pick_actions(o, batch)
            self.stats["forward_batches"] += 1
        return res

    def _pick(self, logits: torch.Tensor) -> torch.Tensor:
        """logits [N, 46] with -inf on illegal entries -> CPU int64 [N] (sampled ids never travel back to the device).

        Sampling draws from one CPU generator in poll / batch order, so a sampled run is reproducible for a fixed
        schedule (same slots, same wall list, same agents) but NOT across changes of the slot count or the schedule,
        which change which rows share a poll and in which order they are drawn."""
        if self.greedy:
            return logits.argmax(-1).cpu()
        t = self.temperature or 1.0
        return torch.multinomial(torch.softmax(logits / t, -1).cpu(), 1, generator=self.gen)[:, 0]
