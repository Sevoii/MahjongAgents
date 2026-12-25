# SPDX-License-Identifier: MIT
"""Static-shape packed forward for the round-format KV-cache agent, optionally replayed as a CUDA graph.

``PackedPlan`` lays one forward out exactly (groups of rows with their own padding), so every poll has a different shape.
Here every forward has one of a few *static* shapes ``(Bq, Np, W)`` instead:

* **Pseudo-rows.** A stream's suffix of ``L`` tokens becomes ``ceil(L / S)`` rows of at most ``S`` tokens (``S`` = 8: 93% of
  the suffixes fit one row, 99.6% fit two). The pieces of one stream share its cache row; piece ``j`` has
  ``past + j * S`` cached positions. The forward writes the keys / values of *all* tokens into the cache before any
  attention call, so a later piece sees the earlier pieces' keys and the split is exact (it is plain causal attention).
* **One attention group.** All rows attend with ``S`` query slots and ``W`` key positions (``W`` = the widest
  ``past + length`` of the batch, rounded up to ``w_mult``); the mask is built on the device from ``past``.
* **Padding.** Rows are padded to a multiple of ``row_mult`` with one-token dummy rows on the scratch cache row 0 (real streams
  use rows >= 1), tokens to a multiple of ``tok_mult``; padding tokens are zero-filled by the Rust export.
* **Everything in one staged buffer.** Tokens, index arrays, legality masks and sampling uniforms are written (Rust export
  + numpy) into one pinned buffer and uploaded with one copy to the *same device addresses* for every batch of a given
  shape, which is what lets the captured graph read them directly. The graph includes the heads and the pick
  (``pick.pick_round``); its output is one float32 array per row (see ``pick``).

With ``compile`` (see ``CompiledForward``) the forward + pick goes through ``torch.compile`` first, once per shape, and the
graph records the compiled kernels: replays cost what they always do, without the per-call checks of ``torch.compile``.

With ``cuda_graph=False`` the same static-shape computation runs eagerly (used on CPU and as the graph's reference).
Captures happen lazily, one graph per shape, all in one memory pool; ``max_graphs`` bounds them (eager beyond that).

The rounding is deliberately coarse (rows and widths to 64, tokens to 256): a 256-game run then needs ~30 shapes instead
of ~105, and every forward replays a graph. Finer rounding pads less (~1.12x instead of ~1.27x) but overflowed the graph
limit, ran a quarter of the forwards eagerly and spent ~6 s capturing: 8.3 -> 13 games/s on an RTX 3060.
"""
from __future__ import annotations

import numpy as np
import torch

from . import pick as P
from .model.kv_cache import AttnGroup, KVCache

from .model.stage import TOKEN_SECTIONS  # noqa: E402,F401


def _ceil(n, m):
    return -(-int(n) // m) * m


class StaticPlan:
    """What ``Backbone.forward_packed`` reads of a plan: token rows / positions, last token of every row, one group."""

    def __init__(self, tok_rows, tok_pos, last, groups, gather, n_rows, length, B, N):
        self.tok_rows, self.tok_pos, self.last, self.groups, self.gather = tok_rows, tok_pos, last, groups, gather
        self.n_rows, self.length, self.B, self.N = n_rows, length, B, N


def static_plan(t, Ws, n_rows=0):
    """The plan over the index tensors ``t`` of a staged batch; ``Ws``: key positions of each group of rows."""
    G, (Bq, S), Np = len(Ws), t["q_idx"].shape, t["tok_rows"].size(0)
    Bg = Bq // G
    groups = [AttnGroup(0, Np, S, W, *(t[k][i * Bg:(i + 1) * Bg] for k in ("g_rows", "g_past", "q_idx")), None)
              for i, W in enumerate(Ws)]
    return StaticPlan(t["tok_rows"], t["tok_pos"], t["last"], groups, t["gather"], n_rows, max(Ws) if n_rows else 0, Bq, Np)


def compile_options(spec):
    """Keywords for ``torch.compile`` from an agent's ``compile`` argument: None / False (off: None), True (the defaults), the
    name of a backend, or a dict of keywords."""
    if spec is None or spec is False:
        return None
    opts = {} if spec is True else {"backend": spec} if isinstance(spec, str) else dict(spec)
    if opts.get("mode") in ("reduce-overhead", "max-autotune"):
        raise ValueError(f"compile mode {opts['mode']!r} makes CUDA graphs of its own; the agent already does "
                         "(use 'default' or 'max-autotune-no-cudagraphs')")
    return opts


class CompiledForward:
    """The static-shape forward + pick under ``torch.compile``, shared by the lanes of an agent.

    Every shape is compiled once, by itself, when it first comes up (a 256-game run has ~15); with ``dynamic=True`` in the
    options one compilation serves all shapes. All tensors that differ between lanes (staged batch, KV cache) are
    arguments, so another lane reuses the code; the weights are read in place, so new weights do too."""

    def __init__(self, net, options):
        self.net, self.options, self.fns = net, {"fullgraph": True, "dynamic": False, **options}, {}

    def __call__(self, key, t, layers, precision, temperature, greedy, with_logp):
        dynamic = self.options["dynamic"]
        which = (None if dynamic else key, temperature, greedy, with_logp)
        fn = self.fns.get(which)
        if fn is None:
            net = self.net

            def forward(t, layers, Ws):
                cache = KVCache(len(layers))
                cache.layers = list(layers)
                dec = {k: t[k] for k in t if k.startswith("dec_")}
                dec["dec_kan_select"] = t["ks"] != 0
                out = net.decide_packed({**t, **dec}, cache, static_plan(t, Ws))
                return P.pick_round(out, dec, temperature, greedy, with_logp)
            limit = {"recompile_limit": 64} if dynamic else {}   # the few shapes that need code of their own (sizes of 1, ...)
            fn = self.fns[which] = torch.compile(forward, isolate_recompiles=True, **{**limit, **self.options})
        with torch.no_grad(), precision:
            return fn(t, layers, key[2:])


def split_rows(past, lens, S):
    """Pseudo-rows of streams with `past` cached positions and `lens` new tokens: (stream of each pseudo-row, its past,
    its length, its first token in the packed stream order, index of every stream's last pseudo-row)."""
    k = -(-lens // S)
    cs = np.cumsum(k)
    stream = np.repeat(np.arange(len(lens)), k)
    j = np.arange(int(cs[-1])) - (cs - k)[stream]
    pr_past = past[stream] + j * S
    pr_len = np.minimum(S, lens[stream] - j * S)
    return stream, pr_past, pr_len, np.cumsum(pr_len) - pr_len, cs - 1


class Entry:
    """One static shape: views of the staged buffer, the plan over them and (once captured) the graph."""

    def __init__(self, key):
        self.key, self.graph, self.res = key, None, None
        self.batch = self.plan = self.dec = self.tensors = None


class GraphRunner:
    def __init__(self, agent, stage, cache, S=8, row_mult=64, tok_mult=256, w_mult=64, groups=4, cuda_graph=True,
                 max_graphs=256, compiled=None):
        self.agent, self.stage, self.cache = agent, stage, cache
        self.S, self.row_mult, self.tok_mult, self.w_mult, self.G = S, row_mult, tok_mult, w_mult, groups
        if row_mult % groups:
            raise ValueError("row_mult must be a multiple of the number of width groups")
        self.cuda_graph = cuda_graph and agent.device.type == "cuda"
        self.max_graphs = max_graphs
        self.compiled = compiled
        self.entries = {}
        self.pool = torch.cuda.graph_pool_handle() if self.cuda_graph else None
        self.gen = stage.generation
        self.stats = dict.fromkeys(("captures", "replays", "eager", "streams", "tokens", "tokens_padded", "rows", "rows_padded", "kv_width"), 0)

    # -- layout ------------------------------------------------------------------------------------------------
    def _layout(self, Bq, Np):
        """Byte offsets of the staged sections for shape (Bq, Np): tokens, int64 index block, uniforms."""
        import riichienv_ext as X
        S = self.S
        tb = X.packed_layout(Np)[1]
        sizes = {"tok_rows": Np, "tok_pos": Np, "gather": Np, "last": Bq, "g_rows": Bq, "g_past": Bq, "q_idx": Bq * S,
                 "mask": Bq, "turn_m": Bq, "disc_m": Bq, "resp_m": Bq, "ks": Bq, "dec_batch": Bq}
        o, off = 0, {}
        for k, n in sizes.items():
            off[k] = o
            o += n
        n_i64 = o
        o_i64 = _ceil(tb, 16)
        o_u = _ceil(o_i64 + n_i64 * 8, 16)
        return off, n_i64, o_i64, o_u, o_u + Bq * 5 * 4

    def _entry(self, key, lay):
        ent = self.entries.get(key)
        if ent is not None:
            return ent
        ent = Entry(key)
        ent.batch, ent.plan, ent.dec, ent.tensors = self._views(key, lay)
        return ent

    def _views(self, key, lay):
        Bq, Np, *Ws = key
        S, st = self.S, self.stage
        off, n_i64, o_i64, o_u, _ = lay
        import riichienv_ext as X
        offs = X.packed_layout(Np)[0]
        batch = {}
        for (name, dt, tail), o in zip(TOKEN_SECTIONS, offs):
            batch[name] = st.dev_view(o, torch.from_numpy(np.empty(0, dt)).dtype, (1, Np, *tail))
        blk = st.dev_view(o_i64, torch.int64, (n_i64,))

        def a(name, n):
            return blk[off[name]:off[name] + n]

        idx = {"tok_rows": a("tok_rows", Np), "tok_pos": a("tok_pos", Np), "last": a("last", Bq), "gather": a("gather", Np),
               "g_rows": a("g_rows", Bq), "g_past": a("g_past", Bq), "q_idx": a("q_idx", Bq * S).view(Bq, S)}
        plan = static_plan(idx, Ws, self.cache.n_rows)
        dec = {"dec_mask": a("mask", Bq), "dec_turn_m": a("turn_m", Bq), "dec_disc_m": a("disc_m", Bq),
               "dec_resp_m": a("resp_m", Bq), "ks": a("ks", Bq), "dec_batch": a("dec_batch", Bq)}
        u = st.dev_view(o_u, torch.float32, (Bq, 5))
        if not self.agent.greedy:
            dec["dec_u"] = u
        batch.update(dec)
        return batch, plan, dec, {**batch, **idx}

    # -- one forward -----------------------------------------------------------------------------------------
    def _forward(self, ent):
        ag = self.agent
        if self.compiled is not None:
            if self.cache.layers[0] is None:    # allocates the cache, as ordinary (not inference) tensors
                with torch.inference_mode(False), torch.no_grad():
                    self._eager(ent)
            if ent.key in self.entries:         # (not beyond max_graphs)
                return self.compiled(ent.key, ent.tensors, self.cache.layers, ag.precision(), ag.temperature or 1.0,
                                     ag.greedy, ag._want_logp)
        with torch.inference_mode():
            return self._eager(ent)

    def _eager(self, ent):
        ag = self.agent
        for grp in ent.plan.groups:
            grp.reset_masks()  # a plan is reused for every batch of its shape: masks depend on this batch's `past`
        with ag.precision():
            # derived inputs are computed here, inside the graph (not once when the views are made)
            dec = dict(ent.dec)
            dec["dec_kan_select"] = dec.pop("ks") != 0
            out = ag.static_model.decide_packed(ent.batch | dec, self.cache, ent.plan)
            return P.pick_round(out, dec, ag.temperature or 1.0, ag.greedy, ag._want_logp)

    def _capture(self, ent, lay):
        """Warm up (eagerly, on a side stream), then record the forward + pick of `ent` into a CUDA graph.

        The two warm-up forwards run on whatever the stage currently holds. They are idempotent: they rewrite the same
        cache positions with the same k / v (cache writes are keyed by (row, position) and attention only reads
        positions <= past + slot) and draw nothing from the generator, so the real forward that follows (the first
        replay) gives the result an eager run would."""
        # warm-up and capture on this object's own stream: cuBLAS keeps one workspace per stream, and a graph replays
        # with the workspace it was captured with. On torch's shared default capture stream that workspace can live in
        # another library's graph pool (e.g. a Model S graph captured earlier in the process) and be freed under us.
        if getattr(self, "_stream", None) is None:
            self._stream = torch.cuda.Stream(self.agent.device)
        s = self._stream
        s.wait_stream(torch.cuda.current_stream(self.agent.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                self._forward(ent)
        torch.cuda.current_stream(self.agent.device).wait_stream(s)
        torch.cuda.synchronize()
        ent.batch, ent.plan, ent.dec, ent.tensors = self._views(ent.key, lay)  # fresh plan: its cached masks must be built inside the graph
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool, stream=s):
            ent.res = self._forward(ent)
        ent.graph = g
        self.stats["captures"] += 1

    def run(self, live, g, s, shift, start, lens, row, dec, u):
        """One forward over B streams (arrays over the streams): `row` cache rows (>= 1), `start` cached positions,
        `lens` suffix lengths, `shift` round starts; `dec` = dict of mask / turn_m / disc_m / resp_m / ks arrays [B];
        `u` [B, 5] or None. Queues the work and returns a function that waits for the float32 pick result [B, 1 or 12]
        on the host (see ``pick.pick_round``); more forwards may be queued before it is called."""
        st, S = self.stage, self.S
        B = len(lens)
        stream, pr_past, pr_len, pr_start, fin = split_rows(start, lens, S)
        Bp, N = len(stream), int(lens.sum())
        Bq = _ceil(Bp, self.row_mult)
        nd = Bq - Bp
        Np = _ceil(N + nd, self.tok_mult)
        need = pr_past + pr_len
        if int(need.max()) > self.cache.length:
            raise RuntimeError(f"batch needs {int(need.max())} cache positions, fixed cache has {self.cache.length}")
        # rows sorted by the key positions they need, split into G equal groups with their own width; dummy rows need 1
        perm = np.argsort(np.concatenate([need, np.ones(nd, np.int64)]), kind="stable")  # sorted position -> row
        inv = np.empty(Bq, np.int64)
        inv[perm] = np.arange(Bq)
        need_sorted = np.concatenate([need, np.ones(nd, np.int64)])[perm]
        Bg = Bq // self.G
        Ws = tuple(min(_ceil(int(need_sorted[(i + 1) * Bg - 1]), self.w_mult), self.cache.length) for i in range(self.G))
        key = (Bq, Np, *Ws)
        lay = self._layout(Bq, Np)
        off, n_i64, o_i64, o_u, total = lay
        st.begin(total + 64)  # may reallocate the buffers: only after it can the generation be checked
        if st.generation != self.gen:  # the staging buffer moved: captured graphs read the old addresses
            self.entries.clear()
            self.gen = st.generation
        o_tok = st.put(o_i64 + n_i64 * 8)  # tokens + index block (contiguous: o_tok == 0)
        o_uu = st.put(Bq * 5 * 4)
        assert o_tok == 0 and o_uu == o_u, (o_tok, o_uu, o_u)
        import riichienv_ext as X
        tb = X.packed_layout(Np)[1]
        live.export_packed(g, s, np.arange(B, dtype=np.int64), shift + start, shift + start + lens, st.np[:tb], Np)
        blk = st.np_view(o_i64, np.int64, (n_i64,))
        tok_stream = np.repeat(np.arange(B), lens)
        first = np.cumsum(lens) - lens
        t = np.arange(N)
        pr_of_tok = np.repeat(np.arange(Bp), pr_len)
        for k in ("tok_rows", "tok_pos", "gather"):
            blk[off[k]:off[k] + Np] = 0
        blk[off["tok_rows"]:off["tok_rows"] + N] = row[tok_stream]
        blk[off["tok_pos"]:off["tok_pos"] + N] = start[tok_stream] + (t - first[tok_stream])
        blk[off["gather"]:off["gather"] + N] = inv[pr_of_tok] * S + (t - pr_start[pr_of_tok])
        dummy = Bp + np.arange(nd)
        blk[off["gather"] + N:off["gather"] + N + nd] = inv[dummy] * S
        last = np.concatenate([pr_start + pr_len - 1, N + np.arange(nd)])
        blk[off["last"]:off["last"] + Bq] = last[perm]
        blk[off["g_rows"]:off["g_rows"] + Bq] = np.concatenate([row[stream], np.zeros(nd, np.int64)])[perm]
        blk[off["g_past"]:off["g_past"] + Bq] = np.concatenate([pr_past, np.zeros(nd, np.int64)])[perm]
        slot = np.arange(S)[None]
        q = np.concatenate([pr_start[:, None] + np.minimum(slot, pr_len[:, None] - 1),
                            (N + np.arange(nd))[:, None] + 0 * slot])
        blk[off["q_idx"]:off["q_idx"] + Bq * S] = q[perm].ravel()
        for k, name in (("mask", "mask"), ("turn_m", "turn_m"), ("disc_m", "disc_m"), ("resp_m", "resp_m"), ("ks", "ks")):
            blk[off[k]:off[k] + Bq] = np.concatenate([dec[name][stream], np.zeros(nd, np.int64)])[perm]
        blk[off["dec_batch"]:off["dec_batch"] + Bq] = np.arange(Bq)
        if u is not None:
            uu = st.np_view(o_u, np.float32, (Bq, 5))
            uu[inv[:Bp]] = u[stream]
            uu[inv[Bp:]] = 0.5
        ent = self._entry(key, lay)
        st.upload()
        if self.cuda_graph and ent.graph is None and len(self.entries) < self.max_graphs:
            self.entries[key] = ent
            self._capture(ent, lay)
        elif key not in self.entries and len(self.entries) < self.max_graphs:
            self.entries[key] = ent
        self.stats["streams"] += B
        self.stats["tokens"] += N
        self.stats["tokens_padded"] += Np
        self.stats["rows"] += Bp
        self.stats["rows_padded"] += Bq
        self.stats["kv_width"] += sum(Ws) * Bg
        res = self._execute(ent)
        rows = inv[fin]
        if res.device.type != "cuda":
            return lambda: res.numpy()[rows]
        host = torch.empty(res.shape, dtype=res.dtype, pin_memory=True)
        host.copy_(res, non_blocking=True)    # a graph's next replay overwrites `res`
        done = torch.cuda.Event()
        done.record()

        def wait():
            done.synchronize()
            return host.numpy()[rows]
        return wait

    def _execute(self, ent):
        """Run the forward + pick of a staged batch (graph replay or eager); returns the device result."""
        if ent.graph is not None:
            ent.graph.replay()
            self.stats["replays"] += 1
            return ent.res
        self.stats["eager"] += 1
        return self._forward(ent)
