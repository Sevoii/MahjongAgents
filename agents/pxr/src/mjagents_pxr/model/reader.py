"""The reader: PxR (player × river) attention over a kyoku's public events.  Per-seat GRU states read an append-only
river of discard cells event by event; at a decision a read-out gives the observer's kind and seat tokens.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from mjagents_pxr.model.layers import (KIND_CLASSES, NEG, REL_BUCKETS, SEATS, TILES, Block, FiLM, RelationMLP, RMSNorm,
                                      combine, gather_rows, kind_class, rel)
from mjagents_pxr.model.schedule import GROW, NMAX, NOW_KEYS, schedule_np

ORDER_EDGES = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 48)
RECENCY_BUCKETS = len(ORDER_EDGES) + 1             # discards since: 0..7, 8-11, 12-15, 16-23, 24-47, 48+
# relation-bias bucket sizes
CK_SIZES = (REL_BUCKETS, SEATS)                    # cell -> kind token: tile relation, token seat
TC_SIZES = (2, REL_BUCKETS, SEATS, RECENCY_BUCKETS)    # kind / seat token -> cell
MIX_SIZES = (REL_BUCKETS,)                         # per-seat mix of kind tokens
CREATE_A = (RECENCY_BUCKETS, SEATS, REL_BUCKETS)   # loop: recency, discarder vs reader, tile relation
CREATE_B = (SEATS, SEATS, 3, 2)                    # loop: actor vs reader, discarder vs actor, riichi phase, called
EVENT_TYPES = 10                                   # 0 padding, 1..8 features.events.TYPES, 9 the kyoku's start
NF = 9                                             # cell flags (cell_facts)
SHANTEN = 5                                        # shanten probe classes: 0, 1, 2, 3, 4+
N_PAY = 15                                         # payment classes of a ron
GRAPH_CHUNK = 1024                                 # event steps per CUDA graph


def _own_grad(g: Tensor | None) -> Tensor | None:
    """A gradient copied out of a CUDA graph's static buffer, so that several backward passes still sum."""
    return None if g is None else g.clone()


def hyper_logp(unseen: Tensor, n: Tensor) -> Tensor:
    """(Q, 34, 5) hypergeometric log-probabilities of 0..4 copies per kind among n (Q,) draws from unseen (Q, 34)."""
    lc = lambda a, b: torch.lgamma(a + 1) - torch.lgamma(b + 1) - torch.lgamma(a - b + 1)  # noqa: E731
    K = unseen.float()[..., None]
    N = unseen.float().sum(-1)[:, None, None]
    m = n.float()[:, None, None]
    c = torch.arange(5, device=unseen.device, dtype=torch.float32)[None, None]
    ok = (c <= K) & (m - c <= N - K) & (c <= m)
    cc = torch.minimum(c, K)
    rest = torch.minimum((m - c).clamp(min=0), N - K)
    lp = lc(K, cc) + lc(N - K, rest) - lc(N, m)
    return lp.masked_fill(~ok, float("-inf"))


def _round_class(ctx: Tensor) -> Tensor:
    """(B,) round class 0..8 (East 1-4, South 1-4, later) of ctx (B, 10)."""
    return torch.where(ctx[:, 0] >= 2, 8, 4 * ctx[:, 0] + ctx[:, 1] - 1).clamp(0, 8)


class ReadLayer(nn.Module):
    """One read-out layer over cells (B, N, d), kind tokens (B, 4, 34, d) and seat tokens (B, 4, d)."""

    def __init__(self, d: int, heads: int, cr: bool, ffn_h: int) -> None:
        super().__init__()
        self.film = FiLM(d)
        self.cell_read = self.cell_read_bias = None
        if cr:
            self.cell_read, self.cell_read_bias = Block(d, heads, True, ffn_h), RelationMLP(CK_SIZES, heads)
        self.token_read, self.token_read_bias = Block(d, heads, True, ffn_h), RelationMLP(TC_SIZES, heads)
        self.seat_mix, self.seat_mix_bias = Block(d, heads, False, ffn_h), RelationMLP(MIX_SIZES, heads)

    def forward(self, cells: Tensor, kinds: Tensor, seats: Tensor, cx: dict) -> tuple[Tensor, Tensor, Tensor]:
        """The cells, kind tokens and seat tokens after the layer; cx: the relation indices of Reader.read."""
        B, N, d = cells.shape
        c = self.film(cells, seats.gather(1, cx["cell_seat"][..., None].expand(B, N, d)))
        if self.cell_read is not None:
            c = self.cell_read(c, kinds.reshape(B, SEATS * TILES, d), self.cell_read_bias(cx["ck_idx"]))
        q = torch.cat([kinds.reshape(B, SEATS * TILES, d), seats], 1)
        kv = torch.cat([c, cx["null"].expand(B, 1, d)], 1)
        bias = F.pad(self.token_read_bias(cx["tc_idx"]), (0, 1)).masked_fill(cx["tc_mask"], NEG)
        q = self.token_read(q, kv, bias)
        x = torch.cat([q[:, :SEATS * TILES].view(B, SEATS, TILES, d), q[:, SEATS * TILES:, None]], 2)
        x = self.seat_mix(x.reshape(B * SEATS, TILES + 1, d), None, self.seat_mix_bias(cx["mix_idx"]))
        x = x.reshape(B, SEATS, TILES + 1, d)
        return c, x[:, :, :TILES], x[:, :, TILES]


class Reader(nn.Module):
    """The reader; compile_parts and use_graphs speed up the eager event loop without changing values."""

    STEP_INPUTS = ("qe", "pxe", "ne", "kve", "bias", "a", "valid", "at")     # _core's per-step inputs

    def __init__(self, d: int, dl: int, dp: int, heads: int, layers: int, cr: bool, ffn_h: int) -> None:
        super().__init__()
        # the construction order fixes the seeded initialization
        if not isinstance(ffn_h, int):
            raise TypeError(f"ffn_h must be an int (the SwiGLU's hidden width), not {ffn_h!r}")
        self.d, self.dl, self.dp, self.H, self.dh = d, dl, dp, heads, d // heads
        self.cr, self.ffn_h = cr, ffn_h
        E = lambda n, m=d: nn.Embedding(n, m)  # noqa: E731
        # events (suit-agnostic)
        self.e_type = E(EVENT_TYPES - 1)                # the start event's row is appended below
        self.e_class, self.e_cons, self.e_crel = E(KIND_CLASSES + 1), E(KIND_CLASSES + 1), E(REL_BUCKETS)
        self.e_flags = nn.Linear(7, d, bias=False)
        self.e_turn = E(32)
        # the start of the kyoku -> P
        self.c_wind, self.c_round, self.c_honba, self.c_kyotaku = E(4, dp), E(9, dp), E(8, dp), E(6, dp)
        self.c_scores = nn.Linear(4, dp)
        self.p0 = nn.Sequential(nn.GELU(), nn.Linear(dp, dp))
        self.rel4 = E(4, 32)
        self.rstat = E(2, 32)
        # reading the river at an event
        self.a_q = nn.Linear(d + dp + 32, d, bias=False)
        self.a_kv = nn.Linear(4 * dl + d + 32, 2 * d, bias=False)
        self.bias_a, self.bias_b = RelationMLP(CREATE_A, heads), RelationMLP(CREATE_B, heads)
        self.k_null, self.v_null = nn.Parameter(torch.zeros(heads, self.dh)), nn.Parameter(torch.zeros(heads, self.dh))
        self.a_o = nn.Linear(d, d, bias=False)
        # player update and new cells
        self.px = nn.Linear(d + dp + 32 + 32 + d, dp)
        self.gru = nn.GRUCell(dp, dp)
        self.n_out = nn.Sequential(nn.Linear(d + dp + d + 32, 4 * dl), nn.GELU(), nn.Linear(4 * dl, dl))
        # cell facts (shared by the cache keys and the read-out)
        self.f_class, self.f_flags = E(KIND_CLASSES), nn.Linear(NF, d, bias=False)
        self.f_pos, self.f_glob = E(32), E(NMAX)
        # read-out tokens
        self.cell_in, self.cell_taken = nn.Linear(4 * dl, d, bias=False), E(5)
        self.cell_seat, self.cell_ago = E(SEATS), E(NMAX)
        self.kind_disc, self.kind_meld, self.kind_wind = E(5), E(5), E(2)
        self.kind_public, self.kind_own, self.kind_dora, self.kind_round = E(5), E(5), E(2), E(2)
        self.kind_class, self.kind_seat = E(KIND_CLASSES), E(SEATS)
        self.seat_p, self.seat_riichi, self.seat_melds, self.seat_wind = nn.Linear(dp, d, bias=False), E(2), E(5), E(4)
        self.seat_obs, self.seat_id, self.meld_type, self.meld_from = E(2), E(SEATS), E(6), E(5)
        self.seat_score, self.seat_rank = nn.Linear(1, d, bias=False), E(SEATS)
        self.round_kyoku, self.round_honba, self.round_kyotaku, self.round_live = E(9), E(6), E(6), E(5)
        self.film0 = FiLM(d)
        self.layers = nn.ModuleList(ReadLayer(d, heads, cr, ffn_h) for _ in range(layers))
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.norm = RMSNorm(d)
        self.register_buffer("recency_lut", torch.bucketize(torch.arange(NMAX), torch.tensor(ORDER_EDGES), right=True),
                             persistent=False)
        scale = 1 / math.sqrt(2 * 4 * layers)
        for name, p in self.named_parameters():
            if p.dim() >= 2 and not name.startswith(("gru.",)):
                nn.init.normal_(p, std=0.02 * (scale if name.endswith(("attn.out.weight", "ffn.down.weight")) else 1))
        for m in self.modules():
            if isinstance(m, RelationMLP):
                nn.init.zeros_(m.mlp[-1].weight), nn.init.zeros_(m.mlp[-1].bias)
            elif isinstance(m, FiLM):
                for lin in (m.gamma, m.beta):
                    nn.init.zeros_(lin.weight), nn.init.zeros_(lin.bias)
        # heads on the kind tokens: concealed copies, waits, tenpai, the shanten probe
        self.cnt, self.wait = nn.Linear(d, 5), nn.Linear(d, 1)
        nn.init.zeros_(self.cnt.weight), nn.init.zeros_(self.cnt.bias)
        self.ten = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.constant_(self.wait.bias, -2.94), nn.init.constant_(self.ten[-1].bias, -1.73)
        self.shan = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, SHANTEN))
        for lin in (self.shan[0], self.shan[2]):
            nn.init.normal_(lin.weight, std=0.02), nn.init.zeros_(lin.bias)
        e_type = E(EVENT_TYPES)                         # the start event (type 9)
        with torch.no_grad():
            e_type.weight[:EVENT_TYPES - 1] = self.e_type.weight
            nn.init.normal_(e_type.weight[EVENT_TYPES - 1:], std=0.02)
        self.e_type = e_type
        # decision inputs (drawn tile, decision kind) and the payment head
        self.kind_drawn, self.seat_dkind = E(2), E(4)
        nn.init.normal_(self.kind_drawn.weight, std=0.02), nn.init.normal_(self.seat_dkind.weight, std=0.02)
        self.pay = nn.Linear(d, N_PAY)
        nn.init.zeros_(self.pay.weight), nn.init.zeros_(self.pay.bias)
        self.seat_norm = RMSNorm(d)
        # execution options (compile_parts, use_graphs)
        self.core, self.read_fn, self.prep_fn = self._core, self.read, self._prep
        self.static_T, self.graphs = 0, False
        self.__dict__["_graphed"] = {}               # graphed loops by input shapes (not a submodule)

    @property
    def config(self) -> dict:
        """The constructor's arguments."""
        return dict(d=self.d, dl=self.dl, dp=self.dp, heads=self.H, layers=len(self.layers), cr=self.cr,
                    ffn_h=self.ffn_h)

    def compile_parts(self, mode: str | None = None) -> None:
        """torch.compile the event step (with `mode`), the read-out and the step inputs' preparation."""
        self.core = torch.compile(self._core, dynamic=False, mode=mode)
        self.read_fn = torch.compile(self.read, dynamic=False)
        self.prep_fn = torch.compile(self._prep, dynamic=False)

    def use_graphs(self, static_T: int) -> None:
        """Pad every batch's events to static_T and replay the event loop (forward and backward) as CUDA graphs."""
        self.static_T, self.graphs = static_T, True

    # ----- the event loop
    def start(self, ctx: Tensor) -> Tensor:
        """(B, 4, dp) the player states at the kyoku's start from ctx (B, 10)."""
        dev = ctx.device
        seats = torch.arange(SEATS, device=dev)
        wind = (seats[None] - ctx[:, 4:5]) % 4
        sc = ctx[:, 5:9].float() / 10000.0
        # nothing from the host: that would wait for the GPU
        rel_sc = torch.stack([sc.roll(-j, 1) - sc[:, j:j + 1] * seats.clamp(max=1).float()
                              for j in range(4)], 1)
        p = (self.c_wind(wind) + self.c_round(_round_class(ctx))[:, None]
             + self.c_honba(ctx[:, 2].clamp(0, 7))[:, None] + self.c_kyotaku(ctx[:, 3].clamp(0, 5))[:, None]
             + self.c_scores(rel_sc))
        return self.p0(p)

    def cell_facts(self, ci: Tensor, kind: Tensor, dora_now: Tensor, bakaze: Tensor, oya: Tensor) -> Tensor:
        """(..., d) embeddings of cell facts ci (..., 10) and kinds (...) as in model.schedule."""
        k = kind.clamp(min=0)
        flags = torch.stack([ci[..., 1], ci[..., 2], ci[..., 3], ci[..., 4], ci[..., 5], ci[..., 6], dora_now.long(),
                             (k == 27 + bakaze).long(), (k == 27 + (ci[..., 0] - oya) % 4).long()], -1)
        return (self.f_class(kind_class(k)) + self.f_flags(flags.float()) + self.f_pos(ci[..., 7].clamp(max=31))
                + self.f_glob(ci[..., 8].clamp(max=NMAX - 1)))

    @staticmethod
    def _split(lin: nn.Linear, sizes: tuple[int, ...]) -> list[Tensor]:
        """The weight's column blocks for an input concatenated from `sizes`."""
        return list(lin.weight.split(list(sizes), 1))

    def _core(self, P: Tensor, K: Tensor, V: Tensor, qe: Tensor, pxe: Tensor, ne: Tensor, kve: Tensor, bias: Tensor,
              a: Tensor, valid: Tensor, at: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """One event step: P (B, 4, dp), K / V (B, N, 4, H, dh) -> P, K, V and the new cell's parts (B, 4, dl)."""
        B, N = K.shape[:2]
        H, dh, d, dp = self.H, self.dh, self.d, self.dp
        _, Wq_p, _ = self._split(self.a_q, (d, dp, 32))
        q = (qe + P @ Wq_p.T).view(B, 4, H, dh)
        s = torch.einsum("bphd,bnphd->bnph", q, K) / math.sqrt(dh) + bias
        s0 = torch.einsum("bphd,hd->bph", q, self.k_null)[:, None] / math.sqrt(dh)
        w = torch.cat([s0, s], 1).softmax(1)
        rd = torch.einsum("bnph,bnphd->bphd", w[:, 1:], V) + w[:, 0, :, :, None] * self.v_null
        rd = self.a_o(rd.reshape(B, 4, H * dh))
        _, Wx_pa, _, _, Wx_rd = self._split(self.px, (d, dp, 32, 32, d))
        Pa = P[torch.arange(B, device=P.device), a]
        x = pxe + (Pa @ Wx_pa.T)[:, None] + rd @ Wx_rd.T
        Pn = self.gru(x.reshape(B * 4, -1), P.reshape(B * 4, -1)).reshape(B, 4, -1)
        P = torch.where(valid[:, None, None], Pn, P)
        _, Wn_p, Wn_rd, _ = self._split(self.n_out[0], (d, dp, d, 32))
        new = self.n_out[2](self.n_out[1](ne + P @ Wn_p.T + rd @ Wn_rd.T))                 # (B, 4, dl)
        seats = torch.arange(SEATS, device=P.device)
        parts = new[:, (seats[:, None] + seats[None]) % 4].reshape(B, 4, 4 * self.dl)     # in each seat's frame
        Wkv_parts, _, _ = self._split(self.a_kv, (4 * self.dl, d, 32))
        kv = kve + parts @ Wkv_parts.T
        knew, vnew = kv[..., :d].view(B, 4, H, dh), kv[..., d:].view(B, 4, H, dh)
        K = torch.where(at[..., None, None, None], knew[:, None], K)
        V = torch.where(at[..., None, None, None], vnew[:, None], V)
        return P, K, V, new

    def _pad(self, ev: Tensor) -> Tensor:
        """ev (B, T, 9) padded with empty events to static_T, if set."""
        if not self.static_T:
            return ev
        if ev.shape[1] > self.static_T:
            raise ValueError(f"{ev.shape[1]} events > static_T {self.static_T}")
        return F.pad(ev, (0, 0, 0, self.static_T - ev.shape[1]))

    def run(self, ctx: Tensor, ev: Tensor, sc: dict | None = None) -> tuple[dict, Tensor, Tensor]:
        """Event loop: ctx (B, 10), ev (B, T, 9) -> (schedule, P per step (T, B, 4, dp), cell parts (B, N, 4, dl))."""
        ev = self._pad(ev)
        sc, x = self.prepare(ctx, ev, sc)
        P0, steps = self.start(ctx), [x[f] for f in self.STEP_INPUTS]
        if self.graphs and ev.is_cuda:
            Ps, news = self._graphed_loop(P0, steps)
        else:
            Ps, news = self._span(0, P0, None, None, *steps)[:2]
        return sc, Ps, self.cells(sc, news)

    def _span(self, t0: int, P: Tensor, K: Tensor | None, V: Tensor | None, *steps: Tensor) -> tuple[Tensor, ...]:
        """Steps t0.. from P, K, V (None: empty) -> (P per step, new cell parts per step, last P, K, V)."""
        B, L = P.shape[0], steps[0].shape[0]
        if K is None:
            K = V = torch.zeros(B, 0, 4, self.H, self.dh, device=P.device, dtype=P.dtype)
        Ps, news = [], []
        per_step = [s.unbind(0) for s in steps]       # one stack in the backward instead of a copy per step
        for i in range(L):
            x = [s[i] for s in per_step]
            n = min(NMAX, -(-(t0 + i + 1) // GROW) * GROW)          # step t sees at most t cells
            if K.shape[1] < n:
                pad = (0, 0, 0, 0, 0, 0, 0, n - K.shape[1])
                K, V = F.pad(K, pad), F.pad(V, pad)
            x[4], x[7] = x[4][:, :n], x[7][:, :n]                                       # bias, at
            P, K, V, new = self.core(P, K, V, *x)
            Ps.append(P)
            news.append(new)
        return torch.stack(Ps), torch.stack(news), P, K, V

    def _graphed_loop(self, P0: Tensor, steps: list[Tensor]) -> tuple[Tensor, Tensor]:
        """_span from the start as CUDA graphs of GRAPH_CHUNK steps; the outputs are overwritten by the next call."""
        T = steps[0].shape[0]
        args = (P0, *steps)
        key = (tuple(a.shape for a in args), tuple(a.dtype for a in args), torch.is_autocast_enabled("cuda"))
        flags = tuple(a.is_floating_point() for a in args)      # inputs captured with a gradient, whatever the call
        if any(a.requires_grad and not f for a, f in zip(args, flags)):
            raise ValueError("a non-floating input of the event loop requires a gradient")
        if key not in self._graphed:
            if not self._graphed:
                for q in self.parameters():
                    if q.requires_grad:
                        q.register_hook(_own_grad)
            reader = self
            spans = [(t0, min(T, t0 + GRAPH_CHUNK)) for t0 in range(0, T, GRAPH_CHUNK)]

            class Span(nn.Module):
                def __init__(self, t0: int) -> None:
                    super().__init__()
                    self.r, self.t0 = reader, t0

                def forward(self, *a: Tensor) -> tuple[Tensor, ...]:
                    return reader._span(0, a[0], None, None, *a[1:]) if self.t0 == 0 else reader._span(self.t0, *a)

            samples, (P, K, V) = [], (P0, None, None)
            with torch.no_grad():                              # sample inputs per chunk from an eager run
                for t0, t1 in spans:
                    st = [x[t0:t1] for x in steps]
                    samples.append((P, *st) if t0 == 0 else (P, K, V, *st))
                    _, _, P, K, V = self._span(t0, P, K, V, *st)
            grad = lambda x, real: x.detach().clone().requires_grad_(real)  # noqa: E731
            samples = [tuple(grad(x, (x.is_floating_point() and (j < 3 if t0 else j == 0 and flags[0]))
                                  or (j >= (3 if t0 else 1) and flags[1 + j - (3 if t0 else 1)]))
                             for j, x in enumerate(smp)) for (t0, _), smp in zip(spans, samples)]
            stale = torch.autograd.graph.set_override_stale_capture_stream
            stale(True)                       # grad nodes from earlier backward passes on the default stream
            try:
                with torch.enable_grad():     # forward and backward graphs, even for a first call without gradients
                    fns = torch.cuda.make_graphed_callables(tuple(Span(t0) for t0, _ in spans), tuple(samples),
                                                            allow_unused_input=True)
            finally:
                stale(False)
            self._graphed[key] = (spans, fns)
        spans, fns = self._graphed[key]
        P, K, V, outs = P0, None, None, []
        for (t0, t1), fn in zip(spans, fns):
            st = [x[t0:t1] for x in steps]
            Ps, news, P, K, V = fn(P, *st) if t0 == 0 else fn(P, K, V, *st)
            outs.append((Ps, news))
        return torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs])

    @staticmethod
    def cells(sc: dict, news: Tensor) -> Tensor:
        """The final cell parts (B, N, 4, dl) from the steps' new parts (T, B, 4, dl)."""
        return news[sc["create"].clamp(min=0), torch.arange(news.shape[1], device=news.device)[:, None]]

    def prepare(self, ctx: Tensor, ev: Tensor, sc: dict | None = None) -> tuple[dict, dict]:
        """(the schedule on the device, every step's STEP_INPUTS (T, B, ...) and "ev" (T, B, 9))."""
        if sc is None:
            threads = torch.get_num_threads()
            torch.set_num_threads(1)                     # small tensors: more threads only contend
            sc = schedule_np(ctx.cpu(), ev.cpu(), NMAX)
            torch.set_num_threads(threads)
        sc = {k: v.to(ev.device) for k, v in sc.items()}
        return sc, self.prep_fn(ctx, ev, sc)

    def _prep(self, ctx: Tensor, ev: Tensor, sc: dict) -> dict:
        """prepare's tensor part for every step at once; sc["tstep"] (T, B, 1), if given, holds each row's steps."""
        dev = ev.device
        T = ev.shape[1]
        N, d, dp, dl = NMAX, self.d, self.dp, self.dl
        ev = ev.transpose(0, 1).contiguous()                  # (T, B, 9): a step's slices keep one stride
        typ, a, k = ev[..., 0], ev[..., 1].clamp(min=0), ev[..., 2]
        kk, cons = k.clamp(min=0), ev[..., 6:9]
        bakaze, oya = ctx[:, 0], ctx[:, 4]
        seats, pos = torch.arange(SEATS, device=dev), torch.arange(N, device=dev)
        # the events' embeddings and the fixed inputs' linear parts, every step at once
        eflags = torch.stack([ev[..., 3], ev[..., 4], sc["decl_a"] * (typ == 1), sc["riichi_a"], sc["dora_k"],
                              (k == 27 + bakaze).long(), (k == 27 + (a - oya) % 4).long()], -1).float()
        e = (self.e_type(typ) + self.e_class(torch.where(k >= 0, kind_class(kk) + 1, 0)) + self.e_flags(eflags)
             + self.e_cons(torch.where(cons >= 0, kind_class(cons.clamp(min=0)) + 1, 0)).sum(-2)
             + (self.e_crel(rel(k[..., None], cons)) * (cons >= 0)[..., None]).sum(-2)
             + self.e_turn(sc["nd_a"].clamp(max=31)))
        act_p = self.rel4((a[..., None] - seats) % 4)                                         # (T, B, 4, 32)
        rstat = self.rstat(sc["riichi_b"])
        Wq_e, _, Wq_a = self._split(self.a_q, (d, dp, 32))
        qe = (e @ Wq_e.T)[:, :, None] + act_p @ Wq_a.T
        Wx_e, _, Wx_a, Wx_r, _ = self._split(self.px, (d, dp, 32, 32, d))
        pxe = (e @ Wx_e.T)[:, :, None] + act_p @ Wx_a.T + rstat @ Wx_r.T + self.px.bias
        Wn_e, _, _, Wn_a = self._split(self.n_out[0], (d, dp, d, 32))
        ne = (e @ Wn_e.T)[:, :, None] + act_p @ Wn_a.T + self.n_out[0].bias
        ci_new = torch.stack([a, ev[..., 3], ev[..., 4], sc["decl_a"], sc["riichi_a"], sc["called_a"], sc["after_a"],
                              sc["nd_a"], sc["n_b"], torch.zeros_like(a)], -1)
        facts = self.cell_facts(ci_new, k, sc["dora_k"], bakaze, oya)                        # (T, B, d)
        _, Wkv_f, Wkv_a = self._split(self.a_kv, (4 * dl, d, 32))
        kve = (facts @ Wkv_f.T)[:, :, None] + act_p @ Wkv_a.T
        # the attention bias of every step, -inf on the cells not yet there
        n_b = sc["n_b"]                                                                      # (T, B)
        cseat, kc = sc["ci"][..., 0], sc["kc"]                                               # (B, N)
        since = (n_b[..., None] - 1 - pos).clamp(0, NMAX - 1)                                # (T, B, N)
        tstep = sc["tstep"] if "tstep" in sc else torch.arange(T, device=dev)[:, None, None]
        called = ((sc["take_step"] >= 0) & (sc["take_step"] < tstep)) | (
            ((typ >= 2) & (typ <= 4))[..., None] & (pos == (n_b - 1)[..., None]))
        rat = sc["rat_b"][:, :, None, :]                                                     # (T, B, 1, 4)
        phase = torch.where(rat < 0, 0, torch.where(pos[:, None] < rat, 1, 2))               # (T, B, N, 4)
        ia = combine(CREATE_A, self.recency_lut[since][..., None], (cseat[..., None] - seats) % 4,
                     rel(k[..., None], kc)[..., None])
        ib = combine(CREATE_B, ((a[..., None] - seats) % 4)[:, :, None], ((cseat - a[..., None]) % 4)[..., None],
                     phase, called.long()[..., None])
        bias = (gather_rows(self.bias_a.table(), ia) + gather_rows(self.bias_b.table(), ib)).masked_fill(
            ~(pos < n_b[..., None])[..., None, None], float("-inf"))                            # (T, B, N, 4, H)
        at = (sc["write"][..., None] & (pos == n_b[..., None])).contiguous()                  # (T, B, N)
        valid, a = (typ > 0).contiguous(), a.contiguous()
        return {"qe": qe, "pxe": pxe, "ne": ne, "kve": kve, "bias": bias, "a": a, "valid": valid, "at": at, "ev": ev}

    # ----- the read-out
    @staticmethod
    def state_at(sc: dict, P: Tensor, R: Tensor, ctx: Tensor, b: Tensor, t: Tensor | None = None) -> dict:
        """The read-out's input state of kyoku rows b (M,) at steps t (M,); t None: sc and P hold the current state."""
        take = sc["take_step"][b]
        if t is None:
            st = {"P": P[b], "taken": torch.where(take >= 0, sc["taker"][b], -1), **{k: sc[k][b] for k in NOW_KEYS}}
        else:
            took = (take >= 0) & (take <= t[:, None])
            st = {"P": P[t, b], "taken": torch.where(took, sc["taker"][b], -1), **{k: sc[k][t, b] for k in NOW_KEYS}}
        st.update(R=R[b], ctx=ctx[b], ci=sc["ci"][b], kc=sc["kc"][b])
        return st

    def read(self, st: dict, o: Tensor, own: Tensor, vis: Tensor, live: Tensor, drawn: Tensor,
             dkind: Tensor) -> tuple[Tensor, Tensor]:
        """Normed kind tokens (M, 4, 34, d) and seat tokens (M, 4, d), seat 0 the observer o (M,).

        own, vis: (M, 34); live, drawn, dkind: (M,).
        """
        M, dev = o.shape[0], o.device
        N, d = st["R"].shape[1], self.d
        seats = torch.arange(SEATS, device=dev)
        absn = (o[:, None] + seats[None]) % 4                                                # relative -> absolute
        ctx, ci, kc, n = st["ctx"], st["ci"], st["kc"], st["n"]
        valid = torch.arange(N, device=dev)[None] < n[:, None]
        kind = torch.where(valid, kc, -1)
        cseat = (ci[..., 0] - o[:, None]) % 4                                               # discarder, relative
        parts = st["R"].gather(2, absn[:, None, :, None].expand(M, N, 4, self.dl)).reshape(M, N, 4 * self.dl)
        taken = st["taken"]
        ago = (n[:, None] - 1 - ci[..., 8]).clamp(0, NMAX - 1)
        dora_now = st["dora"].gather(1, kc.clamp(min=0))
        cells = (self.cell_in(parts) + self.cell_facts(ci, kc, dora_now, ctx[:, :1], ctx[:, 4:5])
                 + self.cell_taken(torch.where(taken >= 0, (taken - o[:, None]) % 4 + 1, 0)) + self.cell_seat(cseat)
                 + self.cell_ago(ago))
        # kind tokens
        disc = torch.zeros(M, SEATS * TILES, dtype=torch.long, device=dev)
        disc = disc.scatter_add(1, cseat * TILES + kind.clamp(min=0), valid.long()).view(M, SEATS, TILES)
        meld = st["meld_k"].gather(1, absn[..., None].expand(M, 4, TILES))
        wind = (absn - ctx[:, 4:5]) % 4                                                       # (M, 4) seat winds
        kidx = torch.arange(TILES, device=dev)
        round_k = (kidx[None] == 27 + ctx[:, 0:1]).long()
        table = (self.kind_public(vis.clamp(0, 4)) + self.kind_own(own.clamp(0, 4))
                 + self.kind_dora(st["dora"].long()) + self.kind_round(round_k) + self.kind_class(kind_class(kidx))
                 + self.kind_drawn((kidx[None] == drawn[:, None]).long()))                  # (M, 34, d)
        kinds = (self.kind_disc(disc.clamp(max=4)) + self.kind_meld(meld.clamp(max=4))
                 + self.kind_wind((kidx[None, None] == 27 + wind[..., None]).long()) + table[:, None]
                 + self.kind_seat.weight[None, :, None])
        # seat tokens
        riichi = st["riichi"].gather(1, absn)
        mt = st["meld_t"].gather(1, absn[..., None].expand(M, 4, 6)).float()
        mf = st["meld_f"].gather(1, absn[..., None].expand(M, 4, 5)).float()
        nmeld = mt[..., 1:].sum(-1).long()
        score = ctx[:, 5:9].gather(1, absn) - 1000 * riichi
        above = (score[:, None, :] > score[:, :, None]) | ((score[:, None, :] == score[:, :, None])
                                                         & (wind[:, None, :] < wind[:, :, None]))
        rounds = (self.round_kyoku(_round_class(ctx)) + self.round_honba(ctx[:, 2].clamp(0, 5))
                  + self.round_kyotaku((ctx[:, 3] + st["riichi"].sum(1)).clamp(0, 5))
                  + self.round_live(live.clamp(0, 4)))
        obs_tok = (self.seat_obs((seats == 0).long())[None]
                   + F.pad(self.seat_dkind(dkind)[:, None], (0, 0, 0, SEATS - 1)))
        seat_tok = (self.seat_p(st["P"].gather(1, absn[..., None].expand(M, 4, self.dp))) + self.seat_riichi(riichi)
                    + self.seat_melds(nmeld.clamp(max=4)) + self.seat_wind(wind) + obs_tok
                    + self.seat_id.weight[None] + mt @ self.meld_type.weight + mf @ self.meld_from.weight
                    + self.seat_score(((score - 25000).float() / 10000.0)[..., None]) + self.seat_rank(above.sum(2))
                    + rounds[:, None])
        # the attention biases' relation indices
        seat_k = seats.repeat_interleave(TILES)
        kind_k = kidx.repeat(SEATS)
        q_seat = torch.cat([seat_k, seats])
        q_kind = torch.cat([kind_k, kind_k.new_full((SEATS,), -1)])
        q_type = (torch.arange(len(q_seat), device=dev) >= SEATS * TILES).long()
        mix = torch.cat([kidx, torch.tensor([-1], device=dev)])
        cx = {"cell_seat": cseat,
              "ck_idx": combine(CK_SIZES, rel(kind[:, :, None], kind_k[None, None]),
                                (cseat[:, :, None] - seat_k[None, None]) % SEATS),
              "tc_idx": combine(TC_SIZES, q_type[None, :, None], rel(q_kind[None, :, None], kind[:, None, :]),
                                (q_seat[None, :, None] - cseat[:, None, :]) % SEATS,
                                self.recency_lut[ago][:, None, :]),
              "tc_mask": F.pad(~valid, (0, 1), value=False)[:, None, None, :],
              "mix_idx": rel(mix[:, None], mix[None]), "null": self.null}
        cells = self.film0(cells, seat_tok.gather(1, cseat[..., None].expand(M, N, d)))
        for layer in self.layers:
            cells, kinds, seat_tok = layer(cells, kinds, seat_tok, cx)
        return self.norm(kinds), self.seat_norm(seat_tok)

    def losses(self, h: Tensor, unseen: Tensor, hand: Tensor, melds: Tensor, ten: Tensor, waits: Tensor, shan: Tensor,
               pay: Tensor, rw: tuple = (1.0, 1.0, 1.0, 1.0)) -> dict:
        """Auxiliary head losses on the others' kind tokens h (M, 3, 34, d): loss, shan_loss, stats and lp."""
        M = h.shape[0]
        un3 = unseen[:, None].expand(-1, 3, -1).reshape(-1, TILES)
        logits = (hyper_logp(un3, 13 - 3 * melds.reshape(-1)).reshape(M, 3, TILES, 5) + self.cnt(h).float())
        lp = logits.log_softmax(-1)
        cnt = -lp.gather(-1, hand.long()[..., None]).squeeze(-1).sum()
        ten = ten.float()
        hm = h.mean(2)
        ce_shan = F.cross_entropy(self.shan(hm.detach()).float().reshape(-1, SHANTEN), shan.reshape(-1),
                                  reduction="sum")
        tsum = F.binary_cross_entropy_with_logits(self.ten(hm).squeeze(-1).float(), ten, reduction="sum")
        w = F.binary_cross_entropy_with_logits(self.wait(h).squeeze(-1).float(), waits.float(), reduction="none")
        wsum = (w.sum(-1) * ten).sum()
        pay_ok = pay >= 0
        pay_l = self.pay(h).float()[pay_ok]
        # no payment target: an empty sum (0)
        psum = F.cross_entropy(pay_l, pay[pay_ok].long(), reduction="sum") if pay_l.shape[0] else pay_l.sum()
        q = 3 * M
        return {"lp": lp, "loss": (rw[0] * cnt + rw[1] * tsum + rw[2] * wsum + rw[3] * psum) / q,
                "shan_loss": ce_shan / q,
                "stats": {"cnt_nll": cnt.detach() / q, "ten_bce": tsum.detach() / q,
                          "wait_bce": wsum.detach() / ten.sum().clamp(min=1),
                          "pay_ce": psum.detach() / max(int(pay_l.shape[0]), 1), "shan_ce": ce_shan.detach() / q}}
