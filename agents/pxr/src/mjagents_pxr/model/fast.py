"""The policy's play-time forward pass reimplemented for the GPU: the same weights and the same mathematics as
model.policy.Policy with the event loop's states carried over between batches, in half precision, without the work
whose result is fixed or unused:

    the river's empty cells (the batch is cut to its longest river); the last block's 140 tokens nothing reads; the
    conditioning per seat instead of per cell; every attention bias that depends on the tiles alone (tables by the
    cells' codes); the auxiliary heads.

    f = FastPolicy(policy)                     # a Policy on the GPU
    run = Runner(f)                            # model.runner: whole ticks as CUDA graphs of fixed micro-batches
    logits = run(x)                            # (M, 121): the new events into the games' states, then the decisions

x: a batch of play.engine's or play.seats' arrays (`batch_tensors`), on the CPU or the GPU; or the Python feature code's
(features.batch.collate's and the `n_*` / `c_*` bookkeeping, the tests' reference) with its event windows flat, one row
per event (`e_*`, `flat_events`).
"""
from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F

from mjagents_pxr.model.cuda_blocks import Bridge, ReadStack, Stack, check, pack_a, pad_tokens, unpack_a
from mjagents_pxr.model.layers import EMPTY, NEG, REL_BUCKETS, SEATS, TILES, TILE_TABLE, kind_class, rel
from mjagents_pxr.model.reader import CREATE_A, CREATE_B, NMAX, RECENCY_BUCKETS, TC_SIZES, _round_class, combine

KT = SEATS * TILES                              # the read-out's kind tokens
# the event step's `e_*` arrays
EVENT_KEYS = ("n_b", "nd_a", "decl_a", "riichi_a", "called_a", "after_a", "dora_k", "riichi_b", "rat_b")


def _rms(x: Tensor, w: Tensor) -> Tensor:
    """RMSNorm in x's dtype (the mean square in float32)."""
    return x * (x.float().square().mean(-1, keepdim=True).add(1e-6).rsqrt().to(x.dtype) * w)


def _fused_rms(x: Tensor, w: Tensor) -> Tensor:
    """_rms as PyTorch's one kernel (in float32 within; the same values to float rounding)."""
    return F.rms_norm(x, (x.shape[-1],), w, 1e-6)


def _hyper_table(dev: torch.device) -> Tensor:
    """(5 unseen copies, 137 unseen tiles, 5 melds, 5 copies held) model.reader.hyper_logp's values, melds 0..4: 13 - 3
    melds tiles."""
    K, N, m, c = torch.meshgrid(
        torch.arange(5.0), torch.arange(137.0), 13 - 3 * torch.arange(5.0), torch.arange(5.0), indexing="ij"
    )
    lc = lambda a, b: torch.lgamma(a + 1) - torch.lgamma(b + 1) - torch.lgamma(a - b + 1)                          # noqa: E731
    ok = (c <= K) & (m - c <= N - K) & (c <= m)
    lp = lc(K, torch.minimum(c, K)) + lc(N - K, torch.minimum((m - c).clamp(min=0), N - K)) - lc(N, m)
    return lp.masked_fill(~ok, float("-inf")).to(dev)


class _TableRows(torch.autograd.Function):
    """tab[i] for a table of few rows; the gradient is a product with the one-hot indices (adding rows up one by one is
    slow)."""

    @staticmethod
    def forward(ctx, tab: Tensor, i: Tensor) -> Tensor:
        ctx.save_for_backward(i)
        ctx.n = tab.shape[0]
        return tab.index_select(0, i.reshape(-1)).view(*i.shape, *tab.shape[1:])

    @staticmethod
    def backward(ctx, g: Tensor) -> tuple[Tensor, None]:
        i, = ctx.saved_tensors
        hot = (torch.arange(ctx.n, device=i.device)[:, None] == i.reshape(-1)).to(g.dtype)
        return (hot @ g.reshape(i.numel(), -1)).view(ctx.n, *g.shape[i.dim():]), None


def _rows(tab: Tensor, i: Tensor) -> Tensor:
    """tab[i], with _TableRows' gradient if one is wanted."""
    return (
        _TableRows.apply(tab, i)
        if torch.is_grad_enabled()
        else tab.index_select(0, i.reshape(-1)).view(*i.shape, *tab.shape[1:])
    )


def _combos(dt: torch.dtype, *tabs) -> Tensor:
    """The sums of the embeddings' rows for every combination of their indices, the last one running fastest."""
    out = tabs[0].weight
    for t in tabs[1:]:
        out = (out[:, None] + t.weight).flatten(0, 1)
    return out.to(dt).contiguous()


class _Block:
    """A pre-norm block's weights: the attention's projections and the SwiGLU's gate and up in one matrix each."""

    def __init__(self, b, dt: torch.dtype, rms=_rms) -> None:
        w = lambda t: t.to(dt).contiguous()                                                                     # noqa: E731
        a, f = b.attn, b.ffn
        self.rms = rms
        self.h, self.dh, self.d = a.heads, a.dh, a.q.weight.shape[1]
        self.nq, self.nf = w(b.norm_q.weight), w(b.norm_ffn.weight)
        self.nkv = None if b.norm_kv is None else w(b.norm_kv.weight)
        self.q, self.kv, self.qkv = (
            w(a.q.weight),
            w(torch.cat([a.k.weight, a.v.weight])),
            w(torch.cat([a.q.weight, a.k.weight, a.v.weight])),
        )
        self.out, self.gu, self.down = w(a.out.weight), w(torch.cat([f.gate.weight, f.up.weight])), w(f.down.weight)
        # {}: to be filled (calibration for INT8)
        self.peaks: dict[str, Tensor] | None = None

    def _see(self, k: str, x: Tensor) -> Tensor:
        """x, the input of the product(s) k: its channels' largest magnitudes kept if they are asked for."""
        if self.peaks is not None:
            p = x.detach().abs().flatten(0, -2).amax(0).float()
            self.peaks[k] = torch.maximum(self.peaks[k], p) if k in self.peaks else p
        return x

    def _split(self, t: Tensor, n: int) -> tuple[Tensor, ...]:
        B, N = t.shape[:2]
        return t.view(B, N, n, self.h, self.dh).permute(2, 0, 3, 1, 4).unbind(0)

    def _rest(self, x: Tensor, q: Tensor, k: Tensor, v: Tensor, bias: Tensor | None) -> Tensor:
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + F.linear(self._see("out", a.transpose(1, 2).reshape(x.shape)), self.out)
        g, u = F.linear(self._see("gu", self.rms(x, self.nf)), self.gu).chunk(2, -1)
        return x + F.linear(self._see("down", F.silu(g) * u), self.down)

    def self_att(self, x: Tensor, bias: Tensor, nq: int = 0) -> Tensor:
        """The block over x; nq > 0: only the first nq tokens' output."""
        h = self._see("q", self.rms(x, self.nq))
        if nq:
            (q,), (k, v) = self._split(F.linear(h[:, :nq], self.q), 1), self._split(F.linear(h, self.kv), 2)
            return self._rest(x[:, :nq], q, k, v, bias[:, :, :nq])
        return self._rest(x, *self._split(F.linear(h, self.qkv), 3), bias)

    def cross(self, x: Tensor, kv: Tensor, bias: Tensor) -> Tensor:
        """x over the second set kv."""
        (q,), (k, v) = (
            self._split(F.linear(self._see("q", self.rms(x, self.nq)), self.q), 1),
            self._split(F.linear(self._see("kv", self.rms(kv, self.nkv)), self.kv), 2),
        )
        return self._rest(x, q, k, v, bias)


class _Film:
    """FiLM's scale and shift per seat token."""

    def __init__(self, f, dt: torch.dtype, rms=_rms) -> None:
        w = lambda t: t.to(dt)  # noqa: E731
        self.rms = rms
        self.n, self.w, self.b = (
            w(f.norm.weight),
            w(torch.cat([f.gamma.weight, f.beta.weight])),
            w(torch.cat([f.gamma.bias, f.beta.bias])),
        )

    def __call__(self, cells: Tensor, seats: Tensor, at: Tensor) -> Tensor:
        """cells (M, N, d), seats (M, 4, d), at (M, N, 1) each cell's seat."""
        s = F.linear(self.rms(seats, self.n), self.w, self.b)
        s = (
            (at == torch.arange(SEATS, device=at.device)).to(s.dtype) @ s
            if torch.is_grad_enabled()
            else s.gather(1, at.expand(-1, -1, s.shape[-1]))
        )
        g, b = s.chunk(2, -1)
        return cells * (1 + g) + b


class FastPolicy:
    """See the module docstring."""

    def __init__(self, m, dt: torch.dtype = torch.bfloat16, slots: int = 256, grad: bool = False,
                 fused: bool = False) -> None:
        """grad: the weights stay float32 functions of m's parameters (differentiable); fused: RMSNorm as PyTorch's
        one kernel (`_fused_rms`: fewer kernels, other float rounding) instead of `_rms`'s steps."""
        rd, dev = m.rd, m.norm.weight.device
        self.rms = rms = _fused_rms if fused else _rms
        self.m, self.rd, self.dt, self.dev = m, rd, dt, dev
        self.d, self.dr, self.H, self.dh, self.dl, self.dp = m.norm.weight.shape[0], rd.d, rd.H, rd.dh, rd.dl, rd.dp
        if grad:
            dt = torch.float32
        w = lambda t: t.to(dt).contiguous()                                                                     # noqa: E731
        seats, kidx = torch.arange(SEATS, device=dev), torch.arange(TILES, device=dev)
        seat_k, kind_k = seats.repeat_interleave(TILES), kidx.repeat(SEATS)
        q_seat, q_kind = torch.cat([seat_k, seats]), torch.cat([kind_k, kind_k.new_full((SEATS,), -1)])
        q_type = (torch.arange(KT + SEATS, device=dev) >= KT).long()
        self.seats, self.kidx, self.tiles = seats, kidx, TILE_TABLE.to(dev)
        with torch.set_grad_enabled(grad):
            # ---- the read-out
            # a cell's (kind + 1, seat)
            ck, cs = torch.meshgrid(torch.arange(-1, TILES, device=dev), seats, indexing="ij")
            ck_idx = combine(
                (REL_BUCKETS, SEATS), rel(ck.reshape(-1, 1), kind_k[None]), (cs.reshape(-1, 1) - seat_k[None]) % SEATS
            )
            k2, s2, r2 = (
                x.reshape(-1, 1)
                for x in torch.meshgrid(
                    torch.arange(-1, TILES, device=dev), seats, torch.arange(RECENCY_BUCKETS, device=dev), indexing="ij"
                )
            )
            tc_idx = combine(TC_SIZES, q_type[None], rel(q_kind[None], k2), (q_seat[None] - s2) % SEATS, r2)
            mix = torch.cat([kidx, torch.tensor([-1], device=dev)])
            mix_idx = rel(mix[:, None], mix[None])
            self.layers = []
            for L in rd.layers:
                # codes, 140, H
                tc = L.token_read_bias.table()[tc_idx]
                # then an empty cell, the null cell
                tc = torch.cat([tc, torch.full_like(tc[:1], NEG), torch.zeros_like(tc[:1])])
                self.layers.append(
                    dict(
                        film=_Film(L.film, dt, rms),
                        cell=None if L.cell_read is None else _Block(L.cell_read, dt, rms),
                        tok=_Block(L.token_read, dt, rms),
                        mix=_Block(L.seat_mix, dt, rms),
                        # codes, H, 136
                        ck=None if L.cell_read is None else w(L.cell_read_bias.table()[ck_idx].transpose(1, 2)),
                        tc=w(tc.transpose(1, 2)),
                        mixb=w(L.seat_mix_bias.table()[mix_idx].permute(2, 0, 1)[None]),
                    )
                )
            self.n_tc = len(tc_idx)
            self.film0, self.null = _Film(rd.film0, dt, rms), w(rd.null)
            self.kclass = kind_class(kidx)
            # by kind + 1 (an empty cell: kind 0's)
            self.f_class = w(rd.f_class.weight[torch.cat([self.kclass[:1], self.kclass])])
            self.lut = rd.recency_lut
            cols = lambda *ms: w(torch.cat([x.weight for x in ms]))                                              # noqa: E731
            # sums of embeddings as one table, each input's rows at an offset
            # 5 x 5 x 2 x 2 x 2
            self.k_tab = _combos(dt, rd.kind_public, rd.kind_own, rd.kind_dora, rd.kind_round, rd.kind_drawn)
            # 5 x 5 x 2
            self.ks_tab = _combos(dt, rd.kind_disc, rd.kind_meld, rd.kind_wind)
            # (4, 34, d)
            self.k_static = w(rd.kind_class.weight[self.kclass][None] + rd.kind_seat.weight[:, None])
            self.c_tab = cols(rd.f_pos, rd.cell_ago)
            self.cs_tab = _combos(dt, rd.cell_taken, rd.cell_seat)                                               # 5 x 4
            bits = (torch.arange(512, device=dev)[:, None] >> torch.arange(9, device=dev) & 1).float()
            self.c_static = w(rd.f_glob.weight)
            parts = (
                rd.seat_riichi,
                rd.seat_melds,
                rd.seat_wind,
                rd.seat_rank,
                rd.round_kyoku,
                rd.round_honba,
                rd.round_kyotaku,
                rd.round_live,
                rd.seat_dkind,
            )
            # the last row: no discard kind (the other seats)
            self.s_tab = w(torch.cat([*(e.weight for e in parts), rd.seat_dkind.weight.new_zeros(1, self.dr)]))
            self.s_off = torch.tensor([0, *(len(e.weight) for e in parts[:-1])], device=dev).cumsum(0)
            self.s_static = w(rd.seat_id.weight + rd.seat_obs.weight[(seats == 0).long()])
            self.s_lin = w(
                torch.cat([rd.seat_p.weight, rd.meld_type.weight.T, rd.meld_from.weight.T, rd.seat_score.weight], 1)
            )
            # the nine flags as bits
            self.flag_tab, self.cell_in = w(bits @ rd.f_flags.weight.T), w(rd.cell_in.weight)
            self.knorm, self.snorm = w(rd.norm.weight), w(rd.seat_norm.weight)
            self.cnt_w, self.cnt_b = w(rd.cnt.weight), w(rd.cnt.bias)
            self.copies = torch.arange(5, device=dev).float()
            self.hyper = _hyper_table(dev)
            # ---- the event step
            self.bias_a, self.bias_b = rd.bias_a.table().to(dt), rd.bias_b.table().to(dt)
            d, dp, dl = self.dr, self.dp, self.dl
            self.wq, self.wx, self.wn, self.wkv = (
                [w(t) for t in lin.weight.split(sz, 1)]
                for lin, sz in (
                    (rd.a_q, (d, dp, 32)),
                    (rd.px, (d, dp, 32, 32, d)),
                    (rd.n_out[0], (d, dp, d, 32)),
                    (rd.a_kv, (4 * dl, d, 32)),
                )
            )
            self.px_b, self.n0_b, self.n2, self.n2_b, self.a_o = (w(t) for t in (
                rd.px.bias, rd.n_out[0].bias, rd.n_out[2].weight, rd.n_out[2].bias, rd.a_o.weight))
            self.gru = [w(t) for t in (rd.gru.weight_ih, rd.gru.bias_ih, rd.gru.weight_hh, rd.gru.bias_hh)]
            # new parts in each seat's order
            self.frame = (seats[:, None] + seats) % SEATS
            # ---- the policy
            self.own_w, self.own_b = w(m.own_in.weight), w(m.own_in.bias + 0)
            self.kind_emb = w(m.kind_emb(m.kind_cls))
            self.glob_w, self.glob_b = w(m.glob_in.weight), w(m.glob_in.bias)
            self.hand = [
                [_Block(b, dt, rms), w(r(m.rel35).permute(2, 0, 1)[None]), w(x.weight)]
                for b, r, x in zip(m.hand_blocks, m.hand_rel, m.hand_data)
            ]
            self.ro_kind, self.ro_kind_b, self.ro_seat, self.ro_seat_b, self.seat5 = (w(x) for x in (
                m.ro_kind.weight, m.ro_kind.bias, m.ro_seat.weight, m.ro_seat.bias, m.seat5.weight))
            self.blocks = [
                [
                    _Block(b, dt, rms),
                    w((m.t_rel[r](m.rel175) + m.t_seat[r](m.seat175) + m.t_pair[r](m.pair175)).permute(2, 0, 1)[None]),
                ]
                for r, b in enumerate(m.blocks)
            ]
            self.norm, self.kan_w, self.kan_b, self.gh_w, self.gh_b = (w(x) for x in (
                m.norm.weight, m.kan_head.weight, m.kan_head.bias, m.glob_head.weight, m.glob_head.bias))
            f = m.tr_ffn
            self.tr = [
                w(x)
                for x in (
                    m.tr_in.weight,
                    m.tr_in.bias,
                    m.tr_call.weight,
                    f[0].weight,
                    f[1].weight,
                    f[1].bias,
                    f[3].weight,
                    f[3].bias,
                    m.tr_norm.weight,
                )
            ]
            self.br_w, self.br_b = (
                w(torch.cat([m.b_head.weight, m.r_head.weight])),
                w(torch.cat([m.b_head.bias, m.r_head.bias])),
            )
            c = m.call_mlp
            self.cm = [w(x) for x in (c[0].weight, c[0].bias, c[2].weight, c[2].bias)]
        self.slot_kind, self.has_red, self.red_slot = m.slot_kind, m.has_red[:, None], m.red_slot
        # (37, 34): tiles to slots
        self.slots_of = (m.slot_kind[:, None] == kidx).to(self.dt)
        self.tau = m.tau
        self._pools(slots)

    # ----- the games' carried states
    def _pools(self, S: int) -> None:
        """S games' states by slot (and one more, for padding): the players, each seat's keys and values of the river
        (entry 0: the null cell, cell i at i + 1), the cells' parts; the last entry of a river takes what is not
        kept."""
        self.slots = S
        z = lambda *s, t=self.dt: torch.zeros(S + 1, *s, device=self.dev, dtype=t)                                    # noqa: E731
        self.P, self.R = z(SEATS, self.dp, t=torch.float32), z(NMAX + 1, SEATS, self.dl)
        self.K, self.V = z(SEATS, self.H, NMAX + 2, self.dh), z(SEATS, self.H, NMAX + 2, self.dh)
        self.K[:, :, :, 0], self.V[:, :, :, 0] = (
            self.rd.k_null.detach().to(self.dt),
            self.rd.v_null.detach().to(self.dt),
        )

    def take_slots(self, f: FastPolicy) -> None:
        """The states of f's slots, f with fewer slots."""
        for a, b in ((self.P, f.P), (self.K, f.K), (self.V, f.V), (self.R, f.R)):
            a[:f.slots] = b[:f.slots]

    def rel(self, q: Tensor, k: Tensor) -> Tensor:
        """layers.rel with its table on the GPU (a CUDA graph takes nothing from the host)."""
        return torch.where((q < 0) | (k < 0), EMPTY, self.tiles[q.clamp(min=0), k.clamp(min=0)])

    def event(self, x: dict, e: Tensor | slice, sl: Tensor, N: int) -> None:
        """One event each for the games in the slots sl (C,): the items e (C indices, or a slice) of the batch's `e_*`
        arrays; N: river cells looked at."""
        rd, dt, seats, dev = self.rd, self.dt, self.seats, self.dev
        C, u = sl.shape[0], x["e_row"][e].long()
        ctx, ev = x["ctx"][u].long(), x["e_win"][e].long()
        n_b, nd_a, decl_a, riichi_a, called_a, after_a, dora_k, riichi_b, rat = (
            x["e_" + k][e].long() for k in EVENT_KEYS
        )
        write = x["e_write"][e].bool()
        typ, a, k = ev[:, 0], ev[:, 1].clamp(min=0), ev[:, 2]
        cons, oya, bakaze = ev[:, 6:9], ctx[:, 4], ctx[:, 0]
        fl = torch.stack(
            [ev[:, 3], ev[:, 4], decl_a * (typ == 1), riichi_a, dora_k, k == 27 + bakaze, k == 27 + (a - oya) % 4], -1
        )
        em = (
            rd.e_type(typ)
            + rd.e_class(torch.where(k >= 0, kind_class(k.clamp(min=0)) + 1, 0))
            + rd.e_flags(fl.float())
            + rd.e_cons(torch.where(cons >= 0, kind_class(cons.clamp(min=0)) + 1, 0)).sum(-2)
            + (rd.e_crel(self.rel(k[:, None], cons)) * (cons >= 0)[..., None]).sum(-2)
            + rd.e_turn(nd_a.clamp(max=31))
        ).to(dt)
        # (C, 4, 32)
        ap, rs = rd.rel4((a[:, None] - seats) % 4).to(dt), rd.rstat(riichi_b).to(dt)
        ci = torch.stack(
            [a, ev[:, 3], ev[:, 4], decl_a, riichi_a, called_a, after_a, nd_a, n_b, torch.zeros_like(a)], -1
        )
        # each seat reads the river
        pos = torch.arange(N, device=dev)
        cseat, kc, take_ = x["n_ci"][u, :N, 0].long(), x["n_kc"][u, :N].long(), x["n_take_step"][u, :N].long()
        since = (n_b[:, None] - 1 - pos).clamp(0, NMAX - 1)
        called = ((take_ >= 0) & (take_ < x["e_tstep"][e].long()[:, None])) | (
            ((typ >= 2) & (typ <= 4))[:, None] & (pos == (n_b - 1)[:, None])
        )
        phase = torch.where(rat[:, None] < 0, 0, torch.where(pos[:, None] < rat[:, None], 1, 2))
        ia = combine(
            CREATE_A, self.lut[since][..., None], (cseat[..., None] - seats) % 4, self.rel(k[:, None], kc)[..., None]
        )
        ib = combine(
            CREATE_B,
            ((a[:, None] - seats) % 4)[:, None],
            ((cseat - a[:, None]) % 4)[..., None],
            phase,
            called.long()[..., None],
        )
        # (C, N, 4, H)
        bias = (self.bias_a[ia] + self.bias_b[ib]).masked_fill(~(pos < n_b[:, None])[..., None, None], float("-inf"))
        bias = F.pad(bias.permute(0, 2, 3, 1), (1, 0)).reshape(C * SEATS, self.H, N + 1)
        # 4 C, H, N + 1, dh
        P, K, V = self.P[sl], self.K[sl, :, :, :N + 1].flatten(0, 1), self.V[sl, :, :, :N + 1].flatten(0, 1)
        Ph = P.to(dt)
        q = (F.linear(em, self.wq[0])[:, None] + F.linear(ap, self.wq[2]) + F.linear(Ph, self.wq[1])).view(
            C * SEATS, self.H, 1, self.dh
        )
        # one query each: cheaper so than by an attention kernel
        w = ((q * K).sum(-1, dtype=torch.float32) / self.dh ** 0.5 + bias).softmax(-1)
        r = F.linear((w[..., None] * V).sum(-2, dtype=torch.float32).to(dt).reshape(C, SEATS, self.dr), self.a_o)
        # the players' step
        pa = Ph.gather(1, a[:, None, None].expand(C, 1, self.dp))
        inp = (
            F.linear(em, self.wx[0], self.px_b)[:, None]
            + F.linear(ap, self.wx[2])
            + F.linear(rs, self.wx[3])
            + F.linear(pa, self.wx[1])
            + F.linear(r, self.wx[4])
        )
        wi, bi, wh, bh = self.gru
        (r1, z1, n1), (r2, z2, n2) = (
            F.linear(inp, wi, bi).float().chunk(3, -1),
            F.linear(Ph, wh, bh).float().chunk(3, -1),
        )
        z = torch.sigmoid(z1 + z2)
        P = torch.where((typ > 0)[:, None, None], (1 - z) * torch.tanh(n1 + torch.sigmoid(r1 + r2) * n2) + z * P, P)
        self.P[sl] = P
        # the new cell, its part per seat, its key and value per reader (an event without one: into the spare last
        # entry)
        ne = (
            F.linear(em, self.wn[0], self.n0_b)[:, None]
            + F.linear(ap, self.wn[3])
            + F.linear(P.to(dt), self.wn[1])
            + F.linear(r, self.wn[2])
        )
        # (C, 4, dl)
        new = F.linear(F.gelu(ne), self.n2, self.n2_b)
        kv = (
            F.linear(rd.cell_facts(ci, k, dora_k, bakaze, oya).to(dt), self.wkv[1])[:, None]
            + F.linear(ap, self.wkv[2])
            + F.linear(new[:, self.frame].reshape(C, SEATS, 4 * self.dl), self.wkv[0])
        )
        kn, vn = (t.view(C, SEATS, self.H, self.dh) for t in kv.chunk(2, -1))
        at = torch.where(write & (n_b < NMAX), n_b, NMAX)
        self.R[sl, at] = new
        s4, j4, f4 = sl[:, None].expand(C, SEATS), (at + 1)[:, None].expand(C, SEATS), seats.expand(C, SEATS)
        self.K[s4, f4, :, j4], self.V[s4, f4, :, j4] = kn, vn

    # ----- the read-out
    def embed(self, x: dict, N: int) -> tuple[Tensor, ...]:
        """The read-out's inputs, N cells of the river looked at (at least every row's): cells (M, N, d), kind tokens
        (M, 4, 34, d), seat tokens (M, 4, d), each cell's seat (M, N) and its rows of the two reads' bias tables (M,
        N)."""
        dt, b, o = self.dt, x["rb"].long(), x["ro"].long()
        M, seats, kidx = len(b), self.seats, self.kidx
        n = x["n_n"][b].long()
        absn = (o[:, None] + seats) % SEATS
        ctx = x["ctx"][b].long()
        ci, kc = x["n_ci"][b, :N].long(), x["n_kc"][b, :N].long()
        pos = torch.arange(N, device=self.dev)
        valid = pos < n[:, None]
        cseat = (ci[..., 0] - o[:, None]) % SEATS
        # (M, N, 4, dl)
        R = self.R[x["c_slots"][b].long(), :N]
        R = R.gather(2, absn[:, None, :, None].expand(M, N, SEATS, self.dl)).reshape(M, N, SEATS * self.dl)
        take = x["n_take_step"][b, :N]
        taken = torch.where(take >= 0, x["n_taker"][b, :N].long(), -1)
        ago = (n[:, None] - 1 - pos).clamp(0, NMAX - 1)
        dora = x["n_dora"][b]
        k0 = kc.clamp(min=0)
        flags = [
            *(ci[..., j] for j in range(1, 7)),
            dora.gather(1, k0).long(),
            (k0 == 27 + ctx[:, :1]).long(),
            (k0 == 27 + (ci[..., 0] - ctx[:, 4:5]) % 4).long(),
        ]
        fi = sum(v << j for j, v in enumerate(flags))
        cs = torch.where(taken >= 0, (taken - o[:, None]) % 4 + 1, 0) * 4 + cseat
        cells = (
            F.linear(R, self.cell_in)
            + _rows(self.flag_tab, fi)
            + _rows(self.f_class, k0 + 1)
            + self.c_static[:N]
            + _rows(self.c_tab, ci[..., 7].clamp(max=31))
            + _rows(self.c_tab, 32 + ago)
            + _rows(self.cs_tab, cs)
        )
        # the kind tokens
        kind = torch.where(valid, kc, -1)
        disc = (
            torch.zeros(M, KT, dtype=torch.long, device=self.dev)
            .scatter_add_(1, cseat * TILES + kind.clamp(min=0), valid.long())
            .view(M, SEATS, TILES)
        )
        meld = x["n_meld_k"][b].long().gather(1, absn[..., None].expand(M, 4, TILES))
        wind = (absn - ctx[:, 4:5]) % 4
        own, vis = x["own"].long(), x["vis"].long()
        ki = (
            ((vis.clamp(0, 4) * 5 + own.clamp(0, 4)) * 2 + dora.long()) * 2 + (kidx == 27 + ctx[:, :1]).long()
        ) * 2 + (kidx == x["drawn"].long()[:, None]).long()
        ks = (disc.clamp(max=4) * 5 + meld.clamp(max=4)) * 2 + (kidx == 27 + wind[..., None]).long()
        kinds = _rows(self.ks_tab, ks) + _rows(self.k_tab, ki)[:, None] + self.k_static
        # the seat tokens (four per decision: as the reader writes them)
        riichi = x["n_riichi"][b].long()
        rs = riichi.gather(1, absn)
        mt = x["n_meld_t"][b].gather(1, absn[..., None].expand(M, 4, 6)).float()
        mf = x["n_meld_f"][b].gather(1, absn[..., None].expand(M, 4, 5)).float()
        score = ctx[:, 5:9].gather(1, absn) - 1000 * rs
        above = (score[:, None, :] > score[:, :, None]) | (
            (score[:, None, :] == score[:, :, None]) & (wind[:, None, :] < wind[:, :, None])
        )
        small = (
            rs,
            mt[..., 1:].sum(-1).long().clamp(max=4),
            wind,
            above.sum(2),
            _round_class(ctx)[:, None],
            ctx[:, 2:3].clamp(0, 5),
            (ctx[:, 3] + riichi.sum(1)).clamp(0, 5)[:, None],
            x["live"].long().clamp(0, 4)[:, None],
            torch.where(seats == 0, x["dkind"].long()[:, None], 4),
        )
        wide = torch.cat(
            [
                self.P[x["c_slots"][b].long()].gather(1, absn[..., None].expand(M, 4, self.dp)),
                mt,
                mf,
                ((score - 25000).float() / 10000.0)[..., None],
            ],
            -1,
        )
        seat = (
            F.linear(wide.to(dt), self.s_lin)
            + _rows(self.s_tab, torch.stack([v.expand(M, SEATS) for v in small], -1) + self.s_off).sum(2)
            + self.s_static
        )
        ckc = (kind + 1) * SEATS + cseat
        return cells, kinds, seat, cseat, ckc, torch.where(valid, ckc * RECENCY_BUCKETS + self.lut[ago], self.n_tc)

    def read(self, x: dict, N: int) -> tuple[Tensor, Tensor]:
        """Normed kind tokens (M, 4, 34, d) and seat tokens (M, 4, d)."""
        cells, kinds, seat, cseat, ckc, tcc = self.embed(x, N)
        M, at, tcc = cells.shape[0], cseat[..., None], F.pad(tcc, (0, 1), value=self.n_tc + 1)
        cells, kinds = self.film0(cells, seat, at), kinds.reshape(M, KT, self.dr)
        null = self.null.expand(M, 1, self.dr)
        for L in self.layers:
            cells = L["film"](cells, seat, at)
            if L["cell"] is not None:
                cells = L["cell"].cross(cells, kinds, _rows(L["ck"], ckc).transpose(1, 2).contiguous())
            q = L["tok"].cross(
                torch.cat([kinds, seat], 1),
                torch.cat([cells, null], 1),
                _rows(L["tc"], tcc).permute(0, 2, 3, 1).contiguous(),
            )
            z = torch.cat([q[:, :KT].view(M, SEATS, TILES, self.dr), q[:, KT:, None]], 2).view(
                M * SEATS, TILES + 1, self.dr
            )
            z = L["mix"].self_att(z, L["mixb"]).view(M, SEATS, TILES + 1, self.dr)
            kinds, seat = z[:, :, :TILES].reshape(M, KT, self.dr), z[:, :, TILES]
        return self.rms(kinds, self.knorm).view(M, SEATS, TILES, self.dr), self.rms(seat, self.snorm)

    def wall(self, x: dict, kinds: Tensor) -> Tensor:
        """(M, 34) float32 the expected copies in the wall (a constant for the gradients, as in the policy)."""
        return self.copies_left(x, F.linear(kinds.detach()[:, 1:], self.cnt_w.detach(), self.cnt_b.detach()).float())

    def copies_left(self, x: dict, cnt: Tensor) -> Tensor:
        """wall from the copies' logits of the three others' kinds (M, 3, 34, 5)."""
        un = (4 - x["vis"].long() - x["own"].long()).clamp(0, 4)
        # (M, 3, 34, 5)
        lg = self.hyper[un[:, None], un.sum(1)[:, None, None], x["melds"].long()[:, :, None]]
        p = (lg + cnt).softmax(-1)
        return (un.float() - (p * self.copies).sum(-1).sum(1)).clamp(min=0)

    # ----- the policy
    def _trans(self, rows: Tensor, base: Tensor) -> Tensor:
        iw, ib, _, n1, w1, b1, w2, b2, n2 = self.tr
        x = F.linear(rows.to(self.dt), iw, ib) + base
        return self.rms(x + F.linear(F.gelu(F.linear(self.rms(x, n1), w1, b1)), w2, b2), n2)

    def main(self, x: dict, N: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Everything but the calls: the logits of discards, riichi, kans and the five others (M, 113), and what the
        calls' rows need: the hand's normed tokens (M, 34, d), the global token (M, d), the expected wall (M, 34)."""
        kinds, seats = self.read(x, N)
        t, rows, ks, ew = self.hand_inputs(x, kinds, seats)
        data = x["hand_rel"].to(self.dt)
        for blk, rb, lin in self.hand:
            t = blk.self_att(t, (rb + F.pad(F.linear(data, lin).permute(0, 3, 1, 2), (0, 1, 0, 1))).contiguous())
        z = torch.cat([t, ks], 1)
        for r, (blk, bias) in enumerate(self.blocks):
            z = blk.self_att(z, bias, TILES + 1 if r == len(self.blocks) - 1 else 0)
        return *self.heads(z, rows), ew

    def hand_inputs(self, x: dict, kinds: Tensor, seats: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """The hand's tokens (M, 35, d), the rows per slot, the river's tokens for the policy (M, 140, d), the expected
        wall (M, 34)."""
        ew = self.wall(x, kinds)
        t, rows = self.hand_tokens(x, ew)
        seats = F.linear(seats, self.ro_seat, self.ro_seat_b) + F.pad(
            F.linear(x["seat5"].to(self.dt), self.seat5), (0, 0, 1, 0)
        )
        return (
            t,
            rows,
            torch.cat([F.linear(kinds, self.ro_kind, self.ro_kind_b).reshape(len(t), KT, self.d), seats], 1),
            ew,
        )

    def hand_tokens(self, x: dict, ew: Tensor) -> tuple[Tensor, Tensor]:
        """hand_inputs' first two."""
        dt, M, r0 = self.dt, ew.shape[0], x["rows"]
        uk = torch.where(r0[..., 2] > 0, (x["eff_after"].float() @ ew[:, :, None]).squeeze(-1) / 20, 0.0)
        rows = torch.cat([r0[..., :6], uk[..., None], r0[..., 7:], x["dp_rows"]], -1).to(dt)
        own = torch.cat(
            [
                x["own_static"].to(dt),
                rows[:, :TILES],
                torch.where(self.has_red, rows.index_select(1, self.red_slot), 0.0),
            ],
            -1,
        )
        c0 = x["react"]
        rk = torch.where(c0[..., 4] > 0, (x["react_eff"].float() @ ew[:, :, None]).squeeze(-1) / 20, 0.0)
        react = torch.cat([c0[..., :2], rk[..., None], c0[..., 3:]], -1)
        glob = torch.cat(
            [
                x["glob_pre"],
                react.reshape(M, -1),
                x["react_hv"].reshape(M, -1),
                x["legal"][:, 108:121].float(),
                x["dp_hand"],
            ],
            -1,
        )
        return torch.cat(
            [
                F.linear(own, self.own_w, self.own_b) + self.kind_emb,
                F.linear(glob.to(dt), self.glob_w, self.glob_b)[:, None],
            ],
            1,
        ), rows

    def heads(self, z: Tensor, rows: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """The logits without the calls (M, 113), the hand's normed tokens and the global token from the blocks' output
        (M, 35.., d)."""
        tn = self.rms(z, self.norm)
        tile, g = tn[:, :TILES], tn[:, TILES]
        br = F.linear(self._trans(rows, self.slots_of @ tile + self.tr[2][0]), self.br_w, self.br_b).float()
        return (
            torch.cat(
                [
                    br[..., 0],
                    br[..., 1],
                    F.linear(tile, self.kan_w, self.kan_b).squeeze(-1).float(),
                    F.linear(g, self.gh_w, self.gh_b).float(),
                ],
                1,
            ),
            tile,
            g,
        )

    def calls(self, x: dict, tile: Tensor, g: Tensor, ew: Tensor) -> Tensor:
        """(M, 8) the chis' and pons' logits from the discards after them (a row with t_dec = M: padding)."""
        M, td, trow, ts = g.shape[0], x["t_dec"].long(), x["t_row"].long(), x["t_slot"].long()
        dt, on = self.dt, td < M
        td = td.clamp(max=M - 1)
        t0 = x["t_rows"]
        tr = torch.cat([t0[:, :6], ((x["t_eff"].float() * _rows(ew, td)).sum(-1) / 20)[:, None], t0[:, 7:]], -1)
        zc = self._trans(
            F.pad(tr, (0, x["dp_rows"].shape[-1])),
            _rows(tile.flatten(0, 1), td * TILES + self.slot_kind[ts])
            + _rows(self.tr[2], torch.where(trow < 6, 1 + trow // 2, 4)),
        )
        # the weights: constants too
        bc = F.linear(zc.detach(), self.br_w[:1].detach(), self.br_b[:1].detach()).squeeze(-1).float() / self.tau
        grp = torch.where(on, td * 8 + trow, M * 8)
        ex = (bc - torch.full((M * 8 + 1,), -1e30, device=self.dev).scatter_reduce(0, grp, bc, "amax")[grp]).exp()
        wgt = ex / torch.zeros(M * 8 + 1, device=self.dev).index_add(0, grp, ex)[grp]
        part = (wgt[:, None] * zc).to(dt)
        if torch.is_grad_enabled():                              # (the padding rows would all add to one row)
            e = ((torch.arange(M * 8, device=self.dev)[:, None] == grp).to(dt) @ part).view(M, 8, self.d)
        else:
            e = (
                torch.zeros(M * 8 + 1, self.d, device=self.dev, dtype=dt)
                .index_add(0, grp, part)[:-1]
                .view(M, 8, self.d)
            )
        c1, b1, c2, b2 = self.cm
        return (
            F.linear(F.gelu(F.linear(torch.cat([g[:, None].expand(-1, 8, -1), e], -1), c1, b1)), c2, b2)
            .squeeze(-1)
            .float()
        )


ROW_KEYS = (
    "rb",
    "ro",
    "own",
    "vis",
    "live",
    "drawn",
    "dkind",
    "melds",
    "legal",
    "own_static",
    "glob_pre",
    "seat5",
    "react",
    "react_hv",
    "react_eff",
    "hand_rel",
    "rows",
    "eff_after",
    "dp_rows",
    "dp_hand",
)        # per decision
# per game
GAME_KEYS = (
    "ctx",
    "c_slots",
    "n_n",
    "n_ci",
    "n_kc",
    "n_taker",
    "n_take_step",
    "n_dora",
    "n_meld_k",
    "n_meld_t",
    "n_meld_f",
    "n_riichi",
)


def take(x: dict, i: Tensor) -> dict:
    """The decisions i of a batch, each with its own copy of its game's arrays (rb: 0, 1, ...)."""
    b = x["rb"][i].long()
    out = {k: x[k][i] for k in ROW_KEYS if k != "rb"} | {k: x[k][b] for k in GAME_KEYS}
    out["rb"] = torch.arange(len(i), device=i.device)
    return out


def flat_events(x: dict) -> dict:
    """The Python feature code's arrays (the tests' reference) with their (L, U) event windows `w_*` / `c_win` as one
    row per event `e_*`, all rows' first events first."""
    x = dict(x)
    L = x["c_win"].shape[1]
    e, u = (torch.arange(L, device=x["c_len"].device)[:, None] < x["c_len"]).nonzero(as_tuple=True)
    x.update(
        {"e_" + k: x["w_" + k][e, u] for k in (*EVENT_KEYS, "write")},
        e_row=u,
        e_pos=e,
        e_win=x["c_win"][u, e],
        e_tstep=x["c_tstep"][e, u, 0],
    )
    return {
        k: v for k, v in x.items() if not k.startswith("w_") and k not in ("c_win", "c_tstep", "c_len", "c_t0", "_L")
    }


def tensors(o) -> list[Tensor]:
    """The tensors in o, a FastPolicy's attribute, in a fixed order."""
    if torch.is_tensor(o):
        return [o]
    if not isinstance(o, (list, tuple, dict, _Block, _Film)):
        return []
    return [
        t
        for v in (o if isinstance(o, (list, tuple)) else o.values() if isinstance(o, dict) else vars(o).values())
        for t in tensors(v)
    ]


class Kernels:
    """The static buffers between the compiled parts and the kernels of model.cuda_blocks, for micro-batches of n
    decisions."""

    def __init__(self, f: FastPolicy, n: int, chunk: int = 0) -> None:
        check(f)
        dev, dt = f.dev, f.dt
        self.f, self.n = f, n
        self.read = ReadStack(f.layers, f.null, n)
        self.main = Stack(
            [b for b, _ in f.blocks],
            [b for _, b in f.blocks],
            n,
            KT + SEATS + TILES + 1,
            TILES + 1,
            chunk=min(chunk, n),
        )
        # the hand's blocks work in place on the sequence's first three groups; the 13 river tokens in the third are put
        # back after them
        self.hand = Stack(
            [b for b, _, _ in f.hand],
            [b for _, b, _ in f.hand],
            n,
            TILES + 1,
            0,
            [w for _, _, w in f.hand],
            x=self.main.x,
        )
        self.rows = torch.zeros(n, 37, 77, device=dev, dtype=dt)
        self.bridge, self.third = Bridge(f, n), torch.zeros(n, f.d // 16, 32, 8, device=dev, dtype=dt)
        # (32, 8) a river token's place
        self.river = pack_a((torch.arange(16, device=dev)[:, None] >= 3).expand(16, 16).float())[0, 0].bool()
        self.rel = torch.zeros(n, TILES, TILES, 4, device=dev, dtype=torch.int8)
        self.at = torch.zeros(n, NMAX, dtype=torch.long, device=dev)

    def put_river(
        self, g: int, cells: Tensor, kinds: Tensor, seat: Tensor, cseat: Tensor, ckc: Tensor, tcc: Tensor
    ) -> None:
        """The reader's inputs packed, the null cell in front (its key and value are written by the kernels' stack)."""
        r, v, f = self.read, self.read.view(g), self.f
        tail = 16 * g - 1 - cells.shape[1]
        v["cells"].copy_(pack_a(F.pad(cells, (0, 0, 1, tail))))
        if r.cell:
            v["ck_code"].copy_(F.pad(ckc, (1, tail)))
        v["tc_code"].copy_(F.pad(F.pad(tcc, (0, tail), value=f.n_tc), (1, 0), value=f.n_tc + 1))
        self.at[:, :cells.shape[1]].copy_(cseat)
        r.z.copy_(pack_a(pad_tokens(torch.cat([kinds, seat[:, :, None]], 2).view(self.n, KT + SEATS, f.dr))))

    def film(self, i: int, g: int) -> None:
        """Layer i's conditioning of the cells on the seat tokens."""
        v, N = self.read.view(g), min(NMAX, 16 * g - 1)
        seat = unpack_a(self.read.z).view(self.n, -1, self.f.dr)[:, TILES:KT + SEATS:TILES + 1]
        cells = self.f.layers[i]["film"](unpack_a(v["cells"])[:, 1:N + 1], seat, self.at[:, :N, None])
        v["cells"].copy_(pack_a(F.pad(cells, (0, 0, 1, 16 * g - 1 - N))))
