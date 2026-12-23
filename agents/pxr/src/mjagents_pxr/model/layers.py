"""NN building blocks: suit-agnostic tile relations, RMSNorm, SwiGLU, biased attention, pre-norm blocks, FiLM and
relation-bucket bias MLPs (tiles enter only as suit-agnostic classes and relations)."""
from __future__ import annotations

import itertools

import torch
from torch import Tensor, nn
from torch.nn import functional as F

TILES, SEATS = 34, 4
NEG = -1e4                                         # a masked key: finite, so no row is all -inf
KIND_CLASSES = 11                                  # kind_class: 1-9 shared across the suits, wind, dragon


def _tile_table() -> Tensor:
    """(34, 34) suit-agnostic relation bucket of every (query, key) kind pair (42 buckets)."""
    def kind(t: int) -> tuple[int, int | None, int]:
        return (0, t // 9, t % 9) if t < 27 else (1, None, t - 27) if t < 31 else (2, None, t - 31)

    honor, index = {1: "wind", 2: "dragon"}, {}
    table = torch.zeros(TILES, TILES, dtype=torch.long)
    for i, j in itertools.product(range(TILES), range(TILES)):
        (ki, si, ni), (kj, sj, nj) = kind(i), kind(j)
        if i == j:
            key = "self"
        elif ki == 0 and kj == 0:
            key = f"{'same' if si == sj else 'diff'} {ni - nj:+d}"
        elif ki == 0:
            key = f"number->{honor[kj]}"
        elif kj == 0:
            key = f"{honor[ki]}->number"
        else:
            key = f"{honor[ki]}->{honor[kj]}"
        table[i, j] = index.setdefault(key, len(index))
    return table


TILE_TABLE = _tile_table()
EMPTY = int(TILE_TABLE.max()) + 1                  # either side has no kind (padding, a seat token)
REL_BUCKETS = EMPTY + 1                            # tile relations (TILE_TABLE) and EMPTY


def kind_class(kind: Tensor) -> Tensor:
    """The suit-agnostic class of kind indices (0-8 the number, 9 wind, 10 dragon)."""
    k = kind.long()
    return torch.where(k < 27, k % 9, torch.where(k < 31, 9, 10))


def rel(q: Tensor, k: Tensor) -> Tensor:
    """Elementwise tile relation buckets of kinds q and k (broadcast together); EMPTY where either is -1."""
    t = TILE_TABLE.to(q.device)[q.clamp(min=0), k.clamp(min=0)]
    return torch.where((q < 0) | (k < 0), EMPTY, t)


def combine(sizes: tuple[int, ...], *idx: Tensor) -> Tensor:
    """The mixed-radix index of bucket indices (broadcast together): idx[0] * sizes[1] * ... + ... + idx[-1]."""
    out = idx[0].long()
    for i, n in zip(idx[1:], sizes[1:]):
        out = out * n + i.long()
    return out


class RMSNorm(nn.Module):
    """RMS norm (no mean subtraction), in float32."""

    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x: Tensor) -> Tensor:
        return (x.float() * x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()).type_as(x) * self.weight


class SwiGLU(nn.Module):
    """Gated FFN without biases; hidden width `hidden`, by default 8/3 d rounded up to a multiple of 64."""

    def __init__(self, d: int, hidden: int | None = None) -> None:
        super().__init__()
        h = hidden
        if h is None:
            h = int(d * 8 / 3)
            h += -h % 64
        self.gate, self.up = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Attention(nn.Module):
    """Multi-head attention with an additive bias (B or 1, heads, Nq, Nk)."""

    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.heads, self.dh = heads, d // heads
        self.pad = -self.dh % 8                    # zero-pad heads to a multiple of 8 for SDPA's efficient kernel
        self.q, self.k, self.v, self.out = (nn.Linear(d, d, bias=False) for _ in range(4))

    def forward(self, q: Tensor, kv: Tensor, bias: Tensor) -> Tensor:
        B, Nq, d = q.shape
        if self.pad == 0 and q.device.type == "cpu":
            split = lambda t: t.view(B, t.shape[1], self.heads, self.dh).transpose(1, 2)  # noqa: E731
        else:
            split = lambda t: F.pad(t.view(B, t.shape[1], self.heads, self.dh).transpose(1, 2), (0, self.pad))  # noqa: E731
        x = F.scaled_dot_product_attention(split(self.q(q)), split(self.k(kv)), split(self.v(kv)), attn_mask=bias,
                                           scale=self.dh ** -0.5)
        return self.out(x[..., :self.dh].transpose(1, 2).reshape(B, Nq, d))


class Block(nn.Module):
    """Pre-norm attention (over the queries themselves, or with cross over a second set) and SwiGLU, residuals."""

    def __init__(self, d: int, heads: int, cross: bool = False, ffn_h: int | None = None) -> None:
        super().__init__()
        self.norm_q, self.norm_kv = RMSNorm(d), RMSNorm(d) if cross else None
        # the default FFN is built first in any case, so seeded initialization does not depend on ffn_h
        self.attn, self.norm_ffn, self.ffn = Attention(d, heads), RMSNorm(d), SwiGLU(d)
        if ffn_h is not None:
            self.ffn = SwiGLU(d, ffn_h)

    def forward(self, x: Tensor, kv: Tensor | None, bias: Tensor) -> Tensor:
        h = self.norm_q(x)
        x = x + self.attn(h, h if self.norm_kv is None else self.norm_kv(kv), bias)
        return x + self.ffn(self.norm_ffn(x))


class FiLM(nn.Module):
    """x <- x (1 + gamma(s)) + beta(s) with s the normed conditioning token (per row); identity at init."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.norm, self.gamma, self.beta = RMSNorm(d), nn.Linear(d, d), nn.Linear(d, d)
        for lin in (self.gamma, self.beta):
            nn.init.zeros_(lin.weight), nn.init.zeros_(lin.bias)

    def forward(self, x: Tensor, s: Tensor) -> Tensor:
        s = self.norm(s)
        return x * (1 + self.gamma(s)) + self.beta(s)


class _TableGather(torch.autograd.Function):
    """index_select of table rows; the backward spreads its adds over R table copies (few rows, many indices)."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, table: Tensor, idx: Tensor) -> Tensor:
        ctx.save_for_backward(idx)
        ctx.rows = table.shape[0]
        return table.index_select(0, idx.reshape(-1)).view(*idx.shape, table.shape[1])

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, g: Tensor) -> tuple[Tensor, None]:
        (idx,) = ctx.saved_tensors
        C, H = ctx.rows, g.shape[-1]
        flat = idx.reshape(-1)
        R = max(1, min(1024, flat.numel() // (32 * C)))                  # about 32 adds per (copy, row)
        rows = flat + C * (torch.arange(flat.numel(), device=flat.device) % R)
        acc = torch.zeros(R * C, H, dtype=torch.float32, device=g.device).index_add_(0, rows, g.reshape(-1, H).float())
        return acc.view(R, C, H).sum(0).to(g.dtype), None


def gather_rows(table: Tensor, idx: Tensor) -> Tensor:
    """table (C, H) at idx (any shape) -> (*idx.shape, H)."""
    return _TableGather.apply(table, idx)


class RelationMLP(nn.Module):
    """Per-head attention bias of a pair's relation buckets: an MLP tabulated over every combination, then gathered."""

    def __init__(self, sizes: tuple[int, ...], heads: int, hidden: int = 64) -> None:
        super().__init__()
        combos = torch.tensor(list(itertools.product(*[range(n) for n in sizes])))
        feats = torch.cat([F.one_hot(combos[:, i], n) for i, n in enumerate(sizes)], -1).float()
        self.register_buffer("features", feats, persistent=False)
        self.mlp = nn.Sequential(nn.Linear(feats.shape[1], hidden), nn.SiLU(), nn.Linear(hidden, heads))

    def table(self) -> Tensor:
        """(combinations, heads) the bias of every combination."""
        return self.mlp(self.features)

    def forward(self, idx: Tensor) -> Tensor:
        """The combination index (..., Nq, Nk) -> the contiguous bias (..., heads, Nq, Nk) in the autocast dtype."""
        dev = idx.device.type
        cast = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else None
        with torch.autocast(dev, enabled=False):
            bias = gather_rows(self.table(), idx).movedim(-1, -3)
        return bias.to(dtype=cast or bias.dtype, memory_format=torch.contiguous_format)
