"""The transformer blocks of model.fast as hand-written CUDA kernels (accel/cuda/blocks.cu).

    lib = library(SRC)                                        # accel.build's: nvcc on the first use, then a cache
    stack = Stack(blocks, biases, seqs, tokens, last)         # model.fast._Block's and their biases (1, heads, T, T)
    stack.run(rel)                                            # stack.x (packed) -> the last block's output in stack.x

Tensors are packed in tiles of 16 tokens x 16 columns, the tensor cores' own layout (`pack_a`, `pack_b`): a sequence is
padded to a multiple of 16 tokens, the padding masked by the bias.
"""
from __future__ import annotations

import ctypes

import torch
from torch import Tensor

from mjagents_pxr.accel.build import CUDA, library

SRC = CUDA / "blocks.cu"
MASK = -3e4                                         # a masked key's bias, in fp16's range


def check(f) -> None:
    """Raise ValueError if the kernels are not written for the policy f (a model.fast.FastPolicy): the shapes of
    blocks.cu."""
    reader = [L[k] for L in f.layers for k in ("cell", "tok", "mix") if L[k] is not None]
    blocks = [b for b, *_ in (*f.hand, *f.blocks)]
    for ok, what in (
        (f.dt == torch.float16, "fp16 weights"),
        (all(b.dh == 32 for b in (*reader, *blocks)), "attention heads of 32 columns"),
        (all(shape(b) in ((128, 192), (128, 384)) for b in reader), "a reader 128 wide with FFNs of 192 or 384"),
        (
            all(shape(b) in ((256, 704), (128, 192), (128, 384)) for b in blocks),
            "blocks 256 wide with FFNs of 704, or 128 with 192 or 384",
        ),
        (
            len({shape(b) for b in reader}) == 1 and len({shape(b) for b in blocks}) == 1,
            "one shape for all the reader's blocks and one for the policy's",
        ),
    ):
        if not ok:
            raise ValueError(f"the CUDA kernels need {what}")


def pack_a(x: Tensor) -> Tensor:
    """(..., 16 n, 16 k) rows x columns -> (..., n, k, 32, 8) in the left operand's (and the accumulator's) layout:
    thread (row % 8) * 4 + (column % 8) / 2, half (column / 8) * 4 + (row / 8) * 2 + column % 2."""
    s, d = x.shape, x.dim() - 2
    n, k = s[-2] // 16, s[-1] // 16
    lead = range(d)
    return (
        x.reshape(*s[:-2], n, 2, 8, k, 2, 4, 2)
        .permute(*lead, d, d + 3, d + 2, d + 5, d + 4, d + 1, d + 6)
        .reshape(*s[:-2], n, k, 32, 8)
    )


def unpack_a(p: Tensor) -> Tensor:
    """pack_a's inverse."""
    s, d = p.shape[:-4], p.dim() - 4
    n, k = p.shape[-4:-2]
    return (
        p.reshape(*s, n, k, 8, 4, 2, 2, 2)
        .permute(*range(d), d, d + 5, d + 2, d + 1, d + 4, d + 3, d + 6)
        .reshape(*s, n * 16, k * 16)
    )


def pack_b(w: Tensor) -> Tensor:
    """A weight (16 out, 16 in) -> (out, in, 32, 8) in the right operand's layout (pack_a's with words 1 and 2
    exchanged)."""
    return pack_a(w).view(w.shape[0] // 16, w.shape[1] // 16, 32, 4, 2)[:, :, :, [0, 2, 1, 3]].flatten(-2)


def pack_norm(w: Tensor) -> Tensor:
    """A norm's scale (16 k,) -> (k, 4, 4): per tile and thread mod 4 its columns."""
    t = 2 * torch.arange(4, device=w.device)
    return w.view(-1, 16)[:, torch.stack([t, t + 1, t + 8, t + 9], 1)].contiguous()


def pack_b8(w: Tensor) -> Tensor:
    """An int8 weight (16 out, 32 in) -> (out, in, 32, 16): the right operand of the INT8 products, the inputs in the
    order the accumulators of two tiles have them (accel/cuda/blocks.cu)."""
    k = torch.arange(32, device=w.device)
    order = k // 16 * 16 + k % 4 // 2 * 8 + k % 16 // 4 * 2 + k % 2
    n, m = w.shape[0] // 16, w.shape[1] // 32
    return (
        w.view(16 * n, m, 32)[..., order].view(n, 2, 8, m, 2, 4, 4).permute(0, 3, 2, 5, 1, 4, 6).reshape(n, m, 32, 16)
    )


def int8_weight(w: Tensor, peak: Tensor) -> tuple[Tensor, Tensor]:
    """w (out, in) for inputs rounded to multiples of peak / 127: packed int8, and the float32 scale of each output."""
    w = w.float() * (peak / 127)
    r = w.abs().amax(1).clamp(min=1e-12) / 127
    return pack_b8((w / r[:, None]).round().to(torch.int8)), r


def pad_tokens(x: Tensor, dim: int = -2) -> Tensor:
    """x with zero tokens up to a multiple of 16 along dim (-2)."""
    return torch.nn.functional.pad(x, (0, 0, 0, -x.shape[dim] % 16))


def pack_bias(b: Tensor) -> Tensor:
    """A bias (heads, Tq, Tk) -> (heads, gq, gk, 32, 8), the padding keys masked."""
    b = torch.nn.functional.pad(b, (0, -b.shape[2] % 16), value=MASK)
    b = torch.nn.functional.pad(b, (0, 0, 0, -b.shape[1] % 16))
    return pack_a(b.clamp(min=MASK))


def token_weights(b, peaks: dict[str, Tensor] | None = None) -> list[Tensor]:
    """What a token kernel needs of a block (model.fast._Block) before the next projections.  peaks: for the INT8
    kernels, the largest magnitude seen per channel of the products' inputs (_Block.peaks)."""
    g, u = b.gu.chunk(2)
    if peaks is None:
        return [pack_b(b.out), pack_norm(b.nf), pack_b(g), pack_b(u), pack_b(b.down).transpose(0, 1).contiguous()]
    c = lambda v: pack_norm(v.float())  # noqa: E731
    (wo, ro), (g, rg), (u, ru), (d, rd) = (
        int8_weight(w, peaks[k]) for w, k in ((b.out, "out"), (g, "gu"), (u, "gu"), (b.down, "down"))
    )
    return [
        wo,
        c(127 / peaks["out"]),
        c(1 / ro),
        c(ro),
        c(b.nf.float() * 127 / peaks["gu"]),
        g,
        u,
        c(rg),
        c(ru * 127 / peaks["down"]),
        d.transpose(0, 1).contiguous(),
        c(1 / rd),
        c(rd),
    ]


def projection_weights(norm: Tensor, w: Tensor, peak: Tensor | None = None) -> list[Tensor]:
    """The same for a projection after its norm."""
    if peak is None:
        return [pack_norm(norm), pack_b(w)]
    w8, r = int8_weight(w, peak)
    return [pack_norm(norm.float() * 127 / peak), w8, pack_norm(r)]


def _into(old: list, new: list) -> list:
    """new in old's tensors, whose addresses the CUDA graphs keep; new itself if old is empty."""
    if not old:
        return new
    kind = lambda t: t is None or (t.shape, t.dtype)                                                            # noqa: E731
    if list(map(kind, old)) != list(map(kind, new)):
        raise ValueError("weights of other shapes than those that the captured graphs read")
    for a, b in zip(old, new):
        if a is not None:
            a.copy_(b)
    return old


def _array(ts: list) -> ctypes.Array:
    return (ctypes.c_void_p * len(ts))(*(None if t is None else t.data_ptr() for t in ts))


def _ptr(t: Tensor | None) -> ctypes.c_void_p:
    return ctypes.c_void_p(None if t is None else t.data_ptr())


def shape(b) -> tuple[int, int]:
    """A block's (model.fast._Block) width and its FFN's."""
    return b.nq.shape[0], b.gu.shape[0] // 2


class Stack:
    """Blocks (K = d / 16) over `seqs` sequences of T tokens in static buffers: x (seqs, xgroups, K, 32, 8) is the
    packed input (a sequence in the first groups) and, after run(), the output; with last > 0 the last block only works
    on the first `last` tokens."""

    def __init__(
        self,
        blocks: list,
        biases: list[Tensor],
        seqs: int,
        tokens: int,
        last: int = 0,
        data: list[Tensor] | None = None,
        x: Tensor | None = None,
        chunk: int = 0,
    ) -> None:
        """biases: (1, heads, T, T) per block; data: per block the weights (heads, 4) of run()'s `rel`; x: the buffer to
        work in; chunk: the sequences that go through all the blocks together (what the GPU's cache holds; 0: all)."""
        dev, dt = blocks[0].q.device, torch.float16
        self.lib, self.seqs, self.heads, self.chunk, (self.d, self.ffn) = (
            library(SRC),
            seqs,
            blocks[0].h,
            chunk or seqs,
            shape(blocks[0]),
        )
        K = self.d // 16
        self.groups = -(-tokens // 16)
        self.gq = [self.groups] * (len(blocks) - 1) + [-(-last // 16) if last else self.groups]
        z = lambda n, k: torch.zeros(n, self.groups, k, 32, 8, device=dev, dtype=dt)                            # noqa: E731
        self.x = z(seqs, K) if x is None else x
        self.a, self.qkv = z(self.chunk, K), z(self.chunk, 3 * K)
        # a last block on fewer tokens, over sequences in chunks: its attention per chunk into this, its token part over
        # all sequences at once (a chunk alone fills too few of the GPU's cores)
        self.a_last = z(seqs, K) if self.gq[-1] < self.groups and self.chunk < seqs else None
        self.bias, self.data, self.src = [], [], (biases, data or [None] * len(blocks))
        self.blocks, self.tokens = blocks, None
        self.load()

    def load(self, peaks: list[dict[str, Tensor]] | None = None) -> None:
        """The blocks' weights and biases packed, in place as long as the kernels stay the same (graphs captured before
        a change of them are void); peaks (per block, _Block.peaks): for the INT8 kernels."""
        biases, data = self.src
        was, self.tokens = self.tokens, self.lib.pxr_tokens if peaks is None else self.lib.pxr_tokens_int8
        if self.tokens is not was:
            self.first, self.weights = [], [[]] * len(self.blocks)
        self.bias = _into(self.bias, [pack_bias(b[0].half())[:, :g].contiguous() for b, g in zip(biases, self.gq)])
        self.data = _into(self.data, [d if d is None else d.float().contiguous() for d in data])
        pk = peaks or [None] * len(self.blocks)
        proj = [projection_weights(b.nq, b.qkv, p and p["q"]) for b, p in zip(self.blocks, pk)]
        rest = [token_weights(b, p) for b, p in zip(self.blocks, pk)]
        self.first = _into(self.first, [None] * len(rest[0]) + proj[0])
        self.weights = [_into(w, r + q) for w, r, q in zip(self.weights, rest, proj[1:] + [[None] * len(proj[0])])]

    def _tokens(self, w: list, gq: int, kind: int, at: int, n: int, a: Tensor | None = None) -> None:
        r = self.tokens(
            self.d,
            self.ffn,
            _ptr(self.a if a is None else a),
            _ptr(self.x[at:]),
            _ptr(self.x[at:]),
            _array(w),
            _ptr(self.qkv),
            n,
            self.groups,
            gq,
            self.x.shape[1],
            kind,
            0,
            self.stream,
        )
        if r:
            raise RuntimeError(f"CUDA error {r}")

    def run(self, rel: Tensor | None = None, seqs: int = 0) -> None:
        """The blocks over self.x (seqs > 0: over its first ones); rel: (seqs, 34, 34, 4) int8, the hand's relations
        (with `data`)."""
        seqs = seqs or self.seqs
        self.stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        apart = self.a_last is not None and seqs > self.chunk
        for at in range(0, seqs, self.chunk):
            n = min(self.chunk, seqs - at)
            self._tokens(self.first, self.groups, 5, at, n)
            for i, w in enumerate(self.weights):
                on, last = self.data[i] is not None, i + 1 == len(self.weights)
                r = self.lib.pxr_self_attention(
                    _ptr(self.qkv),
                    _ptr(self.a_last[at:] if apart and last else self.a),
                    _ptr(self.bias[i]),
                    _ptr(rel[at:] if on else None),
                    _ptr(self.data[i]),
                    n,
                    self.heads,
                    self.groups,
                    self.gq[i],
                    None,
                    self.stream,
                )
                if r:
                    raise RuntimeError(f"CUDA error {r}")
                if not (apart and last):
                    self._tokens(w, self.gq[i], 2 if last else 4, at, n)
        if apart:
            self._tokens(self.weights[-1], self.gq[-1], 2, 0, seqs, self.a_last)


class ReadStack:
    """The reader's layers (d 128, 4 heads; with or without the cells' read of the tokens) over `seqs` decisions in
    static buffers.

    z (seqs, 9, 8, 32, 8): the packed tokens by seat, each seat's 34 kinds and then its own token (140 and 4 of
    padding); cells (seqs, G, 8, 32, 8): the river after the null cell in entry 0, G <= 7 groups; codes (seqs, 7 * 16)
    int16: each entry's table row in the two reads' biases (the first G * 16 of a row with cells packed to G groups:
    `view`).
    """

    def __init__(self, layers: list[dict], null: Tensor, seqs: int) -> None:
        """layers: per layer cell (or None) / tok / mix (model.fast._Block's) and the biases ck (codes, H, 136), tc
        (codes, H, 140), mixb (1, H, 35, 35)."""
        dev, dt = null.device, torch.float16
        self.lib, self.seqs, self.H, (_, self.ffn) = library(SRC), seqs, layers[0]["tok"].h, shape(layers[0]["tok"])
        self.cell = layers[0]["cell"] is not None
        s, k = torch.arange(4, device=dev).repeat_interleave(35), torch.arange(35, device=dev).repeat(4)
        # from kinds then seats
        self.perm = torch.where(k < 34, s * 34 + k, 136 + s)
        # one group more than needed after each: a warp takes two groups at a time
        z = lambda g, k: torch.zeros(seqs * g + 1, k, 32, 8, device=dev, dtype=dt)[:-1].view(seqs, g, k, 32, 8)  # noqa: E731
        self.z, self.zq, self.za, self.zqkv, self.zkv = z(9, 8), z(9, 8), z(9, 8), z(9, 24), z(9, 16)
        self.cells, self.cq, self.ca, self.ckv = z(7, 8), z(7, 8), z(7, 8), z(7, 16)
        self.ck_code, self.tc_code = (torch.zeros(seqs, 112, dtype=torch.int16, device=dev) for _ in range(2))
        self.mixed = k, (s[:, None] == s)[None]
        self.layers, self.null, self.L, self.tokens = layers, null, [{} for _ in layers], None
        self.load()
        # where the null cell's key and value stand in a group's packed tiles: keys B (n = 0): threads 0-3, halves 0-3;
        # values B (k = 0): threads 0, 4, .., halves 0, 4
        d = torch.arange(128, device=dev)
        tile, c = d // 16, d % 16
        kat = (tile * 32 + (c % 8) // 2) * 8 + (c // 8) * 2 + c % 2
        vat = ((tile + 8) * 32 + (c % 8) * 4) * 8 + (c // 8) * 4
        self.null_at = torch.cat([kat, vat])

    def load(self, peaks: list[dict[str, dict]] | None = None) -> None:
        """As Stack.load; peaks: per layer {cell, tok, mix: _Block.peaks}."""
        was, self.tokens = self.tokens, self.lib.pxr_tokens if peaks is None else self.lib.pxr_tokens_int8
        fixed = ("ck", "tc", "mixb", "null")
        if self.tokens is not was:
            self.L = [{k: S[k] for k in fixed if k in S} for S in self.L]

        def pad(t: Tensor) -> Tensor:
            t = torch.nn.functional.pad(t, (0, 144 - t.shape[-1]), value=MASK)
            return t.clamp(min=MASK).half().contiguous()

        k, same = self.mixed
        # the null cell's key and value
        h = torch.cat([self.null.view(1, -1)] * 16)
        h = h * h.float().square().mean(-1, keepdim=True).add(1e-6).rsqrt().half()
        for S, L in zip(self.L, self.layers):
            new = dict(
                ck=pad(torch.nn.functional.pad(L["ck"], (0, 4), value=MASK)[..., self.perm]) if self.cell else None,
                tc=pad(L["tc"][..., self.perm]),
                mixb=pack_bias(torch.where(same, L["mixb"][0][:, k][:, :, k].float(), MASK).half()),
                null=torch.nn.functional.linear(h * L["tok"].nkv, L["tok"].kv)[0],
            )
            S.update(zip(new, _into([S[n] for n in new] if S else [], list(new.values()))))
        pk = peaks or [dict.fromkeys(("cell", "tok", "mix"))] * len(self.layers)
        P = [
            {
                k: {q: projection_weights(getattr(L[k], "n" + n), getattr(L[k], q), p[k] and p[k][n]) for q, n in use}
                for k, use in (
                    ("cell", (("q", "q"), ("kv", "kv"))),
                    ("tok", (("q", "q"), ("kv", "kv"))),
                    ("mix", (("qkv", "q"),)),
                )
                if L[k] is not None
            }
            for L, p in zip(self.layers, pk)
        ]
        for i, (S, L, p) in enumerate(zip(self.L, self.layers, pk)):
            rest = {k: token_weights(L[k], p[k]) for k in P[i]}
            no, end = [None] * len(rest["mix"]), [None] * len(P[0]["mix"]["qkv"])
            new = dict(
                zq=no + P[i]["tok"]["q"],
                cells=rest.get("cell", no) + P[i]["tok"]["kv"],
                tok=rest["tok"] + P[i]["mix"]["qkv"],
                mix=rest["mix"] + (P[i + 1]["cell"]["kv"] if self.cell and i + 1 < len(P) else end),
            )
            if self.cell:
                new.update(cq=no + P[i]["cell"]["q"], ckv0=no + P[i]["cell"]["kv"])
            S.update({k: _into(S.get(k, []), v) for k, v in new.items()})

    def view(self, g: int) -> dict[str, Tensor]:
        """The river's buffers for g groups: contiguous (seqs, g, ...) at the start of the full ones."""
        v = lambda t, *s: t.view(-1)[:torch.Size(s).numel()].view(*s)                                            # noqa: E731
        n = self.seqs
        return {
            "cells": v(self.cells, n, g, 8, 32, 8),
            "ck_code": v(self.ck_code, n, g * 16),
            "tc_code": v(self.tc_code, n, g * 16),
            "ckv": v(self.ckv, n, g, 16, 32, 8),
        }

    def _tokens(self, a: Tensor | None, x: Tensor, w: list, out: Tensor | None, groups: int, kind: int) -> None:
        if self.tokens(
            128,
            self.ffn,
            _ptr(a),
            _ptr(x),
            _ptr(x),
            _array(w),
            _ptr(out),
            self.seqs,
            groups,
            groups,
            groups,
            kind,
            1,
            self.stream,
        ):
            raise RuntimeError("CUDA error in pxr_tokens")

    def layer(self, i: int, g: int) -> None:
        """Layer i with the river in g groups (the cells already conditioned on the seats)."""
        self.stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        L, n, H, ckv = self.L[i], self.seqs, self.H, self.view(g)["ckv"]
        r = 0
        if self.cell:
            if i == 0:
                self._tokens(None, self.z, L["ckv0"], self.zkv, 9, 1)
            self._tokens(None, self.cells, L["cq"], self.cq, g, 0)
            r |= self.lib.pxr_cell_read(
                _ptr(self.cq),
                _ptr(self.zkv),
                _ptr(self.ca),
                _ptr(L["ck"]),
                _ptr(self.ck_code),
                144,
                n,
                H,
                g,
                None,
                self.stream,
            )
        self._tokens(self.ca if self.cell else None, self.cells, L["cells"], self.ckv, g, 3 if self.cell else 1)
        ckv.view(n, -1).index_copy_(1, self.null_at, L["null"].expand(n, -1))
        self._tokens(None, self.z, L["zq"], self.zq, 9, 0)
        r |= self.lib.pxr_token_read(
            _ptr(self.zq),
            _ptr(self.ckv),
            _ptr(self.za),
            _ptr(L["tc"]),
            _ptr(self.tc_code),
            144,
            n,
            H,
            g,
            None,
            self.stream,
        )
        self._tokens(self.za, self.z, L["tok"], self.zqkv, 9, 4)
        r |= self.lib.pxr_self_attention(
            _ptr(self.zqkv), _ptr(self.za), _ptr(L["mixb"]), None, None, n, H, 9, 9, None, self.stream
        )
        self._tokens(self.za, self.z, L["mix"], self.zkv, 9, 2 if L["mix"][-1] is None else 3)
        if r:
            raise RuntimeError("CUDA error in the reader's attention")


class Bridge:
    """From the reader's last tokens to the policy's river tokens (blocks.cu's `bridge`), straight into the blocks'
    input."""

    def __init__(self, f, seqs: int) -> None:
        """f: a model.fast.FastPolicy."""
        self.lib, self.seqs, self.d, self.w = library(SRC), seqs, f.d, []
        # the copies' logits per seat and kind
        self.cnt = torch.zeros(seqs, 4, 34, 5, device=f.dev)
        self.load(f)

    def load(self, f) -> None:
        c = lambda v: pack_norm(v.float())                                                                      # noqa: E731
        self.w = _into(
            self.w,
            [
                c(f.knorm),
                c(f.snorm),
                pack_b(f.ro_kind),
                pack_b(f.ro_seat),
                c(f.ro_kind_b),
                c(f.ro_seat_b),
                torch.cat([c(v) for v in f.seat5.T.contiguous()]),
                pack_b(torch.nn.functional.pad(f.cnt_w, (0, 0, 0, 11))).contiguous(),
                f.cnt_b.float().contiguous(),
            ],
        )

    def run(self, z: Tensor, x: Tensor, third: Tensor, seat5: Tensor, rows: Tensor) -> None:
        """z: ReadStack's tokens; x: the blocks' input, its groups 3 .. 10 written; third: its group 2 (the rows of the
        hand's tokens zero); seat5 (.., 3, 5) float32, rows (seqs,) int64 into it."""
        if self.lib.pxr_bridge(
            self.d,
            _ptr(z),
            _ptr(x),
            _ptr(third),
            _ptr(self.cnt),
            _array(self.w),
            _ptr(seat5),
            _ptr(rows),
            self.seqs,
            ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
        ):
            raise RuntimeError("CUDA error in pxr_bridge")
