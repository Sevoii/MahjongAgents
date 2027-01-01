# SPDX-License-Identifier: GPL-3.0-or-later
"""CUDA kernels for the parts of ``Fused`` (v760) and ``v4`` that torch only does in many passes over memory. torch compiles them at run time
(NVRTC, which it ships). The torch versions in ``fused.py`` and ``v4.py`` stay the reference and what runs without CUDA.

The classes keep no reference to their network: a reference cycle would leave freeing its GPU memory to the garbage collector.
"""
from __future__ import annotations

import torch

from mjagents.cuda import compile_kernel

_COMMON = r"""
typedef unsigned short u16;
typedef unsigned char u8;
#if HALF
typedef u16 real;
static __device__ __forceinline__ float load(real x) { float y; asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(x)); return y; }
static __device__ __forceinline__ real store(float x) { u16 y; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(y) : "f"(x)); return y; }
#else
typedef float real;
static __device__ __forceinline__ float load(real x) { return x; }
static __device__ __forceinline__ real store(float x) { return x; }
#endif
"""

_VEC = r"""
struct Vec { float v[16]; };                            // one head of a token
#if HALF
static __device__ __forceinline__ Vec vec(const real* __restrict__ p) {
    Vec o;
    for (int j = 0; j < 2; j++) {
        const uint4 x = ((const uint4*)p)[j];
        const unsigned y[4] = {x.x, x.y, x.z, x.w};
        for (int i = 0; i < 4; i++) { o.v[8 * j + 2 * i] = load((u16)y[i]); o.v[8 * j + 2 * i + 1] = load((u16)(y[i] >> 16)); }
    }
    return o;
}
static __device__ __forceinline__ void put(real* __restrict__ p, const Vec& a, float s) {
    for (int j = 0; j < 2; j++) {
        unsigned y[4];
        for (int i = 0; i < 4; i++) y[i] = store(a.v[8 * j + 2 * i] * s) | (unsigned)store(a.v[8 * j + 2 * i + 1] * s) << 16;
        ((uint4*)p)[j] = make_uint4(y[0], y[1], y[2], y[3]);
    }
}
#else
static __device__ __forceinline__ Vec vec(const real* __restrict__ p) {
    Vec o;
    for (int j = 0; j < 4; j++) {
        const float4 x = ((const float4*)p)[j];
        o.v[4 * j] = x.x; o.v[4 * j + 1] = x.y; o.v[4 * j + 2] = x.z; o.v[4 * j + 3] = x.w;
    }
    return o;
}
static __device__ __forceinline__ void put(real* __restrict__ p, const Vec& a, float s) {
    for (int j = 0; j < 4; j++)
        ((float4*)p)[j] = make_float4(a.v[4 * j] * s, a.v[4 * j + 1] * s, a.v[4 * j + 2] * s, a.v[4 * j + 3] * s);
}
#endif
"""

_ATTEND = r"""
// One thread per (transition, head), a warp per head: neighbouring transitions mostly read the same row of `memory`.
extern "C" __global__ void attend(real* __restrict__ out, const real* __restrict__ query, const real* __restrict__ memory,
                                  const real* __restrict__ code_key, const real* __restrict__ code_value,
                                  const int* __restrict__ row, const u8* __restrict__ code, int T)
{
    const int t = blockIdx.x * 32 + (threadIdx.x & 31), h = threadIdx.x >> 5;
    if (t >= T) return;
    Vec q = vec(query + t * 128 + h * 16), a = {};
    for (int i = 0; i < 16; i++) q.v[i] *= SCALE * 1.44269504f;     // exp(x) = 2^(x log2 e)
    const real* m = memory + (row[t] * FX * 2) * 128 + h * 16;
    float sum = 0, top = 0;                                         // weights are relative to 2^top
    for (int k = 0; k < FX; k++, m += 256) {
        const int c = code[t * FX + k] * 128 + h * 16;
        const Vec key = vec(m), ckey = vec(code_key + c), value = vec(m + 128), cvalue = vec(code_value + c);
        float x = 0;
        for (int i = 0; i < 16; i++) x += q.v[i] * (key.v[i] + ckey.v[i]);
        if (k == 0) top = x;
        if (x > top + 60) {                                         // keeps the sums finite
            const float s = exp2f(top - x);
            sum *= s;
            top = x;
            for (int i = 0; i < 16; i++) a.v[i] *= s;
        }
        const float w = exp2f(x - top);
        sum += w;
        for (int i = 0; i < 16; i++) a.v[i] += w * (value.v[i] + cvalue.v[i]);
    }
    put(out + t * 128 + h * 16, a, 1 / sum);
}
"""

_BIAS = r"""
struct Row { float4 a, b; };                            // 8 heads
static __device__ __forceinline__ Row row(const float4* __restrict__ t, int i) { return { t[2 * i], t[2 * i + 1] }; }

// One thread per (row, query, key). A pair's bias is the sum of a row of `base` and one of `mod` (see BiasKernel).
extern "C" __global__ void bias(
    real* __restrict__ out0, real* __restrict__ out1, const float4* __restrict__ base0, const float4* __restrict__ base1,
    const float4* __restrict__ mod0, const float4* __restrict__ mod1,
    const u8* __restrict__ tile_owner, const u8* __restrict__ ev_key, const short* __restrict__ discard, const short* __restrict__ link,
    const u8* __restrict__ seat_key, const u8* __restrict__ seat_phase, const u8* __restrict__ safety, int R, int E)
{
    const int S = FX + E;
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= R * S * S) return;
    const int k = at % S, q = at / S % S, r = at / (S * S);
    const int j = k - FX, i = q - FX;                   // event number - 1 of an event key / query
    int base, mod = 0;
    if (q < FX && k < FX) {
        const u8* safe = safety + r * (FX - TILE0) * 3;
        int s = 0;
        if (q > SEAT0 && q < TILE0 && k >= TILE0) s = safe[(k - TILE0) * 3 + q - SEAT0 - 1];
        if (k > SEAT0 && k < TILE0 && q >= TILE0) s = safe[(q - TILE0) * 3 + k - SEAT0 - 1];
        base = (q * FX + k) * 4 + s;
    } else if (q < FX) {
        const int e = r * E + j;
        base = AT_FE + q * PAIRS + tile_owner[e];
        mod = MOD_FE + ev_key[e];
        if (q >= SEAT0 && q < TILE0) mod += 17 * (1 + seat_key[(r * 4 + q - SEAT0) * E + j]);
    } else if (k < FX) {
        const int e = r * E + i;
        base = AT_EF + k * PAIRS + tile_owner[e];
        if (k >= SEAT0 && k < TILE0) mod = MOD_EF + seat_phase[e * 4 + k - SEAT0];
    } else {
        const int e = r * E + i, f = r * E + j;
        const int far = min(max(j - i, -8), 8) + 8;
        base = AT_EE + tile_owner[e] * PAIRS + tile_owner[f];
        mod = MOD_EE + ((ev_key[f] >> 2) * 8 + (j + 1 > discard[e]) + 2 * (link[e] == j + 1) + 4 * (link[f] == i + 1)) * 17 + far;
    }
    const Row x = row(base0, base), y = row(mod0, mod);
    const int plane = S * S;
    real* o = out0 + r * 8 * plane + q * S + k;
#define PUT(n, part, c) o[n * plane] = store(x.part.c + y.part.c);
    PUT(0, a, x) PUT(1, a, y) PUT(2, a, z) PUT(3, a, w) PUT(4, b, x) PUT(5, b, y) PUT(6, b, z) PUT(7, b, w)
#undef PUT
    if (q >= FX) return;
    const Row u = row(base1, base), v = row(mod1, mod);
    const int part1 = FX * S;
    o = out1 + r * 8 * part1 + q * S + k;
#define PUT(n, part, c) o[n * part1] = store(u.part.c + v.part.c);
    PUT(0, a, x) PUT(1, a, y) PUT(2, a, z) PUT(3, a, w) PUT(4, b, x) PUT(5, b, y) PUT(6, b, z) PUT(7, b, w)
#undef PUT
}
"""

_PACK = r"""
// One thread per output element. `columns`: per element of a row, the input column and where the value comes from: >= 0 an
// offset into the table (of the column's first id), else FLAG, SCALAR or EXACT.
extern "C" __global__ void pack(real* __restrict__ out, const real* __restrict__ table, const u8* __restrict__ category,
                                const u16* __restrict__ scalar, const float* __restrict__ exact, const int2* __restrict__ columns,
                                int n, int width, int embedding, int categories, int scalars, int exacts)
{
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n * width) return;
    const int t = at / width;
    const int2 c = columns[at - t * width];
    if (c.y >= 0) out[at] = table[category[t * categories + c.x] * embedding + c.y];
    else if (c.y == FLAG) out[at] = store((float)category[t * categories + c.x]);
    else if (c.y == SCALAR) { const unsigned x = (unsigned)scalar[t * scalars + c.x] << 16; out[at] = store(*(const float*)&x); }
    else out[at] = store(exact[t * exacts + c.x]);
}
"""


# The same three for v4.0, whose networks run side by side (N of them) and whose transitions have codes per tile as well.
_ATTEND4 = r"""
// One thread per (transition, head), a row of blocks per network. `table`: per network and code, a key and a value.
extern "C" __global__ void attend4(real* __restrict__ out, const real* __restrict__ query, const real* __restrict__ memory,
                                   const real* __restrict__ table, const int* __restrict__ row, const u8* __restrict__ code,
                                   int T, int codes, int segments)
{
    const int t = blockIdx.x * 32 + (threadIdx.x & 31), h = threadIdx.x >> 5;
    if (t >= T) return;
    const int net = blockIdx.y, head = h * 16;
    Vec q = vec(query + (net * T + t) * 128 + head), a = {};
    for (int i = 0; i < 16; i++) q.v[i] *= SCALE * 1.44269504f;     // exp(x) = 2^(x log2 e)
    const real* m = memory + row[t] * (FX * 2 * N) * 128 + net * 128 + head;
    const real* own = table + net * codes * 256 + head;
    code += t * CODES;
    float sum = 0, top = 0;                                         // weights are relative to 2^top
    for (int k = 0; k < FX; k++, m += 256 * N) {
        Vec key = vec(m), value = vec(m + 128 * N);
        const int more = k >= TILE0 ? segments : 0;
        for (int s = -1; s < more; s++) {
            const real* c = own + code[s < 0 ? k : FX + s * (FX - TILE0) + k - TILE0] * 256;
            const Vec x = vec(c), y = vec(c + 128);
            for (int i = 0; i < 16; i++) { key.v[i] += x.v[i]; value.v[i] += y.v[i]; }
        }
        float x = 0;
        for (int i = 0; i < 16; i++) x += q.v[i] * key.v[i];
        if (k == 0) top = x;
        if (x > top + 60) {                                         // keeps the sums finite
            const float s = exp2f(top - x);
            sum *= s;
            top = x;
            for (int i = 0; i < 16; i++) a.v[i] *= s;
        }
        const float w = exp2f(x - top);
        sum += w;
        for (int i = 0; i < 16; i++) a.v[i] += w * value.v[i];
    }
    put(out + (net * T + t) * 128 + head, a, 1 / sum);
}
"""

_BIAS4 = r"""
// One thread per (network, row, query, key). The bias is the sum of a row of `base` and one of `mod`, which hold 8 heads of
// every network of layer 0, then of layer 1 (`v4.Backbone._bias_tables`).
extern "C" __global__ void bias4(real* __restrict__ out, const float4* __restrict__ base, const float4* __restrict__ mod,
                                 const u8* __restrict__ tile_owner, const u8* __restrict__ ev_key, const u8* __restrict__ seat_key,
                                 const u8* __restrict__ safety, int R, int E)
{
    const int S = FX + E, plane = FX * S;
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= N * R * plane) return;
    const int k = at % S, q = at / S % FX, b = at / plane, r = b % R, net = b / R;
    int i, j = 0;
    if (k < FX) {
        const u8* safe = safety + r * (FX - TILE0) * 3;
        i = (q * FX + k) * 4;
        if (q > SEAT0 && q < TILE0 && k >= TILE0) i += safe[(k - TILE0) * 3 + q - SEAT0 - 1];
        if (k > SEAT0 && k < TILE0 && q >= TILE0) i += safe[(q - TILE0) * 3 + k - SEAT0 - 1];
    } else {
        const int e = r * E + k - FX;
        i = FX * FX * 4 + q * PAIRS + tile_owner[e];
        j = 1 + ev_key[e];
        if (q >= SEAT0 && q < TILE0) j += KEYS * (seat_key[(r * 4 + q - SEAT0) * E + k - FX] & 1);
    }
    for (int layer = 0; layer < 2; layer++) {
        const int c = 2 * (layer * N + net);
        const float4 x0 = base[i * 4 * N + c], x1 = base[i * 4 * N + c + 1], y0 = mod[j * 4 * N + c], y1 = mod[j * 4 * N + c + 1];
        real* o = out + (layer * N * R + b) * 8 * plane + q * S + k;
#define PUT(n, a, b, c) o[n * plane] = store(a.c + b.c);
        PUT(0, x0, y0, x) PUT(1, x0, y0, y) PUT(2, x0, y0, z) PUT(3, x0, y0, w)
        PUT(4, x1, y1, x) PUT(5, x1, y1, y) PUT(6, x1, y1, z) PUT(7, x1, y1, w)
#undef PUT
    }
}
"""

_PACK4 = r"""
// `pack` for N networks, whose tables are side by side; the dense columns are multiplied by `scale`.
extern "C" __global__ void pack4(real* __restrict__ out, const real* __restrict__ table, const u8* __restrict__ category,
                                 const u16* __restrict__ scalar, const float* __restrict__ exact, const int2* __restrict__ columns,
                                 const float* __restrict__ scale, int n, int width, int embedding, int categories, int scalars, int exacts)
{
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= N * n * width) return;
    const int net = at / (n * width), t = at / width % n, x = at % width;
    const int2 c = columns[x];
    if (c.y >= 0) out[at] = table[(category[t * categories + c.x] * N + net) * embedding + c.y];
    else if (c.y == FLAG) out[at] = store((float)category[t * categories + c.x] * scale[x]);
    else if (c.y == SCALAR) { const unsigned v = (unsigned)scalar[t * scalars + c.x] << 16; out[at] = store(*(const float*)&v); }
    else out[at] = store(exact[t * exacts + c.x]);
}
"""


def _compile(source: str, name: str, **defines):
    return compile_kernel(_COMMON + source, name, **defines)


class BiasKernel:
    """``Fused.bias`` in one pass, float32 or float16. torch looks every pair up in one 20 MB table; here the same sums are
    two lookups in float32 tables (1.5 MB and 25 kB) that stay in the L2 cache, and are rounded once."""

    BLOCK = 256

    def __init__(self, fused):
        from . import fused as F
        if fused.h != 8 or fused.dtype not in (torch.float32, torch.float16):
            raise ValueError(f"no bias kernel for {fused.h} heads of {fused.dtype}")
        self.dtype, self.device, h = fused.dtype, fused.device, fused.h
        t = fused.parts
        # rows of `mod`: 0 | fixed x event: [no seat, seat_key] * 17 + ev_key | event x fixed: seat_phase
        #                | event x event: (its code * 17) + clamped distance
        no = torch.zeros(1, 2 * h)
        fe = torch.cat([t["key"][None], t["after"] + t["key"][None]]).reshape(-1, 2 * h)
        delta = torch.arange(-8, 9)
        step = sum((delta.abs() >= s).long() for s in (1, 2, 4, 8))
        distance = fused._seg(5, torch.sign(delta) * step + 5)
        ee = (t["small"][:, None] + distance[None]).reshape(-1, 2 * h)
        mods, bases = [no, fe, t["phase"].reshape(-1, 2 * h), ee], [t["ff"], t["fe"], t["ef"], t["ee"]]
        starts = lambda x: [sum(len(p.reshape(-1, 2 * h)) for p in x[:i]) for i in range(len(x))]       # noqa: E731
        (_, m_fe, m_ef, m_ee), (_, b_fe, b_ef, b_ee) = starts(mods), starts(bases)
        join = lambda x, a, b: torch.cat([p.reshape(-1, 2 * h) for p in x])[:, a:b].contiguous().to(fused.device)   # noqa: E731
        self.tables = [join(bases, 0, h), join(bases[:3], h, 2 * h), join(mods, 0, h), join(mods[:3], h, 2 * h)]
        self.kernel = _compile(_BIAS, "bias", HALF=int(fused.dtype == torch.float16), FX=F.FX, SEAT0=F.SEAT0, TILE0=F.TILE0,
                               PAIRS=F.N_TILE_OWNER, AT_FE=b_fe, AT_EF=b_ef, AT_EE=b_ee, MOD_FE=m_fe, MOD_EF=m_ef, MOD_EE=m_ee)

    def __call__(self, d, R: int, E: int):
        from . import fused as F
        S = F.FX + E
        b0 = torch.empty(R, 8, S, S, dtype=self.dtype, device=self.device)
        b1 = torch.empty(R, 8, F.FX, S, dtype=self.dtype, device=self.device)
        inputs = [d[k] for k in ("ev_tile_owner", "ev_key", "ev_discard", "ev_link", "seat_key", "seat_phase", "safety")]
        self.kernel(grid=(-(-R * S * S // self.BLOCK), 1, 1), block=(self.BLOCK, 1, 1), args=[b0, b1, *self.tables, *inputs, R, E])
        return b0, b1


class AttendKernel:
    """``FusedHead._attend`` in one pass, summed in float32."""

    def __init__(self, fused):
        from . import fused as F
        from .model import HEAD, SCALE
        if fused.h != 8 or HEAD != 16 or fused.dtype not in (torch.float32, torch.float16):
            raise ValueError(f"no attention kernel for {fused.h} heads of {HEAD} in {fused.dtype}")
        self.tables = [fused.r["05candidate_codeKey"].contiguous(), fused.r["05candidate_codeValue"].contiguous()]
        self.kernel = _compile(_VEC + _ATTEND, "attend", HALF=int(fused.dtype == torch.float16), FX=F.FX, SCALE=f"{SCALE!r}f")

    def __call__(self, q, d, memory):
        out = torch.empty_like(q)
        self.kernel(grid=(-(-len(q) // 32), 1, 1), block=(256, 1, 1), args=[out, q, memory, *self.tables, d["row"], d["code"], len(q)])
        return out


class PackKernel:
    """``Fused.pack`` in one pass, from the encoder's bytes."""

    BLOCK, FLAG, SCALAR, EXACT = 256, -1, -2, -3

    def __init__(self, fused):
        self.dtype, self.device, self.packs, self.columns = fused.dtype, fused.device, fused.columns, {}
        self.kernel = _compile(_PACK, "pack", HALF=int(fused.dtype == torch.float16), FLAG=self.FLAG, SCALAR=self.SCALAR)

    def _columns(self, kind, embedding: int, scalars: int, exacts: int):
        if kind not in self.columns:
            embedded, offsets, flags = (x.tolist() for x in self.packs[kind])
            out = [(c, o * embedding + i) for c, o in zip(embedded, offsets) for i in range(embedding)]
            out += [(c, self.FLAG) for c in flags] + [(c, self.SCALAR) for c in range(scalars)] + [(c, self.EXACT) for c in range(exacts)]
            self.columns[kind] = torch.tensor(out, dtype=torch.int32, device=self.device)
        return self.columns[kind]

    def __call__(self, kind, table, category, scalar, exact=None):
        n, exacts = len(category), 0 if exact is None else exact.shape[1]
        columns = self._columns(kind, table.shape[1], scalar.shape[1], exacts)
        out = torch.empty(n, len(columns), dtype=self.dtype, device=self.device)
        self.kernel(grid=(-(-out.numel() // self.BLOCK), 1, 1), block=(self.BLOCK, 1, 1),
                    args=[out, table, category, scalar, category if exact is None else exact, columns, n, len(columns),
                          table.shape[1], category.shape[1], scalar.shape[1], exacts])
        return out


class Kernels4:
    """``v4``'s attention biases (``Backbone.bias``), attention of the transitions (``Head.attend``) and packing (``_Ops.pack``)."""

    BLOCK = 256

    def __init__(self, networks: int, dtype, codes: int):
        from . import v4 as F
        if dtype not in (torch.float32, torch.float16) or F.HEADS != 8 or F.HEAD != 16:
            raise ValueError(f"no kernels for {F.HEADS} heads of {F.HEAD} in {dtype}")
        self.dtype, self.N = dtype, networks
        both = dict(HALF=int(dtype == torch.float16), N=networks, FX=F.FX, TILE0=F.TILE0)
        self._attend = _compile(_VEC + _ATTEND4, "attend4", SCALE="0.25f", CODES=codes, **both)
        self._bias = _compile(_BIAS4, "bias4", SEAT0=F.SEAT0, PAIRS=F.N_TILE_OWNER, KEYS=F.KEYS, **both)
        self._pack = _compile(_PACK4, "pack4", FLAG=PackKernel.FLAG, SCALAR=PackKernel.SCALAR, **both)
        self._columns = {}

    def _run(self, kernel, out, n: int, args):
        kernel(grid=(-(-n // self.BLOCK), 1, 1), block=(self.BLOCK, 1, 1), args=[out, *args])
        return out

    def bias(self, d, R: int, E: int, base, mod):
        """``base``, ``mod``: the tables in float32."""
        from . import v4 as F
        S = F.FX + E
        out = torch.empty(2, self.N * R, 8, F.FX, S, dtype=self.dtype, device=base.device)
        return self._run(self._bias, out, self.N * R * F.FX * S,
                         [base, mod, *(d[k] for k in ("ev_tile_owner", "ev_key", "seat_key", "safety")), R, E])

    def attend(self, q, d, memory, table, segments: int):
        """``q`` [N, T, 128]; ``table`` [N, codes, 2, 128]."""
        out, n = torch.empty_like(q), q.shape[1]
        self._attend(grid=(-(-n // 32), self.N, 1), block=(256, 1, 1),
                     args=[out, q, memory, table, d["row"], d["code"], n, table.shape[1], segments])
        return out

    def pack(self, columns, category, scalar, exact=None):
        table, embedded, offsets, dense, scale = columns
        n, scalars, exacts = len(category), scalar.shape[1], 0 if exact is None else exact.shape[1]
        size = table.shape[1] // self.N
        if id(table) not in self._columns:
            out = [(c, o * self.N * size + i) for c, o in zip(embedded.tolist(), offsets.tolist()) for i in range(size)]
            scales = [0.0] * len(out) + scale.tolist() + [0.0] * (scalars + exacts)
            out += [(c, PackKernel.FLAG) for c in dense.tolist()] + [(c, PackKernel.SCALAR) for c in range(scalars)]
            out += [(c, PackKernel.EXACT) for c in range(exacts)]
            self._columns[id(table)] = (torch.tensor(out, dtype=torch.int32, device=table.device),
                                        torch.tensor(scales, dtype=torch.float32, device=table.device), table)
        where, scales, _ = self._columns[id(table)]
        out = torch.empty(self.N, n, len(where), dtype=self.dtype, device=table.device)
        return self._run(self._pack, out, out.numel(), [table, category, scalar, category if exact is None else exact, where, scales,
                                                        n, len(where), size, category.shape[1], scalars, exacts])
