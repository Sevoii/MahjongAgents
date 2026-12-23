# SPDX-License-Identifier: MIT
"""CUDA kernels for the fp16 path of ``FastMikiri``, compiled at run time by torch (NVRTC, which it ships). The torch
operations they replace stay in ``fast.py`` as the reference (``FastMikiri(kernels=False)``)."""
from __future__ import annotations

import torch

_COMMON = r"""
typedef unsigned short half_t;
static __device__ __forceinline__ float wide(half_t x) { float y; asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(x)); return y; }
static __device__ __forceinline__ half_t narrow(float x) { half_t y; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(y) : "f"(x)); return y; }

struct Eight { float v[8]; };
static __device__ __forceinline__ Eight eight(const half_t* __restrict__ p) {
    const uint4 x = *(const uint4*)p;
    Eight o;
    o.v[0] = wide((half_t)x.x); o.v[1] = wide((half_t)(x.x >> 16)); o.v[2] = wide((half_t)x.y); o.v[3] = wide((half_t)(x.y >> 16));
    o.v[4] = wide((half_t)x.z); o.v[5] = wide((half_t)(x.z >> 16)); o.v[6] = wide((half_t)x.w); o.v[7] = wide((half_t)(x.w >> 16));
    return o;
}
static __device__ __forceinline__ void store8(half_t* __restrict__ p, const float* v) {
    #define PAIR(i) (narrow(v[i]) | (unsigned)narrow(v[i + 1]) << 16)
    *(uint4*)p = make_uint4(PAIR(0), PAIR(2), PAIR(4), PAIR(6));
    #undef PAIR
}
"""

_RING = r"""
// A block of D threads per (row, kv head): its G queries over the first count[row] slots of the row's stream in the ring.
// First every thread scores some of the slots, then every thread sums one value column. All sums are fp32.
extern "C" __global__ void ring_attention(half_t* __restrict__ out, const half_t* __restrict__ query, const half_t* __restrict__ keys,
                                          const half_t* __restrict__ values, const long long* __restrict__ stream,
                                          const long long* __restrict__ count)
{
    __shared__ float weight[G][CAP];
    __shared__ float peak[G][D];
    const int row = blockIdx.x / HEADS, head = blockIdx.x % HEADS, t = threadIdx.x, n = (int)count[row];
    const long long first = (stream[row] * HEADS + head) * CAP * D;
    const half_t* q = query + (long long)blockIdx.x * G * D;
    float score[(CAP + D - 1) / D][G], top[G];
    for (int g = 0; g < G; g++) top[g] = -1e30f;
    for (int i = 0, s = t; s < n; i++, s += D) {
        for (int g = 0; g < G; g++) score[i][g] = 0;
        for (int c = 0; c < D; c += 8) {
            const Eight k = eight(keys + first + s * D + c);
            for (int g = 0; g < G; g++) {
                const Eight x = eight(q + g * D + c);
                for (int j = 0; j < 8; j++) score[i][g] += x.v[j] * k.v[j];
            }
        }
        for (int g = 0; g < G; g++) {
            score[i][g] *= SCALE;                       // 1 / sqrt(D), and log2(e): exp(x) = 2^(x log2 e)
            top[g] = fmaxf(top[g], score[i][g]);
        }
    }
    for (int g = 0; g < G; g++) peak[g][t] = top[g];
    __syncthreads();
    for (int g = 0; g < G; g++)
        for (int i = 0; i < D; i++) top[g] = fmaxf(top[g], peak[g][i]);
    for (int i = 0, s = t; s < n; i++, s += D)
        for (int g = 0; g < G; g++) weight[g][s] = exp2f(score[i][g] - top[g]);
    __syncthreads();
    float sum[G] = {}, total[G] = {};
    for (int s = 0; s < n; s++) {
        const float v = wide(values[first + s * D + t]);
        for (int g = 0; g < G; g++) { sum[g] += weight[g][s] * v; total[g] += weight[g][s]; }
    }
    for (int g = 0; g < G; g++) out[(long long)blockIdx.x * G * D + g * D + t] = narrow(sum[g] / total[g]);
}
"""

_NORM = r"""
// x[i] / sqrt(mean(x^2) + eps) [* gain] of `n` vectors of D, T threads each, D / T elements a thread
static __device__ __forceinline__ float over_threads(float x) {
    for (int o = 1; o < T; o <<= 1) x += __shfl_xor_sync(0xffffffff, x, o);
    return x;
}
extern "C" __global__ void rms_norm(half_t* __restrict__ out, const half_t* __restrict__ x, int n)
{
    const int at = blockIdx.x * blockDim.x + threadIdx.x, i = at / T, t = at % T, P = D / T;
    if (i >= n) return;                                             // (whole vectors: T threads leave together)
    Eight e[P / 8];
    float sum = 0;
    for (int c = 0; c < P / 8; c++) {
        e[c] = eight(x + (long long)i * D + t * P + c * 8);
        for (int j = 0; j < 8; j++) sum += e[c].v[j] * e[c].v[j];
    }
    const float s = rsqrtf(over_threads(sum) / D + EPS);
    for (int c = 0; c < P / 8; c++) {
        for (int j = 0; j < 8; j++) e[c].v[j] *= s;
        store8(out + (long long)i * D + t * P + c * 8, e[c].v);
    }
}
"""

_HEADS = r"""
// Heads of `qkv` [rows * KEYS, (NQ + 2 * NK) * D]: q and k normed with their gains. 4 threads a head, each with 8 elements of the
// lower half and the 8 they are rotated with. Spatial: q and k in place. Temporal: q rotated into `out`; k (rotated) and
// v rounded to bf16 into the ring slot of their stream.
static __device__ __forceinline__ float over4(float x) {
    x += __shfl_xor_sync(0xffffffff, x, 1);
    return x + __shfl_xor_sync(0xffffffff, x, 2);
}
static __device__ __forceinline__ float bf16(float x) {
    const unsigned u = *(const unsigned*)&x, r = (u + 0x7fff + (u >> 16 & 1)) & 0xffff0000;
    return *(const float*)&r;
}
extern "C" __global__ void heads(half_t* __restrict__ qkv, half_t* __restrict__ out, half_t* __restrict__ keys, half_t* __restrict__ values,
                                 const float* __restrict__ gain_q, const float* __restrict__ gain_k, const float* __restrict__ cosine,
                                 const float* __restrict__ sine, const long long* __restrict__ stream, const long long* __restrict__ slot, int rows)
{
    const int PER = TEMPORAL ? NQ + 2 * NK : NQ + NK;               // heads to do (spatial: v stays)
    const int at = blockIdx.x * blockDim.x + threadIdx.x, t = (at & 3) * 8, i = at >> 2, token = i / PER, h = i % PER;
    if (token >= rows * KEYS) return;
    half_t* p = qkv + ((long long)token * (NQ + 2 * NK) + h) * D + t;
    Eight a = eight(p), b = eight(p + D / 2);
    const int row = token / KEYS, key = token % KEYS;
    float sum = 0;
    for (int j = 0; j < 8; j++) sum += a.v[j] * a.v[j] + b.v[j] * b.v[j];
    sum = over4(sum);                                               // (by every thread: warps mix q, k and v heads)
    if (h < NQ + NK) {
        const float s = rsqrtf(sum / D + EPS);
        const float* g = (h < NQ ? gain_q : gain_k) + t;
        for (int j = 0; j < 8; j++) { a.v[j] *= s * g[j]; b.v[j] *= s * g[D / 2 + j]; }
        if (TEMPORAL)
            for (int j = 0; j < 8; j++) {
                const float c = cosine[row * (D / 2) + t + j], n = sine[row * (D / 2) + t + j], x = a.v[j], y = b.v[j];
                a.v[j] = c * x - n * y;
                b.v[j] = n * x + c * y;
            }
    }
    half_t* to = p;
    if (TEMPORAL && h < NQ) to = out + ((long long)token * NQ + h) * D + t;
    else if (TEMPORAL) {
        const int k = (h - NQ) % NK;
        to = (h < NQ + NK ? keys : values) + ((stream[row] * (KEYS * NK) + key * NK + k) * CAP + slot[row]) * D + t;
        for (int j = 0; j < 8; j++) { a.v[j] = bf16(a.v[j]); b.v[j] = bf16(b.v[j]); }
    }
    store8(to, a.v);
    store8(to + D / 2, b.v);
}
"""

_EMBED = r"""
// Per (row, key): the sum of the table rows of its cells plus the key's own, a block of 64 threads with W / 64 elements each.
extern "C" __global__ void embed(half_t* __restrict__ out, const float* __restrict__ table, const float* __restrict__ key_table,
                                 const long long* __restrict__ cells)
{
    const int key = blockIdx.x % KEYS, P = W / 64, c = threadIdx.x * P;
    const long long* cell = cells + (long long)blockIdx.x * SLOTS;
    float sum[P] = {};
    for (int s = 0; s < SLOTS; s++) {
        const long long v = cell[s];
        if (v < 0) continue;                                        // an empty slot
        const float4* row = (const float4*)(table + v * W + c);
        for (int j = 0; j < P / 4; j++) { const float4 x = row[j]; sum[4 * j] += x.x; sum[4 * j + 1] += x.y; sum[4 * j + 2] += x.z; sum[4 * j + 3] += x.w; }
    }
    for (int j = 0; j < P; j++) sum[j] += key_table[key * W + c + j];
    for (int j = 0; j < P; j += 8) store8(out + (long long)blockIdx.x * W + c + j, sum + j);
}
"""


def _compile(source: str, name: str, **defines):
    return torch.cuda._compile_kernel("".join(f"#define {k} {v}\n" for k, v in defines.items()) + _COMMON + source, name)


class RingAttention:
    """Attention of ``q`` [B, heads, G, D] over each row's history, read where it lies in the ring [streams, heads, cap, D]:
    ``scaled_dot_product_attention(q, k[stream], v[stream])`` over the first ``count`` slots, without the copy that
    ``k[stream]`` makes and without reading the slots that hold nothing yet. All fp16, ``stream`` / ``count`` int64."""

    def __init__(self, heads: int, group: int, cap: int, dim: int):
        if dim % 8:
            raise ValueError("the head dimension must be a multiple of 8")
        self.heads, self.dim = heads, dim
        defines = dict(HEADS=heads, G=group, CAP=cap, D=dim, SCALE=f"{1.4426950408889634 * dim ** -0.5!r}f")
        self.kernel = _compile(_RING, "ring_attention", **defines)

    def __call__(self, q, keys, values, stream, count):
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        self.kernel(grid=(len(q) * self.heads, 1, 1), block=(self.dim, 1, 1),
                    args=[out, q.contiguous(), keys, values, stream.contiguous(), count.contiguous()])
        return out


class RmsNorm:
    """``rms_norm`` of contiguous vectors of ``dim``, no gain."""

    THREADS = 32

    def __init__(self, dim: int, eps: float):
        if dim % (8 * self.THREADS):
            raise ValueError(f"the width must be a multiple of {8 * self.THREADS}")
        self.dim = dim
        self.kernel = _compile(_NORM, "rms_norm", D=dim, T=self.THREADS, EPS=f"{eps!r}f")

    def __call__(self, x):
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        n = x.numel() // self.dim
        self.kernel(grid=(-(-n // 4), 1, 1), block=(4 * self.THREADS, 1, 1), args=[out, x.contiguous(), n])
        return out


class Heads:
    """The heads of a ``qkv`` projection [B, keys, (q + 2 kv) * D]: norms of q and k (gains included) and, with ``cap`` (the
    ring's slots), the temporal rotation and the writes of k / v into the ring."""

    def __init__(self, keys: int, q_heads: int, kv_heads: int, dim: int, eps: float, cap: int = 0):
        if dim != 64:
            raise ValueError("written for heads of 64")
        self.keys, self.q, self.kv, self.dim, self.temporal = keys, q_heads, kv_heads, dim, cap > 0
        self.kernel = _compile(_HEADS, "heads", KEYS=keys, NQ=q_heads, NK=kv_heads, D=dim, EPS=f"{eps!r}f", CAP=cap, TEMPORAL=int(cap > 0))

    def _run(self, qkv, args):
        n = len(qkv) * self.keys * (self.q + self.kv * (2 if self.temporal else 1))
        self.kernel(grid=(-(-n // 32), 1, 1), block=(128, 1, 1), args=[qkv, *args, len(qkv)])

    def spatial(self, qkv, gain_q, gain_k):
        """Norms q and k in place."""
        self._run(qkv, [qkv, qkv, qkv, gain_q, gain_k, gain_q, gain_q, qkv, qkv])

    def temporal_(self, qkv, gain_q, gain_k, rope, ring_k, ring_v, stream, slot):
        """q, rotated: [B, keys, q_heads, D]. ``rope``: cosines and sines [B, D / 2]; k and v go into ``slot`` of the ring."""
        q = torch.empty(len(qkv), self.keys, self.q, self.dim, dtype=qkv.dtype, device=qkv.device)
        self._run(qkv, [q, ring_k, ring_v, gain_q, gain_k, *rope, stream, slot])
        return q


class Embed:
    """Sum of the table rows of every key's cells [B, keys, slots] int64 (negative: empty) plus the key's embedding, in fp16."""

    def __init__(self, keys: int, slots: int, width: int):
        if width % 512:
            raise ValueError("the width must be a multiple of 512")
        self.shape = keys, width
        self.kernel = _compile(_EMBED, "embed", KEYS=keys, SLOTS=slots, W=width)

    def __call__(self, cells, table, key_table):
        out = torch.empty(len(cells), *self.shape, dtype=torch.float16, device=cells.device)
        self.kernel(grid=(len(cells) * self.shape[0], 1, 1), block=(64, 1, 1), args=[out, table, key_table, cells.contiguous()])
        return out
