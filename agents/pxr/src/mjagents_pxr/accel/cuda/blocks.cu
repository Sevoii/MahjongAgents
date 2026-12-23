// The policy's transformer blocks as CUDA kernels that keep every intermediate in registers (fp16 operands and fp32 sums; built
// with -DPXR_BF16: bf16 operands, and the attention's lse written).
//
// A block is two kernels: `attention`, and `tokens`: what is done to each token on its own, from the attention's output to the next
// attention's queries, keys and values:
//     x += a Wo^T;   h = n1(x);   x += (silu(h G^T) * (h U^T)) D^T;   q, k, v = n2(x) Wqkv^T
// One warp takes 16 tokens.  Operands stay in the tensor cores' own fragment layout (mma.m16n8k16): the accumulator of one product is the
// left operand of the next, so nothing is written to memory in between.  Layouts of a 16 x 16 tile, 4 words (8 halves) per thread t:
//     A (rows i, columns k)   [i = t/4: k = 2(t%4), +1] [i + 8: the same] [i: k + 8] [i + 8: k + 8]
//     B (columns n, rows k)   [n = t/4: k = 2(t%4), +1] [n: k + 8] [n + 8: k] [n + 8: k + 8]
// Queries are stored as A (token, dim), keys as B (n = token, k = dim), values as B (n = dim, k = token).
// Built by mjagents_pxr.model.cuda_blocks.
#include <cuda_fp16.h>
#include <cstdint>
typedef uint32_t u32;

// what a kernel only reads
__device__ __forceinline__ uint4 rd(const uint4* p) { return __ldg(p); }

typedef uint16_t h16;                                              // a half in the operands' format
#ifdef PXR_BF16
#define MMA "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
constexpr bool KEEP = true;
__device__ __forceinline__ u32 pack(float a, float b) { u32 d; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(b), "f"(a)); return d; }
__device__ __forceinline__ void unpack(u32 v, float& a, float& b) { a = __uint_as_float(v << 16); b = __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ float from16(h16 a) { return __uint_as_float((u32)a << 16); }
#else
#define MMA "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
constexpr bool KEEP = false;
__device__ __forceinline__ u32 pack(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *(u32*)&h; }
__device__ __forceinline__ void unpack(u32 v, float& a, float& b) { __half2 h = *(__half2*)&v; a = __half2float(__low2half(h)); b = __half2float(__high2half(h)); }
__device__ __forceinline__ float from16(h16 a) { return __half2float(*(__half*)&a); }
#endif
__device__ __forceinline__ void mma(float* c, const u32* a, u32 b0, u32 b1) {   // c (16 x 8) += a (16 x 16) b (16 x 8)
  asm volatile(MMA " {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// accumulators of a 16 x 16 tile (two n8 halves: c[0..3], c[4..7]) -> packed operand: [0] row r cols 0-7, [1] row r+8, [2] row r cols 8-15, [3] row r+8
__device__ __forceinline__ void to_operand(const float* c, u32* a) { a[0] = pack(c[0], c[1]); a[1] = pack(c[2], c[3]); a[2] = pack(c[4], c[5]); a[3] = pack(c[6], c[7]); }

// A 16 x 16 tile with its two indices exchanged: neighboring rows' threads trade halves (then every word is whole), and each thread's words
// all belong to one other thread
__device__ __forceinline__ int turned_at() { const int t = threadIdx.x & 31, g = t >> 2; return (2 * (t & 3) + (g & 1)) * 4 + (g >> 1); }
__device__ __forceinline__ u32 trade(u32 w) { const u32 p = __shfl_xor_sync(~0u, w, 4); return (threadIdx.x & 4) ? (p >> 16) | (w & 0xffff0000u) : (w & 0xffffu) | (p << 16); }
// a tile c (rows i, columns j) stored as B with n = j, k = i
__device__ __forceinline__ void store_turned(uint4* tile, const float* c) {
  const u32 a = trade(pack(c[0], c[1])), b = trade(pack(c[2], c[3])), d = trade(pack(c[4], c[5])), e = trade(pack(c[6], c[7]));
  tile[turned_at()] = make_uint4(a, b, d, e);
}

template <int D> __device__ __forceinline__ void rmsnorm(const float* x, const u32* __restrict__ w, u32* y) {
  // x: D/16 tiles of 8 accumulators; w: the scale packed per tile and thread (2 words: cols of both halves); y: packed operand
  float s0 = 0, s1 = 0;
  for (int t = 0; t < D / 16; t++) { const float* c = x + 8 * t; s0 += c[0] * c[0] + c[1] * c[1] + c[4] * c[4] + c[5] * c[5]; s1 += c[2] * c[2] + c[3] * c[3] + c[6] * c[6] + c[7] * c[7]; }
  for (int k = 1; k < 4; k <<= 1) { s0 += __shfl_xor_sync(~0u, s0, k); s1 += __shfl_xor_sync(~0u, s1, k); }
  s0 = rsqrtf(s0 / D + 1e-6f); s1 = rsqrtf(s1 / D + 1e-6f);
  for (int t = 0; t < D / 16; t++) {
    const float* c = x + 8 * t; float a, b, e, f;
    uint2 q = ((const uint2*)w)[t * 4 + (threadIdx.x & 3)];
    unpack(q.x, a, b); unpack(q.y, e, f);
    y[4 * t] = pack(c[0] * s0 * a, c[1] * s0 * b); y[4 * t + 1] = pack(c[2] * s1 * a, c[3] * s1 * b);
    y[4 * t + 2] = pack(c[4] * s0 * e, c[5] * s0 * f); y[4 * t + 3] = pack(c[6] * s1 * e, c[7] * s1 * f);
  }
}


template <int D> __device__ __forceinline__ void load_acc(const uint4* __restrict__ p, float* acc) {
  for (int j = 0; j < D / 16; j++) { uint4 v = p[32 * j]; float* c = acc + 8 * j; unpack(v.x, c[0], c[1]); unpack(v.y, c[2], c[3]); unpack(v.z, c[4], c[5]); unpack(v.w, c[6], c[7]); }
}

struct TokenWeights { const uint4 *wo; const u32* n1; const uint4 *g, *u, *d; const u32* n2; const uint4* wq; };   // packed (B), norms per tile and t

// 16 R tokens (R groups in a row) through the rest of a block and, if OQ + OK + OV > 0, the projections of the next one (tiles of 16
// outputs: queries, keys, values).  Every weight tile is loaded once for the R groups.
template <int R, int D, int H, int OQ, int OK, int OV> __device__ __forceinline__ void token_groups(const uint4* a, const uint4* x, uint4* xo, const TokenWeights w, uint4* out) {
  constexpr int K = D / 16, O = OQ + OK + OV;
  const int t = threadIdx.x & 31;
  float acc[R][8 * K]; u32 xn[R][4 * K];
#pragma unroll
  for (int r = 0; r < R; r++) load_acc<D>(x + r * K * 32 + t, acc[r]);
  if (H) {
    uint4 nx[R];                                                   // the operand of the next round is always on its way
#pragma unroll
    for (int r = 0; r < R; r++) nx[r] = rd(a + r * K * 32 + t);
#pragma unroll 1
    for (int k = 0; k < K; k++) {
      u32 ak[R][4];
#pragma unroll
      for (int r = 0; r < R; r++) { ak[r][0] = nx[r].x; ak[r][1] = nx[r].y; ak[r][2] = nx[r].z; ak[r][3] = nx[r].w; nx[r] = rd(a + (r * K + min(k + 1, K - 1)) * 32 + t); }
#pragma unroll
      for (int j = 0; j < K; j++) {
        uint4 b = rd(w.wo + ((j * K + k) * 32 + t));
#pragma unroll
        for (int r = 0; r < R; r++) { mma(acc[r] + 8 * j, ak[r], b.x, b.y); mma(acc[r] + 8 * j + 4, ak[r], b.z, b.w); }
      }
    }
#pragma unroll
    for (int r = 0; r < R; r++) rmsnorm<D>(acc[r], w.n1, xn[r]);
#pragma unroll 1
    for (int h = 0; h < H / 16; h++) {
      float cg[R][8], cu[R][8]; u32 y[R][4];
#pragma unroll
      for (int r = 0; r < R; r++)
#pragma unroll
        for (int i = 0; i < 8; i++) cg[r][i] = cu[r][i] = 0;
#pragma unroll
      for (int k = 0; k < K; k++) {
        uint4 bg = rd(w.g + ((h * K + k) * 32 + t)), bu = rd(w.u + ((h * K + k) * 32 + t));
#pragma unroll
        for (int r = 0; r < R; r++) {
          mma(cg[r], xn[r] + 4 * k, bg.x, bg.y); mma(cg[r] + 4, xn[r] + 4 * k, bg.z, bg.w); mma(cu[r], xn[r] + 4 * k, bu.x, bu.y); mma(cu[r] + 4, xn[r] + 4 * k, bu.z, bu.w);
        }
      }
#pragma unroll
      for (int r = 0; r < R; r++) {
#pragma unroll
        for (int i = 0; i < 8; i++) cg[r][i] = cg[r][i] / (1.f + __expf(-cg[r][i])) * cu[r][i];
        to_operand(cg[r], y[r]);
      }
#pragma unroll
      for (int j = 0; j < K; j++) {
        uint4 b = rd(w.d + ((h * K + j) * 32 + t));
#pragma unroll
        for (int r = 0; r < R; r++) { mma(acc[r] + 8 * j, y[r], b.x, b.y); mma(acc[r] + 8 * j + 4, y[r], b.z, b.w); }
      }
    }
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
      for (int j = 0; j < K; j++) { u32 v[4]; to_operand(acc[r] + 8 * j, v); xo[(r * K + j) * 32 + t] = make_uint4(v[0], v[1], v[2], v[3]); }
  }
  if (O) {
#pragma unroll
    for (int r = 0; r < R; r++) rmsnorm<D>(acc[r], w.n2, xn[r]);
#pragma unroll 1
    for (int o = 0; o < O; o++) {
      float c[R][8];
#pragma unroll
      for (int r = 0; r < R; r++)
#pragma unroll
        for (int i = 0; i < 8; i++) c[r][i] = 0;
#pragma unroll
      for (int k = 0; k < K; k++) {
        uint4 b = rd(w.wq + ((o * K + k) * 32 + t));
#pragma unroll
        for (int r = 0; r < R; r++) { mma(c[r], xn[r] + 4 * k, b.x, b.y); mma(c[r] + 4, xn[r] + 4 * k, b.z, b.w); }
      }
#pragma unroll
      for (int r = 0; r < R; r++) {
        uint4* to = out + (r * O + o) * 32;
        if (o < OQ + OK) {
          u32 v[4]; to_operand(c[r], v);
          to[t] = o < OQ ? make_uint4(v[0], v[1], v[2], v[3]) : make_uint4(v[0], v[2], v[1], v[3]);
        } else {                                                  // a value tile
          store_turned(to, c[r]);
        }
      }
    }
  }
}

// groups: 16-token groups per sequence in memory (xgroups: in x); the first `gq` of each sequence are worked on.  R > 1: the groups of all sequences in a
// row (gq = groups), with room for R - 1 more after the last
template <int R, int D, int H, int OQ, int OK, int OV> __global__ void tokens(const uint4* a, const uint4* x, uint4* xo, TokenWeights w, uint4* out, int seqs, int groups, int gq, int xgroups) {
  int n = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R;
  if (n >= seqs * gq) return;
  size_t at = (size_t)(R > 1 ? n : n / gq * groups + n % gq) * 32, xat = R > 1 ? at : (size_t)(n / gq * xgroups + n % gq) * 32;
  token_groups<R, D, H, OQ, OK, OV>(a + at * (D / 16), x + xat * (D / 16), xo + xat * (D / 16), w, out + at * (OQ + OK + OV));
}

// The same on INT8 operands, twice the tensor cores' rate: static scales per channel, found beforehand, folded into the weights.  Sums are
// int32: what is kept of a token across the FFN's products is round(x / r), r the scale of the product's outputs.
//     A (rows i, columns k < 32)   [i = t/4: k = 4(t%4) .. + 3] [i + 8: the same] [i: k + 16] [i + 8: k + 16]
//     B (columns n, rows k < 32)   [n = t/4: k = 4(t%4) .. + 3] [n: k + 16] [n + 8: k] [n + 8: k + 16]
// The 32 columns of an operand are two tiles' in the order their accumulators have them, so that no value changes threads.
__device__ __forceinline__ void mma8(int* c, const u32* a, u32 b0, u32 b1) {  // c (16 x 8) += a (16 x 32) b (32 x 8)
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 sat8(float v) { int r; asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(r) : "f"(v)); return (u32)r; }
__device__ __forceinline__ int nearest(float v) { int r; asm("cvt.rni.s32.f32 %0, %1;" : "=r"(r) : "f"(v)); return r; }
__device__ __forceinline__ u32 bytes(float a, float b, float c, float d) { return __byte_perm(__byte_perm(sat8(a), sat8(b), 0x0040), __byte_perm(sat8(c), sat8(d), 0x0040), 0x5410); }
// two tiles' values v[16] (as accumulators: [tile][half][row r: 2 columns, row r + 8: 2 columns]) -> an operand
__device__ __forceinline__ void to_operand8(const float* v, u32* a) {
  a[0] = bytes(v[0], v[1], v[4], v[5]); a[1] = bytes(v[2], v[3], v[6], v[7]); a[2] = bytes(v[8], v[9], v[12], v[13]); a[3] = bytes(v[10], v[11], v[14], v[15]);
}
__device__ __forceinline__ float pick(const float4& q, int i) { i = (i & 1) + ((i >> 2) << 1); return i == 0 ? q.x : i == 1 ? q.y : i == 2 ? q.z : q.w; }      // of accumulator i
// scales per tile and thread mod 4, four columns each (cuda_blocks.pack_norm)
struct Token8Weights {
  const uint4* wo; const float4 *a_in, *o_in, *o_out;              // the attention's output: 1 / its scale; 1 / the product's outputs' scale and that itself
  const float4* n1; const uint4 *g, *u; const float4 *gs, *us;     // the norm over its output's scale; the scales of g's outputs, and of u's over that of y
  const uint4* d; const float4 *d_in, *d_out;
  const float4* n2; const uint4* wq; const float4* qs;
};
template <int K> __device__ __forceinline__ void rmsnorm8(const float* x, const float4* w, u32* y) {
  float s0 = 0, s1 = 0;
#pragma unroll
  for (int j = 0; j < K; j++) { const float* c = x + 8 * j; s0 += c[0] * c[0] + c[1] * c[1] + c[4] * c[4] + c[5] * c[5]; s1 += c[2] * c[2] + c[3] * c[3] + c[6] * c[6] + c[7] * c[7]; }
  for (int k = 1; k < 4; k <<= 1) { s0 += __shfl_xor_sync(~0u, s0, k); s1 += __shfl_xor_sync(~0u, s1, k); }
  s0 = rsqrtf(s0 / (16 * K) + 1e-6f); s1 = rsqrtf(s1 / (16 * K) + 1e-6f);
#pragma unroll
  for (int j = 0; j < K; j += 2) {
    float v[16];
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const float4 q = w[(j + e) * 4 + (threadIdx.x & 3)];
#pragma unroll
      for (int i = 0; i < 8; i++) v[8 * e + i] = x[8 * (j + e) + i] * ((i & 2) ? s1 : s0) * pick(q, i);
    }
    to_operand8(v, y + 2 * j);
  }
}
// f (R x D accumulators) -> the sums' start, round(f / r)
template <int N> __device__ __forceinline__ void to_sums(const float* f, int* acc, const float4* inv) {
#pragma unroll
  for (int j = 0; j < N; j++) { const float4 r = inv[j * 4 + (threadIdx.x & 3)]; for (int i = 0; i < 8; i++) acc[8 * j + i] = nearest(f[8 * j + i] * pick(r, i)); }
}
template <int N> __device__ __forceinline__ void from_sums(const int* acc, float* f, const float4* scale) {
#pragma unroll
  for (int j = 0; j < N; j++) { const float4 r = scale[j * 4 + (threadIdx.x & 3)]; for (int i = 0; i < 8; i++) f[8 * j + i] = (float)acc[8 * j + i] * pick(r, i); }
}
// as `tokens`
template <int R, int D, int H, int OQ, int OK, int OV> __global__ void tokens8(const uint4* a, const uint4* x, uint4* xo, Token8Weights w, uint4* out, int seqs, int groups, int gq, int xgroups) {
  constexpr int K = D / 16, K2 = K / 2, O = OQ + OK + OV;
  const int n = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R, t = threadIdx.x & 31, q = t & 3;
  if (n >= seqs * gq) return;
  const size_t at = (size_t)(R > 1 ? n : n / gq * groups + n % gq) * 32, xat = R > 1 ? at : (size_t)(n / gq * xgroups + n % gq) * 32;
  a += at * K; x += xat * K; xo += xat * K; out += at * O;
  float f[R][8 * K]; u32 xn[R][2 * K];
#pragma unroll
  for (int r = 0; r < R; r++) load_acc<D>(x + r * K * 32 + t, f[r]);
  if (H) {
    int acc[R][8 * K];
#pragma unroll
    for (int r = 0; r < R; r++) to_sums<K>(f[r], acc[r], w.o_in);
#pragma unroll 1
    for (int k = 0; k < K2; k++) {
      u32 ak[R][4];
      const float4 s0 = w.a_in[2 * k * 4 + q], s1 = w.a_in[(2 * k + 1) * 4 + q];
#pragma unroll
      for (int r = 0; r < R; r++) {
        float v[16];
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const uint4 p = rd(a + (r * K + 2 * k + e) * 32 + t); float* c = v + 8 * e;
          unpack(p.x, c[0], c[1]); unpack(p.y, c[2], c[3]); unpack(p.z, c[4], c[5]); unpack(p.w, c[6], c[7]);
#pragma unroll
          for (int i = 0; i < 8; i++) c[i] *= pick(e ? s1 : s0, i);
        }
        to_operand8(v, ak[r]);
      }
#pragma unroll
      for (int j = 0; j < K; j++) {
        const uint4 b = rd(w.wo + ((j * K2 + k) * 32 + t));
#pragma unroll
        for (int r = 0; r < R; r++) { mma8(acc[r] + 8 * j, ak[r], b.x, b.y); mma8(acc[r] + 8 * j + 4, ak[r], b.z, b.w); }
      }
    }
#pragma unroll
    for (int r = 0; r < R; r++) { from_sums<K>(acc[r], f[r], w.o_out); rmsnorm8<K>(f[r], w.n1, xn[r]); to_sums<K>(f[r], acc[r], w.d_in); }
#pragma unroll 1
    for (int h = 0; h < H / 32; h++) {
      int cg[R][16], cu[R][16]; u32 y[R][4];
#pragma unroll
      for (int r = 0; r < R; r++)
#pragma unroll
        for (int i = 0; i < 16; i++) cg[r][i] = cu[r][i] = 0;
#pragma unroll
      for (int k = 0; k < K2; k++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const uint4 bg = rd(w.g + (((2 * h + e) * K2 + k) * 32 + t)), bu = rd(w.u + (((2 * h + e) * K2 + k) * 32 + t));
#pragma unroll
          for (int r = 0; r < R; r++) {
            const u32* xk = xn[r] + 4 * k; int *g = cg[r] + 8 * e, *u = cu[r] + 8 * e;
            mma8(g, xk, bg.x, bg.y); mma8(g + 4, xk, bg.z, bg.w); mma8(u, xk, bu.x, bu.y); mma8(u + 4, xk, bu.z, bu.w);
          }
        }
      const float4 g0 = w.gs[2 * h * 4 + q], g1 = w.gs[(2 * h + 1) * 4 + q], u0 = w.us[2 * h * 4 + q], u1 = w.us[(2 * h + 1) * 4 + q];
#pragma unroll
      for (int r = 0; r < R; r++) {
        float v[16];
#pragma unroll
        for (int i = 0; i < 16; i++) { const float z = (float)cg[r][i] * pick(i & 8 ? g1 : g0, i & 7); v[i] = z / (1.f + __expf(-z)) * (float)cu[r][i] * pick(i & 8 ? u1 : u0, i & 7); }
        to_operand8(v, y[r]);
      }
#pragma unroll
      for (int j = 0; j < K; j++) {
        const uint4 b = rd(w.d + ((h * K + j) * 32 + t));
#pragma unroll
        for (int r = 0; r < R; r++) { mma8(acc[r] + 8 * j, y[r], b.x, b.y); mma8(acc[r] + 8 * j + 4, y[r], b.z, b.w); }
      }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
      from_sums<K>(acc[r], f[r], w.d_out);
#pragma unroll
      for (int j = 0; j < K; j++) { u32 v[4]; to_operand(f[r] + 8 * j, v); xo[(r * K + j) * 32 + t] = make_uint4(v[0], v[1], v[2], v[3]); }
    }
  }
  if (O) {
#pragma unroll
    for (int r = 0; r < R; r++) rmsnorm8<K>(f[r], w.n2, xn[r]);
#pragma unroll 1
    for (int o = 0; o < O; o++) {
      int s[R][8];
#pragma unroll
      for (int r = 0; r < R; r++)
#pragma unroll
        for (int i = 0; i < 8; i++) s[r][i] = 0;
#pragma unroll
      for (int k = 0; k < K2; k++) {
        const uint4 b = rd(w.wq + ((o * K2 + k) * 32 + t));
#pragma unroll
        for (int r = 0; r < R; r++) { mma8(s[r], xn[r] + 4 * k, b.x, b.y); mma8(s[r] + 4, xn[r] + 4 * k, b.z, b.w); }
      }
      const float4 sc = w.qs[o * 4 + q];
#pragma unroll
      for (int r = 0; r < R; r++) {
        float c[8];
#pragma unroll
        for (int i = 0; i < 8; i++) c[i] = (float)s[r][i] * pick(sc, i);
        uint4* to = out + (r * O + o) * 32;
        if (o < OQ + OK) {
          u32 v[4]; to_operand(c, v);
          to[t] = o < OQ ? make_uint4(v[0], v[1], v[2], v[3]) : make_uint4(v[0], v[2], v[1], v[3]);
        } else store_turned(to, c);
      }
    }
  }
}

// The additive bias of a 16 x 16 tile (rows: queries, columns: keys) in the accumulator's layout
struct StaticBias {                                                // packed [head][query group][key group][thread]; hand: + the dynamic part
  const uint4* b; const signed char* rel; const float* lin; int gq, gk;
  __device__ __forceinline__ void add(float* s, int m, int h, int g, int k, int t) const {
    uint4 v = b[((h * gq + g) * gk + k) * 32 + t]; float e[8];
    unpack(v.x, e[0], e[1]); unpack(v.y, e[2], e[3]); unpack(v.z, e[4], e[5]); unpack(v.w, e[6], e[7]);
#pragma unroll
    for (int i = 0; i < 8; i++) s[i] += e[i];
    if (rel) {                                                     // (seqs, 34, 34, 4) int8 times lin[head]
      const float* l = lin + 4 * h;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        int r = g * 16 + (t >> 2) + ((i & 2) ? 8 : 0), c = k * 16 + 2 * (t & 3) + (i & 1) + ((i & 4) ? 8 : 0);
        if (r < 34 && c < 34) { char4 q = ((const char4*)rel)[(m * 34 + r) * 34 + c]; s[i] += q.x * l[0] + q.y * l[1] + q.z * l[2] + q.w * l[3]; }
      }
    }
  }
};

// 16 queries of one head over GK groups of keys.  q: A tiles, k / v: B tiles; DH = 32: two tiles per head; lse: each query's log of the sum of
// exponentials (written only in the bf16 build)
template <int GK, class Bias> __device__ __forceinline__ void attend16(const uint4* __restrict__ q, const uint4* __restrict__ key, const uint4* __restrict__ val, int stride, const Bias& bias, int m, int h, int g, uint4* __restrict__ o, float* lse) {
  const int t = threadIdx.x & 31;
  float s[8 * GK]; u32 p[4 * GK];
  for (int i = 0; i < 8 * GK; i++) s[i] = 0;
#pragma unroll
  for (int d = 0; d < 2; d++) {
    uint4 v = q[d * 32 + t]; u32 a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < GK; k++) { uint4 b = key[(k * stride + d) * 32 + t]; mma(s + 8 * k, a, b.x, b.y); mma(s + 8 * k + 4, a, b.z, b.w); }
  }
  float m0 = -1e30f, m1 = -1e30f;
#pragma unroll
  for (int k = 0; k < GK; k++) {
    float* c = s + 8 * k;
#pragma unroll
    for (int i = 0; i < 8; i++) c[i] *= 0.17677669529663687f;      // 32^-1/2
    bias.add(c, m, h, g, k, t);
    m0 = fmaxf(m0, fmaxf(fmaxf(c[0], c[1]), fmaxf(c[4], c[5]))); m1 = fmaxf(m1, fmaxf(fmaxf(c[2], c[3]), fmaxf(c[6], c[7])));
  }
  for (int k = 1; k < 4; k <<= 1) { m0 = fmaxf(m0, __shfl_xor_sync(~0u, m0, k)); m1 = fmaxf(m1, __shfl_xor_sync(~0u, m1, k)); }
  float s0 = 0, s1 = 0;
#pragma unroll
  for (int k = 0; k < GK; k++) {
    float* c = s + 8 * k;
#pragma unroll
    for (int i = 0; i < 8; i++) { c[i] = __expf(c[i] - ((i & 2) ? m1 : m0)); if (i & 2) s1 += c[i]; else s0 += c[i]; }
  }
  for (int k = 1; k < 4; k <<= 1) { s0 += __shfl_xor_sync(~0u, s0, k); s1 += __shfl_xor_sync(~0u, s1, k); }
  if (KEEP && (t & 3) == 0) { lse[t >> 2] = m0 + logf(s0); lse[(t >> 2) + 8] = m1 + logf(s1); }
  s0 = 1.f / s0; s1 = 1.f / s1;
#pragma unroll
  for (int k = 0; k < GK; k++) {
    float* c = s + 8 * k;
#pragma unroll
    for (int i = 0; i < 8; i++) c[i] *= (i & 2) ? s1 : s0;
    to_operand(c, p + 4 * k);
  }
  float r[16] = {0};
#pragma unroll
  for (int k = 0; k < GK; k++)
#pragma unroll
    for (int d = 0; d < 2; d++) { uint4 b = val[(k * stride + d) * 32 + t]; mma(r + 8 * d, p + 4 * k, b.x, b.y); mma(r + 8 * d + 4, p + 4 * k, b.z, b.w); }
#pragma unroll
  for (int d = 0; d < 2; d++) { u32 v[4]; to_operand(r + 8 * d, v); o[d * 32 + t] = make_uint4(v[0], v[1], v[2], v[3]); }
}

// self-attention: qkv packed [seq][group][3 * 2 * heads tiles] (queries, keys, values), out [seq][group][2 * heads tiles]
template <int GK> __global__ void self_attention(const uint4* qkv, uint4* out, StaticBias bias, int seqs, int heads, int gq, float* lse) {
  int n = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (n >= seqs * heads * gq) return;
  int m = n / (heads * gq), h = n / gq % heads, g = n % gq, T = 2 * heads;
  const uint4* s = qkv + (size_t)m * GK * 3 * T * 32;
  attend16<GK>(s + (g * 3 * T + 2 * h) * 32, s + (T + 2 * h) * 32, s + (2 * T + 2 * h) * 32, 3 * T, bias, m, h, g, out + (((size_t)m * GK + g) * T + 2 * h) * 32, lse + (size_t)n * 16);
}

// The reader's biases: a table row per river cell (its code) and head, a column per kind / seat token (NK of them)
__device__ __forceinline__ float half_at(const h16* p) { return from16(*p); }
struct CellReadBias {                                              // queries: cells, keys: tokens; tab [code][head][NK]
  const h16* tab; const short* code; int nk, cells, heads;
  __device__ __forceinline__ void add(float* s, int m, int h, int g, int k, int t) const {
    const short* c = code + (size_t)m * cells + g * 16 + (t >> 2);
    const h16* r0 = tab + ((size_t)c[0] * heads + h) * nk + k * 16 + 2 * (t & 3); const h16* r1 = tab + ((size_t)c[8] * heads + h) * nk + k * 16 + 2 * (t & 3);
    u32 v[4] = {*(const u32*)r0, *(const u32*)r1, *(const u32*)(r0 + 8), *(const u32*)(r1 + 8)};
#pragma unroll
    for (int i = 0; i < 4; i++) { float x, y; unpack(v[i], x, y); s[2 * i] += x; s[2 * i + 1] += y; }
  }
};
struct TokenReadBias {                                             // queries: tokens, keys: cells
  const h16* tab; const short* code; int nk, cells, heads;
  __device__ __forceinline__ void add(float* s, int m, int h, int g, int k, int t) const {
    const short* c = code + (size_t)m * cells + k * 16 + 2 * (t & 3);
    const int r = g * 16 + (t >> 2);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const h16* q = tab + ((size_t)c[(i & 1) + ((i & 2) ? 8 : 0)] * heads + h) * nk + r;
      int j = (i & 1) + ((i & 2) ? 4 : 0);
      s[j] += half_at(q); s[j + 2] += half_at(q + 8);
    }
  }
};

// queries [seq][gq][qs tiles], keys and values [seq][GK][ks tiles] (the values after the keys), out [seq][gq][2 * heads]
template <int GK, class Bias> __global__ void cross_attention(const uint4* q, int qs, const uint4* kv, int ks, uint4* out, Bias bias, int seqs, int heads, int gq, float* lse) {
  int n = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (n >= seqs * heads * gq) return;
  int m = n / (heads * gq), h = n / gq % heads, g = n % gq, T = 2 * heads;
  const uint4* k = kv + ((size_t)m * GK * ks + 2 * h) * 32;
  attend16<GK>(q + (((size_t)m * gq + g) * qs + 2 * h) * 32, k, k + T * 32, ks, bias, m, h, g, out + (((size_t)m * gq + g) * T + 2 * h) * 32, lse + (size_t)n * 16);
}

// From the reader's last tokens z (d 128: by seat its 34 kinds and then the seat itself) to the policy's river tokens (d D, after the hand's
// 35: every seat's kinds, then the seats): norm and projection, one warp per 16 tokens of the sequence.  Also the 5 logits per kind token
// (cnt [seq][seat][kind][5]) for the expected wall.
struct BridgeWeights {                                             // norms, biases: per tile and thread mod 4 (pack_norm); w5: the seats' 5 inputs' columns, one after the other
  const float4 *kn, *sn; const uint4 *wk, *ws; const float4 *bk, *bs, *w5; const uint4* wc; const float* bc;
};
template <int D> __global__ void bridge(const uint4* z, uint4* x, uint4* third, float* cnt, BridgeWeights w, const float* seat5, const long long* row, int seqs) {
  const int n = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, t = threadIdx.x & 31, q = t & 3;
  if (n >= seqs * 9) return;
  constexpr int K = D / 16;
  const int m = n / 9, g = n % 9 + 2;
  const bool seats = g == 10;
  int s[2], k[2]; float v[2][32], norm[2];                         // the thread's two rows: 4 values of each of 8 tiles
#pragma unroll
  for (int r = 0; r < 2; r++) {
    const int i = 16 * g + (t >> 2) + 8 * r - 35;
    k[r] = i < 0 || i >= 140 ? -1 : i < 136 ? i % 34 : 34; s[r] = i < 136 ? i / 34 : i - 136;
    const int u = k[r] < 0 ? 0 : s[r] * 35 + k[r], at = (u & 7) * 4 + q, word = (u >> 3) & 1;
    float e = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float* c = v[r] + 4 * j; c[0] = c[1] = c[2] = c[3] = 0;
      if (k[r] >= 0) { const u32* o = (const u32*)(z + ((size_t)(m * 9 + (u >> 4)) * 8 + j) * 32 + at); unpack(o[word], c[0], c[1]); unpack(o[word + 2], c[2], c[3]); }
      e += c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + c[3] * c[3];
    }
    norm[r] = e;
  }
#pragma unroll
  for (int r = 0; r < 2; r++) { for (int d = 1; d < 4; d <<= 1) norm[r] += __shfl_xor_sync(~0u, norm[r], d); norm[r] = rsqrtf(norm[r] / 128 + 1e-6f); }
  u32 xk[32], xs[32];
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const bool seat = k[r] == 34; const float4 c = seat ? w.sn[j * 4 + q] : w.kn[j * 4 + q]; const float* o = v[r] + 4 * j;
      const u32 a = pack(o[0] * norm[r] * c.x, o[1] * norm[r] * c.y), b = pack(o[2] * norm[r] * c.z, o[3] * norm[r] * c.w);
      xk[4 * j + r] = seat ? 0 : a; xk[4 * j + 2 + r] = seat ? 0 : b; xs[4 * j + r] = seat ? a : 0; xs[4 * j + 2 + r] = seat ? b : 0;
    }
  float c[4] = {0};
#pragma unroll
  for (int j = 0; j < 8; j++) { const uint4 b = rd(w.wc + j * 32 + t); mma(c, xk + 4 * j, b.x, b.y); }
#pragma unroll
  for (int r = 0; r < 2; r++)
    if (k[r] >= 0 && k[r] < 34) {
      float* o = cnt + ((size_t)(m * 4 + s[r]) * 34 + k[r]) * 5 + 2 * q;
      if (q < 3) o[0] = c[2 * r] + w.bc[2 * q];
      if (q < 2) o[1] = c[2 * r + 1] + w.bc[2 * q + 1];
    }
  uint4* to = g == 2 ? third + (size_t)m * K * 32 : x + (size_t)(m * 11 + g) * K * 32;
#pragma unroll 4
  for (int o = 0; o < K; o++) {
    float a[8];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const float4 b = k[r] == 34 ? w.bs[o * 4 + q] : w.bk[o * 4 + q]; const float on = k[r] >= 0 ? 1.f : 0.f;
      a[2 * r] = b.x * on; a[2 * r + 1] = b.y * on; a[4 + 2 * r] = b.z * on; a[5 + 2 * r] = b.w * on;
      if (seats && k[r] == 34 && s[r] > 0)
        for (int f = 0; f < 5; f++) {
          const float y = seat5[(row[m] * 3 + s[r] - 1) * 5 + f]; const float4 e = w.w5[(f * K + o) * 4 + q];
          a[2 * r] += y * e.x; a[2 * r + 1] += y * e.y; a[4 + 2 * r] += y * e.z; a[5 + 2 * r] += y * e.w;
        }
    }
#pragma unroll
    for (int j = 0; j < 8; j++) { const uint4 b = rd(w.wk + (o * 8 + j) * 32 + t); mma(a, xk + 4 * j, b.x, b.y); mma(a + 4, xk + 4 * j, b.z, b.w); }
    if (seats) {
#pragma unroll
      for (int j = 0; j < 8; j++) { const uint4 b = rd(w.ws + (o * 8 + j) * 32 + t); mma(a, xs + 4 * j, b.x, b.y); mma(a + 4, xs + 4 * j, b.z, b.w); }
    }
    u32 y[4]; to_operand(a, y); to[o * 32 + t] = make_uint4(y[0], y[1], y[2], y[3]);
  }
}

#ifndef R128
#define R128 2                                                     // groups per warp, d 128
#endif
#ifndef PER
#define PER 4                                                      // warps per thread block
#endif
#define RUN(kernel, warps, ...) kernel<<<((warps) + PER - 1) / PER, 32 * PER, 0, (cudaStream_t)stream>>>(__VA_ARGS__); return (int)cudaGetLastError()
extern "C" {
// A block's token part, for the shapes in use: (d, ffn) = (256, 704), (128, 384) and (128, 192).  kind: 0 only queries, 1 only keys
// and values, 5 only q, k, v (all three of the projection's weights); else the block's rest and then: 2 nothing, 3 keys and values, 4 q, k, v.
// room: there is room for R128 - 1 groups after the last one of every buffer
#define KIND(i, kernel, weights, R, D, H, Q, KEY, V) if (kind == i) { RUN((kernel<R, D, H, Q, KEY, V>), (seqs * gq + R - 1) / R, (const uint4*)a, (const uint4*)x, (uint4*)xo, weights, (uint4*)out, seqs, groups, gq, xgroups); }
#define BLOCK(kernel, weights, R, D, H) KIND(2, kernel, weights, R, D, H, 0, 0, 0) KIND(4, kernel, weights, R, D, H, D / 16, D / 16, D / 16) KIND(5, kernel, weights, R, D, 0, D / 16, D / 16, D / 16)
#define READ(kernel, weights, R, D, H) KIND(0, kernel, weights, R, D, 0, D / 16, 0, 0) KIND(1, kernel, weights, R, D, 0, 0, D / 16, D / 16) KIND(3, kernel, weights, R, D, H, 0, D / 16, D / 16)
#define TOKENS(kernel, weights) \
  const bool wide = gq == groups && xgroups == groups && (room || seqs * gq % R128 == 0); \
  if (d == 256 && ffn == 704) { BLOCK(kernel, weights, 1, 256, 704) } \
  if (d == 128 && ffn == 384 && wide) { BLOCK(kernel, weights, R128, 128, 384) READ(kernel, weights, R128, 128, 384) } \
  if (d == 128 && ffn == 384) { BLOCK(kernel, weights, 1, 128, 384) } \
  if (d == 128 && ffn == 192 && wide) { BLOCK(kernel, weights, R128, 128, 192) READ(kernel, weights, R128, 128, 192) } \
  return -1
#define TOKENS_ARGS int d, int ffn, const void* a, const void* x, void* xo, const void* const* w, void* out, int seqs, int groups, int gq, int xgroups, int kind, int room, void* stream
static TokenWeights token_weights(const void* const* w) { return {(const uint4*)w[0], (const u32*)w[1], (const uint4*)w[2], (const uint4*)w[3], (const uint4*)w[4], (const u32*)w[5], (const uint4*)w[6]}; }
int pxr_tokens(TOKENS_ARGS) { TOKENS(tokens, token_weights(w)); }
#ifndef PXR_BF16                                                   // INT8 products are for inference only
static Token8Weights token8_weights(const void* const* w) {
  return {(const uint4*)w[0], (const float4*)w[1], (const float4*)w[2], (const float4*)w[3], (const float4*)w[4], (const uint4*)w[5], (const uint4*)w[6], (const float4*)w[7], (const float4*)w[8],
          (const uint4*)w[9], (const float4*)w[10], (const float4*)w[11], (const float4*)w[12], (const uint4*)w[13], (const float4*)w[14]};
}
int pxr_tokens_int8(TOKENS_ARGS) { TOKENS(tokens8, token8_weights(w)); }
#endif
int pxr_bridge(int d, const void* z, void* x, void* third, void* cnt, const void* const* w, const void* seat5, const void* row, int seqs, void* stream) {
  BridgeWeights b = {(const float4*)w[0], (const float4*)w[1], (const uint4*)w[2], (const uint4*)w[3], (const float4*)w[4], (const float4*)w[5], (const float4*)w[6], (const uint4*)w[7], (const float*)w[8]};
  if (d == 256) { RUN(bridge<256>, seqs * 9, (const uint4*)z, (uint4*)x, (uint4*)third, (float*)cnt, b, (const float*)seat5, (const long long*)row, seqs); }
  if (d == 128) { RUN(bridge<128>, seqs * 9, (const uint4*)z, (uint4*)x, (uint4*)third, (float*)cnt, b, (const float*)seat5, (const long long*)row, seqs); }
  return -1;
}
int pxr_cell_read(const void* q, const void* kv, void* out, const void* tab, const void* code, int nk, int seqs, int heads, int cell_groups, void* lse, void* stream) {
  CellReadBias b = {(const h16*)tab, (const short*)code, nk, cell_groups * 16, heads};
  RUN((cross_attention<9, CellReadBias>), seqs * heads * cell_groups, (const uint4*)q, 2 * heads, (const uint4*)kv, 4 * heads, (uint4*)out, b, seqs, heads, cell_groups, (float*)lse);
}
int pxr_token_read(const void* q, const void* kv, void* out, const void* tab, const void* code, int nk, int seqs, int heads, int cell_groups, void* lse, void* stream) {
  TokenReadBias b = {(const h16*)tab, (const short*)code, nk, cell_groups * 16, heads};
#define CASE(G) if (cell_groups == G) { RUN((cross_attention<G, TokenReadBias>), seqs * heads * 9, (const uint4*)q, 2 * heads, (const uint4*)kv, 4 * heads, (uint4*)out, b, seqs, heads, 9, (float*)lse); }
  CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7)
  return -1;
}
int pxr_self_attention(const void* qkv, void* out, const void* bias, const void* rel, const void* lin, int seqs, int heads, int gk, int gq, void* lse, void* stream) {
  StaticBias b = {(const uint4*)bias, (const signed char*)rel, (const float*)lin, gq, gk};
  if (gk == 11) { RUN(self_attention<11>, seqs * heads * gq, (const uint4*)qkv, (uint4*)out, b, seqs, heads, gq, (float*)lse); }
  if (gk == 9) { RUN(self_attention<9>, seqs * heads * gq, (const uint4*)qkv, (uint4*)out, b, seqs, heads, gq, (float*)lse); }
  if (gk == 3) { RUN(self_attention<3>, seqs * heads * gq, (const uint4*)qkv, (uint4*)out, b, seqs, heads, gq, (float*)lse); }
  return -1;
}
}
