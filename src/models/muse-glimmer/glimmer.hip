// Muse Glimmer 1.5 forward pass (glimmer.h). Small ops follow ggml-cuda's formulas (rms_norm rsqrtf(mean + eps), silu
// x / (1 + exp(-x)), rope_norm theta = p * powf(powf(base, -2 / n_dims), i), tanh softcap) so the KLD gate measures the
// kernels, not formula drift. Layer order from llama.cpp src/models/muse-glimmer.cpp (see GlimmerConfig in config.h).
#include "glimmer.h"
#include "gemm.h"
#include "gl_w4.h"
#include "mv.h"
#include "device.h"
#include "tsplit_cut.h"
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>

#define GL_RB(x) do { rocblas_status e_ = (x); if (e_ != rocblas_status_success) { \
    fprintf(stderr, "rocBLAS error %d at %s:%d: %s\n", (int) e_, __FILE__, __LINE__, #x); abort(); } } while (0)

namespace g9 {

bool glimmer_is_mat(const TensorInfo & t) { return t.n_dims >= 2; }

namespace {

struct gl_q8_1 { __half2 ds; int8_t qs[32]; };   // ggml block_q8_1 (36 bytes)
static_assert(sizeof(gl_q8_1) == 36, "q8_1");

constexpr int HD = 128;        // head dim (load_glimmer checks)
constexpr int NBS = 1024;      // threads of the norm kernels

template <int BS>
__device__ __forceinline__ float gl_block_sum(float v, float * sh) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    if (BS > 64) {
        const int w = threadIdx.x / 64, l = threadIdx.x % 64;
        __syncthreads();
        if (l == 0) sh[w] = v;
        __syncthreads();
        v = 0.0f;
        for (int i = 0; i < BS / 64; ++i) v += sh[i];
    }
    return v;
}

// one row (blockIdx.y) of n floats, every block computes the whole row's sums in the same order and writes its BS elements:
//   MODE 0 (embedding norm):    v = xi * rsqrt(mean(xi^2) + eps1)                     (build_norm, no weight)
//   MODE 1 (post norm + add):   v = xi + (t * rsqrt(mean(t^2) + eps1)) * wp           (rms_norm, mul, add the residual)
//   xo = v; y = (v * rsqrt(mean(v^2) + eps2)) * wn, also as q8_1 in yq (ggml-cuda quantize_q8_1 math). xi != xo.
//   MODE 2: v and xo only (the next layer's norm reads another card's weights: a layer split's cut ends here)
//   MODE 3: xi is already the residual: y = (xi * rsqrt(mean(xi^2) + eps2)) * wn, q8_1 too, nothing written back
template <int MODE>
__global__ void __launch_bounds__(NBS) k_gl_mix(const float * __restrict__ xi, const float * __restrict__ t, const float * __restrict__ wp,
        float eps1, float * __restrict__ xo, const float * __restrict__ wn, float eps2, float * __restrict__ y, gl_q8_1 * __restrict__ yq, int n) {
    __shared__ float sh[NBS / 64];
    {
        const int64_t ro = (int64_t) blockIdx.y * n;
        xi += ro; if (t) t += ro; if (xo) xo += ro; if (y) y += ro; if (yq) yq += ro / 32;
    }
    const float * a = MODE == 0 || MODE == 3 ? xi : t;
    float s = 0.0f;
    if (MODE != 3) {
        for (int i = threadIdx.x; i < n; i += NBS) s += a[i] * a[i];
        s = gl_block_sum<NBS>(s, sh);
    }
    const float r1 = MODE == 3 ? 0.0f : rsqrtf(s / n + eps1);
    const int i = blockIdx.x * NBS + threadIdx.x;   // n % 32 == 0: whole 32-groups are in or out
    if (MODE == 2) {
        if (i < n) xo[i] = xi[i] + (t[i] * r1) * wp[i];
        return;
    }
    float s2 = 0.0f;
    for (int k = threadIdx.x; k < n; k += NBS) {
        const float v = MODE == 0 ? xi[k] * r1 : MODE == 3 ? xi[k] : xi[k] + (t[k] * r1) * wp[k];
        s2 += v * v;
    }
    s2 = gl_block_sum<NBS>(s2, sh);
    const float r2 = rsqrtf(s2 / n + eps2);
    if (i >= n) return;
    const float v = MODE == 0 ? xi[i] * r1 : MODE == 3 ? xi[i] : xi[i] + (t[i] * r1) * wp[i];
    if (MODE != 3) xo[i] = v;
    const float yi = (v * r2) * wn[i];
    y[i] = yi;
    float amax = fabsf(yi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(yi / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    gl_q8_1 * bq = yq + i / 32;
    bq->qs[i % 32] = q;
    if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
}

// per (head, token): q / k head rms norm * attn_q_norm / attn_k_norm; RoPE NORM (consecutive pairs) on sliding-window
// layers (rope_pattern = is_swa); K and V rows to the f16 cache at row p - base. Blocks 0 .. Hq - 1 the q heads (in place),
// Hq .. Hq + Hkv - 1 the kv heads.
__global__ void __launch_bounds__(HD) k_gl_qk(float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ qn, const float * __restrict__ kn, __half * __restrict__ kc, __half * __restrict__ vc,
        int Hq, int Hkv, float eps, int p0, int base, int rope, float theta_scale, int64_t kvrow) {
    __shared__ float sh[HD / 64 > 0 ? HD / 64 : 1];
    __shared__ float rr[HD];
    const int h = blockIdx.x, tk = blockIdx.y, d = threadIdx.x;
    const bool isq = h < Hq;
    const int hk = h - Hq;
    const float x = isq ? q[((int64_t) tk * Hq + h) * HD + d] : k[((int64_t) tk * Hkv + hk) * HD + d];
    const float s = gl_block_sum<HD>(x * x, sh);
    const float r = rsqrtf(s / HD + eps);
    float y = (x * r) * (isq ? qn[d] : kn[d]);
    const int p = p0 + tk;
    if (rope) {
        rr[d] = y;
        __syncthreads();
        const int i = d >> 1;
        const float th = (float) p * powf(theta_scale, (float) i);
        const float c = cosf(th), sn = sinf(th);
        const float x0 = rr[2 * i], x1 = rr[2 * i + 1];
        y = (d & 1) ? x0 * sn + x1 * c : x0 * c - x1 * sn;
    }
    if (isq) { q[((int64_t) tk * Hq + h) * HD + d] = y; return; }
    const int64_t o = (int64_t) (p - base) * kvrow + (int64_t) hk * HD + d;
    kc[o] = __float2half(y);
    vc[o] = __float2half(v[((int64_t) tk * Hkv + hk) * HD + d]);
}

// keys a chunk of a token whose key range has R keys: at least 128, at most nchmax chunks (the chunking depends on the
// token's own range only, so a forward_n column splits as decode() does: bit-identical)
__host__ __device__ __forceinline__ int gl_ch(int R, int nchmax, int floor_k = 128) {
    int ch = (R + nchmax - 1) / nchmax;
    ch = (ch + 31) & ~31;
    return ch < floor_k ? floor_k : ch;
}

// split-K attention for decode / forward_n: block (kv head, chunk, token), 256 threads; the G q heads of the kv head share
// every K / V load. Token tk at position p = p0 + tk sees keys lo .. p (lo = p - swa + 1 on a sliding-window layer, else 0),
// cache row = position - base. Steps of 32 keys: scores by 8 lanes a key (16 dims each, xor-shuffle sum), an online softmax
// per head (running max m, sum l), then thread (hh, d) accumulates V[key][d] for heads hh G/2 ... Writes acc / m / l per
// (token, q head, chunk); k_gl_comb merges the chunks and applies the sigmoid gate.
template <int G>
__global__ void __launch_bounds__(256) k_gl_attn(const float * __restrict__ q, const __half * __restrict__ K, const __half * __restrict__ V,
        float * __restrict__ part, int p0, int base, int swa, int64_t kvrow, int Hq, int nchmax, float scale, int ng, int floor_k) {
    static_assert(G % 2 == 0 && G <= 16, "G");
    constexpr int GH = G / 2;
    __shared__ float qs[G][HD];
    __shared__ float sc[G][32], cr[G], ml[G][2];
    // blockIdx.z = kv head * ng + head group: the group's G q heads are blockIdx.z * G .. + G
    const int kvh = blockIdx.z / ng, ch = blockIdx.y, nch = gridDim.y, tk = blockIdx.x;   // token fastest: a chunk's K / V rows stay in L2 for the next token
    const int h0 = blockIdx.z * G;
    const int t = threadIdx.x, key = t >> 3, part8 = t & 7;
    const int p = p0 + tk;
    const int lo = swa > 0 ? max(0, p - swa + 1) : 0, R = p + 1 - lo;
    const int CH = gl_ch(R, nchmax, floor_k);
    const int k0 = lo + ch * CH, k1 = min(p + 1, k0 + CH);   // positions [k0, k1); may be empty
    const float * qb = q + ((int64_t) tk * Hq + h0) * HD;
    for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = qb[i];
    if (t < G) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    const int d = t & (HD - 1), hh = t >> 7;
    float acc[GH];
#pragma unroll
    for (int j = 0; j < GH; ++j) acc[j] = 0.0f;
    __syncthreads();
    for (int pb = k0; pb < k1; pb += 32) {
        const int pk = pb + key;
        float s[G];
#pragma unroll
        for (int h = 0; h < G; ++h) s[h] = 0.0f;
        const uint4 * kr = (const uint4 *) (K + (int64_t) (min(pk, k1 - 1) - base) * kvrow + (int64_t) kvh * HD);   // past the end: a valid row, masked
        uint4 kw[2];
        kw[0] = kr[part8]; kw[1] = kr[part8 + 8];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __half22float2(h2[e]);
                const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                for (int h = 0; h < G; ++h) s[h] += qs[h][i] * f.x + qs[h][i + 1] * f.y;
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
        }
        if (part8 == 0)
#pragma unroll
            for (int h = 0; h < G; ++h) sc[h][key] = pk < k1 ? s[h] * scale : -INFINITY;
        __syncthreads();
        for (int hb = 0; hb < G; hb += 8) {   // online softmax: half a wave a head (lane k = key k), shuffles inside the half
            const int h = hb + (t >> 5), kk = t & 31;
            if (h < G) {
                const float x = sc[h][kk];
                float mx = x;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
                const float mo = ml[h][0], mn = fmaxf(mo, mx);
                const float e = x == -INFINITY ? 0.0f : expf(x - mn);
                float sum = e;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
                sc[h][kk] = e;
                if (kk == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[h] = c; ml[h][0] = mn; ml[h][1] = ml[h][1] * c + sum; }
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < GH; ++j) acc[j] *= cr[hh * GH + j];
        __half vh[32];   // all 32 loads in flight before the math
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) vh[kk] = V[(int64_t) (min(pb + kk, k1 - 1) - base) * kvrow + (int64_t) kvh * HD + d];   // weight 0 past the end
#pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const float vv = __half2float(vh[kk]);
#pragma unroll
            for (int j = 0; j < GH; ++j) acc[j] += sc[hh * GH + j][kk] * vv;
        }
        __syncthreads();
    }
    const int64_t row0 = (int64_t) tk * Hq + h0;   // q head index of j = 0
#pragma unroll
    for (int j = 0; j < GH; ++j) part[((row0 + hh * GH + j) * nch + ch) * HD + d] = acc[j];
    float * pm = part + (int64_t) gridDim.x * Hq * nch * HD;
    if (t < G) { pm[((row0 + t) * nch + ch) * 2] = ml[t][0]; pm[((row0 + t) * nch + ch) * 2 + 1] = ml[t][1]; }
}

// q8_1 of v at element i of rows of q8 blocks (i % 32 == lane within 32 consecutive lanes): k_quantize_q8_1's math
__device__ __forceinline__ void gl_q8_store(float v, int64_t i, gl_q8_1 * __restrict__ yq) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    gl_q8_1 * bq = yq + i / 32;
    bq->qs[i % 32] = q;
    if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
}

// merge the chunks of (q head, token) in chunk order, times sigmoid(gate): ao [token][head][d]; aq (optional): its q8_1
__global__ void __launch_bounds__(HD) k_gl_comb(const float * __restrict__ part, const float * __restrict__ gate, float * __restrict__ ao,
        int nch, int Hq, int nt, gl_q8_1 * __restrict__ aq) {
    const int h = blockIdx.x, tk = blockIdx.y, d = threadIdx.x;
    const int64_t row = (int64_t) tk * Hq + h;
    const float * pm = part + (int64_t) nt * Hq * nch * HD + row * nch * 2;
    float M = -INFINITY;
    for (int c = 0; c < nch; ++c) M = fmaxf(M, pm[2 * c]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < nch; ++c) {
        const float m = pm[2 * c];
        if (m == -INFINITY) continue;   // an empty chunk
        const float w = expf(m - M);
        L += pm[2 * c + 1] * w;
        o += part[(row * nch + c) * HD + d] * w;
    }
    const float g = gate[row * HD + d];
    const float v = (o / L) * (1.0f / (1.0f + expf(-g)));
    ao[row * HD + d] = v;
    if (aq) gl_q8_store(v, row * HD + d, aq);
}

// ---- prefill attention (rocBLAS): Q of a kv head's G q heads as fp16 rows r = token G + j
__global__ void k_gl_q2h(const float * __restrict__ q, __half * __restrict__ qh, int t0, int rows, int G, int g, int Hq) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) rows * HD) return;
    const int r = (int) (i / HD), d = (int) (i % HD), tk = t0 + r / G, j = r % G;
    qh[i] = __float2half(q[((int64_t) tk * Hq + g * G + j) * HD + d]);
}
// row r (token tk = t0 + r / G at position p = p0 + tk): the scores of positions klo .. klo + nk - 1; p's keys are
// max(klo, p - swa + 1) .. p; P = exp(s - max) / sum (fp16), 0 elsewhere
__global__ void __launch_bounds__(256) k_gl_softmax(const float * __restrict__ S, __half * __restrict__ P, int nk, int klo, int p0, int t0,
        int G, int swa) {
    __shared__ float red[4];
    const int r = blockIdx.x, t = threadIdx.x;
    const int p = p0 + t0 + r / G;
    const int a = max(0, (swa > 0 ? p - swa + 1 : 0) - klo), b = p - klo + 1;   // [a, b) of the row's nk
    const float * s = S + (int64_t) r * nk;
    __half * pr = P + (int64_t) r * nk;
    float m = -INFINITY;
    for (int k = a + t; k < b; k += 256) m = fmaxf(m, s[k]);
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 64));
    if ((t & 63) == 0) red[t / 64] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float sum = 0.0f;
    for (int k = a + t; k < b; k += 256) sum += expf(s[k] - m);
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
    if ((t & 63) == 0) red[t / 64] = sum;
    __syncthreads();
    const float inv = 1.0f / (red[0] + red[1] + red[2] + red[3]);
    for (int k = t; k < nk; k += 256) pr[k] = __float2half(k >= a && k < b ? expf(s[k] - m) * inv : 0.0f);
}
__global__ void k_gl_gate(const float * __restrict__ O, const float * __restrict__ gate, float * __restrict__ ao, int t0, int rows,
        int G, int g, int Hq) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) rows * HD) return;
    const int r = (int) (i / HD), d = (int) (i % HD), tk = t0 + r / G, j = r % G;
    const int64_t o = ((int64_t) tk * Hq + g * G + j) * HD + d;
    ao[o] = O[i] * (1.0f / (1.0f + expf(-gate[o])));
}

__global__ void k_gl_silu_mul(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
}
// the fused GLU's epilogue (mv_row.inc GATE: a *= g / (1 + __expf(-g))): forward_n's separate gate / up, when decode fuses them
__global__ void k_gl_silu_mul_glu(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float a = u[i]; const float gg = g[i]; a *= gg / (1.0f + __expf(-gg)); y[i] = a; }
}

// the two above with the q8_1 of the product as the output instead (n % 32 == 0; blocks of 256: whole 32-groups)
template <bool GLU>
__global__ void k_gl_silu_q8(const float * __restrict__ g, const float * __restrict__ u, gl_q8_1 * __restrict__ yq, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a;
    if (GLU) { a = u[i]; const float gg = g[i]; a *= gg / (1.0f + __expf(-gg)); }
    else a = (g[i] / (1.0f + expf(-g[i]))) * u[i];
    gl_q8_store(a, i, yq);
}

// logits * logit_scale, then cap * tanh(. / cap) (ggml_scale, ggml_scale, ggml_tanh, ggml_scale)
__global__ void k_gl_softcap(float * __restrict__ x, int64_t n, float ls, float cap) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float v = x[i] * ls;
    if (cap > 0.0f) { v = v * (1.0f / cap); v = tanhf(v); v = v * cap; }
    x[i] = v;
}

// the largest value of each row (lowest id among equal ones)
__global__ void __launch_bounds__(1024) k_gl_argmax(const float * __restrict__ x, int64_t V, int * __restrict__ out) {
    __shared__ float bv[16];
    __shared__ int bi[16];
    const float * r = x + (int64_t) blockIdx.x * V;
    float m = -INFINITY;
    int id = INT_MAX;
    for (int64_t i = threadIdx.x; i < V; i += 1024) { const float v = r[i]; if (v > m) { m = v; id = (int) i; } }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
        const float m2 = __shfl_xor(m, o, 64);
        const int i2 = __shfl_xor(id, o, 64);
        if (m2 > m || (m2 == m && i2 < id)) { m = m2; id = i2; }
    }
    if ((threadIdx.x & 63) == 0) { bv[threadIdx.x / 64] = m; bi[threadIdx.x / 64] = id; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 16; ++w) if (bv[w] > m || (bv[w] == m && bi[w] < id)) { m = bv[w]; id = bi[w]; }
        out[blockIdx.x] = id;
    }
}

// k_gl_w4 (Q4_K matvecs of 1 .. 16 columns, the weights read once) is in gl_w4.{h,hip}, shared with dflash2.hip

int env_int(const char * n, int d) { const char * v = getenv(n); return v && *v ? atoi(v) : d; }

} // namespace

#include "tsplit.inc"

// "d0,d1,..." -> ints (G9_SPLIT's card list or cut list)
static std::vector<int> gl_split_ints(const std::string & s, const char * all, const char * what) {
    std::vector<int> v;
    size_t p = 0;
    for (;;) {
        const size_t q = s.find(',', p);
        const std::string tok = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
        if (tok.empty() || tok.find_first_not_of("0123456789") != std::string::npos)
            throw std::runtime_error(std::string("G9_SPLIT=") + all + ": " + what + ": not a list of numbers");
        v.push_back(std::stoi(tok));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    return v;
}

// G9_GL_PROF=1: per-op GPU time (a HIP event pair around each launch group; the pass end syncs and sums them).
// Events are created per op and destroyed after the pass: only for measurement, never on a normal run.
namespace {
struct GlProfItem { const char * nm; hipEvent_t a, b; int dev; };
std::vector<GlProfItem> g_prof;
std::map<std::string, std::pair<double, long>> g_prof_sum;
long g_prof_n = 0;
bool gl_prof_on() {   // 1: per-op events; 2: the pass wall only (no events, the same sync)
    static const int v = getenv("G9_GL_PROF") ? atoi(getenv("G9_GL_PROF")) : 0;
    return v != 0;
}
bool gl_prof_ev() {
    static const int v = getenv("G9_GL_PROF") ? atoi(getenv("G9_GL_PROF")) : 0;
    return v == 1;
}
void prof_begin(const char * nm, hipStream_t st, int rank) {
    if (!gl_prof_ev() || rank != 0) return;   // rank 0's stream only: rank 1 runs the same launches in parallel
    hipEvent_t a = nullptr, b = nullptr;
    int dev = 0;
    (void) hipGetDevice(&dev);
    (void) hipEventCreateWithFlags(&a, 0);
    (void) hipEventCreateWithFlags(&b, 0);
    (void) hipEventRecord(a, st);
    g_prof.push_back({nm, a, b, dev});
}
void prof_end(hipStream_t st, int rank) {
    if (!gl_prof_ev() || rank != 0 || g_prof.empty()) return;
    (void) hipEventRecord(g_prof.back().b, st);
}
void prof_pass_done(int every, double wall_ms) {
    if (!gl_prof_on()) return;
    for (const auto & it : g_prof) {
        float ms = 0.0f;
        (void) hipSetDevice(it.dev);   // the events of a layer split live on two devices: elapsed is read on theirs
        if (hipEventElapsedTime(&ms, it.a, it.b) == hipSuccess) {
            auto & e = g_prof_sum[it.nm];
            e.first += ms;
            e.second++;
        }
        (void) hipEventDestroy(it.a);
        (void) hipEventDestroy(it.b);
    }
    g_prof.clear();
    if (++g_prof_n % every) return;
    double tot = 0;
    long ops = 0;
    if (!gl_prof_ev()) {   // G9_GL_PROF=2: the wall only
        fprintf(stderr, "[prof] %ld passes, %.2f ms a pass\n", g_prof_n, wall_ms);
        fflush(stderr);
        return;
    }
    for (const auto & kv : g_prof_sum) { tot += kv.second.first; ops += kv.second.second; }
    fprintf(stderr, "[prof] %ld passes, %.2f ms a pass (kernels %.2f ms a pass, gaps %.2f ms):\n", g_prof_n, wall_ms, tot / g_prof_n,
            wall_ms - tot / g_prof_n);
    for (const auto & kv : g_prof_sum)
        fprintf(stderr, "[prof]   %-10s %7.3f ms/pass  %5.1f %%  %4ld ops/pass  %6.1f us an op\n", kv.first.c_str(), kv.second.first / g_prof_n,
                100.0 * kv.second.first / (tot > 0 ? tot : 1), kv.second.second / g_prof_n, kv.second.first / kv.second.second * 1000.0);
    fflush(stderr);
}
}  // namespace

// ------------------------------------------------------------------ construction

Glimmer::Glimmer(const GGUFFile & f, const GlimmerConfig & c, const GlimmerOptions & o) : Glimmer(f, c, o, nullptr) {}

Glimmer::Glimmer(const GGUFFile & f, const GlimmerConfig & c0, const GlimmerOptions & o, const RankArg * peer_of)
    : f_(f), c0_(c0), c_(c0), o_(o) {
    // fp16 GEMM products for every K (gemm.hip's gfx900 default stops at K 4096: Glimmer's 6656 / 9984 matmuls ran in fp32 at half
    // rate; pp1024 133 -> 254 tok/s, mean KLD 0.000848, 100 % same top-1 with G9_GEMM_F16=1). Before rank 1's thread starts (setenv).
    if (!peer_of && env_int("G9_GL_GEMM_F16", 1) != 0 && !getenv("G9_GEMM_F16")) setenv("G9_GEMM_F16", "1", 0);
    w4min_ = env_int("G9_GL_W4", 2);
    w4dec_ = env_int("G9_GL_W4_DEC", 1);   // gl_w4 at one column for the q/k/v/gate group and the lm head
    vgemm_ = env_int("G9_GL_VERIFY_GEMM", 0);
    const char * tse = getenv("G9_TSPLIT");
    int b = -1;
    // G9_SPLIT's sides: one card each, or a pair each (the hybrid: a tensor split inside the side). Both ranks parse it:
    // rank 1's object (peer_of) takes the pair's other card of every side.
    std::vector<std::vector<int>> sides;
    if (const char * sp = getenv("G9_SPLIT"); sp && *sp) {
        int nd = 0;
        G9_CK(hipGetDeviceCount(&nd));
        const std::string s(sp);
        const size_t colon = s.find(':');
        const std::string ds = colon == std::string::npos ? s : s.substr(0, colon);
        if (ds.find(';') == std::string::npos)   // d0,d1[,d2...]: a card a side
            for (int v : gl_split_ints(ds, sp, "cards")) sides.push_back({v});
        else   // d0,d1;e0,e1:...: a pair a side (the hybrid)
            for (size_t p0 = 0;;) {
                const size_t q0 = ds.find(';', p0);
                sides.push_back(gl_split_ints(ds.substr(p0, q0 == std::string::npos ? std::string::npos : q0 - p0), sp, "cards"));
                if (q0 == std::string::npos) break;
                p0 = q0 + 1;
            }
        const size_t w = sides[0].size();
        if (w < 1 || w > 2) throw std::runtime_error(std::string("G9_SPLIT=") + sp + ": a side is one card (d) or a pair (d0,d1)");
        for (const auto & d : sides)
            if (d.size() != w) throw std::runtime_error(std::string("G9_SPLIT=") + sp + ": every side must have the same number of cards");
        if (sides.size() < 2) throw std::runtime_error(std::string("G9_SPLIT=") + sp + ": at least two sides");
        std::vector<int> seen;
        for (const auto & d : sides)
            for (int v : d) {
                if (v < 0 || v >= nd)
                    throw std::runtime_error(std::string("G9_SPLIT=") + sp + ": no card " + std::to_string(v) + " (" + std::to_string(nd) + " visible)");
                for (int u : seen)
                    if (u == v) throw std::runtime_error(std::string("G9_SPLIT=") + sp + ": card " + std::to_string(v) + " twice");
                seen.push_back(v);
            }
        if (colon != std::string::npos && colon + 1 < s.size()) cuts_ = gl_split_ints(s.substr(colon + 1), sp, "cuts");
        if (cuts_.size() != sides.size() - 1)
            throw std::runtime_error(std::string("G9_SPLIT=") + sp + ": " + std::to_string(sides.size()) + " sides need " +
                                     std::to_string(sides.size() - 1) + " cut(s): G9_SPLIT=d0,d1[,d2...]:K0[,K1...]");
        for (size_t i = 0; i < cuts_.size(); ++i)
            if (cuts_[i] < 1 || cuts_[i] >= c0.n_layer || (i && cuts_[i] <= cuts_[i - 1]))
                throw std::runtime_error(std::string("G9_SPLIT=") + sp + ": the cuts must rise within 1 .. " + std::to_string(c0.n_layer - 1));
        if (tse && *tse) throw std::runtime_error("G9_TSPLIT and G9_SPLIT exclude each other");
        if (const char * rs = getenv("G9_RSPLIT"); rs && *rs) throw std::runtime_error("glimmer: no row split (G9_RSPLIT); use G9_TSPLIT or G9_SPLIT pairs");
    }
    if (peer_of) {
        comm_ = peer_of->comm; rank_ = peer_of->rank; dev_ = peer_of->dev; comms_all_ = peer_of->comms;
        G9_CK(hipSetDevice(dev_));
    } else if (tse && *tse) {
        int a = -1, nd = 0;
        G9_CK(hipGetDeviceCount(&nd));
        if (sscanf(tse, "%d,%d", &a, &b) != 2 || a < 0 || b < 0 || a >= nd || b >= nd)
            throw std::runtime_error("G9_TSPLIT=a,b (two visible cards; a,a: both halves on one card, for testing)");
        if (const char * sp = getenv("G9_SPLIT"); sp && *sp) throw std::runtime_error("G9_TSPLIT and G9_SPLIT exclude each other");
        if (const char * rs = getenv("G9_RSPLIT"); rs && *rs) throw std::runtime_error("glimmer: no row split (G9_RSPLIT); use G9_TSPLIT");
        ts_ = std::make_unique<GlTsGroup>(std::vector<std::pair<int, int>>{{a, b}});
        comms_all_ = &ts_->comms;
        comm_ = comms_all_->at(0).get(); rank_ = 0; dev_ = a;
        G9_CK(hipSetDevice(a));
        fprintf(stderr, "g9: glimmer tensor split: half of every layer on card %d and half on card %d\n", a, b);
        if (const char * e = getenv("G9_GL_W4"); e || getenv("G9_GL_VERIFY_GEMM"))
            fprintf(stderr, "g9: glimmer: G9_GL_W4=%d G9_GL_VERIFY_GEMM=%d\n", env_int("G9_GL_W4", 2), env_int("G9_GL_VERIFY_GEMM", 0));
    } else if (!sides.empty()) {
        const bool hybrid = sides[0].size() == 2;   // a tensor split inside every side
        if (hybrid) {
            std::vector<std::pair<int, int>> pr;
            for (const auto & d : sides) pr.push_back({d[0], d[1]});
            ts_ = std::make_unique<GlTsGroup>(pr);
            comms_all_ = &ts_->comms;
            comm_ = comms_all_->at(0).get();
        }
        rank_ = 0;
        dev_ = sides[home_side()][0];
        G9_CK(hipSetDevice(dev_));
    }
    if (!sides.empty()) {   // each side's card (this rank's) and the other rank's
        sdev_.resize(sides.size());
        sdev_peer_.resize(sides.size());
        for (size_t i = 0; i < sides.size(); ++i) {
            sdev_[i] = sides[i][rank_];
            sdev_peer_[i] = sides[i].size() == 2 ? sides[i][1 - rank_] : -1;
        }
        side_ = home_side();   // the members are the home side's
        if (peer_of) dev_ = sdev_[home_side()];
        fprintf(stderr, "g9: glimmer %s:", comms_all_ ? "hybrid" : "layer split");
        for (int i = 0; i < nside(); ++i) {
            fprintf(stderr, " layers %d-%d on card %d", i ? cuts_[i - 1] : 0, (i < nside() - 1 ? cuts_[i] : c0.n_layer) - 1, sdev_[i]);
            if (sdev_peer_[i] >= 0) fprintf(stderr, " + %d", sdev_peer_[i]);
            if (i == home_side() && !sdev_peer_.empty()) fprintf(stderr, " (the head)");
        }
        fprintf(stderr, "\n");
    } else if (!peer_of && !ts_) {
        G9_CK(hipGetDevice(&dev_));
    }
    if (comms_all_) comm_ = comms_all_->at(side_).get();
    if (comm_) c_ = glimmer_ts_config(c0);
    const GlimmerConfig & c = c_;
    if (o_.n_ctx < 1 || o_.n_ctx > c.n_ctx_train) throw std::runtime_error("glimmer: n_ctx " + std::to_string(o_.n_ctx) + " (1 .. " +
                                                                           std::to_string(c.n_ctx_train) + ")");
    // rank 1's half loads on the worker thread while rank 0 loads here
    if (ts_) {
        const int pdev = sides.empty() ? b : sides[home_side()][1];
        ts_->worker = std::make_unique<GlTsWorker>(pdev);
        GlTsGroup * g = ts_.get();
        const RankArg arg{comms_all_->at(home_side()).get(), 1, pdev, comms_all_};
        g->worker->post([g, &f, c0, o, arg] { g->peer.reset(new Glimmer(f, c0, o, &arg)); });
    }
    G9_CK(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking));
    emb_ = &f.at("token_embd.weight");
    const bool tied = f.find("output.weight") == nullptr;
    const int rk = comm_ ? rank_ : -1;
    std::function<TensorSlice(const TensorInfo &)> cut;
    if (comm_) cut = [&](const TensorInfo & t) { return glimmer_ts_slice(c0, t); };
    // the side of a tensor of the file: its layer's side; a global tensor (not blk.) is the home side's
    auto tensor_side = [&](const TensorInfo & t) -> int {
        if (cuts_.empty()) return 0;
        if (t.name.rfind("blk.", 0) != 0) return home_side();
        return side_of_layer(std::stoi(t.name.substr(4)));
    };
    w_.load(f, glimmer_is_mat, [&](const TensorInfo & t) { return glimmer_skip(t, rk, tied) || tensor_side(t) != home_side(); }, true, cut, comm_ ? rank_ : 0);
    if (rank_ == 0) lm_ = &w_.mat(tied ? "token_embd.weight" : "output.weight");
    wsides_.resize(cuts_.empty() ? 0 : home_side());
    for (int s = 0; s < (int) wsides_.size(); ++s) {
        G9_CK(hipSetDevice(sdev_[s]));
        wsides_[s].load(f, glimmer_is_mat, [&](const TensorInfo & t) { return glimmer_skip(t, rk, tied) || tensor_side(t) != s; }, true, cut,
                        comm_ ? rank_ : 0);
    }
    if (!cuts_.empty()) G9_CK(hipSetDevice(dev_));

    pm_ = std::max(NMAX + 1, env_int("G9_PCHUNK", o.prefill_chunk));
    pf_min_ = env_int("G9_PF_MIN", NMAX + 1);
    T_ = std::max(pm_, NMAX);
    const int E = c.n_embd, F = c.n_ff, Hq = c.n_head, Hkv = c.n_head_kv;
    kvrow_ = (int64_t) Hkv * HD;
    // KV: global layers n_ctx rows; sliding-window layers a window + a pass (never more than n_ctx)
    W_ = std::min(o_.n_ctx, c.n_swa - 1 + T_);
    kc_.resize(c.n_layer); vc_.resize(c.n_layer);
    for (int il = 0; il < c.n_layer; ++il) {
        const size_t rows = c.is_swa[il] ? W_ : o_.n_ctx;
        G9_CK(hipSetDevice(owner(il)));
        kc_[il].alloc(rows * kvrow_ * 2);
        vc_[il].alloc(rows * kvrow_ * 2);
    }
    G9_CK(hipSetDevice(dev_));
    if (c.n_swa_layers() && W_ < o_.n_ctx) slide_.alloc((size_t) c.n_swa * kvrow_ * 2);
    const size_t T = T_;
    for (auto & x : xres_) x.alloc(T * E * 4);
    xn_.alloc(T * E * 4); t_.alloc(T * E * 4);
    q8_.alloc(T * q8_bytes(std::max({(int64_t) E, (int64_t) F, (int64_t) Hq * HD})));
    q_.alloc(T * Hq * HD * 4); g_.alloc(T * Hq * HD * 4); ao_.alloc(T * Hq * HD * 4);
    k_.alloc(T * Hkv * HD * 4); v_.alloc(T * Hkv * HD * 4);
    fg_.alloc(T * F * 4); fu_.alloc(T * F * 4);
    if (rank_ == 0) logits_.alloc((size_t) NMAX * c.n_vocab * 4);
    nchmax_ = env_int("G9_GL_NCH", comm_ ? 256 : 128);
    part_.alloc((size_t) NMAX * Hq * nchmax_ * (HD + 2) * 4);
    att_budget_ = (size_t) env_int("G9_GL_ATTN_MB", 256) << 20;
    G9_CK(hipHostMalloc((void **) &pin_, T * E * 4, hipHostMallocDefault));
    G9_CK(hipEventCreateWithFlags(&pin_ev_, hipEventDisableTiming));
    G9_CK(hipEventRecord(pin_ev_, st_));
    amax_.alloc(NMAX * 4);
    if (rank_ == 0) { lmq8_.alloc((size_t) NMAX * q8_bytes(c0_.n_embd)); lmq8_rows_ = NMAX; }   // lm_head_raw (drafter blocks <= 16 rows)
    G9_CK(hipHostMalloc((void **) &amax_h_, NMAX * 4, hipHostMallocDefault));
    {   // k_gl_w4's activation records at the widest K and launch (gl_w4_mv grows them past that; a grow syncs the device)
        const int64_t kmax = std::max({(int64_t) E, (int64_t) F, (int64_t) Hq * HD});
        w4y_.alloc(gl_w4_rec_bytes(kmax, GLW4_NT));
        if (rank_ == 0) lmw4y_.alloc(gl_w4_rec_bytes(c0_.n_embd, GLW4_NT));
    }
    gemm_ = std::make_unique<Gemm>(st_, env_int("G9_GL_GEMM_OWNQ", 1) != 0);   // dequantise on a hardware queue of its own
    rocblas_handle h = nullptr;
    GL_RB(rocblas_create_handle(&h));
    GL_RB(rocblas_set_stream(h, st_));
    GL_RB(rocblas_set_atomics_mode(h, rocblas_atomics_not_allowed));   // the same bits every run (and on both cards)
    blas_ = h;
    tap_of_.assign(c.n_layer, -1);
    if (!cuts_.empty()) {
        // every side but the home one (the current one, whose buffers are the members): a copy of each reg_ buffer, its
        // own stream, GEMM, rocBLAS handle and pinned input rows
        reg_ = {&xres_[0], &xres_[1], &xn_, &t_, &q8_, &q_, &k_, &v_, &g_, &ao_, &fg_, &fu_, &part_, &slide_,
                &as_, &ap_, &aq_, &ao2_, &w4y_, &amax_};
        const int ns = nside();
        sides_.resize(ns);
        for (int s = 0; s < ns; ++s) sides_[s].reg.resize(reg_.size());
        ev_out_.assign(ns, nullptr); ev_in_.assign(ns, nullptr);
        const bool ownq = env_int("G9_GL_GEMM_OWNQ", 1) != 0;
        for (int s = 0; s < ns; ++s) {   // a HIP event belongs to the device it was created on
            G9_CK(hipSetDevice(sdev_[s]));
            G9_CK(hipEventCreateWithFlags(&ev_out_[s], hipEventDisableTiming));
            G9_CK(hipEventCreateWithFlags(&ev_in_[s], hipEventDisableTiming));
        }
        for (int s = 0; s < ns - 1; ++s) {
            G9_CK(hipSetDevice(sdev_[s]));
            GlSide & R = sides_[s];
            for (size_t i = 0; i < reg_.size(); ++i) if (reg_[i]->n) R.reg[i].alloc(reg_[i]->n);
            G9_CK(hipStreamCreateWithFlags(&R.st, hipStreamNonBlocking));
            R.gemm = std::make_unique<Gemm>(R.st, ownq);
            rocblas_handle rh = nullptr;
            GL_RB(rocblas_create_handle(&rh));
            GL_RB(rocblas_set_stream(rh, R.st));
            GL_RB(rocblas_set_atomics_mode(rh, rocblas_atomics_not_allowed));   // the same bits every run
            R.blas = rh;
            G9_CK(hipHostMalloc((void **) &R.pin, T_ * E * 4, hipHostMallocDefault));
            G9_CK(hipEventCreateWithFlags(&R.pin_ev, hipEventDisableTiming));
            G9_CK(hipEventRecord(R.pin_ev, R.st));
        }
        G9_CK(hipHostMalloc((void **) &xfer_, (size_t) T_ * E * 4, hipHostMallocDefault));   // a hop's rows
        side_ = home_side();   // the members are the home side's (the scratch was allocated on its card)
        for (int s = 0; s < ns; ++s) {
            G9_CK(hipSetDevice(sdev_[s]));
            size_t fr = 0, tt = 0;
            G9_CK(hipMemGetInfo(&fr, &tt));
            fprintf(stderr, "g9: glimmer %s: side %d (card %d, layers %d-%d): weights %.2f GB, free %.2f GB%s\n", comms_all_ ? "hybrid" : "layer split",
                    s, sdev_[s], s ? cuts_[s - 1] : 0, (s < ns - 1 ? cuts_[s] : c.n_layer) - 1,
                    (s == home_side() ? w_.bytes() : wsides_[s].bytes()) / 1e9, fr / 1e9, s == home_side() ? " (the head)" : "");
        }
        G9_CK(hipSetDevice(dev_));
    }
    G9_CK(hipStreamSynchronize(st_));
    if (ts_) {
        std::exception_ptr e = ts_->worker->wait();
        if (e) std::rethrow_exception(e);
        G9_CK(hipSetDevice(dev_));
    }
}

Glimmer::~Glimmer() {
    if (!sides_.empty()) sync_sides();
    if (st_) (void) hipStreamSynchronize(st_);
    ts_.reset();   // rank 1 (its worker joined first)
    if (blas_) (void) rocblas_destroy_handle((rocblas_handle) blas_);
    gemm_.reset();
    if (pin_) (void) hipHostFree(pin_);
    if (amax_h_) (void) hipHostFree(amax_h_);
    if (pin_ev_) (void) hipEventDestroy(pin_ev_);
    if (st_) (void) hipStreamDestroy(st_);
    for (size_t s = 0; s < sides_.size(); ++s) {   // a side's buffers and handles belong to its card
        GlSide & S = sides_[s];
        G9_CK(hipSetDevice(sdev_[s]));
        if (S.blas) (void) rocblas_destroy_handle((rocblas_handle) S.blas);
        S.gemm.reset();
        if (S.pin) (void) hipHostFree(S.pin);
        if (S.pin_ev) (void) hipEventDestroy(S.pin_ev);
        if (S.st) (void) hipStreamDestroy(S.st);
        for (auto & b : S.reg) b.release();
        if (ev_out_[s]) (void) hipEventDestroy(ev_out_[s]);
        if (ev_in_[s]) (void) hipEventDestroy(ev_in_[s]);
    }
    if (xfer_) (void) hipHostFree(xfer_);
    if (!cuts_.empty()) {   // the KV rows are the layer's card's; the members' destructors then find them released
        for (size_t il = 0; il < kc_.size(); ++il) {
            G9_CK(hipSetDevice(owner((int) il)));
            kc_[il].release(); vc_[il].release();
        }
    }
    G9_CK(hipSetDevice(dev_));
}

// ------------------------------------------------------------------ tensor split plumbing

bool Glimmer::ts_fan() const { return ts_ && !ts_->inside; }

template <class F> auto Glimmer::ts_run(F f) {
    GlTsGroup & g = *ts_;
    G9_CK(hipSetDevice(dev_));   // the caller may be a new thread
    struct Join {
        GlTsGroup & g;
        int uncaught = std::uncaught_exceptions();
        ~Join() {
            std::exception_ptr e = g.worker->wait();
            g.inside = false;
            if (e && std::uncaught_exceptions() == uncaught) {   // only rank 1 failed: the ranks differ now
                try { std::rethrow_exception(e); } catch (const std::exception & x) { fprintf(stderr, "g9: glimmer tensor split: rank 1: %s\n", x.what()); }
                abort();
            }
            for (const auto & c : g.comms) c->check();
        }
    } join{g};
    g.inside = true;
    Glimmer * p = g.peer.get();
    g.worker->post([f, p] { f(*p); });
    return f(*this);
}

void Glimmer::ts_sum(float * x, size_t n) {
    if (comm_) comm_->sum(rank_, x, n, st_);
}

// ------------------------------------------------------------------ layer split plumbing

// make side s current: exchange the active side's resources (stream, GEMM, rocBLAS handle, pinned input rows and every
// reg_ buffer) with side s's, and its device
void Glimmer::go_side(int s) {
    if (s == side_) return;
    GlSide & out = sides_[side_], &in = sides_[s];
    out.st = st_; out.gemm = std::move(gemm_); out.blas = blas_;
    std::swap(pin_, out.pin); std::swap(pin_ev_, out.pin_ev);
    for (size_t i = 0; i < reg_.size(); ++i) std::swap(*reg_[i], out.reg[i]);
    st_ = in.st; in.st = nullptr;
    gemm_ = std::move(in.gemm);
    blas_ = in.blas; in.blas = nullptr;   // taken, not copied: one owner, so ~Glimmer frees each once
    std::swap(pin_, in.pin); std::swap(pin_ev_, in.pin_ev);
    for (size_t i = 0; i < reg_.size(); ++i) std::swap(*reg_[i], in.reg[i]);
    side_ = s;
    if (comms_all_) comm_ = comms_all_->at(s).get();
    G9_CK(hipSetDevice(sdev_[s]));
}

void Glimmer::sync_sides() {
    for (int s = 0; s < nside(); ++s) {
        if (s == side_) G9_CK(hipStreamSynchronize(st_));
        else G9_CK(hipStreamSynchronize(sides_[s].st));
    }
}

// the rows of b (the residual stream) to the next side's b through pinned host memory; that side becomes current
void Glimmer::hop(DevBuf & b, size_t bytes) {
    const int next = side_ + 1;
    if (next >= nside()) throw std::runtime_error("glimmer: hop past the last side (" + std::to_string(nside()) + ")");
    // the last hop's upload from xfer_ (the hop before this one in program order: from side_ - 1, or the last side for
    // side 0, whose own ev_in_ is never recorded) must have read xfer_ before this download overwrites it
    G9_CK(hipStreamWaitEvent(st_, ev_in_[side_ ? side_ : nside() - 1], 0));
    G9_CK(hipMemcpyAsync(xfer_, b.p, bytes, hipMemcpyDeviceToHost, st_));
    G9_CK(hipEventRecord(ev_out_[side_], st_));
    go_side(next);
    G9_CK(hipStreamWaitEvent(st_, ev_out_[next - 1], 0));
    if (b.n < bytes) throw std::runtime_error("glimmer: hop: the next side's buffer is smaller (" + std::to_string(b.n) + " < " + std::to_string(bytes) + ")");
    G9_CK(hipMemcpyAsync(b.p, xfer_, bytes, hipMemcpyHostToDevice, st_));
    G9_CK(hipEventRecord(ev_in_[side_], st_));
}

// ------------------------------------------------------------------ state

void Glimmer::reset() {
    if (ts_fan()) { ts_run([](Glimmer & r) { r.reset(); }); return; }
    n_past_ = 0; last_n_ = 0; sbase_ = 0; tap_n_ = 0;
    if (!cuts_.empty()) sync_sides();
    G9_CK(hipStreamSynchronize(st_));
}

int Glimmer::min_rewind() const { return sbase_ > 0 ? sbase_ + c_.n_swa - 1 : 0; }

void Glimmer::set_n_past(int n) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.set_n_past(n); }); return; }
    if (n < 0 || n > o_.n_ctx) throw std::runtime_error("glimmer: set_n_past out of range");
    if (n > 0 && n < min_rewind())
        throw std::runtime_error("glimmer: cannot rewind to " + std::to_string(n) + " tokens: the sliding-window layers hold positions from " +
                                 std::to_string(sbase_) + " only (rewind to >= " + std::to_string(min_rewind()) + ", or reset and read again)");
    if (n == 0) sbase_ = 0;
    n_past_ = n; last_n_ = 0;
}

void Glimmer::swa_slide(int p0, int nt) {
    if (!c_.n_swa_layers() || W_ >= o_.n_ctx) return;
    if (p0 < sbase_) throw std::runtime_error("glimmer: position below the sliding window's rows");
    if (p0 + nt - sbase_ <= W_) return;
    const int nb = std::max(0, p0 - (c_.n_swa - 1)), keep = p0 - nb, off = nb - sbase_;
    if (keep + nt > W_) throw std::runtime_error("glimmer: pass longer than the sliding window's room");
    const size_t rb = (size_t) kvrow_ * 2, bytes = (size_t) keep * rb;
    if (keep > 0) {
        const int keep_side = side_;
        for (int sd = 0; sd < nside(); ++sd) {   // each layer's rows are on its own card
            if (!cuts_.empty()) go_side(sd);
            for (int il = 0; il < c_.n_layer; ++il) {
                if (!c_.is_swa[il] || side_of_layer(il) != sd) continue;
                for (DevBuf * b : {&kc_[il], &vc_[il]}) {
                    uint8_t * p = b->as<uint8_t>();
                    G9_CK(hipMemcpyAsync(slide_.p, p + (size_t) off * rb, bytes, hipMemcpyDeviceToDevice, st_));
                    G9_CK(hipMemcpyAsync(p, slide_.p, bytes, hipMemcpyDeviceToDevice, st_));
                }
            }
        }
        if (!cuts_.empty()) go_side(keep_side);
    }
    sbase_ = nb;
}

// ------------------------------------------------------------------ taps

void Glimmer::set_tap_layers(std::vector<int> layers) {
    if (ts_fan()) { ts_run([layers](Glimmer & r) { r.set_tap_layers(layers); }); return; }
    // the taps are read on the home card; on a layer split the tap layers' residuals are on other cards (no DFlash-2 yet)
    if (!cuts_.empty() && !layers.empty())
        throw std::runtime_error("glimmer: DFlash-2 taps on a layer split (G9_SPLIT): not supported yet (the drafter is one card or a tensor split)");
    if ((int) layers.size() > MAX_TAPS) throw std::runtime_error("glimmer: more than 8 tap layers");
    for (int il : layers) if (il < 0 || il >= c_.n_layer) throw std::runtime_error("glimmer: tap layer " + std::to_string(il) + " out of range");
    G9_CK(hipStreamSynchronize(st_));
    taps_ = std::move(layers);
    tap_of_.assign(c_.n_layer, -1);
    for (size_t j = 0; j < taps_.size(); ++j) {
        if (tap_of_[taps_[j]] >= 0) throw std::runtime_error("glimmer: a tap layer twice");
        tap_of_[taps_[j]] = (int) j;
    }
    tap_n_ = 0;
    if (rank_ == 0) tapb_.alloc(taps_.empty() ? 0 : (size_t) T_ * taps_.size() * c_.n_embd * 4);
}

const float * Glimmer::tap_buffer() const { return tapb_.as<float>(); }

void Glimmer::tap(int il, int nt) {
    if (rank_ != 0 || tap_of_[il] < 0) return;
    const size_t E = c_.n_embd, nj = taps_.size();
    G9_CK(hipMemcpy2DAsync(tapb_.as<float>() + (size_t) tap_of_[il] * E, nj * E * 4, xres_[cur_].as<float>(), E * 4, E * 4, nt,
                           hipMemcpyDeviceToDevice, st_));
}

// ------------------------------------------------------------------ the pass

const DevMat & Glimmer::M(int il, const char * n) const { return Wof(il).mat("blk." + std::to_string(il) + "." + n); }
const float * Glimmer::V(int il, const char * n) const { return Wof(il).vec("blk." + std::to_string(il) + "." + n); }

void Glimmer::embed_host(const int32_t * toks, int n, float * out) const {
    for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], out + (size_t) i * c0_.n_embd);
}

void Glimmer::upload_rows(const float * rows, int nt) {
    const size_t bytes = (size_t) nt * c_.n_embd * 4;
    G9_CK(hipEventSynchronize(pin_ev_));   // the last upload from pin_ is done
    if (rows != pin_) memcpy(pin_, rows, bytes);
    G9_CK(hipMemcpyAsync(t_.p, pin_, bytes, hipMemcpyHostToDevice, st_));
    G9_CK(hipEventRecord(pin_ev_, st_));
}

void Glimmer::mv(const DevMat & W, const float * x, const void * xq, float * out, int nt) {
    const int64_t K = W.L.K;
    if (!W.quant()) { mv_f32(W, 0, x ? x : xn_.as<float>(), K, out, W.L.N, nt, st_); return; }
    if (!xq) { quantize_q8_1(x, q8_.p, K, nt, st_); xq = q8_.p; }
    if (use_w4(W, nt)) {
        const DevMat * w1 = &W;
        const int64_t os = W.L.N;
        gl_w4_mv(&w1, 1, xq, &out, &os, nt, st_, w4y_);
        return;
    }
    const int64_t ys = K / QK8;
    if (nt <= CMAX) { mv_q8(W, 0, xq, ys, out, W.L.N, nt, st_); return; }
    // past CMAX: launches of nearly equal width (each column's sums are those of one column)
    const int nl = (nt + CMAX - 1) / CMAX;
    for (int l = 0, r = 0; l < nl; ++l) {
        const int cw = (nt - r) / (nl - l);
        mv_q8(W, 0, (const gl_q8_1 *) xq + (size_t) r * ys, ys, out + (size_t) r * W.L.N, W.L.N, cw, st_);
        r += cw;
    }
}

void Glimmer::attn_dec(int il, int nt, int p0) {
    const GlimmerConfig & c = c_;
    const int swa = c.is_swa[il] ? c.n_swa : 0, base = swa ? sbase_ : 0, Gf = c.n_head / c.n_head_kv;
    int Rmax = 0;
    for (int t = 0; t < nt; ++t) {
        const int p = p0 + t, lo = swa ? std::max(0, p - swa + 1) : 0;
        Rmax = std::max(Rmax, p + 1 - lo);
    }
    // a layer's attention is one block at a short window (16 q heads a block, 81 us a layer with 2 of 56 CUs busy), so
    // split the q heads over blocks (ng groups, G = Gf / ng) and let the chunks go down to 32 keys to fill the CUs
    const int nb0 = nt * c.n_head_kv;   // blocks before the split
    int ng = 1, floor_k = 128, nch = (Rmax + gl_ch(Rmax, nchmax_, floor_k) - 1) / gl_ch(Rmax, nchmax_, floor_k);
    const int target = 32;   // blocks to aim for (56 CUs)
    while (nb0 * ng * nch < target) {
        if (Gf / (ng * 2) >= 2) { ng *= 2; continue; }   // more head groups
        if (floor_k > 32 && nch < nchmax_) { floor_k = std::max(32, floor_k / 2); nch = (Rmax + gl_ch(Rmax, nchmax_, floor_k) - 1) / gl_ch(Rmax, nchmax_, floor_k); continue; }
        break;
    }
    const int G = Gf / ng;
    const dim3 grid(nt, nch, c.n_head_kv * ng);
    const __half * K = kc_[il].as<__half>(), * Vv = vc_[il].as<__half>();
    float * part = part_.as<float>();
#define GL_ATTN(GG) k_gl_attn<GG><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, p0, base, swa, kvrow_, c.n_head, nchmax_, c.attn_scale, ng, floor_k)
    switch (G) {
        case 16: GL_ATTN(16); break;
        case 8:  GL_ATTN(8); break;
        case 4:  GL_ATTN(4); break;
        case 2:  GL_ATTN(2); break;
        default: throw std::runtime_error("glimmer: " + std::to_string(G) + " q heads a kv head (2, 4, 8 or 16)");
    }
#undef GL_ATTN
    k_gl_comb<<<dim3(c.n_head, nt), HD, 0, st_>>>(part, g_.as<float>(), ao_.as<float>(), nch, c.n_head, nt, (gl_q8_1 *) q8_.p);
}

static void grow(DevBuf & b, size_t n) { if (b.n < n) b.alloc(n); }

void Glimmer::attn_pf(int il, int nt, int p0) {
    const GlimmerConfig & c = c_;
    const int swa = c.is_swa[il] ? c.n_swa : 0, base = swa ? sbase_ : 0, G = c.n_head / c.n_head_kv;
    const int64_t nkmax = swa ? std::min<int64_t>(p0 + nt, swa - 1 + nt) : p0 + nt;
    int tb = (int) std::min<int64_t>(nt, std::max<int64_t>(1, (int64_t) (att_budget_ / ((size_t) G * nkmax * 6))));
    grow(aq_, (size_t) G * tb * HD * 2);
    grow(as_, (size_t) G * tb * (nkmax + tb) * 4);
    grow(ap_, (size_t) G * tb * (nkmax + tb) * 2);
    grow(ao2_, (size_t) G * tb * HD * 4);
    rocblas_handle h = (rocblas_handle) blas_;
    const float one = 1.0f, zero = 0.0f, scale = c.attn_scale;
    for (int g = 0; g < c.n_head_kv; ++g)
        for (int t0 = 0; t0 < nt; t0 += tb) {
            const int t1 = std::min(nt, t0 + tb), rows = G * (t1 - t0);
            const int klo = swa ? std::max(0, p0 + t0 - swa + 1) : 0, nk = p0 + t1 - klo;
            const int64_t nq = (int64_t) rows * HD;
            const __half * kp = kc_[il].as<__half>() + (int64_t) (klo - base) * kvrow_ + (int64_t) g * HD;
            const __half * vp = vc_[il].as<__half>() + (int64_t) (klo - base) * kvrow_ + (int64_t) g * HD;
            k_gl_q2h<<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(q_.as<float>(), aq_.as<__half>(), t0, rows, G, g, c.n_head);
            // S[r][key] (column-major C(key, r)) = scale K(key, :) . Q(r, :)
            GL_RB(rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, nk, rows, HD, &scale,
                kp, rocblas_datatype_f16_r, (rocblas_int) kvrow_, aq_.p, rocblas_datatype_f16_r, HD,
                &zero, as_.p, rocblas_datatype_f32_r, nk, as_.p, rocblas_datatype_f32_r, nk, rocblas_datatype_f32_r,
                rocblas_gemm_algo_standard, 0, 0));
            k_gl_softmax<<<rows, 256, 0, st_>>>(as_.as<float>(), ap_.as<__half>(), nk, klo, p0, t0, G, swa);
            // O[r][d] (column-major C(d, r)) = sum_key V(key, d) P(r, key)
            GL_RB(rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_none, HD, rows, nk, &one,
                vp, rocblas_datatype_f16_r, (rocblas_int) kvrow_, ap_.p, rocblas_datatype_f16_r, nk,
                &zero, ao2_.p, rocblas_datatype_f32_r, HD, ao2_.p, rocblas_datatype_f32_r, HD, rocblas_datatype_f32_r,
                rocblas_gemm_algo_standard, 0, 0));
            k_gl_gate<<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(ao2_.as<float>(), g_.as<float>(), ao_.as<float>(), t0, rows, G, g, c.n_head);
        }
}

void Glimmer::layer(int il, int nt, int p0, bool gemm) {
    const GlimmerConfig & c = c_;
    const int E = c.n_embd, F = c.n_ff, Hq = c.n_head, Hkv = c.n_head_kv;
    tap(il, nt);
    prof_begin("attn.qkvg", st_, rank_);
    // ---- attention on xn_ (= rms(x) * attn_norm, q8_ its q8_1)
    const DevMat & Wq = M(il, "attn_q.weight"), & Wk = M(il, "attn_k.weight"), & Wv = M(il, "attn_v.weight"), & Wg = M(il, "attn_gate.weight");
    if (gemm) {
        const DevMat * W[4] = {&Wq, &Wk, &Wv, &Wg};
        float * out[4] = {q_.as<float>(), k_.as<float>(), v_.as<float>(), g_.as<float>()};
        gemm_->run_multi(W, 4, xn_.as<float>(), E, out, nt);
    } else if ((nt == 1 ? use_w4_1(Wq) : use_w4(Wq, nt)) && gl_w4_ok(Wk) && gl_w4_ok(Wv) && gl_w4_ok(Wg) && Wk.L.K == Wq.L.K &&
               Wv.L.K == Wq.L.K && Wg.L.K == Wq.L.K) {
        const DevMat * W[4] = {&Wq, &Wk, &Wv, &Wg};   // one launch: the four read the same activations
        float * out[4] = {q_.as<float>(), k_.as<float>(), v_.as<float>(), g_.as<float>()};
        const int64_t os[4] = {Wq.L.N, Wk.L.N, Wv.L.N, Wg.L.N};
        gl_w4_mv(W, 4, q8_.p, out, os, nt, st_, w4y_);
    } else {
        // same numbers, one launch (or nothing run); not when mv() would take q / gate to k_gl_w4 (G9_GL_W4=1: decode = verify)
        if (!(nt == 1 && !use_w4(Wq, nt) && !use_w4(Wg, nt) && mv_q8_pair(Wq, q8_.p, q_.as<float>(), Wg, q8_.p, g_.as<float>(), st_))) {
            mv(Wq, nullptr, q8_.p, q_.as<float>(), nt);
            mv(Wg, nullptr, q8_.p, g_.as<float>(), nt);
        }
        mv(Wk, nullptr, q8_.p, k_.as<float>(), nt);
        mv(Wv, nullptr, q8_.p, v_.as<float>(), nt);
    }
    prof_end(st_, rank_);
    prof_begin("attn.core", st_, rank_);
    const bool swa = c.is_swa[il];
    const float ts = powf(swa ? c.rope_base_swa : c.rope_base, -2.0f / HD);
    k_gl_qk<<<dim3(Hq + Hkv, nt), HD, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), V(il, "attn_q_norm.weight"),
        V(il, "attn_k_norm.weight"), kc_[il].as<__half>(), vc_[il].as<__half>(), Hq, Hkv, c.eps, p0, swa ? sbase_ : 0, swa ? 1 : 0, ts, kvrow_);
    const bool pf = nt > NMAX;
    if (pf) attn_pf(il, nt, p0);
    else attn_dec(il, nt, p0);   // also the q8_1 of ao_ into q8_
    prof_end(st_, rank_);
    prof_begin("attn.out", st_, rank_);
    const DevMat & Wo = M(il, "attn_output.weight");
    if (gemm) gemm_->run(Wo, ao_.as<float>(), (int64_t) Hq * HD, t_.as<float>(), E, nt);
    else mv(Wo, ao_.as<float>(), Wo.quant() ? q8_.p : nullptr, t_.as<float>(), nt);
    prof_end(st_, rank_);
    prof_begin("ts.sum", st_, rank_);
    ts_sum(t_.as<float>(), (size_t) nt * E);
    prof_end(st_, rank_);
    prof_begin("mix", st_, rank_);
    const dim3 mg((E + NBS - 1) / NBS, nt);
    k_gl_mix<1><<<mg, NBS, 0, st_>>>(xres_[cur_].as<float>(), t_.as<float>(), V(il, "post_attention_norm.weight"), c.post_eps,
        xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.as<float>(), (gl_q8_1 *) q8_.p, E);
    prof_end(st_, rank_);
    cur_ ^= 1;
    prof_begin("ffn.gu", st_, rank_);
    // ---- FFN: down(silu(gate . xn) * (up . xn))
    const DevMat & Wfg = M(il, "ffn_gate.weight"), & Wfu = M(il, "ffn_up.weight"), & Wfd = M(il, "ffn_down.weight");
    static const bool glu_on = env_int("G9_NO_GLU", 0) == 0;
    const bool glu = glu_on && mv_q8_glu_ok(Wfu, Wfg);
    const int n = nt * F;
    bool fused = false, q8in = false;   // fused: mv_q8_glu wrote silu(g) * u into fg_; q8in: the product's q8_1 is in q8_
    if (gemm) {
        const DevMat * W[2] = {&Wfg, &Wfu};
        float * out[2] = {fg_.as<float>(), fu_.as<float>()};
        gemm_->run_multi(W, 2, xn_.as<float>(), E, out, nt);
        k_gl_silu_mul<<<(n + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fg_.as<float>(), n);
    } else {
        const bool w4gu = use_w4(Wfg, nt) && gl_w4_ok(Wfu) && Wfu.L.K == Wfg.L.K;
        if (nt == 1 && glu && !w4gu && mv_q8_glu(Wfu, Wfg, q8_.p, fg_.as<float>(), st_)) fused = true;   // decode: gate + up + SwiGLU in one kernel
        else {
            if (w4gu) {
                const DevMat * W[2] = {&Wfg, &Wfu};
                float * out[2] = {fg_.as<float>(), fu_.as<float>()};
                const int64_t os[2] = {Wfg.L.N, Wfu.L.N};
                gl_w4_mv(W, 2, q8_.p, out, os, nt, st_, w4y_);
            } else {
                mv(Wfg, nullptr, q8_.p, fg_.as<float>(), nt);
                mv(Wfu, nullptr, q8_.p, fu_.as<float>(), nt);
            }
            if (Wfd.quant() && n % 256 == 0) {   // the product straight to q8_1 (k_quantize_q8_1's numbers, one launch less)
                if (glu) k_gl_silu_q8<true><<<n / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), (gl_q8_1 *) q8_.p, n);
                else k_gl_silu_q8<false><<<n / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), (gl_q8_1 *) q8_.p, n);
                q8in = true;
            } else {
                if (glu) k_gl_silu_mul_glu<<<(n + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fg_.as<float>(), n);
                else k_gl_silu_mul<<<(n + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fg_.as<float>(), n);
            }
        }
    }
    prof_end(st_, rank_);
    prof_begin("ffn.dn", st_, rank_);
    if (gemm) gemm_->run(Wfd, fg_.as<float>(), F, t_.as<float>(), E, nt);
    else if (fused) mv(Wfd, fg_.as<float>(), nullptr, t_.as<float>(), nt);
    else if (q8in) mv(Wfd, nullptr, q8_.p, t_.as<float>(), nt);
    else mv(Wfd, fg_.as<float>(), nullptr, t_.as<float>(), nt);
    prof_end(st_, rank_);
    prof_begin("ts.sum", st_, rank_);
    ts_sum(t_.as<float>(), (size_t) nt * E);
    prof_end(st_, rank_);
    prof_begin("mix", st_, rank_);
    const bool last = il + 1 == c.n_layer;
    // a layer split's cut: the next layer is another card's, so its attn_norm is a separate launch after the hop (pass())
    const bool cut_after = !cuts_.empty() && !last && side_of_layer(il + 1) != side_of_layer(il);
    if (cut_after)
        k_gl_mix<2><<<mg, NBS, 0, st_>>>(xres_[cur_].as<float>(), t_.as<float>(), V(il, "post_ffw_norm.weight"), c.post_eps,
            xres_[cur_ ^ 1].as<float>(), nullptr, 0.0f, nullptr, nullptr, E);
    else
        k_gl_mix<1><<<mg, NBS, 0, st_>>>(xres_[cur_].as<float>(), t_.as<float>(), V(il, "post_ffw_norm.weight"), c.post_eps,
            xres_[cur_ ^ 1].as<float>(), last ? w_.vec("output_norm.weight") : V(il + 1, "attn_norm.weight"), c.eps, xn_.as<float>(),
            (gl_q8_1 *) q8_.p, E);
    prof_end(st_, rank_);
    cur_ ^= 1;
}

// the final norm's output is in xn_ / q8_ (the last layer's mix used output_norm). lm 1: the last row's logits into row 0;
// lm 2: every row's (host: also copied out). Returns the last row's device logits.
const float * Glimmer::pass_head(int nt, int lm, float * host) {
    if (rank_ != 0 || lm == 0) return logits_.as<float>();
    const int64_t V = c_.n_vocab, ys = c_.n_embd / QK8;
    const gl_q8_1 * q8 = (const gl_q8_1 *) q8_.p;
    float * lg = logits_.as<float>();
    if (lm == 1) {
        mv(*lm_, nullptr, q8 + (size_t) (nt - 1) * ys, lg, 1);
        k_gl_softcap<<<(unsigned) ((V + 255) / 256), 256, 0, st_>>>(lg, V, c_.logit_scale, c_.softcap);
        return lg;
    }
    int m = 0;
    for (int r0 = 0; r0 < nt; r0 += NMAX) {
        m = std::min(NMAX, nt - r0);
        mv(*lm_, nullptr, q8 + (size_t) r0 * ys, lg, m);
        k_gl_softcap<<<(unsigned) ((m * V + 255) / 256), 256, 0, st_>>>(lg, m * V, c_.logit_scale, c_.softcap);
        if (host) {
            G9_CK(hipMemcpyAsync(host + (size_t) r0 * V, lg, (size_t) m * V * 4, hipMemcpyDeviceToHost, st_));
            G9_CK(hipStreamSynchronize(st_));
        }
    }
    return lg + (size_t) (m - 1) * V;
}

const float * Glimmer::pass(const float * rows, int nt, int lm, float * host) {
    const GlimmerConfig & c = c_;
    if (nt < 1 || nt > T_) throw std::runtime_error("glimmer: pass of " + std::to_string(nt) + " tokens (1 .. " + std::to_string(T_) + ")");
    const int p0 = n_past_;
    if (p0 + nt > o_.n_ctx) throw std::runtime_error("glimmer: context full (" + std::to_string(o_.n_ctx) + " tokens)");
    const bool gemm = nt > NMAX || (vgemm_ > 0 && nt >= vgemm_);   // prefill chunks; G9_GL_VERIFY_GEMM: verify too (attention stays attn_dec)
    const bool prof = gl_prof_on();
    const auto tp0 = std::chrono::steady_clock::now();
    if (!cuts_.empty()) go_side(0);   // the pass starts at side 0 (between calls the home side is current)
    if (gemm) gemm_->begin();
    prof_begin("entry", st_, rank_);
    swa_slide(p0, nt);
    upload_rows(rows, nt);
    // x = rms(embd) (no weight); xn = rms(x) * attn_norm of layer 0
    k_gl_mix<0><<<dim3((c.n_embd + NBS - 1) / NBS, nt), NBS, 0, st_>>>(t_.as<float>(), nullptr, nullptr, c.eps, xres_[cur_].as<float>(),
        V(0, "attn_norm.weight"), c.eps, xn_.as<float>(), (gl_q8_1 *) q8_.p, c.n_embd);
    prof_end(st_, rank_);
    for (int il = 0; il < c.n_layer; ++il) {
        if (!cuts_.empty() && side_of_layer(il) != side_) {   // a cut: the residual to the next side's card
            prof_begin("hop", st_, rank_);
            hop(xres_[cur_], (size_t) nt * c.n_embd * 4);
            prof_end(st_, rank_);
            if (gemm) gemm_->begin();
        }
        if (!cuts_.empty() && il > 0 && side_of_layer(il) != side_of_layer(il - 1)) {   // the cut layer's attn_norm (k_gl_mix MODE 3)
            prof_begin("mix", st_, rank_);
            k_gl_mix<3><<<dim3((c.n_embd + NBS - 1) / NBS, nt), NBS, 0, st_>>>(xres_[cur_].as<float>(), nullptr, nullptr, 0.0f, nullptr,
                V(il, "attn_norm.weight"), c.eps, xn_.as<float>(), (gl_q8_1 *) q8_.p, c.n_embd);
            prof_end(st_, rank_);
        }
        layer(il, nt, p0, gemm);
    }
    if (!taps_.empty() && rank_ == 0) {
        tap_n_ = nt; tap_p0_ = p0;
        if (on_tap) on_tap(tapb_.as<float>(), nt, p0);
    }
    prof_begin("head", st_, rank_);
    const float * lg = pass_head(nt, lm, host);
    prof_end(st_, rank_);
    if (prof && rank_ == 0) {
        if (!cuts_.empty()) sync_sides();
        G9_CK(hipStreamSynchronize(st_));
        const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        prof_pass_done(nt > NMAX ? 1 : 4, wall);
    }
    return lg;
}

// ------------------------------------------------------------------ public passes

const float * Glimmer::decode(int32_t token) {
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.decode(token); });
    G9_CK(hipEventSynchronize(pin_ev_));
    embed_host(&token, 1, pin_);
    const float * lg = pass(pin_, 1, 1, nullptr);
    ++n_past_; last_n_ = 0;
    return lg;
}

const float * Glimmer::step_embd(const float * embd) {
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.step_embd(embd); });
    const float * lg = pass(embd, 1, 1, nullptr);
    ++n_past_; last_n_ = 0;
    return lg;
}

void Glimmer::forward_n(const int32_t * toks, int n) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.forward_n(toks, n); }); return; }
    if (n < 1 || n > NMAX) throw std::runtime_error("glimmer: forward_n of 1 .. 24 tokens");
    G9_CK(hipEventSynchronize(pin_ev_));
    embed_host(toks, n, pin_);
    pass(pin_, n, 2, nullptr);
    last_n_ = n;
}

void Glimmer::forward_n_embd(const float * rows, int n) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.forward_n_embd(rows, n); }); return; }
    if (n < 1 || n > NMAX) throw std::runtime_error("glimmer: forward_n of 1 .. 24 rows");
    pass(rows, n, 2, nullptr);
    last_n_ = n;
}

void Glimmer::commit(int a) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.commit(a); }); return; }
    if (a < 0 || a > last_n_) throw std::runtime_error("glimmer: commit " + std::to_string(a) + " of a forward_n of " + std::to_string(last_n_));
    n_past_ += a; last_n_ = 0;
}

const float * Glimmer::logits_n(int i) const { return logits_.as<float>() + (size_t) i * c0_.n_vocab; }

// n rows (host): token ids (toks) or embedding rows (rows), in chunks; committed
const float * Glimmer::prefill_any(const int32_t * toks, const float * rows, int n, float * all_logits) {
    if (n < 1) throw std::runtime_error("glimmer: empty prefill");
    const int E = c_.n_embd;
    const int ch = n < pf_min_ ? NMAX : pm_;
    const float * lg = nullptr;
    std::vector<float> buf;
    for (int j0 = 0; j0 < n; j0 += ch) {
        const int nt = std::min(ch, n - j0);
        const float * r;
        if (toks) {
            G9_CK(hipEventSynchronize(pin_ev_));
            embed_host(toks + j0, nt, pin_);
            r = pin_;
        } else r = rows + (size_t) j0 * E;
        const bool lastc = j0 + nt == n;
        lg = pass(r, nt, all_logits ? 2 : lastc ? 1 : 0, all_logits ? all_logits + (size_t) j0 * c0_.n_vocab : nullptr);
        n_past_ += nt;
    }
    last_n_ = 0;
    return lg;
}

const float * Glimmer::prefill(const int32_t * toks, int n, float * all_logits) {
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.prefill(toks, n, r.rank_ == 0 ? all_logits : nullptr); });
    return prefill_any(toks, nullptr, n, all_logits);
}

const float * Glimmer::prefill_embd(const float * rows, int n, float * all_logits) {
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.prefill_embd(rows, n, r.rank_ == 0 ? all_logits : nullptr); });
    return prefill_any(nullptr, rows, n, all_logits);
}

// ------------------------------------------------------------------ logits out

void Glimmer::row_to_host(const float * row, float * out) const {
    G9_CK(hipMemcpyAsync(out, row, (size_t) c0_.n_vocab * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
}

void Glimmer::argmax_rows(int n, int32_t * ids) {
    if (n < 1 || n > NMAX) throw std::runtime_error("glimmer: argmax_rows of 1 .. 24 rows");
    k_gl_argmax<<<n, 1024, 0, st_>>>(logits_.as<float>(), c0_.n_vocab, amax_.as<int>());
    G9_CK(hipMemcpyAsync(amax_h_, amax_.p, (size_t) n * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    for (int i = 0; i < n; ++i) ids[i] = amax_h_[i];
}

void Glimmer::topk_rows(const float * src, int nrows, int K, int32_t * ids, float * vals) {
    const int V = c0_.n_vocab;
    if (K < 1 || K > 64) throw std::runtime_error("glimmer: top-k of 1 .. 64");
    std::vector<float> row(V);
    std::vector<int32_t> ix(V);
    for (int r = 0; r < nrows; ++r) {
        row_to_host(src + (size_t) r * V, row.data());
        for (int i = 0; i < V; ++i) ix[i] = i;
        std::partial_sort(ix.begin(), ix.begin() + K, ix.end(), [&](int32_t a, int32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
        for (int k = 0; k < K; ++k) { ids[r * K + k] = ix[k]; vals[r * K + k] = row[ix[k]]; }
    }
}

void Glimmer::topk_to_host(int K, int32_t * ids, float * vals) { topk_rows(logits_.as<float>(), 1, K, ids, vals); }

void Glimmer::lm_head_raw(const float * d_h, const void * hq8, int n, float * d_out, int64_t ld, hipStream_t st) {
    if (rank_ != 0 || !lm_) throw std::runtime_error("glimmer: lm_head_raw on a rank without the lm head");
    if (n < 1) return;
    if (!st) st = st_;
    const int64_t E = c0_.n_embd, V = c0_.n_vocab;
    if (ld <= 0) ld = V;
    if (!lm_->quant()) { mv_f32(*lm_, 0, d_h, E, d_out, ld, n, st); return; }
    if (!hq8) {
        if (n > lmq8_rows_) { lmq8_.alloc((size_t) n * q8_bytes(E)); lmq8_rows_ = n; }
        quantize_q8_1(d_h, lmq8_.p, E, n, st);
        hq8 = lmq8_.p;
    }
    if (use_w4(*lm_, n) || (n == 1 && use_w4_1(*lm_))) {   // the head read once for up to 16 rows (mv_q8: 4 ROW columns a pass)
        const DevMat * w1 = lm_;
        gl_w4_mv(&w1, 1, hq8, &d_out, &ld, n, st, lmw4y_);
        return;
    }
    mv_q8(*lm_, 0, hq8, E / QK8, d_out, ld, n, st);
}

} // namespace g9
