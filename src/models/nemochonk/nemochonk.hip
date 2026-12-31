// NemoChonk Nano (nemochonk.h). The kernels follow llama.cpp's reference arithmetic: read / write of the hyper-connection
// streams (src/models/nemochonk.cpp build_trunk), the GDP delta product (ggml ggml_compute_forward_gated_delta_net, one
// scalar decay per head, applied on the first step, the read on the last), relu^2 (build_relu_clamp: limit * tanh(x /
// limit), relu, sqr), MoE routing (build_moe_ffn: sigmoid scores, bias, top-k, the unbiased probs renormalised x scale).
#include "nemochonk.h"
#include "device.h"
#include "dgraph.h"
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <thread>
#include <stdexcept>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <vector>

#include "mv_fast.inc"      // upstream: self-contained (opens and closes namespace g9)
#include "nm_prelude.inc"    // the v4 matvec helpers the fused expert kernel reuses; opens namespace g9 (this file closes it)

// the per-token values of a recorded decode step, on the card (dgraph.h's rules): the position the KV store and the
// attention read, and the bases the barrier targets and the sequence numbers of a step are offsets from. Written by
// k_nm_step, launched plainly before the step's graph; the kernels that need them read the card's copy
// col: N1, the verify's column (forward_n), so a recorded graph saves its rows per column
struct NmStepD { int pos, bar, seq, xseq, col; };
static __device__ NmStepD g_nm_step;
__global__ void k_nm_step(NmStepD v) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        g_nm_step = v;
        __threadfence_system();
    }
}
// one/two fields of the step, read by thread 0 of the block and handed out through shared memory: the value was written
// by the kernel just before, in another dispatch, so it has to come from L2 (an atomic read) and not from the card's
// caches of the previous pass. sh: 1 (or 2) ints of shared memory
static __device__ __forceinline__ int nm_step_1(const int & f, int * sh) {
    if (threadIdx.x == 0) sh[0] = atomicAdd((int *) &f, 0);
    __syncthreads();
    return sh[0];
}
static __device__ __forceinline__ void nm_step_2(const int & f0, const int & f1, int * sh) {
    if (threadIdx.x == 0) { sh[0] = atomicAdd((int *) &f0, 0); sh[1] = atomicAdd((int *) &f1, 0); }
    __syncthreads();
}
static DInt nm_off(unsigned v, unsigned base) { return DInt::rel((int) (v - base)); }   // host: v as the step's base + offset

bool nemochonk_is_mat(const TensorInfo & t) {
    if (t.n_dims < 2) return false;
    const std::string & n = t.name;
    if (n == "output.weight") return true;
    if (n == "token_embd.weight") return false;   // host lookup (embed_row)
    static const char * const kMats[] = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight",
        "indexer.attn_q_b.weight", "indexer.attn_k.weight", "indexer.proj.weight",
        "ffn_up.weight", "ffn_down.weight", "ffn_gate_inp.weight", "ffn_latent_down.weight", "ffn_latent_up.weight",
        "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
        "nextn.eh_proj.weight",   // the MTP draft layer's e / h projection
    };
    for (const char * s : kMats) {
        const size_t l = strlen(s);
        if (n.size() >= l && n.compare(n.size() - l, l, s) == 0) return true;
    }
    return false;
}

namespace {

struct nm_q8_1 { __half2 ds; int8_t qs[32]; };   // ggml block_q8_1 (36 bytes)
static_assert(sizeof(nm_q8_1) == 36, "q8_1");

// sum over a block (64-lane waves); sh: at least blockDim.x / 64 floats
static __device__ __forceinline__ float nm_sum(float v, float * sh) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    const int nw = (int) (blockDim.x + 63) / 64;
    if (nw <= 1) return v;
    __syncthreads();
    if (threadIdx.x % 64 == 0) sh[threadIdx.x / 64] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += sh[i];
    return t;
}

// 32 lanes -> one q8_1 block: qs[i % 32], ds = (d, d * sum q) (ggml-cuda quantize_q8_1 math)
static __device__ __forceinline__ void nm_q8_store(float v, int64_t i, nm_q8_1 * yq) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    int s = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
    nm_q8_1 * b = yq + i / 32;
    b->qs[i % 32] = q;
    if (i % 32 == 0) b->ds = make_half2(d, d * s);
}

// streams[s][i] = e[i]
__global__ void k_nm_init(const float * __restrict__ e, float * __restrict__ st, int n, float pert) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = e[i] * (1.0f + pert * (float) ((i % 3) - 1));   // G9_NM_PERTURB: a chaos probe (relative, per-dim pattern)
    st[i] = v; st[n + i] = v; st[2 * n + i] = v;
}

// 4 values a lane: 8 consecutive lanes (a width 8 shfl group) form one q8_1 block; i4 is the float4 index
static __device__ __forceinline__ void nm_q8_store4(float4 v, int64_t i4, nm_q8_1 * yq) {
    float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    a = fmaxf(a, __shfl_xor(a, 1, 8)); a = fmaxf(a, __shfl_xor(a, 2, 8)); a = fmaxf(a, __shfl_xor(a, 4, 8));
    const float d = a / 127.0f;
    const float f[4] = {v.x, v.y, v.z, v.w};
    int q[4], s = 0;
    for (int j = 0; j < 4; ++j) { q[j] = a == 0.0f ? 0 : (int) roundf(f[j] / d); s += q[j]; }
    s += __shfl_xor(s, 1, 8); s += __shfl_xor(s, 2, 8); s += __shfl_xor(s, 4, 8);
    nm_q8_1 * b = yq + (i4 >> 3);
    const int l8 = (int) (i4 & 7);
    ((int *) b->qs)[l8] = ((q[0] & 0xFF) | ((q[1] & 0xFF) << 8) | ((q[2] & 0xFF) << 16) | ((q[3] & 0xFF) << 24));
    if (l8 == 0) b->ds = make_half2(d, d * (float) s);
}

// y = rms(sum_s r[s] * streams[s]) * w, also as q8_1 in yq; one block, n a multiple of 1024 (float4 loads, 4 values a
// lane: the strided scalar loop was 25 us a call)
__global__ void __launch_bounds__(512) k_nm_read(const float * __restrict__ st, const float * __restrict__ r, const float * __restrict__ w,
                                                 float * __restrict__ y, nm_q8_1 * __restrict__ yq, int n, float eps) {
    __shared__ float sh[16];
    st += (size_t) blockIdx.y * 3 * n;   // blockIdx.y: the chunk's token (prefill); the buffers row-major
    y += (size_t) blockIdx.y * n;
    if (yq) yq += (size_t) blockIdx.y * (n / 32);
    const int t = threadIdx.x, T = (int) blockDim.x, n4 = n >> 2;
    const float4 * s0 = (const float4 *) st, * s1 = (const float4 *) (st + n), * s2 = (const float4 *) (st + 2 * n);
    const float4 * w4 = (const float4 *) w;
    float4 * y4 = (float4 *) y;
    const float r0 = r[0], r1 = r[1], r2 = r[2];
    // one pass: the mixed values stay in registers (the second pass re-read 3 x n floats from a single block)
    float4 v[2];
    const bool h0 = t < n4, h1 = t + T < n4;
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = t + k * T;
        if (i < n4) {
            const float4 a = s0[i], b = s1[i], c = s2[i];
            v[k] = make_float4(r0 * a.x + r1 * b.x + r2 * c.x, r0 * a.y + r1 * b.y + r2 * c.y,
                               r0 * a.z + r1 * b.z + r2 * c.z, r0 * a.w + r1 * b.w + r2 * c.w);
            ss += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;
        }
    }
    for (int i = t + 2 * T; i < n4; i += T) {   // beyond two chunks a thread (n > 16 KiB of floats)
        const float4 a = s0[i], b = s1[i], c = s2[i];
        const float x = r0 * a.x + r1 * b.x + r2 * c.x, xx = r0 * a.y + r1 * b.y + r2 * c.y;
        const float z = r0 * a.z + r1 * b.z + r2 * c.z, ww = r0 * a.w + r1 * b.w + r2 * c.w;
        ss += x * x + xx * xx + z * z + ww * ww;
    }
    ss = nm_sum(ss, sh);
    const float sc = rsqrtf(ss / n + eps);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = t + k * T;
        if (i < n4) {
            const float4 wv = w4[i];
            const float4 o = make_float4(v[k].x * sc * wv.x, v[k].y * sc * wv.y, v[k].z * sc * wv.z, v[k].w * sc * wv.w);
            y4[i] = o;
            if (yq) nm_q8_store4(o, i, yq);
        }
    }
    for (int i = t + 2 * T; i < n4; i += T) {
        const float4 a = s0[i], b = s1[i], c = s2[i], wv = w4[i];
        float4 o;
        o.x = (r0 * a.x + r1 * b.x + r2 * c.x) * sc * wv.x;
        o.y = (r0 * a.y + r1 * b.y + r2 * c.y) * sc * wv.y;
        o.z = (r0 * a.z + r1 * b.z + r2 * c.z) * sc * wv.z;
        o.w = (r0 * a.w + r1 * b.w + r2 * c.w) * sc * wv.w;
        y4[i] = o;
        if (yq) nm_q8_store4(o, i, yq);
    }
}

// y = rms(x) * w, also as q8_1 (in place: y may be x); one block, n a multiple of 32 and <= 8192
__global__ void __launch_bounds__(256) k_nm_norm(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ y,
                                                 nm_q8_1 * __restrict__ yq, int n, float eps) {
    __shared__ float sh[8];
    const int t = threadIdx.x, tk = blockIdx.y;
    x += (size_t) tk * n; y += (size_t) tk * n;
    if (yq) yq += (size_t) tk * (n / 32);
    float ss = 0.0f;
    for (int i = t; i < n; i += 256) { const float v = x[i]; ss += v * v; }
    ss = nm_sum(ss, sh);
    const float sc = rsqrtf(ss / n + eps);
    for (int i = t; i < n; i += 256) {
        const float yi = x[i] * sc * w[i];
        y[i] = yi;
        if (yq) nm_q8_store(yi, i, yq);
    }
}

// streams' = mix (3 x 3) * streams + w[r] * upd (in place)
__global__ void k_nm_write(float * __restrict__ st, const float * __restrict__ mix, const float * __restrict__ w,
                           const float * __restrict__ upd, const float * __restrict__ upd2, int n, int us) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, tk = blockIdx.y;
    if (i >= n) return;
    st += (size_t) tk * 3 * n;
    upd += (size_t) tk * us;
    if (upd2) upd2 += (size_t) tk * us;
    const float s0 = st[i], s1 = st[n + i], s2 = st[2 * n + i];
    const float u = upd[i] + (upd2 ? upd2[i] : 0.0f);
    st[i]         = mix[0] * s0 + mix[1] * s1 + mix[2] * s2 + w[0] * u;
    st[n + i]     = mix[3] * s0 + mix[4] * s1 + mix[5] * s2 + w[1] * u;
    st[2 * n + i] = mix[6] * s0 + mix[7] * s1 + mix[8] * s2 + w[2] * u;
}

// x = relu(lim * tanh(x / lim))^2, q8_1 of it in yq (n a multiple of 32; rows of the q8 are K = a multiple of 32)
__global__ void k_nm_relu2(float * __restrict__ x, nm_q8_1 * __restrict__ yq, int64_t n, float lim) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = lim * tanhf(x[i] / lim);
    v = v > 0.0f ? v : 0.0f;
    v = v * v;
    x[i] = v;
    nm_q8_store(v, i, yq);
}

// out += a
__global__ void k_nm_add(float * __restrict__ out, const float * __restrict__ a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] += a[i];
}

// ssm conv (kernel 4, oldest first) + silu, in place on x; state [C][3]
__global__ void k_nm_conv(const float * __restrict__ cw, float * __restrict__ x, float * __restrict__ state, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float * s = state + (size_t) c * 3;
    const float xc = x[c];
    const float v = s[0] * cw[c * 4] + s[1] * cw[c * 4 + 1] + s[2] * cw[c * 4 + 2] + xc * cw[c * 4 + 3];
    x[c] = v / (1.0f + expf(-v));
    s[0] = s[1]; s[1] = s[2]; s[2] = xc;
}

// build_gdn_l2_norm: x = x / ||x|| (eps / n under the rms), one block a row (n = 128). Two arrays in one launch:
// the first nq blocks normalise q, the rest k.
__global__ void k_nm_l2norm(float * __restrict__ q, int nq, float * __restrict__ k, int n, float eps, int64_t qs, int64_t ks) {
    __shared__ float sh[8];
    const int b = blockIdx.x, t = threadIdx.x, tk = blockIdx.y;
    q += (size_t) tk * qs; k += (size_t) tk * ks;
    float * xr = b < nq ? q + (size_t) b * n : k + (size_t) (b - nq) * n;
    float s = 0.0f;
    for (int i = t; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = nm_sum(s, sh);
    const float sc = rsqrtf(s / n + eps / n) * rsqrtf((float) n);
    for (int i = t; i < n; i += blockDim.x) xr[i] *= sc;
}

// out[r] = W[r] . x  (W: N rows of K floats; the ssm alpha / beta arrays, uploaded fp32). Two arrays in one launch:
// the first n0 blocks are W0 -> o0, the rest W1 -> o1.
__global__ void k_nm_dot_rows(const float * __restrict__ W0, const float * __restrict__ W1, const float * __restrict__ x,
                              float * __restrict__ o0, float * __restrict__ o1, int n0, int K, int64_t xs, int64_t o0s, int64_t o1s) {
    __shared__ float sh[8];
    const int b = blockIdx.x, tk = blockIdx.y;
    x += (size_t) tk * xs; o0 += (size_t) tk * o0s; o1 += (size_t) tk * o1s;
    const float * wr = b < n0 ? W0 + (size_t) b * K : W1 + (size_t) (b - n0) * K;
    float s = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) s += wr[i] * x[i];
    s = nm_sum(s, sh);
    if (threadIdx.x == 0) { if (b < n0) o0[b] = s; else o1[b - n0] = s; }
}

// g[h] = softplus(alpha[h] + dt_b[h]) * a[h]; beta[j] = sigmoid(beta[j])
__global__ void k_nm_gates(const float * __restrict__ alpha, const float * __restrict__ dtb, const float * __restrict__ a,
                           float * __restrict__ beta, float * __restrict__ g, int H, int H3, float dmin) {
    const int t = threadIdx.x, tk = blockIdx.y;
    alpha += (size_t) tk * H; g += (size_t) tk * H; beta += (size_t) tk * H3;
    if (t < H) {
        const float x = alpha[t] + dtb[t];
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        float gg = sp * a[t];
        if (dmin < 0.0f) gg = fminf(fmaxf(gg, dmin), 0.0f);
        g[t] = gg;
    }
    for (int j = t; j < H3; j += blockDim.x) beta[j] = 1.0f / (1.0f + expf(-beta[j]));
}

// the chunk's attention keys / values into the cache (a block a token: they must all be there before any of the chunk's
// attention runs, each token reading its predecessors' keys)
template <bool STEP>
__global__ void k_nm_kv_store_p(const float * __restrict__ kd, const float * __restrict__ vd, __half * __restrict__ kc,
                               __half * __restrict__ vc, int HD, int pos0, int64_t ks) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x, tk = blockIdx.y;
    if (d >= HD) return;
    if (STEP) { __shared__ int sh[1]; pos0 = nm_step_1(g_nm_step.pos, sh); }
    const size_t p = (size_t) (pos0 + tk) * HD + d;
    kc[p] = __float2half(kd[(size_t) tk * ks + d]);
    vc[p] = __float2half(vd[(size_t) tk * ks + d]);
}

// k_nm_attn over a chunk: blockIdx.y = the token (its position pos0 + tk), grid.x = the query heads; STEP (G21): pos0
// off g_nm_step, so a recorded graph serves any position
template <bool STEP>
__global__ void __launch_bounds__(256) k_nm_attn_p(const float * __restrict__ q, const __half * __restrict__ kc,
        const __half * __restrict__ vc, float * __restrict__ out, nm_q8_1 * __restrict__ outq, int HD, float scale, int pos0,
        int64_t qs, int64_t os, int64_t oqs) {
    __shared__ float sm[8], sl[8], sa[8][256], so[256];
    if (STEP) { __shared__ int sh[1]; pos0 = nm_step_1(g_nm_step.pos, sh); }
    const int p = pos0 + blockIdx.y;
    const int h = blockIdx.x, t = threadIdx.x, w = t >> 5, lane = t & 31;
    q += (size_t) blockIdx.y * qs;
    out += (size_t) blockIdx.y * os;
    if (outq) outq += (size_t) blockIdx.y * oqs;
    float qv[8], acc[8];
    for (int j = 0; j < 8; ++j) { qv[j] = q[(size_t) h * HD + lane * 8 + j]; acc[j] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    for (int pk = w; pk <= p; pk += 8) {
        union { uint4 u; __half2 h2[4]; } kk, vv;
        kk.u = *(const uint4 *) (kc + (size_t) pk * HD + lane * 8);
        float sp = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float2 f = __half22float2(kk.h2[j]); sp += qv[2 * j] * f.x + qv[2 * j + 1] * f.y; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor(sp, o, 32);
        const float sc = sp * scale;
        const float mn = fmaxf(m, sc);
        const float corr = expf(m - mn), ex = expf(sc - mn);
        vv.u = *(const uint4 *) (vc + (size_t) pk * HD + lane * 8);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(vv.h2[j]);
            acc[2 * j] = acc[2 * j] * corr + ex * f.x;
            acc[2 * j + 1] = acc[2 * j + 1] * corr + ex * f.y;
        }
        l = l * corr + ex;
        m = mn;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) sa[w][lane * 8 + j] = acc[j];
    if (lane == 0) { sm[w] = m; sl[w] = l; }
    __syncthreads();
    if (t < 32) {
        float M = -INFINITY;
        for (int u = 0; u < 8; ++u) M = fmaxf(M, sm[u]);
        float L = 0.0f, a[8];
        for (int j = 0; j < 8; ++j) a[j] = 0.0f;
        for (int u = 0; u < 8; ++u) {
            const float e = sm[u] == -INFINITY ? 0.0f : expf(sm[u] - M);
            L += sl[u] * e;
            for (int j = 0; j < 8; ++j) a[j] += sa[u][lane * 8 + j] * e;
        }
        for (int j = 0; j < 8; ++j) {
            const float v = a[j] / L;
            so[lane * 8 + j] = v;
            out[(size_t) h * HD + lane * 8 + j] = v;
        }
        __syncwarp();
        for (int c = 0; c < 8; ++c) {   // the head's 8 q8_1 blocks, a lane a value
            const int i = c * 32 + t;
            nm_q8_store(so[i], (int64_t) h * HD + i, outq);
        }
    }
}

// the hop's fp16 conversion (G10): the chunk's streams cross the host link as halves (the cards' host link is 0.85 GB/s
// on 2..11: half the bytes)
__global__ void k_nm_cvt_f2h(const float * __restrict__ x, __half * __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}
__global__ void k_nm_cvt_h2f(const __half * __restrict__ x, float * __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(x[i]);
}

// the same conv over a chunk's P tokens: a thread a channel, the state chain in registers (the token's row stride xs);
// wst 0: the state is left as it was (G20: commit(a) shifts it by the accepted prefix's rows)
__global__ void k_nm_conv_p(const float * __restrict__ cw, float * __restrict__ x, float * __restrict__ state, int C, int P, int64_t xs,
                            int wst = 1) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float * s = state + (size_t) c * 3;
    float s0 = s[0], s1 = s[1], s2 = s[2];
    const float c0 = cw[c * 4], c1 = cw[c * 4 + 1], c2 = cw[c * 4 + 2], c3 = cw[c * 4 + 3];
    float xc = x[c];   // the next token's channel prefetched (a global load's latency out of the serial chain)
    for (int t = 0; t < P; ++t) {
        const float xn = t + 1 < P ? x[(size_t) (t + 1) * xs + c] : 0.0f;
        const float v = s0 * c0 + s1 * c1 + s2 * c2 + xc * c3;
        x[(size_t) t * xs + c] = v / (1.0f + expf(-v));
        s0 = s1; s1 = s2; s2 = xc;
        xc = xn;
    }
    if (wst) { s[0] = s0; s[1] = s1; s[2] = s2; }
}

// G20: the conv window advanced by a tokens' raw rows - k_nm_conv_p's own shift (s0 <- s1 <- s2 <- row t) for the a
// rows the commit keeps. raw: [a][xs] the packed pre-conv rows
__global__ void k_nm_conv_commit(const float * __restrict__ raw, float * __restrict__ state, int C, int a, int64_t xs) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float * s = state + (size_t) c * 3;
    float s0 = s[0], s1 = s[1], s2 = s[2];
    for (int t = 0; t < a; ++t) { s0 = s1; s1 = s2; s2 = raw[(size_t) t * xs + c]; }
    s[0] = s0; s[1] = s1; s[2] = s2;
}

// the chunk's q, k, v rows (their own buffers, a row N each) into the packed conv row at oq / ok / ov
__global__ void k_nm_qkv_pack(const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v, float * __restrict__ out,
                              int nq, int nk, int nv, int oq, int ok, int ov, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, tk = blockIdx.y;
    if (i >= D) return;
    float * r = out + (size_t) tk * D;
    if (i < nq) r[oq + i] = q[(size_t) tk * nq + i];
    else if (i < nq + nk) r[ok + i - nq] = k[(size_t) tk * nk + i - nq];
    else if (i < nq + nk + nv) r[ov + i - nq - nk] = v[(size_t) tk * nv + i - nq - nk];
}

// GDP (ggml_gated_delta_net, one token, steps = SR_ householders a head): S[h][j][i] (j: v index < VG, i: k index < DL),
// q [H][DL], k [SR][H][DL], v [SR][H][VG], g [H], beta [SR][H], out [H][VG]; block a head, 4 threads a row of 32 i's
__global__ void __launch_bounds__(256) k_nm_gdp(float * __restrict__ S, const float * __restrict__ q, const float * __restrict__ k,
        const float * __restrict__ v, const float * __restrict__ g, const float * __restrict__ beta, float * __restrict__ out,
        int H, int DL, int STEPS, float scale, int wst = 1) {
    constexpr int NC = 32;   // DL / 4
    const int h = blockIdx.x, t = threadIdx.x;
    const int j = t >> 2, sub = t & 3;
    float * row = S + ((size_t) h * 64 + j) * DL + sub * NC;
    float m[NC];
#pragma unroll
    for (int i = 0; i < NC; ++i) m[i] = row[i];
    const float eg = expf(g[h]);
    for (int step = 0; step < STEPS; ++step) {
        const float dec = step == 0 ? eg : 1.0f;
        const float * ks = k + ((size_t) step * H + h) * DL + sub * NC;
        float kv[NC];
#pragma unroll
        for (int i = 0; i < NC; ++i) kv[i] = ks[i];
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < NC; ++i) dot += m[i] * kv[i];
        dot += __shfl_xor(dot, 1, 64); dot += __shfl_xor(dot, 2, 64);
        const float vv = v[((size_t) step * H + h) * 64 + j];
        const float delta = (vv - dec * dot) * beta[step * H + h];
#pragma unroll
        for (int i = 0; i < NC; ++i) m[i] = dec * m[i] + kv[i] * delta;
    }
    const float * qh = q + (size_t) h * DL + sub * NC;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < NC; ++i) acc += m[i] * qh[i];
    acc += __shfl_xor(acc, 1, 64); acc += __shfl_xor(acc, 2, 64);
    if (sub == 0) out[h * 64 + j] = acc * scale;
    if (wst) {
#pragma unroll
        for (int i = 0; i < NC; ++i) row[i] = m[i];
    }
}

// the same recurrence over a chunk's P tokens: the block's state rows in registers across the whole chunk (one launch
// instead of a launch a token); q / k / v / g / beta / out a row stride each
__global__ void __launch_bounds__(64) k_nm_gdp_p(float * __restrict__ S, const float * __restrict__ q, const float * __restrict__ k,
        const float * __restrict__ v, const float * __restrict__ g, const float * __restrict__ beta, float * __restrict__ out,
        int H, int DL, int STEPS, float scale, int P, int64_t qs, int64_t ks, int64_t vs, int64_t gs, int64_t bs, int64_t os, int VG,
        int wst = 1) {
    constexpr int NC = 32;   // DL / 4
    const int h = blockIdx.x, t = threadIdx.x;
    const int j = blockIdx.y * (blockDim.x >> 2) + (t >> 2), sub = t & 3;   // blockIdx.y: a block of the head's v rows
    if (j >= VG) return;
    float * row = S + ((size_t) h * 64 + j) * DL + sub * NC;
    float m[NC];
#pragma unroll
    for (int i = 0; i < NC; ++i) m[i] = row[i];
    for (int tk = 0; tk < P; ++tk) {
        const float eg = expf(g[(size_t) tk * gs + h]);
        const float * qt = q + (size_t) tk * qs + (size_t) h * DL + sub * NC;
        const float * kt = k + (size_t) tk * ks + h * DL + sub * NC;
        const float * vt = v + (size_t) tk * vs + h * VG;
        const float * bt = beta + (size_t) tk * bs + h;
        for (int step = 0; step < STEPS; ++step) {
            const float dec = step == 0 ? eg : 1.0f;
            const float * ks2 = kt + (size_t) step * H * DL;
            float kv[NC];
#pragma unroll
            for (int i = 0; i < NC; ++i) kv[i] = ks2[i];
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < NC; ++i) dot += m[i] * kv[i];
            dot += __shfl_xor(dot, 1, 64); dot += __shfl_xor(dot, 2, 64);
            const float vv = vt[step * H * VG + j];
            const float delta = (vv - dec * dot) * bt[step * H];
#pragma unroll
            for (int i = 0; i < NC; ++i) m[i] = dec * m[i] + kv[i] * delta;
        }
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < NC; ++i) acc += m[i] * qt[i];
        acc += __shfl_xor(acc, 1, 64); acc += __shfl_xor(acc, 2, 64);
        if (sub == 0) out[(size_t) tk * os + h * VG + j] = acc * scale;
    }
    if (wst) {
#pragma unroll
        for (int i = 0; i < NC; ++i) row[i] = m[i];
    }
}

// sum over a 32-lane warp in the butterfly's order (k_gdn_pf_scan_c's row16_sum, one more step)
static __device__ __forceinline__ float nm_warp_sum(float v) {
    // the DPP row_ror sum of the 16-lane rows (k_gdn_pf_scan_c's row16_sum), then the two rows
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x124, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x122, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x121, 0xF, 0xF, false));
    v += __shfl_xor(v, 16, 32);
    return v;
}

// GDP recurrence over a chunk's P tokens (Qwen4's k_gdn_pf_scan_c, G3): a value column's state row (DL values) across a
// warp (RPL values a lane, in registers); block (h, y) runs the NV/CPP columns y*CPP .. +CPP of head h; q, k, v, g,
// beta come in chunks of TC tokens through LDS, the next chunk prefetched into registers while this one runs. SR
// householders a token share the state (dec = exp(g) at the first, 1 after). qkv: the packed chunk row [P][D].
template <int SV, int NV, int TB, int TC, int SR, bool WST = true>
__global__ void __launch_bounds__(TB) k_nm_gdp_p2(float * __restrict__ S, const float * __restrict__ qkv, int oq, int ok, int ov,
        const float * __restrict__ gg, int gs, const float * __restrict__ gb, int bs, float * __restrict__ out, int H, int P, float scale,
        int D, int os) {
    constexpr int LPC = 32, RPL = SV / LPC, CPP = TB / LPC, NQ = TC * SV / TB, NK = TC * SR * SV / TB;
    static_assert(SV % LPC == 0 && TC * SV % TB == 0 && TC * SR * SV % TB == 0 && NV % CPP == 0, "gdp scan staging");
    __shared__ float lq[TC][SV], lk[TC][SR][SV], lv[TC][SR][CPP], lg[TC], lb[TC][SR];
    const int t = threadIdx.x, h = blockIdx.x, lc = t % LPC, cp = t / LPC, y = blockIdx.y * CPP + cp;   // y: this thread's column
    float m[RPL];
    {
        float * row = S + ((size_t) h * NV + y) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) m[r] = row[r * LPC + lc];
    }
    float rq[NQ], rk[NK], rv = 0.0f, rg = 0.0f, rb = 0.0f;
    auto fetch = [&](int c0) {
#pragma unroll
        for (int u = 0; u < NQ; ++u) {
            const int i = t + TB * u, tk = c0 + i / SV;
            rq[u] = tk < P ? qkv[(size_t) tk * D + oq + h * SV + i % SV] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < NK; ++u) {
            const int i = t + TB * u, tk = c0 + i / (SR * SV), rem = i % (SR * SV), st = rem / SV;
            rk[u] = tk < P ? qkv[(size_t) tk * D + ok + st * H * SV + h * SV + rem % SV] : 0.0f;
        }
        if (t < TC * SR * CPP) {
            const int tk = c0 + t / (SR * CPP), rem = t % (SR * CPP), st = rem / CPP, c = rem % CPP;
            rv = tk < P ? qkv[(size_t) tk * D + ov + st * H * NV + h * NV + blockIdx.y * CPP + c] : 0.0f;
        }
        if (t < TC) { const int tk = c0 + t; rg = tk < P ? gg[(size_t) tk * gs + h] : 0.0f; }
        if (t < TC * SR) { const int tk = c0 + t / SR, st = t % SR; rb = tk < P ? gb[(size_t) tk * bs + st * H + h] : 0.0f; }
    };
    fetch(0);
    for (int c0 = 0; c0 < P; c0 += TC) {
        __syncthreads();   // the previous chunk's LDS reads are done
#pragma unroll
        for (int u = 0; u < NQ; ++u) { const int i = t + TB * u; lq[i / SV][i % SV] = rq[u]; }
#pragma unroll
        for (int u = 0; u < NK; ++u) {
            const int i = t + TB * u, rem = i % (SR * SV);
            lk[i / (SR * SV)][rem / SV][rem % SV] = rk[u];
        }
        if (t < TC * SR * CPP) lv[t / (SR * CPP)][(t / CPP) % SR][t % CPP] = rv;
        if (t < TC) lg[t] = expf(rg);   // once a token, not in every lane's serial loop
        if (t < TC * SR) lb[t / SR][t % SR] = rb;
        __syncthreads();
        if (c0 + TC < P) fetch(c0 + TC);
        const int n = min(TC, P - c0);
        for (int tt = 0; tt < n; ++tt) {
            const float eg = lg[tt];
#pragma unroll
            for (int st = 0; st < SR; ++st) {
                const float dec = st == 0 ? eg : 1.0f;
                float kk[RPL], kv = 0.0f;
#pragma unroll
                for (int r = 0; r < RPL; ++r) { kk[r] = lk[tt][st][r * LPC + lc]; kv = fmaf(m[r], kk[r], kv); }
                kv = nm_warp_sum(kv);
                const float delta = (lv[tt][st][cp] - dec * kv) * lb[tt][st];
#pragma unroll
                for (int r = 0; r < RPL; ++r) m[r] = dec * m[r] + kk[r] * delta;
            }
            float acc = 0.0f;
#pragma unroll
            for (int r = 0; r < RPL; ++r) acc = fmaf(m[r], lq[tt][r * LPC + lc], acc);
            acc = nm_warp_sum(acc);
            if (lc == 0) out[(size_t) (c0 + tt) * os + h * NV + y] = acc * scale;
        }
    }
    if constexpr (WST) {   // false: the verify's chunk (G20) - commit(a) writes the accepted prefix's state instead
        float * row = S + ((size_t) h * NV + y) * SV;
#pragma unroll
        for (int r = 0; r < RPL; ++r) row[r * LPC + lc] = m[r];
    }
}

// alpha / beta rows dotted with the chunk's x rows (G3: k_nm_dot_rows read x once per row from global): a block a token,
// x through LDS once, a warp a row
__global__ void __launch_bounds__(256) k_nm_ab_p(const float * __restrict__ W0, const float * __restrict__ W1, const float * __restrict__ x,
                                                 float * __restrict__ o0, float * __restrict__ o1, int n0, int n1, int K, int64_t xs,
                                                 int64_t o0s, int64_t o1s) {
    extern __shared__ float lx[];
    const int t = threadIdx.x, w = t >> 5, lane = t & 31, tk = blockIdx.x;
    const float * xr = x + (size_t) tk * xs;
    for (int i = t; i < K; i += 256) lx[i] = xr[i];
    __syncthreads();
    const int nt = n0 + n1;
    for (int j = w; j < nt; j += 8) {
        const float * wr = j < n0 ? W0 + (size_t) j * K : W1 + (size_t) (j - n0) * K;
        float s = 0.0f;
        for (int i = lane; i < K; i += 32) s = fmaf(wr[i], lx[i], s);
        s = nm_warp_sum(s);
        if (lane == 0) { if (j < n0) o0[(size_t) tk * o0s + j] = s; else o1[(size_t) tk * o1s + j - n0] = s; }
    }
}

// y = out * silu(gate), then per head rms (eps) * norm, and its q8_1; block a head (VG threads)
__global__ void k_nm_gdn_norm(float * __restrict__ x, const float * __restrict__ gate, const float * __restrict__ wnorm, nm_q8_1 * __restrict__ yq,
                              int VG, float eps) {
    __shared__ float sh[4];
    const int h = blockIdx.x, t = threadIdx.x, tk = blockIdx.y;
    const int64_t hv = (int64_t) gridDim.x * VG;   // this token's row (the heads of one token)
    x += (size_t) tk * hv; gate += (size_t) tk * hv;
    if (yq) yq += (size_t) tk * (hv / 32);
    float * xr = x + (size_t) h * VG;
    const float gt = gate[(size_t) h * VG + t];
    const float y = xr[t] * (gt / (1.0f + expf(-gt)));
    float s = y * y;
    s = nm_sum(s, sh);
    const float v = y * rsqrtf(s / VG + eps) * wnorm[(size_t) h * VG + t];
    xr[t] = v;
    if (yq) nm_q8_store(v, (int64_t) h * VG + t, yq);
}

// dense causal attention over cache rows 0 .. p, one kv head; block a q head, 8 warps of 32 lanes: warp w takes the
// keys w, w + 8, ...; a lane holds 8 of the HD = 256 dims of q and of the v accumulator; the 8 warps' online softmax
// states are merged once at the end. In the same launch: the token's row (p) into the f16 cache (every block writes the
// same bytes, so a block needs only its own barrier before reading it) and the head's q8_1 of the output (a q8_1 block
// a warp, the math of k_quantize_q8_1 / nm_q8_store)
__global__ void __launch_bounds__(256) k_nm_attn(const float * __restrict__ q, const float * __restrict__ kd, const float * __restrict__ vd,
        __half * __restrict__ kc, __half * __restrict__ vc, float * __restrict__ out, nm_q8_1 * __restrict__ outq, int HD, float scale) {
    __shared__ float sm[8], sl[8], sa[8][256], so[256];
    __shared__ int sh_step[1];
    const int p = nm_step_1(g_nm_step.pos, sh_step);
    const int h = blockIdx.x, t = threadIdx.x, w = t >> 5, lane = t & 31;
    for (int d = t; d < HD; d += 256) {
        kc[(size_t) p * HD + d] = __float2half(kd[d]);
        vc[(size_t) p * HD + d] = __float2half(vd[d]);
    }
    __syncthreads();
    float qv[8], acc[8];
    for (int j = 0; j < 8; ++j) { qv[j] = q[(size_t) h * HD + lane * 8 + j]; acc[j] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    for (int pk = w; pk <= p; pk += 8) {
        union { uint4 u; __half2 h2[4]; } kk, vv;
        kk.u = *(const uint4 *) (kc + (size_t) pk * HD + lane * 8);
        float sp = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float2 f = __half22float2(kk.h2[j]); sp += qv[2 * j] * f.x + qv[2 * j + 1] * f.y; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor(sp, o, 32);
        const float sc = sp * scale;
        const float mn = fmaxf(m, sc);
        const float corr = expf(m - mn), ex = expf(sc - mn);
        vv.u = *(const uint4 *) (vc + (size_t) pk * HD + lane * 8);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(vv.h2[j]);
            acc[2 * j] = acc[2 * j] * corr + ex * f.x;
            acc[2 * j + 1] = acc[2 * j + 1] * corr + ex * f.y;
        }
        l = l * corr + ex;
        m = mn;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) sa[w][lane * 8 + j] = acc[j];
    if (lane == 0) { sm[w] = m; sl[w] = l; }
    __syncthreads();
    if (t < 32) {
        float M = -INFINITY;
        for (int u = 0; u < 8; ++u) M = fmaxf(M, sm[u]);
        float L = 0.0f, a[8];
        for (int j = 0; j < 8; ++j) a[j] = 0.0f;
        for (int u = 0; u < 8; ++u) {
            const float e = sm[u] == -INFINITY ? 0.0f : expf(sm[u] - M);
            L += sl[u] * e;
            for (int j = 0; j < 8; ++j) a[j] += sa[u][lane * 8 + j] * e;
        }
        for (int j = 0; j < 8; ++j) {
            const float v = a[j] / L;
            so[lane * 8 + j] = v;
            out[(size_t) h * HD + lane * 8 + j] = v;
        }
        __syncwarp();
        for (int c = 0; c < 8; ++c) {   // the head's 8 q8_1 blocks, a lane a value
            const int i = c * 32 + t;
            nm_q8_store(so[i], (int64_t) h * HD + i, outq);
        }
    }
}

// N1: the nt columns' KV rows (a block a column), all stored before any column's attention reads them
__global__ void k_nm_kv_store_m(const float * __restrict__ kd, const float * __restrict__ vd, __half * __restrict__ kc,
                                __half * __restrict__ vc, int HD, int ks, int vs) {
    __shared__ int sh[1];
    const int c = blockIdx.x, p = nm_step_1(g_nm_step.pos, sh) + c;
    const float * k = kd + (size_t) c * ks, * v = vd + (size_t) c * vs;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        kc[(size_t) p * HD + d] = __float2half(k[d]);
        vc[(size_t) p * HD + d] = __float2half(v[d]);
    }
}

// N1: k_nm_attn for nt columns at once: blockIdx.y the column (position the step's + c; q / out / q8 rows c strides
// apart), the cache rows already stored (k_nm_kv_store_m for the dense rows, k_nm_kv_store1 / _m for the selection's)
__global__ void __launch_bounds__(256) k_nm_attn_nt(const float * __restrict__ q, const __half * __restrict__ kc,
        const __half * __restrict__ vc, float * __restrict__ out, nm_q8_1 * __restrict__ outq, int HD, float scale,
        int64_t qs, int64_t os, int64_t oqs) {
    __shared__ float sm[8], sl[8], sa[8][256], so[256];
    __shared__ int sh_step[1];
    const int c = blockIdx.y;
    const int p = nm_step_1(g_nm_step.pos, sh_step) + c;
    const int h = blockIdx.x, t = threadIdx.x, w = t >> 5, lane = t & 31;
    const float * qp = q + (size_t) c * qs;
    float * op = out + (size_t) c * os;
    nm_q8_1 * oq = outq + (size_t) c * oqs;
    float qv[8], acc[8];
    for (int j = 0; j < 8; ++j) { qv[j] = qp[(size_t) h * HD + lane * 8 + j]; acc[j] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    for (int pk = w; pk <= p; pk += 8) {
        union { uint4 u; __half2 h2[4]; } kk, vv;
        kk.u = *(const uint4 *) (kc + (size_t) pk * HD + lane * 8);
        float sp = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float2 f = __half22float2(kk.h2[j]); sp += qv[2 * j] * f.x + qv[2 * j + 1] * f.y; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor(sp, o, 32);
        const float sc = sp * scale;
        const float mn = fmaxf(m, sc);
        const float corr = expf(m - mn), ex = expf(sc - mn);
        vv.u = *(const uint4 *) (vc + (size_t) pk * HD + lane * 8);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(vv.h2[j]);
            acc[2 * j] = acc[2 * j] * corr + ex * f.x;
            acc[2 * j + 1] = acc[2 * j + 1] * corr + ex * f.y;
        }
        l = l * corr + ex;
        m = mn;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) sa[w][lane * 8 + j] = acc[j];
    if (lane == 0) { sm[w] = m; sl[w] = l; }
    __syncthreads();
    if (t < 32) {
        float M = -INFINITY;
        for (int u = 0; u < 8; ++u) M = fmaxf(M, sm[u]);
        float L = 0.0f, a[8];
        for (int j = 0; j < 8; ++j) a[j] = 0.0f;
        for (int u = 0; u < 8; ++u) {
            const float e = sm[u] == -INFINITY ? 0.0f : expf(sm[u] - M);
            L += sl[u] * e;
            for (int j = 0; j < 8; ++j) a[j] += sa[u][lane * 8 + j] * e;
        }
        for (int j = 0; j < 8; ++j) {
            const float v = a[j] / L;
            so[lane * 8 + j] = v;
            op[(size_t) h * HD + lane * 8 + j] = v;
        }
        __syncwarp();
        for (int cc = 0; cc < 8; ++cc) {   // the head's 8 q8_1 blocks, a lane a value
            const int i = cc * 32 + t;
            nm_q8_store(so[i], (int64_t) h * HD + i, oq);
        }
    }
}

// N4c: k_nm_attn_nt with a group of up to CG columns a block: a key row and a value row are read once for the whole
// group, so the verify's nt columns pay one column's KV traffic. A column's arithmetic is the single-column kernel's
// (its keys w, w + 8, ... in that order), so the rows stay bit-identical.
template <int CG>
__global__ void __launch_bounds__(256) k_nm_attn_ntc(const float * __restrict__ q, const __half * __restrict__ kc,
        const __half * __restrict__ vc, float * __restrict__ out, nm_q8_1 * __restrict__ outq, int HD, float scale,
        int64_t qs, int64_t os, int64_t oqs, int ncol) {
    __shared__ float sm[8], sl[8], sa[8][256], so[256];
    __shared__ int sh_step[1];
    const int g = blockIdx.y, h = blockIdx.x, t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int p0 = nm_step_1(g_nm_step.pos, sh_step);
    const int c0 = g * CG, nc = ncol - c0 < CG ? ncol - c0 : CG;
    float qv[CG][8], acc[CG][8], m[CG], l[CG];
    for (int j = 0; j < CG; ++j) {
        m[j] = -INFINITY; l[j] = 0.0f;
        for (int i = 0; i < 8; ++i) { qv[j][i] = 0.0f; acc[j][i] = 0.0f; }
        if (j < nc) {
            const float * qp = q + (size_t) (c0 + j) * qs;
            for (int i = 0; i < 8; ++i) qv[j][i] = qp[(size_t) h * HD + lane * 8 + i];
        }
    }
    const int pmax = p0 + c0 + nc - 1;
    for (int pk = w; pk <= pmax; pk += 8) {
        union { uint4 u; __half2 h2[4]; } kk, vv;
        kk.u = *(const uint4 *) (kc + (size_t) pk * HD + lane * 8);
        vv.u = *(const uint4 *) (vc + (size_t) pk * HD + lane * 8);
        float2 kf[4], vf[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { kf[i] = __half22float2(kk.h2[i]); vf[i] = __half22float2(vv.h2[i]); }
        for (int j = 0; j < nc; ++j) {
            if (pk > p0 + c0 + j) continue;   // causal
            float sp = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sp += qv[j][2 * i] * kf[i].x + qv[j][2 * i + 1] * kf[i].y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor(sp, o, 32);
            const float sc = sp * scale;
            const float mn = fmaxf(m[j], sc);
            const float corr = expf(m[j] - mn), ex = expf(sc - mn);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[j][2 * i] = acc[j][2 * i] * corr + ex * vf[i].x;
                acc[j][2 * i + 1] = acc[j][2 * i + 1] * corr + ex * vf[i].y;
            }
            l[j] = l[j] * corr + ex;
            m[j] = mn;
        }
    }
    for (int j = 0; j < nc; ++j) {   // the 8 warps' states merge, a column at a time
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) sa[w][lane * 8 + i] = acc[j][i];
        if (lane == 0) { sm[w] = m[j]; sl[w] = l[j]; }
        __syncthreads();
        if (t < 32) {
            float M = -INFINITY;
            for (int u = 0; u < 8; ++u) M = fmaxf(M, sm[u]);
            float L = 0.0f, a[8];
            for (int i = 0; i < 8; ++i) a[i] = 0.0f;
            for (int u = 0; u < 8; ++u) {
                const float e = sm[u] == -INFINITY ? 0.0f : expf(sm[u] - M);
                L += sl[u] * e;
                for (int i = 0; i < 8; ++i) a[i] += sa[u][lane * 8 + i] * e;
            }
            float * op = out + (size_t) (c0 + j) * os;
            nm_q8_1 * oq = outq + (size_t) (c0 + j) * oqs;
            for (int i = 0; i < 8; ++i) {
                const float v = a[i] / L;
                so[lane * 8 + i] = v;
                op[(size_t) h * HD + lane * 8 + i] = v;
            }
            __syncwarp();
            for (int cc = 0; cc < 8; ++cc) {
                const int i = cc * 32 + t;
                nm_q8_store(so[i], (int64_t) h * HD + i, oq);
            }
        }
    }
}

// ---------------------------------------------------------------- lightning indexer (context past idx_topk)
// llama.cpp's NemoChonk indexer (src/models/nemochonk.cpp build_indexer_mask, ggml_lightning_indexer): per attention
// layer k_i = LayerNorm(W_k x_i) is cached a token a row (f16); a query at position p attends to the top idx_topk of
// its p + 1 keys by score = sum_h w[h] * relu(q_h . k_i), q = W_q_b LayerNorm(x), w = W_proj x (upstream scales w by
// 1/sqrt(idx_dim * idx_heads): a positive constant, the ranking is the same). While p + 1 <= idx_topk the selection
// is every key and the dense kernels run, unchanged.
static constexpr int NM_ID = 128, NM_IH = 4, NM_SEL_NS = 4;   // NM_SEL_NS: the decode selected attention's key splits

// the indexer key's LayerNorm (a row of NM_ID) and its f16 store into the cache: 32 lanes, 4 dims a lane
static __device__ __forceinline__ void nm_idx_kln_body(const float * __restrict__ x, const float * __restrict__ w,
                                                      const float * __restrict__ b, __half * __restrict__ dst, float eps, int lane) {
    float v[4], s = 0.0f, s2 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + j * 32;
        v[j] = x[d];
        s += v[j]; s2 += v[j] * v[j];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { s += __shfl_xor(s, o, 32); s2 += __shfl_xor(s2, o, 32); }
    const float mean = s * (1.0f / NM_ID), var = fmaxf(s2 * (1.0f / NM_ID) - mean * mean, 0.0f), rstd = rsqrtf(var + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + j * 32;
        dst[d] = __float2half((v[j] - mean) * rstd * w[d] + b[d]);
    }
}
// a chunk's rows: grid P, 32 threads
// STEP: the chunk's first position off g_nm_step (a recorded graph, G21)
template <bool STEP>
__global__ void __launch_bounds__(32) k_nm_idx_kln(const float * __restrict__ kraw, const float * __restrict__ w,
                                                  const float * __restrict__ b, __half * __restrict__ kc, int pos0, float eps) {
    int p0 = pos0;
    if (STEP) { __shared__ int sh[1]; p0 = nm_step_1(g_nm_step.pos, sh); }
    nm_idx_kln_body(kraw + (size_t) blockIdx.x * NM_ID, w, b, kc + (size_t) (p0 + blockIdx.x) * NM_ID, eps, threadIdx.x);
}
// a decode token: its row is the step's position (a recorded graph reads it on the card)
__global__ void __launch_bounds__(32) k_nm_idx_kln1(const float * __restrict__ kraw, const float * __restrict__ w,
                                                   const float * __restrict__ b, __half * __restrict__ kc, float eps) {
    __shared__ int sh[1];
    const int p = nm_step_1(g_nm_step.pos, sh);
    nm_idx_kln_body(kraw, w, b, kc + (size_t) p * NM_ID, eps, threadIdx.x);
}

// the indexer query's LayerNorm over the other norm's width (embd, a multiple of 1024): grid rows, 256 threads
__global__ void __launch_bounds__(256) k_nm_idx_qln(const float * __restrict__ x, int64_t xs, const float * __restrict__ w,
                                                   const float * __restrict__ b, float * __restrict__ out, int64_t os, int n, float eps) {
    __shared__ float sh[4];
    const int r = blockIdx.x, t = threadIdx.x;
    const float * xr = x + (size_t) r * xs;
    float * o = out + (size_t) r * os;
    float s = 0.0f, s2 = 0.0f;
    for (int i = t; i < n; i += 256) { const float v = xr[i]; s += v; s2 += v * v; }
    s = nm_sum(s, sh);
    s2 = nm_sum(s2, sh);
    const float mean = s / n, var = fmaxf(s2 / n - mean * mean, 0.0f), rstd = rsqrtf(var + eps);
    for (int i = t; i < n; i += 256) o[i] = (xr[i] - mean) * rstd * w[i] + b[i];
}

// scores of one query against its p + 1 keys: a thread a key (16-byte loads), the NM_IH heads accumulated in
// registers, q in LDS. nk = 0: the step's position + 1 (a recorded graph); grid ceil((n_ctx + 1) / 256)
template <bool STEP>
__global__ void __launch_bounds__(256) k_nm_idx_score1(const float * __restrict__ qv, const float * __restrict__ wv,
        const __half * __restrict__ kc, float * __restrict__ sc, int nk) {
    __shared__ float lq[NM_IH * NM_ID];
    for (int i = threadIdx.x; i < NM_IH * NM_ID; i += 256) lq[i] = qv[i];
    int n;
    if (STEP) {
        __shared__ int sh[1];
        n = nm_step_1(g_nm_step.pos, sh) + 1;
    } else {
        n = nk;
    }
    __syncthreads();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const __half * kr = kc + (size_t) i * NM_ID;
    float acc[NM_IH];
#pragma unroll
    for (int h = 0; h < NM_IH; ++h) acc[h] = 0.0f;
#pragma unroll
    for (int d = 0; d < NM_ID; d += 8) {
        const uint4 kv = *(const uint4 *) (kr + d);
        const __half2 * h2 = (const __half2 *) &kv;
        float kf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float2 f = __half22float2(h2[j]); kf[2 * j] = f.x; kf[2 * j + 1] = f.y; }
#pragma unroll
        for (int h = 0; h < NM_IH; ++h) {
            const float4 qa = *(const float4 *) (lq + h * NM_ID + d), qb = *(const float4 *) (lq + h * NM_ID + d + 4);
            acc[h] = fmaf(qa.x, kf[0], acc[h]); acc[h] = fmaf(qa.y, kf[1], acc[h]);
            acc[h] = fmaf(qa.z, kf[2], acc[h]); acc[h] = fmaf(qa.w, kf[3], acc[h]);
            acc[h] = fmaf(qb.x, kf[4], acc[h]); acc[h] = fmaf(qb.y, kf[5], acc[h]);
            acc[h] = fmaf(qb.z, kf[6], acc[h]); acc[h] = fmaf(qb.w, kf[7], acc[h]);
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < NM_IH; ++h) s += wv[h] * fmaxf(acc[h], 0.0f);
    sc[i] = s;
}

// N1: k_nm_idx_score1 for nt columns: blockIdx.y the column c (its query / weights rows c strides apart, sc row c at
// ldsc, its keys 0 .. pos + c); grid (ceil((n_ctx + 1) / 256), nt)
__global__ void __launch_bounds__(256) k_nm_idx_score1_m(const float * __restrict__ qv, const float * __restrict__ wv,
        const __half * __restrict__ kc, float * __restrict__ sc, int ldsc, int qs, int ws) {
    __shared__ float lq[NM_IH * NM_ID];
    __shared__ int sh[1];
    const int c = blockIdx.y;
    const float * qc = qv + (size_t) c * qs, * wc = wv + (size_t) c * ws;
    for (int i = threadIdx.x; i < NM_IH * NM_ID; i += 256) lq[i] = qc[i];
    const int n = nm_step_1(g_nm_step.pos, sh) + c + 1;
    __syncthreads();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const __half * kr = kc + (size_t) i * NM_ID;
    float acc[NM_IH];
#pragma unroll
    for (int h = 0; h < NM_IH; ++h) acc[h] = 0.0f;
#pragma unroll
    for (int d = 0; d < NM_ID; d += 8) {
        const uint4 kv = *(const uint4 *) (kr + d);
        const __half2 * h2 = (const __half2 *) &kv;
        float kf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float2 f = __half22float2(h2[j]); kf[2 * j] = f.x; kf[2 * j + 1] = f.y; }
#pragma unroll
        for (int h = 0; h < NM_IH; ++h) {
            const float4 qa = *(const float4 *) (lq + h * NM_ID + d), qb = *(const float4 *) (lq + h * NM_ID + d + 4);
            acc[h] = fmaf(qa.x, kf[0], acc[h]); acc[h] = fmaf(qa.y, kf[1], acc[h]);
            acc[h] = fmaf(qa.z, kf[2], acc[h]); acc[h] = fmaf(qa.w, kf[3], acc[h]);
            acc[h] = fmaf(qb.x, kf[4], acc[h]); acc[h] = fmaf(qb.y, kf[5], acc[h]);
            acc[h] = fmaf(qb.z, kf[6], acc[h]); acc[h] = fmaf(qb.w, kf[7], acc[h]);
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < NM_IH; ++h) s += wc[h] * fmaxf(acc[h], 0.0f);
    sc[(size_t) c * ldsc + i] = s;
}

// scores of nq queries (positions qbase .. qbase + nq - 1) against keys 0 .. nk - 1: sc[q][i] (ldsc a row) is
// sum_h w[q][h] relu(qv[q][h] . k_i) for i <= qbase + q, -INFINITY past it. Grid (ceil(nk / 64), ceil(nq / 32)),
// 256 threads: a thread 2 queries x 4 keys, NM_ID dims in 4 stages through LDS (q 16 KB, k 4 KB).
__global__ void __launch_bounds__(256) k_nm_idx_score(const float * __restrict__ qv, const float * __restrict__ wv,
        const __half * __restrict__ kc, float * __restrict__ sc, int64_t ldsc, int nq, int nk, int qbase) {
    __shared__ float qs[32][NM_IH][32];
    __shared__ __half ks[64][32];
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const int i0 = blockIdx.x * 64, q0 = blockIdx.y * 32;
    float acc[2][4][NM_IH];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int h = 0; h < NM_IH; ++h) acc[a][j][h] = 0.0f;
    for (int d0 = 0; d0 < NM_ID; d0 += 32) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {   // the q tile: 1024 float4 slots, 4 a thread
            const int f = (r * 256 + threadIdx.x) * 4;
            const int d = f & 31, qh = f >> 5, q = qh / NM_IH, h = qh % NM_IH;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (q0 + q < nq) v = *(const float4 *) (qv + (size_t) (q0 + q) * (NM_IH * NM_ID) + h * NM_ID + d0 + d);
            *(float4 *) &qs[q][h][d] = v;
        }
        {   // the key tile: 64 keys x 32 halves, a thread a uint4
            const int key = threadIdx.x >> 2, d8 = (threadIdx.x & 3) * 8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (i0 + key < nk) v = *(const uint4 *) (kc + (size_t) (i0 + key) * NM_ID + d0 + d8);
            *(uint4 *) &ks[key][d8] = v;
        }
        __syncthreads();
#pragma unroll 4
        for (int dp = 0; dp < 32; dp += 2) {
            float2 kk[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) kk[j] = __half22float2(*(const __half2 *) &ks[tx * 4 + j][dp]);
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int h = 0; h < NM_IH; ++h) {
                    const float2 qq = *(const float2 *) &qs[ty * 2 + a][h][dp];
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[a][j][h] = fmaf(qq.x, kk[j].x, fmaf(qq.y, kk[j].y, acc[a][j][h]));
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int q = q0 + ty * 2 + a;
        if (q >= nq) continue;
        const int pos = qbase + q;
        float wh[NM_IH];
#pragma unroll
        for (int h = 0; h < NM_IH; ++h) wh[h] = wv[(size_t) q * NM_IH + h];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int key = i0 + tx * 4 + j;
            if (key >= nk) continue;
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < NM_IH; ++h) s += wh[h] * fmaxf(acc[a][j][h], 0.0f);
            sc[(size_t) q * ldsc + key] = key <= pos ? s : -INFINITY;
        }
    }
}

// order-preserving map of a float to uint32 (-INFINITY smallest); the radix select's keys
static __device__ __forceinline__ uint32_t nm_idx_key(float x) {
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// exclusive prefix count of f over the block (1024 threads, 16 waves of 64); *tot: the block's count
static __device__ __forceinline__ int nm_idx_scan(bool f, int * wsum, int * tot) {
    const int t = threadIdx.x, lane = t & 63, w = t >> 6;
    const unsigned long long b = __ballot(f);
    const int below = __popcll(b & ((1ull << lane) - 1ull));
    __syncthreads();
    if (lane == 0) wsum[w] = __popcll(b);
    __syncthreads();
    int off = 0, all = 0;
    for (int i = 0; i < 16; ++i) { const int v = wsum[i]; off += i < w ? v : 0; all += v; }
    *tot = all;
    return off + below;
}

// the top ITK of a score row (1024 threads): a 3-pass radix select on nm_idx_key, then the picks in key order: every
// score above it and the highest-id ties. out[0 .. ITK-1]: the key ids ascending; out[ITK]: the count
static __device__ __forceinline__ void nm_idx_topk_body(const float * __restrict__ row, int * __restrict__ out, int ITK, int nv,
                                                       int * hist, int * wsum, int & sh_d, int & sh_above) {
    const int t = threadIdx.x, lane = t & 63, w = t >> 6;
    if (nv <= ITK) {
        for (int j = t; j < nv; j += 1024) out[j] = j;
        if (t == 0) out[ITK] = nv;
        return;
    }
    uint32_t prefix = 0, mask = 0;
    int need = ITK, neq = 0;
    for (int ps = 0; ps < 3; ++ps) {
        const int sh = ps == 0 ? 21 : ps == 1 ? 10 : 0, nb = ps == 2 ? 1024 : 2048, per = nb / 1024;
        for (int i = t; i < 2048; i += 1024) hist[i] = 0;
        __syncthreads();
        for (int j = t; j < nv; j += 1024) {
            const uint32_t u = nm_idx_key(row[j]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> sh) & (nb - 1)], 1);
        }
        __syncthreads();
        int L = 0;
        for (int i = 0; i < per; ++i) L += hist[nb - per * (t + 1) + i];
        int x = L;
#pragma unroll
        for (int o = 1; o < 64; o <<= 1) { const int y = __shfl_up(x, o, 64); if (lane >= o) x += y; }
        if (lane == 63) wsum[w] = x;
        __syncthreads();
        int off = 0;
        for (int i = 0; i < w; ++i) off += wsum[i];
        const int pin = x + off, pex = pin - L;
        if (pex < need && need <= pin) {
            int c = pex;
            for (int b = nb - per * t - 1; b >= nb - per * (t + 1); --b) {
                if (c + hist[b] >= need) { sh_d = b; sh_above = c; break; }
                c += hist[b];
            }
        }
        __syncthreads();
        const int d = sh_d;
        need -= sh_above;
        neq = hist[d];
        prefix |= (uint32_t) d << sh;
        mask |= (uint32_t) (nb - 1) << sh;
        __syncthreads();
    }
    int base = 0, ebase = 0;
    for (int j0 = 0; j0 < nv; j0 += 1024) {
        const int j = j0 + t;
        bool gt = false, eq = false;
        if (j < nv) { const uint32_t u = nm_idx_key(row[j]); gt = u > prefix; eq = u == prefix; }
        int teq, ttk;
        const int xe = nm_idx_scan(eq, wsum, &teq);
        const bool take = gt || (eq && ebase + xe >= neq - need);
        const int xt = nm_idx_scan(take, wsum, &ttk);
        if (take) out[base + xt] = j;
        base += ttk; ebase += teq;
    }
    if (t == 0) out[ITK] = ITK;
}

// the ITK largest scores of a query (blockIdx.x = query, 1024 threads). nk = 0: the step's position + 1, qbase = the
// position (a recorded graph)
template <bool STEP>
__global__ void __launch_bounds__(1024) k_nm_idx_topk(const float * __restrict__ sc, int64_t ldsc, int * __restrict__ sel,
                                                      int ldsel, int ITK, int nq, int nk, int qbase) {
    __shared__ int hist[2048], wsum[16], sh_d, sh_above;
    const int q = blockIdx.x;
    int nv, pos;
    if (STEP) {
        __shared__ int sh[1];
        pos = nm_step_1(g_nm_step.pos, sh);
        nv = pos + 1;
    } else {
        pos = qbase + q;
        nv = min(pos + 1, nk);
    }
    nm_idx_topk_body(sc + (size_t) q * ldsc, sel + (size_t) q * ldsel, ITK, nv, hist, wsum, sh_d, sh_above);
}

// N1: k_nm_idx_topk<true> for nt columns: blockIdx.x the column c (its keys 0 .. pos + c)
__global__ void __launch_bounds__(1024) k_nm_idx_topk_m(const float * __restrict__ sc, int64_t ldsc, int * __restrict__ sel, int ldsel,
                                                       int ITK) {
    __shared__ int hist[2048], wsum[16], sh_d, sh_above, sh[1];
    const int q = blockIdx.x;
    const int nv = nm_step_1(g_nm_step.pos, sh) + q + 1;
    nm_idx_topk_body(sc + (size_t) q * ldsc, sel + (size_t) q * ldsel, ITK, nv, hist, wsum, sh_d, sh_above);
}

// a decode token's k / v into the cache (the selected attention reads them from there)
__global__ void k_nm_kv_store1(const float * __restrict__ kd, const float * __restrict__ vd, __half * __restrict__ kc,
                               __half * __restrict__ vc, int HD) {
    __shared__ int sh[1];
    const int p = nm_step_1(g_nm_step.pos, sh);
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        kc[(size_t) p * HD + d] = __float2half(kd[d]);
        vc[(size_t) p * HD + d] = __float2half(vd[d]);
    }
}

// attention over a query's selected keys (sel[0 .. nsel-1], ascending): grid (HQR_ / 8, nq), 256 threads = 8 groups of
// 32 lanes, a group a head; a lane 8 of the HD = 256 dims. Online softmax as k_nm_attn's groups, one key list a query;
// the head's q8_1 written in the same launch. (Each group covers all the keys: no cross-group merge.) The selected rows
// are scattered, so the keys are taken 4 at a time: their ids and both rows load before any dot, and the online softmax
// needs one exp a key (the largest score's rescale is skipped while the score does not grow).
__global__ void __launch_bounds__(256) k_nm_attn_sel(const float * __restrict__ q, const __half * __restrict__ kc,
        const __half * __restrict__ vc, const int * __restrict__ sel, int64_t ldsel, int nsel, float * __restrict__ out,
        nm_q8_1 * __restrict__ outq, int HD, float scale, int64_t qs, int64_t os, int64_t oqs) {
    __shared__ float so[8][256];
    const int g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.x * 8 + g, qrow = blockIdx.y;
    const float * qp = q + (size_t) qrow * qs + (size_t) h * HD;
    float qv[8], acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { qv[j] = qp[lane * 8 + j]; acc[j] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    const int * sl = sel + (size_t) qrow * ldsel;
    const int loff = lane * 8;
    for (int c0 = 0; c0 < nsel; c0 += 4) {
        const int n = min(4, nsel - c0);
        uint4 kk[4], vv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (j < n) {
                const size_t ro = (size_t) sl[c0 + j] * HD + loff;
                kk[j] = *(const uint4 *) (kc + ro);
                vv[j] = *(const uint4 *) (vc + ro);
            }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j >= n) break;
            const __half2 * kh = (const __half2 *) &kk[j], * vh = (const __half2 *) &vv[j];
            float sp = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) { const float2 f = __half22float2(kh[i]); sp += qv[2 * i] * f.x + qv[2 * i + 1] * f.y; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor(sp, o, 32);
            const float sc = sp * scale;
            if (sc > m) {
                const float corr = expf(m - sc);
                l = l * corr + 1.0f;
                m = sc;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __half22float2(vh[i]);
                    acc[2 * i] = acc[2 * i] * corr + f.x;
                    acc[2 * i + 1] = acc[2 * i + 1] * corr + f.y;
                }
            } else {
                const float ex = expf(sc - m);
                l += ex;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __half22float2(vh[i]);
                    acc[2 * i] += ex * f.x;
                    acc[2 * i + 1] += ex * f.y;
                }
            }
        }
    }
    float * o = out + (size_t) qrow * os + (size_t) h * HD;
#pragma unroll
    for (int j = 0; j < 8; ++j) { const float v = acc[j] / l; so[g][lane * 8 + j] = v; o[lane * 8 + j] = v; }
    if (outq) {
        nm_q8_1 * oq = outq + (size_t) qrow * oqs;
        __syncwarp();
#pragma unroll
        for (int c = 0; c < 8; ++c) {   // the head's 8 q8_1 blocks, a lane a value (the group's 32 lanes)
            const int i = c * 32 + lane;
            nm_q8_store(so[g][i], (int64_t) h * HD + i, oq);
        }
    }
}

// A decode token's selected attention: one query, so the prefill kernel's grid (2 blocks at 16 heads) left the cards
// idle and the picks went through one warp a head, one key at a time. Block (head, s) takes the slice s of the picks
// and its 8 warps take every 8th key of that slice; the 8 warps' online softmax states merge in LDS into the block's
// partial (m, l, acc) at part[(h * NS + s) * (HD + 2)] (a lane 8 of the HD = 256 dims of q and the v accumulator).
__global__ void __launch_bounds__(256) k_nm_attn_sel_ds(const float * __restrict__ q, const __half * __restrict__ kc,
        const __half * __restrict__ vc, const int * __restrict__ sel, int nsel, int NS, float * __restrict__ part, int HD,
        float scale, int64_t qs, int64_t lds, int64_t ps) {
    __shared__ float sm[8], sl[8], sa[8][256];
    const int col = blockIdx.z;
    const int h = blockIdx.x, s = blockIdx.y, t = threadIdx.x, w = t >> 5, lane = t & 31;
    const float * qc = q + (size_t) col * qs;
    const int * selc = sel + (size_t) col * lds;
    float * partc = part + (size_t) col * ps;
    float qv[8], acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { qv[j] = qc[(size_t) h * HD + lane * 8 + j]; acc[j] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    const int per = (nsel + NS - 1) / NS, c0 = s * per, c1 = min(nsel, c0 + per);
    for (int c = c0 + w; c < c1; c += 8) {
        const size_t ro = (size_t) selc[c] * HD + lane * 8;
        union { uint4 u; __half2 h2[4]; } kk, vv;
        kk.u = *(const uint4 *) (kc + ro);
        vv.u = *(const uint4 *) (vc + ro);
        float sp = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float2 f = __half22float2(kk.h2[j]); sp += qv[2 * j] * f.x + qv[2 * j + 1] * f.y; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor(sp, o, 32);
        const float sc = sp * scale;
        if (sc > m) {
            const float corr = expf(m - sc);
            l = l * corr + 1.0f;
            m = sc;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(vv.h2[j]);
                acc[2 * j] = acc[2 * j] * corr + f.x;
                acc[2 * j + 1] = acc[2 * j + 1] * corr + f.y;
            }
        } else {
            const float ex = expf(sc - m);
            l += ex;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(vv.h2[j]);
                acc[2 * j] += ex * f.x;
                acc[2 * j + 1] += ex * f.y;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) sa[w][lane * 8 + j] = acc[j];
    if (lane == 0) { sm[w] = m; sl[w] = l; }
    __syncthreads();
    float M = -INFINITY;
    for (int u = 0; u < 8; ++u) M = fmaxf(M, sm[u]);
    float A = 0.0f, L = 0.0f;
    for (int u = 0; u < 8; ++u) {
        if (sm[u] == -INFINITY) continue;
        const float e = expf(sm[u] - M);
        L += sl[u] * e;
        A += sa[u][t] * e;
    }
    float * p = partc + (size_t) (h * NS + s) * (HD + 2);
    p[t + 2] = A;
    if (t == 0) { p[0] = M; p[1] = L; }
}

// merges a head's NS partials into its output and its q8_1: out = sum_s acc_s e^{m_s - M} / sum_s l_s e^{m_s - M}
// N1: grid (HQR_, nt): blockIdx.y the column (part / out / outq rows c strides apart)
__global__ void __launch_bounds__(256) k_nm_attn_sel_dm(const float * __restrict__ part, int NS, float * __restrict__ out,
        nm_q8_1 * __restrict__ outq, int HD, int64_t os, int64_t ps, int64_t oqs) {
    __shared__ float so[256];
    const int col = blockIdx.y;
    const int h = blockIdx.x, t = threadIdx.x;
    const float * p = part + (size_t) col * ps + (size_t) h * NS * (HD + 2);
    float * oc = out + (size_t) col * os;
    nm_q8_1 * oq = outq + (size_t) col * oqs;
    float M = -INFINITY;
    for (int s = 0; s < NS; ++s) M = fmaxf(M, p[(size_t) s * (HD + 2)]);
    float A = 0.0f, L = 0.0f;
    for (int s = 0; s < NS; ++s) {
        const float ms = p[(size_t) s * (HD + 2)];
        if (ms == -INFINITY) continue;
        const float e = expf(ms - M);
        L += p[(size_t) s * (HD + 2) + 1] * e;
        A += p[(size_t) s * (HD + 2) + 2 + t] * e;
    }
    const float v = A / L;
    so[t] = v;
    oc[(size_t) h * HD + t] = v;
    __syncthreads();
    if (t < 32) {
#pragma unroll
        for (int c = 0; c < 8; ++c) { const int i = c * 32 + t; nm_q8_store(so[i], (int64_t) h * HD + i, oq); }
    }
}

// the chunk's streams: streams[t][s][i] = e[t][i] (k_nm_init with blockIdx.y the token)
__global__ void k_nm_init_n(const float * __restrict__ e, float * __restrict__ st, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, tk = blockIdx.y;
    if (i >= n) return;
    const float v = e[(size_t) tk * n + i];
    float * s = st + (size_t) tk * 3 * n;
    s[i] = v; s[n + i] = v; s[2 * n + i] = v;
}

// MoE routing (build_moe_ffn, sigmoid gating): probs = sigmoid(logits); selection = probs + bias (bias_on_logits: logits +
// bias); the top n_used by selection; weights = probs[id] / sum x scale. One warp, 16 experts a lane (n_expert <= 512,
// n_used <= 32); the selections are the reference's order and tie rule (the lowest index wins)
static __device__ __forceinline__ void nm_route_body(const float * __restrict__ logits, const float * __restrict__ bias,
        int * __restrict__ ids, float * __restrict__ w, int n_expert, int n_used, float scale, int bias_on_logits,
        const float * __restrict__ x, nm_q8_1 * __restrict__ q8, int n) {
    __shared__ int sids[32];
    __shared__ float sw[32];
    const int lane = threadIdx.x;
    float pv[16], sv[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = lane * 16 + j;
        if (e < n_expert) {
            const float lg = logits[e];
            const float p = 1.0f / (1.0f + expf(-lg));
            pv[j] = p;
            sv[j] = bias_on_logits ? lg + bias[e] : p + bias[e];
        } else {
            pv[j] = 0.0f; sv[j] = -INFINITY;
        }
    }
    for (int k = 0; k < n_used; ++k) {
        float bv = -INFINITY, bp = 0.0f;
        int bi = -1, lbj = -1;
        if (lane * 16 < n_expert) { bv = sv[0]; bi = lane * 16; lbj = 0; bp = pv[0]; }
#pragma unroll
        for (int j = 1; j < 16; ++j)
            if (lane * 16 + j < n_expert && sv[j] > bv) { bv = sv[j]; bi = lane * 16 + j; lbj = j; bp = pv[j]; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 32), op = __shfl_xor(bp, o, 32);
            const int oi = __shfl_xor(bi, o, 32);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; bp = op; }
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) if (lane * 16 + j == bi) sv[j] = -INFINITY;
        if (lane == 0) { sids[k] = bi; sw[k] = bp; }
    }
    if (lane == 0) {
        float sum = 0.0f;
        for (int k = 0; k < n_used; ++k) { ids[k] = sids[k]; w[k] = sw[k]; sum += sw[k]; }
        if (sum < 6.103515625e-5f) sum = 6.103515625e-5f;
        for (int k = 0; k < n_used; ++k) w[k] = sw[k] / sum * scale;
    }
    if (q8) {   // the latent's q8_1 (n a multiple of 32): a lane a block, the same arithmetic as nm_q8_store
        for (int b = lane; b < n / 32; b += 32) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(x[b * 32 + j]));
            const float d = amax / 127.0f;
            int s = 0;
            nm_q8_1 * blk = q8 + b;
            for (int j = 0; j < 32; ++j) {
                const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(x[b * 32 + j] / d);
                blk->qs[j] = q;
                s += q;
            }
            blk->ds = make_half2(d, d * s);
        }
    }
}

__global__ void __launch_bounds__(32) k_nm_route(const float * __restrict__ logits, const float * __restrict__ bias,
        int * __restrict__ ids, float * __restrict__ w, int n_expert, int n_used, float scale, int bias_on_logits,
        const float * __restrict__ x = nullptr, nm_q8_1 * __restrict__ q8 = nullptr, int n = 0) {
    nm_route_body(logits, bias, ids, w, n_expert, n_used, scale, bias_on_logits, x, q8, n);
}

// the chunk's routes: a token a block (blockIdx.y); its logits and the latent it quantises, a row a stride
__global__ void __launch_bounds__(32) k_nm_route_n(const float * __restrict__ logits, int64_t ls, const float * __restrict__ bias,
        int * __restrict__ ids, float * __restrict__ w, int n_expert, int n_used, float scale, int bias_on_logits,
        const float * __restrict__ x, int64_t xs, nm_q8_1 * __restrict__ q8, int n) {
    const int tk = blockIdx.y;
    nm_route_body(logits + (size_t) tk * ls, bias, ids + (size_t) tk * n_used, w + (size_t) tk * n_used, n_expert, n_used, scale,
                  bias_on_logits, x + (size_t) tk * xs, q8 ? q8 + (size_t) tk * (n / 32) : nullptr, n);
}

// MoE prefill items: the packed (token, expert) rows of one chunk: dst[s] = src[map[s]] (map < 0: the padding, zeros)
__global__ void k_nm_rows_gather(const int * __restrict__ src, int * __restrict__ dst, const int * __restrict__ map, int nb9) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y;
    if (i >= nb9) return;
    const int t = map[s];
    ((int *) dst)[(size_t) s * nb9 + i] = t < 0 ? 0 : src[(size_t) t * nb9 + i];
}

// out[t][j] = sum_k w[t * nz + k] * dn[slot[t * nz + k]][j]
__global__ void k_nm_moe_sum_s(const float * __restrict__ dn, const float * __restrict__ w, const int * __restrict__ slot,
                               float * __restrict__ out, int nz, int N) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, tk = blockIdx.y;
    if (j >= N) return;
    w += (size_t) tk * nz; slot += (size_t) tk * nz; out += (size_t) tk * N;
    float s = 0.0f;
    for (int z = 0; z < nz; ++z) s += w[z] * dn[(size_t) slot[z] * N + j];
    out[j] = s;
}

// the latent's q8_1 rows replicated n_used times: mv_q8_ids takes a row a (token, expert) pair (z = token * n_used + k)
// the chunk's MoE grouping on the card (Qwen4's k_moe_group, G4): the nz (token, slot) pairs grouped by expert into
// packed rows (no padding); an item of up to ntmax rows carries its row count (expert | rows << 16, first row), the rest
// (0, 0) fillers (the kernels return). rtok: row -> token, srow: pair -> row.
__global__ void __launch_bounds__(1024) k_nm_moe_group(const int * __restrict__ ids, int nz, int NZ, int ne, int ntmax,
                                                       int2 * __restrict__ it, int imax, int * __restrict__ rtok, int * __restrict__ srow) {
    __shared__ int c[512], off[513];
    const int tid = threadIdx.x;
    for (int e = tid; e < ne; e += 1024) c[e] = 0;
    __syncthreads();
    for (int i = tid; i < nz; i += 1024) { const int e = ids[i]; if (e >= 0 && e < ne) atomicAdd(&c[e], 1); }
    __syncthreads();
    if (tid == 0) {
        int r = 0, k = 0;
        for (int e = 0; e < ne; ++e) {
            off[e] = r;
            const int c1 = r + c[e];
            for (int r0 = r; r0 < c1; r0 += ntmax, ++k) it[k] = make_int2(e | min(ntmax, c1 - r0) << 16, r0);
            r = c1;
        }
        off[ne] = r;
        for (int j = k; j < imax; ++j) it[j] = make_int2(0, 0);
    }
    __syncthreads();
    for (int e = tid; e < ne; e += 1024) c[e] = off[e];   // the next free row of each expert
    __syncthreads();
    for (int i = tid; i < nz; i += 1024) {
        const int e = ids[i];
        if (e < 0 || e >= ne) continue;
        const int r = atomicAdd(&c[e], 1);
        rtok[r] = i / NZ;
        srow[i] = r;
    }
}

__global__ void k_nm_rows_rep(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst, int n_used, int nb9) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, tk = blockIdx.y;
    if (i >= nb9) return;
    const int * s = (const int *) src + (size_t) (tk / n_used) * nb9;
    ((int *) dst)[(size_t) tk * nb9 + i] = s[i];
}

// out = sum_z w[z] * dn[z][j]
__global__ void k_nm_moe_sum(const float * __restrict__ dn, const float * __restrict__ w, float * __restrict__ out, int nz, int N) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, tk = blockIdx.y;
    if (j >= N) return;
    dn += (size_t) tk * nz * N; w += (size_t) tk * nz; out += (size_t) tk * N;
    float s = 0.0f;
    for (int z = 0; z < nz; ++z) s += w[z] * dn[(size_t) z * N + j];
    out[j] = s;
}

static int nm_env(const char * n, int def) { const char * e = getenv(n); return e && *e ? atoi(e) : def; }
static bool nm_no_mv() { static const bool v = nm_env("G9_NM_NOMV", 0) != 0; return v; }
static bool nm_noitems() { static const bool v = nm_env("G9_NM_NOITEMS", 0) != 0; return v; }   // G9_NM_NOITEMS: mv_q8_ids a pair a row
static bool nm_moe_host() { static const bool v = nm_env("G9_NM_MOE_HOST", 0) != 0; return v; }   // G9_NM_MOE_HOST: the host MoE grouping
static bool nm_gdp_old() { static const bool v = nm_env("G9_NM_GDP_OLD", 0) != 0; return v; }   // G9_NM_GDP_OLD: the old GDP kernels
static bool nm_ts_f16() { static const bool v = nm_env("G9_NM_TS_F16", 1) != 0; return v; }   // G9_NM_TS_F16=0: the pair's sums cross as fp32
static bool nm_hop_f16() { static const bool v = nm_env("G9_NM_HOP_F16", 1) != 0; return v; }   // G9_NM_HOP_F16=0: the hop in fp32
static bool nm_attnp() { static const bool v = nm_env("G9_NM_ATTNP", 1) != 0; return v; }   // G9_NM_ATTNP=0: the decode kernel a token a launch   // G9_NM_NOMV: skip every matvec (time what is left)

// G9_NM_PROF: per-group wall time (HIP events in stream order, the delta between consecutive ones is the group's)
// NM_PF_*: G9_NM_PROF in the prefill (a chunk's sections, the report at the chunk's end)
enum NmTag { NM_READ, NM_HOP, NM_MIXER, NM_WRITE, NM_FFN, NM_HEAD, NM_INIT,
             NM_PF_RD, NM_PF_MIX, NM_PF_ATTN, NM_PF_PACK, NM_PF_GDP, NM_PF_OUT, NM_PF_SH, NM_PF_RT, NM_PF_UP, NM_PF_DN,
             NM_PF_SUM, NM_PF_LU, NM_PF_WR, NM_PF_HEAD, NM_PF_HOP, NM_PF_INIT, NM_PF_XS, NM_PF_KVS, NM_PF_Q8,
             NM_PF_CONVK, NM_PF_L2N, NM_PF_AB, NM_PF_GATE, NM_PF_IDX, NM_NTAG };
static const char * const nm_tag_name[NM_NTAG] = {"read", "hop", "mixer", "write", "ffn", "head", "init",
    "pf.rd", "pf.mix", "pf.attn", "pf.pack", "pf.gdp", "pf.out", "pf.sh", "pf.rt", "pf.up", "pf.dn",
    "pf.sum", "pf.lu", "pf.wr", "pf.head", "pf.hop", "pf.init", "pf.xsum", "pf.kvs", "pf.q8",
    "pf.convk", "pf.l2n", "pf.ab", "pf.gate", "pf.idx"};
struct NmProf {
    std::vector<hipEvent_t> ev;   // pool, created once
    std::vector<std::vector<hipEvent_t>> pool;   // the same, a list a card (HIP events belong to the device that made them)
    int cnt[64] = {0};            // marks this pass, a card
    std::vector<int> tag, dev;
    std::vector<char> skip;       // a device's first mark in a chunk: its delta reaches into the last chunk (a side does
                                  // not run every pass, so the previous mark on a card is a pass old)
    std::vector<int> seen;        // per device: the epoch it was last marked in
    int epoch = 1;
    int used = 0;
    double acc[NM_NTAG] = {0};
    int tokens = 0;
};
static NmProf & nm_prof() { thread_local NmProf P; return P; }   // a thread's own timeline
static bool nm_prof_on() { static const bool on = getenv("G9_NM_PROF") != nullptr; return on; }
static thread_local bool nm_worker = false;   // the rank 1 enqueue thread
static void nm_prof_mark(int t, hipStream_t s) {
    if (!nm_prof_on()) return;
    NmProf & P = nm_prof();
    int d = 0;
    G9_CK(hipGetDevice(&d));
    if ((int) P.pool.size() <= d) P.pool.resize((size_t) d + 1);
    {
        std::vector<hipEvent_t> & v = P.pool[d];
        if (P.cnt[d] == (int) v.size()) {
            hipEvent_t e;
            G9_CK(hipEventCreateWithFlags(&e, hipEventDefault));
            v.push_back(e);
        }
    }
    const hipEvent_t e = P.pool[d][P.cnt[d]++];
    if (P.used == (int) P.ev.size()) {
        P.ev.push_back(e);
        P.dev.push_back(d);
        P.tag.push_back(0);
        P.skip.push_back(0);
    }
    P.ev[P.used] = e;
    P.dev[P.used] = d;
    P.tag[P.used] = t;
    P.skip[P.used] = 0;
    if ((int) P.seen.size() <= d) P.seen.resize((size_t) d + 1, 0);
    if (P.seen[d] != P.epoch) { P.seen[d] = P.epoch; P.skip[P.used] = 1; }
    G9_CK(hipEventRecord(P.ev[P.used], s));
    ++P.used;
}
static void nm_prof_pass_done(hipStream_t s) {
    if (!nm_prof_on()) return;
    NmProf & P = nm_prof();
    if (P.used < 2) return;
    G9_CK(hipEventSynchronize(P.ev[P.used - 1]));
    int last[64];
    for (int i = 0; i < 64; ++i) last[i] = -1;
    for (int i = 0; i < P.used; ++i) {   // the same device's previous mark (the two ranks of a pair interleave)
        const int d = P.dev[i] & 63;
        if (last[d] >= 0 && !P.skip[i]) {
            float ms = 0;
            G9_CK(hipEventElapsedTime(&ms, P.ev[last[d]], P.ev[i]));
            P.acc[P.tag[last[d]]] += ms;
        }
        last[d] = i;
    }
    P.used = 0;
    for (int i = 0; i < 64; ++i) P.cnt[i] = 0;
    ++P.epoch;
    ++P.tokens;
    if (nm_worker) return;   // only rank 0's thread reports
    if (P.tokens % 10 == 0) {
        double tot = 0;
        for (int i = 0; i < NM_NTAG; ++i) tot += P.acc[i];
        printf("nmprof after %d tokens: total %.3f ms/token |", P.tokens, tot / P.tokens);
        for (int i = 0; i < NM_NTAG; ++i) printf(" %s %.3f", nm_tag_name[i], P.acc[i] / P.tokens);
        printf("\n");
        fflush(stdout);
    }
}

// the prefill's marks (nm_prof_mark in the G9_NM_PROF prefill path): the chunk's sections, printed at its end
static void nm_prof_pf_done(int P) {
    if (!nm_prof_on()) return;
    NmProf & Pr = nm_prof();
    if (Pr.used < 2) { Pr.used = 0; return; }
    G9_CK(hipEventSynchronize(Pr.ev[Pr.used - 1]));
    int last[64];
    for (int i = 0; i < 64; ++i) last[i] = -1;
    for (int i = 0; i < Pr.used; ++i) {
        const int d = Pr.dev[i] & 63;
        if (last[d] >= 0 && !Pr.skip[i]) {
            float ms = 0;
            G9_CK(hipEventElapsedTime(&ms, Pr.ev[last[d]], Pr.ev[i]));
            Pr.acc[Pr.tag[last[d]]] += ms;
        }
        last[d] = i;
    }
    Pr.used = 0;
    for (int i = 0; i < 64; ++i) Pr.cnt[i] = 0;
    ++Pr.epoch;
    if (nm_worker) { for (int i = 0; i < NM_NTAG; ++i) Pr.acc[i] = 0; return; }   // only rank 0's thread reports
    double tot = 0;
    for (int i = 0; i < NM_NTAG; ++i) tot += Pr.acc[i];
    printf("nmpf chunk %d tokens: %.1f ms (%.2f ms/token) |", P, tot, tot / P);
    for (int i = 0; i < NM_NTAG; ++i) if (Pr.acc[i] > 0) printf(" %s %.1f", nm_tag_name[i], Pr.acc[i]);
    printf("\n");
    fflush(stdout);
    for (int i = 0; i < NM_NTAG; ++i) Pr.acc[i] = 0;
}

// G9_NM_DBG: per-layer tensor signature on the host, to compare against llama.cpp's llama-eval-callback
// (l_out: 3 streams x n_embd; attn_norm / result_norm: n_embd floats)
static bool nm_dbg_on() { static const bool on = getenv("G9_NM_DBG") != nullptr; return on; }
// G9_NM_DBG_TAGS=a,b: only those tags (a, b substrings): a dump of one or two tensors a layer, not the whole pass
static bool nm_dbg_tag(const char * tag) {
    static const char * const env = getenv("G9_NM_DBG_TAGS");
    if (!env || !*env) return true;
    const size_t n = strlen(tag);
    for (const char * p = env; *p;) {
        const char * q = strchr(p, ',');
        const size_t m = q ? (size_t) (q - p) : strlen(p);
        if (m == n && !strncmp(p, tag, n)) return true;
        if (!q) break;
        p = q + 1;
    }
    return false;
}
static int nm_dbg_at() { static const int v = getenv("G9_NM_DBG_POS") ? atoi(getenv("G9_NM_DBG_POS")) : 0; return v; }
static thread_local int nm_dbg_cur = -1;   // the position of the pass running
// a mutex a thread (a rank) of its own: a shared one would hold the other rank while this one's hipDeviceSynchronize waits
// for a pair sum that only the other rank can deliver
static std::mutex & nm_dbg_mu() { thread_local std::mutex m; return m; }
static const char * nm_dbg_bin() { static const char * const v = getenv("G9_NM_DBG_BIN"); return (v && *v) ? v : nullptr; }
static int nm_dbg_rank() { return nm_worker ? 1 : 0; }
static void nm_dbg(const char * tag, int il, const float * d, int n) {
    if (!nm_dbg_on() || !nm_dbg_tag(tag) || (nm_dbg_at() >= 0 && nm_dbg_cur != nm_dbg_at())) return;
    std::lock_guard<std::mutex> lk(nm_dbg_mu());
    std::vector<float> h((size_t) n);
    G9_CK(hipDeviceSynchronize());   // the kernels run on st_, the copy on the default stream
    G9_CK(hipMemcpy(h.data(), d, (size_t) n * 4, hipMemcpyDeviceToHost));
    if (const char * bd = nm_dbg_bin()) {   // G9_NM_DBG_BIN=<dir>: the whole row, to compare 1-to-1 with llama.cpp
        char fn[512];
        snprintf(fn, sizeof fn, "%s/%s-%d-p%d-r%d.f32", bd, tag, il, nm_dbg_cur, nm_dbg_rank());
        if (FILE * f = fopen(fn, "wb")) { fwrite(h.data(), 4, (size_t) n, f); fclose(f); }
    }
    double sum = 0;
    for (float v : h) sum += v;
    int nm_dev = -1; (void) hipGetDevice(&nm_dev);
    printf("nmd r%d dev%d %s-%d n=%d p=%p sum=%.7f", nm_dbg_rank(), nm_dev, tag, il, n, (const void *) d, sum);
    if (n == 3 * 3072) {
        const float * s0 = h.data(), * s1 = h.data() + 3072, * s2 = h.data() + 6144;
        for (int i : {0, 1, 2, 3069, 3070, 3071}) printf(" d%d(%.7f %.7f %.7f)", i, s0[i], s1[i], s2[i]);
    } else {
        for (int i : {0, 1, 2, n - 3, n - 2, n - 1}) printf(" %.7f", h[i]);
    }
    printf("\n");
    fflush(stdout);
}
static void nm_dbg_vals(const char * tag, int il, const float * d, int from, int cnt) {
    if (!nm_dbg_on() || !nm_dbg_tag(tag) || (nm_dbg_at() >= 0 && nm_dbg_cur != nm_dbg_at())) return;
    std::lock_guard<std::mutex> lk(nm_dbg_mu());
    std::vector<float> h((size_t) cnt);
    G9_CK(hipDeviceSynchronize());
    G9_CK(hipMemcpy(h.data(), d + from, (size_t) cnt * 4, hipMemcpyDeviceToHost));
    printf("nmv %s-%d [%d..%d]:", tag, il, from, from + cnt - 1);
    for (float v : h) printf(" %.8f", v);
    printf("\n");
    fflush(stdout);
}
static void nm_dbg_q8(const char * tag, int il, const void * d, int nb) {
    if (!nm_dbg_on() || !nm_dbg_tag(tag) || (nm_dbg_at() >= 0 && nm_dbg_cur != nm_dbg_at())) return;
    std::lock_guard<std::mutex> lk(nm_dbg_mu());
    std::vector<uint8_t> h((size_t) nb * 36);
    G9_CK(hipDeviceSynchronize());
    G9_CK(hipMemcpy(h.data(), d, h.size(), hipMemcpyDeviceToHost));
    for (int b = 0; b < nb; b += 32) {
        const uint16_t dh = *(const uint16_t *) &h[(size_t) b * 36];
        __half_raw hr; hr.x = dh; const float dd = __half2float(__half(hr));
        const uint16_t sh = ((const uint16_t *) &h[(size_t) b * 36])[1];
        hr.x = sh; const float sv = __half2float(__half(hr));
        const int8_t * q = (const int8_t *) &h[(size_t) b * 36 + 4];
        printf("nmq %s-%d blk %d: d=%.8f ds_y=%.5f sumq=%.2f q0..7=%d %d %d %d %d %d %d %d\n", tag, il, b, dd, sv, sv / dd, q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
    }
    fflush(stdout);
}
static void nm_dbg_int(const char * tag, int il, const int * d, int n) {
    if (!nm_dbg_on() || !nm_dbg_tag(tag) || (nm_dbg_at() >= 0 && nm_dbg_cur != nm_dbg_at())) return;
    std::lock_guard<std::mutex> lk(nm_dbg_mu());
    std::vector<int> h((size_t) n);
    G9_CK(hipDeviceSynchronize());
    G9_CK(hipMemcpy(h.data(), d, (size_t) n * 4, hipMemcpyDeviceToHost));
    if (const char * bd = nm_dbg_bin()) {
        char fn[512];
        snprintf(fn, sizeof fn, "%s/%s-%d-p%d-r%d.i32", bd, tag, il, nm_dbg_cur, nm_dbg_rank());
        if (FILE * f = fopen(fn, "wb")) { fwrite(h.data(), 4, (size_t) n, f); fclose(f); }
    }
    printf("nmd r%d %s-%d n=%d ids:", nm_dbg_rank(), tag, il, n);
    for (int v : h) printf(" %d", v);
    printf("\n");
    fflush(stdout);
}
} // namespace

static inline void nm_tr(const char * a, int il, const char * b = "") {
    static const bool on = getenv("G9_NM_TRACE") != nullptr;
    if (!on) return;
    fprintf(stderr, "nmtr %s %d %s\n", a, il, b);
    fflush(stderr);
    static const bool sy = getenv("G9_NM_SYNC") != nullptr;
    if (sy) { const hipError_t e = hipDeviceSynchronize(); if (e != hipSuccess) { fprintf(stderr, "nmtr FAULT %s %d %s\n", a, il, b); fflush(stderr); } G9_CK(e); }
}
// top-K of a logits half (two passes of one kernel, as Qwen35's / Inkling's k_topk): blocks of 1024 threads x P
// values held in registers, K rounds of a block argmax (the lower id on ties), the winner knocked out each round.
// Pass 1: 4096 logits a block -> K candidates a block; pass 2: one block over those.
template <int P>
__global__ void __launch_bounds__(1024) k_nm_topk(const float * __restrict__ x, const int * __restrict__ xi, int n, int K,
                                                  float * __restrict__ ov, int * __restrict__ oi, int os) {
    __shared__ float rv[16]; __shared__ int ri[16]; __shared__ int win;
    const int t = threadIdx.x, base = blockIdx.x * 1024 * P;
    float v[P]; int id[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = base + p * 1024 + t;
        v[p] = i < n ? x[i] : -INFINITY;
        id[p] = i < n ? (xi ? xi[i] : i) : 0x7fffffff;   // xi: the values' own ids (pass 2 reads candidates)
    }
    for (int k = 0; k < K; ++k) {
        float bv = v[0]; int bi = id[0];
#pragma unroll
        for (int p = 1; p < P; ++p) if (v[p] > bv || (v[p] == bv && id[p] < bi)) { bv = v[p]; bi = id[p]; }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float a = __shfl_xor(bv, o, 64); const int ai = __shfl_xor(bi, o, 64);
            if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
        }
        if ((t & 63) == 0) { rv[t >> 6] = bv; ri[t >> 6] = bi; }
        __syncthreads();
        if (t < 64) {
            bv = t < 16 ? rv[t] : -INFINITY; bi = t < 16 ? ri[t] : 0x7fffffff;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float a = __shfl_xor(bv, o, 64); const int ai = __shfl_xor(bi, o, 64);
                if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
            }
            if (t == 0) { ov[blockIdx.x * K + k] = bv; oi[blockIdx.x * K + k] = bi; win = bi; }
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < P; ++p) if (id[p] == win) v[p] = -INFINITY;
        __syncthreads();
    }
}

// ------------------------------------------------------------------ the pair's all-reduce (through the pair's P2P link;
// host memory when the cards cannot reach each other)

static __device__ __forceinline__ uint32_t nm_h2u(const __half2 h) { union { uint32_t u; __half2 h; } c; c.h = h; return c.u; }
static __device__ __forceinline__ __half2 nm_h2(const uint32_t u) { union { uint32_t u; __half2 h; } c; c.u = u; return c.h; }

constexpr int NMTS_NB = 16;                       // blocks of the all-reduce kernel at most (a flag each)
constexpr int NMTS_FS = 16;                       // ints between flags (a cache line)
constexpr size_t NMTS_FLOATS = (size_t) 1 << 22;  // floats a plane slot (16 MiB): a 512-token chunk's largest sum (2 x E x P)
                                                 // is one launch, one handshake (G9)

// G22 diagnosis: the sums' wait cycles (against the kernel's own), accumulated by block 0 of every sum
static __device__ unsigned long long g_nm_wsum[4];   // [0] kernels, [1] wait cycles, [2] kernel cycles
// HH: the plane crosses as fp16 (half the P2P bytes; Qwen4's G9_TS_F16; n a multiple of 8)
template <bool HH>
__global__ void __launch_bounds__(256) k_nm_ts_sum(float * __restrict__ x, float * __restrict__ mine, const float * __restrict__ other,
        int n, int * f_mine, const int * f_other, DInt seqd, int * err, unsigned long long limit,
        float * __restrict__ st = nullptr, const float * __restrict__ mix = nullptr, const float * __restrict__ wr = nullptr, int E = 0,
        const float * __restrict__ part = nullptr, int ks = 1, int ncol = 1) {   // part: ks split-K partials of n floats, ks = 1: read x;
                                                                                  // st: ncol columns of E floats (streams [ncol][3][E])
    __shared__ int sh_step[1];
    const int seq = seqd.get(nm_step_1(g_nm_step.seq, sh_step));
    const int sl = seq & 1;
    mine += sl * NMTS_FLOATS; other += sl * NMTS_FLOATS;
    f_mine += sl * (NMTS_NB * NMTS_FS); f_other += sl * (NMTS_NB * NMTS_FS);
    const int gt = blockIdx.x * 256 + threadIdx.x, gn = gridDim.x * 256, n4 = n / 4;
    if (HH) {   // the partial written out as half2: n floats in 2 n bytes, 8 at a time (16-byte P2P transactions)
        const int n8 = n / 8;
        for (int i = gt; i < n8; i += gn) {
            const float4 a = ((const float4 *) x)[2 * i], b = ((const float4 *) x)[2 * i + 1];
            const __half2 h0 = __float22half2_rn(make_float2(a.x, a.y)), h1 = __float22half2_rn(make_float2(a.z, a.w));
            const __half2 h2 = __float22half2_rn(make_float2(b.x, b.y)), h3 = __float22half2_rn(make_float2(b.z, b.w));
            ((uint4 *) mine)[i] = make_uint4(nm_h2u(h0), nm_h2u(h1), nm_h2u(h2), nm_h2u(h3));
        }
    } else if (part) {   // G8: combine the split-K partials here, into x and the peer's plane at once
        for (int i = gt; i < n4; i += gn) {
            float4 a = ((const float4 *) part)[i];
            for (int j = 1; j < ks; ++j) {
                const float4 b = ((const float4 *) (part + (int64_t) j * n))[i];
                a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
            }
            ((float4 *) x)[i] = a;
            ((float4 *) mine)[i] = a;
        }
        if (gt < n - 4 * n4) {
            float a = part[4 * n4 + gt];
            for (int j = 1; j < ks; ++j) a += part[(int64_t) j * n + 4 * n4 + gt];
            x[4 * n4 + gt] = a;
            mine[4 * n4 + gt] = a;
        }
    } else {
        for (int i = gt; i < n4; i += gn) ((float4 *) mine)[i] = ((const float4 *) x)[i];
        if (gt < n - 4 * n4) mine[4 * n4 + gt] = x[4 * n4 + gt];
    }
    const unsigned long long kt0 = blockIdx.x == 0 && threadIdx.x == 0 ? wall_clock64() : 0ull;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_store(f_mine + blockIdx.x * NMTS_FS, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const int * fo = f_other + blockIdx.x * NMTS_FS;
        const unsigned long long t0 = wall_clock64();
        while (__hip_atomic_load(fo, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }   // never hang the card
        }
        if (blockIdx.x == 0) { atomicAdd(&g_nm_wsum[0], 1ull); atomicAdd(&g_nm_wsum[1], wall_clock64() - t0); }
    }
    if (kt0) atomicAdd(&g_nm_wsum[2], wall_clock64() - kt0);
    __syncthreads();
    __threadfence_system();
    if (st) {   // the hyper-connection write folded in (the pair's sum of the mixer's output is its update vector)
        const float m0 = mix[0], m1 = mix[1], m2 = mix[2], m3 = mix[3], m4 = mix[4], m5 = mix[5], m6 = mix[6], m7 = mix[7], m8 = mix[8];
        const float w0 = wr[0], w1 = wr[1], w2 = wr[2];
        // the same flat partition as the exchange above: a thread reads only what the peer's block of its index wrote (the
        // flag it waited for); a column-major loop would read peer data written by the other blocks
        const int c4 = E / 4;   // float4s a column (E: the update's length a column; ncol: the columns)
        for (int i = gt; i < n4; i += gn) {
            const int c = i / c4, j = i % c4;
            float4 * s0 = (float4 *) (st + (size_t) c * 3 * E), * s1 = s0 + c4, * s2 = s1 + c4;
            float4 * xc = (float4 *) (x + (size_t) c * E);
            const float4 * oc = (const float4 *) (other + (size_t) c * E);
            const float4 a = xc[j], b = oc[j];
            const float4 u = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            xc[j] = u;
            const float4 p0 = s0[j], p1 = s1[j], p2 = s2[j];
            s0[j] = make_float4(m0 * p0.x + m1 * p1.x + m2 * p2.x + w0 * u.x, m0 * p0.y + m1 * p1.y + m2 * p2.y + w0 * u.y,
                                m0 * p0.z + m1 * p1.z + m2 * p2.z + w0 * u.z, m0 * p0.w + m1 * p1.w + m2 * p2.w + w0 * u.w);
            s1[j] = make_float4(m3 * p0.x + m4 * p1.x + m5 * p2.x + w1 * u.x, m3 * p0.y + m4 * p1.y + m5 * p2.y + w1 * u.y,
                                m3 * p0.z + m4 * p1.z + m5 * p2.z + w1 * u.z, m3 * p0.w + m4 * p1.w + m5 * p2.w + w1 * u.w);
            s2[j] = make_float4(m6 * p0.x + m7 * p1.x + m8 * p2.x + w2 * u.x, m6 * p0.y + m7 * p1.y + m8 * p2.y + w2 * u.y,
                                m6 * p0.z + m7 * p1.z + m8 * p2.z + w2 * u.z, m6 * p0.w + m7 * p1.w + m8 * p2.w + w2 * u.w);
        }
        if (kt0) { __syncthreads(); if (threadIdx.x == 0) atomicAdd(&g_nm_wsum[3], wall_clock64() - kt0); }
        return;
    }
    if (HH) {
        const int n8 = n / 8;
        for (int i = gt; i < n8; i += gn) {
            const float4 a = ((const float4 *) x)[2 * i], b = ((const float4 *) x)[2 * i + 1];
            const uint4 o = ((const uint4 *) other)[i];
            const float2 p0 = __half22float2(nm_h2(o.x)), p1 = __half22float2(nm_h2(o.y));
            const float2 p2 = __half22float2(nm_h2(o.z)), p3 = __half22float2(nm_h2(o.w));
            ((float4 *) x)[2 * i] = make_float4(a.x + p0.x, a.y + p0.y, a.z + p1.x, a.w + p1.y);
            ((float4 *) x)[2 * i + 1] = make_float4(b.x + p2.x, b.y + p2.y, b.z + p3.x, b.w + p3.y);
        }
        if (kt0) { __syncthreads(); if (threadIdx.x == 0) atomicAdd(&g_nm_wsum[3], wall_clock64() - kt0); }
        return;
    }
    for (int i = gt; i < n4; i += gn) {
        const float4 a = ((const float4 *) x)[i], b = ((const float4 *) other)[i];
        ((float4 *) x)[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    if (gt < n - 4 * n4) x[4 * n4 + gt] += other[4 * n4 + gt];
    if (kt0) { __syncthreads(); if (threadIdx.x == 0) atomicAdd(&g_nm_wsum[3], wall_clock64() - kt0); }
}

// the fused MoE kernel's per-block exchange (the xswap of Qwen4's k_ffn): a block swaps its floats with the peer's
// block of the same index. Three exchanges a layer (the router/latent partials, the latent sum, the latent up + shared
// half), each with its own buffers, flags and 2 sequence slots: a block that skips one (phase 1: the shared expert
// blocks) still alternates its slots in the others.
constexpr int NMX_CAP = 64 * NM_MTP_K;              // floats a block exchanges: 64 x the nt columns (phase 1's row group)
constexpr int NMX_FS = 16;                          // ints between the block flags (a cache line)
constexpr int NMX_NB = 64;                          // most blocks of the fused kernel (a flag each)
constexpr int NMX_KINDS = 3;                        // the exchanges a layer
constexpr int NMX_PLANES = NMX_KINDS * 2;           // exchange x sequence slot
constexpr size_t NMX_STRIDE = (size_t) NMX_PLANES * NMX_NB * NMX_CAP;   // floats a rank

// the two ranks' slots (a rank is at most one sum ahead of its peer: the next sum waits for the peer's flags of this
// one) and their flags. Slot = seq & 1.
struct NmComm {
    int dev[2] = {0, 1};
    float * buf[2] = {};      // host: 2 slots of NMTS_FLOATS a rank
    int * flags = nullptr;    // [rank][slot][NMTS_NB] x NMTS_FS
    int * err = nullptr;
    float * dbuf[2][2] = {};  // device pointers: [card of rank r][buffer of rank q]
    int * dfl[2][2] = {};     // [card of rank r][flags of rank q]
    int * derr[2] = {};
    unsigned long long limit[2] = {};
    uint32_t seq[2] = {0, 0};
    uint32_t seq_base[2] = {0, 0};   // seq[r] when the pass began: the step's all-reduce sequence is an offset from it
    bool p2p[2] = {};         // rank q's slots and flags are in card q^1's VRAM (p2p_mem[q])
    void * p2p_mem[2] = {};
    static constexpr size_t FLAG_INTS = (size_t) 2 * 2 * NMTS_NB * NMTS_FS;
    // the fused MoE kernel's exchange: its own buffers, flags and a sequence the host hands to both ranks (3 a block)
    float * xbuf[2] = {};     // host: 2 slots of NMX_STRIDE floats a rank
    int * xflags = nullptr;   // [rank][slot][NMX_NB] x NMX_FS
    float * xb[2][2] = {};    // device pointers: [card of rank r][buffer of rank q]
    int * xf[2][2] = {};      // [card of rank r][flags of rank q]
    uint32_t xseq = 0;
    static constexpr size_t XFLAG_INTS = (size_t) 2 * NMX_PLANES * NMX_NB * NMX_FS;
    unsigned xseq_next(unsigned n) { const unsigned q = xseq + 1; xseq += n; return q; }   // first of n numbers (>= 1)

    NmComm(int a, int b) {
        dev[0] = a; dev[1] = b;
        const unsigned fl = hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped;
        for (int r = 0; r < 2; ++r) G9_CK(hipHostMalloc((void **) &buf[r], 2 * NMTS_FLOATS * 4, fl));
        G9_CK(hipHostMalloc((void **) &flags, FLAG_INTS * 4, fl));
        G9_CK(hipHostMalloc((void **) &err, 64, fl));
        memset(flags, 0, FLAG_INTS * 4);
        *err = 0;
        for (int r = 0; r < 2; ++r) G9_CK(hipHostMalloc((void **) &xbuf[r], NMX_STRIDE * 4, fl));
        G9_CK(hipHostMalloc((void **) &xflags, XFLAG_INTS * 4, fl));
        memset(xflags, 0, XFLAG_INTS * 4);
        int prev = 0;
        G9_CK(hipGetDevice(&prev));
        for (int r = 0; r < 2; ++r) {
            G9_CK(hipSetDevice(dev[r]));
            int * df = nullptr, * xd = nullptr;
            for (int q = 0; q < 2; ++q) G9_CK(hipHostGetDevicePointer((void **) &dbuf[r][q], buf[q], 0));
            G9_CK(hipHostGetDevicePointer((void **) &df, flags, 0));
            for (int q = 0; q < 2; ++q) dfl[r][q] = df + (size_t) q * 2 * NMTS_NB * NMTS_FS;
            for (int q = 0; q < 2; ++q) G9_CK(hipHostGetDevicePointer((void **) &xb[r][q], xbuf[q], 0));
            G9_CK(hipHostGetDevicePointer((void **) &xd, xflags, 0));
            for (int q = 0; q < 2; ++q) xf[r][q] = xd + (size_t) q * NMX_PLANES * NMX_NB * NMX_FS;
            G9_CK(hipHostGetDevicePointer((void **) &derr[r], err, 0));
            int khz = 0;
            G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev[r]));
            limit[r] = (unsigned long long) (khz > 0 ? khz : 100000) * 1000ull * 30ull;
        }
        p2p_init();
        G9_CK(hipDeviceSynchronize());
        G9_CK(hipSetDevice(prev));
    }
    void p2p_init() {
        const char * e = getenv("G9_RS_P2P");
        const int want = e && *e ? atoi(e) : 2;
        if (want <= 0 || dev[0] == dev[1]) return;
        int can[2] = {0, 0};
        for (int r = 0; r < 2; ++r)
            if (hipDeviceCanAccessPeer(&can[r], dev[r], dev[r ^ 1]) != hipSuccess) { (void) hipGetLastError(); can[r] = 0; }
        bool mv[2] = {false, false};
        if (want >= 2 && can[0] && can[1]) mv[0] = mv[1] = true;
        else if (can[1]) mv[1] = true;
        else if (can[0]) mv[0] = true;
        const size_t nb = 2 * NMTS_FLOATS * 4, nf = (size_t) 2 * NMTS_NB * NMTS_FS * 4;
        const size_t nx = NMX_STRIDE * 4, nxf = (size_t) 2 * NMX_PLANES * NMX_NB * NMX_FS * 4, all = nb + nf + nx + nxf;
        for (int q = 0; q < 2; ++q) {
            if (!mv[q]) continue;
            const int w = dev[q], h = dev[q ^ 1];
            G9_CK(hipSetDevice(w));
            const hipError_t pe = hipDeviceEnablePeerAccess(h, 0);
            (void) hipGetLastError();
            if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) {
                fprintf(stderr, "nm: G9_RS_P2P: card %d refused peer access to card %d (%s): rank %d's sums through host memory\n", w, h,
                        hipGetErrorString(pe), q);
                continue;
            }
            G9_CK(hipSetDevice(h));
            void * p = nullptr;
            const char * kind = "uncached";
            static const bool fg = getenv("G9_NM_FG") != nullptr;   // G9_NM_FG: fine-grained (cached) peer memory: uncached
                                                                    // makes every all-reduce a stream of dword P2P accesses
#ifdef hipDeviceMallocUncached
            if (!fg && hipExtMallocWithFlags(&p, all, hipDeviceMallocUncached) != hipSuccess) { (void) hipGetLastError(); p = nullptr; }
#endif
            if (!p) {
                kind = "fine-grained";
                if (hipExtMallocWithFlags(&p, all, hipDeviceMallocFinegrained) != hipSuccess) {
                    (void) hipGetLastError();
                    fprintf(stderr, "nm: G9_RS_P2P: no uncached / fine-grained memory on card %d: rank %d's sums through host memory\n", h, q);
                    continue;
                }
            }
            G9_CK(hipMemset(p, 0, all));
            G9_CK(hipDeviceSynchronize());
            p2p_mem[q] = p; p2p[q] = true;
            for (int r = 0; r < 2; ++r) {
                dbuf[r][q] = (float *) p;
                dfl[r][q] = (int *) ((char *) p + nb);
                xb[r][q] = (float *) ((char *) p + nb + nf);
                xf[r][q] = (int *) ((char *) p + nb + nf + nx);
            }
            fprintf(stderr, "nm: G9_RS_P2P: rank %d (card %d) writes its sums into card %d's VRAM (%s, %.1f MiB)\n", q, w, h, kind,
                    all / 1048576.0);
        }
        if (e || p2p[0] || p2p[1])
            fprintf(stderr, "nm: G9_RS_P2P=%d: %s (can-access-peer %d->%d %d, %d->%d %d)\n", want,
                    p2p[0] && p2p[1] ? "symmetric" : p2p[0] || p2p[1] ? "one way" : "host memory", dev[0], dev[1], can[0], dev[1], dev[0], can[1]);
    }
    ~NmComm() {
        int prev = 0;
        (void) hipGetDevice(&prev);
        for (int q = 0; q < 2; ++q)
            if (p2p_mem[q]) { (void) hipSetDevice(dev[q ^ 1]); (void) hipFree(p2p_mem[q]); }
        (void) hipSetDevice(prev);
        for (int r = 0; r < 2; ++r) if (buf[r]) (void) hipHostFree(buf[r]);
        for (int r = 0; r < 2; ++r) if (xbuf[r]) (void) hipHostFree(xbuf[r]);
        if (flags) (void) hipHostFree(flags);
        if (xflags) (void) hipHostFree(xflags);
        if (err) (void) hipHostFree(err);
    }
    // rank r's partial x[0, n) plus the other rank's, in place, on stream s of rank r's card
    // rank r's partial (in x, or the sum of ks partial rows of part) plus the other rank's, in place, on stream s
    void sum(int r, float * x, size_t n, hipStream_t s, const float * part = nullptr, int ks = 1) {
        for (size_t o = 0; o < n; o += NMTS_FLOATS) {
            const int m = (int) std::min(NMTS_FLOATS, n - o);
            const uint32_t q = ++seq[r];
            const int nb = std::max(1, std::min(NMTS_NB, (m + 255) / 256));
            // G22: the fp16 crossing was for the prompt chunks' big sums only; the verify's sums (P x E, a few 10 KB) are
            // what the pair link spends its time on (measured ~0.25 GB/s of uncached P2P), so they cross as halves too
            if (nm_ts_f16() && !part && m >= 2048 && m % 8 == 0)
                k_nm_ts_sum<true><<<nb, 256, 0, s>>>(x + o, dbuf[r][r], dbuf[r][r ^ 1], m, dfl[r][r], dfl[r][r ^ 1], nm_off(q, seq_base[r]),
                                                     derr[r], limit[r], nullptr, nullptr, nullptr, 0, nullptr, 1);
            else
                k_nm_ts_sum<false><<<nb, 256, 0, s>>>(x + o, dbuf[r][r], dbuf[r][r ^ 1], m, dfl[r][r], dfl[r][r ^ 1], nm_off(q, seq_base[r]),
                                                      derr[r], limit[r], nullptr, nullptr, nullptr, 0, part ? part + o : nullptr, ks);
        }
    }
    // the same sum with the hyper-connection write folded in (the whole vector in one launch, n <= NMTS_FLOATS)
    void sum_hc(int r, float * x, size_t n, hipStream_t s, float * st, const float * mix, const float * wr, int E) {
        const uint32_t q = ++seq[r];
        const int nb = std::max(1, std::min(NMTS_NB, ((int) n + 255) / 256));
        k_nm_ts_sum<false><<<nb, 256, 0, s>>>(x, dbuf[r][r], dbuf[r][r ^ 1], (int) n, dfl[r][r], dfl[r][r ^ 1], nm_off(q, seq_base[r]), derr[r],
                                              limit[r], st, mix, wr, E);
    }
    // N1: the sum over nt columns (x: [nt][n], flat nt * n): the fp16 crossing stays the one-column sum's decision (per
    // column n, not the flat length), the arithmetic is elementwise so every column's sum is the nt = 1 sum's
    void sum_nt(int r, float * x, size_t n, int nt, hipStream_t s, const float * part = nullptr, int ks = 1) {
        const size_t tot = n * (size_t) nt;
        const bool hh = nm_ts_f16() && !part && n >= 2048 && n % 8 == 0;
        for (size_t o = 0; o < tot; o += NMTS_FLOATS) {
            const int m = (int) std::min(NMTS_FLOATS, tot - o);
            const uint32_t q = ++seq[r];
            const int nb = std::max(1, std::min(NMTS_NB, (m + 255) / 256));
            if (hh && m % 8 == 0)
                k_nm_ts_sum<true><<<nb, 256, 0, s>>>(x + o, dbuf[r][r], dbuf[r][r ^ 1], m, dfl[r][r], dfl[r][r ^ 1], nm_off(q, seq_base[r]),
                                                     derr[r], limit[r], nullptr, nullptr, nullptr, 0, nullptr, 1);
            else
                k_nm_ts_sum<false><<<nb, 256, 0, s>>>(x + o, dbuf[r][r], dbuf[r][r ^ 1], m, dfl[r][r], dfl[r][r ^ 1], nm_off(q, seq_base[r]),
                                                      derr[r], limit[r], nullptr, nullptr, nullptr, 0, part ? part + o : nullptr, ks);
        }
    }
    // sum_hc over nt columns: x [nt][n], streams [nt][3][n] (one launch)
    void sum_hc_nt(int r, float * x, size_t n, int nt, hipStream_t s, float * st, const float * mix, const float * wr) {
        const size_t tot = n * (size_t) nt;
        const uint32_t q = ++seq[r];
        const int nb = std::max(1, std::min(NMTS_NB, ((int) tot + 255) / 256));
        k_nm_ts_sum<false><<<nb, 256, 0, s>>>(x, dbuf[r][r], dbuf[r][r ^ 1], (int) tot, dfl[r][r], dfl[r][r ^ 1], nm_off(q, seq_base[r]), derr[r],
                                              limit[r], st, mix, wr, (int) n, nullptr, 1, nt);
    }
    void check() const {
        if (*(volatile int *) err) {
            fprintf(stderr, "nm: an all-reduce waited 30 s for the other card (sum %d): the two ranks diverged\n", *err);
            abort();
        }
    }
};

// ------------------------------------------------------------------ the split: which half of each tensor a rank takes

enum { NM_MIRROR = 0, NM_ROWS = 1, NM_COLS = 2 };

// rows: half the rows of every chunk (a head, or half the hidden dim); cols: the same half of the hidden dim, which is
// the K side of the matrix that consumes the rows the other rank made; mirrored: no second half (one KV head), or the
// tensor is not a matrix. A layer's FFN (dense or MoE) is cut the same either way: the attention blocks carry MoE too.
static int nm_cut_kind(const NemochonkConfig & c, int il, const std::string & n) {
    if (n == "output.weight") return NM_ROWS;
    if (n == "ffn_up.weight" || n == "ffn_up_shexp.weight" || n == "ffn_up_exps.weight") return NM_ROWS;
    if (n == "ffn_down.weight" || n == "ffn_down_shexp.weight" || n == "ffn_down_exps.weight" || n == "ffn_latent_down.weight" ||
        n == "ffn_latent_up.weight" || n == "ffn_gate_inp.weight") return NM_COLS;
    if (n == "attn_q.weight") return NM_ROWS;
    if (n == "attn_output.weight") return NM_COLS;
    if (il >= (int) c.is_recr.size() || !c.is_recr[il]) return NM_MIRROR;   // the attention block's k and v: one kv head (and the MTP layer)
    if (n == "attn_k.weight" || n == "attn_v.weight" || n == "attn_gate.weight") return NM_ROWS;
    return NM_MIRROR;
}

// the loader's cut (Weights::load's slice): the same halves of the same tensors
static TensorSlice nm_tslice(const NemochonkConfig & c, const TensorInfo & t) {
    if (t.name.rfind("blk.", 0) != 0) {
        if (t.name == "output.weight") return {1, t.ne[1]};
        return {};
    }
    const size_t d = t.name.find('.', 4);
    const int il = std::stoi(t.name.substr(4, d - 4));
    const std::string n = t.name.substr(d + 1);
    const int k = nm_cut_kind(c, il, n);
    if (k == NM_MIRROR) return {};
    if (k == NM_COLS) return {0, t.ne[0]};
    const bool recr = il < (int) c.is_recr.size() && c.is_recr[il];
    const bool steps = recr && (n == "attn_k.weight" || n == "attn_v.weight");   // a step's heads (r of them)
    return {1, steps ? t.ne[1] / c.ssm_r : t.ne[1]};
}

// out[j] = sum_s part[s * n + j]: a split-K matvec's partial rows (mv_q8 with ks, ps = n)
__global__ void k_nm_combine(const float * __restrict__ part, float * __restrict__ out, int ks, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    float s = 0.0f;
    for (int i = 0; i < ks; ++i) s += part[(size_t) i * n + j];
    out[j] = s;
}

// ------------------------------------------------------------------ the fused expert block: one launch runs the up of
// every active expert (this rank's rows), its relu^2 and q8_1, a grid barrier, then the down (this rank's columns).
// The blocks are persistent (at most the card's CU count: all must be resident for the barrier).

static __device__ __forceinline__ void nm_grid_barrier(unsigned * c, unsigned target, int * err, unsigned long long lim) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(c, 1u);
        const unsigned long long t0 = wall_clock64();
        while ((int) (__hip_atomic_load(c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - target) < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > lim) { atomicAdd(err, 1); break; }
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();   // the next phase reads what other blocks wrote
}

static constexpr int NM_NTMAX = NM_MTP_K;   // the most columns a decode kernel loops over (the verify's)
// one row group (64 rows) of a v4 matrix: the block's S waves split the row's superblocks, the 64 row sums land in
// dst[lane] (shared). The same order as mv_q8_body (the generic decode the MXFP4 experts already use).
template <ggml_type T>
static __device__ __forceinline__ void nm_rg_mv(const uint8_t * __restrict__ base, const block_q8_1 * __restrict__ y, int nsb_full, int rem,
        int W_tail, int S, int wave, int lane, float * red, float * dst, void * ysh) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4, BPQ = QT<T>::qk / QK8_1;
    // the activation into shared: its global reads between the weight loads stall every vmcnt(0) in the decode (a
    // ~5 us fixed cost a unit)
    {
        const int nw = (nsb_full * G + rem) * BPQ * 9;
        for (int i = threadIdx.x; i < nw; i += blockDim.x) ((int *) ysh)[i] = ((const int *) y)[i];
        __syncthreads();
        y = (const block_q8_1 *) ysh;
    }
    float acc = 0.0f;
    for (int j = wave; j < nsb_full; j += S) {
        uint32_t wv[W];
        load_sb<W>(base + (size_t) j * W * 256, lane, wv);
#pragma unroll
        for (int b = 0; b < G; ++b) acc += block_dot<T>((const uint8_t *) wv + b * BS, y + (int64_t) (j * G + b) * BPQ);
    }
    if (rem && wave == nsb_full % S) {
        const int j = nsb_full;
        uint32_t wv[W];
        const uint8_t * sb = base + (size_t) j * W * 256;
#pragma unroll
        for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
#pragma unroll
        for (int b = 0; b < G - 1; ++b)
            if (b < rem) acc += block_dot<T>((const uint8_t *) wv + b * BS, y + (int64_t) (j * G + b) * BPQ);
    }
    red[wave * 64 + lane] = acc;
    __syncthreads();
    if (wave == 0) {
        float s = 0.0f;
        for (int w = 0; w < S; ++w) s += red[w * 64 + lane];
        dst[lane] = s;
    }
    __syncthreads();
}

// N1: nm_rg_mv over NT columns: a superblock's words loaded once, each column's dot in the one-column order (nm_rg_mv's);
// y rows ys q8_1 blocks apart, the columns staged in ysh (nw ints a column); dst: 64 floats a column
template <ggml_type T, int NT>
static __device__ __forceinline__ void nm_rg_mv_nt(const uint8_t * __restrict__ base, const block_q8_1 * __restrict__ y, int ys,
        int nsb_full, int rem, int W_tail, int S, int wave, int lane, float * red, float * dst, void * ysh) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4, BPQ = QT<T>::qk / QK8_1;
    const int nw = (nsb_full * G + rem) * BPQ * 9;
    {
        for (int c = 0; c < NT; ++c)
            for (int i = threadIdx.x; i < nw; i += blockDim.x)
                ((int *) ysh)[c * nw + i] = ((const int *) (y + (size_t) c * ys))[i];
        __syncthreads();
        y = (const block_q8_1 *) ysh;
    }
    const int yi = nw / 9;   // q8_1 blocks a column in ysh
    float acc[NT];
#pragma unroll
    for (int c = 0; c < NT; ++c) acc[c] = 0.0f;
    for (int j = wave; j < nsb_full; j += S) {
        uint32_t wv[W];
        load_sb<W>(base + (size_t) j * W * 256, lane, wv);
#pragma unroll
        for (int b = 0; b < G; ++b)
#pragma unroll
            for (int c = 0; c < NT; ++c)
                acc[c] += block_dot<T>((const uint8_t *) wv + b * BS, y + (int64_t) c * yi + (int64_t) (j * G + b) * BPQ);
    }
    if (rem && wave == nsb_full % S) {
        const int j = nsb_full;
        uint32_t wv[W];
        const uint8_t * sb = base + (size_t) j * W * 256;
#pragma unroll
        for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
#pragma unroll
        for (int b = 0; b < G - 1; ++b)
            if (b < rem)
#pragma unroll
                for (int c = 0; c < NT; ++c)
                    acc[c] += block_dot<T>((const uint8_t *) wv + b * BS, y + (int64_t) c * yi + (int64_t) (j * G + b) * BPQ);
    }
#pragma unroll
    for (int c = 0; c < NT; ++c) {
        red[wave * 64 + lane] = acc[c];
        __syncthreads();
        if (wave == 0) {
            float s = 0.0f;
            for (int w = 0; w < S; ++w) s += red[w * 64 + lane];
            dst[c * 64 + lane] = s;
        }
        __syncthreads();
    }
}

// NT = 1: the one-column helper (the decode path unchanged); NT > 1: the columns'
template <ggml_type T, int NT>
static __device__ __forceinline__ void nm_rg_mv_c(const uint8_t * __restrict__ base, const block_q8_1 * __restrict__ y, int ys,
        int nsb_full, int rem, int W_tail, int S, int wave, int lane, float * red, float * dst, void * ysh) {
    if constexpr (NT == 1) nm_rg_mv<T>(base, y, nsb_full, rem, W_tail, S, wave, lane, red, dst, ysh);
    else nm_rg_mv_nt<T, NT>(base, y, ys, nsb_full, rem, W_tail, S, wave, lane, red, dst, ysh);
}

template <ggml_type T>
__global__ void __launch_bounds__(512) k_nm_experts(const uint8_t * __restrict__ Wu, size_t ub, const uint8_t * __restrict__ Wd, size_t db,
        const int * __restrict__ ids, const block_q8_1 * __restrict__ ylat, int nz, int F, int L, int nu, int remu, int Wtu, size_t rgu,
        int nd, int remd, int Wtd, size_t rgd, block_q8_1 * __restrict__ hq, float * __restrict__ dn, unsigned * bar, unsigned target, int * err,
        unsigned long long lim, float clampv, const float * __restrict__ wts, float * __restrict__ lat, unsigned target2) {
    extern __shared__ float red[];
    const int S = blockDim.x / 64, wave = threadIdx.x / 64, lane = threadIdx.x % 64, G = gridDim.x, b = blockIdx.x;
    float * dst = red + S * 64, * ybuf = dst + 64;
    const int urg = F / 64, drg = (L + 63) / 64;
    // phase 1: up, relu^2, q8_1 (hq: nz x F/32 blocks)
    for (int unit = b; unit < nz * urg; unit += G) {
        const int z = unit / urg, rg = unit % urg;
        nm_rg_mv<T>(Wu + (size_t) ids[z] * ub + (size_t) rg * rgu, ylat, nu, remu, Wtu, S, wave, lane, red, dst, ybuf);
        if (wave == 0) {
            const float x0 = dst[lane];
            float v = clampv * tanhf(x0 / clampv);
            v = v > 0.0f ? v : 0.0f;
            v = v * v;
            nm_q8_store(v, rg * 64 + lane, (nm_q8_1 *) hq + (size_t) z * (F / 32));
        }
        __syncthreads();
    }
    nm_grid_barrier(bar, target, err, lim);
    // phase 2: down (dn: nz x L)
    for (int unit = b; unit < nz * drg; unit += G) {
        const int z = unit / drg, rg = unit % drg;
        nm_rg_mv<T>(Wd + (size_t) ids[z] * db + (size_t) rg * rgd, hq + (size_t) z * (F / 32), nd, remd, Wtd, S, wave, lane, red, dst, ybuf);
        if (wave == 0) {
            const int row = rg * 64 + lane;
            if (row < L) dn[(size_t) z * L + row] = dst[lane];
        }
        __syncthreads();
    }
    // phase 3: the weighted sum over the experts (what k_nm_moe_sum did)
    nm_grid_barrier(bar, target2, err, lim);
    for (int unit = b; unit < (L + 63) / 64; unit += G) {
        const int j = unit * 64 + lane;
        if (j < L) {
            float s = 0.0f;
            for (int z = 0; z < nz; ++z) s += wts[z] * dn[(size_t) z * L + j];
            lat[j] = s;
        }
    }
}

// the shared expert in one launch: up (this rank's rows) + relu^2 + q8_1, a grid barrier, then the down (this rank's
// columns) - the same skeleton as k_nm_experts, one matrix each way (q8_0)
template <ggml_type T>
__global__ void __launch_bounds__(512) k_nm_shexp(const uint8_t * __restrict__ Wu, int nu, int remu, int Wtu, size_t rgu,
        const block_q8_1 * __restrict__ y, int F, int N, const uint8_t * __restrict__ Wd, int nd, int remd, int Wtd, size_t rgd,
        block_q8_1 * __restrict__ hq, float * __restrict__ out, unsigned * bar, unsigned target, int * err, unsigned long long lim,
        float clampv) {
    extern __shared__ float red[];
    const int S = blockDim.x / 64, wave = threadIdx.x / 64, lane = threadIdx.x % 64, G = gridDim.x, b = blockIdx.x;
    float * dst = red + S * 64, * ybuf = dst + 64;
    for (int rg = b; rg < F / 64; rg += G) {
        nm_rg_mv<T>(Wu + (size_t) rg * rgu, y, nu, remu, Wtu, S, wave, lane, red, dst, ybuf);
        if (wave == 0) {
            float v = clampv * tanhf(dst[lane] / clampv);
            v = v > 0.0f ? v : 0.0f;
            nm_q8_store(v * v, rg * 64 + lane, (nm_q8_1 *) hq);
        }
        __syncthreads();
    }
    nm_grid_barrier(bar, target, err, lim);
    for (int rg = b; rg < (N + 63) / 64; rg += G) {
        nm_rg_mv<T>(Wd + (size_t) rg * rgd, hq, nd, remd, Wtd, S, wave, lane, red, dst, ybuf);
        if (wave == 0) {
            const int row = rg * 64 + lane;
            if (row < N) out[row] = dst[lane];
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------ k_nm_ffn: the whole MoE block in one launch (Qwen4's
// k_ffn): the two hyper-connection reads, the shared expert, the router, the latent down and up, the routed experts,
// the exchanges inside (Qwen4's xswap) and the hyper-connection write. Blocks are persistent: 512 threads (8 waves of
// 64 lanes), at most the card's CU count so the grid barrier has them all resident.
//   phase 0 reads (blocks 0, 1)           -> barrier
//   phase 1 shared up | router | latent down (a row group a block; the router / latent partials exchanged by the owner)
//                                          -> barrier
//   phase 2 route (block 0) + shared down (the other blocks) -> barrier
//   phase 3 routed up + relu^2 + q8_1     -> barrier
//   phase 4 routed down                   -> barrier
//   phase 5 weighted sum, the latent's slice of each block exchanged -> barrier
//   phase 6 routed rmsnorm + q8_1 (block 0) -> barrier
//   phase 7 latent up, exchange with the shared half, hyper-connection write (no barrier after)
// Paired: the router and latent-down row groups exchange their 64 floats with the peer's same block (sequence A.seq),
// the latent in phase 5 (A.seq + 1) and the latent up + shared half in phase 7 (A.seq + 2, 2 x 64 floats a block).
struct NmMatL {
    const uint8_t * d;
    int nsb, rem, Wt;   // v4 layout: full superblocks, partial superblock blocks, its dwords
    size_t rg, mat;     // row group bytes, matrix bytes (experts)
};

struct NmFfnArgs {
    int E, L, NE, NZ, F, FR, K1, KL, rank;   // embd, latent, experts, used, shared rows, expert rows, router K, latent up K
    int n_shu, n_shd, n_rt, n_ld;            // row groups: shared up (F), shared down (E), router (NE), latent down (L)
    int two, bias_on_logits;
    float eps, clampv, wscale;
    NmMatL shu, shd, gate, ld, lu, xu, xd;
    const uint8_t * gate16;                   // G4: this rank's router rows as v4 BF16 (null: the fp32 rows in gate)
    int gate16_nsb; size_t gate16_rg;
    const float * hc_ffn, * ffn_norm, * hc_moe, * pre_norm, * gate_x, * bias, * rnorm, * mix, * wr;
    float * streams, * xa, * xb, * glat, * dn, * lat, * ou, * wts;
    nm_q8_1 * aq8, * bq8, * shq, * lat8, * hq;
    int * ids;
    float * mine; const float * other;        // this block's exchange slot: in the peer's VRAM / our own
    int * fm; const int * fo;
    int xns;                                  // G9_NM_NOSPIN: skip the exchange's flag wait (timing only)
    int * err; unsigned long long lim;
    DInt seq, target;                         // the exchange sequence, the first barrier's target: offsets from the step's bases
    unsigned * bar;
    unsigned long long * ts;                  // G16 (G9_NM_FTS): per-phase wall clocks, 16 a block, null: off
    int dbg;                                  // nm_dbg hands the phase dumps a copy (the buffers are reused)
    int nohc;                                 // N4: the draft layer (no streams): phase 0 skipped, phase 7 adds to out_res
    float * out_res;                          // [nt][E]: the residual the update is added into (nohc)
    int nt;                                   // N1: columns of the pass (1: decode)
    int aqs, shqs, lat8s;                     // N1: a column's q8_1 blocks (aq8_ / bq8_, shq = mid8_, lat8_)
    int gs, ls, dns, idss, wtss, ous, xbs;    // N1: a column's floats (glat, lat, dn, ids, wts, ou2, xb/gate_x)
};

// one whole row group in a single wave: for the phases whose row groups outnumber the grid's 448 wave slots (the
// routed up: 320), where a block a row group leaves 2 of 8 waves idle and drains the pipeline after every unit
template <ggml_type T>
static __device__ __forceinline__ float nm_rg_mv1(const uint8_t * __restrict__ base, const block_q8_1 * __restrict__ y, int nsb_full,
        int rem, int W_tail, int lane) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4, BPQ = QT<T>::qk / QK8_1;
    float acc = 0.0f;
    for (int j = 0; j < nsb_full; ++j) {
        uint32_t wv[W];
        load_sb<W>(base + (size_t) j * W * 256, lane, wv);
#pragma unroll
        for (int b = 0; b < G; ++b) acc += block_dot<T>((const uint8_t *) wv + b * BS, y + (int64_t) (j * G + b) * BPQ);
    }
    if (rem) {
        uint32_t wv[W];
        const uint8_t * sb = base + (size_t) nsb_full * W * 256;
#pragma unroll
        for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
#pragma unroll
        for (int b = 0; b < G - 1; ++b)
            if (b < rem) acc += block_dot<T>((const uint8_t *) wv + b * BS, y + (int64_t) (nsb_full * G + b) * BPQ);
    }
    return acc;
}

// the route: the scores with the whole block (a thread an expert, coalesced logits), the top-k on one wave (64 lanes
// hold 8 scores each; g9_max64 + ballot for the lowest lane + one shfl for its id). The block-wide rounds ran the same
// loop on all 8 waves (17 us); this is one wave's work plus a block barrier
static __device__ __forceinline__ void nm_route_sel(const float * __restrict__ logits, const float * __restrict__ bias,
        int * __restrict__ ids, float * __restrict__ w, int n_expert, int n_used, float scale, int bias_on_logits, float * sh) {
    const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    if (tid < n_expert) {
        const float lg = logits[tid];
        const float p = 1.0f / (1.0f + expf(-lg));
        sh[tid] = bias_on_logits ? lg + bias[tid] : p + bias[tid];
    }
    __syncthreads();
    if (wave == 0) {
        const int per = (n_expert + 63) / 64;   // 8 for 512 experts; the loops are fully unrolled so v/id stay registers
        float v[8];
        int id[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane * per + i;
            v[i] = (i < per && e < n_expert) ? sh[e] : -INFINITY;
            id[i] = e;
        }
        int myid = 0;
#pragma unroll 1
        for (int k = 0; k < n_used; ++k) {
            float bv = v[0];
            int bi = id[0];
#pragma unroll
            for (int i = 1; i < 8; ++i)
                if (v[i] > bv) { bv = v[i]; bi = id[i]; }
            const float m = g9_max64(bv);
            const int win = (int) __ffsll((long long) __ballot(bv == m)) - 1;
            const int wid = __shfl(bi, win, 64);
            if (lane == win) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (id[i] == wid) v[i] = -INFINITY;
            }
            if (lane == k) myid = wid;
        }
        float pv = 0.0f;
        if (lane < n_used) pv = 1.0f / (1.0f + expf(-logits[myid]));
        float sum = g9_sum64(pv);
        if (sum < 6.103515625e-5f) sum = 6.103515625e-5f;
        if (lane < n_used) {
            ids[lane] = myid;
            w[lane] = pv * (scale / sum);
        }
    }
    __syncthreads();
}

static __device__ __forceinline__ void nm_route_q8(const float * __restrict__ x, nm_q8_1 * __restrict__ q8, int n) {
#pragma unroll 1
    for (int i = threadIdx.x; i < n; i += (int) blockDim.x) nm_q8_store(x[i], i, q8);
}

// one 64-row group of a v4 float matrix (F32 router): the mv_f32 / k_mv_f mapping, LDS-reduced over the S waves
template <ggml_type T>
static __device__ __forceinline__ void nm_rg_mvf(const uint8_t * __restrict__ base, const float * __restrict__ x, int nsb_full, int rem,
        int W_tail, int S, int wave, int lane, float * red, float * dst, float * ysh) {
    constexpr int W = 32, E = FT<T>::E;
    {
        const int nf = nsb_full * E + rem;
        for (int i = threadIdx.x; i < nf; i += blockDim.x) ysh[i] = x[i];
        __syncthreads();
        x = ysh;
    }
    float acc = 0.0f;
    for (int j = wave; j < nsb_full; j += S) {
        uint32_t wv[W];
        load_sb<W>(base + (size_t) j * W * 256, lane, wv);
        const float * xt = x + (int64_t) j * E;
#pragma unroll
        for (int i = 0; i < E; ++i) acc = fmaf(FT<T>::get(wv, i), xt[i], acc);
    }
    if (rem && wave == nsb_full % S) {
        const int j = nsb_full;
        uint32_t wv[W];
        const uint8_t * sb = base + (size_t) j * W * 256;
#pragma unroll
        for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
        const float * xt = x + (int64_t) j * E;
#pragma unroll
        for (int i = 0; i < E; ++i) if (i < rem) acc = fmaf(FT<T>::get(wv, i), xt[i], acc);
    }
    red[wave * 64 + lane] = acc;
    __syncthreads();
    if (wave == 0) {
        float s = 0.0f;
        for (int w = 0; w < S; ++w) s += red[w * 64 + lane];
        dst[lane] = s;
    }
    __syncthreads();
}

// N1: nm_rg_mvf over NT columns, x read as it is (the router's activation is small and L2-hot; the columns' rows xs
// floats apart); dst: 64 floats a column
template <ggml_type T, int NT>
static __device__ __forceinline__ void nm_rg_mvf_nt(const uint8_t * __restrict__ base, const float * __restrict__ x, int xs,
        int nsb_full, int rem, int W_tail, int S, int wave, int lane, float * red, float * dst) {
    constexpr int W = 32, E = FT<T>::E;
    float acc[NT];
#pragma unroll
    for (int c = 0; c < NT; ++c) acc[c] = 0.0f;
    for (int j = wave; j < nsb_full; j += S) {
        uint32_t wv[W];
        load_sb<W>(base + (size_t) j * W * 256, lane, wv);
#pragma unroll
        for (int i = 0; i < E; ++i) {
            const float w = FT<T>::get(wv, i);
#pragma unroll
            for (int c = 0; c < NT; ++c) acc[c] = fmaf(w, x[(size_t) c * xs + (int64_t) j * E + i], acc[c]);
        }
    }
    if (rem && wave == nsb_full % S) {
        const int j = nsb_full;
        uint32_t wv[W];
        const uint8_t * sb = base + (size_t) j * W * 256;
#pragma unroll
        for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
#pragma unroll
        for (int i = 0; i < E; ++i)
            if (i < rem) {
                const float w = FT<T>::get(wv, i);
#pragma unroll
                for (int c = 0; c < NT; ++c) acc[c] = fmaf(w, x[(size_t) c * xs + (int64_t) j * E + i], acc[c]);
            }
    }
#pragma unroll
    for (int c = 0; c < NT; ++c) {
        red[wave * 64 + lane] = acc[c];
        __syncthreads();
        if (wave == 0) {
            float s = 0.0f;
            for (int w = 0; w < S; ++w) s += red[w * 64 + lane];
            dst[c * 64 + lane] = s;
        }
        __syncthreads();
    }
}
template <ggml_type T, int NT>
static __device__ __forceinline__ void nm_rg_mvf_c(const uint8_t * __restrict__ base, const float * __restrict__ x, int xs,
        int nsb_full, int rem, int W_tail, int S, int wave, int lane, float * red, float * dst, float * ysh) {
    if constexpr (NT == 1) nm_rg_mvf<T>(base, x, nsb_full, rem, W_tail, S, wave, lane, red, dst, ysh);
    else nm_rg_mvf_nt<T, NT>(base, x, xs, nsb_full, rem, W_tail, S, wave, lane, red, dst);
}

// the exchange plane of block b: kind (which of the layer's three) x sequence slot (seq & 1)
static __device__ __forceinline__ size_t nm_xoff(int kind, unsigned seq, int b) {
    return (size_t) (kind * 2 + (int) (seq & 1)) * NMX_NB * NMX_CAP + (size_t) b * NMX_CAP;
}
static __device__ __forceinline__ size_t nm_xfoff(int kind, unsigned seq, int b) {
    return (size_t) (kind * 2 + (int) (seq & 1)) * NMX_NB * NMX_FS + (size_t) b * NMX_FS;
}

// the peer block's n floats at src (shared or global) plus this block's: dst[i] = src[i] + other[i]. The xswap protocol
// of Qwen4's k_ffn: data to the peer's VRAM (uncached), system fence, flag (a volatile store, seq increases), wait on
// the peer's flag for seq, then read its slot. Block b exchanges with the peer's block b.
static __device__ __forceinline__ void nm_xchg(const NmFfnArgs & A, const float * src, float * dst, int n, unsigned seq, int kind, int b) {
    if (n <= 0) return;
    float * mine = A.mine + nm_xoff(kind, seq, b);
    const float * other = A.other + nm_xoff(kind, seq, b);
    int * fm = A.fm + nm_xfoff(kind, seq, b);
    const int * fo = A.fo + nm_xfoff(kind, seq, b);
    for (int i = threadIdx.x; i < n; i += blockDim.x) mine[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_store(fm, (int) seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (!A.xns) {
            const int * fov = fo;
            const unsigned long long t0 = wall_clock64();
            while (__hip_atomic_load(fov, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - (int) seq < 0) {
                __builtin_amdgcn_s_sleep(2);
                if (wall_clock64() - t0 > A.lim) { *(volatile int *) A.err = (int) seq; break; }
            }
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i] + other[i];
    __syncthreads();
}

static __device__ __forceinline__ void nm_hc_write_c(const NmFfnArgs & A, int c, int j, float u) {
    float * st = A.streams + (size_t) c * 3 * A.E;
    const int E = A.E;
    const float s0 = st[j], s1 = st[E + j], s2 = st[2 * E + j];
    st[j] = A.mix[0] * s0 + A.mix[1] * s1 + A.mix[2] * s2 + A.wr[0] * u;
    st[E + j] = A.mix[3] * s0 + A.mix[4] * s1 + A.mix[5] * s2 + A.wr[1] * u;
    st[2 * E + j] = A.mix[6] * s0 + A.mix[7] * s1 + A.mix[8] * s2 + A.wr[2] * u;
}
static __device__ __forceinline__ void nm_hc_write(const NmFfnArgs & A, int j, float u) { nm_hc_write_c(A, 0, j, u); }

// four elements of the same write (A.E and the buffers' offsets are multiples of 4): the pair exchange reads/writes
// its planes as float4 - the P2P path is transaction-bound
static __device__ __forceinline__ void nm_hc_write4(const NmFfnArgs & A, int j4, float4 u) {
    float4 * st = (float4 *) A.streams;
    const int E4 = A.E / 4;
    const float4 s0 = st[j4], s1 = st[E4 + j4], s2 = st[2 * E4 + j4];
    st[j4] = make_float4(A.mix[0] * s0.x + A.mix[1] * s1.x + A.mix[2] * s2.x + A.wr[0] * u.x,
                         A.mix[0] * s0.y + A.mix[1] * s1.y + A.mix[2] * s2.y + A.wr[0] * u.y,
                         A.mix[0] * s0.z + A.mix[1] * s1.z + A.mix[2] * s2.z + A.wr[0] * u.z,
                         A.mix[0] * s0.w + A.mix[1] * s1.w + A.mix[2] * s2.w + A.wr[0] * u.w);
    st[E4 + j4] = make_float4(A.mix[3] * s0.x + A.mix[4] * s1.x + A.mix[5] * s2.x + A.wr[1] * u.x,
                              A.mix[3] * s0.y + A.mix[4] * s1.y + A.mix[5] * s2.y + A.wr[1] * u.y,
                              A.mix[3] * s0.z + A.mix[4] * s1.z + A.mix[5] * s2.z + A.wr[1] * u.z,
                              A.mix[3] * s0.w + A.mix[4] * s1.w + A.mix[5] * s2.w + A.wr[1] * u.w);
    st[2 * E4 + j4] = make_float4(A.mix[6] * s0.x + A.mix[7] * s1.x + A.mix[8] * s2.x + A.wr[2] * u.x,
                                  A.mix[6] * s0.y + A.mix[7] * s1.y + A.mix[8] * s2.y + A.wr[2] * u.y,
                                  A.mix[6] * s0.z + A.mix[7] * s1.z + A.mix[8] * s2.z + A.wr[2] * u.z,
                                  A.mix[6] * s0.w + A.mix[7] * s1.w + A.mix[8] * s2.w + A.wr[2] * u.w);
}
static __device__ __forceinline__ void nm_xchg_f4(float * dst, const float * src, int n4) {
    for (int i = threadIdx.x; i < n4; i += blockDim.x) ((float4 *) dst)[i] = ((const float4 *) src)[i];
}

template <int NT>
__global__ void __launch_bounds__(512) k_nm_ffn(const NmFfnArgs A) {
    extern __shared__ float red[];
    const int S = blockDim.x / 64, wave = threadIdx.x / 64, lane = threadIdx.x % 64, G = gridDim.x, b = blockIdx.x;
    const int T = (int) blockDim.x;
    constexpr int nt = NT;
    float * dst = red + S * 64, * ybuf = dst + 64 * nt;
    // the MXFP4 v4 layout's superblock (phase 4's tail splits K on it): G_MX blocks of 32 values, W_MX words, BPQ_MX q8_1
    // blocks a superblock
    constexpr int BS_MX = QT<GGML_TYPE_MXFP4>::bs, G_MX = g_of(BS_MX), W_MX = G_MX * BS_MX / 4;
    constexpr int BPQ_MX = QT<GGML_TYPE_MXFP4>::qk / QK8_1;
    __shared__ int sh_step[2];
    nm_step_2(g_nm_step.bar, g_nm_step.xseq, sh_step);
    unsigned tb = (unsigned) A.target.get(sh_step[0]);
    const unsigned sq = (unsigned) A.seq.get(sh_step[1]);
    const uint32_t cpf = g9_code_pf<78>(b * 64 + (unsigned) threadIdx.x);   // Vega 10 fetches code from HBM: pull ours into L2
#define NM_TS(ph) do { if (A.ts && threadIdx.x == 0) A.ts[(size_t) b * 28 + (ph)] = wall_clock64(); } while (0)
    NM_TS(0);
    // ---- phase 0: the two hyper-connection reads (blocks 0 and 1)
    if (b == 0 && !A.nohc) {   // only the ffn_norm read: A.xb/A.bq8 are the MoE's pre-write read (layer() takes it before the mixer)
        __shared__ float sh[8];
        const float * r = A.hc_ffn, * w = A.ffn_norm;
        const int n = A.E, n4 = n >> 2;
        const float4 * w4 = (const float4 *) w;
        const float r0 = r[0], r1 = r[1], r2 = r[2];
        for (int c = 0; c < nt; ++c) {
            const float4 * s0 = (const float4 *) (A.streams + (size_t) c * 3 * n);
            const float4 * s1 = s0 + n4, * s2 = s1 + n4;
            float * y = A.xa + (size_t) c * n;
            nm_q8_1 * yq = A.aq8 + (size_t) c * A.aqs;
            float4 * y4 = (float4 *) y;
            float ss = 0.0f;
            float4 v[2];   // the mixed values stay in registers (the second pass re-read 3 x E floats)
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int i = (int) threadIdx.x + k * T;
                if (i < n4) {
                    const float4 a = s0[i], c1 = s1[i], c2 = s2[i];
                    v[k].x = r0 * a.x + r1 * c1.x + r2 * c2.x; v[k].y = r0 * a.y + r1 * c1.y + r2 * c2.y;
                    v[k].z = r0 * a.z + r1 * c1.z + r2 * c2.z; v[k].w = r0 * a.w + r1 * c1.w + r2 * c2.w;
                    ss += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;
                }
            }
            ss = nm_sum(ss, sh);
            __syncthreads();
            const float sc = rsqrtf(ss / n + A.eps);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int i = (int) threadIdx.x + k * T;
                if (i < n4) {
                    const float4 wv = w4[i];
                    const float4 o = make_float4(v[k].x * sc * wv.x, v[k].y * sc * wv.y, v[k].z * sc * wv.z, v[k].w * sc * wv.w);
                    y4[i] = o;
                    nm_q8_store4(o, i, yq);
                }
            }
            __syncthreads();
        }
    }
    NM_TS(1);
    g9_code_pf_done(cpf);
    nm_grid_barrier(A.bar, tb, A.err, A.lim); tb += (unsigned) G;
    NM_TS(2);
    // ---- phase 1: shared expert up | router | latent down (a unit = a row group; every column of it in one pass)
    {
        const int n1 = A.n_shu + A.n_rt + A.n_ld;
        for (int unit = b; unit < n1; unit += G) {
            if (unit < A.n_shu) {
                nm_rg_mv_c<GGML_TYPE_Q8_0, NT>(A.shu.d + (size_t) unit * A.shu.rg, (const block_q8_1 *) A.aq8, A.aqs, A.shu.nsb, A.shu.rem,
                                               A.shu.Wt, S, wave, lane, red, dst, ybuf);
                if (wave == 0) {
                    for (int c = 0; c < nt; ++c) {
                        float v = A.clampv * tanhf(dst[c * 64 + lane] / A.clampv);
                        v = v > 0.0f ? v : 0.0f;
                        nm_q8_store(v * v, unit * 64 + lane, A.shq + (size_t) c * A.shqs);
                    }
                }
                __syncthreads();
            } else if (unit < A.n_shu + A.n_rt) {
                const int rg = unit - A.n_shu;
                if (A.gate16)
                    nm_rg_mvf_c<GGML_TYPE_BF16, NT>(A.gate16 + (size_t) rg * A.gate16_rg, A.gate_x, A.xbs, A.gate16_nsb, 0, 0, S, wave, lane, red,
                                                    dst, ybuf);
                else
                    nm_rg_mvf_c<GGML_TYPE_F32, NT>(A.gate.d + (size_t) rg * A.gate.rg, A.gate_x, A.xbs, A.gate.nsb, A.gate.rem, A.gate.Wt, S, wave,
                                                   lane, red, dst, ybuf);
                if (A.two) nm_xchg(A, dst, dst, 64 * nt, sq, 0, b);
                if (wave == 0)
                    for (int c = 0; c < nt; ++c) A.glat[(size_t) c * A.gs + rg * 64 + lane] = dst[c * 64 + lane];
                __syncthreads();
            } else {
                const int rg = unit - A.n_shu - A.n_rt;
                nm_rg_mv_c<GGML_TYPE_Q8_0, NT>(A.ld.d + (size_t) rg * A.ld.rg, (const block_q8_1 *) A.bq8 + (size_t) A.rank * (A.K1 / 32), A.aqs,
                                               A.ld.nsb, A.ld.rem, A.ld.Wt, S, wave, lane, red, dst, ybuf);
                if (A.two) nm_xchg(A, dst, dst, 64 * nt, sq, 0, b);
                if (wave == 0)
                    for (int c = 0; c < nt; ++c) A.glat[(size_t) c * A.gs + A.NE + rg * 64 + lane] = dst[c * 64 + lane];
                __syncthreads();
            }
        }
    }
    NM_TS(3);
    nm_grid_barrier(A.bar, tb, A.err, A.lim); tb += (unsigned) G;
    NM_TS(4);
    // ---- phase 2: the route (block 0) and the shared expert's down (the other blocks)
    if (b == 0) {
        for (int c = 0; c < nt; ++c) {
            const float * gl = A.glat + (size_t) c * A.gs;
            if (c == 0 && A.dbg)   // the debug dump reads these, glat is reused by phase 4's tail
                for (int i = threadIdx.x; i < A.NE + A.L; i += T) A.ou[i] = gl[i];
            nm_route_sel(gl, A.bias, A.ids + (size_t) c * A.idss, A.wts + (size_t) c * A.wtss, A.NE, A.NZ, A.wscale, A.bias_on_logits, red);
            nm_route_q8(gl + A.NE, A.lat8 + (size_t) c * A.lat8s, A.L);
        }
        NM_TS(16);
        NM_TS(24);
    } else {
        for (int rg = b - 1; rg < A.n_shd; rg += G - 1) {
            nm_rg_mv_c<GGML_TYPE_Q8_0, NT>(A.shd.d + (size_t) rg * A.shd.rg, (const block_q8_1 *) A.shq, A.shqs, A.shd.nsb, A.shd.rem,
                                           A.shd.Wt, S, wave, lane, red, dst, ybuf);
            if (wave == 0) {
                const int row = rg * 64 + lane;
                if (row < A.E)
                    for (int c = 0; c < nt; ++c) A.ou[(size_t) c * A.ous + A.E + row] = dst[c * 64 + lane];
            }
            __syncthreads();
        }
        NM_TS(17);
    }
    NM_TS(5);
    nm_grid_barrier(A.bar, tb, A.err, A.lim); tb += (unsigned) G;
    NM_TS(6);
    // ---- phase 3: the routed experts' up + relu^2 + q8_1 (a wave a row group: 320 of them, 448 wave slots)
    {
        const int urg = A.FR / 64, n1 = A.NZ * urg, n = nt * n1, nw = (A.L / 32) * 9;   // the full latent, not this rank's K half
        for (int c = 0; c < nt; ++c)
            for (int i = threadIdx.x; i < nw; i += T)
                ((int *) ybuf)[c * nw + i] = ((const int *) (A.lat8 + (size_t) c * A.lat8s))[i];
        __syncthreads();
        const block_q8_1 * ysh = (const block_q8_1 *) ybuf;
        for (int unit = wave * G + b; unit < n; unit += G * S) {
            const int c = unit / n1, u1 = unit % n1, z = u1 / urg, rg = u1 % urg;
            const int id = A.ids[(size_t) c * A.idss + z];
            const float v0 = nm_rg_mv1<GGML_TYPE_MXFP4>(A.xu.d + (size_t) id * A.xu.mat + (size_t) rg * A.xu.rg,
                                                        ysh + (size_t) c * (nw / 9), A.xu.nsb, A.xu.rem, A.xu.Wt, lane);
            float v = A.clampv * tanhf(v0 / A.clampv);
            v = v > 0.0f ? v : 0.0f;
            nm_q8_store(v * v, rg * 64 + lane, A.hq + (size_t) (c * A.NZ + z) * (A.FR / 32));
        }
    }
    NM_TS(7);
    nm_grid_barrier(A.bar, tb, A.err, A.lim); tb += (unsigned) G;
    NM_TS(8);
    // ---- phase 4: the routed experts' down. Each column's n = NZ * drg row groups do not divide the grid: the units
    // past the last full round (n % G) are split in half over the K dimension, the first half a block, the second a
    // block of the next group (their partials meet in block 0's phase 5), so every block does n / G units and half a
    // block does one more. The split is a column's own (the nt = 1 schedule), so a column's sums are the decode's.
    {
        const int drg = A.L / 64, n1 = A.NZ * drg, nfull1 = n1 - n1 % G, ntail1 = n1 % G;
        const int nfull = nt * nfull1, ntail = nt * 2 * ntail1;
        const int nsb_h = A.xd.nsb >> 1;                      // the K split: nsb_h superblocks then the rest
        const int64_t ysb = (int64_t) G_MX * BPQ_MX;          // q8_1 blocks a superblock
        for (int unit = b; unit < nfull; unit += G) {
            const int c = unit / nfull1, u1 = unit % nfull1, z = u1 / drg, rg = u1 % drg;
            const int id = A.ids[(size_t) c * A.idss + z];
            nm_rg_mv<GGML_TYPE_MXFP4>(A.xd.d + (size_t) id * A.xd.mat + (size_t) rg * A.xd.rg,
                                      (const block_q8_1 *) A.hq + (size_t) (c * A.NZ + z) * (A.FR / 32), A.xd.nsb, A.xd.rem, A.xd.Wt, S, wave,
                                      lane, red, dst, ybuf);
            if (wave == 0) {
                const int row = rg * 64 + lane;
                if (row < A.L) A.dn[(size_t) (c * A.NZ + z) * A.L + row] = dst[lane];
            }
            __syncthreads();
        }
        for (int unit = b; unit < ntail; unit += G) {
            const int c = unit / (2 * ntail1), r = unit % (2 * ntail1);
            const bool second = r >= ntail1;
            const int u1 = nfull1 + (r % ntail1), z = u1 / drg, rg = u1 % drg;
            const int id = A.ids[(size_t) c * A.idss + z];
            const uint8_t * wb = A.xd.d + (size_t) id * A.xd.mat + (size_t) rg * A.xd.rg + (second ? (size_t) nsb_h * W_MX * 256 : 0);
            const block_q8_1 * yb = (const block_q8_1 *) A.hq + (size_t) (c * A.NZ + z) * (A.FR / 32) + (second ? (int64_t) nsb_h * ysb : 0);
            nm_rg_mv<GGML_TYPE_MXFP4>(wb, yb, second ? A.xd.nsb - nsb_h : nsb_h, second ? A.xd.rem : 0, A.xd.Wt, S, wave, lane, red, dst, ybuf);
            if (wave == 0) {
                const int row = rg * 64 + lane;
                if (row < A.L) {
                    if (second) A.glat[(size_t) (c * ntail1 + (r % ntail1)) * 64 + lane] = dst[lane];   // glat is free after phase 2
                    else A.dn[(size_t) (c * A.NZ + z) * A.L + row] = dst[lane];
                }
            }
            __syncthreads();
        }
    }
    NM_TS(9);
    nm_grid_barrier(A.bar, tb, A.err, A.lim); tb += (unsigned) G;
    NM_TS(10);
    // ---- phase 5+6 (blocks 0 .. nt-1, a column a block): the experts' weighted sum, the latent's exchange with the
    // peer (a flag a block: the column's latent in the kind-1 plane at c * L) and the routed rmsnorm + q8_1. One block
    // a column: with all of it in block 0 this was 18.5 us of a 184 us layer at nt = 2 (G9_NM_FTS). The arithmetic of a
    // column is unchanged (the same thread mapping, the same sums).
    if (b < nt) {
        const int c = b;
        float * latc = A.lat + (size_t) c * A.ls;
        float * mine = A.two ? A.mine + nm_xoff(1, sq + 1, 0) + (size_t) c * A.L : nullptr;
        const float * other = A.two ? A.other + nm_xoff(1, sq + 1, 0) + (size_t) c * A.L : nullptr;
        const int drg5 = A.L / 64, n5 = A.NZ * drg5, ntail5 = n5 % G;
        if (ntail5) {   // phase 4's split tail: the second halves met in glat
            for (int i = threadIdx.x; i < ntail5 * 64; i += T) {
                const int u = n5 - ntail5 + i / 64, z = u / drg5, rg = u % drg5, row = rg * 64 + (i % 64);
                if (row < A.L)
                    A.dn[(size_t) (c * A.NZ + z) * A.L + row] += A.glat[(size_t) (c * ntail5 + i / 64) * 64 + (i % 64)];
            }
            __syncthreads();
        }
        for (int j = threadIdx.x; j < A.L; j += T) {
            float s = 0.0f;
            for (int z = 0; z < A.NZ; ++z) s += A.wts[(size_t) c * A.wtss + z] * A.dn[(size_t) (c * A.NZ + z) * A.L + j];
            latc[j] = s;
        }
        if (A.two) {
            __syncthreads();
            nm_xchg_f4(mine, latc, A.L / 4);
            __threadfence_system();
            __syncthreads();
            if (threadIdx.x == 0) {
                __hip_atomic_store(A.fm + nm_xfoff(1, sq + 1, c), (int) (sq + 1), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                if (!A.xns) {
                    const int * fov = A.fo + nm_xfoff(1, sq + 1, c);
                    const unsigned long long t0 = wall_clock64();
                    while (__hip_atomic_load(fov, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - (int) (sq + 1) < 0) {
                        __builtin_amdgcn_s_sleep(2);
                        if (wall_clock64() - t0 > A.lim) { *(volatile int *) A.err = (int) (sq + 1); break; }
                    }
                }
            }
            __syncthreads();
            __threadfence_system();
            for (int i = threadIdx.x; i < A.L / 4; i += T) {
                const float4 o = ((const float4 *) other)[i];
                const float4 v = ((const float4 *) latc)[i];
                ((float4 *) latc)[i] = make_float4(v.x + o.x, v.y + o.y, v.z + o.z, v.w + o.w);
            }
            __syncthreads();   // the rmsnorm below reads latc as floats what this loop wrote as float4s
        }
        __shared__ float sh[8];
        nm_q8_1 * l8 = A.lat8 + (size_t) c * A.lat8s;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < A.L; i += T) { const float v = latc[i]; ss += v * v; }
        ss = nm_sum(ss, sh);
        __syncthreads();
        const float sc = rsqrtf(ss / A.L + A.eps);
        for (int i = threadIdx.x; i < A.L; i += T) {
            const float yi = latc[i] * sc * A.rnorm[i];
            latc[i] = yi;
            nm_q8_store(yi, i, l8);
        }
        __syncthreads();
    }
    NM_TS(11);
    nm_grid_barrier(A.bar, tb, A.err, A.lim); tb += (unsigned) G;
    NM_TS(12);
    // ---- phase 7: the latent up (this rank's K half) plus this rank's shared down, their sum exchanged with the
    // peer once (one flag a rank, the whole E floats a column in the block-0 plane), then the hyper-connection write
    {
        const int lrg = A.E / 64;
        float * mine = A.two ? A.mine + nm_xoff(2, sq + 2, 0) : nullptr;
        for (int rg = b; rg < lrg; rg += G) {
            nm_rg_mv_c<GGML_TYPE_Q8_0, NT>(A.lu.d + (size_t) rg * A.lu.rg, (const block_q8_1 *) A.lat8 + (size_t) A.rank * (A.KL / 32), A.lat8s,
                                           A.lu.nsb, A.lu.rem, A.lu.Wt, S, wave, lane, red, dst, ybuf);
            if (A.two) {
                if (wave == 0 && lane < 16) {
                    const int j4 = rg * 16 + lane;
                    for (int c = 0; c < nt; ++c) {
                        const float4 d = ((const float4 *) (dst + c * 64))[lane];
                        const float4 ou = ((const float4 *) (A.ou + (size_t) c * A.ous + A.E))[j4];
                        ((float4 *) (mine + (size_t) c * A.E))[j4] = make_float4(d.x + ou.x, d.y + ou.y, d.z + ou.z, d.w + ou.w);
                    }
                }
            } else if (wave == 0) {
                const int j = rg * 64 + lane;
                for (int c = 0; c < nt; ++c) {
                    const float u = dst[c * 64 + lane] + A.ou[(size_t) c * A.ous + A.E + j];
                    if (A.nohc) A.out_res[(size_t) c * A.E + j] += u;
                    else nm_hc_write_c(A, c, j, u);
                }
            }
            __syncthreads();
        }
        NM_TS(18);
        if (A.two) {
            __threadfence_system();
            nm_grid_barrier(A.bar, tb, A.err, A.lim); tb += (unsigned) G;
            NM_TS(19);
            if (b == 0 && threadIdx.x == 0) {
                __hip_atomic_store(A.fm + nm_xfoff(2, sq + 2, 0), (int) (sq + 2), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                if (!A.xns) {
                    const int * fov = A.fo + nm_xfoff(2, sq + 2, 0);
                    const unsigned long long t0 = wall_clock64();
                    while (__hip_atomic_load(fov, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - (int) (sq + 2) < 0) {
                        __builtin_amdgcn_s_sleep(2);
                        if (wall_clock64() - t0 > A.lim) { *(volatile int *) A.err = (int) (sq + 2); break; }
                    }
                }
            }
            nm_grid_barrier(A.bar, tb, A.err, A.lim); tb += (unsigned) G;
            NM_TS(20);
            const float * other = A.other + nm_xoff(2, sq + 2, 0);
            // mine is in the peer's VRAM (an uncached remote read: 12 KB read back cost 18 us), so the hc write takes
            // this rank's own value from dst (still in shared) and only reads the peer's plane, which is local.
            for (int rg = b; rg < lrg; rg += G) {
                if (wave == 0) {
                    const int j = rg * 64 + lane;
                    for (int c = 0; c < nt; ++c) {
                        const float u = (dst[c * 64 + lane] + A.ou[(size_t) c * A.ous + A.E + j]) + other[(size_t) c * A.E + j];
                        if (A.nohc) A.out_res[(size_t) c * A.E + j] += u;
                        else nm_hc_write_c(A, c, j, u);
                    }
                }
            }
        }
    }
    NM_TS(15);
#undef NM_TS
}

static void nm_launch_ffn(const NmFfnArgs & A, int nt, int G, size_t sm, hipStream_t s) {
    switch (nt) {
        case 1: k_nm_ffn<1><<<G, 512, sm, s>>>(A); break;
        case 2: k_nm_ffn<2><<<G, 512, sm, s>>>(A); break;
        case 3: k_nm_ffn<3><<<G, 512, sm, s>>>(A); break;
        case 4: k_nm_ffn<4><<<G, 512, sm, s>>>(A); break;
        case 5: k_nm_ffn<5><<<G, 512, sm, s>>>(A); break;
        case 6: k_nm_ffn<6><<<G, 512, sm, s>>>(A); break;
        case 7: k_nm_ffn<7><<<G, 512, sm, s>>>(A); break;
        case 8: k_nm_ffn<8><<<G, 512, sm, s>>>(A); break;
        default: throw std::runtime_error("nemochonk: fused MoE columns " + std::to_string(nt));
    }
}

// the mixer's output projection, its sum with the peer and the hyper-connection write in one launch: a row group a
// block (nm_rg_mv, the S waves split K), the pair's partials into the peer's plane (kind 2, its own sequence), one
// flag a rank, then `other` (local) + the hc write
struct NmWoArgs {
    const uint8_t * W; const block_q8_1 * y;
    int nsb, Wt, n_rg, N;
    size_t rg;
    float * out;
    float * mine; const float * other; int * fm; const int * fo;
    float * streams; const float * mix, * wr;
    int E, two;
    DInt seq;
    unsigned * bar; DInt target; int * err; unsigned long long lim;
};
static __device__ __forceinline__ void nm_hc_w(float * st, const float * mix, const float * wr, int E, int j, float u) {
    const float s0 = st[j], s1 = st[E + j], s2 = st[2 * E + j];
    st[j] = mix[0] * s0 + mix[1] * s1 + mix[2] * s2 + wr[0] * u;
    st[E + j] = mix[3] * s0 + mix[4] * s1 + mix[5] * s2 + wr[1] * u;
    st[2 * E + j] = mix[6] * s0 + mix[7] * s1 + mix[8] * s2 + wr[2] * u;
}
__global__ void __launch_bounds__(512) k_nm_wo_hc(const NmWoArgs A) {
    __shared__ int sh_step[2];
    nm_step_2(g_nm_step.bar, g_nm_step.xseq, sh_step);
    const unsigned tgt = (unsigned) A.target.get(sh_step[0]);
    const unsigned sq = (unsigned) A.seq.get(sh_step[1]);
    extern __shared__ float red[];
    const int S = (int) blockDim.x / 64, wave = (int) threadIdx.x / 64, lane = (int) threadIdx.x % 64, G = gridDim.x, b = blockIdx.x;
    float * dst = red + S * 64, * ybuf = dst + 64;
    const bool act = b < A.n_rg;   // the rows past the matrix's last row group do nothing (the grid may be wider)
    if (act) nm_rg_mv<GGML_TYPE_Q8_0>(A.W + (size_t) b * A.rg, A.y, A.nsb, 0, A.Wt, S, wave, lane, red, dst, ybuf);
    const int j = b * 64 + lane;
    if (!A.two) {
        if (act && wave == 0) {
            A.out[j] = dst[lane];
            nm_hc_w(A.streams, A.mix, A.wr, A.E, j, dst[lane]);
        }
        return;
    }
    float * mine = A.mine + nm_xoff(2, sq, 0);          // its own plane: the MoE blocks use kinds 0..2, a layer's
    const float * other = A.other + nm_xoff(2, sq, 0);  // numbers 5 a layer (the mixer's is +3), so they alternate
    if (act && wave == 0) mine[j] = dst[lane];
    __threadfence_system();
    nm_grid_barrier(A.bar, tgt, A.err, A.lim);
    if (b == 0 && threadIdx.x == 0) {
        __hip_atomic_store(A.fm + nm_xfoff(2, sq, 0), (int) sq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const int * fov = A.fo + nm_xfoff(2, sq, 0);
        const unsigned long long t0 = wall_clock64();
        while (__hip_atomic_load(fov, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - (int) sq < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > A.lim) { *(volatile int *) A.err = (int) sq; break; }
        }
    }
    nm_grid_barrier(A.bar, tgt + (unsigned) G, A.err, A.lim);
    if (act && wave == 0) {
        const float u = dst[lane] + other[j];
        A.out[j] = u;
        nm_hc_w(A.streams, A.mix, A.wr, A.E, j, u);
    }
}

// the GDP mixer's six small kernels in one launch: conv (all blocks) and the alpha/beta rows (a row a block) | barrier |
// the l2norm of q and k (a row a block) and the gates (a spare block) | barrier | the delta steps (a block a head) |
// barrier | the head norm, its silu gate and q8_1 (a block a head). The same arithmetic as k_nm_conv / k_nm_dot_rows /
// k_nm_l2norm / k_nm_gates / k_nm_gdp / k_nm_gdn_norm, with the block 256 threads and the grid every block resident
struct NmGdpArgs {
    float * ksv; // N1: the verify's saved inputs of the column ([E] xa, [D] pre-conv qkv), col * kss into ksav; nullptr
                 // outside the verify. Written here, not by a copy: the column is the card's step value, a recorded
                 // graph's nodes cannot carry it
    float * qkv, * conv_st; const float * conv_w;
    const float * xa, * W0, * W1, * dtb, * sa, * wnorm, * gatev;
    float * ga, * gb, * gg, * ssm, * gdp;
    nm_q8_1 * gdp8;
    int E, H, H3, DL, VG, SR, D;
    int xas, qkvs, gas, gbs, ggs, gdps, gq8s, gates, kss;   // N1: per-column strides (floats; gq8s: q8_1 blocks)
    int nostate;   // N6b: the verify's pass leaves the recurrent state (ssm, conv window) where it was: commit(a) writes
                   // the accepted prefix's from the saved rows, so no snapshot and no rewind are needed
    float eps, dmin, scale;
    unsigned * bar; DInt target; int * err; unsigned long long lim;
};
// N1: NT columns (1: decode; NT = the verify's columns). Every phase loops over the columns in the same barrier
// skeleton; the recurrence keeps m[NC] in registers across the columns (a column's state advance is the previous
// column's), the conv window advances a column a step in the same thread, and every column's arithmetic is the one
// column's (the mixer's own lane order, the same float order).
template <int NT>
__global__ void __launch_bounds__(256) k_nm_gdp_mix(const NmGdpArgs A) {
    __shared__ int sh_step[2];
    nm_step_2(g_nm_step.bar, g_nm_step.col, sh_step);
    const unsigned tgt = (unsigned) A.target.get(sh_step[0]);
    const int col0 = sh_step[1];   // NT == 1: the column the step carries (the per-column verify); NT > 1: the loop's c
    __shared__ float sh[8];
    const int b = blockIdx.x, G = gridDim.x, t = threadIdx.x, T = (int) blockDim.x;
    const int n_dr = A.H + A.SR * A.H;
    if (A.ksv)   // the columns' xa rows (the commit's inputs)
        for (int c = 0; c < NT; ++c) {
            const float * xac = A.xa + (size_t) c * A.xas;
            float * ks = A.ksv + (size_t) (NT == 1 ? col0 : c) * (size_t) A.kss;
            for (int i = b * T + t; i < A.E; i += G * T) ks[i] = xac[i];
        }
    for (int k = b * T + t; k < A.D; k += G * T) {   // conv: the window in registers over the columns
        float * s = A.conv_st + (size_t) k * 3;
        float s0 = s[0], s1 = s[1], s2 = s[2];
        for (int c = 0; c < NT; ++c) {
            float * qc = A.qkv + (size_t) c * A.qkvs;
            const float xc = qc[k];
            if (A.ksv) A.ksv[(size_t) (NT == 1 ? col0 : c) * (size_t) A.kss + A.E + k] = xc;
            const float v = s0 * A.conv_w[k * 4] + s1 * A.conv_w[k * 4 + 1] + s2 * A.conv_w[k * 4 + 2] + xc * A.conv_w[k * 4 + 3];
            qc[k] = v / (1.0f + expf(-v));
            s0 = s1; s1 = s2; s2 = xc;
        }
        if (!A.nostate) { s[0] = s0; s[1] = s1; s[2] = s2; }
    }
    if (b < n_dr) {   // alpha / beta rows on xa
        const float * wr = b < A.H ? A.W0 + (size_t) b * A.E : A.W1 + (size_t) (b - A.H) * A.E;
        float s[NT];
#pragma unroll
        for (int c = 0; c < NT; ++c) s[c] = 0.0f;
        for (int i = t; i < A.E; i += T) {
            const float wv = wr[i];
#pragma unroll
            for (int c = 0; c < NT; ++c) s[c] += wv * A.xa[(size_t) c * A.xas + i];
        }
#pragma unroll
        for (int c = 0; c < NT; ++c) {
            const float sv = nm_sum(s[c], sh);
            __syncthreads();
            if (t == 0) {
                if (b < A.H) A.ga[(size_t) c * A.gas + b] = sv;
                else A.gb[(size_t) c * A.gbs + (b - A.H)] = sv;
            }
        }
    }
    nm_grid_barrier(A.bar, tgt, A.err, A.lim);
    if (b < n_dr) {   // l2norm of q (0..H-1) and k (H..n_dr-1)
        for (int c = 0; c < NT; ++c) {
            float * xr = b < A.H ? A.qkv + (size_t) c * A.qkvs + (size_t) b * A.DL
                                 : A.qkv + (size_t) c * A.qkvs + (size_t) A.H * A.DL + (size_t) (b - A.H) * A.DL;
            float s = 0.0f;
            for (int i = t; i < A.DL; i += T) s += xr[i] * xr[i];
            s = nm_sum(s, sh);
            __syncthreads();
            const float sc = rsqrtf(s / A.DL + 1e-6f / A.DL) * rsqrtf((float) A.DL);
            for (int i = t; i < A.DL; i += T) xr[i] *= sc;
        }
    }
    if (b == n_dr) {   // g = softplus(alpha + dt) * a, beta = sigmoid(beta)
        for (int c = 0; c < NT; ++c) {
            const float * gac = A.ga + (size_t) c * A.gas;
            float * gbc = A.gb + (size_t) c * A.gbs, * ggc = A.gg + (size_t) c * A.ggs;
            if (t < A.H) {
                const float x = gac[t] + A.dtb[t];
                const float sp = x > 20.0f ? x : log1pf(expf(x));
                float gg = sp * A.sa[t];
                if (A.dmin < 0.0f) gg = fminf(fmaxf(gg, A.dmin), 0.0f);
                ggc[t] = gg;
            }
            for (int j = t; j < A.H3; j += T) gbc[j] = 1.0f / (1.0f + expf(-gbc[j]));
        }
    }
    nm_grid_barrier(A.bar, tgt + (unsigned) G, A.err, A.lim);
    if (b < A.H) {   // the delta steps, a block a head: the state stays in registers over the columns
        constexpr int NC = 32;   // DL / 4
        const int h = b, j = t >> 2, sub = t & 3;
        float * row = A.ssm + ((size_t) h * 64 + j) * A.DL + sub * NC;
        float m[NC];
#pragma unroll
        for (int i = 0; i < NC; ++i) m[i] = row[i];
        for (int c = 0; c < NT; ++c) {
            const float * qc = A.qkv + (size_t) c * A.qkvs;
            const float * q = qc, * k = qc + (size_t) A.H * A.DL, * v = qc + (size_t) A.H * A.DL * (1 + A.SR);
            const float eg = expf(A.gg[(size_t) c * A.ggs + h]);
            const float * gbc = A.gb + (size_t) c * A.gbs;
            for (int step = 0; step < A.SR; ++step) {
                const float dec = step == 0 ? eg : 1.0f;
                const float * ks = k + ((size_t) step * A.H + h) * A.DL + sub * NC;
                float kv[NC];
#pragma unroll
                for (int i = 0; i < NC; ++i) kv[i] = ks[i];
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < NC; ++i) dot += m[i] * kv[i];
                dot += __shfl_xor(dot, 1, 64); dot += __shfl_xor(dot, 2, 64);
                const float vv = v[((size_t) step * A.H + h) * 64 + j];
                const float delta = (vv - dec * dot) * gbc[step * A.H + h];
#pragma unroll
                for (int i = 0; i < NC; ++i) m[i] = dec * m[i] + kv[i] * delta;
            }
            const float * qh = q + (size_t) h * A.DL + sub * NC;
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < NC; ++i) acc += m[i] * qh[i];
            acc += __shfl_xor(acc, 1, 64); acc += __shfl_xor(acc, 2, 64);
            if (sub == 0) A.gdp[(size_t) c * A.gdps + h * 64 + j] = acc * A.scale;
        }
        if (!A.nostate) {
#pragma unroll
            for (int i = 0; i < NC; ++i) row[i] = m[i];
        }
    }
    nm_grid_barrier(A.bar, tgt + 2u * (unsigned) G, A.err, A.lim);
    if (b < A.H) {   // y = out * silu(gate), the per-head rms * norm, and its q8_1
        for (int c = 0; c < NT; ++c) {
            float * xr = A.gdp + (size_t) c * A.gdps + (size_t) b * A.VG;
            const float * gt = A.gatev + (size_t) c * A.gates + (size_t) b * A.VG;
            float y = 0.0f, s = 0.0f;
            if (t < A.VG) {
                const float gv = gt[t];
                y = xr[t] * (gv / (1.0f + expf(-gv)));
                s = y * y;
            }
            s = nm_sum(s, sh);
            __syncthreads();
            if (t < A.VG) {
                const float v = y * rsqrtf(s / A.VG + A.eps) * A.wnorm[(size_t) b * A.VG + t];
                xr[t] = v;
                nm_q8_store(v, (int64_t) b * A.VG + t, A.gdp8 + (size_t) c * A.gq8s);
            }
        }
    }
}


static void nm_launch_gdp_mix(const NmGdpArgs & A, int nt, int G, hipStream_t s) {
    switch (nt) {
        case 1: k_nm_gdp_mix<1><<<G, 256, 0, s>>>(A); break;
        case 2: k_nm_gdp_mix<2><<<G, 256, 0, s>>>(A); break;
        case 3: k_nm_gdp_mix<3><<<G, 256, 0, s>>>(A); break;
        case 4: k_nm_gdp_mix<4><<<G, 256, 0, s>>>(A); break;
        case 5: k_nm_gdp_mix<5><<<G, 256, 0, s>>>(A); break;
        case 6: k_nm_gdp_mix<6><<<G, 256, 0, s>>>(A); break;
        case 7: k_nm_gdp_mix<7><<<G, 256, 0, s>>>(A); break;
        case 8: k_nm_gdp_mix<8><<<G, 256, 0, s>>>(A); break;
        default: throw std::runtime_error("nemochonk: gdp mixer columns " + std::to_string(nt));
    }
}

// host: the card's CU count (cached), the fused kernel's deadline (2 s in wall clocks)
static int nm_cu(int dev) {
    static int cu[64] = {};
    if (dev < 0 || dev >= 64) return 0;
    if (!cu[dev]) {
        int c = 0;
        if (hipDeviceGetAttribute(&c, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) { (void) hipGetLastError(); c = 0; }
        cu[dev] = c > 0 ? c : 0;
    }
    return cu[dev];
}
static unsigned long long nm_lim2(int dev) {
    static unsigned long long l[64] = {};
    if (dev < 0 || dev >= 64) return 0;
    if (!l[dev]) {
        int khz = 0;
        G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev));
        l[dev] = (unsigned long long) (khz > 0 ? khz : 100000) * 1000ull * 2ull;
    }
    return l[dev];
}

// G4: the router's fp32 rows copied to BF16 once per (slot, layer): half the bytes k_nm_ffn phase 1 reads (Qwen4's
// k_bf16_pack; a rounding copy here, the router's fp32 values are not BF16-exact). A v4 F32 superblock is 32 floats
// and a v4 BF16 one 64 values: the same 32 dwords and 8192 bytes, so the quads map 2:1. G9_NM_RB16=0: no copies (the
// fused kernel reads the fp32 rows).
static bool nm_rb16_on() { static const bool on = !getenv("G9_NM_RB16") || atoi(getenv("G9_NM_RB16")) != 0; return on; }
static int nm_fts_pos() { static const char * e = getenv("G9_NM_FTS"); static const int v = e && *e ? atoi(e) : -1; return v; }
static bool nm_fts_on() { return nm_fts_pos() >= 0; }
static __device__ __forceinline__ uint32_t nm_bf16x2(float a, float b) {
    uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b);
    if ((ua & 0x7F800000u) != 0x7F800000u) ua += 0x7FFFu + ((ua >> 16) & 1u);
    if ((ub & 0x7F800000u) != 0x7F800000u) ub += 0x7FFFu + ((ub >> 16) & 1u);
    return (ua >> 16) | ((ub >> 16) << 16);
}
__global__ void __launch_bounds__(256) k_nm_rbf16(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst, int nb32) {
    const int rg = blockIdx.x, lane = threadIdx.x & 63, wv = threadIdx.x >> 6, nb16 = nb32 / 2;
    const uint8_t * s = src + (size_t) rg * (size_t) nb32 * 8192;
    uint8_t * d = dst + (size_t) rg * (size_t) nb16 * 8192;
    for (int jb = wv; jb < nb16; jb += 4)
        for (int h = 0; h < 8; ++h) {   // bf16 quad h: 0..3 from fp32 superblock 2 jb, 4..7 from 2 jb + 1
            const int sb = 2 * jb + (h >> 2), q0 = (h & 3) * 2;
            const uint8_t * p = s + (size_t) sb * 8192 + (size_t) lane * 16;
            const uint4 a = *(const uint4 *) (p + (size_t) q0 * 1024), b = *(const uint4 *) (p + (size_t) (q0 + 1) * 1024);
            uint4 o;
            o.x = nm_bf16x2(__uint_as_float(a.x), __uint_as_float(a.y));
            o.y = nm_bf16x2(__uint_as_float(a.z), __uint_as_float(a.w));
            o.z = nm_bf16x2(__uint_as_float(b.x), __uint_as_float(b.y));
            o.w = nm_bf16x2(__uint_as_float(b.z), __uint_as_float(b.w));
            *(uint4 *) (d + (size_t) jb * 8192 + (size_t) h * 1024 + (size_t) lane * 16) = o;
        }
}

// a slot's live buffers in allocation order (one list for the constructor and the destructor)
static std::vector<DevBuf *> nm_live_regs(NmLive & v) {
    return {&v.streams_, &v.xa_, &v.xb_, &v.aq8_, &v.bq8_, &v.out_, &v.qk_, &v.ao_, &v.ao8_, &v.kd_, &v.vd_, &v.qkv_, &v.galpha_, &v.gbeta_, &v.gg_,
            &v.gdp_, &v.gdp8_, &v.mid_, &v.mid8_, &v.sh_, &v.part_, &v.ou2_, &v.bar_, &v.lat_, &v.lat8_, &v.up10_, &v.up10_8_, &v.dn10_, &v.glat_,
            &v.moe_logits_, &v.moe_ids_, &v.moe_w_, &v.embd_d_, &v.xf_, &v.xf8_, &v.logits_, &v.tkv_, &v.tki_,
            &v.idxk1_, &v.idxqn_, &v.idxqn8_, &v.idxq_, &v.idxw_, &v.idxs_, &v.idxsel_, &v.idxpart_};
}

static thread_local NmLive * nm_tl_live = nullptr;   // this thread's slot

NmLive & Nemochonk::LV() const { return *nm_tl_live; }

// a server thread (an HTTP request thread) has not run a pass yet: its live pointer is unset, and a caller syncing the
// model's stream before the first prefill needs a valid one (the first slot's)
hipStream_t Nemochonk::stream() const { return nm_tl_live ? nm_tl_live->st_ : live_[0].st_; }

void Nemochonk::set_live(int si) {
    if (nm_tl_live == &live_[si]) return;
    nm_tl_live = &live_[si];
    G9_CK(hipSetDevice(live_[si].dev_));
}

// set_live without the early return: a thread that has worked on another card since (the hops, the draft's loop over the
// home side's ranks) has the wrong card current while its live slot still names this one
void Nemochonk::nm_live(int si) {
    set_live(si);
    G9_CK(hipSetDevice(live_[si].dev_));
}

// ------------------------------------------------------------------ construction

Nemochonk::Nemochonk(const GGUFFile & f, const NemochonkConfig & c, const NemochonkOptions & o) : f_(f), c_(c), o_(o) {
    int nd = 1;
    G9_CK(hipGetDeviceCount(&nd));
    std::vector<std::vector<int>> sides;   // a side: one card, or a pair
    {
        const char * sp = getenv("G9_SPLIT");
        if (sp && *sp) {
            const std::string str(sp);
            const size_t colon = str.find(':');
            auto ints = [&](const std::string & t, const char * err) {
                std::vector<int> v;
                if (t.empty() || t.find_first_not_of("0123456789,") != std::string::npos)
                    throw std::runtime_error(std::string("G9_SPLIT=") + sp + ": " + err);
                for (size_t p = 0;;) {
                    const size_t q = t.find(',', p);
                    v.push_back(std::stoi(t.substr(p, q == std::string::npos ? std::string::npos : q - p)));
                    if (q == std::string::npos) break;
                    p = q + 1;
                }
                return v;
            };
            const std::string ds = colon == std::string::npos ? str : str.substr(0, colon);
            if (ds.find(';') == std::string::npos) {   // d0,d1,d2: the layer split, a card a side
                for (const int d : ints(ds, "not a card list")) sides.push_back({d});
            } else {                                   // d0,d1;e0,e1: the hybrid, a pair a side
                for (size_t p = 0;;) {
                    const size_t q = ds.find(';', p);
                    sides.push_back(ints(ds.substr(p, q == std::string::npos ? std::string::npos : q - p), "not a card list"));
                    if (q == std::string::npos) break;
                    p = q + 1;
                }
            }
            if (colon != std::string::npos && colon + 1 < str.size()) cuts_ = ints(str.substr(colon + 1), "not a cut list");
        } else {
            int d = 0;
            G9_CK(hipGetDevice(&d));
            sides.push_back({d});
        }
        NG_ = (int) sides[0].size();
        if (NG_ > 2) throw std::runtime_error(std::string("G9_SPLIT=") + sp + ": a side is one card (d) or a pair (d0,d1)");
        for (const auto & s : sides)
            if ((int) s.size() != NG_)
                throw std::runtime_error(std::string("G9_SPLIT=") + sp + ": every side must hold the same number of cards");
        paired_ = NG_ == 2;
        std::vector<int> seen;
        for (const auto & s : sides)
            for (int d : s) {
                if (d < 0 || d >= nd) throw std::runtime_error(std::string("G9_SPLIT=") + sp + ": no card " + std::to_string(d));
                if (std::find(seen.begin(), seen.end(), d) != seen.end())
                    throw std::runtime_error(std::string("G9_SPLIT=") + sp + ": a card twice (" + std::to_string(d) + ")");
                seen.push_back(d);
            }
        if ((int) cuts_.size() != (int) sides.size() - 1)
            throw std::runtime_error(std::string("G9_SPLIT=") + sp + ": " + std::to_string(sides.size()) + " sides need " +
                                     std::to_string(sides.size() - 1) + " cut(s): G9_SPLIT=d0,d1,...:K0,... or d0,d1;e0,e1:...");
        for (size_t i = 0; i < cuts_.size(); ++i)
            if (cuts_[i] < 1 || cuts_[i] >= c_.n_layer || (i && cuts_[i] <= cuts_[i - 1]))
                throw std::runtime_error(std::string("G9_SPLIT=") + sp + ": the cuts must rise within 1 .. " + std::to_string(c_.n_layer - 1));
    }
    nside_ = (int) sides.size();
    if (nside_ < 1) throw std::runtime_error("nemochonk: no side");
    slots_.resize((size_t) nside_ * NG_);
    for (int s = 0; s < nside_; ++s)
        for (int r = 0; r < NG_; ++r) {
            NmSlot & T = slots_[slot_of(s, r)];
            T.dev = sides[s][r]; T.side = s; T.rank = r;
        }
    E_ = c_.n_embd; Hq_ = c_.n_head; HD_ = c_.head_dim; G_ = c_.ssm_groups; VG_ = c_.v_head(); SR_ = c_.ssm_r; DL_ = c_.ssm_state;
    FD_ = c_.n_ff_exp.size() ? *std::max_element(c_.n_ff_exp.begin(), c_.n_ff_exp.end()) : 0;
    if (DL_ != 128) throw std::runtime_error("nemochonk: ssm state " + std::to_string(DL_) + " (the delta net kernel is for 128)");
    if (c_.n_expert > 512) throw std::runtime_error("nemochonk: more than 512 experts");
    if (c_.hc != 3) throw std::runtime_error("nemochonk: hyper-connection streams != 3");
    if (HD_ != 256) throw std::runtime_error("nemochonk: head_dim " + std::to_string(HD_) + " (the attention kernel is for 256)");
    HR_ = G_ / NG_; HQR_ = Hq_ / NG_;
    if (G_ % NG_ || Hq_ % NG_) throw std::runtime_error("nemochonk: the hybrid needs an even head / group count");
    ID_ = c_.idx_dim; IH_ = c_.idx_heads; ITK_ = c_.idx_topk;
    // the lightning indexer runs when the context can pass its selection width; at or below idx_topk the selection is
    // every key and the dense kernels are the whole path (bit for bit)
    idx_on_ = ITK_ > 0 && ID_ == NM_ID && IH_ == NM_IH && o_.n_ctx > ITK_ && (!getenv("G9_NM_IDX") || atoi(getenv("G9_NM_IDX")) != 0) &&
              !getenv("G9_NM_NOIDX");
    if (paired_) {
        comms_.reserve(nside_);
        for (int s = 0; s < nside_; ++s) {
            comms_.push_back(std::make_unique<NmComm>(sides[s][0], sides[s][1]));
            for (int r = 0; r < 2; ++r) slots_[slot_of(s, r)].comm = comms_.back().get();
        }
    }
    fprintf(stderr, "nm: %s split: %d side(s)%s:", paired_ ? "hybrid" : "layer", nside_, paired_ ? ", a pair each" : "");
    for (int s = 0; s < nside_; ++s) {
        const int l0 = s ? cuts_[s - 1] : 0, l1 = (s < nside_ - 1 ? cuts_[s] : c_.n_layer) - 1;
        fprintf(stderr, " layers %d-%d on", l0, l1);
        for (int r = 0; r < NG_; ++r) fprintf(stderr, " %d%s", sides[s][r], r + 1 == NG_ ? (s + 1 == nside_ ? " (and the head)\n" : ",") : "+");
    }
    emb_ = &f.at("token_embd.weight");
    // the weights: a slot holds its side's layers (globals on the home side), its half under the hybrid
    for (int s = 0; s < nside_; ++s)
        for (int r = 0; r < NG_; ++r) {
            NmSlot & T = slots_[slot_of(s, r)];
            G9_CK(hipSetDevice(T.dev));
            const bool home = s == home_side();
            std::function<TensorSlice(const TensorInfo &)> sl;
            if (paired_) sl = [&](const TensorInfo & t) { return nm_tslice(c_, t); };
            T.w.load(f, nemochonk_is_mat,
                     [&](const TensorInfo & t) {
                         if (t.name == "token_embd.weight") return true;   // looked up on the host
                         if (t.name.rfind("blk.", 0) != 0) return !home;   // the head's globals live on the home side
                         return side_of_layer(std::stoi(t.name.substr(4))) != s;
                     },
                     true, sl, r);
        }
    if (idx_on_) {   // the indexer's tensors on every attention layer, else the context stays dense-limited
        for (int il = 0; il < c_.n_layer && idx_on_; ++il) {
            if (c_.is_recr[il]) continue;
            const Weights & w = slots_[slot_of(side_of_layer(il), 0)].w;
            const std::string bp = "blk." + std::to_string(il) + ".indexer.";
            if (!w.find_mat(bp + "attn_k.weight") || !w.find_mat(bp + "attn_q_b.weight") || !w.find_mat(bp + "proj.weight") ||
                !w.find_vec(bp + "k_norm.weight") || !w.find_vec(bp + "q_norm.weight")) {
                fprintf(stderr, "nm: layer %d has no indexer tensors: attention stays dense (context <= %d)\n", il, ITK_);
                idx_on_ = false;
            }
        }
    }
    // the scratch: a slot's live state, its own stream, pinned stage and buffers on its card
    G9_CK(hipSetDevice(slots_[0].dev));
    {
        const int E = E_, NZ = c_.n_expert_used;
        const int mff = std::max(12288, FD_) / NG_, mff_e = std::max(FD_, 1) / NG_;
        const int K = NM_MTP_K;   // N1: the buffers hold the verify's columns (a column a row)
        const int64_t sz[] = {   // in nm_live_regs's order
            (int64_t) K * 3 * E * 4, (int64_t) K * E * 4, (int64_t) K * E * 4, (int64_t) K * (int64_t) q8_bytes(E), (int64_t) K * (int64_t) q8_bytes(E),
            (int64_t) K * E * 4,
            (int64_t) K * HQR_ * HD_ * 4, (int64_t) K * HQR_ * HD_ * 4, (int64_t) K * (int64_t) q8_bytes((int64_t) HQR_ * HD_), (int64_t) K * HD_ * 4,
            (int64_t) K * HD_ * 4,
            (int64_t) K * conv_dim_r() * 4, (int64_t) K * HR_ * 4, (int64_t) K * HR_ * SR_ * 4, (int64_t) K * HR_ * 4,
            (int64_t) K * HR_ * VG_ * 4, (int64_t) K * (int64_t) q8_bytes((int64_t) HR_ * VG_), (int64_t) K * mff * 4, (int64_t) K * (int64_t) q8_bytes(mff),
            (int64_t) E * 4,
            (int64_t) 16 * mff * 4,      // split-K partials: at most 16 rows of the widest matvec
            (int64_t) K * 2 * E * 4,     // a MoE block's two partial outputs (routed, shared)
            64,                          // the fused expert kernel's grid-barrier counter and error flag
            (int64_t) K * c_.moe_latent * 4, (int64_t) K * (int64_t) q8_bytes(c_.moe_latent),
            (int64_t) std::max(NZ, 1) * mff_e * 4, (int64_t) K * std::max(NZ, 1) * (int64_t) q8_bytes(mff_e),
            (int64_t) K * std::max(NZ, 1) * c_.moe_latent * 4,
            (int64_t) K * (c_.n_expert + c_.moe_latent) * 4,
            (int64_t) std::max(c_.n_expert, 1) * 4, (int64_t) std::max(std::max(c_.n_expert, 1), K * std::max(NZ, 1)) * 4,
            (int64_t) K * std::max(NZ, 1) * 4,
            (int64_t) K * E * 4, (int64_t) NM_MTP_K * E * 4, (int64_t) NM_MTP_K * (int64_t) q8_bytes(E),
            (int64_t) NM_MTP_K * (int64_t) ((c_.n_vocab / NG_ + 64) * 4),
            (int64_t) ((c_.n_vocab / NG_ + 4095) / 4096 + 1) * 64 * 4,
            (int64_t) ((c_.n_vocab / NG_ + 4095) / 4096 + 1) * 64 * 4,   // the top-K candidates: values, ids
            // the indexer (NM_ID x NM_IH): the token's key, the normed query input and its q8_1, the query, the head
            // weights, the scores against n_ctx + 1 keys, the picks (NM_ITK + 1 ints a query)
            (int64_t) K * NM_ID * 4, (int64_t) K * E * 4, (int64_t) K * (int64_t) q8_bytes(E), (int64_t) K * NM_IH * NM_ID * 4,
            (int64_t) K * NM_IH * 4,
            (int64_t) K * (o_.n_ctx + 1) * 4, (int64_t) K * (c_.idx_topk + 1) * 4,
            (int64_t) K * HQR_ * NM_SEL_NS * (HD_ + 2) * 4};   // the decode selected attention's partials
        live_.resize(slots_.size());
        for (int si = 0; si < (int) slots_.size(); ++si) {
            NmSlot & T = slots_[si];
            NmLive & v = live_[si];
            G9_CK(hipSetDevice(T.dev));
            v.dev_ = T.dev; v.side_ = T.side; v.rank_ = T.rank;
            const std::vector<DevBuf *> reg = nm_live_regs(v);
            if (reg.size() != sizeof sz / sizeof sz[0]) throw std::runtime_error("nemochonk: live scratch list and sizes differ");
            for (size_t i = 0; i < reg.size(); ++i) reg[i]->alloc((size_t) sz[i]);
            G9_CK(hipHostMalloc((void **) &v.pin_, (size_t) NM_MTP_K * E * 4, hipHostMallocDefault));
            G9_CK(hipEventCreateWithFlags(&v.pin_ev_, hipEventDisableTiming));
            G9_CK(hipStreamCreateWithFlags(&v.st_, hipStreamNonBlocking));
            G9_CK(hipEventRecord(v.pin_ev_, v.st_));
            if (nside_ > 1) G9_CK(hipHostMalloc((void **) &v.xfer_, (size_t) (nside_ - 1) * NM_MTP_K * 3 * E * 4, hipHostMallocDefault));
        }
        G9_CK(hipHostMalloc((void **) &lpin_, (size_t) c_.n_vocab * 4, hipHostMallocDefault));
        dg_.resize(slots_.size());
        for (int si = 0; si < (int) slots_.size(); ++si) dg_[si].reset(new NmGraphs);   // G14: a card's decode graphs
        bar_base_.assign(slots_.size(), 0);
        xbase_.assign((size_t) nside_, 0);
        G9_CK(hipSetDevice(slots_[0].dev));
    }
    {   // the context's KV and indexer keys against the cards' free VRAM: say what fits before the allocator fails
        const size_t kvr = (size_t) o_.n_ctx + 1536, per = (size_t) HD_ * 4 + (idx_on_ ? (size_t) NM_ID * 2 : 0);
        const size_t margin = 768ull << 20;   // the chunk's scratch (NmPf) on top of the live buffers
        for (int s = 0; s < nside_; ++s) {
            int na = 0;
            for (int il = 0; il < c_.n_layer; ++il) if (side_of_layer(il) == s && !c_.is_recr[il]) ++na;
            if (!na) continue;
            const int dev = slots_[slot_of(s, 0)].dev;
            G9_CK(hipSetDevice(dev));
            size_t fr = 0, tot = 0;
            G9_CK(hipMemGetInfo(&fr, &tot));
            const size_t need = kvr * per * (size_t) na;
            if (need + margin > fr) {
                const size_t room = fr > margin ? fr - margin : 0;
                const long long fit = (long long) (room / (per * (size_t) na)) - 1536;
                throw std::runtime_error("nemochonk: --ctx " + std::to_string(o_.n_ctx) + " needs " + std::to_string(need >> 20) +
                                         " MB of KV + indexer keys a card (card " + std::to_string(dev) + " has " +
                                         std::to_string(fr >> 20) + " MB free): this split fits about " + std::to_string(std::max(fit, 0ll)) +
                                         " tokens");
            }
        }
    }
    // the per-layer state and the GDP vectors (its half of them under the hybrid)
    for (int si = 0; si < (int) slots_.size(); ++si) {
        NmSlot & T = slots_[si];
        G9_CK(hipSetDevice(T.dev));
        T.kvk.resize(c_.n_layer); T.kvv.resize(c_.n_layer); T.ssm.resize(c_.n_layer); T.convs.resize(c_.n_layer);
        T.idxk.resize(c_.n_layer);   // the MTP block below (and its draft layer's rows) resizes past n_layer
        T.rt.resize(c_.n_layer);
        T.gv.resize((size_t) c_.n_layer * 6);
        if (nm_fts_on()) T.tsb.alloc((size_t) c_.n_layer * 64 * 28 * 8);   // G16: k_nm_ffn phase ticks
        for (int il = 0; il < c_.n_layer; ++il) {
            if (side_of_layer(il) != T.side) continue;
            if (c_.n_ff_exp[il] && nm_rb16_on()) {   // G4: the router's BF16 copy (its fp32 rows stay for the fallback)
                const DevMat * Wg = T.w.find_mat("blk." + std::to_string(il) + ".ffn_gate_inp.weight");
                if (Wg && !Wg->L.row && Wg->L.type == GGML_TYPE_F32 && Wg->L.W == 32 && Wg->L.rem == 0 && Wg->L.nsb_full > 1 &&
                    Wg->L.nsb_full % 2 == 0) {
                    DevBuf & b = T.rt[il];
                    b.alloc((size_t) Wg->L.n_rg * (size_t) (Wg->L.nsb_full / 2) * 8192);
                    k_nm_rbf16<<<(unsigned) Wg->L.n_rg, 256, 0, live_[si].st_>>>(Wg->d, b.as<uint8_t>(), (int) Wg->L.nsb_full);
                    G9_CK(hipStreamSynchronize(live_[si].st_));
                }
            }
            if (!c_.is_recr[il]) {
                const size_t kvr = (size_t) o_.n_ctx + 1536;   // G1: the padded key tile reads past the context
                T.kvk[il].alloc(kvr * (size_t) HD_ * 2);
                T.kvv[il].alloc(kvr * (size_t) HD_ * 2);
                if (idx_on_) T.idxk[il].alloc(kvr * (size_t) NM_ID * 2);
                const hipStream_t st = live_[slot_of(T.side, T.rank)].st_;
                G9_CK(hipMemsetAsync(T.kvk[il].p, 0, T.kvk[il].n, st));
                G9_CK(hipMemsetAsync(T.kvv[il].p, 0, T.kvv[il].n, st));
                if (T.idxk[il].p) G9_CK(hipMemsetAsync(T.idxk[il].p, 0, T.idxk[il].n, st));
                continue;
            }
            T.ssm[il].alloc((size_t) HR_ * 64 * DL_ * 4);
            T.convs[il].alloc((size_t) conv_dim_r() * 3 * 4);
            // the GDP vectors of this rank: read the whole vector back, take the half, upload
            const std::string p = "blk." + std::to_string(il) + ".";
            auto put = [&](int k, const std::vector<float> & v) {
                DevBuf & b = T.gv[(size_t) il * 6 + k];
                b.alloc(v.size() * 4);
                G9_CK(hipMemcpy(b.p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
            };
            auto whole = [&](const char * n, size_t cnt, std::vector<float> & h) {
                const float * d = T.w.find_vec(p + n);
                if (!d) { fprintf(stderr, "nm: no vector %s%s (the GDP layer needs it)\n", p.c_str(), n); return false; }
                h.resize(cnt);
                G9_CK(hipMemcpy(h.data(), d, cnt * 4, hipMemcpyDeviceToHost));
                return true;
            };
            const int H = G_, h = HR_, r = T.rank, E = E_;
            std::vector<float> all, out;
            {   // conv: the rank's channels, [c][4]
                if (whole("ssm_conv1d.weight", (size_t) c_.conv_dim() * 4, all)) {
                    std::vector<int64_t> ch;
                    for (int i = 0; i < h * DL_; ++i) ch.push_back((int64_t) r * h * DL_ + i);
                    for (int st = 0; st < SR_; ++st)
                        for (int i = 0; i < h * DL_; ++i) ch.push_back((int64_t) H * DL_ + st * H * DL_ + r * h * DL_ + i);
                    for (int st = 0; st < SR_; ++st)
                        for (int i = 0; i < h * VG_; ++i)
                            ch.push_back((int64_t) H * DL_ * (1 + SR_) + st * H * VG_ + r * h * VG_ + i);
                    out.resize(ch.size() * 4);
                    for (size_t i = 0; i < ch.size(); ++i) memcpy(&out[i * 4], &all[(size_t) ch[i] * 4], 16);
                    put(0, out);
                }
            }
            {   // alpha: rows r*h .. r*h + h
                if (whole("ssm_alpha.weight", (size_t) E * H, all)) {
                    out.assign(all.begin() + (size_t) r * h * E, all.begin() + (size_t) (r + 1) * h * E);
                    put(1, out);
                }
            }
            {   // beta: rows step*H + r*h
                if (whole("ssm_beta.weight", (size_t) E * SR_ * H, all)) {
                    out.clear();
                    for (int st = 0; st < SR_; ++st) {
                        const float * a = &all[(size_t) (st * H + r * h) * E];
                        out.insert(out.end(), a, a + (size_t) h * E);
                    }
                    put(2, out);
                }
            }
            {   // dt bias, a: the rank's h entries
                if (whole("ssm_dt.bias", (size_t) H, all)) { out.assign(all.begin() + r * h, all.begin() + (r + 1) * h); put(3, out); }
                if (whole("ssm_a.weight", (size_t) H, all)) { out.assign(all.begin() + r * h, all.begin() + (r + 1) * h); put(4, out); }
            }
            {   // the per head norm: h * VG entries
                if (whole("ssm_norm.weight", (size_t) VG_ * H, all)) {
                    out.assign(all.begin() + (size_t) r * h * VG_, all.begin() + (size_t) (r + 1) * h * VG_);
                    put(5, out);
                }
            }
        }
    }
    // the MTP head: its draft layer blk.<n_layer> on the home side's cards, split as that side's own layers are. Its
    // token_embd / output matrices are the trunk's (the head file's copies are the same bytes), so only the block's
    // tensors are read; the layer's KV rows and indexer keys are its own (one attention layer's worth)
    if (!o_.mtp_path.empty()) {
        GGUFFile mf;
        mf.open(o_.mtp_path);
        const int il = c_.n_layer;
        if (mf.arch() != f_.arch()) throw std::runtime_error("nemochonk: MTP head " + o_.mtp_path + " is " + mf.arch() + ", the model is " + f_.arch());
        const std::string pre = "blk." + std::to_string(il) + ".";
        if (!mf.find(pre + "nextn.eh_proj.weight"))
            throw std::runtime_error("nemochonk: MTP head " + o_.mtp_path + " has no " + pre + "nextn.eh_proj.weight");
        mtp_w_.resize((size_t) NG_);
        mtp_b_.resize(slots_.size());
        const size_t kvr = (size_t) o_.n_ctx + 1536;
        for (int r = 0; r < NG_; ++r) {
            const int si = slot_of(home_side(), r);
            NmSlot & T = slots_[si];
            G9_CK(hipSetDevice(T.dev));
            std::function<TensorSlice(const TensorInfo &)> sl;
            if (paired_) sl = [&](const TensorInfo & t) { return nm_tslice(c_, t); };
            mtp_w_[(size_t) r].load(mf, nemochonk_is_mat, [&](const TensorInfo & t) { return t.name.rfind(pre, 0) != 0; }, true, sl, r);
            NmMtp & B = mtp_b_[si];
            B.e_.alloc((size_t) NM_MTP_K * E_ * 4); B.hh_.alloc((size_t) NM_MTP_K * E_ * 4);   // N4: n pairs rows
            B.eh_.alloc((size_t) NM_MTP_K * 2 * E_ * 4); B.eh8_.alloc((size_t) NM_MTP_K * q8_bytes((int64_t) 2 * E_));
            B.x_.alloc((size_t) NM_MTP_K * E_ * 4); B.res_.alloc((size_t) NM_MTP_K * E_ * 4);
            B.h_.alloc((size_t) E_ * 4); B.h8_.alloc(q8_bytes(E_));   // the last pair's row only (mtp_h, the head)
            B.ht_.alloc((size_t) E_ * 4); B.ht8_.alloc(q8_bytes(E_));
            B.hq_.alloc((size_t) NM_MTP_K * q8_bytes(E_)); B.vd_.alloc((size_t) NM_MTP_K * (size_t) (c_.n_vocab / NG_) * 4);
            G9_CK(hipHostMalloc((void **) &B.vh_, (size_t) NM_MTP_K * (size_t) (c_.n_vocab / NG_) * 4, hipHostMallocDefault));
            if (T.kvk.size() < (size_t) il + 1) { T.kvk.resize((size_t) il + 1); T.kvv.resize((size_t) il + 1); T.idxk.resize((size_t) il + 1); }
            T.kvk[il].alloc(kvr * (size_t) HD_ * 2);
            T.kvv[il].alloc(kvr * (size_t) HD_ * 2);
            if (idx_on_) T.idxk[il].alloc(kvr * (size_t) NM_ID * 2);
            const hipStream_t st = live_[si].st_;
            G9_CK(hipMemsetAsync(T.kvk[il].p, 0, T.kvk[il].n, st));
            G9_CK(hipMemsetAsync(T.kvv[il].p, 0, T.kvv[il].n, st));
            if (T.idxk[il].p) G9_CK(hipMemsetAsync(T.idxk[il].p, 0, T.idxk[il].n, st));
        }
        mtp_on_ = true;
        {   // G20: the deferred verify's saved inputs, every card its own GDP layers (the draft's weights are on the home
            // side only, these are not: the verify's chunk runs on all of them). N1 adds the decode-path verify's
            // snapshot (ssn/csn) and its ksav rows
            const size_t gsf = (size_t) NM_MTP_K * (2 * (size_t) conv_dim_r() + (size_t) HR_ + (size_t) SR_ * HR_);
            const size_t ksf = (size_t) NM_MTP_K * ((size_t) E_ + (size_t) conv_dim_r()) * 4;
            for (int si = 0; si < (int) slots_.size(); ++si) {
                NmSlot & T = slots_[si];
                T.ksav.resize(c_.n_layer);
                G9_CK(hipSetDevice(T.dev));
                for (int j = 0; j < c_.n_layer; ++j)
                    if (c_.is_recr[j] && side_of_layer(j) == T.side) T.ksav[j].alloc(ksf);
            }
            G9_CK(hipSetDevice(slots_[0].dev));
        }
        G9_CK(hipHostMalloc((void **) &lrows_, (size_t) NM_MTP_K * (size_t) c_.n_vocab * 4, hipHostMallocDefault));
        fprintf(stderr, "nm: MTP head %s: the draft layer blk.%d on cards", o_.mtp_path.c_str(), il);
        for (int r = 0; r < NG_; ++r) fprintf(stderr, " %d%s", slots_[slot_of(home_side(), r)].dev, r + 1 == NG_ ? "" : "+");
        fprintf(stderr, " (KV %.0f MB, indexer %.0f MB a card)\n", (double) (kvr * (size_t) HD_ * 2) * 2 / 1048576.0,
                idx_on_ ? (double) (kvr * (size_t) NM_ID * 2) / 1048576.0 : 0.0);
    }
    for (const NmLive & v : live_) { G9_CK(hipSetDevice(v.dev_)); G9_CK(hipStreamSynchronize(v.st_)); }
    G9_CK(hipSetDevice(slots_[0].dev));
    ffn_g_ = 64;   // the fused MoE kernel's grid: the least CU count of the slots, G9_NM_FFN_G caps it
    for (const NmSlot & T : slots_) { const int c = nm_cu(T.dev); ffn_g_ = std::min(ffn_g_, c > 0 ? c : 0); }
    if (const char * e = getenv("G9_NM_FFN_G")) if (*e) ffn_g_ = std::min(ffn_g_, std::max(1, atoi(e)));
    fprintf(stderr, "nm: n_ff %d %d %d %d / n_ff_exp %d %d / recr %d %d %d %d / hc %d\n", c_.n_ff[0], c_.n_ff[1], c_.n_ff[2], c_.n_ff[3],
            c_.n_ff_exp[0], c_.n_ff_exp[3], (int) c_.is_recr[0], (int) c_.is_recr[1], (int) c_.is_recr[2], (int) c_.is_recr[3], c_.hc);
    {   // the barrier counters must start at zero (hipMalloc memory is not)
        for (int si = 0; si < (int) slots_.size(); ++si) {
            G9_CK(hipSetDevice(slots_[si].dev));
            DevBuf & b = live_[si].bar_;
            G9_CK(hipMemset(b.p, 0, b.n));
        }
        G9_CK(hipDeviceSynchronize());
        G9_CK(hipSetDevice(slots_[0].dev));
    }
    bar_next_.assign(slots_.size(), 0);
    reset();
    if (!getenv("G9_NM_NOWARM")) nm_pf_warm();   // G1: the rocBLAS shape lookups at load, not in a chunk
}

Nemochonk::~Nemochonk() {
    const bool dt = getenv("G9_NM_MTP_TRACE") != nullptr;
    if (dt) fprintf(stderr, "nm dtor: start\n");
    G9_CK(hipDeviceSynchronize());
    if (getenv("G9_GRAPH_STAT")) {
        int cap = 0; long long rep = 0;
        for (auto & d : dg_) if (d) { cap += d->dg.captures(); rep += d->dg.replays(); }
        fprintf(stderr, "nm graphs: %d captured, %lld replays\n", cap, rep);
    }
    dg_.clear();
    for (int si = 0; si < (int) slots_.size(); ++si) {
        NmSlot & T = slots_[si];
        G9_CK(hipSetDevice(T.dev));
        NmLive & v = live_[si];
        for (DevBuf * b : nm_live_regs(v)) b->release();
        if (si < (int) mtp_b_.size()) {
            for (DevBuf * b : {&mtp_b_[si].e_, &mtp_b_[si].hh_, &mtp_b_[si].eh_, &mtp_b_[si].eh8_, &mtp_b_[si].x_, &mtp_b_[si].res_,
                               &mtp_b_[si].h_, &mtp_b_[si].h8_, &mtp_b_[si].ht_, &mtp_b_[si].ht8_, &mtp_b_[si].hr_,
                               &mtp_b_[si].hq_, &mtp_b_[si].vd_, &mtp_b_[si].emb_})
                b->release();
            if (mtp_b_[si].vh_) (void) hipHostFree(mtp_b_[si].vh_);
        }
        if (si == 0 && mtp_hrow_) (void) hipHostFree(mtp_hrow_);
        if (si < 2 && mtp_hrow_ev_[si]) (void) hipEventDestroy(mtp_hrow_ev_[si]);
        if (v.xfer_) (void) hipHostFree(v.xfer_);
        if (v.pin_) (void) hipHostFree(v.pin_);
        if (v.pin_ev_) (void) hipEventDestroy(v.pin_ev_);
        if (v.st_) (void) hipStreamDestroy(v.st_);
        for (size_t il = 0; il < T.kvk.size(); ++il) {
            T.kvk[il].release(); T.kvv[il].release(); T.ssm[il].release(); T.convs[il].release(); T.idxk[il].release();
        }
        for (auto & b : T.rt) b.release();
        for (auto & b : T.ksav) b.release();
        for (auto & b : T.ssn) b.release();
        for (auto & b : T.csn) b.release();
        T.tsb.release();
        for (auto & b : T.gv) b.release();
    }
    G9_CK(hipSetDevice(slots_[0].dev));
    if (lpin_) (void) hipHostFree(lpin_);
    if (lrows_) (void) hipHostFree(lrows_);
    if (dt) fprintf(stderr, "nm dtor: pinned freed\n");
    comms_.clear();
    if (dt) fprintf(stderr, "nm dtor: end\n");
}

// ------------------------------------------------------------------ the pass

// the recurrent state of a sequence: every card's GDP layers' ssm and conv state (CheckpointStore; a prefix reuse
// restores it and re-reads the tokens past it). The attention KV and the indexer keys are rows by position: those below
// the restored prefix are the same tokens' rows and need no copy.
std::vector<StateRegion> Nemochonk::state_regions() {
    std::vector<StateRegion> r;
    for (int si = 0; si < (int) slots_.size(); ++si) {
        const NmSlot & T = slots_[si];
        for (int il = 0; il < c_.n_layer; ++il) {
            if (!c_.is_recr[il] || side_of_layer(il) != T.side) continue;
            if (T.ssm[il].p) r.push_back({T.ssm[il].p, T.ssm[il].n, live_[si].st_});
            if (T.convs[il].p) r.push_back({T.convs[il].p, T.convs[il].n, live_[si].st_});
        }
    }
    return r;
}

void Nemochonk::set_n_past(int n) {
    if (n < 0 || n > o_.n_ctx) throw std::runtime_error("nemochonk: set_n_past " + std::to_string(n) + " outside 0 .. " + std::to_string(o_.n_ctx));
    n_past_ = n;
}

void Nemochonk::reset() {
    G9_CK(hipDeviceSynchronize());
    {   // the fused expert kernel's barrier counters go back to zero with the rest of the state
        for (int si = 0; si < (int) slots_.size(); ++si) {
            G9_CK(hipSetDevice(slots_[si].dev));
            DevBuf & b = live_[si].bar_;
            G9_CK(hipMemset(b.p, 0, b.n));
            bar_next_[si] = 0;
        }
        G9_CK(hipDeviceSynchronize());
    }
    for (auto & T : slots_) {
        G9_CK(hipSetDevice(T.dev));
        for (int il = 0; il < c_.n_layer; ++il) {
            if (side_of_layer(il) != T.side || !c_.is_recr[il]) continue;
            G9_CK(hipMemsetAsync(T.ssm[il].p, 0, T.ssm[il].n, 0));
            G9_CK(hipMemsetAsync(T.convs[il].p, 0, T.convs[il].n, 0));
        }
        G9_CK(hipDeviceSynchronize());
    }
    G9_CK(hipSetDevice(slots_[0].dev));
    n_past_ = 0;
    mtp_n_ = 0;   // the draft's KV rows are positional as the trunk's: none of the old sequence's are read past its start
}

static bool nm_nosum() { static const bool v = getenv("G9_NM_NOSUM") != nullptr; return v; }

// the mixer's output projection (a column cut of the pair: K is this rank's half) + the pair's sum + the hc write, one
// launch; false: the caller runs mv() (which sums and writes through sum_hc). xcap: x's row capacity (floats), the
// q8_1 rows xcap / 32 blocks apart; at nt > 1 the opt-in nm_rg_mv path is off (mv's own)
bool Nemochonk::mv_wo_hc(int il, const char * name, const float * x, void * xq, const char * hc_mix, const char * hc_wr, int xcap) {
    const DevMat & W = M(il, name);
    const int G = ffn_g_;
    const bool two = paired_ && !nm_nosum();
    // Opt-in (G9_NM_WOHC=1): the matvec here is nm_rg_mv's ggml vecdotq accumulation, not mv_fast's Fast<Q8_0>, and
    // over all 40 layers' output projections that rounding moves mean KLD 0.1002 -> 0.1196 (same top 96.08 -> 95.29)
    static const bool on = getenv("G9_NM_WOHC") && atoi(getenv("G9_NM_WOHC")) != 0;
    if (on && nm_nt_ == 1 && !nm_no_mv() && W.quant() && !W.L.row && W.L.type == GGML_TYPE_Q8_0 && W.L.N == E_ && W.L.rem == 0 &&
        W.L.nsb_full > 0 && W.L.n_rg == (E_ + 63) / 64 && W.L.n_rg <= G && G >= 2) {
        NmWoArgs A{};
        A.W = W.d; A.y = (const block_q8_1 *) xq; A.nsb = (int) W.L.nsb_full; A.Wt = W.L.W_tail; A.rg = W.L.rg_bytes;
        A.n_rg = (int) W.L.n_rg; A.N = (int) W.L.N;
        A.out = LV().out_.as<float>();
        A.streams = LV().streams_.as<float>(); A.mix = V(il, hc_mix); A.wr = V(il, hc_wr); A.E = E_;
        A.two = two ? 1 : 0;
        if (two) {
            NmComm & C = *S().comm;
            A.mine = C.xb[LV().rank_][LV().rank_]; A.other = C.xb[LV().rank_][LV().rank_ ^ 1];
            A.fm = C.xf[LV().rank_][LV().rank_]; A.fo = C.xf[LV().rank_][LV().rank_ ^ 1];
            A.seq = DInt::rel(5 * il + 3);   // a layer's numbers are 5*il + 0..3 (the MoE block's 0..2, the mixer's 3)
            A.bar = LV().bar_.as<unsigned>(); A.target = nm_off(bar_next_[cur_slot()] + (unsigned) G, bar_base_[cur_slot()]);
            A.err = (int *) LV().bar_.as<unsigned>() + 1; A.lim = nm_lim2(LV().dev_);
            bar_next_[cur_slot()] += 2u * (unsigned) G;
        }
        const int64_t yneed = (int64_t) (W.L.K / 32) * 9;
        const size_t sm = (size_t) (512 / 64 + 1) * 64 * sizeof(float) + (size_t) (yneed + 32) * 4;
        k_nm_wo_hc<<<G, 512, sm, LV().st_>>>(A);
        return true;
    }
    return mv(il, name, x, xq, LV().out_.as<float>(), true, hc_mix, hc_wr, xcap, E_);
}

bool Nemochonk::mv(int il, const char * name, const float * x, void * xq, float * out, bool do_reduce, const char * hc_mix,
                   const char * hc_wr, int xcap, int ocap) {
    if (nm_no_mv()) return false;
    const DevMat & W = M(il, name);
    const int64_t K = W.L.K;   // the columns this rank multiplies
    const int nt = nm_nt_;
    if (!xcap) xcap = (int) K;
    if (!ocap) ocap = (int) W.L.N;
    const int cut = paired_ ? nm_cut_kind(c_, il, name) : NM_MIRROR;
    const bool fuse = hc_mix && cut == NM_COLS && do_reduce && !nm_nosum() && W.L.N == E_;
    if (!W.quant()) {
        mv_f32(W, 0, x, xcap, out, ocap, nt, LV().st_);
        if (fuse) {
            if (ocap != (int) W.L.N) throw std::runtime_error("nemochonk: mv: hc sum needs contiguous rows");
            if (nt > 1) S().comm->sum_hc_nt(LV().rank_, out, (size_t) W.L.N, nt, LV().st_, LV().streams_.as<float>(), V(il, hc_mix), V(il, hc_wr));
            else S().comm->sum_hc(LV().rank_, out, (size_t) W.L.N, LV().st_, LV().streams_.as<float>(), V(il, hc_mix), V(il, hc_wr), E_);
            return true;
        }
        if (cut == NM_COLS && do_reduce && !nm_nosum()) {
            if (ocap != (int) W.L.N) throw std::runtime_error("nemochonk: mv: pair sum needs contiguous rows");
            if (nt > 1) S().comm->sum_nt(LV().rank_, out, (size_t) W.L.N, nt, LV().st_);
            else S().comm->sum(LV().rank_, out, (size_t) W.L.N, LV().st_);
        }
        return false;
    }
    if (!xq) {
        if (nt > 1) {
            for (int c = 0; c < nt; ++c)
                quantize_q8_1(x + (size_t) c * xcap, (char *) LV().aq8_.p + (size_t) c * q8_bytes(E_), K, 1, LV().st_);
        } else quantize_q8_1(x, (void *) LV().aq8_.p, K, 1, LV().st_);
        xq = LV().aq8_.p;
    }
    const int64_t ys = (nt > 1 ? xcap : (int) K) / QK8;   // q8_1 blocks a column (xcap = the q8 row's float capacity)
    const int ksd = mv_splits(W);   // few row groups (a pair's half): split K so the card is filled
    const int ks = nt > 1 ? 1 : ksd;
    const bool pair_sum = cut == NM_COLS && do_reduce && !nm_nosum();
    if (nt > 1 && ksd > 1) {
        // the columns keep decode's split-K (its small-N matrices: the indexer's key projection): the same kernel, ks and
        // combine a column, so a column's sums are the decode's -- the unsplit kernel rounds differently, and the
        // indexer's scores feed a top-k where one ULP can pick another key
        if (fuse || pair_sum) throw std::runtime_error("nemochonk: mv: pair sum needs contiguous rows");
        for (int c = 0; c < nt; ++c) {
            mv_q8(W, 0, (const char *) xq + (size_t) c * q8_bytes(xcap), K / QK8, LV().part_.as<float>(), W.L.N, 1, LV().st_, ksd,
                  W.L.N);
            k_nm_combine<<<((int) W.L.N + 255) / 256, 256, 0, LV().st_>>>(LV().part_.as<float>(), out + (size_t) c * ocap, ksd,
                                                                         (int) W.L.N);
        }
        return false;
    }
    if (ks > 1) {
        mv_q8(W, 0, xq, K / QK8, LV().part_.as<float>(), W.L.N, 1, LV().st_, ks, W.L.N);
        if (pair_sum && !fuse)   // the sum kernel combines the partials too (G8): one launch, not combine then sum
            S().comm->sum(LV().rank_, out, (size_t) W.L.N, LV().st_, LV().part_.as<float>(), ks);
        else
            k_nm_combine<<<((int) W.L.N + 255) / 256, 256, 0, LV().st_>>>(LV().part_.as<float>(), out, ks, (int) W.L.N);
    } else {
        mv_q8(W, 0, xq, ys, out, ocap, nt, LV().st_);
    }
    if (fuse) {
        if (ocap != (int) W.L.N) throw std::runtime_error("nemochonk: mv: hc sum needs contiguous rows");
        if (nt > 1) S().comm->sum_hc_nt(LV().rank_, out, (size_t) W.L.N, nt, LV().st_, LV().streams_.as<float>(), V(il, hc_mix), V(il, hc_wr));
        else S().comm->sum_hc(LV().rank_, out, (size_t) W.L.N, LV().st_, LV().streams_.as<float>(), V(il, hc_mix), V(il, hc_wr), E_);
        return true;
    }
    if (pair_sum && ks == 1) {
        if (ocap != (int) W.L.N) throw std::runtime_error("nemochonk: mv: pair sum needs contiguous rows");
        if (nt > 1) S().comm->sum_nt(LV().rank_, out, (size_t) W.L.N, nt, LV().st_);
        else S().comm->sum(LV().rank_, out, (size_t) W.L.N, LV().st_);
    }
    return false;
}

void Nemochonk::read_hc(int il, const char * hc, const char * norm, float * out, void * outq) {
    k_nm_read<<<dim3(1, (unsigned) nm_nt_), 512, 0, LV().st_>>>(LV().streams_.as<float>(), V(il, hc), V(il, norm), out, (nm_q8_1 *) outq,
                                                              E_, c_.eps);
    if (nm_nt_ == 1 && outq == LV().aq8_.p) { nm_dbg_q8(hc, il, outq, E_ / 32); nm_dbg_vals(hc, il, out, 0, 16); }
}

void Nemochonk::write_hc(int il, const char * mix, const char * wr, const float * upd, const float * upd2) {
    // a column's update row: E_ floats, or 2 * E_ (ou2_: the routed and the shared half)
    const int us = upd2 ? 2 * E_ : E_;
    k_nm_write<<<dim3((E_ + 255) / 256, (unsigned) nm_nt_), 256, 0, LV().st_>>>(LV().streams_.as<float>(), V(il, mix), V(il, wr), upd, upd2, E_,
                                                                                us);
}

// ---- lightning indexer: the query / key preparation (both paths) and the selected attention of a chunk
void Nemochonk::nm_idx_dec(int il) {
    const int nt = nm_nt_;
    mv(il, "indexer.attn_k.weight", LV().xa_.as<float>(), LV().aq8_.p, LV().idxk1_.as<float>(), true, nullptr, nullptr, E_, NM_ID);
    k_nm_idx_kln<true><<<(unsigned) nt, 32, 0, LV().st_>>>(LV().idxk1_.as<float>(), V(il, "indexer.k_norm.weight"), V(il, "indexer.k_norm.bias"),
                                                           S().idxk[il].as<__half>(), 0, c_.ln_eps);
    k_nm_idx_qln<<<(unsigned) nt, 256, 0, LV().st_>>>(LV().xa_.as<float>(), E_, V(il, "indexer.q_norm.weight"), V(il, "indexer.q_norm.bias"),
                                                      LV().idxqn_.as<float>(), E_, E_, c_.ln_eps);
    quantize_q8_1(LV().idxqn_.as<float>(), LV().idxqn8_.p, E_, nt, LV().st_);
    mv(il, "indexer.attn_q_b.weight", LV().idxqn_.as<float>(), LV().idxqn8_.p, LV().idxq_.as<float>(), true, nullptr, nullptr, E_,
       NM_IH * NM_ID);
    mv(il, "indexer.proj.weight", LV().xa_.as<float>(), LV().aq8_.p, LV().idxw_.as<float>(), true, nullptr, nullptr, E_, NM_IH);
}

void Nemochonk::nm_idx_pf(int il, int P) {
    NmPf & pf = PF();
    const int64_t E = E_;
    mv_pf(il, "indexer.attn_k.weight", pf.xa_.as<float>(), pf.aq8_.p, pf.idxkraw_.as<float>(), NM_ID, P, false);
    k_nm_idx_kln<false><<<P, 32, 0, LV().st_>>>(pf.idxkraw_.as<float>(), V(il, "indexer.k_norm.weight"), V(il, "indexer.k_norm.bias"),
                                                S().idxk[il].as<__half>(), pf.pos0, c_.ln_eps);
    k_nm_idx_qln<<<P, 256, 0, LV().st_>>>(pf.xa_.as<float>(), E, V(il, "indexer.q_norm.weight"), V(il, "indexer.q_norm.bias"),
                                         pf.idxqn_.as<float>(), E, (int) E, c_.ln_eps);
    quantize_q8_1(pf.idxqn_.as<float>(), pf.idxqn8_.p, E, P, LV().st_);
    mv_pf(il, "indexer.attn_q_b.weight", pf.idxqn_.as<float>(), pf.idxqn8_.p, pf.idxq_.as<float>(), NM_IH * NM_ID, P, false);
    mv_pf(il, "indexer.proj.weight", pf.xa_.as<float>(), pf.aq8_.p, pf.idxw_.as<float>(), NM_IH, P, false);
}

static void nm_dump(const char * what, const void * p, size_t bytes) {
    char fn[256];
    snprintf(fn, sizeof fn, "/tmp/nm_idx_%s.bin", what);
    FILE * f = fopen(fn, "wb");
    if (!f) return;
    std::vector<char> h(bytes);
    G9_CK(hipMemcpy(h.data(), p, bytes, hipMemcpyDeviceToHost));
    fwrite(h.data(), 1, bytes, f);
    fclose(f);
    fprintf(stderr, "nm idx dbg: dumped %s (%zu bytes)\n", fn, bytes);
}

void Nemochonk::nm_idx_sel_pf(int il, int r0, int P) {
    NmPf & pf = PF();
    static const int part = getenv("G9_NM_IDX_PART") ? atoi(getenv("G9_NM_IDX_PART")) : 0;   // 1: scores only, 2: + picks
    const int hd = HD_, qbl = (int) (q8_bytes((int64_t) HQR_ * hd) / sizeof(nm_q8_1)), ldsel = ITK_ + 1;
    const int nq_all = P - r0;
    if (nq_all <= 0) return;
    const int qbase0 = pf.pos0 + r0;
    for (int q0 = 0; q0 < nq_all; q0 += pf.gq_) {   // the scores are gq_ queries x the keys they see: a group at a time
        const int nq = std::min(pf.gq_, nq_all - q0);
        const int qb = qbase0 + q0, nkb = qb + nq;   // the keys these queries can see: 0 .. nkb - 1
        const int ldsc = nkb;
        const float * qv = pf.idxq_.as<float>() + (size_t) (r0 + q0) * NM_IH * NM_ID;   // the queries are a chunk a row
        const float * wv = pf.idxw_.as<float>() + (size_t) (r0 + q0) * NM_IH;
        if (nq >= 8)
            k_nm_idx_score<<<dim3((unsigned) ((nkb + 63) / 64), (unsigned) ((nq + 31) / 32)), 256, 0, LV().st_>>>(
                qv, wv, S().idxk[il].as<__half>(), pf.idxs_.as<float>(), ldsc, nq, nkb, qb);
        else
            for (int j = 0; j < nq; ++j)
                k_nm_idx_score1<false><<<(unsigned) ((nkb + 255) / 256), 256, 0, LV().st_>>>(
                    qv + (size_t) j * NM_IH * NM_ID, wv + (size_t) j * NM_IH, S().idxk[il].as<__half>(),
                    pf.idxs_.as<float>() + (size_t) j * ldsc, nkb);
        if (part == 1) continue;
        k_nm_idx_topk<false><<<nq, 1024, 0, LV().st_>>>(pf.idxs_.as<float>(), ldsc, pf.idxsel_.as<int>() + (size_t) q0 * ldsel, ldsel, ITK_,
                                                        nq, nkb, qb);
    }
    if (part == 2) return;
    // one launch for the whole selection range: 63-query groups left the cards 1-2 blocks each
    k_nm_attn_sel<<<dim3((unsigned) (HQR_ / 8), (unsigned) nq_all), 256, 0, LV().st_>>>(
        pf.qk_.as<float>() + (size_t) r0 * HQR_ * hd, S().kvk[il].as<__half>(), S().kvv[il].as<__half>(), pf.idxsel_.as<int>(), ldsel,
        ITK_, pf.ao_.as<float>() + (size_t) r0 * HQR_ * hd, (nm_q8_1 *) pf.ao8_.p + (size_t) r0 * qbl, hd, c_.attn_scale,
        (int64_t) HQR_ * hd, (int64_t) HQR_ * hd, qbl);
    if (const char * dbg = getenv("G9_NM_IDX_DBG"); dbg && atoi(dbg) && LV().rank_ == 0 &&
        il == (getenv("G9_NM_IDX_IL") ? atoi(getenv("G9_NM_IDX_IL")) : 3)) {
        static int done = 0;
        if (!done) {
            done = 1;
            G9_CK(hipStreamSynchronize(LV().st_));
            const int nq = std::min(nq_all, pf.gq_), nkb = qbase0 + nq;
            fprintf(stderr, "nm idx dbg: il %d r0 %d P %d nq_all %d gq %d qb %d nkb %d ldsc %d ITK %d pos0 %d P %d\n", il, r0, P, nq_all,
                    pf.gq_, qbase0, nkb, nkb, ITK_, pf.pos0, pf.P);
            nm_dump("x", pf.xa_.p, (size_t) P * E_ * 4);
            nm_dump("kraw", pf.idxkraw_.p, (size_t) P * NM_ID * 4);
            nm_dump("kq", S().idxk[il].p, (size_t) (pf.pos0 + P) * NM_ID * 2);
            nm_dump("q", pf.idxq_.p, (size_t) P * NM_IH * NM_ID * 4);
            nm_dump("w", pf.idxw_.p, (size_t) P * NM_IH * 4);
            nm_dump("sc", pf.idxs_.p, (size_t) nq * nkb * 4);
            nm_dump("sel", pf.idxsel_.p, (size_t) nq_all * ldsel * 4);
            nm_dump("qk", pf.qk_.p, (size_t) P * HQR_ * HD_ * 4);
            nm_dump("kvk", S().kvk[il].p, (size_t) (pf.pos0 + P) * HD_ * 2);
            nm_dump("kvv", S().kvv[il].p, (size_t) (pf.pos0 + P) * HD_ * 2);
            nm_dump("ao", pf.ao_.p, (size_t) P * HQR_ * HD_ * 4);
            nm_dump("ao8", pf.ao8_.p, (size_t) P * qbl * sizeof(nm_q8_1));
        }
    }
}

bool Nemochonk::run_attn(int il) {
    const int nt = nm_nt_;
    const int qcap = HQR_ * HD_;   // qk_ / ao_ row capacity
    const int q8cap = (int) (q8_bytes((int64_t) qcap) / sizeof(nm_q8_1));
    const int ldsel = ITK_ + 1, partcap = HQR_ * NM_SEL_NS * (HD_ + 2);
    mv(il, "attn_q.weight", LV().xa_.as<float>(), LV().aq8_.p, LV().qk_.as<float>(), true, nullptr, nullptr, E_, qcap);
    if (nm_no_mv() || !mv_q8_pair(M(il, "attn_k.weight"), LV().aq8_.p, LV().kd_.as<float>(), M(il, "attn_v.weight"), LV().aq8_.p,
                                  LV().vd_.as<float>(), LV().st_, nt, E_ / 32, HD_)) {
        mv(il, "attn_k.weight", LV().xa_.as<float>(), LV().aq8_.p, LV().kd_.as<float>(), true, nullptr, nullptr, E_, HD_);
        mv(il, "attn_v.weight", LV().xa_.as<float>(), LV().aq8_.p, LV().vd_.as<float>(), true, nullptr, nullptr, E_, HD_);
    }
    nm_dbg("Qcur", il, LV().qk_.as<float>(), HQR_ * HD_);
    nm_dbg("Kcur", il, LV().kd_.as<float>(), HD_);
    nm_dbg("Vcur", il, LV().vd_.as<float>(), HD_);
    nm_tr("attn core", il);
    if (idx_on_) nm_idx_dec(il);
    if (nt == 1) {
        if (idx_on_ && apos() >= ITK_) {   // the selection: scores -> top idx_topk -> attention over the picks
            const int hd = HD_;
            k_nm_kv_store1<<<1, hd, 0, LV().st_>>>(LV().kd_.as<float>(), LV().vd_.as<float>(), S().kvk[il].as<__half>(),
                                                  S().kvv[il].as<__half>(), hd);
            k_nm_idx_score1<true><<<(unsigned) ((o_.n_ctx + 1 + 255) / 256), 256, 0, LV().st_>>>(
                LV().idxq_.as<float>(), LV().idxw_.as<float>(), S().idxk[il].as<__half>(), LV().idxs_.as<float>(), 0);
            k_nm_idx_topk<true><<<1, 1024, 0, LV().st_>>>(LV().idxs_.as<float>(), o_.n_ctx + 1, LV().idxsel_.as<int>(), ITK_ + 1, ITK_, 1, 0, 0);
            k_nm_attn_sel_ds<<<dim3((unsigned) HQR_, (unsigned) NM_SEL_NS, 1), 256, 0, LV().st_>>>(
                LV().qk_.as<float>(), S().kvk[il].as<__half>(), S().kvv[il].as<__half>(), LV().idxsel_.as<int>(), ITK_, NM_SEL_NS,
                LV().idxpart_.as<float>(), hd, c_.attn_scale, qcap, ldsel, partcap);
            k_nm_attn_sel_dm<<<dim3((unsigned) HQR_, 1), 256, 0, LV().st_>>>(LV().idxpart_.as<float>(), NM_SEL_NS, LV().ao_.as<float>(),
                                                                           (nm_q8_1 *) LV().ao8_.p, hd, qcap, partcap, q8cap);
        } else {
            k_nm_attn<<<HQR_, HD_, 0, LV().st_>>>(LV().qk_.as<float>(), LV().kd_.as<float>(), LV().vd_.as<float>(), S().kvk[il].as<__half>(),
                                                  S().kvv[il].as<__half>(), LV().ao_.as<float>(), (nm_q8_1 *) LV().ao8_.p, HD_, c_.attn_scale);
        }
    } else {
        // N1: the nt columns' KV rows first (every column reads its predecessors' rows), then one kernel over (head, column)
        const int hd = HD_;
        k_nm_kv_store_m<<<(unsigned) nt, 256, 0, LV().st_>>>(LV().kd_.as<float>(), LV().vd_.as<float>(), S().kvk[il].as<__half>(),
                                                             S().kvv[il].as<__half>(), hd, hd, hd);
        if (idx_on_ && apos() >= ITK_) {
            const int ldsc = o_.n_ctx + 1;
            k_nm_idx_score1_m<<<dim3((unsigned) ((o_.n_ctx + 1 + 255) / 256), (unsigned) nt), 256, 0, LV().st_>>>(
                LV().idxq_.as<float>(), LV().idxw_.as<float>(), S().idxk[il].as<__half>(), LV().idxs_.as<float>(), ldsc, NM_IH * NM_ID, NM_IH);
            k_nm_idx_topk_m<<<(unsigned) nt, 1024, 0, LV().st_>>>(LV().idxs_.as<float>(), ldsc, LV().idxsel_.as<int>(), ldsel, ITK_);
            k_nm_attn_sel_ds<<<dim3((unsigned) HQR_, (unsigned) NM_SEL_NS, (unsigned) nt), 256, 0, LV().st_>>>(
                LV().qk_.as<float>(), S().kvk[il].as<__half>(), S().kvv[il].as<__half>(), LV().idxsel_.as<int>(), ITK_, NM_SEL_NS,
                LV().idxpart_.as<float>(), hd, c_.attn_scale, qcap, ldsel, partcap);
            k_nm_attn_sel_dm<<<dim3((unsigned) HQR_, (unsigned) nt), 256, 0, LV().st_>>>(
                LV().idxpart_.as<float>(), NM_SEL_NS, LV().ao_.as<float>(), (nm_q8_1 *) LV().ao8_.p, hd, qcap, partcap, q8cap);
        } else {
            k_nm_attn_ntc<2><<<dim3((unsigned) HQR_, (unsigned) ((nt + 1) / 2)), 256, 0, LV().st_>>>(LV().qk_.as<float>(),
                S().kvk[il].as<__half>(), S().kvv[il].as<__half>(), LV().ao_.as<float>(), (nm_q8_1 *) LV().ao8_.p, hd, c_.attn_scale,
                qcap, qcap, q8cap, nt);
        }
    }
    nm_dbg("attn_out", il, LV().ao_.as<float>(), HQR_ * HD_);
    nm_tr("attn wo", il);
    if (il >= c_.n_layer) {   // the MTP draft layer: the mixer's output alone (no hyper-connection, no write)
        mv(il, "attn_output.weight", LV().ao_.as<float>(), LV().ao8_.p, LV().out_.as<float>(), true, nullptr, nullptr, qcap, E_);
        return false;
    }
    return mv_wo_hc(il, "attn_output.weight", LV().ao_.as<float>(), LV().ao8_.p, "hc_attn_mix.weight", "hc_attn_write.weight", qcap);
}

bool Nemochonk::run_gdp(int il) {
    const int H = HR_, DL = DL_, VG = VG_, SR = SR_;
    const int D = conv_dim_r(), nt = nm_nt_;
    const int qcap = HQR_ * HD_;   // ao_'s row capacity (the gate output lands there)
    float * qkv = LV().qkv_.as<float>();
    const size_t oq = 0, ok = (size_t) H * DL, ov = (size_t) H * DL * (1 + SR);
    nm_tr("gdp qkv", il);
    {   // the four matvecs (q, k, v, gate) in one launch: one type, K and row-group shape (mv_q8_quad)
        const DevMat * Ws[4] = {&M(il, "attn_q.weight"), &M(il, "attn_k.weight"), &M(il, "attn_v.weight"), &M(il, "attn_gate.weight")};
        const void * ys[4] = {LV().aq8_.p, LV().aq8_.p, LV().aq8_.p, LV().aq8_.p};
        float * os[4] = {qkv + oq, qkv + ok, qkv + ov, LV().ao_.as<float>()};
        const int64_t ocol[4] = {D, D, D, qcap};
        if (nm_no_mv() || !mv_q8_quad(Ws, ys, os, LV().st_, nullptr, nt, ocol)) {
            mv(il, "attn_q.weight", LV().xa_.as<float>(), LV().aq8_.p, qkv + oq, true, nullptr, nullptr, E_, D);
            mv(il, "attn_k.weight", LV().xa_.as<float>(), LV().aq8_.p, qkv + ok, true, nullptr, nullptr, E_, D);
            mv(il, "attn_v.weight", LV().xa_.as<float>(), LV().aq8_.p, qkv + ov, true, nullptr, nullptr, E_, D);
            mv(il, "attn_gate.weight", LV().xa_.as<float>(), LV().aq8_.p, LV().ao_.as<float>(), true, nullptr, nullptr, E_, qcap);
        }
    }
    nm_tr("gdp conv", il);
    nm_dbg("qkv_raw", il, qkv, D);
    const int n_dr = H + SR * H, G = ffn_g_;
    static const bool nomix = getenv("G9_NM_NOGDPMIX") != nullptr;
    if (!nomix && G > n_dr && G >= H && DL == 128) {   // the mixer's six small kernels in one launch
        NmGdpArgs A{};
        A.qkv = qkv; A.conv_st = S().convs[il].as<float>(); A.conv_w = GV(il, 0);
        A.xa = LV().xa_.as<float>(); A.W0 = GV(il, 1); A.W1 = GV(il, 2); A.dtb = GV(il, 3); A.sa = GV(il, 4);
        A.wnorm = GV(il, 5); A.gatev = LV().ao_.as<float>();
        A.ga = LV().galpha_.as<float>(); A.gb = LV().gbeta_.as<float>(); A.gg = LV().gg_.as<float>();
        A.ssm = S().ssm[il].as<float>(); A.gdp = LV().gdp_.as<float>(); A.gdp8 = (nm_q8_1 *) LV().gdp8_.p;
        A.E = E_; A.H = H; A.H3 = SR * H; A.DL = DL; A.VG = VG; A.SR = SR; A.D = D;
        A.xas = E_; A.qkvs = D; A.gas = H; A.gbs = SR * H; A.ggs = H; A.gdps = H * VG; A.gq8s = H * VG / 32; A.gates = qcap; A.kss = E_ + D;
        A.eps = c_.eps; A.dmin = c_.decay_min; A.scale = 1.0f / sqrtf((float) DL);
        // N1: the decode-path verify (nm_defer_): what commit(a) re-runs the columns from - the input xa and the
        // pre-conv qkv row - the mixer saves into ksav row c; the state advances here as decode's would
        if (nm_defer_ && S().ksav.size() > (size_t) il && S().ksav[il].p) A.ksv = S().ksav[il].as<float>();
        A.nostate = (nm_defer_ && nt > 1) ? 1 : 0;   // N6b: the columns keep the state in the kernel; commit writes it
        A.bar = LV().bar_.as<unsigned>(); A.target = nm_off(bar_next_[cur_slot()] + (unsigned) G, bar_base_[cur_slot()]);
        A.err = (int *) LV().bar_.as<unsigned>() + 1; A.lim = nm_lim2(LV().dev_);
        bar_next_[cur_slot()] += 3u * (unsigned) G;
        nm_launch_gdp_mix(A, nt, G, LV().st_);
        nm_dbg("qkv_conv_norm", il, qkv, D);
        nm_dbg("gdn_alpha", il, LV().galpha_.as<float>(), H);
        nm_dbg("gdn_beta", il, LV().gbeta_.as<float>(), SR * H);
        nm_dbg("gdn_decay", il, LV().gg_.as<float>(), H);
        nm_dbg("gdp_out", il, LV().gdp_.as<float>(), H * VG);
        nm_dbg("gdp_gate", il, LV().ao_.as<float>(), H * VG);
        nm_dbg("gdp_normed", il, LV().gdp_.as<float>(), H * VG);
    } else {
        k_nm_conv<<<(D + 255) / 256, 256, 0, LV().st_>>>(GV(il, 0), qkv, S().convs[il].as<float>(), D);
        k_nm_l2norm<<<dim3(n_dr, 1), DL, 0, LV().st_>>>(qkv, H, qkv + ok, DL, 1e-6f, 0, 0);
        nm_dbg("qkv_conv_norm", il, qkv, D);
        k_nm_dot_rows<<<dim3(n_dr, 1), 256, 0, LV().st_>>>(GV(il, 1), GV(il, 2), LV().xa_.as<float>(), LV().galpha_.as<float>(), LV().gbeta_.as<float>(), H, E_, 0, 0, 0);
        k_nm_gates<<<dim3(1, 1), 128, 0, LV().st_>>>(LV().galpha_.as<float>(), GV(il, 3), GV(il, 4), LV().gbeta_.as<float>(), LV().gg_.as<float>(), H, SR * H, c_.decay_min);
        nm_dbg("gdn_alpha", il, LV().galpha_.as<float>(), H);
        nm_dbg("gdn_beta", il, LV().gbeta_.as<float>(), SR * H);
        nm_dbg("gdn_decay", il, LV().gg_.as<float>(), H);
        k_nm_gdp<<<H, 256, 0, LV().st_>>>(S().ssm[il].as<float>(), qkv + oq, qkv + ok, qkv + ov, LV().gg_.as<float>(), LV().gbeta_.as<float>(),
                                     LV().gdp_.as<float>(), H, DL, SR, 1.0f / sqrtf((float) DL), 1);
        nm_dbg("gdp_out", il, LV().gdp_.as<float>(), H * VG);
        nm_dbg("gdp_gate", il, LV().ao_.as<float>(), H * VG);
        k_nm_gdn_norm<<<dim3(H, 1), VG, 0, LV().st_>>>(LV().gdp_.as<float>(), LV().ao_.as<float>(), GV(il, 5), (nm_q8_1 *) LV().gdp8_.p, VG, c_.eps);
        nm_dbg("gdp_normed", il, LV().gdp_.as<float>(), H * VG);
    }
    nm_tr("gdp wo", il);
    return mv_wo_hc(il, "attn_output.weight", LV().gdp_.as<float>(), LV().gdp8_.p, "hc_attn_mix.weight", "hc_attn_write.weight", H * VG);
}

bool Nemochonk::run_ffn(int il) {
    const int F = (int) M(il, "ffn_up.weight").L.N;   // the rows this rank holds
    const int nt = nm_nt_;
    const int mcap = std::max(12288, FD_) / NG_;      // mid_'s row capacity (the fused MoE's shared expert rows too)
    read_hc(il, "hc_ffn_read.weight", "ffn_norm.weight", LV().xa_.as<float>(), LV().aq8_.p);
    nm_dbg("ffn_in", il, LV().xa_.as<float>(), E_);
    nm_tr("ffn up", il, "start");
    mv(il, "ffn_up.weight", LV().xa_.as<float>(), LV().aq8_.p, LV().mid_.as<float>(), true, nullptr, nullptr, E_, mcap);
    nm_dbg("ffn_up", il, LV().mid_.as<float>(), F);
    k_nm_relu2<<<((nt * F + 255) / 256), 256, 0, LV().st_>>>(LV().mid_.as<float>(), (nm_q8_1 *) LV().mid8_.p, (int64_t) nt * F, c_.relu_clamp);
    nm_dbg("ffn_relu2", il, LV().mid_.as<float>(), F);
    nm_tr("ffn down", il);
    const bool wrote = mv_wo_hc(il, "ffn_down.weight", LV().mid_.as<float>(), LV().mid8_.p, "hc_ffn_mix.weight", "hc_ffn_write.weight", mcap);
    nm_dbg("ffn_down", il, LV().out_.as<float>(), E_);
    return wrote;
}

// the fused MoE block applies to this layer: every FFN matrix in the v4 layout with the shapes the kernel expects
bool Nemochonk::mffn_ok(int il) const {
    // the MTP draft layer (il == c_.n_layer) takes it too: no hyper-connection (run_moe_fused sets nohc)
    if (nm_no_mv()) return false;
    static const bool nofuse = getenv("G9_NM_NOFUSE") != nullptr;
    if (nofuse || ffn_g_ < 2) return false;
    const int E = E_, L = c_.moe_latent, NE = c_.n_expert;
    const DevMat & Su = M(il, "ffn_up_shexp.weight"), & Sd = M(il, "ffn_down_shexp.weight");
    const DevMat & Wg = M(il, "ffn_gate_inp.weight"), & Ld = M(il, "ffn_latent_down.weight"), & Lu = M(il, "ffn_latent_up.weight");
    const DevMat & Wu = M(il, "ffn_up_exps.weight"), & Wd = M(il, "ffn_down_exps.weight");
    const int64_t F = Su.L.N, FR = Wu.L.N, K1 = E / NG_, KL = L / NG_;
    auto ok = [](const DevMat & W, ggml_type t, int64_t K, int64_t N, int64_t nm) {
        return !W.L.row && W.L.type == t && W.L.K == K && W.L.N == N && W.L.n_mat == nm && W.L.N % 64 == 0 && W.L.K % 32 == 0;
    };
    if (!ok(Su, GGML_TYPE_Q8_0, E, F, 1) || !ok(Sd, GGML_TYPE_Q8_0, F, E, 1) || !ok(Wg, GGML_TYPE_F32, K1, NE, 1) ||
        !ok(Ld, GGML_TYPE_Q8_0, K1, L, 1) || !ok(Lu, GGML_TYPE_Q8_0, KL, E, 1) || !ok(Wu, GGML_TYPE_MXFP4, L, FR, NE) ||
        !ok(Wd, GGML_TYPE_MXFP4, FR, L, NE)) return false;
    if (E % 64 || L % 64 || NE % 64 || F % 64 || FR % 64) return false;
    if (E / 64 > NMX_NB || L / 64 > NMX_CAP || NE > 512 || c_.n_expert_used > 16 || E > 4096) return false;   // E: 2 float4 a thread in phase 0
    if (paired_) {   // an exchanging block has one exchange (phase 1), a latent-up row group a block
        if (ffn_g_ < E / 64 || ffn_g_ < (int) (F / 64 + NE / 64 + L / 64)) return false;
        if ((L + ffn_g_ - 1) / ffn_g_ > NMX_CAP) return false;
    }
    return true;
}

// N4: the draft layer's residual the fused MoE adds its update into. One rank a thread: thread_local.
static thread_local float * nm_ffn_res = nullptr;

bool Nemochonk::run_moe_fused(int il) {
    const int E = E_, L = c_.moe_latent, NE = c_.n_expert, NZ = c_.n_expert_used;
    const DevMat & Su = M(il, "ffn_up_shexp.weight"), & Sd = M(il, "ffn_down_shexp.weight");
    const DevMat & Wg = M(il, "ffn_gate_inp.weight"), & Ld = M(il, "ffn_latent_down.weight"), & Lu = M(il, "ffn_latent_up.weight");
    const DevMat & Wu = M(il, "ffn_up_exps.weight"), & Wd = M(il, "ffn_down_exps.weight");
    const int G = ffn_g_, nt = nm_nt_;
    const int mcap = std::max(12288, FD_) / NG_;   // mid8_'s float capacity (the shared expert's up rows)
    const bool two = paired_ && !nm_nosum();
    NmFfnArgs A{};
    A.E = E; A.L = L; A.NE = NE; A.NZ = NZ; A.F = (int) Su.L.N; A.FR = (int) Wu.L.N;
    A.K1 = E / NG_; A.KL = L / NG_; A.rank = LV().rank_;
    A.nt = nt;
    A.dbg = nm_dbg_on() ? 1 : 0;
    A.aqs = E / 32; A.shqs = mcap / 32; A.lat8s = L / 32;   // q8_1 blocks a column
    A.gs = NE + L; A.ls = L; A.dns = NZ * L; A.idss = NZ; A.wtss = NZ; A.ous = 2 * E; A.xbs = E;   // floats a column
    A.n_shu = A.F / 64; A.n_shd = E / 64; A.n_rt = NE / 64; A.n_ld = L / 64;
    A.two = two ? 1 : 0;
    A.bias_on_logits = c_.bias_on_logits ? 1 : 0;
    A.eps = c_.eps; A.clampv = c_.relu_clamp; A.wscale = c_.weights_scale;
    auto set = [](NmMatL & m, const DevMat & W) {
        m.d = W.d; m.nsb = (int) W.L.nsb_full; m.rem = W.L.rem; m.Wt = W.L.W_tail; m.rg = W.L.rg_bytes; m.mat = W.L.mat_bytes;
    };
    set(A.shu, Su); set(A.shd, Sd); set(A.gate, Wg); set(A.ld, Ld); set(A.lu, Lu); set(A.xu, Wu); set(A.xd, Wd);
    const bool nohc = il >= c_.n_layer;   // N4: the draft layer has no hyper-connection streams
    if (!nohc) {
        A.hc_ffn = V(il, "hc_ffn_read.weight"); A.ffn_norm = V(il, "ffn_norm.weight");
        A.hc_moe = V(il, "hc_moe_read.weight"); A.pre_norm = V(il, "ffn_pre_exp_norm.weight");
        A.mix = V(il, "hc_ffn_mix.weight"); A.wr = V(il, "hc_ffn_write.weight");
        A.streams = LV().streams_.as<float>();
    }
    A.nohc = nohc ? 1 : 0;
    if (nohc) {
        if (!nm_ffn_res) throw std::runtime_error("nemochonk: the draft layer's fused MoE needs a residual buffer");
        A.out_res = nm_ffn_res;
    }
    A.gate_x = LV().xb_.as<float>() + (int64_t) LV().rank_ * A.K1;
    A.bias = V(il, "exp_probs_b.bias"); A.rnorm = V(il, "ffn_routed_norm.weight");
    A.xa = LV().xa_.as<float>(); A.xb = LV().xb_.as<float>(); A.aq8 = (nm_q8_1 *) LV().aq8_.p; A.bq8 = (nm_q8_1 *) LV().bq8_.p;
    A.shq = (nm_q8_1 *) LV().mid8_.p; A.lat8 = (nm_q8_1 *) LV().lat8_.p; A.hq = (nm_q8_1 *) LV().up10_8_.p;
    A.glat = LV().glat_.as<float>(); A.dn = LV().dn10_.as<float>(); A.lat = LV().lat_.as<float>(); A.ou = LV().ou2_.as<float>();
    A.wts = LV().moe_w_.as<float>(); A.ids = LV().moe_ids_.as<int>();
    if (il < (int) S().rt.size() && S().rt[il].p) {   // G4: the BF16 router copy (half the bytes; same W = 32, half the superblocks)
        A.gate16 = S().rt[il].as<uint8_t>();
        A.gate16_nsb = (int) (Wg.L.nsb_full / 2);
        A.gate16_rg = Wg.L.rg_bytes / 2;
    }
    if (two) {
        NmComm & C = *S().comm;
        A.mine = C.xb[LV().rank_][LV().rank_]; A.other = C.xb[LV().rank_][LV().rank_ ^ 1];
        A.fm = C.xf[LV().rank_][LV().rank_]; A.fo = C.xf[LV().rank_][LV().rank_ ^ 1];
    }
    { static const char * e = getenv("G9_NM_NOSPIN"); A.xns = e && *e && atoi(e) ? 1 : 0; }
    A.err = (int *) LV().bar_.as<unsigned>() + 1;
    A.lim = nm_lim2(LV().dev_);
    A.seq = DInt::rel(5 * il);   // a layer's numbers are 5*il + 0..3 (the MoE block's 0..2, the mixer's 3)
    A.bar = LV().bar_.as<unsigned>();
    A.target = nm_off(bar_next_[cur_slot()] + (unsigned) G, bar_base_[cur_slot()]);
    bar_next_[cur_slot()] += (two ? 8u : 6u) * (unsigned) G;   // paired: 8 barriers, unpaired: 6
    // N1: red (S x 64 floats), dst (64 floats a column), ybuf (a column's staged q8 ints: the widest of the units)
    const int yk = std::max(std::max(E, (int) A.F), std::max((int) A.K1, std::max((int) A.KL, std::max(L, (int) A.FR))));
    // ints a column: the widest unit's staged q8_1 activation; the nt = 1 router stages its K1 floats beside them
    const int yints = nt == 1 ? std::max((yk / 32) * 9, (int) A.K1) : (yk / 32) * 9;
    const size_t sm = (size_t) (512 / 64 * 64 + 64 * nt + nt * yints) * sizeof(float);
    if (nm_fts_on() && n_past_ == nm_fts_pos() && S().tsb.p)
        A.ts = (unsigned long long *) S().tsb.p + (size_t) il * 64 * 28;
    nm_tr("moe ffn fused", il);
    nm_launch_ffn(A, nt, G, sm, LV().st_);
    if (nm_dbg_on()) {   // the phases are inside the kernel: these are the block's final values
        nm_dbg("ffn_moe_logits", il, A.ou, NE);
        nm_dbg("ffn_moe_ld", il, A.ou + NE, L);
        nm_dbg_int("ffn_moe_topk", il, A.ids, NZ);
        nm_dbg("ffn_moe_weights_scaled", il, A.wts, NZ);
        nm_dbg("ffn_routed_norm", il, A.lat, L);
        nm_dbg("ffn_routed_up", il, A.ou, E);
    }
    return true;
}

// G16: at the end of the profiled token (all launches enqueued), sync each slot and print the phase ticks of
// k_nm_ffn: per phase the work (slowest block) and the barrier after it, in us
void Nemochonk::nm_fts_print() {
    const int ts_il = getenv("G9_NM_FTS_IL") ? atoi(getenv("G9_NM_FTS_IL")) : -1;
    static const bool once = [] {
        G9_CK(hipSetDevice(0));
        hipFuncAttributes fa{};
        if (hipFuncGetAttributes(&fa, (const void *) k_nm_ffn<1>) == hipSuccess)
            printf("nmts k_nm_ffn: regs=%d lds=%zu maxthr=%d vshared=%zu\n", fa.numRegs, (size_t) fa.sharedSizeBytes, fa.maxThreadsPerBlock,
                   (size_t) fa.localSizeBytes);
        return true;
    }();
    (void) once;
    for (int si = 0; si < (int) slots_.size(); ++si) {
        NmSlot & T = slots_[si];
        if (!T.tsb.p || (ts_il >= 0 && side_of_layer(ts_il) != T.side)) continue;
        G9_CK(hipSetDevice(T.dev));
        G9_CK(hipStreamSynchronize(live_[si].st_));
        int khz = 0;
        G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, T.dev));
        if (khz <= 0) khz = 100000;
        auto us = [&](unsigned long long d) { return (double) d * 1000.0 / (double) khz; };
        for (int il = ts_il >= 0 ? ts_il : 0; il < (ts_il >= 0 ? ts_il + 1 : c_.n_layer); ++il) {
            if (!c_.n_ff_exp[il] || side_of_layer(il) != T.side) continue;
            unsigned long long h[64 * 28];
            G9_CK(hipMemcpy(h, (const unsigned long long *) T.tsb.p + (size_t) il * 64 * 28, sizeof h, hipMemcpyDeviceToHost));
            const int G = std::min(ffn_g_, 64);
            unsigned long long t1 = ~0ull, t2 = 0;
            for (int b = 0; b < G; ++b) { t1 = std::min(t1, h[b * 28]); t2 = std::max(t2, h[b * 28 + 15]); }
            printf("nmts il=%d side=%d r=%d g=%d kern=%.1f us", il, T.side, T.rank, G, us(t2 - t1));
            for (int p = 0; p < 5; ++p) {
                unsigned long long ps = ~0ull, we = 0, be = 0;
                for (int b = 0; b < G; ++b) {
                    ps = std::min(ps, p ? h[b * 28 + 2 * p] : h[b * 28]);
                    we = std::max(we, h[b * 28 + 2 * p + 1]);
                    be = std::max(be, h[b * 28 + 2 * p + 2]);
                }
                printf(" | p%d %.1f b %.1f", p, us(we - ps), us(be - we));
            }
            {   // phase 5+6 and 7
                unsigned long long ps = ~0ull, we = 0, be = 0, pe = 0;
                for (int b = 0; b < G; ++b) {
                    ps = std::min(ps, h[b * 28 + 10]);
                    we = std::max(we, h[b * 28 + 11]);
                    be = std::max(be, h[b * 28 + 12]);
                    pe = std::max(pe, h[b * 28 + 15]);
                }
                printf(" | p56 %.1f b %.1f | p7 %.1f", us(we - ps), us(be - we), us(pe - be));
            }
            printf("\n");
            // the sub-phases: p1's three unit groups (32 shared up, 4 router, 12 latent down), p2's route against
            // the shared down, p5 and p7's matvec / exchange / hc write
            auto mx = [&](int b0, int b1, int k, int p0) {
                unsigned long long m = 0;
                for (int b = b0; b < b1 && b < G; ++b)
                    if (h[b * 28 + k] && h[b * 28 + p0] && h[b * 28 + k] > h[b * 28 + p0])
                        m = std::max(m, h[b * 28 + k] - h[b * 28 + p0]);
                return us(m);
            };
            if (G >= 52) printf("    p1 shu=%.1f rt=%.1f ld=%.1f", mx(0, 32, 3, 2), mx(32, 40, 3, 2), mx(40, 52, 3, 2));
            printf(" | p2 rt_sel=%.1f rt_q8=%.1f shd=%.1f", mx(0, 1, 16, 4), mx(0, 1, 24, 16), mx(1, G, 17, 4));
            printf(" | p56 sum=%.1f x=%.1f", mx(0, 1, 21, 10), mx(0, 1, 22, 21));
            printf(" | p7 lu=%.1f b1=%.1f b2=%.1f hc=%.1f\n", mx(0, G, 18, 12), mx(0, G, 19, 18), mx(0, G, 20, 19), mx(0, G, 15, 20));
            if (ts_il >= 0) {   // the slowest p7 blocks and their ticks
                double worst = 0; int wb = -1, order[8];
                auto span = [&](int b) { return us(h[b * 28 + 15] - h[b * 28 + 12]); };
                for (int i = 0; i < 8; ++i) order[i] = -1;
                for (int i = 0; i < 8; ++i) {
                    double best = -1; int bb = -1;
                    for (int b = 0; b < G; ++b) {
                        if (std::find(order, order + 8, b) != order + 8) continue;
                        if (span(b) > best) { best = span(b); bb = b; }
                    }
                    order[i] = bb;
                    if (bb >= 0) worst = best;
                }
                (void) worst; (void) wb;
                for (int i = 0; i < 8 && order[i] >= 0; ++i) {
                    const int b = order[i];
                    printf("    b%d p7 %.1f (lu %.1f b1 %.1f b2 %.1f hc %.1f) p3 %.1f\n", b, span(b),
                           us(h[b * 28 + 18] - h[b * 28 + 12]), us(h[b * 28 + 19] - h[b * 28 + 18]),
                           us(h[b * 28 + 20] - h[b * 28 + 19]), us(h[b * 28 + 15] - h[b * 28 + 20]),
                           us(h[b * 28 + 7] - h[b * 28 + 6]));
                }
            }
        }
        fflush(stdout);
    }
    G9_CK(hipSetDevice(LV().dev_));
}

bool Nemochonk::run_moe(int il) {
    if (mffn_ok(il)) return run_moe_fused(il);
    const int L = c_.moe_latent, E = E_, NZ = c_.n_expert_used, NE = c_.n_expert;
    const int F = (int) M(il, "ffn_up_shexp.weight").L.N;   // the shared expert's rows on this rank
    // xa_ (the shared expert's input) and xb_ (the router's and the latent's) are the hyper-connection read of the streams;
    // the MTP draft layer has none: mtp_step sets both (ffn_norm of the residual, ffn_pre_exp_norm of the pre-attention x)
    if (il < c_.n_layer) read_hc(il, "hc_ffn_read.weight", "ffn_norm.weight", LV().xa_.as<float>(), LV().aq8_.p);
    // the shared expert (relu^2) on xa_; its down is this rank's column half, written after the routed half of ou2_
    float * ou = LV().ou2_.as<float>();
    {
        const DevMat & Su = M(il, "ffn_up_shexp.weight"), & Sd = M(il, "ffn_down_shexp.weight");
        static const bool nofuse = getenv("G9_NM_NOFUSE") != nullptr;
        if (!nofuse && !nm_no_mv() && Su.L.type == GGML_TYPE_Q8_0 && Sd.L.type == GGML_TYPE_Q8_0 && F % 64 == 0 && Su.L.n_mat == 1) {
            unsigned * bar = LV().bar_.as<unsigned>();
            const int units = (F + 63) / 64;
            static const int gmax = [] {
                const char * e = getenv("G9_NM_FUSED_G");
                if (e && *e) return atoi(e);
                int cu = 0, d = 0;
                (void) hipGetDevice(&d);
                if (hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, d) != hipSuccess) { (void) hipGetLastError(); cu = 0; }
                return cu > 0 ? std::min(64, cu) : 48;
            }();
            const int G = std::max(1, std::min(gmax, units));
            int khz = 0;
            G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, LV().dev_));
            const unsigned long long lim = (unsigned long long) (khz > 0 ? khz : 100000) * 1000ull * 2ull;
            const size_t sm = (size_t) (512 / 64 + 1) * 64 * sizeof(float) + (size_t) (std::max<int64_t>(E_, 1) / 32 * 9 + 32) * 4;
            bar_next_[cur_slot()] += (unsigned) G;
            nm_tr("moe shexp fused", il);
            k_nm_shexp<GGML_TYPE_Q8_0><<<G, 512, sm, LV().st_>>>(Su.d, (int) Su.L.nsb_full, Su.L.rem, Su.L.W_tail, Su.L.rg_bytes,
                (const block_q8_1 *) LV().aq8_.p, F, E, Sd.d, (int) Sd.L.nsb_full, Sd.L.rem, Sd.L.W_tail, Sd.L.rg_bytes, (block_q8_1 *) LV().mid8_.p, ou + E,
                bar, bar_next_[cur_slot()], (int *) bar + 1, lim, c_.relu_clamp);
        } else {
            nm_tr("moe shexp up", il);
            mv(il, "ffn_up_shexp.weight", LV().xa_.as<float>(), LV().aq8_.p, LV().mid_.as<float>());
            k_nm_relu2<<<(F + 255) / 256, 256, 0, LV().st_>>>(LV().mid_.as<float>(), (nm_q8_1 *) LV().mid8_.p, F, c_.relu_clamp);
            nm_tr("moe shexp down", il);
            mv(il, "ffn_down_shexp.weight", LV().mid_.as<float>(), LV().mid8_.p, ou + E, false);
        }
    }
    // the router's logits (fp32, this rank's columns) and the latent: one all-reduce of both
    {
        const DevMat & Wg = M(il, "ffn_gate_inp.weight");
        const bool gcut = paired_ && nm_cut_kind(c_, il, "ffn_gate_inp.weight") == NM_COLS;
        nm_tr("moe router", il);
        nm_dbg("router_x", il, LV().xb_.as<float>(), E_);
        if (!nm_no_mv())
            mv_f32(Wg, 0, LV().xb_.as<float>() + (gcut ? (int64_t) LV().rank_ * Wg.L.K : 0), Wg.L.K, LV().glat_.as<float>(), Wg.L.N, 1, LV().st_);
        nm_dbg("router_p", il, LV().glat_.as<float>(), NE);
        mv(il, "ffn_latent_down.weight", LV().xb_.as<float>() + (paired_ ? (int64_t) LV().rank_ * (E_ / 2) : 0),
           (char *) LV().bq8_.p + (paired_ ? (int64_t) LV().rank_ * q8_bytes(E_ / 2) : 0), LV().glat_.as<float>() + NE, false);
        if (paired_ && !nm_nosum()) S().comm->sum(LV().rank_, LV().glat_.as<float>(), (size_t) (NE + L), LV().st_);
    }
    float * logits = LV().glat_.as<float>(), * lat = LV().glat_.as<float>() + NE;
    nm_tr("moe route", il);
    k_nm_route<<<1, 32, 0, LV().st_>>>(logits, V(il, "exp_probs_b.bias"), LV().moe_ids_.as<int>(), LV().moe_w_.as<float>(),
                                  NE, NZ, c_.weights_scale, c_.bias_on_logits ? 1 : 0, lat, (nm_q8_1 *) LV().lat8_.p, L);
    nm_dbg("ffn_moe_logits", il, logits, NE);
    nm_dbg_int("ffn_moe_topk", il, LV().moe_ids_.as<int>(), NZ);
    nm_dbg("ffn_moe_weights_scaled", il, LV().moe_w_.as<float>(), NZ);
    nm_dbg("ffn_latent_down", il, lat, L);
    // the routed experts: up, relu^2 and down in one launch when they are MXFP4 (else three)
    const DevMat & Wu = M(il, "ffn_up_exps.weight"), & Wd = M(il, "ffn_down_exps.weight");
    const int FR = (int) Wu.L.N;   // an expert's rows on this rank
    bool fused = false;
    if (!nm_no_mv() && Wu.L.type == GGML_TYPE_MXFP4 && Wd.L.type == GGML_TYPE_MXFP4 && Wu.L.n_mat == Wd.L.n_mat && FR % 64 == 0 &&
        L % 64 == 0) {
        static const bool nofuse = getenv("G9_NM_NOFUSE") != nullptr;
        if (!nofuse) {
            unsigned * bar = LV().bar_.as<unsigned>();
            const int units = std::max(NZ * (FR / 64), NZ * (L / 64));
            static const int gmax = [] {
                const char * e = getenv("G9_NM_FUSED_G");
                if (e && *e) return atoi(e);
                int cu = 0, d = 0;
                (void) hipGetDevice(&d);
                if (hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, d) != hipSuccess) { (void) hipGetLastError(); cu = 0; }
                return cu > 0 ? std::min(64, cu) : 48;   // the barrier needs every block resident: at most one a CU here
            }();
            const int G = std::max(1, std::min(gmax, units));
            int khz = 0;
            G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, LV().dev_));
            const unsigned long long lim = (unsigned long long) (khz > 0 ? khz : 100000) * 1000ull * 2ull;   // 2 s, then it gives up
            const size_t sm = (size_t) (512 / 64 + 1) * 64 * sizeof(float) + (size_t) (std::max<int64_t>(E_, 1) / 32 * 9 + 32) * 4;
            const unsigned t1 = bar_next_[cur_slot()] + (unsigned) G;
            bar_next_[cur_slot()] += 2u * (unsigned) G;
            nm_tr("moe experts fused", il);
            k_nm_experts<GGML_TYPE_MXFP4><<<G, 512, sm, LV().st_>>>(Wu.d, Wu.L.mat_bytes, Wd.d, Wd.L.mat_bytes, LV().moe_ids_.as<int>(),
                (const block_q8_1 *) LV().lat8_.p, NZ, FR, L, (int) Wu.L.nsb_full, Wu.L.rem, Wu.L.W_tail, Wu.L.rg_bytes, (int) Wd.L.nsb_full, Wd.L.rem,
                Wd.L.W_tail, Wd.L.rg_bytes, (block_q8_1 *) LV().up10_8_.p, LV().dn10_.as<float>(), bar, t1, (int *) bar + 1, lim, c_.relu_clamp,
                LV().moe_w_.as<float>(), LV().lat_.as<float>(), bar_next_[cur_slot()]);
            fused = true;
        }
    }
    if (!fused) {
        nm_tr("moe up_exps", il);
        if (!nm_no_mv() && !mv_q8_ids(Wu, LV().moe_ids_.as<int>(), NZ, LV().lat8_.p, 0, LV().up10_.as<float>(), FR, LV().st_))
            throw std::runtime_error("nemochonk: no expert up matvec (ffn_up_exps)");
        k_nm_relu2<<<(NZ * FR + 255) / 256, 256, 0, LV().st_>>>(LV().up10_.as<float>(), (nm_q8_1 *) LV().up10_8_.p, (int64_t) NZ * FR, c_.relu_clamp);
        nm_tr("moe down_exps", il);
        if (!nm_no_mv() && !mv_q8_ids(Wd, LV().moe_ids_.as<int>(), NZ, LV().up10_8_.p, FR / 32, LV().dn10_.as<float>(), L, LV().st_))
            throw std::runtime_error("nemochonk: no expert down matvec (ffn_down_exps)");
    }
    nm_dbg("ffn_moe_up", il, LV().up10_.as<float>(), NZ * F);
    nm_dbg("ffn_moe_down", il, LV().dn10_.as<float>(), NZ * L);
    if (!fused) {
        nm_tr("moe sum", il);
        k_nm_moe_sum<<<(L + 255) / 256, 256, 0, LV().st_>>>(LV().dn10_.as<float>(), LV().moe_w_.as<float>(), LV().lat_.as<float>(), NZ, L);
    }
    if (paired_ && !nm_nosum()) S().comm->sum(LV().rank_, LV().lat_.as<float>(), (size_t) L, LV().st_);
    nm_dbg("ffn_moe_sum", il, LV().lat_.as<float>(), L);
    nm_tr("moe rmsnorm", il);
    k_nm_norm<<<1, 256, 0, LV().st_>>>(LV().lat_.as<float>(), V(il, "ffn_routed_norm.weight"), LV().lat_.as<float>(), (nm_q8_1 *) LV().lat8_.p, L, c_.eps);
    nm_dbg("ffn_routed_norm", il, LV().lat_.as<float>(), L);
    nm_tr("moe latent_up", il);
    mv(il, "ffn_latent_up.weight", LV().lat_.as<float>() + (paired_ ? (int64_t) LV().rank_ * (L / 2) : 0),
       (char *) LV().lat8_.p + (paired_ ? (int64_t) LV().rank_ * q8_bytes(L / 2) : 0), ou, false);
    if (paired_ && !nm_nosum()) S().comm->sum(LV().rank_, ou, (size_t) 2 * E, LV().st_);   // the routed half and the shared half
    nm_dbg("ffn_routed_up", il, ou, E_);
    return false;
}

void Nemochonk::layer(int il) {
    nm_tr("layer", il, LV().side_ ? (LV().rank_ ? "side r1" : "side r0") : (LV().rank_ ? "side0 r1" : "side0 r0"));
    nm_prof_mark(NM_READ, LV().st_);
    read_hc(il, "hc_attn_read.weight", "attn_norm.weight", LV().xa_.as<float>(), LV().aq8_.p);
    nm_dbg("attn_norm", il, LV().xa_.as<float>(), E_);
    // llama's `shortcut` in the layer's graph: the MoE's read (hc_moe_read + ffn_pre_exp_norm, which feeds both the
    // router and ffn_latent_down) is taken from the streams as they are BEFORE the mixer's write, not after it
    if (c_.n_ff_exp[il])
        read_hc(il, "hc_moe_read.weight", "ffn_pre_exp_norm.weight", LV().xb_.as<float>(), LV().bq8_.p);
    nm_prof_mark(NM_MIXER, LV().st_);
    const bool mx_hc = c_.is_recr[il] ? run_gdp(il) : run_attn(il);   // the mixer's last sum may have written the hc
    nm_dbg("mixer_out", il, LV().out_.as<float>(), E_);
    nm_prof_mark(NM_WRITE, LV().st_);
    if (!mx_hc) write_hc(il, "hc_attn_mix.weight", "hc_attn_write.weight", LV().out_.as<float>());
    nm_dbg("hc_a", il, LV().streams_.as<float>(), 3 * E_);
    if (c_.n_ff[il] || c_.n_ff_exp[il]) {
        nm_prof_mark(NM_FFN, LV().st_);
        if (c_.n_ff_exp[il]) {
            const bool wrote = run_moe(il);   // the fused kernel writes the hyper-connection streams itself
            nm_prof_mark(NM_WRITE, LV().st_);
            if (!wrote) write_hc(il, "hc_ffn_mix.weight", "hc_ffn_write.weight", LV().ou2_.as<float>(), LV().ou2_.as<float>() + E_);
        } else {
            const bool ff_hc = run_ffn(il);
            nm_dbg("ffn_out", il, LV().out_.as<float>(), E_);
            nm_prof_mark(NM_WRITE, LV().st_);
            if (!ff_hc) write_hc(il, "hc_ffn_mix.weight", "hc_ffn_write.weight", LV().out_.as<float>());
        }
    }
    nm_prof_mark(NM_READ, LV().st_);
    nm_dbg("l_out", il, LV().streams_.as<float>(), 3 * E_);
}

// the pass's bases, read on the card by k_nm_step: the barrier counter of a slot, the all-reduce sequence of a pair
// (a rank) and the exchange sequence block of a side (5 a layer: the fused MoE kernel's kinds 0..2, the mixer's 3). Both ranks
// of a pair must run with the same exchange numbers, and the parent hands them out before the two enqueue threads
// P1: one side's bases alone. The pipeline runs a side a thread, so neither the all-sides form nor the MTP calls (home
// side only) may touch another side's counters while that side is enqueueing
void Nemochonk::nm_seq_alloc_side(int s) {
    for (int r = 0; r < NG_; ++r) bar_base_[slot_of(s, r)] = bar_next_[slot_of(s, r)];
    NmComm * C = slots_[slot_of(s, 0)].comm;
    if (C) C->seq_base[0] = C->seq[0], C->seq_base[1] = C->seq[1];
    xbase_[s] = C ? C->xseq_next(5u * (unsigned) (c_.n_layer + 1)) : 0u;   // + the draft layer (N4)
}

void Nemochonk::nm_seq_alloc() {
    for (int s = 0; s < nside_; ++s) nm_seq_alloc_side(s);
}

void Nemochonk::nm_step_write(int s, int r) {
    const int si = slot_of(s, r);
    NmComm * C = slots_[si].comm;
    NmStepD v{};
    v.pos = n_past_;
    v.bar = (int) bar_base_[si];
    v.seq = C ? (int) C->seq_base[r] : 0;
    v.xseq = (int) xbase_[s];
    v.col = nm_col_;
    k_nm_step<<<1, 1, 0, LV().st_>>>(v);
}

// G9_NM_GRAPH=0 or G9_GRAPH=0: every kernel launched one by one. The debug knobs (results read or events recorded
// inside a pass) and the A/B paths have no graph form either
static bool nm_graph_on() {
    static const bool on = [] {
        if (!DGraphs::enabled()) return false;
        if (getenv("G9_NM_GRAPH") && atoi(getenv("G9_NM_GRAPH")) == 0) return false;
        static const char * off[] = {"G9_NM_PROF", "G9_NM_DBG", "G9_NM_TRACE", "G9_NM_FTS", "G9_NM_NOMV", "G9_NM_NOFUSE",
                                     "G9_NM_NOGDPMIX", "G9_NM_NOSUM", "G9_NM_NOSPIN", "G9_PAIR"};
        for (const char * e : off) if (getenv(e) && *getenv(e)) return false;
        return true;
    }();
    return on;
}

uint64_t Nemochonk::nm_graph_key(int si, int r) const {
    const NmLive & v = live_[si];
    uint64_t h = 1469598103934665603ull;   // the card and the kernel choices: what the recorded buffers hold
    auto mix = [&](uint64_t x) { h = (h ^ x) * 1099511628211ull; h ^= h >> 29; };
    mix((uint64_t) si); mix((uint64_t) r); mix((uint64_t) ffn_g_);
    mix((uint64_t) (idx_on_ && n_past_ >= ITK_));   // the selection's kernels are a different graph
    mix((uint64_t) (nm_no_head_ ? 1 : 0));         // the verify's columns: no head in the recorded body (forward_n does it)
    mix((uint64_t) nm_nt_);                        // N1: the columns of the pass (the kernels' nt and the grid shapes)
    mix((uintptr_t) v.streams_.p); mix((uintptr_t) v.bar_.p); mix((uintptr_t) v.logits_.p);
    return h;
}

void Nemochonk::nm_side_kernels(int s) {
    const int lo = s ? cuts_[s - 1] : 0, hi = s + 1 < nside_ ? cuts_[s] : c_.n_layer;
    for (int il = lo; il < hi; ++il) layer(il);
    if (s == home_side() && !nm_no_head_) head();
}

void Nemochonk::nm_run_side(int s, int r) {
    const int si = slot_of(s, r);
    auto body = [&] { nm_side_kernels(s); };
    if (!nm_graph_on()) { body(); return; }
    NmGraphs & G = *dg_[si];
    NmComm * C = slots_[si].comm;
    const uint64_t key = nm_graph_key(si, r);
    const unsigned bar0 = bar_next_[si];
    const uint32_t seq0 = C ? C->seq[r] : 0;
    const bool was = G.dg.has(key);
    const auto tg0 = std::chrono::steady_clock::now();
    G.dg.launch(key, LV().st_, body);
    if (const char * gt = getenv("G9_NM_GRAPH_TRACE")) {
        static int n = 0;
        if (n++ < 40 || getenv("G9_NM_GRAPH_TRACE")[0] == '2')
            fprintf(stderr, "nm graph side %d rank %d nt %d nohead %d: %s %.2f ms (key %llx)\n", s, r, nm_nt_, (int) nm_no_head_,
                    was ? "replay" : "record", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count(),
                    (unsigned long long) key);
    }
    if (!was) {   // recorded by this pass: what it advanced the host's counters by is the replay's advance (a key)
        G.bar_dk[key] = bar_next_[si] - bar0;
        G.seq_dk[key] = (C ? C->seq[r] : 0) - seq0;
    } else {
        bar_next_[si] = bar0 + G.bar_dk[key];
        if (C) C->seq[r] = seq0 + G.seq_dk[key];
    }
}

void Nemochonk::pass(int32_t token) {
    const int ont = nm_nt_;
    nm_nt_ = 1;
    pass_impl(&token, 1);
    nm_nt_ = ont;
}

void Nemochonk::pass_n(const int32_t * toks, int n) {
    if (n < 1 || n > NM_MTP_K) throw std::runtime_error("nemochonk: pass_n 1 .. " + std::to_string(NM_MTP_K) + " tokens");
    const int ont = nm_nt_;
    nm_nt_ = n;
    pass_impl(toks, n);
    nm_nt_ = ont;
}

void Nemochonk::pass_impl(const int32_t * toks, int n) {
    if (!idx_on_ && n_past_ + n > c_.idx_topk)
        throw std::runtime_error("nemochonk: position " + std::to_string(n_past_) + " is past the dense attention limit (" +
                                 std::to_string(c_.idx_topk) + "): the lightning indexer is off or its tensors are missing");
    nm_dbg_cur = n_past_;
    nm_seq_alloc();
    // both ranks enqueue at once: rank 0 on this thread, rank 1 on a worker with its own live state
    if (NG_ > 1) {
        std::thread w;
        werr_ = nullptr;
        w = std::thread([this, toks, n] {
            nm_worker = true;
            try { pass_rank_n(toks, n, 1); } catch (...) { werr_ = std::current_exception(); }
            nm_worker = false;
        });
        try {
            pass_rank_n(toks, n, 0);
        } catch (...) {
            w.join();
            throw;
        }
        w.join();
        if (werr_) { const std::exception_ptr e = werr_; werr_ = nullptr; std::rethrow_exception(e); }
    } else {
        pass_rank_n(toks, n, 0);
    }
    if (nm_fts_on() && n_past_ == nm_fts_pos()) nm_fts_print();
    for (auto & c : comms_) c->check();
}

void Nemochonk::head() {
    const int nt = nm_nt_;
    k_nm_read<<<dim3(1, (unsigned) nt), 512, 0, LV().st_>>>(LV().streams_.as<float>(), Gl("hc_head_read.weight"), Gl("output_norm.weight"),
                                                           LV().xf_.as<float>(), (nm_q8_1 *) LV().xf8_.p, E_, c_.eps);
    nm_dbg("result_norm", -1, LV().xf_.as<float>(), E_);
    const DevMat & W = lm();
    if (!nm_no_mv()) {
        if (W.quant()) mv_q8(W, 0, LV().xf8_.p, E_ / QK8, LV().logits_.as<float>(), W.L.N, nt, LV().st_);
        else mv_f32(W, 0, LV().xf_.as<float>(), E_, LV().logits_.as<float>(), W.L.N, nt, LV().st_);
    }
}

void Nemochonk::pass_rank(int32_t token, int r) { pass_rank_n(&token, 1, r); }

void Nemochonk::pass_rank_n(const int32_t * toks, int n, int r) {
    // the embedding rows to this rank's card of the first side (plain: a copy is not ordered before a replayed graph)
    set_live(slot_of(0, r));
    nm_prof_mark(NM_INIT, LV().st_);
    G9_CK(hipEventSynchronize(LV().pin_ev_));
    for (int c = 0; c < n; ++c) embed_row(f_, *emb_, toks[c], LV().pin_ + (size_t) c * E_);
    G9_CK(hipMemcpyAsync(LV().embd_d_.p, LV().pin_, (size_t) n * E_ * 4, hipMemcpyHostToDevice, LV().st_));
    G9_CK(hipEventRecord(LV().pin_ev_, LV().st_));
    static const float pert = getenv("G9_NM_PERTURB") ? (float) atof(getenv("G9_NM_PERTURB")) : 0.0f;
    nm_dbg("embd", -1, LV().embd_d_.as<float>(), E_);
    if (n == 1)
        k_nm_init<<<(E_ + 255) / 256, 256, 0, LV().st_>>>(LV().embd_d_.as<float>(), LV().streams_.as<float>(), E_, pert);
    else
        k_nm_init_n<<<dim3((E_ + 255) / 256, (unsigned) n), 256, 0, LV().st_>>>(LV().embd_d_.as<float>(), LV().streams_.as<float>(), E_);
    nm_dbg("streams0", -1, LV().streams_.as<float>(), 3 * E_);
    nm_prof_mark(NM_INIT, LV().st_);
    for (int s = 0; s < nside_; ++s) {
        if (s > 0) {
            // the hop: this rank's streams from the previous side's card to the host, then to this side's card
            nm_tr("hop", s);
            set_live(slot_of(s - 1, r));
            nm_prof_mark(NM_HOP, LV().st_);
            // stream-relative copies only: a blocking hipMemcpy (the legacy stream) while the other rank's thread
            // captures its graph makes HIP fail ("the legacy stream would depend on a capturing stream")
            G9_CK(hipStreamSynchronize(LV().st_));
            float * xf = LV().xfer_ + (size_t) (s - 1) * NM_MTP_K * 3 * E_;
            G9_CK(hipMemcpyAsync(xf, LV().streams_.p, (size_t) n * 3 * E_ * 4, hipMemcpyDeviceToHost, LV().st_));
            G9_CK(hipStreamSynchronize(LV().st_));
            set_live(slot_of(s, r));
            G9_CK(hipMemcpyAsync(LV().streams_.p, xf, (size_t) n * 3 * E_ * 4, hipMemcpyHostToDevice, LV().st_));
        }
        set_live(slot_of(s, r));
        nm_step_write(s, r);   // the first token's position and the pass's bases, before anything of the side runs
        nm_run_side(s, r);
    }
    nm_tr("head", -1);
    nm_prof_mark(NM_HEAD, LV().st_);
    set_live(slot_of(home_side(), r));
    nm_prof_pass_done(LV().st_);
}

const float * Nemochonk::decode(int32_t token) {
    pass(token);
    if ((n_past_ & 15) == 0) {   // the fused expert kernel's watchdog: a timed-out barrier means the grid was not resident
        for (int si = 0; si < (int) slots_.size(); ++si) {
            const unsigned * p = live_[si].bar_.as<unsigned>();
            if (!p) continue;
            int e = 0;
            G9_CK(hipSetDevice(slots_[si].dev));
            G9_CK(hipMemcpy(&e, p + 1, sizeof e, hipMemcpyDeviceToHost));
            if (e) throw std::runtime_error("nemochonk: the fused expert kernel's grid barrier timed out (the grid was not resident)");
        }
        G9_CK(hipSetDevice(slots_[0].dev));
    }
    if (mtp_on_) mtp_h_save();   // the trunk's h at this token: the MTP cycle's first draft input
    ++n_past_;
    return LV().logits_.as<float>();   // a pair splits the vocabulary: logits_to_host has the whole row
}

void Nemochonk::logits_to_host(float * out) const {
    for (int r = 0; r < NG_; ++r) {   // the home side's ranks wrote the logits: their streams, then the host's copy of them
        const int si = slot_of(home_side(), r);
        const NmLive & v = live_[si];
        G9_CK(hipSetDevice(v.dev_));
        G9_CK(hipStreamSynchronize(v.st_));
        const size_t n = (size_t) (c_.n_vocab / NG_);
        G9_CK(hipMemcpy(lpin_ + (size_t) r * n, v.logits_.p, n * 4, hipMemcpyDeviceToHost));
    }
    memcpy(out, lpin_, (size_t) c_.n_vocab * 4);
    G9_CK(hipSetDevice(LV().dev_));   // a one-card side: slot_of(0, 0) would not switch it back in set_live
}

void Nemochonk::topk_to_host(int K, int32_t * ids, float * vals) const {
    if (K < 1 || K > 64) throw std::runtime_error("nemochonk: top-k 1..64");
    if (NG_ > 8) throw std::runtime_error("nemochonk: top-k needs at most 8 cards a side");
    const int hn = c_.n_vocab / NG_, nb = (hn + 4095) / 4096, m = nb * K;
    if ((int64_t) (nb + 1) * 64 < m + K) throw std::runtime_error("nemochonk: top-k scratch too small");
    float rv[8][64]; int32_t ri[8][64];
    for (int r = 0; r < NG_; ++r) {
        const NmLive & v = live_[slot_of(home_side(), r)];
        G9_CK(hipSetDevice(v.dev_));
        float * cv = v.tkv_.as<float>(); int * ci = v.tki_.as<int>();
        k_nm_topk<4><<<dim3(nb, 1), 1024, 0, v.st_>>>(v.logits_.as<float>(), nullptr, hn, K, cv, ci, m);
        float * fv = cv + m; int * fi = ci + m;
        k_nm_topk<4><<<dim3(1, 1), 1024, 0, v.st_>>>(cv, ci, m, K, fv, fi, K);   // m <= 32 x 64, P = 4 holds 4096
        G9_CK(hipMemcpyAsync(rv[r], fv, (size_t) K * 4, hipMemcpyDeviceToHost, v.st_));
        G9_CK(hipMemcpyAsync(ri[r], fi, (size_t) K * 4, hipMemcpyDeviceToHost, v.st_));
        G9_CK(hipStreamSynchronize(v.st_));
    }
    G9_CK(hipSetDevice(LV().dev_));   // as the caller's live slot expects
    int pos[8] = {0};
    for (int k = 0; k < K; ++k) {   // the halves' tables merged: the larger value first, the lower id on ties
        int best = -1;
        for (int r = 0; r < NG_; ++r) {
            if (pos[r] >= K) continue;
            if (best < 0) { best = r; continue; }
            const float a = rv[r][pos[r]], b = rv[best][pos[best]];
            if (a > b || (a == b && r * hn + ri[r][pos[r]] < best * hn + ri[best][pos[best]])) best = r;
        }
        if (best < 0) { ids[k] = -1; vals[k] = -INFINITY; continue; }
        ids[k] = best * hn + ri[best][pos[best]];
        vals[k] = rv[best][pos[best]];
        ++pos[best];
    }
}

// ------------------------------------------------------------------ the MTP draft head (the layer blk.<n_layer>)
// llama.cpp's build_mtp in one token's kernels: e = rms(embd(t)) * enorm, h = rms(h_in) * hnorm, x = eh_proj [e; h],
// cur = rms(x) * attn_norm, the attention over the draft's own KV rows (the draft's position is this step's), the
// residual x + attn, then the MoE whose router and latent read rms(x) * ffn_pre_exp_norm (the x BEFORE the attention),
// the sum into the residual, and rms(...) * shared_head_norm on the trunk's own output matrix. The draft's h is the
// next step's h; its logits are the trunk's logits_ (the same split vocabulary).
// G9_NM_MTP_DUMP=<dir>: the draft's KV rows and the chunk's h rows, to compare with a reference
static const char * nm_mtp_dump() { static const char * const v = getenv("G9_NM_MTP_DUMP"); return (v && *v) ? v : nullptr; }
static void nm_mtp_wf(const char * tag, const float * d, size_t n, const char * ext = "f32") {
    const char * dir = nm_mtp_dump();
    if (!dir) return;
    char fn[512];
    snprintf(fn, sizeof fn, "%s/%s.%s", dir, tag, ext);
    if (FILE * f = fopen(fn, "wb")) { fwrite(d, 1, n * (ext[0] == 'f' && ext[1] == '3' ? 4 : 2), f); fclose(f); }
}

void Nemochonk::mtp_ranks(const std::function<void(int)> & fn) {
    if (NG_ > 1) {
        std::thread w;
        werr_ = nullptr;
        w = std::thread([this, &fn] {
            nm_worker = true;
            try { fn(1); } catch (...) { werr_ = std::current_exception(); }
            nm_worker = false;
        });
        try { fn(0); } catch (...) { w.join(); throw; }
        w.join();
        if (werr_) { const std::exception_ptr e = werr_; werr_ = nullptr; std::rethrow_exception(e); }
    } else {
        fn(0);
    }
}

const float * Nemochonk::mtp_step(int32_t token, int pos, int hsrc, bool head) {
    if (!mtp_on_) throw std::runtime_error("nemochonk: no MTP head loaded");
    if (pos < 0 || pos > o_.n_ctx) throw std::runtime_error("nemochonk: draft position " + std::to_string(pos) + " is outside the context");
    const int il = c_.n_layer, E = E_;
    const int ontsv = nm_nt_;
    nm_nt_ = 1;   // the draft's layer is one column (the decode kernels' nt = 1 path)
    nm_dbg_cur = pos;
    mtp_dpos_ = pos;
    nm_seq_alloc_side(home_side());   // the draft runs on the home side's slots
    const bool tr = getenv("G9_NM_MTP_SYNC") != nullptr;   // debug: a sync a phase, the last one reached a rank
    mtp_ranks([&](int r) {
        const int si = slot_of(home_side(), r);
        nm_live(si);
        NmMtp & B = mtp_b_[si];
        const auto t0 = std::chrono::steady_clock::now();
        auto phk = [&](const char * w) {
            if (!tr) return;
            G9_CK(hipStreamSynchronize(LV().st_));
            fprintf(stderr, "nm mtp r%d pos %d: %s %.1f ms\n", r, pos, w,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            fflush(stderr);
        };
        const float * h_in = hsrc == 0 ? B.ht_.as<float>() : hsrc == 1 ? B.h_.as<float>() : B.hr_.as<float>() + (size_t) (hsrc - 2) * E;
        {   // the draft's position for the KV store, the attention and the indexer (they read the step off the card)
            NmStepD v{};
            v.pos = pos;
            v.bar = (int) bar_base_[si];
            v.xseq = (int) xbase_[home_side()];
            NmComm * C = S().comm;
            v.seq = C ? (int) C->seq_base[r] : 0;
            k_nm_step<<<1, 1, 0, LV().st_>>>(v);
        }
        G9_CK(hipEventSynchronize(LV().pin_ev_));   // the pinned stage: the trunk's last pass may still be reading it
        embed_row(f_, *emb_, token, LV().pin_);
        G9_CK(hipMemcpyAsync(LV().embd_d_.p, LV().pin_, (size_t) E * 4, hipMemcpyHostToDevice, LV().st_));
        G9_CK(hipEventRecord(LV().pin_ev_, LV().st_));
        phk("embed");
        if (tr) {
            NmStepD hstep{};
            G9_CK(hipMemcpyFromSymbol(&hstep, g_nm_step, sizeof hstep));
            fprintf(stderr, "nm mtp r%d card step: pos %d bar %d seq %d xseq %d (v.seq %d)\n", r, hstep.pos, hstep.bar, hstep.seq,
                    hstep.xseq, (int) (S().comm ? S().comm->seq_base[r] : 0));
            fflush(stderr);
        }
        k_nm_norm<<<1, 256, 0, LV().st_>>>(LV().embd_d_.as<float>(), V(il, "nextn.enorm.weight"), B.e_.as<float>(), nullptr, E, c_.eps);
        k_nm_norm<<<1, 256, 0, LV().st_>>>(h_in, V(il, "nextn.hnorm.weight"), B.hh_.as<float>(), nullptr, E, c_.eps);
        G9_CK(hipMemcpyAsync(B.eh_.p, B.e_.p, (size_t) E * 4, hipMemcpyDeviceToDevice, LV().st_));
        G9_CK(hipMemcpyAsync(B.eh_.as<float>() + E, B.hh_.p, (size_t) E * 4, hipMemcpyDeviceToDevice, LV().st_));
        quantize_q8_1(B.eh_.as<float>(), B.eh8_.p, (int64_t) 2 * E, 1, LV().st_);
        mv(il, "nextn.eh_proj.weight", B.eh_.as<float>(), B.eh8_.p, B.x_.as<float>());   // mirrored: no pair sum
        nm_dbg("mtp_hin", il, h_in, E);
        nm_dbg("mtp_x", il, B.x_.as<float>(), E);
        phk("eh_proj");
        k_nm_norm<<<1, 256, 0, LV().st_>>>(B.x_.as<float>(), V(il, "attn_norm.weight"), LV().xa_.as<float>(),
                                          (nm_q8_1 *) LV().aq8_.p, E, c_.eps);
        run_attn(il);   // -> LV().out_: the attention's output (no hyper-connection write)
        nm_dbg("mtp_ao", il, LV().out_.as<float>(), E);
        phk("attn");
        if (nm_mtp_dump() && r == 0) {   // the draft's KV rows 0 .. pos (halves -> floats)
            std::vector<__half> hk((size_t) (pos + 1) * HD_), hv((size_t) (pos + 1) * HD_);
            std::vector<float> fk(hk.size()), fv(hv.size());
            G9_CK(hipStreamSynchronize(LV().st_));
            G9_CK(hipMemcpy(hk.data(), S().kvk[il].p, hk.size() * 2, hipMemcpyDeviceToHost));
            G9_CK(hipMemcpy(hv.data(), S().kvv[il].p, hv.size() * 2, hipMemcpyDeviceToHost));
            for (size_t i = 0; i < hk.size(); ++i) { fk[i] = __half2float(hk[i]); fv[i] = __half2float(hv[i]); }
            char t[64];
            snprintf(t, sizeof t, "k.%03d", pos);
            nm_mtp_wf(t, fk.data(), fk.size());
            snprintf(t, sizeof t, "v.%03d", pos);
            nm_mtp_wf(t, fv.data(), fv.size());
        }
        G9_CK(hipMemcpyAsync(B.res_.p, B.x_.p, (size_t) E * 4, hipMemcpyDeviceToDevice, LV().st_));
        k_nm_add<<<(E + 255) / 256, 256, 0, LV().st_>>>(B.res_.as<float>(), LV().out_.as<float>(), E);
        k_nm_norm<<<1, 256, 0, LV().st_>>>(B.res_.as<float>(), V(il, "ffn_norm.weight"), LV().xa_.as<float>(),
                                          (nm_q8_1 *) LV().aq8_.p, E, c_.eps);
        k_nm_norm<<<1, 256, 0, LV().st_>>>(B.x_.as<float>(), V(il, "ffn_pre_exp_norm.weight"), LV().xb_.as<float>(),
                                          (nm_q8_1 *) LV().bq8_.p, E, c_.eps);
        nm_dbg("mtp_res", il, B.res_.as<float>(), E);
        nm_dbg("mtp_routed", il, LV().xb_.as<float>(), E);
        phk("residual");
        nm_ffn_res = B.res_.as<float>();   // the fused draft MoE adds the routed + shared update here
        const bool fused = run_moe(il);    // -> LV().ou2_ (unfused): the routed and the shared expert's outputs
        nm_ffn_res = nullptr;
        if (!fused) {
            nm_dbg("mtp_moe", il, LV().ou2_.as<float>(), 2 * E);
            k_nm_add<<<(E + 255) / 256, 256, 0, LV().st_>>>(B.res_.as<float>(), LV().ou2_.as<float>(), E);
            k_nm_add<<<(E + 255) / 256, 256, 0, LV().st_>>>(B.res_.as<float>(), LV().ou2_.as<float>() + E, E);
        }
        phk("moe");
        k_nm_norm<<<1, 256, 0, LV().st_>>>(B.res_.as<float>(), V(il, "nextn.shared_head_norm.weight"), B.h_.as<float>(),
                                          (nm_q8_1 *) B.h8_.p, E, c_.eps);
        nm_dbg("mtp_h", il, B.h_.as<float>(), E);
        phk("h");
        if (head) {   // the trunk's output matrix: this rank's half of the vocabulary (set_mtp_vocab: its first ids)
            const int hn = c_.n_vocab / NG_, rows = mtp_vocab_ > 0 ? std::min(hn, std::max(0, mtp_vocab_ - r * hn)) : hn;
            if (rows > 0) {
                const DevMat & W = mtp_vocab_ > 0 ? slots_[si].w.mat("mtp.head.weight") : lm();
                if (!nm_no_mv()) {
                    if (W.quant()) mv_q8(W, 0, B.h8_.p, E / QK8, LV().logits_.as<float>(), W.L.N, 1, LV().st_);
                    else mv_f32(W, 0, B.h_.as<float>(), E, LV().logits_.as<float>(), W.L.N, 1, LV().st_);
                }
                nm_dbg("mtp_logits", il, LV().logits_.as<float>(), W.L.N);
            }
        }
    });
    mtp_dpos_ = -1;
    nm_nt_ = ontsv;
    for (auto & c : comms_) c->check();
    if (getenv("G9_NM_MTP_TRACE"))
        fprintf(stderr, "nm mtp step pos %d tok %d hsrc %d: pair sums %u %u, bar %u\n", pos, token, hsrc,
                comms_.empty() ? 0u : comms_[home_side()]->seq[0], comms_.empty() ? 0u : comms_[home_side()]->seq[1],
                bar_next_[slot_of(home_side(), 0)]);
    return mtp_b_[slot_of(home_side(), 0)].h_.as<float>();
}

// N4: the draft layer over n pairs (n columns of the draft layer in one pass, the verify's kernels at nt = n). Pair i
// pairs the h of position pos0 + i - 1 with the token at pos0 + i; the draft layer's KV rows for the n positions are
// written first (as the verify's are), so later pairs' attention sees the earlier ones.
const float * Nemochonk::mtp(int hsrc, int hrow, const int32_t * toks, int n, int pos0, bool want_logits, int emb_off,
                             bool kv_only) {
    if (!mtp_on_) throw std::runtime_error("nemochonk: no MTP head loaded");
    if (n < 1 || n > NM_MTP_K) throw std::runtime_error("nemochonk: mtp pairs 1 .. " + std::to_string(NM_MTP_K));
    if (pos0 < 0 || pos0 + n > o_.n_ctx + 1) throw std::runtime_error("nemochonk: draft position " + std::to_string(pos0) + " is outside the context");
    const int il = c_.n_layer, E = E_;
    if (n > 1 && !mffn_ok(il)) {   // the draft layer's MoE is the fused kernel at nt (its unfused path is one column)
        for (int i = 0; i < n; ++i)
            mtp(i == 0 ? hsrc : 1, hrow + i, toks + i, 1, pos0 + i, want_logits && i == n - 1, emb_off >= 0 ? emb_off + i : -1,
                kv_only);
        return mtp_b_[slot_of(home_side(), 0)].h_.as<float>();
    }
    const int ontsv = nm_nt_;
    nm_nt_ = n;
    nm_dbg_cur = pos0;
    mtp_dpos_ = pos0;
    nm_seq_alloc_side(home_side());
    auto body = [&](int r) {
        const int si = slot_of(home_side(), r);
        nm_live(si);
        NmMtp & B = mtp_b_[si];
        const bool tr = getenv("G9_NM_MTP_SYNC") != nullptr;   // debug: a sync a phase (inflates the total)
        const auto t0 = std::chrono::steady_clock::now();
        auto phk = [&](const char * w) {
            if (!tr) return;
            G9_CK(hipStreamSynchronize(LV().st_));
            fprintf(stderr, "nm mtp n%d r%d pos %d: %s %.1f ms\n", n, r, pos0, w,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            fflush(stderr);
        };
        const float * h_in = hsrc == 0 ? B.ht_.as<float>() : hsrc == 1 ? B.h_.as<float>() : hsrc >= 2 ? B.hr_.as<float>() + (size_t) (hsrc - 2) * E
                                                                                       : LV().xf_.as<float>() + (size_t) hrow * E;
        {   // the draft's positions: the attention / KV store / indexer read the step, the fused MoE its barrier base
            // and its exchange sequence (5 numbers a layer: the draft layer is layer n_layer)
            NmStepD v{};
            v.pos = pos0;
            v.bar = (int) bar_base_[si];
            v.xseq = (int) xbase_[home_side()];
            NmComm * C = S().comm;
            v.seq = C ? (int) C->seq_base[r] : 0;
            k_nm_step<<<1, 1, 0, LV().st_>>>(v);
        }
        const float * esrc = nullptr;
        if (emb_off >= 0) esrc = B.emb_.as<float>() + (size_t) emb_off * E;   // N4b: the chunk's rows, already copied
        else {   // the n tokens' embeddings, one copy
            G9_CK(hipEventSynchronize(LV().pin_ev_));   // the pinned stage: the trunk's last pass may still be reading it
            for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], LV().pin_ + (size_t) i * E);
            G9_CK(hipMemcpyAsync(LV().embd_d_.p, LV().pin_, (size_t) n * E * 4, hipMemcpyHostToDevice, LV().st_));
            G9_CK(hipEventRecord(LV().pin_ev_, LV().st_));
            esrc = LV().embd_d_.as<float>();
        }
        phk("embed");
        k_nm_norm<<<dim3(1, (unsigned) n), 256, 0, LV().st_>>>(esrc, V(il, "nextn.enorm.weight"), B.e_.as<float>(), nullptr, E, c_.eps);
        k_nm_norm<<<dim3(1, (unsigned) n), 256, 0, LV().st_>>>(h_in, V(il, "nextn.hnorm.weight"), B.hh_.as<float>(), nullptr, E, c_.eps);
        for (int i = 0; i < n; ++i) {   // the concatenation a pair: [e_i ; hh_i] (eh_ is [n][2E])
            uint8_t * eh = (uint8_t *) B.eh_.p;
            const uint8_t * ep = (const uint8_t *) B.e_.p, * hp = (const uint8_t *) B.hh_.p;
            G9_CK(hipMemcpyAsync(eh + (size_t) i * 2 * E * 4, ep + (size_t) i * E * 4, (size_t) E * 4, hipMemcpyDeviceToDevice, LV().st_));
            G9_CK(hipMemcpyAsync(eh + (size_t) (2 * i + 1) * E * 4, hp + (size_t) i * E * 4, (size_t) E * 4, hipMemcpyDeviceToDevice, LV().st_));
        }
        quantize_q8_1(B.eh_.as<float>(), B.eh8_.p, (int64_t) 2 * E, n, LV().st_);
        phk("concat+q8");
        mv(il, "nextn.eh_proj.weight", B.eh_.as<float>(), B.eh8_.p, B.x_.as<float>());   // mirrored: no pair sum
        phk("eh_proj");
        k_nm_norm<<<dim3(1, (unsigned) n), 256, 0, LV().st_>>>(B.x_.as<float>(), V(il, "attn_norm.weight"), LV().xa_.as<float>(),
                                                              (nm_q8_1 *) LV().aq8_.p, E, c_.eps);
        if (kv_only) {   // the prompt's draft rows: this layer's KV (and the indexer's keys) alone -- the draft's own h
            // is never read (the pairs take the trunk's h rows), so no attention, no MoE, no head
            const int hd = HD_;
            if (nm_no_mv() || !mv_q8_pair(M(il, "attn_k.weight"), LV().aq8_.p, LV().kd_.as<float>(), M(il, "attn_v.weight"),
                                          LV().aq8_.p, LV().vd_.as<float>(), LV().st_, n, E / 32, hd)) {
                mv(il, "attn_k.weight", LV().xa_.as<float>(), LV().aq8_.p, LV().kd_.as<float>(), true, nullptr, nullptr, E, hd);
                mv(il, "attn_v.weight", LV().xa_.as<float>(), LV().aq8_.p, LV().vd_.as<float>(), true, nullptr, nullptr, E, hd);
            }
            k_nm_kv_store_m<<<(unsigned) n, 256, 0, LV().st_>>>(LV().kd_.as<float>(), LV().vd_.as<float>(), S().kvk[il].as<__half>(),
                                                               S().kvv[il].as<__half>(), hd, hd, hd);
            if (idx_on_) {   // the indexer's key rows (its queries and weights are the draft's own business)
                mv(il, "indexer.attn_k.weight", LV().xa_.as<float>(), LV().aq8_.p, LV().idxk1_.as<float>(), true, nullptr, nullptr, E,
                   NM_ID);
                k_nm_idx_kln<true><<<(unsigned) n, 32, 0, LV().st_>>>(LV().idxk1_.as<float>(), V(il, "indexer.k_norm.weight"),
                                                                     V(il, "indexer.k_norm.bias"), S().idxk[il].as<__half>(), 0,
                                                                     c_.ln_eps);
            }
            phk("kv");
            return;
        }
        run_attn(il);   // -> LV().out_ (the attention's output; the draft layer has no hyper-connection write)
        phk("attn");
        G9_CK(hipMemcpyAsync(B.res_.p, B.x_.p, (size_t) n * E * 4, hipMemcpyDeviceToDevice, LV().st_));
        k_nm_add<<<(n * E + 255) / 256, 256, 0, LV().st_>>>(B.res_.as<float>(), LV().out_.as<float>(), (int64_t) n * E);
        k_nm_norm<<<dim3(1, (unsigned) n), 256, 0, LV().st_>>>(B.res_.as<float>(), V(il, "ffn_norm.weight"), LV().xa_.as<float>(),
                                                              (nm_q8_1 *) LV().aq8_.p, E, c_.eps);
        k_nm_norm<<<dim3(1, (unsigned) n), 256, 0, LV().st_>>>(B.x_.as<float>(), V(il, "ffn_pre_exp_norm.weight"), LV().xb_.as<float>(),
                                                              (nm_q8_1 *) LV().bq8_.p, E, c_.eps);
        phk("residual");
        nm_ffn_res = B.res_.as<float>();   // the fused draft MoE adds the routed + shared update here
        const bool fused = run_moe(il);
        nm_ffn_res = nullptr;
        phk("moe");
        if (!fused) {   // the unfused MoE: its two halves of ou2_, a column at a time
            for (int i = 0; i < n; ++i) {
                k_nm_add<<<(E + 255) / 256, 256, 0, LV().st_>>>(B.res_.as<float>() + (size_t) i * E, LV().ou2_.as<float>() + (size_t) i * 2 * E,
                                                                E);
                k_nm_add<<<(E + 255) / 256, 256, 0, LV().st_>>>(B.res_.as<float>() + (size_t) i * E,
                                                                LV().ou2_.as<float>() + (size_t) i * 2 * E + E, E);
            }
        }
        k_nm_norm<<<1, 256, 0, LV().st_>>>(B.res_.as<float>() + (size_t) (n - 1) * E, V(il, "nextn.shared_head_norm.weight"), B.h_.as<float>(),
                                          (nm_q8_1 *) B.h8_.p, E, c_.eps);
        phk("h");
        if (want_logits) {   // the trunk's output matrix: this rank's half of the vocabulary (set_mtp_vocab: its first ids)
            const int hn = c_.n_vocab / NG_, rows = mtp_vocab_ > 0 ? std::min(hn, std::max(0, mtp_vocab_ - r * hn)) : hn;
            if (rows > 0) {
                const DevMat & W = mtp_vocab_ > 0 ? slots_[si].w.mat("mtp.head.weight") : lm();
                if (!nm_no_mv()) {
                    if (W.quant()) mv_q8(W, 0, B.h8_.p, E / QK8, LV().logits_.as<float>(), W.L.N, 1, LV().st_);
                    else mv_f32(W, 0, B.h_.as<float>(), E, LV().logits_.as<float>(), W.L.N, 1, LV().st_);
                }
            }
        }
    };
    // one host thread is faster here than two: the two rank threads contend on the launch path, and the priming loop
    // makes 54 of these calls a chunk (G9_NM_MTP_SEQ=0: the threads)
    static const bool seq = !getenv("G9_NM_MTP_SEQ") || atoi(getenv("G9_NM_MTP_SEQ")) != 0;
    if (seq) {
        for (int r = 0; r < NG_; ++r) body(r);
        nm_live(slot_of(home_side(), 0));
    } else {
        mtp_ranks(body);
    }
    mtp_dpos_ = -1;
    nm_nt_ = ontsv;
    for (auto & c : comms_) c->check();
    return mtp_b_[slot_of(home_side(), 0)].h_.as<float>();
}

const float * Nemochonk::mtp_h() const { return mtp_on_ ? mtp_b_[slot_of(home_side(), 0)].h_.as<float>() : nullptr; }

// the trunk's h at the last position (after a decode: the head's own read, in xf_): the cycle's first draft input
void Nemochonk::mtp_h_save() {
    for (int r = 0; r < NG_; ++r) {
        const int si = slot_of(home_side(), r);
        nm_live(si);
        G9_CK(hipMemcpyAsync(mtp_b_[si].ht_.p, live_[si].xf_.p, (size_t) E_ * 4, hipMemcpyDeviceToDevice, live_[si].st_));
    }
    nm_live(slot_of(home_side(), 0));
}

// the prompt's draft rows: the trunk's chunk (positions pos0 .. pos0 + P - 1) gives the h rows; the draft's row at a
// position q is the layer over (h of q - 1, the token at q). G9_NM_MTP_PRIME=0: no rows (the draft then attends only to
// the rows its own steps write: the draft is only ever a suggestion, the verify does not change)
static bool nm_mtp_prime_on() { return !getenv("G9_NM_MTP_PRIME") || atoi(getenv("G9_NM_MTP_PRIME")) != 0; }

void Nemochonk::mtp_read_h(int P) {
    const int E = E_;
    for (int r = 0; r < NG_; ++r) {   // the chunk's h rows, on the home side's cards
        const int si = slot_of(home_side(), r);
        NmPf & pf = pf_[si];
        NmMtp & B = mtp_b_[si];
        if (B.hr_.n < (size_t) P * E * 4) B.hr_.alloc((size_t) P * E * 4);
        nm_live(si);
        const hipStream_t st = live_[si].st_;
        k_nm_read<<<dim3(1, P), 512, 0, st>>>(pf.streams_.as<float>(), slots_[si].w.vec("hc_head_read.weight"),
                                              slots_[si].w.vec("output_norm.weight"), B.hr_.as<float>(), nullptr, E, c_.eps);
        G9_CK(hipMemcpyAsync(B.ht_.p, B.hr_.as<float>() + (size_t) (P - 1) * E, (size_t) E * 4, hipMemcpyDeviceToDevice, st));
        if (nm_mtp_dump() && r == 0) {
            std::vector<float> h((size_t) P * E);
            G9_CK(hipStreamSynchronize(st));
            G9_CK(hipMemcpy(h.data(), B.hr_.as<float>(), h.size() * 4, hipMemcpyDeviceToHost));
            nm_mtp_wf("hrows", h.data(), h.size());
        }
    }
    nm_live(slot_of(home_side(), 0));
}

void Nemochonk::mtp_prime(const int32_t * toks, int P, int pos0) {
    if (!mtp_on_ || !nm_mtp_prime_on()) return;
    // a draft step a position (head false: the logits are not needed). The row at pos0 pairs the token with the h of the
    // token before it: the previous chunk's last h (ht_, still that one here). Position 0 has no h before it: its row
    // stays as it was (the draft's attention reads it as one key of thousands)
    const int E = E_;
    const bool tr = getenv("G9_NM_MTP_TRACE") != nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    auto ms = [&]() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
    if (pos0 > 0) mtp_step(toks[0], pos0, 0, false);
    const double t_step = ms();
    mtp_read_h(P);   // this chunk's h rows (hr_) and its last h into ht_
    const double t_h = ms();
    // N4b: the chunk's embeddings once on the host, one async copy a rank: the pairs' loop then never syncs (its
    // per-call embed sync kept the host behind the GPU and cost most of a chunk's prefill)
    {
        const size_t need = (size_t) P * E;
        for (int r = 0; r < NG_; ++r) {   // the previous chunk's copies out of the stage: an event on its own card
            const int si = slot_of(home_side(), r);
            nm_live(si);
            if (!mtp_hrow_ev_[r]) G9_CK(hipEventCreateWithFlags(&mtp_hrow_ev_[r], hipEventDisableTiming));
            else G9_CK(hipEventSynchronize(mtp_hrow_ev_[r]));
        }
        if (mtp_hrow_n_ < need) {
            if (mtp_hrow_) G9_CK(hipHostFree(mtp_hrow_));
            G9_CK(hipHostMalloc((void **) &mtp_hrow_, need * 4, hipHostMallocDefault));
            mtp_hrow_n_ = need;
        }
        for (int i = 0; i < P; ++i) embed_row(f_, *emb_, toks[i], mtp_hrow_ + (size_t) i * E);
        for (int r = 0; r < NG_; ++r) {
            const int si = slot_of(home_side(), r);
            NmMtp & B = mtp_b_[si];
            nm_live(si);
            if (B.emb_.n < need * 4) B.emb_.alloc(need * 4);
            G9_CK(hipMemcpyAsync(B.emb_.p, mtp_hrow_, need * 4, hipMemcpyHostToDevice, live_[si].st_));
            G9_CK(hipEventRecord(mtp_hrow_ev_[r], live_[si].st_));
        }
        nm_live(slot_of(home_side(), 0));
    }
    const double t_e = ms();
    // N4: the rest of the chunk as pairs, NM_MTP_K at a time (pair at pos0 + i: h row i - 1, token i)
    int calls = 0;
    double in_call = 0;
    for (int i = 1; i < P; i += NM_MTP_K, ++calls) {
        const auto tc = std::chrono::steady_clock::now();
        mtp(2 + i - 1, 0, toks + i, std::min(NM_MTP_K, P - i), pos0 + i, false, i, true);
        in_call += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
    }
    if (tr) fprintf(stderr, "nm mtp prime chunk P %d pos0 %d: step %.1f, h rows %.1f, emb %.1f, %d pair calls %.1f ms (in the calls %.1f)\n",
                    P, pos0, t_step, t_h - t_step, t_e - t_h, calls, ms() - t_e, in_call);
    mtp_n_ = pos0 + P;
}

// the recurrent state's snapshot (the MTP verify: the drafted tokens' chunk is committed at once, so a rejected draft
// needs the accepted prefix's state back; the KV rows and the indexer keys are positional and simply rewritten)
size_t Nemochonk::state_bytes() {
    size_t b = 0;
    for (auto & r : state_regions()) b += r.bytes;
    return b;
}

void Nemochonk::state_save(void * host) {
    // every card's copies are enqueued before any card is waited on: the cards copy at once (a card a wait was 10x)
    uint8_t * p = (uint8_t *) host;
    for (int si = 0; si < (int) slots_.size(); ++si) {   // the same order as state_regions()
        const NmSlot & T = slots_[si];
        const hipStream_t st = live_[si].st_;
        nm_live(si);
        for (int il = 0; il < c_.n_layer; ++il) {
            if (!c_.is_recr[il] || side_of_layer(il) != T.side) continue;
            if (T.ssm[il].p) { G9_CK(hipMemcpyAsync(p, T.ssm[il].p, T.ssm[il].n, hipMemcpyDeviceToHost, st)); p += T.ssm[il].n; }
            if (T.convs[il].p) { G9_CK(hipMemcpyAsync(p, T.convs[il].p, T.convs[il].n, hipMemcpyDeviceToHost, st)); p += T.convs[il].n; }
        }
    }
    for (int si = 0; si < (int) slots_.size(); ++si) G9_CK(hipStreamSynchronize(live_[si].st_));
    nm_live(slot_of(home_side(), 0));
}

void Nemochonk::state_restore(const void * host) {
    const uint8_t * p = (const uint8_t *) host;
    for (int si = 0; si < (int) slots_.size(); ++si) {
        const NmSlot & T = slots_[si];
        const hipStream_t st = live_[si].st_;
        nm_live(si);
        for (int il = 0; il < c_.n_layer; ++il) {
            if (!c_.is_recr[il] || side_of_layer(il) != T.side) continue;
            if (T.ssm[il].p) { G9_CK(hipMemcpyAsync(T.ssm[il].p, p, T.ssm[il].n, hipMemcpyHostToDevice, st)); p += T.ssm[il].n; }
            if (T.convs[il].p) { G9_CK(hipMemcpyAsync(T.convs[il].p, p, T.convs[il].n, hipMemcpyHostToDevice, st)); p += T.convs[il].n; }
        }
    }
    for (int si = 0; si < (int) slots_.size(); ++si) G9_CK(hipStreamSynchronize(live_[si].st_));
    nm_live(slot_of(home_side(), 0));
}

// the same snapshot in VRAM: each card copies its own GDP rows on its own stream (a device copy, no host round trip and no
// wait: the copy is ordered before the chunk's kernels on that stream and after the previous cycle's)


// the accepted prefix of forward_n's columns (N1): the state goes back to the pass's start and the recurrent layers
// re-run over the accepted prefix from the rows the mixer saved (ksav)
void Nemochonk::commit(int a) {
    if (a < 1 || a > pf_last_P_) throw std::runtime_error("nemochonk: commit " + std::to_string(a) + " of the last chunk's " + std::to_string(pf_last_P_));
    if (nm_vbase_ >= 0) {   // N1: forward_n's verify. The accepted prefix's recurrent layers are re-run from what each
                            // column saved (its xa and pre-conv qkv row); the nt columns never wrote the state, the
                            // fallback did and comes back to the snapshot
        if (nm_vsnap_) state_restore_vram();
        const bool ctr = getenv("G9_NM_COMMIT_TRACE") != nullptr;
        mtp_ranks([&](int r) {
            for (int s = 0; s < nside_; ++s) {
                const int lo = s ? cuts_[s - 1] : 0, hi = s + 1 < nside_ ? cuts_[s] : c_.n_layer;
                const int si = slot_of(s, r);
                NmSlot & T = slots_[si];
                bool any = false;
                for (int il = lo; il < hi; ++il) any = any || (c_.is_recr[il] && T.ksav[il].p);
                if (!any) continue;
                nm_live(si);
                const int D = conv_dim_r();
                const int per = E_ + D;   // a column's saved row (xa then the raw qkv), floats
                for (int il = lo; il < hi; ++il) {
                    if (!c_.is_recr[il] || !T.ksav[il].p) continue;
                    const float * ks = T.ksav[il].as<float>();
                    float * qkv = (float *) (ks + E_);
                    if (ctr && r == 0 && il == lo + 3)
                        fprintf(stderr, "nm commit: rank %d si %d il %d ks %p qkv %p ssm %p barn %u base %u\n", r, si, il,
                                (const void *) ks, (void *) qkv, T.ssm[il].p, bar_next_[si], bar_base_[si]);
                    // one launch a layer, a columns: the mixer's own recurrence over the accepted prefix
                    gdp_mix_run(il, ks, qkv, a, per, per);
                }
            }
        });
        n_past_ = nm_vbase_ + a;
        nm_vbase_ = -1;
        nm_live(slot_of(home_side(), 0));
        return;
    }
    throw std::runtime_error("nemochonk: commit needs a forward_n pass");
}

void Nemochonk::nm_sum_stats(unsigned long long * out) const {
    unsigned long long z[4] = {0, 0, 0, 0}, v[4] = {0, 0, 0, 0};
    G9_CK(hipMemcpyFromSymbol(v, g_nm_wsum, sizeof v));
    G9_CK(hipMemcpyToSymbol(g_nm_wsum, z, sizeof z));
    for (int i = 0; i < 4; ++i) out[i] = v[i];
}

int Nemochonk::nm_bar_err() {
    for (int si = 0; si < (int) slots_.size(); ++si) G9_CK(hipStreamSynchronize(live_[si].st_));
    int worst = 0;
    for (int si = 0; si < (int) slots_.size(); ++si) {
        const unsigned * p = live_[si].bar_.as<unsigned>();
        if (!p) continue;
        int e = 0;
        G9_CK(hipSetDevice(slots_[si].dev));
        G9_CK(hipMemcpy(&e, p + 1, sizeof e, hipMemcpyDeviceToHost));
        if (e) { fprintf(stderr, "nm bar err si %d: %d (bar %u base %u)\n", si, e, bar_next_[si], bar_base_[si]); worst += e; }
    }
    return worst;
}

// N1: the verify as the decode pass, one column a token. Each column is decode()'s own kernels (so a column's rows are
// the ones decode would write), the state advances column by column as decode's would (the mixer saves what commit(a)
// re-runs a prefix from: the column's xa and pre-conv qkv row in ksav), and the head's rows are kept: the n
// output-normed h rows in xf_ (h_n(i)) and one n-column logits matvec after them (logits_n(i)). n_past_ is not advanced:
// commit(a) sets it to the accepted prefix
void Nemochonk::forward_n(const int32_t * toks, int n) {
    if (!mtp_on_) throw std::runtime_error("nemochonk: forward_n needs the MTP head's scratch (the ksav rows)");
    if (n < 1 || n > NM_MTP_K) throw std::runtime_error("nemochonk: forward_n 1 .. " + std::to_string(NM_MTP_K) + " tokens");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("nemochonk: context full");
    const int base = n_past_;
    const bool od = nm_defer_, oh = nm_no_head_;
    if (!nm_tl_live) set_live(slot_of(home_side(), 0));
    nm_vbase_ = base;
    nm_defer_ = true;
    const bool nt = n > 1 && nm_nt_possible(base, n);
    // N6b: the nt columns keep the state in the kernel (nostate) -- commit(a) writes the accepted prefix's, so the pass
    // leaves the state where it found it: no snapshot, no restore. The one-column-a-pass fallback (G9_NM_NT=0) does
    // advance the state, so it keeps the snapshot.
    nm_vsnap_ = !nt;
    if (nm_vsnap_) state_save_vram();
    if (getenv("G9_NM_NT_DBG")) fprintf(stderr, "nm forward_n n %d base %d: %s\n", n, base, nt ? "nt columns" : "one column a pass");
    if (nt) {
        // N1: one pass, n columns: decode's own kernels with a column count (their rows and the state are decode's)
        nm_no_head_ = false;
        nm_col_ = 0;
        pass_n(toks, n);   // the head is in the pass (its n h rows and n logit rows)
    } else {
        nm_no_head_ = true;
        for (int i = 0; i < n; ++i) {
            n_past_ = base + i;
            nm_col_ = i;
            pass(toks[i]);
            for (int r = 0; r < NG_; ++r) {   // the column's output-normed h row into xf_ row i
                const int si = slot_of(home_side(), r);
                nm_live(si);
                NmLive & v = live_[si];
                k_nm_read<<<1, 512, 0, v.st_>>>(v.streams_.as<float>(), slots_[si].w.vec("hc_head_read.weight"),
                                                slots_[si].w.vec("output_norm.weight"), v.xf_.as<float>() + (size_t) i * E_,
                                                (nm_q8_1 *) v.xf8_.p + (size_t) i * (q8_bytes(E_) / sizeof(nm_q8_1)), E_, c_.eps);
            }
        }
        n_past_ = base; nm_col_ = 0;
        for (int r = 0; r < NG_; ++r) {   // the n logit rows: one n-column matvec (mv_q8's columns are decode's own sums)
            const int si = slot_of(home_side(), r);
            nm_live(si);
            NmLive & v = live_[si];
            const DevMat & W = lm();
            if (!nm_no_mv()) {
                if (W.quant()) mv_q8(W, 0, v.xf8_.p, E_ / QK8, v.logits_.as<float>(), W.L.N, n, v.st_);
                else mv_f32(W, 0, v.xf_.as<float>(), E_, v.logits_.as<float>(), W.L.N, n, v.st_);
            }
        }
    }
    nm_defer_ = od; nm_no_head_ = oh;
    nm_live(slot_of(home_side(), 0));
    pf_last_P_ = n;
}

int Nemochonk::nm_ffn_sm(int nt) const {
    const int L = c_.moe_latent, FR = std::max(FD_, 1) / NG_, K1 = E_ / NG_, KL = L / NG_;
    const int k = std::max(std::max(E_, FR), std::max(K1, std::max(KL, L)));
    const int yints = (k / 32) * 9;   // ints a column (the staged q8_1 activation of the widest unit)
    return (int) ((8 * 64 + 64 * nt + nt * yints + 32) * 4);   // red (8 x 64), dst (64 a column), ybuf
}

bool Nemochonk::nm_nt_possible(int base, int n) const {
    if (n < 2 || n > NM_MTP_K) return false;
    static const bool nt_off = [] { const char * e = getenv("G9_NM_NT"); return e && *e && atoi(e) == 0; }();   // A/B: the per-column pass
    if (nt_off) return false;
    if (nm_no_mv() || nm_nosum() || nm_fts_on()) return false;
    static const char * off[] = {"G9_NM_NOFUSE", "G9_NM_NOGDPMIX", "G9_NM_WOHC", "G9_NM_MOE_HOST", "G9_NM_GDP_OLD"};
    for (const char * e : off) if (getenv(e) && *getenv(e)) return false;
    if (nm_ffn_sm(n) > 32 * 1024) return false;   // the dynamic shared memory a block may take by default
    if (idx_on_ && base < ITK_ && base + n > ITK_) return false;   // the columns straddle the selection's threshold
    const int H = HR_, G = ffn_g_, n_dr = H + SR_ * H;
    if (!(G > n_dr && G >= H && DL_ == 128)) return false;   // the GDP mixer's block/unit shape
    if (G < E_ / 64) return false;                           // the fused block's shared-down / latent-up row groups
    const int ntail1 = (c_.n_expert_used * (c_.moe_latent / 64)) % G;   // phase 4's split tail: its temp lives in glat
    if (ntail1 * 64 > c_.n_expert + c_.moe_latent) return false;
    for (int il = 0; il < c_.n_layer; ++il)
        if (c_.n_ff_exp[il] && !mffn_ok(il)) return false;
    return true;
}

const float * Nemochonk::h_n(int i) const {
    if (!mtp_on_ || i < 0 || i >= NM_MTP_K) throw std::runtime_error("nemochonk: h_n " + std::to_string(i));
    return live_[slot_of(home_side(), 0)].xf_.as<float>() + (size_t) i * E_;
}

const float * Nemochonk::logits_n(int i) const {
    if (!mtp_on_ || i < 0 || i >= NM_MTP_K) throw std::runtime_error("nemochonk: logits_n " + std::to_string(i));
    return live_[slot_of(home_side(), 0)].logits_.as<float>() + (size_t) i * (c_.n_vocab / NG_);
}

// the verify's n logit rows whole on the host (lrows_, n_vocab apart): both halves copied, one wait
const float * Nemochonk::logits_rows(int k) {
    if (!mtp_on_) throw std::runtime_error("nemochonk: no MTP head loaded");
    if (k < 1 || k > NM_MTP_K) throw std::runtime_error("nemochonk: logits_rows 1 .. " + std::to_string(NM_MTP_K));
    const int hn = c_.n_vocab / NG_;
    for (int r = 0; r < NG_; ++r) {
        const int si = slot_of(home_side(), r);
        nm_live(si);
        NmMtp & B = mtp_b_[si];
        G9_CK(hipMemcpyAsync(B.vh_, live_[si].logits_.p, (size_t) k * hn * 4, hipMemcpyDeviceToHost, live_[si].st_));
    }
    for (int r = 0; r < NG_; ++r) {
        const int si = slot_of(home_side(), r);
        NmMtp & B = mtp_b_[si];
        G9_CK(hipStreamSynchronize(live_[si].st_));
        for (int i = 0; i < k; ++i) memcpy(lrows_ + (size_t) i * c_.n_vocab + (size_t) r * hn, B.vh_ + (size_t) i * hn, (size_t) hn * 4);
    }
    nm_live(slot_of(home_side(), 0));
    return lrows_;
}

void Nemochonk::logits_rows_topk(int k, int K, int32_t * ids, float * vals) {
    if (!mtp_on_) throw std::runtime_error("nemochonk: no MTP head loaded");
    if (k < 1 || k > NM_MTP_K) throw std::runtime_error("nemochonk: logits_rows_topk 1 .. " + std::to_string(NM_MTP_K));
    if (K < 1 || K > 64) throw std::runtime_error("nemochonk: top-k 1..64");
    if (NG_ > 8) throw std::runtime_error("nemochonk: top-k rows need at most 8 cards a side");
    const int hn = c_.n_vocab / NG_, nbr = (hn + 4095) / 4096, m = nbr * K;
    if ((int64_t) (nbr + 1) * 64 < m + K) throw std::runtime_error("nemochonk: top-k scratch too small");
    std::vector<float> rv((size_t) NG_ * (size_t) k * (size_t) K);
    std::vector<int32_t> ri((size_t) NG_ * (size_t) k * (size_t) K);
    for (int r = 0; r < NG_; ++r) {   // both halves' top-Ks enqueued, one wait
        const NmLive & v = live_[slot_of(home_side(), r)];
        G9_CK(hipSetDevice(v.dev_));
        float * cv = v.tkv_.as<float>(); int * ci = v.tki_.as<int>();
        float * fv = cv + m; int * fi = ci + m;
        for (int j = 0; j < k; ++j) {
            const float * row = v.logits_.as<float>() + (size_t) j * hn;
            k_nm_topk<4><<<dim3(nbr, 1), 1024, 0, v.st_>>>(row, nullptr, hn, K, cv, ci, m);
            k_nm_topk<4><<<dim3(1, 1), 1024, 0, v.st_>>>(cv, ci, m, K, fv, fi, K);
            G9_CK(hipMemcpyAsync(&rv[(size_t) (r * k + j) * K], fv, (size_t) K * 4, hipMemcpyDeviceToHost, v.st_));
            G9_CK(hipMemcpyAsync(&ri[(size_t) (r * k + j) * K], fi, (size_t) K * 4, hipMemcpyDeviceToHost, v.st_));
        }
    }
    for (int r = 0; r < NG_; ++r) G9_CK(hipStreamSynchronize(live_[slot_of(home_side(), r)].st_));
    for (int j = 0; j < k; ++j) {   // the halves merged: the largest K by value, the lower id on ties (as mtp_topk)
        int pos[8] = {0};
        for (int t = 0; t < K; ++t) {
            int best = -1;
            for (int r = 0; r < NG_; ++r) {
                const size_t idx = (size_t) (r * k + j) * K + pos[r];
                if (pos[r] >= K || ri[idx] < 0) continue;
                if (best < 0) { best = r; continue; }
                const size_t bi = (size_t) (best * k + j) * K + pos[best];
                if (rv[idx] > rv[bi] || (rv[idx] == rv[bi] && r * hn + ri[idx] < best * hn + ri[bi])) best = r;
            }
            if (best < 0) { ids[(size_t) j * K + t] = -1; vals[(size_t) j * K + t] = -INFINITY; continue; }
            const size_t idx = (size_t) (best * k + j) * K + pos[best];
            ids[(size_t) j * K + t] = best * hn + ri[idx];
            vals[(size_t) j * K + t] = rv[idx];
            ++pos[best];
        }
    }
    nm_live(slot_of(home_side(), 0));
}

// h_n(i) into ht_: the next cycle's first draft input (the trunk's h at the last accepted token)
void Nemochonk::mtp_h_from_xf(int i) {
    for (int r = 0; r < NG_; ++r) {
        const int si = slot_of(home_side(), r);
        nm_live(si);
        G9_CK(hipMemcpyAsync(mtp_b_[si].ht_.p, live_[si].xf_.as<float>() + (size_t) i * E_, (size_t) E_ * 4, hipMemcpyDeviceToDevice,
                             live_[si].st_));
    }
    nm_live(slot_of(home_side(), 0));
}

// the verify's state snapshot in VRAM (a device copy on each card's stream, ~0.06 ms for the 30 MB): forward_n lets
// the recurrent layers advance over its columns; commit(a) restores this and re-runs the accepted prefix's columns
void Nemochonk::state_save_vram() {
    for (int si = 0; si < (int) slots_.size(); ++si) {
        NmSlot & T = slots_[si];
        if (T.ssn.empty()) {   // N6b: only the one-column-a-pass fallback snapshots (the nt columns leave the state alone)
            nm_live(si);
            T.ssn.resize(c_.n_layer); T.csn.resize(c_.n_layer);
            bool any = false;
            for (int j = 0; j < c_.n_layer; ++j)
                if (c_.is_recr[j] && side_of_layer(j) == T.side) {
                    if (T.ssm[j].p) { T.ssn[j].alloc(T.ssm[j].n); any = true; }
                    if (T.convs[j].p) T.csn[j].alloc(T.convs[j].n);
                }
            if (!any) { T.ssn.clear(); T.csn.clear(); continue; }
        }
        nm_live(si);
        const hipStream_t st = live_[si].st_;
        for (int il = 0; il < c_.n_layer; ++il) {
            if (!T.ssn[il].p) continue;
            G9_CK(hipMemcpyAsync(T.ssn[il].p, T.ssm[il].p, T.ssm[il].n, hipMemcpyDeviceToDevice, st));
            if (T.csn[il].p) G9_CK(hipMemcpyAsync(T.csn[il].p, T.convs[il].p, T.convs[il].n, hipMemcpyDeviceToDevice, st));
        }
    }
    nm_live(slot_of(home_side(), 0));
}

void Nemochonk::state_restore_vram() {
    for (int si = 0; si < (int) slots_.size(); ++si) {
        const NmSlot & T = slots_[si];
        if (T.ssn.empty()) continue;
        nm_live(si);
        const hipStream_t st = live_[si].st_;
        for (int il = 0; il < c_.n_layer; ++il) {
            if (!T.ssn[il].p) continue;
            G9_CK(hipMemcpyAsync(T.ssm[il].p, T.ssn[il].p, T.ssm[il].n, hipMemcpyDeviceToDevice, st));
            if (T.csn[il].p) G9_CK(hipMemcpyAsync(T.convs[il].p, T.csn[il].p, T.convs[il].n, hipMemcpyDeviceToDevice, st));
        }
    }
    nm_live(slot_of(home_side(), 0));
}

// gdp_mix's launch for a layer from a given input row (commit(a)'s re-run of a verify column): the layer's state,
// vectors and scratch are the live slot's; xa and qkv are the saved column's
void Nemochonk::gdp_mix_run(int il, const float * xa, float * qkv, int nt, int xas, int qkvs) {
    const int H = HR_, DL = DL_, VG = VG_, SR = SR_, D = conv_dim_r();
    const int G = ffn_g_, qcap = HQR_ * HD_;
    NmGdpArgs A{};
    A.ksv = nullptr;
    A.qkv = qkv; A.conv_st = S().convs[il].as<float>(); A.conv_w = GV(il, 0);
    A.xa = xa; A.W0 = GV(il, 1); A.W1 = GV(il, 2); A.dtb = GV(il, 3); A.sa = GV(il, 4);
    A.wnorm = GV(il, 5); A.gatev = LV().ao_.as<float>();
    A.ga = LV().galpha_.as<float>(); A.gb = LV().gbeta_.as<float>(); A.gg = LV().gg_.as<float>();
    A.ssm = S().ssm[il].as<float>(); A.gdp = LV().gdp_.as<float>(); A.gdp8 = (nm_q8_1 *) LV().gdp8_.p;
    A.E = E_; A.H = H; A.H3 = SR * H; A.DL = DL; A.VG = VG; A.SR = SR; A.D = D;
    A.xas = xas; A.qkvs = qkvs; A.gas = H; A.gbs = SR * H; A.ggs = H; A.gdps = H * VG; A.gq8s = H * VG / 32; A.gates = qcap; A.kss = E_ + D;
    A.eps = c_.eps; A.dmin = c_.decay_min; A.scale = 1.0f / sqrtf((float) DL);
    A.bar = LV().bar_.as<unsigned>(); A.target = nm_off(bar_next_[cur_slot()] + (unsigned) G, bar_base_[cur_slot()]);
    A.err = (int *) LV().bar_.as<unsigned>() + 1; A.lim = nm_lim2(LV().dev_);
    bar_next_[cur_slot()] += 3u * (unsigned) G;
    nm_launch_gdp_mix(A, nt, G, LV().st_);
}

// the draft head's vocabulary: a row view of the trunk's output matrix (this rank's first ids) as Qwen4's mtp_vocab. The
// draft's verify is exact whatever the view holds: a draft is taken only when the trunk's own row agrees.
void Nemochonk::set_mtp_vocab(int n) {
    if (n < 0 || n > c_.n_vocab) throw std::runtime_error("nemochonk: mtp vocab " + std::to_string(n) + " outside 0 .. " + std::to_string(c_.n_vocab));
    mtp_vocab_ = n;
    if (!mtp_on_ || n == 0) return;
    const int hn = c_.n_vocab / NG_;
    for (int r = 0; r < NG_; ++r) {
        const int rows = std::min(hn, std::max(0, n - r * hn));
        if (rows > 0) slots_[slot_of(home_side(), r)].w.add_row_view("output.weight", "mtp.head.weight", 0, rows);
    }
}

// the draft's top-K over the ids set_mtp_vocab scores (topk_to_host over the trunk's vocabulary, its rows the same)
void Nemochonk::mtp_topk(int K, int32_t * ids, float * vals) const {
    if (K < 1 || K > 64) throw std::runtime_error("nemochonk: top-k 1..64");
    if (!mtp_on_) throw std::runtime_error("nemochonk: no MTP head loaded");
    const int hn = c_.n_vocab / NG_, nb = (hn + 4095) / 4096, m = nb * K;
    if ((int64_t) (nb + 1) * 64 < m + K) throw std::runtime_error("nemochonk: top-k scratch too small");
    float rv[8][64]; int32_t ri[8][64];
    int rows[8] = {0};
    for (int r = 0; r < NG_; ++r) {
        const NmLive & v = live_[slot_of(home_side(), r)];
        rows[r] = mtp_vocab_ > 0 ? std::min(hn, std::max(0, mtp_vocab_ - r * hn)) : hn;
        if (rows[r] <= 0) { for (int k = 0; k < K; ++k) { rv[r][k] = -INFINITY; ri[r][k] = -1; } continue; }
        G9_CK(hipSetDevice(v.dev_));
        float * cv = v.tkv_.as<float>(); int * ci = v.tki_.as<int>();
        const int nbr = (rows[r] + 4095) / 4096;
        k_nm_topk<4><<<dim3(nbr, 1), 1024, 0, v.st_>>>(v.logits_.as<float>(), nullptr, rows[r], K, cv, ci, nbr * K);
        float * fv = cv + nbr * K; int * fi = ci + nbr * K;
        k_nm_topk<4><<<dim3(1, 1), 1024, 0, v.st_>>>(cv, ci, nbr * K, K, fv, fi, K);
        G9_CK(hipMemcpyAsync(rv[r], fv, (size_t) K * 4, hipMemcpyDeviceToHost, v.st_));
        G9_CK(hipMemcpyAsync(ri[r], fi, (size_t) K * 4, hipMemcpyDeviceToHost, v.st_));
        G9_CK(hipStreamSynchronize(v.st_));
    }
    G9_CK(hipSetDevice(LV().dev_));
    int pos[8] = {0};
    for (int k = 0; k < K; ++k) {
        int best = -1;
        for (int r = 0; r < NG_; ++r) {
            if (pos[r] >= K || ri[r][pos[r]] < 0) continue;
            if (best < 0) { best = r; continue; }
            const float a = rv[r][pos[r]], b = rv[best][pos[best]];
            if (a > b || (a == b && r * hn + ri[r][pos[r]] < best * hn + ri[best][pos[best]])) best = r;
        }
        if (best < 0) { ids[k] = -1; vals[k] = -INFINITY; continue; }
        ids[k] = best * hn + ri[best][pos[best]];
        vals[k] = rv[best][pos[best]];
        ++pos[best];
    }
}

// ------------------------------------------------------------------ prefill: n tokens at n_past_ .. in chunks of
// G9_NM_PCHUNK (default 64) tokens. Following Qwen4's prefill: every weight-reading matrix product takes the whole
// chunk at once (mv_q8 / mv_f32 with the chunk's columns; the routed experts as mv_q8_ids over the chunk's
// (token, expert) rows), while the sequential parts stay a token at a time - the attention (its causal row order, the
// KV rows it writes), the route, and the GDP recurrence whose state is a token a step. The decode graphs are
// fixed-shape, so the chunk runs plainly, as Qwen4's prefill does.

static bool nm_pf_trace() { static const bool v = getenv("G9_NM_PF_TRACE") != nullptr; return v; }

static thread_local double pf_hop_ms = 0;   // G10: the hop's host time (a chunk's sides)
static constexpr int NM_HEAD_BLK = 128;   // the all_logits head's token block (G1: one shape, G12: a dequant a chunk)
static int nm_pchunk_env() { static const int v = getenv("G9_NM_PCHUNK") ? atoi(getenv("G9_NM_PCHUNK")) : 512; return v; }

int Nemochonk::nm_pchunk() const {   // the sum plane (2 x E x P floats) and the host staging the chunk's size: the cap
    const int64_t by_plane = (int64_t) (NMTS_FLOATS / (size_t) (2 * E_));
    return (int) std::max<int64_t>(0, std::min<int64_t>(nm_pchunk_env(), std::min<int64_t>(by_plane, 512)));
}

// the chunk's buffers are read up to the chunk width (G1), past the tail chunk's rows: zeroed so those rows are finite
static void nm_pf_zero(NmPf & p, hipStream_t s) {
    DevBuf * b[] = {&p.emb, &p.streams_, &p.xa_, &p.xb_, &p.out_, &p.aq8_, &p.bq8_, &p.mid_, &p.mid8_, &p.mids_, &p.mids8_, &p.ou_,
        &p.qk_, &p.kd_, &p.vd_, &p.ao_, &p.ao8_, &p.gate_, &p.qvec_, &p.kvec_, &p.vvec_, &p.qkv_, &p.galpha_, &p.gbeta_, &p.gg_,
        &p.gdp_, &p.gdp8_, &p.lat_, &p.lat8_, &p.lat8r_, &p.up10_, &p.up10_8_, &p.dn10_, &p.glat_, &p.moe_logits_, &p.moe_ids_,
        &p.moe_w_, &p.logits_, &p.it_, &p.slots_, &p.map_,
        &p.idxkraw_, &p.idxqn_, &p.idxqn8_, &p.idxq_, &p.idxw_, &p.idxs_, &p.idxsel_};
    for (DevBuf * x : b) if (x->p) G9_CK(hipMemsetAsync(x->p, 0, x->n, s));
}

void Nemochonk::nm_pf_alloc(int si, int P) {
    if ((int) pf_.size() != (int) slots_.size()) pf_.resize(slots_.size());
    NmPf & p = pf_[si];
    if (p.P >= P) return;
    const int64_t E = E_, L = c_.moe_latent, NE = c_.n_expert, NZ = std::max(c_.n_expert_used, 1);
    int64_t fmax = 0, fsh = 0, fr = 0, nq = 0, nk = 0, nv = 0;
    for (int il = 0; il < c_.n_layer; ++il) {   // the widest FFN rows the models carry (dense: n_ff, shared / experts)
        const Weights & w = slots_[slot_of(side_of_layer(il), 0)].w;
        auto n_of = [&](const char * n) -> int64_t { const DevMat * m = w.find_mat("blk." + std::to_string(il) + "." + n); return m ? m->L.N : 0; };
        fmax = std::max(fmax, n_of("ffn_up.weight"));
        fsh = std::max(fsh, n_of("ffn_up_shexp.weight"));
        fr = std::max(fr, n_of("ffn_up_exps.weight"));
        nq = std::max(nq, n_of("attn_q.weight"));
        nk = std::max(nk, n_of("attn_k.weight"));
        nv = std::max(nv, n_of("attn_v.weight"));
    }
    if (fmax <= 0) fmax = 64;
    if (fsh <= 0) fsh = 64;
    int prev = 0;
    G9_CK(hipGetDevice(&prev));
    G9_CK(hipSetDevice(slots_[si].dev));
    auto qb = [](int64_t k) { return q8_bytes(k); };
    p.emb.alloc((size_t) P * E * 4);
    p.streams_.alloc((size_t) P * 3 * E * 4);
    p.hstreams_.alloc((size_t) P * 3 * E * 2);
    p.xa_.alloc((size_t) P * E * 4); p.xb_.alloc((size_t) P * E * 4); p.out_.alloc((size_t) P * E * 4);
    p.aq8_.alloc((size_t) P * qb(E)); p.bq8_.alloc((size_t) P * qb(E));
    p.mid_.alloc((size_t) P * fmax * 4); p.mid8_.alloc((size_t) P * qb(fmax));
    p.mids_.alloc((size_t) P * fsh * 4); p.mids8_.alloc((size_t) P * qb(fsh));
    p.ou_.alloc((size_t) P * 2 * E * 4);   // [2][P][E]: the routed (0) and the shared (P * E) expert's output, a row E apart
    p.qk_.alloc((size_t) P * HQR_ * HD_ * 4);
    p.kd_.alloc((size_t) P * HD_ * 4); p.vd_.alloc((size_t) P * HD_ * 4);
    const int64_t ao_n = (int64_t) HQR_ * HD_;
    p.ao_.alloc((size_t) P * ao_n * 4); p.ao8_.alloc((size_t) P * qb(ao_n));
    const int64_t gv = (int64_t) HR_ * VG_;
    p.gate_.alloc((size_t) P * gv * 4);
    p.qkv_.alloc((size_t) P * conv_dim_r() * 4);   // the GDP conv row: q | k | v, one row a token
    p.qvec_.alloc((size_t) P * std::max<int64_t>(nq, 1) * 4); p.kvec_.alloc((size_t) P * std::max<int64_t>(nk, 1) * 4);
    p.vvec_.alloc((size_t) P * std::max<int64_t>(nv, 1) * 4);   // the same three, their own rows (the GEMM's packed out)
    p.galpha_.alloc((size_t) P * HR_ * 4); p.gbeta_.alloc((size_t) P * SR_ * HR_ * 4); p.gg_.alloc((size_t) P * HR_ * 4);
    p.gdp_.alloc((size_t) P * gv * 4); p.gdp8_.alloc((size_t) P * qb(gv));
    p.lat_.alloc((size_t) P * L * 4); p.lat8_.alloc((size_t) P * qb(L));
    const int64_t nzmax = (int64_t) P * NZ, nsmax = nzmax + 8 * std::min<int64_t>(NE, nzmax);   // the MoE items' packed rows
    p.up10_.alloc((size_t) nsmax * fr * 4); p.up10_8_.alloc((size_t) nsmax * qb(fr)); p.dn10_.alloc((size_t) nsmax * L * 4);
    p.lat8r_.alloc((size_t) nsmax * qb(L));
    p.y16_.alloc((size_t) nzmax * std::max<int64_t>(fr, L) * 2);   // G15: the expert matvecs' fp16 y rows
    p.it_.alloc((size_t) (nzmax + 8) * 8); p.slots_.alloc((size_t) nzmax * 4); p.map_.alloc((size_t) nsmax * 4);
    p.h_ids.resize((size_t) nzmax); p.h_slot.resize((size_t) nzmax); p.h_map.resize((size_t) nsmax);
    p.ns_max = (int) nsmax;
    p.glat_.alloc((size_t) P * (NE + L) * 4);   // [P][NE] the router's logits, then [P][L] the latent (a row L apart)
    p.moe_logits_.alloc((size_t) P * NE * 4); p.moe_ids_.alloc((size_t) P * NZ * 4); p.moe_w_.alloc((size_t) P * NZ * 4);
    p.logits_.alloc((size_t) NM_HEAD_BLK * (c_.n_vocab / NG_) * 4);   // the head: a block of tokens' logit rows
    if (idx_on_) {   // the indexer: the chunk's keys / queries, the score tile (gq_ queries x the keys they can see)
        p.idxkraw_.alloc((size_t) P * NM_ID * 4);
        p.idxqn_.alloc((size_t) P * E * 4); p.idxqn8_.alloc((size_t) P * qb(E));
        p.idxq_.alloc((size_t) P * NM_IH * NM_ID * 4); p.idxw_.alloc((size_t) P * NM_IH * 4);
        const int64_t nkv = (int64_t) o_.n_ctx + P;
        const int gq = (int) std::max<int64_t>(1, std::min<int64_t>(64, (4ll << 20) / std::max<int64_t>(nkv, 1)));
        p.idxs_.alloc((size_t) gq * nkv * 4);
        p.idxsel_.alloc((size_t) P * (ITK_ + 1) * 4);   // the picks of a chunk's rows (the attention is one launch)
        p.gq_ = gq;
    } else {
        p.gq_ = 1;
    }
    const unsigned hp = hipHostMallocDefault;
    if (p.hostP < P) {   // the pinned staging a chunk's size (a later, bigger one reallocates)
        if (p.xfer) G9_CK(hipHostFree(p.xfer));
        if (p.hrow) G9_CK(hipHostFree(p.hrow));
        G9_CK(hipHostMalloc((void **) &p.xfer, (size_t) P * 3 * E * 4, hp));
        G9_CK(hipHostMalloc((void **) &p.hrow, (size_t) P * E * 4, hp));
        p.hostP = P;
    }
    if (!p.hl && slots_[si].side == home_side())   // the all_logits head's pinned stage (g9-kld: the home side only)
        G9_CK(hipHostMalloc((void **) &p.hl, (size_t) NM_HEAD_BLK * (c_.n_vocab / NG_) * 4, hp));
    if (!p.gemm && !getenv("G9_NM_NOGEMM") && !getenv("G9_NM_NOMV")) p.gemm.reset(new Gemm(live_[si].st_));
    nm_pf_zero(p, live_[si].st_);
    G9_CK(hipSetDevice(prev));
    p.P = P;
}

// the chunk's fp16 dequant + rocBLAS GEMM for a dense matrix (the same values ggml's dequantisers give): the weights are
// read once a chunk, not once per 8 columns as mv_q8 does. Needs the out rows packed (ldo == N) and K a 32-block multiple.
// ng: the GEMM's column count, the chunk width (G1): every chunk of every prompt has one shape a matrix, so rocBLAS's
// per-shape lookup happens once (at model construction, nm_pf_warm) and not in a chunk.
bool Nemochonk::pf_gemm(const DevMat & W, const float * x, int64_t xs, float * out, int64_t os, int P, int ng) {
    NmPf & pf = PF();
    if (!pf.gemm || ng <= 8 || os != W.L.N || W.L.K % 32 || !dq_supported(W.L.type)) return false;
    if (W.L.N * W.L.K < (1 << 18)) return false;   // the small ones (k, v, a router's 512 rows) stay matvecs
    const auto t0 = std::chrono::steady_clock::now();
    pf.gemm->run(W, x, xs > 0 ? xs : W.L.K, out, os, ng);
    pf.pfg_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++pf.pfg_n;
    return true;
}

// the same for a group of matrices sharing K and x (Gemm::run_multi): out[j] gets W[j]'s [ng][N_j], packed rows
bool Nemochonk::pf_gemm_multi(const DevMat * const * W, int nw, const float * x, int64_t xs, float * const * out,
                              const int64_t * os, int ng) {
    NmPf & pf = PF();
    if (!pf.gemm || ng <= 8 || nw < 1 || nw > 4) return false;
    const int64_t K = W[0]->L.K;
    if (K % 32) return false;
    int64_t tot = 0;
    for (int j = 0; j < nw; ++j) {
        if (W[j]->L.K != K || os[j] != W[j]->L.N || !dq_supported(W[j]->L.type)) return false;
        tot += W[j]->L.N * K;
    }
    if (tot < (1 << 18)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    pf.gemm->run_multi(W, nw, x, xs > 0 ? xs : K, out, ng);
    pf.pfg_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++pf.pfg_n;
    return true;
}

// one matrix's P columns on this rank's card: out[t] = W . y[t] (y: the chunk's q8_1 rows, ysb blocks apart)
void Nemochonk::mv_pf(int il, const char * name, const float * x, const void * xq, float * out, int64_t os, int P, bool do_reduce,
                      int64_t xs, int64_t ysb) {
    const DevMat & W = M(il, name);
    const int cut = paired_ ? nm_cut_kind(c_, il, name) : NM_MIRROR;
    if (xs < 0) xs = W.L.K;
    if (!nm_no_mv() && pf_gemm(W, x, xs, out, os, P, pf_ng(P))) {
        if (paired_ && do_reduce && cut == NM_COLS && !nm_nosum()) {
        nm_prof_mark(NM_PF_XS, LV().st_);
        S().comm->sum(LV().rank_, out, (size_t) W.L.N * P, LV().st_);
        nm_prof_mark(NM_PF_XS, LV().st_);
    }
        return;
    }
    if (!nm_no_mv()) {
        if (W.quant()) {
            if (xq && ysb < 0) ysb = W.L.K / QK8;
            if (!xq) {
                quantize_q8_1(x, PF().aq8_.p, W.L.K, P, LV().st_);
                xq = PF().aq8_.p;
                ysb = W.L.K / QK8;
            }
            mv_q8(W, 0, xq, ysb, out, os, P, LV().st_);
        } else {
            mv_f32(W, 0, x, xs, out, os, P, LV().st_);
        }
    }
    if (paired_ && do_reduce && cut == NM_COLS && !nm_nosum()) {
        nm_prof_mark(NM_PF_XS, LV().st_);
        S().comm->sum(LV().rank_, out, (size_t) W.L.N * P, LV().st_);
        nm_prof_mark(NM_PF_XS, LV().st_);
    }
}

// a group of no-reduce matrices with the same K and x (G7: q / k / v / gate): one Gemm::run_multi, or the matvecs
void Nemochonk::mv_pf_multi(int il, const char * const * names, int nw, const float * x, const void * xq, float * const * out,
                            const int64_t * os, int P) {
    const DevMat * W[4];
    for (int j = 0; j < nw; ++j) W[j] = &M(il, names[j]);
    if (!nm_no_mv() && pf_gemm_multi(W, nw, x, -1, out, os, pf_ng(P))) return;
    for (int j = 0; j < nw; ++j) mv_pf(il, names[j], x, xq, out[j], os[j], P, false);
}

void Nemochonk::write_hc_pf(int il, const char * mix, const char * wr, const float * upd, const float * upd2, int us, int P) {
    k_nm_write<<<dim3((E_ + 255) / 256, P), 256, 0, LV().st_>>>(PF().streams_.as<float>(), V(il, mix), V(il, wr), upd, upd2, E_, us);
}

bool Nemochonk::run_attn_pf(int il, int P) {
    NmPf & pf = PF();
    const int hd = HD_, ng = pf_ng(P);
    nm_prof_mark(NM_PF_MIX, LV().st_);
    {   // q, k, v: one Gemm::run_multi (G7) at the chunk width (G1)
        const char * qn[3] = {"attn_q.weight", "attn_k.weight", "attn_v.weight"};
        float * qo[3] = {pf.qk_.as<float>(), pf.kd_.as<float>(), pf.vd_.as<float>()};
        const int64_t qos[3] = {(int64_t) HQR_ * hd, hd, hd};
        mv_pf_multi(il, qn, 3, pf.xa_.as<float>(), pf.aq8_.p, qo, qos, P);
    }
    nm_dbg("Qcur", il, pf.qk_.as<float>(), HQR_ * hd);
    nm_dbg("Kcur", il, pf.kd_.as<float>(), hd);
    nm_dbg("Vcur", il, pf.vd_.as<float>(), hd);
    const int qbl = (int) (q8_bytes((int64_t) HQR_ * hd) / sizeof(nm_q8_1));
    if (idx_on_) nm_idx_pf(il, P);   // the indexer's keys (rows pos0 ..) and queries for the whole chunk
    // the rows whose query sees <= idx_topk keys take the dense kernels: all of them below the selection width
    // (G9_NM_PF_DENSE=1: every row dense -- an A/B of the selection against the dense attention past idx_topk)
    static const bool pf_dense = getenv("G9_NM_PF_DENSE") && atoi(getenv("G9_NM_PF_DENSE")) != 0;
    const int nd = (idx_on_ && !pf_dense) ? std::max(0, std::min(P, ITK_ - pf.pos0)) : P;
    nm_prof_mark(NM_PF_KVS, LV().st_);
    if (nm_attnp() && PF().gemm && pf_ng_ == 0) {   // a small chunk (the MTP verify) takes the kernel below: its GEMM
        // shapes (few rows, the key length rounded to its width) would each be a new rocBLAS shape to look up
        // Qwen4's prefill attention (Gemm::attn): the chunk's keys and values into the cache first (every query row reads
        // the earlier rows of the chunk), then the whole chunk as two rocBLAS GEMMs (scores, values) and a softmax. The
        // queries go at the chunk width and the key length rounds up to it (G1): one shape a key-length tile a card.
        k_nm_kv_store_p<false><<<dim3((hd + 255) / 256, P), 256, 0, LV().st_>>>(pf.kd_.as<float>(), pf.vd_.as<float>(), S().kvk[il].as<__half>(),
                                                                        S().kvv[il].as<__half>(), hd, pf.pos0, hd);
        nm_prof_mark(NM_PF_ATTN, LV().st_);
        if (nd > 0) {
            const auto t0 = std::chrono::steady_clock::now();
            PF().gemm->attn(pf.qk_.as<float>(), S().kvk[il].p, S().kvv[il].p, nullptr, pf.ao_.as<float>(), nd, pf.pos0, HQR_, 1, hd,
                            c_.attn_scale, ng);
            pf.pfa_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ++pf.pfa_n;
            quantize_q8_1(pf.ao_.as<float>(), pf.ao8_.p, (int64_t) HQR_ * hd, nd, LV().st_);
        }
        nm_prof_mark(NM_PF_IDX, LV().st_);
        if (P > nd) nm_idx_sel_pf(il, nd, P);
        nm_prof_mark(NM_PF_Q8, LV().st_);
    } else if (nm_attnp()) {
        k_nm_kv_store_p<false><<<dim3((hd + 255) / 256, P), 256, 0, LV().st_>>>(pf.kd_.as<float>(), pf.vd_.as<float>(),
                                                                        S().kvk[il].as<__half>(), S().kvv[il].as<__half>(), hd, pf.pos0, hd);
        nm_prof_mark(NM_PF_ATTN, LV().st_);
        if (nd > 0)
            k_nm_attn_p<false><<<dim3(HQR_, nd), hd, 0, LV().st_>>>(pf.qk_.as<float>(), (const __half *) S().kvk[il].as<__half>(),
                                                           (const __half *) S().kvv[il].as<__half>(), pf.ao_.as<float>(), (nm_q8_1 *) pf.ao8_.p, hd,
                                                           c_.attn_scale, pf.pos0, HQR_ * hd, HQR_ * hd, qbl);
        nm_prof_mark(NM_PF_IDX, LV().st_);
        if (P > nd) nm_idx_sel_pf(il, nd, P);
        nm_prof_mark(NM_PF_Q8, LV().st_);
    } else {
        NmComm * C = S().comm;
        const int seqb = C ? (int) C->seq_base[LV().rank_] : 0;
        nm_prof_mark(NM_PF_ATTN, LV().st_);
        for (int t = 0; t < nd; ++t) {   // the attention itself: its row (the position) and its causal keys, a token a launch
            NmStepD v{};
            v.pos = pf.pos0 + t;
            v.seq = seqb;
            k_nm_step<<<1, 1, 0, LV().st_>>>(v);
            k_nm_attn<<<HQR_, hd, 0, LV().st_>>>(pf.qk_.as<float>() + (size_t) t * HQR_ * hd, pf.kd_.as<float>() + (size_t) t * hd,
                                                 pf.vd_.as<float>() + (size_t) t * hd, S().kvk[il].as<__half>(), S().kvv[il].as<__half>(),
                                                 pf.ao_.as<float>() + (size_t) t * HQR_ * hd, (nm_q8_1 *) pf.ao8_.p + (size_t) t * qbl, hd,
                                                 c_.attn_scale);
        }
        nm_prof_mark(NM_PF_IDX, LV().st_);
        if (P > nd) nm_idx_sel_pf(il, nd, P);
        nm_prof_mark(NM_PF_Q8, LV().st_);
    }
    nm_dbg("attn_out", il, pf.ao_.as<float>(), HQR_ * HD_);
    nm_prof_mark(NM_PF_OUT, LV().st_);
    mv_pf(il, "attn_output.weight", pf.ao_.as<float>(), pf.ao8_.p, pf.out_.as<float>(), E_, P, true);
    return false;
}

bool Nemochonk::run_gdp_pf(int il, int P) {
    NmPf & pf = PF();
    const int H = HR_, DL = DL_, VG = VG_, SR = SR_, D = conv_dim_r();
    float * qkv = pf.qkv_.as<float>();
    const int64_t oq = 0, ok = (int64_t) H * DL, ov = (int64_t) H * DL * (1 + SR);
    nm_prof_mark(NM_PF_MIX, LV().st_);
    const int64_t Nq = M(il, "attn_q.weight").L.N, Nk = M(il, "attn_k.weight").L.N, Nv = M(il, "attn_v.weight").L.N;
    {   // q, k, v, gate: one Gemm::run_multi (G7) at the chunk width (G1)
        const char * qn[4] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight"};
        float * qo[4] = {pf.qvec_.as<float>(), pf.kvec_.as<float>(), pf.vvec_.as<float>(), pf.gate_.as<float>()};
        const int64_t qos[4] = {Nq, Nk, Nv, (int64_t) H * VG};
        mv_pf_multi(il, qn, 4, pf.xa_.as<float>(), pf.aq8_.p, qo, qos, P);
    }
    // then their packed row, the conv (the state chain a token a step, inside the block), the token-wise parts over the
    // chunk in one launch each, the recurrence (its state in registers too), the norm
    nm_prof_mark(NM_PF_PACK, LV().st_);
    k_nm_qkv_pack<<<dim3((D + 255) / 256, P), 256, 0, LV().st_>>>(pf.qvec_.as<float>(), pf.kvec_.as<float>(), pf.vvec_.as<float>(), qkv,
                                                                (int) Nq, (int) Nk, (int) Nv, (int) oq, (int) ok, (int) ov, D);
    nm_prof_mark(NM_PF_CONVK, LV().st_);
    k_nm_conv_p<<<(D + 255) / 256, 256, 0, LV().st_>>>(GV(il, 0), qkv, S().convs[il].as<float>(), D, P, D, 1);
    nm_prof_mark(NM_PF_L2N, LV().st_);
    const int n_dr = H + SR * H;
    k_nm_l2norm<<<dim3(n_dr, P), DL, 0, LV().st_>>>(qkv + oq, H, qkv + ok, DL, 1e-6f, D, D);
    nm_prof_mark(NM_PF_AB, LV().st_);
    if (!nm_gdp_old())
        k_nm_ab_p<<<P, 256, (size_t) E_ * 4, LV().st_>>>(GV(il, 1), GV(il, 2), pf.xa_.as<float>(), pf.galpha_.as<float>(), pf.gbeta_.as<float>(),
                                                        H, SR * H, E_, E_, H, SR * H);
    else
        k_nm_dot_rows<<<dim3(n_dr, P), 256, 0, LV().st_>>>(GV(il, 1), GV(il, 2), pf.xa_.as<float>(), pf.galpha_.as<float>(), pf.gbeta_.as<float>(),
                                                          H, E_, E_, H, SR * H);
    nm_prof_mark(NM_PF_GATE, LV().st_);
    k_nm_gates<<<dim3(1, P), 128, 0, LV().st_>>>(pf.galpha_.as<float>(), GV(il, 3), GV(il, 4), pf.gbeta_.as<float>(), pf.gg_.as<float>(), H, SR * H,
                                                 c_.decay_min);
    nm_prof_mark(NM_PF_GDP, LV().st_);
    if (!nm_gdp_old() && DL == 128 && VG == 64 && SR == 3) {   // G3: Qwen4's scan_c shape (a warp a value column, LDS staged)
        k_nm_gdp_p2<128, 64, 256, 8, 3, true><<<dim3(H, 8), 256, 0, LV().st_>>>(S().ssm[il].as<float>(), qkv, (int) oq, (int) ok, (int) ov,
                                                                          pf.gg_.as<float>(), H, pf.gbeta_.as<float>(), SR * H, pf.gdp_.as<float>(), H,
                                                                          P, 1.0f / sqrtf((float) DL), D, H * VG);
    } else {   // 16 v-rows a block
        const int nb = 16, gy = (VG + nb - 1) / nb;
        k_nm_gdp_p<<<dim3(H, gy), nb * 4, 0, LV().st_>>>(S().ssm[il].as<float>(), qkv + oq, qkv + ok, qkv + ov, pf.gg_.as<float>(),
                                                        pf.gbeta_.as<float>(), pf.gdp_.as<float>(), H, DL, SR, 1.0f / sqrtf((float) DL), P,
                                                        D, D, D, H, SR * H, H * VG, VG, 1);
    }
    nm_dbg("qkv_raw", il, qkv, D);
    nm_dbg("qkv_conv_norm", il, qkv, D);
    nm_dbg("gdn_alpha", il, pf.galpha_.as<float>(), H);
    nm_dbg("gdn_beta", il, pf.gbeta_.as<float>(), SR * H);
    nm_dbg("gdn_decay", il, pf.gg_.as<float>(), H);
    nm_dbg("gdp_out", il, pf.gdp_.as<float>(), H * VG);
    nm_dbg("gdp_gate", il, pf.gate_.as<float>(), H * VG);
    nm_prof_mark(NM_PF_OUT, LV().st_);
    k_nm_gdn_norm<<<dim3(H, P), VG, 0, LV().st_>>>(pf.gdp_.as<float>(), pf.gate_.as<float>(), GV(il, 5), (nm_q8_1 *) pf.gdp8_.p, VG, c_.eps);
    nm_dbg("gdp_normed", il, pf.gdp_.as<float>(), H * VG);
    mv_pf(il, "attn_output.weight", pf.gdp_.as<float>(), pf.gdp8_.p, pf.out_.as<float>(), E_, P, true);
    return false;
}

void Nemochonk::run_moe_pf(int il, int P) {
    NmPf & pf = PF();
    const int L = c_.moe_latent, NE = c_.n_expert, NZ = c_.n_expert_used;
    const int64_t E = E_;
    const DevMat & Su = M(il, "ffn_up_shexp.weight"), & Ld = M(il, "ffn_latent_down.weight"), & Lu = M(il, "ffn_latent_up.weight");
    const DevMat & Wg = M(il, "ffn_gate_inp.weight"), & Wu = M(il, "ffn_up_exps.weight"), & Wd = M(il, "ffn_down_exps.weight");
    const int F = (int) Su.L.N, FR = (int) Wu.L.N;
    nm_prof_mark(NM_PF_RD, LV().st_);
    k_nm_read<<<dim3(1, P), 512, 0, LV().st_>>>(pf.streams_.as<float>(), V(il, "hc_ffn_read.weight"), V(il, "ffn_norm.weight"),
                                                pf.xa_.as<float>(), (nm_q8_1 *) pf.aq8_.p, E_, c_.eps);   // xb_: read before the mixer
    float * our = pf.ou_.as<float>(), * ous = our + (size_t) pf.P * E;   // the routed / shared outputs, the chunk width apart (G1)
    nm_prof_mark(NM_PF_SH, LV().st_);
    mv_pf(il, "ffn_up_shexp.weight", pf.xa_.as<float>(), pf.aq8_.p, pf.mids_.as<float>(), F, P, false);
    k_nm_relu2<<<(int) (((int64_t) P * F + 255) / 256), 256, 0, LV().st_>>>(pf.mids_.as<float>(), (nm_q8_1 *) pf.mids8_.p, (int64_t) P * F,
                                                                         c_.relu_clamp);
    nm_dbg("ffn_up", il, pf.mids_.as<float>(), F);
    mv_pf(il, "ffn_down_shexp.weight", pf.mids_.as<float>(), pf.mids8_.p, ous, E, P, false);
    const bool gcut = paired_ && nm_cut_kind(c_, il, "ffn_gate_inp.weight") == NM_COLS;
    float * mdl = pf.glat_.as<float>(), * ldn = mdl + (size_t) P * NE;
    nm_prof_mark(NM_PF_RT, LV().st_);
    if (!nm_no_mv()) {
        const float * gx = pf.xb_.as<float>() + (gcut ? (int64_t) LV().rank_ * Wg.L.K : 0);
        if (!pf_gemm(Wg, gx, E_, mdl, NE, P, pf_ng(P))) mv_f32(Wg, 0, gx, E_, mdl, NE, P, LV().st_);
    }
    mv_pf(il, "ffn_latent_down.weight", pf.xb_.as<float>() + (paired_ ? (int64_t) LV().rank_ * Ld.L.K : 0),
          (const char *) pf.bq8_.p + (paired_ ? (size_t) LV().rank_ * q8_bytes(Ld.L.K) : 0), ldn, L, P, false,
          E_, E_ / QK8);   // the row stride is the whole xb_ row (this rank's half is a slice of it)
    if (paired_ && !nm_nosum()) { nm_prof_mark(NM_PF_XS, LV().st_); S().comm->sum(LV().rank_, pf.glat_.as<float>(), (size_t) P * (NE + L), LV().st_); nm_prof_mark(NM_PF_XS, LV().st_); }
    nm_dbg("ffn_moe_logits", il, mdl, NE);
    nm_dbg("ffn_latent_down", il, ldn, L);
    k_nm_route_n<<<dim3(1, P), 32, 0, LV().st_>>>(mdl, NE, V(il, "exp_probs_b.bias"), pf.moe_ids_.as<int>(), pf.moe_w_.as<float>(), NE,
                                                 NZ, c_.weights_scale, c_.bias_on_logits ? 1 : 0, ldn, L,
                                                 (nm_q8_1 *) pf.lat8_.p, L);
    nm_dbg_int("ffn_moe_topk", il, pf.moe_ids_.as<int>(), NZ);
    nm_dbg("ffn_moe_weights_scaled", il, pf.moe_w_.as<float>(), NZ);
    const int nz = P * NZ, nb9 = (int) (q8_bytes(L) / 4);
    nm_prof_mark(NM_PF_UP, LV().st_);
    // the chunk's (token, expert) rows grouped by expert: mv_q8_items reads an expert's matrix once for up to the item
    // width's tokens. G4: the grouping on the card (k_nm_moe_group), the kernels launched for the most items a chunk can
    // have (fillers return): no ids readback, no stream sync a layer. G5: an item carries its row count, the rows are
    // packed (ns = nz), the item computes only its rows.
    const bool x4 = mv_x4f16() && !nm_noitems() && Wu.L.type == GGML_TYPE_MXFP4 && Wu.L.rem == 0 && Wd.L.type == GGML_TYPE_MXFP4 &&
                    Wd.L.rem == 0 && mv_q8_items_nt(Wd) >= 2;   // G15/G19: the fp16 MXFP4 items (16 rows an item)
    const int nt_it = x4 ? std::min(16, mv_q8_items_nt_y16(Wu)) : std::min(8, mv_q8_items_nt(Wu));
    const bool items = nt_it >= 2 && (x4 || mv_q8_items_nt(Wu) == mv_q8_items_nt(Wd)) && !nm_noitems();
    const int imax = items ? (int) std::min<int64_t>(nz, nz / nt_it + NE) : 0;
    const int ns = nz;
    if (items) {
        if (!nm_moe_host()) {
            k_nm_moe_group<<<1, 1024, 0, LV().st_>>>(pf.moe_ids_.as<int>(), nz, NZ, NE, nt_it, (int2 *) pf.it_.p, imax,
                                                     pf.map_.as<int>(), pf.slots_.as<int>());
            if (getenv("G9_NM_GRP_CHK")) {   // debug: the device grouping vs the host's expectations (once a thread)
                static thread_local bool done = false;
                if (!done) {
                    done = true;
                    G9_CK(hipStreamSynchronize(LV().st_));
                    std::vector<int> hi(2 * imax), hm(nz), hs(nz), ids(nz);
                    G9_CK(hipMemcpy(hi.data(), pf.it_.p, (size_t) imax * 8, hipMemcpyDeviceToHost));
                    G9_CK(hipMemcpy(hm.data(), pf.map_.p, (size_t) nz * 4, hipMemcpyDeviceToHost));
                    G9_CK(hipMemcpy(hs.data(), pf.slots_.p, (size_t) nz * 4, hipMemcpyDeviceToHost));
                    G9_CK(hipMemcpy(ids.data(), pf.moe_ids_.p, (size_t) nz * 4, hipMemcpyDeviceToHost));
                    std::vector<int> cnt(NE + 1, 0);
                    for (int z = 0; z < nz; ++z) ++cnt[ids[z] + 1];
                    for (int e = 0; e < NE; ++e) cnt[e + 1] += cnt[e];
                    int items = 0, rows = 0, bad = 0, badit = 0;
                    for (int e = 0; e < NE; ++e) items += (cnt[e + 1] - cnt[e] + nt_it - 1) / nt_it;
                    std::vector<char> seen((size_t) nz, 0);
                    for (int z = 0; z < nz; ++z) {
                        const int r = hs[z];
                        if (r < 0 || r >= nz || seen[r] || hm[r] != z / NZ || ids[z] < 0 || ids[z] >= NE) ++bad;
                        else seen[r] = 1;
                    }
                    for (int k = 0; k < imax; ++k) {
                        const int w0 = hi[2 * k], r0 = hi[2 * k + 1], nr = w0 >> 16, e = w0 & 0xFFFF;
                        if (k < items && (nr < 1 || nr > nt_it || e >= NE || r0 < cnt[e] || r0 + nr > cnt[e + 1])) ++badit;
                        rows += nr;
                    }
                    fprintf(stderr, "nm grp chk: nz %d items %d imax %d rows %d bad %d badit %d nt_it %d\n", nz, items, imax, rows, bad, badit,
                            nt_it);
                }
            }
        } else {   // the host grouping (G9_NM_MOE_HOST=1): fallback / A-B
            G9_CK(hipMemcpyAsync(pf.h_ids.data(), pf.moe_ids_.p, (size_t) nz * 4, hipMemcpyDeviceToHost, LV().st_));
            G9_CK(hipStreamSynchronize(LV().st_));
            std::vector<int> cnt(NE + 1, 0), base(NE, 0);
            for (int z = 0; z < nz; ++z) {
                if (pf.h_ids[z] < 0 || pf.h_ids[z] >= NE) throw std::runtime_error("nemochonk: prefill: bad expert id");
                ++cnt[pf.h_ids[z] + 1];
            }
            for (int e = 0; e < NE; ++e) cnt[e + 1] += cnt[e];
            for (int e = 0; e < NE; ++e) base[e] = cnt[e];
            pf.h_it.clear();
            for (int e = 0; e < NE; ++e)
                for (int r = base[e]; r < cnt[e + 1]; r += nt_it) {
                    pf.h_it.push_back(e | std::min(nt_it, cnt[e + 1] - r) << 16);
                    pf.h_it.push_back(r);
                }
            if ((int) pf.h_it.size() / 2 > imax) throw std::runtime_error("nemochonk: prefill: MoE item rows overflow");
            for (int j = (int) pf.h_it.size() / 2; j < imax; ++j) { pf.h_it.push_back(0); pf.h_it.push_back(0); }
            pf.h_map.assign((size_t) nz, -1);
            std::vector<int> cur(base);
            for (int z = 0; z < nz; ++z) { const int e = pf.h_ids[z], sl = cur[e]++; pf.h_slot[z] = sl; pf.h_map[sl] = z / NZ; }
            G9_CK(hipMemcpyAsync(pf.it_.p, pf.h_it.data(), (size_t) imax * 8, hipMemcpyHostToDevice, LV().st_));
            G9_CK(hipMemcpyAsync(pf.slots_.p, pf.h_slot.data(), (size_t) nz * 4, hipMemcpyHostToDevice, LV().st_));
            G9_CK(hipMemcpyAsync(pf.map_.p, pf.h_map.data(), (size_t) nz * 4, hipMemcpyHostToDevice, LV().st_));
        }
        k_nm_rows_gather<<<dim3((nb9 + 255) / 256, ns), 256, 0, LV().st_>>>((const int *) pf.lat8_.p, (int *) pf.lat8r_.p, pf.map_.as<int>(), nb9);
        if (x4) mv_q8_to_f16_x4(pf.lat8r_.p, L / 32, pf.y16_.p, L, ns, L, LV().st_);
        if (!nm_no_mv() && !mv_q8_items(Wu, pf.it_.as<int>(), imax, pf.lat8r_.p, L / 32, pf.up10_.as<float>(), FR, LV().st_,
                                        x4 ? pf.y16_.p : nullptr, L))
            throw std::runtime_error("nemochonk: prefill: no expert up items (ffn_up_exps)");
    } else {
        k_nm_rows_rep<<<dim3((nb9 + 255) / 256, nz), 256, 0, LV().st_>>>(pf.lat8_.as<uint8_t>(), pf.lat8r_.as<uint8_t>(), NZ, nb9);
        if (!nm_no_mv() && !mv_q8_ids(Wu, pf.moe_ids_.as<int>(), nz, pf.lat8r_.p, L / 32, pf.up10_.as<float>(), FR, LV().st_))
            throw std::runtime_error("nemochonk: prefill: no expert up matvec (ffn_up_exps)");
    }
    k_nm_relu2<<<(int) (((int64_t) ns * FR + 255) / 256), 256, 0, LV().st_>>>(pf.up10_.as<float>(), (nm_q8_1 *) pf.up10_8_.p, (int64_t) ns * FR,
                                                                           c_.relu_clamp);
    nm_prof_mark(NM_PF_DN, LV().st_);
    if (items) {
        if (x4) mv_q8_to_f16_x4(pf.up10_8_.p, FR / 32, pf.y16_.p, FR, ns, FR, LV().st_);
        if (!nm_no_mv() && !mv_q8_items(Wd, pf.it_.as<int>(), imax, pf.up10_8_.p, FR / 32, pf.dn10_.as<float>(), L, LV().st_,
                                        x4 ? pf.y16_.p : nullptr, FR))
            throw std::runtime_error("nemochonk: prefill: no expert down items (ffn_down_exps)");
    } else if (!nm_no_mv() && !mv_q8_ids(Wd, pf.moe_ids_.as<int>(), nz, pf.up10_8_.p, FR / 32, pf.dn10_.as<float>(), L, LV().st_))
        throw std::runtime_error("nemochonk: prefill: no expert down matvec (ffn_down_exps)");
    nm_prof_mark(NM_PF_SUM, LV().st_);
    if (items)
        k_nm_moe_sum_s<<<dim3((L + 255) / 256, P), 256, 0, LV().st_>>>(pf.dn10_.as<float>(), pf.moe_w_.as<float>(), pf.slots_.as<int>(), pf.lat_.as<float>(), NZ, L);
    else
        k_nm_moe_sum<<<dim3((L + 255) / 256, P), 256, 0, LV().st_>>>(pf.dn10_.as<float>(), pf.moe_w_.as<float>(), pf.lat_.as<float>(), NZ, L);
    nm_dbg("ffn_moe_down", il, pf.dn10_.as<float>(), P * NZ * L);
    if (paired_ && !nm_nosum()) { nm_prof_mark(NM_PF_XS, LV().st_); S().comm->sum(LV().rank_, pf.lat_.as<float>(), (size_t) P * L, LV().st_); nm_prof_mark(NM_PF_XS, LV().st_); }
    nm_dbg("ffn_moe_sum", il, pf.lat_.as<float>(), L);
    k_nm_norm<<<dim3(1, P), 256, 0, LV().st_>>>(pf.lat_.as<float>(), V(il, "ffn_routed_norm.weight"), pf.lat_.as<float>(),
                                                (nm_q8_1 *) pf.lat8_.p, L, c_.eps);
    nm_dbg("ffn_routed_norm", il, pf.lat_.as<float>(), L);
    nm_prof_mark(NM_PF_LU, LV().st_);
    mv_pf(il, "ffn_latent_up.weight", pf.lat_.as<float>() + (paired_ ? (int64_t) LV().rank_ * Lu.L.K : 0),
          (const char *) pf.lat8_.p + (paired_ ? (size_t) LV().rank_ * q8_bytes(Lu.L.K) : 0), our, E, P, false, L, L / 32);
    if (paired_ && !nm_nosum()) { nm_prof_mark(NM_PF_XS, LV().st_); S().comm->sum(LV().rank_, pf.ou_.as<float>(), (size_t) 2 * pf.P * E, LV().st_); nm_prof_mark(NM_PF_XS, LV().st_); }
    nm_dbg("ffn_routed_up", il, our, E_);
    nm_prof_mark(NM_PF_WR, LV().st_);
    write_hc_pf(il, "hc_ffn_mix.weight", "hc_ffn_write.weight", our, ous, (int) E_, P);
}

void Nemochonk::layer_pf(int il, int P) {
    NmPf & pf = PF();
    nm_prof_mark(NM_PF_RD, LV().st_);
    k_nm_read<<<dim3(1, P), 512, 0, LV().st_>>>(pf.streams_.as<float>(), V(il, "hc_attn_read.weight"), V(il, "attn_norm.weight"),
                                                pf.xa_.as<float>(), (nm_q8_1 *) pf.aq8_.p, E_, c_.eps);
    nm_dbg("attn_norm", il, pf.xa_.as<float>(), E_);
    if (c_.n_ff_exp[il])   // the MoE's read: the streams before the mixer's write (llama's `shortcut`)
        k_nm_read<<<dim3(1, P), 512, 0, LV().st_>>>(pf.streams_.as<float>(), V(il, "hc_moe_read.weight"), V(il, "ffn_pre_exp_norm.weight"),
                                                    pf.xb_.as<float>(), (nm_q8_1 *) pf.bq8_.p, E_, c_.eps);
    const bool mx_hc = c_.is_recr[il] ? run_gdp_pf(il, P) : run_attn_pf(il, P);
    nm_dbg("mixer_out", il, pf.out_.as<float>(), E_);
    nm_prof_mark(NM_PF_WR, LV().st_);
    if (!mx_hc) write_hc_pf(il, "hc_attn_mix.weight", "hc_attn_write.weight", pf.out_.as<float>(), nullptr, E_, P);
    if (c_.n_ff_exp[il]) {
        run_moe_pf(il, P);
    } else if (c_.n_ff[il]) {
        const int F = (int) M(il, "ffn_up.weight").L.N;
        nm_prof_mark(NM_PF_RD, LV().st_);
        k_nm_read<<<dim3(1, P), 512, 0, LV().st_>>>(pf.streams_.as<float>(), V(il, "hc_ffn_read.weight"), V(il, "ffn_norm.weight"),
                                                    pf.xa_.as<float>(), (nm_q8_1 *) pf.aq8_.p, E_, c_.eps);
        nm_prof_mark(NM_PF_SH, LV().st_);
        mv_pf(il, "ffn_up.weight", pf.xa_.as<float>(), pf.aq8_.p, pf.mid_.as<float>(), F, P, false);
        k_nm_relu2<<<(int) (((int64_t) P * F + 255) / 256), 256, 0, LV().st_>>>(pf.mid_.as<float>(), (nm_q8_1 *) pf.mid8_.p, (int64_t) P * F,
                                                                             c_.relu_clamp);
        nm_dbg("ffn_up", il, pf.mid_.as<float>(), F);
        nm_prof_mark(NM_PF_LU, LV().st_);
        mv_pf(il, "ffn_down.weight", pf.mid_.as<float>(), pf.mid8_.p, pf.out_.as<float>(), E_, P, true);
        nm_dbg("ffn_down", il, pf.out_.as<float>(), E_);
        nm_prof_mark(NM_PF_WR, LV().st_);
        write_hc_pf(il, "hc_ffn_mix.weight", "hc_ffn_write.weight", pf.out_.as<float>(), nullptr, E_, P);
    }
    nm_dbg("l_out", il, pf.streams_.as<float>(), 3 * E_);
}

void Nemochonk::head_pf(int P, int r, float * all_out) {
    NmPf & pf = PF();
    nm_prof_mark(NM_PF_HEAD, LV().st_);
    const int hn = c_.n_vocab / NG_;
    const DevMat & W = lm();
    const char * hr = "hc_head_read.weight", * on = "output_norm.weight";
    {   // the chunk's last token into the slot's logits_: what the sampler reads
        k_nm_read<<<dim3(1, 1), 512, 0, LV().st_>>>(pf.streams_.as<float>() + (size_t) (P - 1) * 3 * E_, Gl(hr), Gl(on), pf.xa_.as<float>(),
                                                    (nm_q8_1 *) pf.aq8_.p, E_, c_.eps);
        if (mtp_on_)   // the trunk's h at the chunk's last token: the MTP cycle's first draft input
            G9_CK(hipMemcpyAsync(mtp_b_[cur_slot()].ht_.p, pf.xa_.p, (size_t) E_ * 4, hipMemcpyDeviceToDevice, LV().st_));
        if (!nm_no_mv()) {
            if (W.quant()) mv_q8(W, 0, pf.aq8_.p, E_ / QK8, live_[cur_slot()].logits_.as<float>(), W.L.N, 1, LV().st_);
            else mv_f32(W, 0, pf.xa_.as<float>(), E_, live_[cur_slot()].logits_.as<float>(), W.L.N, 1, LV().st_);
        }
    }
    if (!all_out) { nm_prof_mark(NM_PF_HEAD, LV().st_); return; }
    if (getenv("G9_NM_HEAD_TRACE")) {   // a plain copy of the head's size: is the copy itself slow on this card/stream?
        auto tq = std::chrono::steady_clock::now();
        G9_CK(hipStreamSynchronize(LV().st_));
        auto tq2 = std::chrono::steady_clock::now();
        G9_CK(hipMemcpyAsync(pf.hl, pf.logits_.p, (size_t) NM_HEAD_BLK * hn * 4, hipMemcpyDeviceToHost, LV().st_));
        G9_CK(hipStreamSynchronize(LV().st_));
        auto tq3 = std::chrono::steady_clock::now();
        fprintf(stderr, "nm head probe: sync %.1f ms, copy %.1f ms (%.1f GB/s)\n",
                std::chrono::duration<double, std::milli>(tq2 - tq).count(),
                std::chrono::duration<double, std::milli>(tq3 - tq2).count(),
                (double) NM_HEAD_BLK * hn * 4 / (std::chrono::duration<double>(tq3 - tq2).count() * 1e9));
    }
    for (int t0 = 0; t0 < P; t0 += NM_HEAD_BLK) {   // a block of tokens at a time: the head is 402 MB of weights a rank
        const int k = std::min(NM_HEAD_BLK, P - t0);
        k_nm_read<<<dim3(1, k), 512, 0, LV().st_>>>(pf.streams_.as<float>() + (size_t) t0 * 3 * E_, Gl(hr), Gl(on), pf.xa_.as<float>(),
                                                    (nm_q8_1 *) pf.aq8_.p, E_, c_.eps);
        bool used_rep = false;
        hipEvent_t hev0 = nullptr, hev1 = nullptr, hev2 = nullptr;
        if (getenv("G9_NM_HEAD_TRACE")) { G9_CK(hipEventCreate(&hev0)); G9_CK(hipEventCreate(&hev1)); G9_CK(hipEventCreate(&hev2)); G9_CK(hipEventRecord(hev0, LV().st_)); }
        if (!nm_no_mv()) {
            // the block's width is NM_HEAD_BLK always (G1: one shape); the weight's fp16 copy stays in the slot for the
            // following blocks (G12: run_repeat, no dequant a block)
            const auto tg = std::chrono::steady_clock::now();
            bool ok = false;
            if (t0 > 0 && pf.gemm) ok = used_rep = pf.gemm->run_repeat(W, pf.xa_.as<float>(), E_, pf.logits_.as<float>(), hn, NM_HEAD_BLK);
            if (!ok) ok = pf_gemm(W, pf.xa_.as<float>(), E_, pf.logits_.as<float>(), hn, k, NM_HEAD_BLK);
            if (!ok) {
                if (W.quant()) mv_q8(W, 0, pf.aq8_.p, E_ / QK8, pf.logits_.as<float>(), hn, k, LV().st_);
                else mv_f32(W, 0, pf.xa_.as<float>(), E_, pf.logits_.as<float>(), hn, k, LV().st_);
            }
            pf.ph_g += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg).count();
        }
        if (hev0) G9_CK(hipEventRecord(hev1, LV().st_));
        const auto ts = std::chrono::steady_clock::now();
        G9_CK(hipMemcpyAsync(pf.hl, pf.logits_.p, (size_t) k * hn * 4, hipMemcpyDeviceToHost, LV().st_));
        const auto ts2 = std::chrono::steady_clock::now();
        if (hev0) G9_CK(hipEventRecord(hev2, LV().st_));
        G9_CK(hipStreamSynchronize(LV().st_));
        const auto ts3 = std::chrono::steady_clock::now();
        if (hev0) {
            float g1 = 0, g2 = 0;
            G9_CK(hipEventElapsedTime(&g1, hev0, hev1)); G9_CK(hipEventElapsedTime(&g2, hev1, hev2));
            fprintf(stderr, "nm head dev t0 %d: pre %.1f gemm %.1f copy %.1f ms\n", t0, g1, g2 - g1, 0.0);
            (void) hipEventDestroy(hev0); (void) hipEventDestroy(hev1); (void) hipEventDestroy(hev2);
        }
        pf.ph_s += std::chrono::duration<double, std::milli>(ts3 - ts).count();
        if (getenv("G9_NM_HEAD_TRACE"))
            fprintf(stderr, "nm head blk t0 %d k %d rep %d: memcpy %.1f ms, sync %.1f ms\n", t0, k, (int) used_rep,
                    std::chrono::duration<double, std::milli>(ts2 - ts).count(), std::chrono::duration<double, std::milli>(ts3 - ts2).count());
        const auto tc = std::chrono::steady_clock::now();
        for (int j = 0; j < k; ++j) memcpy(all_out + (size_t) (t0 + j) * c_.n_vocab + (size_t) r * hn, pf.hl + (size_t) j * hn, (size_t) hn * 4);
        pf.ph_c += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
    }
    nm_prof_mark(NM_PF_HEAD, LV().st_);   // closing mark: the section's own time (nm_prof_pf_done)
}

// P1: the prefill pipeline. G9_NM_PIPE=0: the serial path (prefill_rank: every side of a chunk, every chunk in turn).
static bool nm_pf_pipe_on() { static const bool v = nm_env("G9_NM_PIPE", 1) != 0; return v; }
// the handoff from side s - 1 to side s: the chunks the sender has put into its xfer, and those the receiver has copied
// out of it (the sender may reuse the buffer after that)
struct NmPfPipe {
    std::mutex m;
    std::condition_variable cv;
    int produced = 0, acked = 0;
    bool stop = false;
};
static thread_local const std::atomic<bool> * nm_pf_stop = nullptr;   // the pipeline's abort flag (a side or a rank failed)
// G9_NM_PIPE_CHK: the handoff's data check. The sender hashes its xfer once the copy out of the card is done; the
// receiver hashes the same buffer before copying it in. A mismatch means the handoff raced (a chunk's data in flight
// while the buffer was reused), not a kernel bug
static bool nm_pf_chk() { static const bool v = nm_env("G9_NM_PIPE_CHK", 0) != 0; return v; }
static std::atomic<uint64_t> nm_pf_hsh[64];
static uint64_t nm_pf_hash(const void * p, size_t nb) {
    const uint32_t * w = (const uint32_t *) p;
    const size_t n = nb / 4;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i += 16) { h ^= w[i]; h *= 1099511628211ull; h ^= h >> 29; }
    return h;
}

// one side's chunk body on this rank's card: the first side embeds the chunk, every side writes the step (the position
// and the pair's sum base) and runs its layers. The bases are the caller's (the side's seq_base); the slot is (s, r).
void Nemochonk::nm_pf_side(int s, int r, const int32_t * toks, const float * const * rows, int P, int pos0) {
    const int si = slot_of(s, r);
    set_live(si);
    NmPf & pf = pf_[si];
    pf.pos0 = pos0;
    nm_dbg_cur = pos0;
    if (s == 0) {   // the chunk's embeddings and the streams' init
        for (int i = 0; i < P; ++i) {
            if (rows && rows[i]) memcpy(pf.hrow + (size_t) i * E_, rows[i], (size_t) E_ * 4);   // an image row (the encoder's)
            else embed_row(f_, *emb_, toks[i], pf.hrow + (size_t) i * E_);
        }
        nm_prof_mark(NM_PF_INIT, LV().st_);
        G9_CK(hipMemcpyAsync(pf.emb.p, pf.hrow, (size_t) P * E_ * 4, hipMemcpyHostToDevice, LV().st_));
        k_nm_init_n<<<dim3((E_ + 255) / 256, P), 256, 0, LV().st_>>>(pf.emb.as<float>(), pf.streams_.as<float>(), E_);
    }
    if (pf.gemm) pf.gemm->begin();   // the chunk's matmuls: the last chunk's order (its dequant prefetch)
    {
        NmComm * C = S().comm;
        NmStepD v{};
        v.pos = pos0;
        v.bar = (int) bar_base_[si];
        v.seq = C ? (int) C->seq_base[r] : 0;
        v.xseq = (int) xbase_[s];
        k_nm_step<<<1, 1, 0, LV().st_>>>(v);   // the chunk's sums read the sequence base from the step
    }
    const int lo = s ? cuts_[s - 1] : 0, hi = s + 1 < nside_ ? cuts_[s] : c_.n_layer;
    for (int il = lo; il < hi; ++il) {
        if (nm_pf_stop && nm_pf_stop->load(std::memory_order_relaxed))
            throw std::runtime_error("nemochonk: prefill: another side failed");
        if (nm_pf_trace()) {   // G9_NM_PF_TRACE: a layer a sync, its time (diagnosis)
            const auto tf = std::chrono::steady_clock::now();
            layer_pf(il, P);
            G9_CK(hipStreamSynchronize(LV().st_));
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf).count();
            if (r == 0) fprintf(stderr, "nm pftrace: P %d side %d layer %d: %.1f ms\n", P, s, il, ms);
            fflush(stderr);
        } else {
            layer_pf(il, P);
        }
    }
}

// P1: the hop in its two halves. The sender (a side, both ranks): its streams of the chunk to its own pinned xfer of
// the side's slots. The receiver (the next side): the previous side's xfer into its slots, and the streams back.
void Nemochonk::nm_pf_hop_send(int s, int P) {
    const auto th0 = std::chrono::steady_clock::now();
    const bool hh = nm_hop_f16();
    const int64_t nst = (int64_t) P * 3 * E_;
    const size_t nb = (size_t) nst * (hh ? 2 : 4);
    const unsigned g1 = (unsigned) ((nst + 255) / 256);
    for (int r = 0; r < NG_; ++r) {
        const int si = slot_of(s, r);
        set_live(si);
        NmPf & pf = pf_[si];
        nm_prof_mark(NM_PF_HOP, LV().st_);
        if (hh) k_nm_cvt_f2h<<<g1, 256, 0, LV().st_>>>(pf.streams_.as<float>(), (__half *) pf.hstreams_.p, nst);
        G9_CK(hipStreamSynchronize(LV().st_));
        G9_CK(hipMemcpyAsync(pf.xfer, hh ? pf.hstreams_.p : pf.streams_.p, nb, hipMemcpyDeviceToHost, LV().st_));
        G9_CK(hipStreamSynchronize(LV().st_));
        if (nm_pf_chk()) nm_pf_hsh[si].store(nm_pf_hash(pf.xfer, nb), std::memory_order_relaxed);
    }
    pf_hop_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
}

void Nemochonk::nm_pf_hop_recv(int s, int P) {
    const auto th0 = std::chrono::steady_clock::now();
    const bool hh = nm_hop_f16();
    const int64_t nst = (int64_t) P * 3 * E_;
    const size_t nb = (size_t) nst * (hh ? 2 : 4);
    const unsigned g1 = (unsigned) ((nst + 255) / 256);
    for (int r = 0; r < NG_; ++r) {
        const int si = slot_of(s, r), sp = slot_of(s - 1, r);
        set_live(si);
        NmPf & pf = pf_[si];
        nm_prof_mark(NM_PF_HOP, LV().st_);
        if (nm_pf_chk()) {
            const uint64_t hs = nm_pf_hsh[sp].load(std::memory_order_relaxed), hr = nm_pf_hash(pf_[sp].xfer, nb);
            if (hs != hr)
                fprintf(stderr, "nm pipe: xfer hash mismatch side %d r %d P %d: sent %016llx read %016llx\n", s, r, P,
                        (unsigned long long) hs, (unsigned long long) hr);
        }
        G9_CK(hipMemcpyAsync(hh ? pf.hstreams_.p : pf.streams_.p, pf_[sp].xfer, nb, hipMemcpyHostToDevice, LV().st_));
        // this copy has read the sender's xfer when the event completes (the caller then lets the sender reuse it)
        hipEvent_t ev = nullptr;
        G9_CK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
        G9_CK(hipEventRecord(ev, LV().st_));
        G9_CK(hipEventSynchronize(ev));
        G9_CK(hipEventDestroy(ev));
        if (hh) k_nm_cvt_h2f<<<g1, 256, 0, LV().st_>>>((const __half *) pf.hstreams_.p, pf.streams_.as<float>(), nst);
    }
    pf_hop_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
}

// the serial path (G9_NM_PIPE=0): one rank, every side of the chunk, then the head (the two ranks on two threads)
void Nemochonk::prefill_rank(const int32_t * toks, const float * const * rows, int P, int pos0, int r, float * all_out) {
    const auto tr0 = std::chrono::steady_clock::now();
    for (int s = 0; s < nside_; ++s) {
        if (s > 0) {   // the hop: this rank's streams of the previous side's card to the host, then to this side's card
            const auto th0 = std::chrono::steady_clock::now();
            nm_prof_mark(NM_PF_HOP, LV().st_);
            set_live(slot_of(s - 1, r));
            NmPf & pa = PF();
            const bool hh = nm_hop_f16();
            const int64_t nst = (int64_t) P * 3 * E_;
            const size_t nb = (size_t) nst * (hh ? 2 : 4);
            const unsigned g1 = (unsigned) ((nst + 255) / 256);
            if (hh) k_nm_cvt_f2h<<<g1, 256, 0, LV().st_>>>(pa.streams_.as<float>(), (__half *) pa.hstreams_.p, nst);
            G9_CK(hipStreamSynchronize(LV().st_));
            G9_CK(hipMemcpyAsync(pa.xfer, hh ? pa.hstreams_.p : pa.streams_.p, nb, hipMemcpyDeviceToHost, LV().st_));
            G9_CK(hipStreamSynchronize(LV().st_));
            set_live(slot_of(s, r));
            G9_CK(hipMemcpyAsync(hh ? PF().hstreams_.p : PF().streams_.p, pa.xfer, nb, hipMemcpyHostToDevice, LV().st_));
            if (hh) k_nm_cvt_h2f<<<g1, 256, 0, LV().st_>>>((const __half *) PF().hstreams_.p, PF().streams_.as<float>(), nst);
            pf_hop_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
        }
        nm_pf_side(s, r, toks, rows, P, pos0);
    }
    set_live(slot_of(home_side(), r));
    head_pf(P, r, all_out);
    nm_prof_pf_done(P);
    if (getenv("G9_NM_PF_RANK"))   // G22 diagnosis: the two ranks' own chunk times (a drift a sum would wait on)
        fprintf(stderr, "nm pf rank %d chunk %d: %.1f ms\n", r, P,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count());
    if (getenv("G9_NM_PF_STAT")) {
        fprintf(stderr, "nm prefill rank %d chunk %d: hop %.1f ms\n", r, P, pf_hop_ms);
        pf_hop_ms = 0;
    }
}

const float * Nemochonk::prefill(const int32_t * toks, int n, float * all_logits, bool mtp_prime_on) {
    return prefill_rows(toks, nullptr, n, all_logits, mtp_prime_on);
}

const float * Nemochonk::prefill_rows(const int32_t * toks, const float * const * rows, int n, float * all_logits, bool mtp_prime_on) {
    if (n < 1) throw std::runtime_error("nemochonk: prefill of no tokens");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("nemochonk: context full");
    if (!idx_on_ && n_past_ + n > c_.idx_topk)
        throw std::runtime_error("nemochonk: position " + std::to_string(n_past_ + n - 1) + " is past the dense attention limit (" +
                                 std::to_string(c_.idx_topk) + "): the lightning indexer is off or its tensors are missing");
    const int pm = nm_pchunk();
    if (pm <= 0) throw std::runtime_error("nemochonk: prefill chunk 0 (G9_NM_PCHUNK)");
    const bool stat = getenv("G9_NM_PF_STAT") != nullptr;
    const auto tp0 = std::chrono::steady_clock::now();
    for (auto & p : pf_) { p.pfg_ms = p.pfa_ms = 0; p.pfg_n = p.pfa_n = 0; p.ph_g = p.ph_s = p.ph_c = 0; }   // the stat is this call's
    for (int si = 0; si < (int) slots_.size(); ++si) nm_pf_alloc(si, pm);   // the chunk width (G1)
    // a small chunk (the MTP verify, the accepted prefix re-fed) takes the matvecs: pf_gemm's width is the chunk's own
    // (<= 8 columns), so every dense matrix reads its weights once for those columns instead of running a 512-column
    // GEMM (which is what the prompt's chunks were sized for)
    pf_ng_ = n <= 8 ? 8 : 0;
    const auto tp1 = std::chrono::steady_clock::now();
    const int nch = (n + pm - 1) / pm;
    std::vector<int> cpoff((size_t) nch), cpp((size_t) nch);
    for (int i = 0, s = 0; i < nch; ++i) {
        const int P = (n - s + nch - i - 1) / (nch - i);   // Qwen4's balanced chunks: no tiny tail
        cpoff[(size_t) i] = s; cpp[(size_t) i] = P;
        s += P;
    }
    std::atomic<bool> stop{false};
    if (nm_pf_pipe_on() && nside_ > 1) {
        // P1: a thread a side (rank 0 on it, rank 1 on a helper a chunk, as the serial path). Side s works on chunk
        // i + 1 while side s - 1 runs chunk i: a chunk has no cross-side dependency (a side's KV rows and GDP state are
        // its own, in stream order). The wall is ~(nchunks + nsides - 1) x a side, not nchunks x nsides x a side.
        std::vector<NmPfPipe> pipe((size_t) nside_);
        std::mutex em;
        std::exception_ptr err;
        // P1 power: one board of a PSU group at a time. A PSU feeds two boards (4 consecutive cards); four dies of one
        // group at full power kill that group's SMU (measured with a pure fp16 FMA loop: 4 dies at 110 W = dead in
        // seconds, 2 dies at 125 W = fine, 3 boards one a group = fine), and the pipeline has every side computing at
        // once. So a side is admitted to its chunk only while no side of its PSU group is computing: at most 3 sides
        // (the 3 groups), one a group. G9_NM_PIPE_W=n: the width (0 = off, the old 5-wide pipeline); G9_NM_PIPE_GRP=0:
        // no group rule (only the width).
        struct NmPfGate {
            std::mutex m;
            std::condition_variable cv;
            int gb[8] = {0};                  // the busy sides a group (card / 4)
            int busy = 0;
            int width = 3;
            bool grp_rule = true;
        } gate;
        gate.width = nm_env("G9_NM_PIPE_W", 3);
        gate.grp_rule = nm_env("G9_NM_PIPE_GRP", 1) != 0;
        std::vector<int> pg((size_t) nside_, 0);
        for (int s = 0; s < nside_; ++s) pg[(size_t) s] = (slots_[slot_of(s, 0)].dev / 4) & 7;
        static const bool gdbg = getenv("G9_NM_PIPE_DBG") != nullptr;
        const bool dbg = gdbg;
        // the waiters, ordered by arrival (a ticket): the oldest *eligible* one is admitted. A plain FIFO
        // head-of-line-blocks (the head waits for its own group while the sides behind it could run), and a free
        // race starves the side with no input dependency; the ticket rule has neither.
        struct NmGateW { int s; long long t; };
        std::vector<NmGateW> gq;
        long long gseq = 0;
        auto gate_elig = [&](int s) {
            return gate.busy < gate.width && (!gate.grp_rule || gate.gb[pg[(size_t) s]] == 0);
        };
        auto gate_take = [&](int s, int ci) -> bool {   // false: the pipeline stopped, nothing was taken
            if (gate.width <= 0) return true;
            const int my = pg[(size_t) s];
            std::unique_lock<std::mutex> lk(gate.m);
            const long long myt = ++gseq;
            gq.push_back({s, myt});
            auto mine = [&] {
                if (!gate_elig(s)) return false;
                for (const NmGateW & w : gq)
                    if (w.s != s && w.t < myt && gate_elig(w.s)) return false;   // an older waiter that can go
                return true;
            };
            if (gdbg) fprintf(stderr, "gate wait t%u s%d g%d c%d busy%d gb %d/%d/%d q%d\n", (unsigned) std::hash<std::thread::id>{}(std::this_thread::get_id()) & 0xffffu, s, my, ci, gate.busy, gate.gb[0], gate.gb[1], gate.gb[2], (int) gq.size());
            gate.cv.wait(lk, [&] { return stop.load(std::memory_order_relaxed) || mine(); });
            const bool got = !stop.load(std::memory_order_relaxed) && mine();
            for (auto it = gq.begin(); it != gq.end(); ++it) if (it->s == s) { gq.erase(it); break; }
            if (got) { gate.gb[my]++; gate.busy++; }
            if (gdbg) fprintf(stderr, "gate %s t%u s%d g%d c%d busy%d\n", got ? "take" : "STOP", (unsigned) std::hash<std::thread::id>{}(std::this_thread::get_id()) & 0xffffu, s, my, ci, gate.busy);
            return got;
        };
        auto gate_drop = [&](int s, int ci) {
            if (gate.width <= 0) return;
            const int my = pg[(size_t) s];
            std::lock_guard<std::mutex> lk(gate.m);
            if (gate.gb[my] > 0) { gate.gb[my]--; gate.busy--; }
            if (gdbg) fprintf(stderr, "gate drop t%u s%d g%d c%d busy%d\n", (unsigned) std::hash<std::thread::id>{}(std::this_thread::get_id()) & 0xffffu, s, my, ci, gate.busy);
            gate.cv.notify_all();
        };
        struct NmGateHold {   // releases the side's slot when the chunk's body leaves its scope
            const std::function<void()> * drop;
            ~NmGateHold() { if (drop && *drop) (*drop)(); }
        };
        auto set_err = [&] {
            {
                std::lock_guard<std::mutex> lk(em);
                if (!err) err = std::current_exception();
            }
            stop.store(true, std::memory_order_relaxed);
            for (auto & c : pipe) { std::lock_guard<std::mutex> lk(c.m); c.stop = true; c.cv.notify_all(); }
            { std::lock_guard<std::mutex> lk(gate.m); gate.cv.notify_all(); }
        };
        auto stage = [&](int s) {
            nm_pf_stop = &stop;
            try {
                for (int ci = 0; ci < nch; ++ci) {
                    if (stop.load(std::memory_order_relaxed)) return;
                    // P1 position: the chunk's offsets into this call are relative (cpoff), the positions the kernels
                    // write are absolute (n_past_ + it): a feed() past the first (a checkpoint boundary, a restored
                    // prefix, the tail after one) otherwise rewrote the KV rows of the prompt's start with its suffix
                    const int P = cpp[(size_t) ci], coff = cpoff[(size_t) ci], pos0 = n_past_ + coff;
                    const int32_t * tk = toks + coff;
                    const float * const * rw = rows ? rows + coff : nullptr;
                    float * out = all_logits ? all_logits + (size_t) coff * c_.n_vocab : nullptr;
                    if (s > 0) {   // the previous side's streams of this chunk are in its xfer: copy them in
                        NmPfPipe & ch = pipe[(size_t) s];
                        {
                            std::unique_lock<std::mutex> lk(ch.m);
                            if (dbg) fprintf(stderr, "hop  wait-prod s%d c%d (prod %d acked %d)\n", s, ci, ch.produced, ch.acked);
                            ch.cv.wait(lk, [&] { return ch.produced > ci || ch.stop; });
                            if (ch.stop) return;
                        }
                        nm_pf_hop_recv(s, P);
                        { std::lock_guard<std::mutex> lk(ch.m); ch.acked = ci + 1; ch.cv.notify_all(); }
                        if (dbg) fprintf(stderr, "hop  recv      s%d c%d acked %d\n", s, ci, ci + 1);
                    }
                    if (!gate_take(s, ci)) return;   // one board of a PSU group computes at a time
                    bool gheld = true;               // released right after the compute: the handoff bookkeeping
                    const std::function<void()> grel = [&] { if (gheld) { gheld = false; gate_drop(s, ci); } };
                    NmGateHold ghold{&grel};         // (the acked wait, hop_send) must not hold the slot: a side waiting
                                                     // for the next side's ack while the next side waits for a slot deadlocks
                    nm_seq_alloc_side(s);   // the chunk's bases (both ranks of the side, before the enqueue threads)
                    std::exception_ptr e1;
                    std::thread h1;
                    if (NG_ > 1) h1 = std::thread([&] {
                        nm_pf_stop = &stop;
                        nm_worker = true;
                        try { nm_pf_side(s, 1, tk, rw, P, pos0); } catch (...) { e1 = std::current_exception(); stop.store(true, std::memory_order_relaxed); }
                    });
                    try {
                        nm_pf_side(s, 0, tk, rw, P, pos0);
                    } catch (...) {
                        stop.store(true, std::memory_order_relaxed);
                        if (h1.joinable()) h1.join();
                        throw;
                    }
                    if (h1.joinable()) h1.join();
                    if (e1) std::rethrow_exception(e1);
                    if (stop.load(std::memory_order_relaxed)) return;
                    // the gate is about the cards, not the host: nm_pf_side only enqueues, so drain the side's streams
                    // (both ranks) before the slot is released, or the next side of this group starts on its cards while
                    // this one's are still executing
                    for (int r = 0; r < NG_; ++r) { set_live(slot_of(s, r)); G9_CK(hipStreamSynchronize(LV().st_)); }
                    set_live(slot_of(s, 0));
                    if (s + 1 < nside_) {
                        grel();
                        if (ci > 0) {   // the receiver's copy out of our xfer of chunk ci - 1 frees the buffer
                            NmPfPipe & ch = pipe[(size_t) s + 1];
                            std::unique_lock<std::mutex> lk(ch.m);
                            if (dbg) fprintf(stderr, "hop  wait-ack  s%d c%d (acked %d)\n", s, ci, ch.acked);
                            ch.cv.wait(lk, [&] { return ch.acked >= ci || ch.stop; });
                            if (ch.stop) return;
                        }
                        nm_pf_hop_send(s, P);
                        if (dbg) fprintf(stderr, "hop  send      s%d c%d\n", s, ci);
                        NmPfPipe & ch = pipe[(size_t) s + 1];
                        { std::lock_guard<std::mutex> lk(ch.m); ch.produced = ci + 1; ch.cv.notify_all(); }
                    } else {   // the home side: the head (a rank a call), then the chunk's draft rows
                        for (int r = 0; r < NG_; ++r) {
                            set_live(slot_of(s, r));
                            head_pf(P, r, out);
                        }
                        bool img_chunk = false;   // the draft's rows pair a position's h with its token's embedding: an image row has neither
                        if (rows) for (int i = 0; i < P && !img_chunk; ++i) img_chunk = rows[coff + i] != nullptr;
                        if (mtp_on_ && mtp_prime_on && !img_chunk) mtp_prime(tk, P, pos0);
                        grel();
                        if (chunk_done) chunk_done(n_past_ + coff + P);   // the home side's chunk is the last of it: its position
                    }
                    nm_prof_pf_done(P);   // G9_NM_PROF: a side's sections of its chunk (its own thread's timeline)
                }
            } catch (...) { set_err(); }
        };
        std::vector<std::thread> th;
        th.reserve((size_t) nside_);
        for (int s = 0; s < nside_; ++s) th.emplace_back(stage, s);
        for (auto & t : th) t.join();
        nm_pf_stop = nullptr;
        if (err) std::rethrow_exception(err);
        pf_last_P_ = cpp[(size_t) nch - 1];
        n_past_ += n;
        set_live(slot_of(home_side(), 0));   // the caller's live slot: the home rank 0 (the serial path leaves it there)
    } else {
        for (int ci = 0; ci < nch; ++ci) {
            const int P = cpp[(size_t) ci], s = cpoff[(size_t) ci];
            nm_seq_alloc();
            float * out = all_logits ? all_logits + (size_t) s * c_.n_vocab : nullptr;
            if (NG_ > 1) {
                std::thread w;
                werr_ = nullptr;
                nm_pf_stop = &stop;
                w = std::thread([this, toks, rows, s, P, out, &stop] {
                    nm_worker = true;
                    nm_pf_stop = &stop;
                    try { prefill_rank(toks + s, rows ? rows + s : nullptr, P, n_past_, 1, out); }
                    catch (...) { werr_ = std::current_exception(); stop.store(true, std::memory_order_relaxed); }
                    nm_worker = false;
                });
                try {
                    prefill_rank(toks + s, rows ? rows + s : nullptr, P, n_past_, 0, out);
                } catch (...) {
                    stop.store(true, std::memory_order_relaxed);
                    w.join();
                    nm_pf_stop = nullptr;
                    throw;
                }
                w.join();
                nm_pf_stop = nullptr;
                if (werr_) { const std::exception_ptr e = werr_; werr_ = nullptr; std::rethrow_exception(e); }
            } else {
                nm_pf_stop = &stop;
                try { prefill_rank(toks + s, rows ? rows + s : nullptr, P, n_past_, 0, out); }
                catch (...) { nm_pf_stop = nullptr; throw; }
                nm_pf_stop = nullptr;
            }
            pf_last_P_ = P;
            bool img_chunk = false;   // the draft's rows pair a position's h with its token's embedding: an image row has neither
            if (rows) for (int i = 0; i < P && !img_chunk; ++i) img_chunk = rows[s + i] != nullptr;
            if (mtp_on_ && mtp_prime_on && !img_chunk) mtp_prime(toks + s, P, n_past_);   // the draft's rows for this chunk's positions
            n_past_ += P;
            if (chunk_done) chunk_done(n_past_);
        }
    }
    for (auto & c : comms_) c->check();
    if (stat) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        const double ams = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        double dq = 0, mm = 0;
        for (auto & p : pf_) if (p.gemm) { dq += p.gemm->dq_ms; mm += p.gemm->mm_ms; }
        fprintf(stderr, "nm prefill: %d tokens, chunk %d: %.1f ms (%.1f tok/s), alloc %.1f ms, gemm dq %.1f mm %.1f ms\n", n, pm, ms,
                n / (ms / 1000.0), ams, dq, mm);
        double hg = 0, ha = 0; int ng = 0, na = 0;
        for (auto & p : pf_) { hg += p.pfg_ms; ha += p.pfa_ms; ng += p.pfg_n; na += p.pfa_n; }
        fprintf(stderr, "nm prefill host: run %d calls %.1f ms (%.2f a call), attn %d calls %.1f ms (%.2f a call) (two ranks)\n",
                ng, hg, ng ? hg / ng : 0.0, na, ha, na ? ha / na : 0.0);
        double hg2 = 0, hs2 = 0, hc2 = 0;
        for (auto & p : pf_) { hg2 += p.ph_g; hs2 += p.ph_s; hc2 += p.ph_c; }
        if (hg2 + hs2 + hc2 > 0)
            fprintf(stderr, "nm prefill head host: gemm %.1f ms, d2h+sync %.1f ms, copies %.1f ms (two ranks)\n", hg2, hs2, hc2);
    }
    return live_[cur_slot()].logits_.as<float>();
}

// G1: a card's rocBLAS handle looks up every new (N, K, nt) shape once, ~43 ms of host time: done here, at load, so no
// chunk pays it. One dummy chunk at the chunk width shapes every dense GEMM the sides' layers use (the attention and
// MoE included), the attention at every key-length tile a chunk of this context can reach, and the head's 64-row block.
void Nemochonk::nm_pf_warm() {
    const int pm = std::max(1, nm_pchunk()), E = E_;
    {   // the chunk: the width is nm_pchunk() (the buffers' P), the tokens are a single row of the vocabulary
        std::vector<int32_t> z((size_t) std::min(pm, o_.n_ctx), 0);
        prefill(z.data(), (int) z.size(), nullptr, false);   // no draft rows: the prompt's own read primes those
        reset();
    }
    for (int si = 0; si < (int) slots_.size(); ++si) {
        NmPf & pf = pf_[si];
        if (!pf.gemm) continue;
        const NmSlot & T = slots_[si];
        G9_CK(hipSetDevice(T.dev));
        int ils = -1;
        for (int il = 0; il < c_.n_layer; ++il) if (side_of_layer(il) == T.side && !c_.is_recr[il]) { ils = il; break; }
        if (ils >= 0) {
            const size_t kvr = T.kvk[ils].n / ((size_t) HD_ * 2);
            const int64_t maxnk = std::min(((int64_t) o_.n_ctx - 1 + 2 * pm - 1) / pm * pm, idx_on_ ? ((int64_t) ITK_ / pm + 2) * pm
                                                                                                    : (int64_t) 1 << 40);
            for (int64_t nk = pm; nk <= maxnk && (size_t) nk <= kvr; nk += pm)
                pf.gemm->attn(pf.qk_.as<float>(), T.kvk[ils].p, T.kvv[ils].p, nullptr, pf.ao_.as<float>(), pm, (int) (nk - pm), HQR_, 1,
                              HD_, c_.attn_scale, pm);
        }
        if (T.side == home_side() && !mtp_on_) {   // the head's all_logits block (g9-kld): its GEMM copy needs the room
            const int hn = c_.n_vocab / NG_;
            const DevMat & W = T.w.mat("output.weight");
            DevBuf x((size_t) NM_HEAD_BLK * E * 4), o((size_t) NM_HEAD_BLK * hn * 4);
            G9_CK(hipMemset(x.p, 0, x.n)); G9_CK(hipMemset(o.p, 0, o.n));
            pf.gemm->run(W, x.as<float>(), E, o.as<float>(), hn, NM_HEAD_BLK);
        }
        G9_CK(hipStreamSynchronize(live_[si].st_));
    }
    G9_CK(hipSetDevice(slots_[0].dev));
}

} // namespace g9
