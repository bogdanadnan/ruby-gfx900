// Shared declarations of the mv*.hip translation units: include, then an .inc or the TU body,
// and close the namespace at the end of the file.
#pragma once
#include <algorithm>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include "common.cuh"
#include "vecdotq.cuh"
#include "mv.h"
#include "device.h"
#include "g9_dot.h"
#include <cstring>
#include <string>
#include <unordered_map>

namespace g9 {

template <ggml_type T> struct QT;
#define G9_QT(T, BLK, VD, VDR) template <> struct QT<T> { \
    static constexpr int bs = sizeof(BLK); static constexpr int qk = ggml_cuda_type_traits<T>::qk; \
    static constexpr int qi = ggml_cuda_type_traits<T>::qi; static constexpr int vdr = VDR; \
    static __device__ __forceinline__ float vd(const void * x, const block_q8_1 * y, int iqs) { return VD(x, y, 0, iqs); } };
G9_QT(GGML_TYPE_Q4_0,    block_q4_0,    vec_dot_q4_0_q8_1,    VDR_Q4_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q4_1,    block_q4_1,    vec_dot_q4_1_q8_1,    VDR_Q4_1_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q5_0,    block_q5_0,    vec_dot_q5_0_q8_1,    VDR_Q5_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q5_1,    block_q5_1,    vec_dot_q5_1_q8_1,    VDR_Q5_1_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q8_0,    block_q8_0,    vec_dot_q8_0_q8_1,    VDR_Q8_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q1_0,    block_q1_0,    vec_dot_q1_0_q8_1,    VDR_Q1_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q2_0,    block_q2_0,    vec_dot_q2_0_q8_1,    VDR_Q2_0_Q8_1_MMVQ)
G9_QT(GGML_TYPE_MXFP4,   block_mxfp4,   vec_dot_mxfp4_q8_1,   VDR_MXFP4_Q8_1_MMVQ)
G9_QT(GGML_TYPE_NVFP4,   block_nvfp4,   vec_dot_nvfp4_q8_1,   VDR_NVFP4_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q2_K,    block_q2_K,    vec_dot_q2_K_q8_1,    VDR_Q2_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q3_K,    block_q3_K,    vec_dot_q3_K_q8_1,    VDR_Q3_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q4_K,    block_q4_K,    vec_dot_q4_K_q8_1,    VDR_Q4_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q5_K,    block_q5_K,    vec_dot_q5_K_q8_1,    VDR_Q5_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_Q6_K,    block_q6_K,    vec_dot_q6_K_q8_1,    VDR_Q6_K_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ2_XXS, block_iq2_xxs, vec_dot_iq2_xxs_q8_1, VDR_IQ2_XXS_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ2_XS,  block_iq2_xs,  vec_dot_iq2_xs_q8_1,  VDR_IQ2_XS_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ2_S,   block_iq2_s,   vec_dot_iq2_s_q8_1,   VDR_IQ2_S_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ3_XXS, block_iq3_xxs, vec_dot_iq3_xxs_q8_1, VDR_IQ3_XXS_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ3_S,   block_iq3_s,   vec_dot_iq3_s_q8_1,   VDR_IQ3_S_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ1_S,   block_iq1_s,   vec_dot_iq1_s_q8_1,   VDR_IQ1_S_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ1_M,   block_iq1_m,   vec_dot_iq1_m_q8_1,   VDR_IQ1_M_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ4_NL,  block_iq4_nl,  vec_dot_iq4_nl_q8_1,  VDR_IQ4_NL_Q8_1_MMVQ)
G9_QT(GGML_TYPE_IQ4_XS,  block_iq4_xs,  vec_dot_iq4_xs_q8_1,  VDR_IQ4_XS_Q8_1_MMVQ)

static constexpr int g_of(int bs) { return bs % 4 == 0 ? 1 : bs % 2 == 0 ? 2 : 4; }

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
#define GAS __attribute__((address_space(1)))

// load one superblock's W words for this lane (full superblock: quads then dwords)
template <int W>
static __device__ __forceinline__ void load_sb(const uint8_t * sb, int lane, uint32_t (&wv)[W]) {
    constexpr int Q = W / 4, R = W % 4;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const u32x4 v = __builtin_nontemporal_load((const GAS u32x4 *) (sb + q * 1024) + lane);
        wv[4 * q + 0] = v.x; wv[4 * q + 1] = v.y; wv[4 * q + 2] = v.z; wv[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) wv[4 * Q + r] = __builtin_nontemporal_load((const GAS uint32_t *) (sb + Q * 1024 + r * 256) + lane);
}

template <ggml_type T>
static __device__ __forceinline__ float block_dot(const void * x, const block_q8_1 * y) {
    float s = 0.0f;
#pragma unroll
    for (int kqs = 0; kqs < QT<T>::qi; kqs += QT<T>::vdr) s += QT<T>::vd(x, y, kqs);
    return s;
}

// nr: the columns this block computes (<= NT): an item of a grouped expert may have fewer rows than the item width
// (G5); the rows past nr are not computed (a uniform branch, the dot and its output are skipped)
template <ggml_type T, int NT>
static __device__ __forceinline__ void mv_q8_body(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y, int64_t ystride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride,
        int nr = NT) {
    constexpr int BS = QT<T>::bs, G = g_of(BS), W = G * BS / 4, BPQ = QT<T>::qk / QK8_1;
    extern __shared__ float red[];
    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int wg = blockIdx.y * S + wave, SG = S * gridDim.y;   // split-K over blockIdx.y too (partials)
    const uint8_t * base = Wm + (size_t) blockIdx.x * rg_bytes;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int j = wg; j < nsb_full; j += SG) {
        uint32_t wv[W];
        load_sb<W>(base + (size_t) j * W * 256, lane, wv);
#pragma unroll
        for (int b = 0; b < G; ++b)
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (t < nr) acc[t] += block_dot<T>((const uint8_t *) wv + b * BS, y + t * ystride + (int64_t) (j * G + b) * BPQ);
    }
    if (rem && wg == nsb_full % SG) {
        const int j = nsb_full;
        uint32_t wv[W];
        const uint8_t * sb = base + (size_t) j * W * 256;
#pragma unroll
        for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
#pragma unroll
        for (int b = 0; b < G - 1; ++b)
            if (b < rem)
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (t < nr) acc[t] += block_dot<T>((const uint8_t *) wv + b * BS, y + t * ystride + (int64_t) (j * G + b) * BPQ);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) red[(t * S + wave) * 64 + lane] = acc[t];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t < nr) {
                float s = 0.0f;
                for (int w = 0; w < S; ++w) s += red[(t * S + w) * 64 + lane];
                if (row < N) out[blockIdx.y * pstride + t * ostride + row] = s;
            }
    }
}

// G15: MXFP4 in fp16. gfx900 has no dot instruction at all (ggml_cuda_dp4a emulates it with four v_mul_i32_i24), and the
// nibble table lookup (get_int_from_table_16) is redone for every column of an item; v_pk_fma_f16 does two MACs an
// instruction at the same rate. The weights are expanded nibble by nibble from a 256-entry shared table of half2 (a qs
// byte's two e2m1 values); y16 holds the q8_1 int8 values as halves in the pairing the expansion produces
// (k_q8_to_f16_x4: for a superblock's 4 qs dwords i, the pairs (y_i[j], y_{i+4}[j]), j = 0..3).
static __device__ __forceinline__ float x4_e8m0(uint32_t e) { return __uint_as_float(e ? (e << 23) : 0x00400000u); }
static __device__ __forceinline__ __half2 x4_h2u(uint32_t u) { union { uint32_t u; __half2 h; } c; c.u = u; return c.h; }
static __device__ __forceinline__ uint32_t x4_u2h(__half2 h) { union { uint32_t u; __half2 h; } c; c.h = h; return c.u; }

// the M X F P 4 half of mv_q8_body: y16 = the q8_1 blocks' int8 values as halves in the pairing above (k_q8_to_f16_x4),
// y kept for the per-block scale (e8m0 is a block's weight scale, y's d a token's). rem must be 0.
template <int NT>
static __device__ __forceinline__ void mv_q8_body_x4f16(const uint8_t * __restrict__ Wm, const __half * __restrict__ y16, int64_t ys16,
        const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t ostride, int N, int nsb_full, size_t rg_bytes,
        int64_t pstride, int nr) {
    extern __shared__ float red[];
    __shared__ uint32_t x4tab[256];   // a qs byte's two e2m1 values (doubled ints) as half2
    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int wg = blockIdx.y * S + wave, SG = S * gridDim.y;
    const uint8_t * base = Wm + (size_t) blockIdx.x * rg_bytes;
    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        x4tab[i] = x4_u2h(__halves2half2(__int2half_rn(kvalues_mxfp4[i & 15]), __int2half_rn(kvalues_mxfp4[i >> 4])));
    __syncthreads();
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int j = wg; j < nsb_full; j += SG) {
        uint32_t wv[17];
        load_sb<17>(base + (size_t) j * 17 * 256, lane, wv);
#pragma unroll
        for (int b = 0; b < 4; ++b) {   // the superblock's four 17-byte MXFP4 blocks
            const int bo = 17 * b, kq = (bo + 1) >> 2, sq = ((bo + 1) & 3) * 8;
            uint32_t h2[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {   // the block's four qs dwords, their high half from the next wv word
                const int a = kq + i;
                const uint32_t q = sq ? __builtin_amdgcn_alignbit(a + 1 <= 16 ? wv[a + 1] : 0u, wv[a], sq) : wv[a];
                h2[4 * i + 0] = x4tab[q & 0xFFu]; h2[4 * i + 1] = x4tab[(q >> 8) & 0xFFu];
                h2[4 * i + 2] = x4tab[(q >> 16) & 0xFFu]; h2[4 * i + 3] = x4tab[q >> 24];
            }
            const float e = x4_e8m0(wv[bo >> 2] >> ((bo & 3) * 8) & 0xFFu) * 0.5f;
            const int blk = j * 4 + b;
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (t < nr) {
                    __half2 a0 = x4_h2u(0u), a1 = a0;
                    const uint4 * yp = (const uint4 *) (y16 + t * ys16 + (int64_t) blk * 32);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint4 yv = yp[i];
                        a0 = __hfma2(x4_h2u(h2[4 * i + 0]), x4_h2u(yv.x), a0);
                        a1 = __hfma2(x4_h2u(h2[4 * i + 1]), x4_h2u(yv.y), a1);
                        a0 = __hfma2(x4_h2u(h2[4 * i + 2]), x4_h2u(yv.z), a0);
                        a1 = __hfma2(x4_h2u(h2[4 * i + 3]), x4_h2u(yv.w), a1);
                    }
                    const float2 f = __half22float2(__hadd2(a0, a1));
                    acc[t] = fmaf(e * __low2float(y[t * ys + blk].ds), f.x + f.y, acc[t]);
                }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) red[(t * S + wave) * 64 + lane] = acc[t];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t < nr) {
                float s = 0.0f;
                for (int w = 0; w < S; ++w) s += red[(t * S + w) * 64 + lane];
                if (row < N) out[blockIdx.y * pstride + t * ostride + row] = s;
            }
    }
}

template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) k_mv_q8(const uint8_t * __restrict__ Wm, const block_q8_1 * __restrict__ y, int64_t ystride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride) {
    mv_q8_body<T, NT>(Wm, y, ystride, out, ostride, N, nsb_full, rem, W_tail, rg_bytes, pstride);
}

// MoE decode: the selected experts in one launch, blockIdx.z = the slot, its matrix ids[z] (read on the device)
template <ggml_type T>
__global__ void __launch_bounds__(512) k_mv_q8_ids(const uint8_t * __restrict__ W0, size_t mat_bytes, const int * __restrict__ ids,
        const block_q8_1 * __restrict__ y, int64_t yz, float * __restrict__ out, int64_t oz, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const int z = blockIdx.z;
    mv_q8_body<T, 1>(W0 + (size_t) ids[z] * mat_bytes, y + z * yz, 0, out + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

template <ggml_type T> struct FT;
template <> struct FT<GGML_TYPE_F32>  { static constexpr int E = 32; static __device__ __forceinline__ float get(const uint32_t * w, int i) { return __uint_as_float(w[i]); } };
template <> struct FT<GGML_TYPE_BF16> { static constexpr int E = 64; static __device__ __forceinline__ float get(const uint32_t * w, int i) { return __uint_as_float((i & 1 ? w[i / 2] >> 16 : w[i / 2] & 0xFFFFu) << 16); } };
template <> struct FT<GGML_TYPE_F16>  { static constexpr int E = 64; static __device__ __forceinline__ float get(const uint32_t * w, int i) {
    __half_raw h; h.x = (uint16_t) (i & 1 ? w[i / 2] >> 16 : w[i / 2] & 0xFFFFu); return __half2float(__half(h)); } };

template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) k_mv_f(const uint8_t * __restrict__ Wm, const float * __restrict__ x, int64_t xstride,
        float * __restrict__ out, int64_t ostride, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t pstride) {
    constexpr int W = 32, E = FT<T>::E;
    extern __shared__ float red[];
    const int S = blockDim.x / 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), lane = threadIdx.x % 64;
    const int wg = blockIdx.y * S + wave, SG = S * gridDim.y;   // split-K over blockIdx.y too (partials)
    const uint8_t * base = Wm + (size_t) blockIdx.x * rg_bytes;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int j = wg; j < nsb_full; j += SG) {
        uint32_t wv[W];
        load_sb<W>(base + (size_t) j * W * 256, lane, wv);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float * xt = x + t * xstride + (int64_t) j * E;
#pragma unroll
            for (int i = 0; i < E; ++i) acc[t] = fmaf(FT<T>::get(wv, i), xt[i], acc[t]);
        }
    }
    if (rem && wg == nsb_full % SG) {
        const int j = nsb_full;
        uint32_t wv[W];
        const uint8_t * sb = base + (size_t) j * W * 256;
#pragma unroll
        for (int w = 0; w < W; ++w) wv[w] = w < W_tail ? ((const GAS uint32_t *) (sb + w * 256))[lane] : 0u;
        for (int t = 0; t < NT; ++t) {
            const float * xt = x + t * xstride + (int64_t) j * E;
            for (int i = 0; i < rem; ++i) acc[t] = fmaf(FT<T>::get(wv, i), xt[i], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) red[(t * S + wave) * 64 + lane] = acc[t];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
        for (int t = 0; t < NT; ++t) {
            float s = 0.0f;
            for (int w = 0; w < S; ++w) s += red[(t * S + w) * 64 + lane];
            if (row < N) out[blockIdx.y * pstride + t * ostride + row] = s;
        }
    }
}

// The vecdotq baseline for every type (G9_GENERIC=1, mv_force_generic): one definition, mv.hip
extern bool g_generic;

static int waves_for(const V4Layout & L) {
    static const int64_t target = getenv("G9_WAVES") ? atoi(getenv("G9_WAVES")) : 960;   // total waves per matvec
    const int64_t want = (target + L.rgf() - 1) / L.rgf();
    int64_t S = std::min<int64_t>(8, std::max<int64_t>(1, want));
    const int tv = tune_get(TUNE_MV_S, L.type, L.Nf(), L.K);
    if (tv > 0) S = std::min(tv, 8);
    S = std::min<int64_t>(S, std::max<int64_t>(1, L.nsb()));
    return (int) S;
}
