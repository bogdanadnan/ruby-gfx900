// NemoChonk fused MoE: the fp16 MXFP4 body it reuses from the fork (G15); the QT traits, g_of and load_sb
// come from upstream mv_common.cuh. Self-contained, as mv_fast.inc is.
#pragma once
#include "mv_common.cuh"

namespace g9 {

// the float / half matvec types (mv.hip keeps them; nemochonk.hip does not include mv.hip)
template <ggml_type T> struct FT;
template <> struct FT<GGML_TYPE_F32>  { static constexpr int E = 32; static __device__ __forceinline__ float get(const uint32_t * w, int i) { return __uint_as_float(w[i]); } };
template <> struct FT<GGML_TYPE_BF16> { static constexpr int E = 64; static __device__ __forceinline__ float get(const uint32_t * w, int i) { return __uint_as_float((i & 1 ? w[i / 2] >> 16 : w[i / 2] & 0xFFFFu) << 16); } };
template <> struct FT<GGML_TYPE_F16>  { static constexpr int E = 64; static __device__ __forceinline__ float get(const uint32_t * w, int i) {
    __half_raw h; h.x = (uint16_t) (i & 1 ? w[i / 2] >> 16 : w[i / 2] & 0xFFFFu); return __half2float(__half(h)); } };

// G15: MXFP4 in fp16. gfx900 has no dot instruction at all (ggml_cuda_dp4a emulates it with four v_mul_i32_i24), and the
// nibble table lookup (get_int_from_table_16) is redone for every column of an item; v_pk_fma_f16 does two MACs an
// instruction at the same rate. The weights are expanded nibble by nibble from a 256-entry shared table of half2 (a qs
// byte's two e2m1 values); y16 holds the q8_1 int8 values as halves in the pairing the expansion produces
// (k_q8_to_f16_x4: for a superblock's 4 qs dwords i, the pairs (y_i[j], y_{i+4}[j]), j = 0..3).
static __device__ __forceinline__ float x4_e8m0(uint32_t e) { return __uint_as_float(e ? (e << 23) : 0x00400000u); }
static __device__ __forceinline__ __half2 x4_h2u(uint32_t u) { union { uint32_t u; __half2 h; } c; c.u = u; return c.h; }
static __device__ __forceinline__ uint32_t x4_u2h(__half2 h) { union { uint32_t u; __half2 h; } c; c.h = h; return c.u; }

template <ggml_type T>
static __device__ __forceinline__ float block_dot(const void * x, const block_q8_1 * y) {
    float s = 0.0f;
#pragma unroll
    for (int kqs = 0; kqs < QT<T>::qi; kqs += QT<T>::vdr) s += QT<T>::vd(x, y, kqs);
    return s;
}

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

