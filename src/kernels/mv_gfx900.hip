// Q8_0 (v4), BF16 (v4) and Q6_K lm-head matvecs of 1 to 24 columns for gfx900 (Vega 10 / MI25: no v_dot4), the weights read once.
//
// Q8_0: mv_fast.inc's kernel emulates v_dot4 a column at a time (SDWA products, 6 to 7 vector instructions and ~50 bytes of code
// for 4 weights), and 9 or more columns take several launches. Here the weight bytes are converted to fp32 once, and a column is one
// v_mac_f32 a weight (4 bytes of code) with the activation, unpacked to fp32 beforehand, in a scalar register: sums of 8
// products of two int8 values are integers below 2^24, exact in fp32. Scales and the order of the float sums are
// Fast<Q8_0>::block's and mv_fast_body's at 8 waves a row group, so the output is bit-identical to mv_q8's for every width.
// BF16: k_mv_f's fma chains, 8 waves a row group. Several matrices on the same input run in one launch (the attention layers' q,
// k, v and the QSA indexer's two projections: 5 launches, four of them of 2 to 4 row groups on a card of 64 units).
#include "mv_gfx900.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace g9 {

#define CAS __attribute__((address_space(4)))
#define GAS __attribute__((address_space(1)))
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x16 __attribute__((ext_vector_type(16)));

struct q81 { uint32_t ds; int8_t qs[32]; };   // q8_1: ds = half2 (d, d * sum q)
static_assert(sizeof(q81) == Q8_BYTES, "q8_1");

static __device__ __forceinline__ float h2f9(uint32_t h) { return (float) __builtin_bit_cast(_Float16, (uint16_t) h); }

constexpr int Q8W = 17;   // a superblock: 2 blocks of 34 bytes
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef float f32x16 __attribute__((ext_vector_type(16)));

// the activations, unpacked to fp32 for scalar loads, in the order a wave reads them: lines of 16 floats, for each block of 32
// weights one line of the columns' scales, then two lines a column
__global__ void __launch_bounds__(256) k_mv9_y(const q81 * __restrict__ y, int64_t ys, float * __restrict__ yl, int K, int nt) {
    const int n = K * nt, lpb = mv9_lpb(nt);
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        const int t = i / 32 % nt, b = i / 32 / nt, k = i % 32;
        const q81 * q = y + t * ys + b;
        float * const o = yl + (size_t) b * lpb * 16;
        o[mv9_v0(lpb) + 32 * t + k] = (float) q->qs[k];
        if (k == 0) o[t] = h2f9(q->ds & 0xFFFFu);
    }
}

// Scalar loads return in any order, so a wait for one is a wait for all that are out: take what was loaded before (the wait goes
// here), and only then issue the next load. p comes out of the asm, so the loads from it cannot move above the wait.
template <typename P, typename V> static __device__ __forceinline__ void sync_s(P & p, const V & v) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+s"(p) : "s"(v));
#endif
}

// byte B of w as a signed value, float
template <int B> static __device__ __forceinline__ float sb2f(uint32_t w) {
#ifdef __HIP_DEVICE_COMPILE__
    float r;
    if constexpr (B == 0) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0" : "=v"(r) : "v"(w));
    if constexpr (B == 1) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1" : "=v"(r) : "v"(w));
    if constexpr (B == 2) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2" : "=v"(r) : "v"(w));
    if constexpr (B == 3) asm("v_cvt_f32_i32_sdwa %0, sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3" : "=v"(r) : "v"(w));
    return r;
#else
    return 0.0f;
#endif
}
template <int B, int I = 0> static __device__ __forceinline__ void cvt32(const uint32_t * w, float (&f)[32]) {   // the 32 weights from byte B on
    if constexpr (I < 32) { f[I] = sb2f<(B + I) % 4>(w[(B + I) / 4]); cvt32<B, I + 1>(w, f); }
}

// s += d * sum_i f[i] * q[i] over 8 weights (f in vector, q in scalar registers): the sum of products is an integer below 2^24,
// exact in f32. One asm block: VOP2 only (40 bytes of code for 8 weights), and the compiler cannot mix columns (it spilled).
template <bool FIRST>
static __device__ __forceinline__ void grp8(const float * f, const f32x8 & q, float d, float & s) {
#ifdef __HIP_DEVICE_COMPILE__
    float m;
#define G9_M "v_mul_f32_e32 %0, %10, %2\n\tv_mac_f32_e32 %0, %11, %3\n\tv_mac_f32_e32 %0, %12, %4\n\tv_mac_f32_e32 %0, %13, %5\n\t" \
             "v_mac_f32_e32 %0, %14, %6\n\tv_mac_f32_e32 %0, %15, %7\n\tv_mac_f32_e32 %0, %16, %8\n\tv_mac_f32_e32 %0, %17, %9\n\t"
#define G9_I "v"(f[0]), "v"(f[1]), "v"(f[2]), "v"(f[3]), "v"(f[4]), "v"(f[5]), "v"(f[6]), "v"(f[7]), \
             "s"(q[0]), "s"(q[1]), "s"(q[2]), "s"(q[3]), "s"(q[4]), "s"(q[5]), "s"(q[6]), "s"(q[7]), "v"(d)
    if constexpr (FIRST) asm volatile(G9_M "v_mul_f32_e32 %1, %18, %0" : "=&v"(m), "=&v"(s) : G9_I);
    else                 asm volatile(G9_M "v_mul_f32_e32 %0, %18, %0\n\tv_add_f32_e32 %1, %1, %0" : "=&v"(m), "+&v"(s) : G9_I);
#undef G9_M
#undef G9_I
#endif
}
static __device__ __forceinline__ float vmul(float sy, float vw) {   // in place: volatile, so it stays with its column
    float r = 0.0f;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("v_mul_f32_e32 %0, %1, %2" : "=v"(r) : "s"(sy), "v"(vw));
#endif
    return r;
}
static __device__ __forceinline__ float vmulv(float a, float b) {
    float r = 0.0f;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("v_mul_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
#endif
    return r;
}
static __device__ __forceinline__ void vadd(float & a, float b) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("v_add_f32_e32 %0, %0, %1" : "+v"(a) : "v"(b));
#endif
}

// 16 steps of k_mv_f's fma chain: a = fma(w[i], x[i], a) in the order i = 0 .. 15
static __device__ __forceinline__ void fma16(const float * w, const f32x16 & x, float & a) {
#ifdef __HIP_DEVICE_COMPILE__
#define G9_F "v_fma_f32 %0, %1, %9, %0\n\tv_fma_f32 %0, %2, %10, %0\n\tv_fma_f32 %0, %3, %11, %0\n\tv_fma_f32 %0, %4, %12, %0\n\t" \
             "v_fma_f32 %0, %5, %13, %0\n\tv_fma_f32 %0, %6, %14, %0\n\tv_fma_f32 %0, %7, %15, %0\n\tv_fma_f32 %0, %8, %16, %0"
#define G9_O(o) "v"(w[o]), "v"(w[o + 1]), "v"(w[o + 2]), "v"(w[o + 3]), "v"(w[o + 4]), "v"(w[o + 5]), "v"(w[o + 6]), "v"(w[o + 7]), \
                "s"(x[o]), "s"(x[o + 1]), "s"(x[o + 2]), "s"(x[o + 3]), "s"(x[o + 4]), "s"(x[o + 5]), "s"(x[o + 6]), "s"(x[o + 7])
    asm volatile(G9_F : "+&v"(a) : G9_O(0));
    asm volatile(G9_F : "+&v"(a) : G9_O(8));
#undef G9_F
#undef G9_O
#endif
}

__device__ int g_mv9_step;
__global__ void k_mv9_step(int ** out) { if (blockIdx.x == 0 && threadIdx.x == 0) *out = &g_mv9_step; }
int * mv9_step(hipStream_t s) {
    DevBuf b(8); int * p = nullptr;
    k_mv9_step<<<1, 1, 0, s>>>(b.as<int *>());
    G9_CK(hipStreamSynchronize(s)); G9_CK(hipMemcpy(&p, b.p, 8, hipMemcpyDeviceToHost));
    return p;
}

struct Mv9A {
    const uint8_t * W[MV9_JOBS]; float * out[MV9_JOBS]; int64_t os[MV9_JOBS];
    int N[MV9_JOBS], t0[MV9_JOBS], rg0[MV9_JOBS + 1];   // job i: row groups rg0[i] .. rg0[i + 1] - 1 of the launch
    int nq, nsb, nsbf;                                  // the first nq jobs are Q8_0
    size_t rgb, rgbf;
    const float * yl, * x; int64_t xs;
    int * flag; DInt seq;
};

// wave `wave` of 8: the superblocks wave, wave + 8, .. (2 blocks of 32 weights)
template <int NT>
static __device__ __forceinline__ void mv9_q8_acc(const uint8_t * base, const CAS float * yl, int nsb, int wave, int lane, float (&acc)[NT]) {
    constexpr int S = 8, LPB = mv9_lpb(NT), V0 = mv9_v0(LPB) / 8;
    u32x4 a0, a1, b0, b1; uint32_t b2;
    const uint8_t * sb = base + (size_t) wave * (Q8W * 256);
#define G9_LA(p) a0 = __builtin_nontemporal_load((const GAS u32x4 *) (p) + lane); a1 = __builtin_nontemporal_load((const GAS u32x4 *) ((p) + 1024) + lane)
#define G9_LB(p) b0 = __builtin_nontemporal_load((const GAS u32x4 *) ((p) + 2048) + lane); b1 = __builtin_nontemporal_load((const GAS u32x4 *) ((p) + 3072) + lane); \
                 b2 = __builtin_nontemporal_load((const GAS uint32_t *) ((p) + 4096) + lane)
    G9_LA(sb); G9_LB(sb);
    const CAS f32x8 * q = (const CAS f32x8 *) yl + 4 * LPB * wave;
    f32x8 n0 = q[V0], n1 = q[V0 + 1], n2 = q[V0 + 2], n3 = q[V0 + 3]; float dn = *(const CAS float *) q;   // the next column's 32 activations, its scale
#pragma clang loop unroll(disable)
    for (int j = wave; j < nsb; j += S) {
        // past the last superblock the read ahead goes to the activations (in the cache already): no branch, the loop stays one
        // block and the scalar register tuples do not spill
        const uint8_t * sn = j + S < nsb ? base + (size_t) (j + S) * (Q8W * 256) : (const uint8_t *) yl;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            float f[32], dw;
            if (b == 0) {
                const uint32_t w[9] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, b0.x};
                cvt32<2>(w, f);
                dw = h2f9(w[0] & 0xFFFFu);
                G9_LA(sn);
            } else {
                const uint32_t w[9] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w, b2};
                cvt32<4>(w, f);
                dw = h2f9(w[0] >> 16);
                G9_LB(sn);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                sync_s(q, n3); sync_s(q, dn);
                const f32x8 y0 = n0, y1 = n1, y2 = n2, y3 = n3;
                const float d = vmul(dn, dw);
                // the next column's lines: this block's, the next block's, or the next superblock's (past the last one: the
                // buffer has the room)
                const int l = t + 1 < NT ? b * LPB : b == 0 ? LPB : 2 * LPB * S, u = t + 1 < NT ? t + 1 : 0;
                dn = ((const CAS float *) (q + 2 * l))[u];
                n0 = q[2 * l + V0 + 4 * u]; n1 = q[2 * l + V0 + 1 + 4 * u]; n2 = q[2 * l + V0 + 2 + 4 * u]; n3 = q[2 * l + V0 + 3 + 4 * u];
                float s;
                grp8<true>(f, y0, d, s); grp8<false>(f + 8, y1, d, s); grp8<false>(f + 16, y2, d, s); grp8<false>(f + 24, y3, d, s);
                vadd(acc[t], s);
            }
        }
        q += 4 * LPB * S;
    }
#undef G9_LA
#undef G9_LB
}

// BF16, superblocks of 64 weights (8 quads a lane)
template <int NT>
static __device__ __forceinline__ void mv9_bf_acc(const uint8_t * base, const CAS float * x, int64_t xs, int nsb, int wave, int lane, float (&acc)[NT]) {
    constexpr int S = 8;
    u32x4 w[8];
    const uint8_t * sb = base + (size_t) wave * 8192;
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = __builtin_nontemporal_load((const GAS u32x4 *) (sb + i * 1024) + lane);
    const CAS float * q = x + 64 * wave;
    f32x16 n = *(const CAS f32x16 *) q;
#pragma clang loop unroll(disable)
    for (int j = wave; j < nsb; j += S) {
        const bool more = j + S < nsb;
        const uint8_t * sn = base + (size_t) (j + S) * 8192;
#pragma unroll
        for (int c = 0; c < 4; ++c) {   // 16 weights
            float f[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) { const uint32_t v = w[2 * c + i / 4][i % 4]; f[2 * i] = __uint_as_float(v << 16); f[2 * i + 1] = __uint_as_float(v & 0xFFFF0000u); }
            if (more) { w[2 * c] = __builtin_nontemporal_load((const GAS u32x4 *) (sn + 2 * c * 1024) + lane); w[2 * c + 1] = __builtin_nontemporal_load((const GAS u32x4 *) (sn + (2 * c + 1) * 1024) + lane); }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                sync_s(q, n);
                const f32x16 y = n;
                n = *(const CAS f32x16 *) (t + 1 < NT ? q + (t + 1) * xs + 16 * c : c < 3 ? q + 16 * (c + 1) : q + (more ? 64 * S : 0));
                fma16(f, y, acc[t]);
            }
        }
        q += 64 * S;
    }
}

// A row group's 8 partial sums (superblock j goes to partial j % 8, added in the order 0 .. 7) over PARTS blocks of 8 / PARTS
// waves: the waves spread over twice the compute units. Block p adds its partials onto the sum of block p - 1, which it waits
// for (flag = seq PARTS + p); blocks of a lower p are dispatched first and never wait for a later one.
static constexpr int mv9_wpe(int nt) { return nt <= 4 ? 4 : 3; }
template <int NT, int PARTS>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(mv9_wpe(NT)))) k_mv9(Mv9A A) {
    constexpr int SW = 8 / PARTS;
    __shared__ float red[NT][SW * 64];
    const int base = PARTS > 1 ? dint_base(g_mv9_step) : 0;   // first: beside the arguments
    const int lane = threadIdx.x % 64, wv = __builtin_amdgcn_readfirstlane(threadIdx.x / 64), wave = blockIdx.y * SW + wv;
    int i = 0;
#pragma unroll
    for (int z = 1; z < MV9_JOBS; ++z) i += (int) blockIdx.x >= A.rg0[z];
    const int rg = blockIdx.x - A.rg0[i];
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (i < A.nq) {
        if (wave < A.nsb) mv9_q8_acc<NT>(A.W[i] + (size_t) rg * A.rgb, (const CAS float *) A.yl, A.nsb, wave, lane, acc);
    } else if (wave < A.nsbf) mv9_bf_acc<NT>(A.W[i] + (size_t) rg * A.rgbf, (const CAS float *) A.x, A.xs, A.nsbf, wave, lane, acc);
#pragma unroll
    for (int t = 0; t < NT; ++t) red[t][wv * 64 + lane] = acc[t];
    __syncthreads();
    if (wv == 0) {
        const int row = rg * 64 + lane, N = A.N[i], t0 = A.t0[i];
        float * const out = A.out[i];
        const int64_t os = A.os[i];
        int * const fl = A.flag + blockIdx.x * 16;
        const int sq = (int) ((PARTS > 1 ? (uint32_t) A.seq.get(base) : 0u) * PARTS + blockIdx.y);
        if (PARTS > 1 && blockIdx.y > 0)
            while (__hip_atomic_load(fl, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != sq) __builtin_amdgcn_s_sleep(1);
#pragma clang loop unroll(disable)
        for (int t = t0; t < NT; ++t) {
            float * const o = out + (t - t0) * os + row;
            float s = PARTS > 1 && blockIdx.y > 0 && row < N ? *o : 0.0f;
#pragma unroll
            for (int v = 0; v < SW; ++v) s += red[t][v * 64 + lane];
            if (row < N) *o = s;
        }
        if (PARTS > 1 && blockIdx.y + 1 < PARTS) {
            __threadfence();
            if (lane == 0) __hip_atomic_store(fl, sq + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// ---- the Q6_K lm head, 1 to 24 columns, the weights read once ------------------------------------------------------------
// mv_row.inc's Q6_K kernel (one lane a 32-weight chunk of one row) takes at most 4 columns a launch: a 16-column check read
// the head 4 times. Here one lane is one row, so the activations are scalar, and a wave takes one of the 8 chunks of every
// 256-weight block. The numbers are the ROW kernel's bit for bit: a chunk's value is
//   da fa (float) sum (q - 32) y + db fb (float) sum (q - 32) y   (16 weights each, fa = d scale)
// and the 64 chunk values are added as its wave reduction adds lanes: i ^ 32, ^ 16, ^ 8 (blocks), ^ 4, ^ 2, ^ 1 (chunks of a
// block). A wave walks its 8 blocks in bit-reversed order, which makes the first three rounds a running pairwise sum.
// Products: v_pk_mad_i16, two a instruction. |q - 32| <= 32 and |y| <= 127, so 8 products a half fit 16 bits (32512).
//
// Layout (lossless, the size of the ROW rows; lm9_pack): per 64-row group, for each chunk class c: a 16-byte plane of the
// 8 blocks' scale pairs, then per block (bit-reversed order) the 16 nibble bytes (low: the a half, high: b) and 8 bytes of
// the 2 high bits (a word a half: weight 4 k + j at byte j, bits 2 k); last a 16-byte plane of the 8 blocks' d (fp16).
constexpr int LM_K = 2048, LM_BLK = 8, LM_CB = 1024 + LM_BLK * 1536, LM_RG = 8 * LM_CB + 1024;   // bytes of a class, a row group
static_assert(LM_RG == 64 * LM_BLK * 210, "lm9: the ROW size");
static constexpr int lm_br(int i) { return (i & 1) << 2 | (i & 2) | (i & 4) >> 2; }
// the activations: lines of 16 dwords in the order a wave reads them: class c, block i, then per 8 columns one line of
// (da, db) pairs and a line a column: the a half's 16 values, the b half's, int16 pairs (4 k + 0, + 2), (4 k + 1, + 3)
constexpr size_t LM9_LINE = 64;   // bytes
static constexpr int lm_lines(int nt) { return nt + (nt + 7) / 8; }

__global__ void __launch_bounds__(256) k_lm9_y(const q81 * __restrict__ y, int64_t ys, uint32_t * __restrict__ o, int nt) {
    const int lpc = lm_lines(nt), n = 64 * nt * 16;   // a thread a dword of a column line
    for (int x = blockIdx.x * 256 + threadIdx.x; x < n; x += gridDim.x * 256) {
        const int ci = x / (nt * 16), t = x / 16 % nt, w = x % 16;
        const int c = ci >> 3, i = ci & 7, bk = lm_br(i), half = w >> 3, k = (w & 7) >> 1, od = w & 1;
        const q81 * b = y + t * ys + 8 * bk + 4 * (c >> 2) + ((c & 3) >> 1) + 2 * half;
        const int off = 16 * (c & 1) + 4 * k + od;
        uint32_t * const ln = o + (size_t) (ci * lpc + t / 8 * 9) * 16;
        ln[(1 + t % 8) * 16 + w] = ((uint32_t) (int) b->qs[off] & 0xFFFFu) | (uint32_t) (int) b->qs[off + 2] << 16;
        if ((w & 7) == 0) ln[t % 8 * 2 + half] = __float_as_uint(h2f9(b->ds & 0xFFFFu));
    }
}

// (q & 15 | 2 high bits << 4) - 32 of weights 4 k + {0, 2} (e) and {1, 3} (o); qn: the nibbles in the low half of each byte,
// hk: the high bits moved to bits 4, 5 of each byte
static __device__ __forceinline__ void lm_dec(uint32_t qn, uint32_t hk, uint32_t & e, uint32_t & o, uint32_t m0f, uint32_t m3f, uint32_t c32) {
#ifdef __HIP_DEVICE_COMPILE__
    uint32_t x;
    asm("v_bfi_b32 %0, %3, %4, %5\n\tv_and_b32_e32 %1, %6, %0\n\tv_lshrrev_b32_e32 %0, 8, %0\n\tv_and_b32_e32 %2, %6, %0\n\t"
        "v_pk_sub_i16 %1, %1, %7\n\tv_pk_sub_i16 %2, %2, %7"
        : "=&v"(x), "=&v"(e), "=&v"(o) : "s"(m0f), "v"(qn), "v"(hk), "s"(m3f), "s"(c32));
#endif
}
// (float) sum w[i] . y[i] over 8 pairs
template <int I0>
static __device__ __forceinline__ float lm_dot(const uint32_t * w, const u32x16 & y) {
    float r = 0.0f;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("v_pk_mul_lo_u16 %0, %1, %9\n\tv_pk_mad_i16 %0, %2, %10, %0\n\tv_pk_mad_i16 %0, %3, %11, %0\n\tv_pk_mad_i16 %0, %4, %12, %0\n\t"
        "v_pk_mad_i16 %0, %5, %13, %0\n\tv_pk_mad_i16 %0, %6, %14, %0\n\tv_pk_mad_i16 %0, %7, %15, %0\n\tv_pk_mad_i16 %0, %8, %16, %0\n\t"
        "v_add_u32_sdwa %0, sext(%0), sext(%0) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:WORD_1\n\tv_cvt_f32_i32_e32 %0, %0"
        : "=&v"(r) : "v"(w[0]), "v"(w[1]), "v"(w[2]), "v"(w[3]), "v"(w[4]), "v"(w[5]), "v"(w[6]), "v"(w[7]),
          "s"(y[I0]), "s"(y[I0 + 1]), "s"(y[I0 + 2]), "s"(y[I0 + 3]), "s"(y[I0 + 4]), "s"(y[I0 + 5]), "s"(y[I0 + 6]), "s"(y[I0 + 7]));
#endif
    return r;
}

#ifndef LM9_WPE
#define LM9_WPE 3
#endif
// PARTS 2: a row group over two blocks of 4 waves, block 0 the chunk classes 0, 4, 2, 6 (the sum a), block 1 the classes 1, 5, 3, 7
// (b, added onto a once block 0 has stored it: k_mv9's flags): 12 waves a compute unit instead of 8. The same sums in the same order
template <int NT, int PARTS>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(LM9_WPE))) k_lm9(const uint8_t * __restrict__ Wm, const uint32_t * __restrict__ yl,
        float * __restrict__ out, int64_t os, int * __restrict__ flag, DInt sq_) {   // sq_: the launch number, two flag values each
    constexpr int SW = 8 / PARTS;
    __shared__ float red[SW][NT][64];
    const int lane = threadIdx.x % 64, wv = __builtin_amdgcn_readfirstlane(threadIdx.x / 64),
              c = PARTS == 1 ? wv : (int) blockIdx.y + 4 * (wv & 1) + (wv & 2);
    const uint8_t * rg = Wm + (size_t) blockIdx.x * LM_RG, * cb = rg + (size_t) c * LM_CB;
    constexpr int LPC = lm_lines(NT);
    const CAS u32x16 * yp = (const CAS u32x16 *) yl + c * 8 * LPC;
    const u32x4 sc = __builtin_nontemporal_load((const GAS u32x4 *) cb + lane);
    const u32x4 dd = *((const GAS u32x4 *) (rg + 8 * LM_CB) + lane);
    u32x4 q[2]; u32x2 h[2];
#define G9_LC(x, i) q[x] = __builtin_nontemporal_load((const GAS u32x4 *) (cb + 1024 + (i) * 1536) + lane); h[x] = __builtin_nontemporal_load((const GAS u32x2 *) (cb + 2048 + (i) * 1536) + lane)
    G9_LC(0, 0); G9_LC(1, 1);
    u32x16 yn = *yp++;
#define G9_POP(v) sync_s(yp, yn); const u32x16 v = yn; yn = *yp++
    uint32_t m0f = 0x0F0F0F0Fu, m3f = 0x003F003Fu, c32 = 0x00200020u;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+s"(m0f), "+s"(m3f), "+s"(c32));
#endif
    float p[NT];
#pragma clang loop unroll(disable)
    for (int m = 0; m < 4; ++m) {   // the pairs of blocks (0, 4) (2, 6) (1, 5) (3, 7)
        float v[NT];
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            const int i = 2 * m + x;
            uint32_t w[16];
            float fa, fb;
            {
                const u32x4 qq = q[x]; const u32x2 hh = h[x];
                const uint32_t s2 = (m & 1 ? (m & 2 ? sc.w : sc.y) : (m & 2 ? sc.z : sc.x)) >> (16 * x), d2 = (m & 1 ? (m & 2 ? dd.w : dd.y) : (m & 2 ? dd.z : dd.x)) >> (16 * x);
                const float d = h2f9(d2 & 0xFFFFu);
                fa = d * (float) (int) (int8_t) s2; fb = d * (float) (int) (int8_t) (s2 >> 8);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t ha = k == 0 ? hh.x << 4 : k == 1 ? hh.x << 2 : k == 2 ? hh.x : hh.x >> 2;
                    const uint32_t hb = k == 0 ? hh.y << 4 : k == 1 ? hh.y << 2 : k == 2 ? hh.y : hh.y >> 2;
                    lm_dec(qq[k], ha, w[2 * k], w[2 * k + 1], m0f, m3f, c32);
                    lm_dec(qq[k] >> 4, hb, w[8 + 2 * k], w[9 + 2 * k], m0f, m3f, c32);
                }
            }
            if (m < 3) { G9_LC(x, i + 2); }
#pragma unroll
            for (int t0 = 0; t0 < NT; t0 += 8) {
                G9_POP(dy);
#pragma unroll
                for (int t = t0; t < NT && t < t0 + 8; ++t) {
                    G9_POP(yy);
                    const float ia = lm_dot<0>(w, yy), ib = lm_dot<8>(w + 8, yy);
                    const float pa = vmul(__uint_as_float(dy[2 * (t - t0)]), fa), pb = vmul(__uint_as_float(dy[2 * (t - t0) + 1]), fb);
                    float r = vmulv(pa, ia);
                    vadd(r, vmulv(pb, ib));
                    if (x == 0) v[t] = r; else vadd(v[t], r);
                }
            }
        }
        if (!(m & 1)) {
#pragma unroll
            for (int t = 0; t < NT; ++t) p[t] = v[t];
        } else {
#pragma unroll
            for (int t = 0; t < NT; ++t) { const float a = p[t] + v[t]; red[wv][t][lane] = m == 1 ? a : red[wv][t][lane] + a; }
        }
    }
    __syncthreads();
    if constexpr (PARTS == 2) {
        const int row = blockIdx.x * 64 + lane, p = blockIdx.y;
        const int seq = (int) ((uint32_t) sq_.get(dint_base(g_mv9_step)) * 2u);
        int * const fl = flag + blockIdx.x * 16;
        if (p) {
            if (threadIdx.x == 0) while (__hip_atomic_load(fl, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != seq) __builtin_amdgcn_s_sleep(1);
            __syncthreads();
        }
        for (int t = wv; t < NT; t += 4) {
            const float h = (red[0][t][lane] + red[1][t][lane]) + (red[2][t][lane] + red[3][t][lane]);
            float * const o = out + t * os + row;
            *o = p ? 0.0f + (*o + h) : h;
        }
        if (!p) {
            __threadfence(); __syncthreads();
            if (threadIdx.x == 0) __hip_atomic_store(fl, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else if (c < 4) {   // a wave of the first half writes every 4th column
        const int row = blockIdx.x * 64 + lane;
        for (int t = c; t < NT; t += 4) {
            const float a = (red[0][t][lane] + red[4][t][lane]) + (red[2][t][lane] + red[6][t][lane]);
            const float b = (red[1][t][lane] + red[5][t][lane]) + (red[3][t][lane] + red[7][t][lane]);
            out[t * os + row] = 0.0f + (a + b);
        }
    }
#undef G9_LC
#undef G9_POP
}

void lm9_pack(const uint8_t * src, uint8_t * dst, int64_t n_rg) {   // src: 64 n_rg ROW rows of 8 Q6_K blocks
#pragma omp parallel for schedule(static)
    for (int64_t g = 0; g < n_rg; ++g)
        for (int l = 0; l < 64; ++l) {
            const uint8_t * row = src + (size_t) (g * 64 + l) * LM_BLK * 210;
            uint8_t * rg = dst + (size_t) g * LM_RG;
            for (int i = 0; i < 8; ++i) {
                const uint8_t * b = row + lm_br(i) * 210;
                memcpy(rg + 8 * LM_CB + l * 16 + 2 * i, b + 208, 2);
                for (int c = 0; c < 8; ++c) {
                    const int n = c >> 2, sub = c & 3, sh = 2 * (sub >> 1);
                    uint8_t * cb = rg + (size_t) c * LM_CB;
                    cb[l * 16 + 2 * i] = b[192 + 8 * n + sub]; cb[l * 16 + 2 * i + 1] = b[192 + 8 * n + 4 + sub];
                    memcpy(cb + 1024 + i * 1536 + l * 16, b + 64 * n + 16 * sub, 16);
                    uint8_t hh[8] = {};
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t q = b[128 + 32 * n + 16 * (sub & 1) + j] >> sh;
                        hh[j & 3] |= (uint8_t) ((q & 3) << (2 * (j >> 2))); hh[4 + (j & 3)] |= (uint8_t) (((q >> 4) & 3) << (2 * (j >> 2)));
                    }
                    memcpy(cb + 2048 + i * 1536 + l * 8, hh, 8);
                }
            }
        }
}

bool lm9_ok(const DevMat & W) { return W.L.row && !W.L.r4 && W.L.type == GGML_TYPE_Q6_K && W.L.K == LM_K && W.L.n_mat == 1 && W.L.N % 64 == 0; }
void lm9(Mv9Buf & b, const uint8_t * W, int64_t n_rg, const void * y, int64_t ys, float * out, int64_t os, int nt, hipStream_t s) {
    if (nt > 16) {
        const int n = (nt + 1) / 2;
        lm9(b, W, n_rg, y, ys, out, os, n, s);
        lm9(b, W, n_rg, (const q81 *) y + n * ys, ys, out + n * os, os, nt - n, s);
        return;
    }
    b.alloc();
    k_lm9_y<<<std::min(64, 4 * nt), 256, 0, s>>>((const q81 *) y, ys, b.yl.as<uint32_t>(), nt);
    static const int p2 = getenv("G9_LM9_P2") ? atoi(getenv("G9_LM9_P2")) : 9;   // from this many columns 2 blocks a row group
    const DInt seq = b.next();   // mv9's flags, its sequence numbers (never equal to an earlier launch's)
    switch (nt) {
#define C(T) case T: if (T < p2 || n_rg > 16384) k_lm9<T, 1><<<(unsigned) n_rg, 512, 0, s>>>(W, b.yl.as<uint32_t>(), out, os, nullptr, seq); \
                     else k_lm9<T, 2><<<dim3((unsigned) n_rg, 2), 256, 0, s>>>(W, b.yl.as<uint32_t>(), out, os, b.fl.as<int>(), seq); return;
        C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8) C(9) C(10) C(11) C(12) C(13) C(14) C(15) C(16)
#undef C
        default: throw std::runtime_error("lm9: columns");
    }
}

void Mv9Buf::alloc() {
    if (yf.p) return;
    yf.alloc((size_t) (MV9_K / 32 + 16) * mv9_lpb(MV9_COLS) * 64);   // the stream reads up to 16 blocks past its end
    fl.alloc((size_t) 1 << 20); yl.alloc(64 * LM9_LINE * 18);
    G9_CK(hipMemset(fl.p, 0, fl.n));
}
// mv.hip adds a row's superblocks up in as many partial sums as a block has waves (its waves_for: fewer than 8 from 121 row groups
// of the whole matrix on, or by the tune table). k_mv9 has 8: any other number is another rounding order, so not here
static bool mv9_sums8(const V4Layout & L) {
    static const int64_t target = getenv("G9_WAVES") ? atoi(getenv("G9_WAVES")) : 960;
    const int tv = tune_get(TUNE_MV_S, L.type, L.Nf(), L.K);
    return tv > 0 ? tv >= 8 : (target + L.rgf() - 1) / L.rgf() >= 8;
}
static bool mv9_ok(const V4Layout & L) { return !L.row && !L.rem && L.nsb_full >= 8 && L.n_rg <= 4096 && mv9_sums8(L); }
bool mv9_ok_q8(const DevMat & W) { return W.L.type == GGML_TYPE_Q8_0 && W.L.K <= MV9_K && mv9_ok(W.L); }
bool mv9_ok_bf(const DevMat & W) { return W.L.type == GGML_TYPE_BF16 && mv9_ok(W.L); }

void mv9(Mv9Buf & b, const Mv9Job * q, int nq, const void * y, int64_t ys, const Mv9Job * f, int nf, const float * x, int64_t xs, int nt,
         hipStream_t s, int parts) {
    if (nq + nf < 1 || nq + nf > MV9_JOBS || nt < 1 || nt > MV9_COLS) throw std::runtime_error("mv9: jobs");
    b.alloc();
    Mv9A A{};
    int rg = 0, n = 0;
    auto add = [&](const Mv9Job & j) {
        A.W[n] = j.W->mat(0); A.out[n] = j.out; A.os[n] = j.os; A.N[n] = (int) j.W->L.N; A.t0[n] = j.t0; A.rg0[n++] = rg;
        rg += (int) j.W->L.n_rg;
    };
    for (int i = 0; i < nq; ++i) add(q[i]);
    for (int i = 0; i < nf; ++i) add(f[i]);
    for (int i = n; i <= MV9_JOBS; ++i) A.rg0[i] = rg;
    A.nq = nq; A.flag = b.fl.as<int>(); A.seq = b.next();
    const uint32_t pre = b.pre; b.pre = 0;   // good for one launch
    if (nq) {
        const V4Layout & L = q[0].W->L;
        const int K = (int) L.K;
        A.nsb = (int) L.nsb_full; A.rgb = L.rg_bytes; A.yl = b.yf.as<float>();
        if (!pre || pre != Mv9Buf::tag(y, K, nt) || ys != K / 32)
            k_mv9_y<<<std::min(64, (K * nt + 255) / 256), 256, 0, s>>>((const q81 *) y, ys, b.yf.as<float>(), K, nt);
    }
    if (nf) { const V4Layout & L = f[0].W->L; A.nsbf = (int) L.nsb_full; A.rgbf = L.rg_bytes; A.x = x; A.xs = xs; }
    // G9_MV9_P2: from this many columns a matrix of 32 .. 63 row groups is cut in 2 parts too (default off: no gain at 4 .. 16 on two MI25s)
    static const int p2 = getenv("G9_MV9_P2") ? atoi(getenv("G9_MV9_P2")) : 99;
    if (!parts) parts = nq && (rg >= 64 || (rg >= 32 && nt >= p2)) ? 2 : 1;   // (measured: a few row groups, or BF16 alone, are faster in whole blocks)
    const dim3 g(rg, parts);
    switch (nt) {
#define C(T) case T: if (parts == 1) k_mv9<T, 1><<<g, 512, 0, s>>>(A); else k_mv9<T, 2><<<g, 256, 0, s>>>(A); return;
        C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8) C(9) C(10) C(11) C(12) C(13) C(14) C(15) C(16) C(17) C(18) C(19) C(20) C(21) C(22) C(23) C(24)
#undef C
    }
}

} // namespace g9
