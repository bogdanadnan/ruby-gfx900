// g906-mmvq.cuh - gfx906 (MI50 / MI60 / Radeon VII) matrix-vector kernels for decode and short verify batches.
//
// llama.cpp's generic MMVQ reads the weights in 4-byte pieces spread over a block, which on gfx906 reaches ~470-540
// GB/s for the K-quants. Here a 64-lane wave takes one row and a lane one 16-byte chunk of quants (32 weights). Every
// load of an unrolled group (weights once, then each column's q8_1 activations) is issued before any math, and the
// dots are int8 v_dot4. Weights are read once for all columns (1..8), so a verify window costs little more than one
// token. Types: Q4_K, Q5_K, IQ4_XS; no ids; optional fused gate + SWIGLU (one column).
// GGML_G906_MMVQ=0 turns them off; GGML_G906_MMVQ_CHECK=1 also runs the stock kernel and prints the max difference.
#pragma once

#include "common.cuh"

#include <vector>

#if defined(GGML_USE_HIP)

#if defined(__gfx906__) || !defined(__HIP_DEVICE_COMPILE__)
#define G906_DEVICE 1
#else
#define G906_DEVICE 0
#endif

namespace g906 {

typedef unsigned int u4v __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ int dot4(int a, int b, int c) {
#if defined(__gfx906__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return c + (int) (int8_t) a * (int8_t) b + (int) (int8_t) (a >> 8) * (int8_t) (b >> 8) +
           (int) (int8_t) (a >> 16) * (int8_t) (b >> 16) + (int) (int8_t) (a >> 24) * (int8_t) (b >> 24);
#endif
}
// a 16-byte load at a 4-byte aligned address (gfx9's unaligned mode)
static __device__ __forceinline__ u4v ld16(const void * p) { return *(const u4v *) p; }
static __device__ __forceinline__ float h2f_lo(uint32_t w) {
    const unsigned short b = (unsigned short) (w & 0xffffu);
    half h;
    __builtin_memcpy(&h, &b, 2);
    return __half2float(h);
}
static __device__ __forceinline__ float h2f_hi(uint32_t w) { return h2f_lo(w >> 16); }

// K-quant activations for a chunk: 16 values of q8_1 block 2p (offset l0) and of block 2p+1, and their scales
struct YK { u4v a, b; float da, db; };
static __device__ __forceinline__ void load_yk(const block_q8_1 * y, int c, YK & Y) {
    const int p = c >> 1, l0 = (c & 1) * 16;
    const block_q8_1 * ya = y + 2 * p;
    Y.a = ld16(ya->qs + l0);
    Y.b = ld16(ya[1].qs + l0);
    Y.da = __low2float(ya->ds);
    Y.db = __low2float(ya[1].ds);
}
// get_scale_min_k4 for sub-blocks 2p and 2p+1 (scale bytes = dwords 1..3 of the header)
struct SK { float d, dmin; int sa, ma, sb, mb; };
static __device__ __forceinline__ void prep_k(const u4v h, int c, SK & S) {
    auto byte = [&](int k) { const uint32_t w = k < 4 ? h[1] : k < 8 ? h[2] : h[3]; return (int) ((w >> (8 * (k & 3))) & 255u); };
    auto smin = [&](int j, int & s, int & m) {
        if (j < 4) { s = byte(j) & 63; m = byte(j + 4) & 63; }
        else { s = (byte(j + 4) & 15) | ((byte(j - 4) >> 6) << 4); m = (byte(j + 4) >> 4) | ((byte(j) >> 6) << 4); }
    };
    const int p = c >> 1;
    smin(2 * p, S.sa, S.ma);
    smin(2 * p + 1, S.sb, S.mb);
    S.d = h2f_lo(h[0]);
    S.dmin = h2f_hi(h[0]);
}
static __device__ __forceinline__ float fin_k(const SK & S, const YK & Y, int ia, int ib) {
    int xa = 0, xb = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) { xa = dot4(0x01010101, (int) Y.a[k], xa); xb = dot4(0x01010101, (int) Y.b[k], xb); }
    return Y.da * (S.d * (float) (S.sa * ia) - S.dmin * (float) (S.ma * xa)) +
           Y.db * (S.d * (float) (S.sb * ib) - S.dmin * (float) (S.mb * xb));
}

template <ggml_type type> struct kq;

// Q4_K: 144-byte super-block (dm, scales[12], qs[128]); chunk c (0..7) = qs bytes 16c..16c+15: pair p = c/2, l0 =
// (c%2)*16; the low nibbles are sub-block 2p's values l0.., the high nibbles sub-block 2p+1's.
template <> struct kq<GGML_TYPE_Q4_K> {
    static constexpr int BS = 144;
    typedef YK Y;
    typedef SK S;
    struct W { u4v h, q; };
    static __device__ __forceinline__ void load_w(const uint8_t * blk, int c, W & w) { w.h = ld16(blk); w.q = ld16(blk + 16 + 16 * c); }
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) { load_yk(y, c, v); }
    static __device__ __forceinline__ void prep(const W & w, int c, S & s) { prep_k(w.h, c, s); }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int) {
        int ia = 0, ib = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q = (int) w.q[k];
            ia = dot4(q & 0x0F0F0F0F, (int) v.a[k], ia);
            ib = dot4((q >> 4) & 0x0F0F0F0F, (int) v.b[k], ib);
        }
        return fin_k(s, v, ia, ib);
    }
};

// Q5_K: 176-byte super-block (dm, scales[12], qh[32], qs[128]); as Q4_K plus a 5th bit from qh[l0 + i] bits 2p / 2p+1.
template <> struct kq<GGML_TYPE_Q5_K> {
    static constexpr int BS = 176;
    typedef YK Y;
    typedef SK S;
    struct W { u4v h, qh, q; };
    static __device__ __forceinline__ void load_w(const uint8_t * blk, int c, W & w) {
        w.h = ld16(blk); w.qh = ld16(blk + 16 + (c & 1) * 16); w.q = ld16(blk + 48 + 16 * c);
    }
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) { load_yk(y, c, v); }
    static __device__ __forceinline__ void prep(const W & w, int c, S & s) { prep_k(w.h, c, s); }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int c) {
        const int ja = 2 * (c >> 1), jb = ja + 1;
        int ia = 0, ib = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q = (int) w.q[k], h = (int) w.qh[k];
            ia = dot4((q & 0x0F0F0F0F) | (((h >> ja) & 0x01010101) << 4), (int) v.a[k], ia);
            ib = dot4(((q >> 4) & 0x0F0F0F0F) | (((h >> jb) & 0x01010101) << 4), (int) v.b[k], ib);
        }
        return fin_k(s, v, ia, ib);
    }
};

// IQ4_XS: 136-byte super-block (d, scales_h, scales_l[4], qs[128]); chunk c = sub-block c: 16 bytes at 8 + 16c, low
// nibbles = values 0..15, high = 16..31, through the 16-entry non-linear table.
template <> struct kq<GGML_TYPE_IQ4_XS> {
    static constexpr int BS = 136;
    struct Y { u4v a, b; float d; };
    struct S { float dl; };
    struct W { uint2 h; u4v q; };
    static __device__ __forceinline__ void load_w(const uint8_t * blk, int c, W & w) { w.h = *(const uint2 *) blk; w.q = ld16(blk + 8 + 16 * c); }
    static __device__ __forceinline__ void load_y(const block_q8_1 * y, int c, Y & v) {
        const block_q8_1 * yc = y + c;
        v.a = ld16(yc->qs); v.b = ld16(yc->qs + 16); v.d = __low2float(yc->ds);
    }
    static __device__ __forceinline__ void prep(const W & w, int c, S & s) {
        const int sh = (int) (w.h.x >> 16);
        const int sl = (int) ((w.h.y >> (8 * (c >> 1))) & 255u);
        const int ls = ((sl >> (4 * (c & 1))) & 15) | (((sh >> (2 * c)) & 3) << 4);
        s.dl = h2f_lo(w.h.x) * (float) (ls - 32);
    }
    static __device__ __forceinline__ int lut(int idx) {
        // kvalues_iq4nl {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113} as 4 little-endian dwords
        const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
        const uint32_t sel = (uint32_t) idx & 0x07070707u;
#if defined(__gfx906__)
        const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
#else
        uint32_t lo = 0, hi = 0;
        for (int b = 0; b < 4; ++b) {
            const int s = (sel >> (8 * b)) & 7;
            lo |= ((s < 4 ? t0 >> (8 * s) : t1 >> (8 * (s - 4))) & 255u) << (8 * b);
            hi |= ((s < 4 ? t2 >> (8 * s) : t3 >> (8 * (s - 4))) & 255u) << (8 * b);
        }
#endif
        const uint32_t m = (((uint32_t) idx >> 3) & 0x01010101u) * 0xFFu;
        return (int) ((hi & m) | (lo & ~m));
    }
    static __device__ __forceinline__ float dot(const W & w, const S & s, const Y & v, int) {
        int r = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q = (int) w.q[k];
            r = dot4(lut(q & 0x0F0F0F0F), (int) v.a[k], r);
            r = dot4(lut((q >> 4) & 0x0F0F0F0F), (int) v.b[k], r);
        }
        return v.d * s.dl * (float) r;
    }
};

// Lanes own fixed K chunks (activations kept in registers across R rows); a super-block's
// header comes as one dword a lane and is shared inside the 8-lane group by shuffles (a 16-byte header load per lane
// cost as much L1 throughput as the quants themselves).
template <ggml_type type> struct kq2;
template <> struct kq2<GGML_TYPE_Q4_K> {
    typedef kq<GGML_TYPE_Q4_K> Q;
    struct Wr { uint32_t hd; u4v q; };   // this lane's header dword (c & 3) + its quants
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        w.hd = *(const uint32_t *) (blk + 4 * (c & 3)); w.q = ld16(blk + 16 + 16 * c);
    }
    static __device__ __forceinline__ void full(const Wr & r, int base, int, Q::W & w) {
        w.h[0] = __shfl(r.hd, base + 0, 64); w.h[1] = __shfl(r.hd, base + 1, 64);
        w.h[2] = __shfl(r.hd, base + 2, 64); w.h[3] = __shfl(r.hd, base + 3, 64);
        w.q = r.q;
    }
};
template <> struct kq2<GGML_TYPE_Q5_K> {
    typedef kq<GGML_TYPE_Q5_K> Q;
    struct Wr { uint32_t hd, qhd; u4v q; };   // header dword (c & 3), qh dword c (of 8)
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        w.hd = *(const uint32_t *) (blk + 4 * (c & 3)); w.qhd = *(const uint32_t *) (blk + 16 + 4 * c);
        w.q = ld16(blk + 48 + 16 * c);
    }
    static __device__ __forceinline__ void full(const Wr & r, int base, int c, Q::W & w) {
        w.h[0] = __shfl(r.hd, base + 0, 64); w.h[1] = __shfl(r.hd, base + 1, 64);
        w.h[2] = __shfl(r.hd, base + 2, 64); w.h[3] = __shfl(r.hd, base + 3, 64);
        const int o = (c & 1) * 4;   // this chunk's qh half: dwords o..o+3 of the 8
        w.qh[0] = __shfl(r.qhd, base + o + 0, 64); w.qh[1] = __shfl(r.qhd, base + o + 1, 64);
        w.qh[2] = __shfl(r.qhd, base + o + 2, 64); w.qh[3] = __shfl(r.qhd, base + o + 3, 64);
        w.q = r.q;
    }
};
template <> struct kq2<GGML_TYPE_IQ4_XS> {
    typedef kq<GGML_TYPE_IQ4_XS> Q;
    struct Wr { uint32_t hd; u4v q; };
    static __device__ __forceinline__ void load(const uint8_t * blk, int c, Wr & w) {
        w.hd = *(const uint32_t *) (blk + 4 * (c & 1)); w.q = ld16(blk + 8 + 16 * c);
    }
    static __device__ __forceinline__ void full(const Wr & r, int base, int, Q::W & w) {
        w.h.x = __shfl(r.hd, base + 0, 64); w.h.y = __shfl(r.hd, base + 1, 64); w.q = r.q;
    }
};

// A block of TPB (<= 256, a multiple of 8) threads takes R rows; thread t owns chunks t, t + TPB, ... (CPT of them,
// clamped and masked past the row's end), loads their activations for all NC columns once, then every row's weights
// for them (all R rows issued before any math), and the block sums each (row, column) partial. The weights are read
// once for all columns. GATE / BIAS (llama.cpp's fused gate + SWIGLU, the fused residual add) with NC == 1 only.
template <ggml_type type, int NC, bool GATE, bool BIAS, int R, int CPT>
__global__ void __launch_bounds__(256) mmvq1_kernel(const void * vx, const void * vgate, const float * bias, const block_q8_1 * y,
                                                    float * dst, int nch, int nrows, int stride_row_bytes, int stride_col_y,
                                                    int stride_col_dst) {
#if G906_DEVICE
    using Q = kq<type>;
    using Q2 = kq2<type>;
    const int t = threadIdx.x, lane = t & 63, base = lane & ~7;
    const int TPB = blockDim.x;
    const int row0 = blockIdx.x * R;
    typename Q::Y Y[CPT][NC];
    int cc[CPT], sbk[CPT];
    bool live[CPT];
#pragma unroll
    for (int k = 0; k < CPT; ++k) {
        const int i = t + TPB * k;
        live[k] = i < nch;
        const int ic = live[k] ? i : nch - 1;
        cc[k] = ic & 7;
        sbk[k] = ic >> 3;
#pragma unroll
        for (int j = 0; j < NC; ++j) Q::load_y(y + (size_t) j * stride_col_y + sbk[k] * 8, cc[k], Y[k][j]);
    }
    typename Q2::Wr W[R][CPT], WG[GATE ? R : 1][GATE ? CPT : 1];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, nrows - 1);
        const uint8_t * wx = (const uint8_t *) vx + (size_t) row * stride_row_bytes;
#pragma unroll
        for (int k = 0; k < CPT; ++k) Q2::load(wx + (size_t) sbk[k] * Q::BS, cc[k], W[r][k]);
        if constexpr (GATE) {
            const uint8_t * wg = (const uint8_t *) vgate + (size_t) row * stride_row_bytes;
#pragma unroll
            for (int k = 0; k < CPT; ++k) Q2::load(wg + (size_t) sbk[k] * Q::BS, cc[k], WG[r][k]);
        }
    }
    float acc[R][NC], accg[GATE ? R : 1];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;
        if constexpr (GATE) accg[r] = 0.0f;
#pragma unroll
        for (int k = 0; k < CPT; ++k) {
            typename Q::W w;
            typename Q::S sc;
            Q2::full(W[r][k], base, cc[k], w);
            Q::prep(w, cc[k], sc);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float v = Q::dot(w, sc, Y[k][j], cc[k]);
                acc[r][j] += live[k] ? v : 0.0f;
            }
            if constexpr (GATE) {
                Q2::full(WG[r][k], base, cc[k], w);
                Q::prep(w, cc[k], sc);
                const float vg = Q::dot(w, sc, Y[k][0], cc[k]);
                accg[r] += live[k] ? vg : 0.0f;
            }
        }
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1)
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < NC; ++j) acc[r][j] += __shfl_xor(acc[r][j], o, 64);
            if constexpr (GATE) accg[r] += __shfl_xor(accg[r], o, 64);
        }
    constexpr int NV = NC + (GATE ? 1 : 0);
    __shared__ float part[4][R][NV];
    const int wv = t >> 6, nw = (TPB + 63) >> 6;
    if (lane == 0)
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < NC; ++j) part[wv][r][j] = acc[r][j];
            if constexpr (GATE) part[wv][r][NC] = accg[r];
        }
    __syncthreads();
    if (t < R * NC) {
        const int r = t / NC, j = t - r * NC;
        if (row0 + r < nrows) {
            float a = 0.0f, g = 0.0f;
            for (int w = 0; w < nw; ++w) {
                a += part[w][r][j];
                if constexpr (GATE) g += part[w][r][NC];
            }
            if constexpr (BIAS) a += bias[row0 + r];
            if constexpr (GATE) a *= g / (1.0f + __expf(-g));
            dst[(size_t) j * stride_col_dst + row0 + r] = a;
        }
    }
#endif
}

template <ggml_type type, int NC, bool GATE, bool BIAS, int R>
static bool launch1(const void * vx, const void * vgate, const float * bias, const void * vy, float * dst, int ncols_x,
                    int nrows_x, int stride_row_x, int stride_col_y, int stride_col_dst, cudaStream_t stream) {
    const int nch = ncols_x / 256 * 8;
    const int cpt = (nch + 255) / 256;
    if (cpt * NC > 8) return false;   // the activations a thread holds: registers
    const int tpb = ((nch + cpt - 1) / cpt + 7) / 8 * 8;
    const dim3 grid((nrows_x + R - 1) / R), block(tpb);
    const int srb = stride_row_x * kq<type>::BS;
#define G906_L1(C) mmvq1_kernel<type, NC, GATE, BIAS, R, C><<<grid, block, 0, stream>>>(vx, vgate, bias, (const block_q8_1 *) vy, dst, \
                                                                                     nch, nrows_x, srb, stride_col_y, stride_col_dst)
    switch (cpt) {
        case 1: G906_L1(1); break;
        case 2: if constexpr (NC <= 4) { G906_L1(2); } break;
        case 3: if constexpr (NC <= 2) { G906_L1(3); } break;
        default: if constexpr (NC <= 2) { G906_L1(4); } break;
    }
#undef G906_L1
    return true;
}

// the host side: true when it ran (the caller's stock launch is skipped)
template <ggml_type type>
static bool try_mmvq(const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion,
                     float * dst, int ncols_x, int nrows_x, int ncols_dst, int stride_row_x, int stride_col_y,
                     int stride_col_dst, int nchannels_dst, int nsamples_dst, cudaStream_t stream) {
    if constexpr (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K && type != GGML_TYPE_IQ4_XS) {
        return false;
    } else {
        static const bool on = [] { const char * e = getenv("GGML_G906_MMVQ"); return e == nullptr || atoi(e) != 0; }();
        static const int max_cols = [] { const char * e = getenv("GGML_G906_MMVQ_COLS"); return e ? atoi(e) : 4; }();
        if (!on || ncols_dst < 1 || ncols_dst > max_cols || ids != nullptr || nchannels_dst != 1 || nsamples_dst != 1 ||
            ncols_x % 256 != 0 || ncols_x > 32768) {
            return false;
        }
        const bool gate = fusion.gate != nullptr, bias = fusion.x_bias != nullptr;
        if (fusion.gate_bias || fusion.x_scale || fusion.gate_scale || fusion.shared_up ||
            ((gate || bias) && ncols_dst != 1) || (gate && fusion.glu_op != GGML_GLU_OP_SWIGLU)) {
            return false;
        }
        const int dev = ggml_cuda_get_device();
        // G906_DEVICE only compiles the device implementation for gfx906.
        if (ggml_cuda_info().devices[dev].cc != GGML_CUDA_CC_VEGA20) {
            return false;
        }
        const float * b = (const float *) fusion.x_bias;
        bool ran = false;
#define G906_A vx, fusion.gate, b, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stream
        switch (ncols_dst) {
            case 1:
                if (gate) ran = bias ? launch1<type, 1, true, true, 2>(G906_A) : launch1<type, 1, true, false, 2>(G906_A);
                else      ran = bias ? launch1<type, 1, false, true, 2>(G906_A) : launch1<type, 1, false, false, 2>(G906_A);
                break;
            case 2: ran = launch1<type, 2, false, false, 2>(G906_A); break;
            case 3: ran = launch1<type, 3, false, false, 2>(G906_A); break;
            case 4: ran = launch1<type, 4, false, false, 2>(G906_A); break;
            default: break;   // 5+ columns: the stock kernel is faster (measured pp6 66 vs 45 tok/s)
        }
#undef G906_A
        if (ran) CUDA_CHECK(cudaGetLastError());
        return ran;
    }
}

static float * check_buf(int n) {
    static float * b = nullptr;
    static int cap = 0;
    if (n > cap) { if (b) CUDA_CHECK(cudaFree(b)); CUDA_CHECK(cudaMalloc((void **) &b, (size_t) n * 4)); cap = n; }
    return b;
}
static void check_cmp(const float * ref, const float * got, int nrows, int ncols_dst, int stride_col_dst, int type,
                      int ncols_x, cudaStream_t s) {
    static int printed = 0;
    const int n = (ncols_dst - 1) * stride_col_dst + nrows;
    std::vector<float> a(n), b(n);
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaMemcpy(a.data(), ref, (size_t) n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), got, (size_t) n * 4, cudaMemcpyDeviceToHost));
    double md = 0, mx = 0;
    for (int j = 0; j < ncols_dst; ++j)
        for (int i = 0; i < nrows; ++i) {
            const size_t k = (size_t) j * stride_col_dst + i;
            md = fmax(md, fabs((double) a[k] - b[k]));
            mx = fmax(mx, fabs((double) a[k]));
        }
    const bool bad = md > 1e-2 * (mx + 1e-6);
    if (printed < 100 || bad) {
        ++printed;
        fprintf(stderr, "g906 mmvq check: type %d rows %d K %d cols %d max|diff| %.4g max|ref| %.4g%s\n", type, nrows, ncols_x,
                ncols_dst, md, mx, bad ? "  <-- BAD" : "");
    }
}
static bool check_on() {
    static const bool on = [] { const char * e = getenv("GGML_G906_MMVQ_CHECK"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

} // namespace g906

#endif // GGML_USE_HIP
