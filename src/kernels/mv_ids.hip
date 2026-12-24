// The MoE decode matvecs (ids, ids2, pair, quad) and the items matvecs. Split out of mv.hip so the
// kernels compile in parallel TUs.
#include "mv_prelude.inc"
#include "mv_fast.inc"

int mv_q8_nt_mask(ggml_type t);   // mv_fast.hip

template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast_ids(const uint8_t * __restrict__ W0, size_t mat_bytes,
        const int * __restrict__ ids, const block_q8_1 * __restrict__ y, int64_t yz, float * __restrict__ out, int64_t oz, int N, int nsb_full, int rem,
        int W_tail, size_t rg_bytes) {
    const int z = blockIdx.z;
    mv_fast_body<T, 1, 0>(W0 + (size_t) ids[z] * mat_bytes, y + z * yz, 0, out + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

// two expert matrices of one type and layout (MoE gate and up) in one launch: blockIdx.z < nz the first, else the second
template <ggml_type T>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast_ids2(const uint8_t * __restrict__ Wa,
        const uint8_t * __restrict__ Wb, size_t mat_bytes, const int * __restrict__ ids, int nz, const block_q8_1 * __restrict__ y, int64_t yz,
        float * __restrict__ oa, float * __restrict__ ob, int64_t oz, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const bool b = (int) blockIdx.z >= nz;
    const int z = b ? blockIdx.z - nz : blockIdx.z;
    mv_fast_body<T, 1, 0>((b ? Wb : Wa) + (size_t) ids[z] * mat_bytes, y + z * yz, 0, (b ? ob : oa) + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}
template <ggml_type T>
__global__ void __launch_bounds__(512) k_mv_q8_ids2(const uint8_t * __restrict__ Wa, const uint8_t * __restrict__ Wb, size_t mat_bytes,
        const int * __restrict__ ids, int nz, const block_q8_1 * __restrict__ y, int64_t yz, float * __restrict__ oa, float * __restrict__ ob,
        int64_t oz, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const bool b = (int) blockIdx.z >= nz;
    const int z = b ? blockIdx.z - nz : blockIdx.z;
    mv_q8_body<T, 1>((b ? Wb : Wa) + (size_t) ids[z] * mat_bytes, y + z * yz, 0, (b ? ob : oa) + z * oz, 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast_pair(const uint8_t * __restrict__ W0,
        const uint8_t * __restrict__ W1, const block_q8_1 * __restrict__ y0, const block_q8_1 * __restrict__ y1, float * __restrict__ o0,
        float * __restrict__ o1, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes, int64_t ys, int64_t os) {
    const bool b = blockIdx.z != 0;
    mv_fast_body<T, NT, 0>(b ? W1 : W0, b ? y1 : y0, NT > 1 ? ys : 0, b ? o1 : o0, NT > 1 ? os : 0, N, nsb_full, rem, W_tail, rg_bytes, 0);
}

struct QuadArgs { const uint8_t * W[4]; const block_q8_1 * y[4]; float * o[4]; int N[4]; int nrg[4]; F32Jobs f; int64_t ys[4], os[4]; };
// z >= 4: the fp32 jobs, RB = blockDim / 256 rows a block; each row's 256 threads sum as k_mv_f32_multi (thread t:
// k = t, t + 256, .. in 9-stride batches, one FMA chain; then the wave sums, then the 4 waves in order)
__device__ __forceinline__ void quad_f32(const F32Jobs & f, int z) {
    __shared__ float sh[8];
    const int RB = blockDim.x >> 8, h = threadIdx.x >> 8, t = threadIdx.x & 255, nr = f.n0[f.nj], nc = f.nt > 1 ? f.nt : 1;
    const int r0 = ((z - 4) * (int) gridDim.x + (int) blockIdx.x) * RB;
    if (r0 >= nr * nc) return;   // the whole block
    const int ra = r0 + h, col = ra / nr, rg = ra - col * nr;   // nt columns: rows nr apart a column
    const bool ok = ra < nr * nc;
    int i = 0;
    float s = 0.0f;
    if (ok) {
        while (i + 1 < f.nj && rg >= f.n0[i + 1]) ++i;
        const float * __restrict__ w = f.W[i] + (int64_t) (rg - f.n0[i]) * f.K, * __restrict__ x = f.x[i] + (int64_t) col * f.K;
        const int n = f.K;
        for (int k0 = t; k0 < n; k0 += 9 * 256) {
            float va[9], vb[9];
#pragma unroll
            for (int u = 0; u < 9; ++u) { const int k = k0 + u * 256; va[u] = k < n ? w[k] : 0.0f; vb[u] = k < n ? x[k] : 0.0f; }
#pragma unroll
            for (int u = 0; u < 9; ++u) if (k0 + u * 256 < n) s = fmaf(va[u], vb[u], s);   // mv.hip is built without contraction: the FMA of inkling.hip's strided_dot by hand
        }
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    if ((threadIdx.x & 63) == 0) sh[threadIdx.x >> 6] = s;
    __syncthreads();
    if (t == 0 && ok) {
        float a = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) a += sh[4 * h + j];
        f.y[i][(int64_t) col * (f.n0[i + 1] - f.n0[i]) + rg - f.n0[i]] = a;
    }
}
template <ggml_type T, int NT = 1>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FAST_WPE))) k_mv_fast_quad(QuadArgs a, int nsb_full, int rem,
        int W_tail, size_t rg_bytes) {
    const int z = blockIdx.z;
    if (z >= 4) { quad_f32(a.f, z); return; }
    if ((int) blockIdx.x >= a.nrg[z]) return;   // the whole block: past this matrix's row groups
    mv_fast_body<T, NT, 0>(a.W[z], a.y[z], NT > 1 ? a.ys[z] : 0, a.o[z], NT > 1 ? a.os[z] : 0, a.N[z], nsb_full, rem, W_tail, rg_bytes, 0);
}

template <ggml_type T>
static bool launch_quad(const DevMat * const W[4], const void * const y[4], float * const o[4], hipStream_t s, const F32Jobs * f, int nt,
                        const int64_t * os) {
    if constexpr (Fast<T>::ok) {
        if (nt < 1 || nt > 8) return false;
        QuadArgs a{};
        int mx = 0;
        const int S = waves_for(W[0]->L);
        if (f && (64 * S) % 256 != 0) return false;
        for (int i = 0; i < 4; ++i) {
            if (waves_for(W[i]->L) != S) return false;
            a.W[i] = W[i]->mat(0); a.y[i] = (const block_q8_1 *) y[i]; a.o[i] = o[i]; a.N[i] = (int) W[i]->L.N; a.nrg[i] = (int) W[i]->L.n_rg;
            a.ys[i] = W[i]->L.K / 32;
            a.os[i] = os ? os[i] : a.N[i];
            mx = std::max(mx, a.nrg[i]);
        }
        const V4Layout & L = W[0]->L;
        int zf = 0;
        if (f) {   // the fp32 rows in extra z slices of mx blocks, RB rows a block
            a.f = *f;
            a.f.nt = nt;
            const int RB = 64 * S / 256, nfb = (f->n0[f->nj] * nt + RB - 1) / RB;
            zf = (nfb + mx - 1) / mx;
        }
        const dim3 g((unsigned) mx, 1, 4 + zf);
        const size_t sm = (size_t) nt * S * 64 * sizeof(float);
        const int nsb = (int) L.nsb_full;
        switch (nt) {
            case 1: k_mv_fast_quad<T, 1><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 2: k_mv_fast_quad<T, 2><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 3: k_mv_fast_quad<T, 3><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 4: k_mv_fast_quad<T, 4><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 5: k_mv_fast_quad<T, 5><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 6: k_mv_fast_quad<T, 6><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            case 7: k_mv_fast_quad<T, 7><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
            default: k_mv_fast_quad<T, 8><<<g, 64 * S, sm, s>>>(a, nsb, L.rem, L.W_tail, L.rg_bytes); break;
        }
        return true;
    }
    return false;
}

template <ggml_type T>
static bool launch_pair(const DevMat & A, const void * ya, float * oa, const DevMat & B, const void * yb, float * ob, hipStream_t s, int nt,
                        int64_t ys, int64_t os) {
    if constexpr (Fast<T>::ok) {
        if (nt < 1 || nt > 8) return false;
        const V4Layout & L = A.L;
        const int S = waves_for(L);
        const dim3 g((unsigned) L.n_rg, 1, 2);
        const size_t sm = (size_t) nt * S * 64 * sizeof(float);
        switch (nt) {
            case 1: k_mv_fast_pair<T, 1><<<g, 64 * S, sm, s>>>(A.mat(0), B.mat(0), (const block_q8_1 *) ya, (const block_q8_1 *) yb, oa, ob, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ys, os); break;
            case 2: k_mv_fast_pair<T, 2><<<g, 64 * S, sm, s>>>(A.mat(0), B.mat(0), (const block_q8_1 *) ya, (const block_q8_1 *) yb, oa, ob, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ys, os); break;
            case 3: k_mv_fast_pair<T, 3><<<g, 64 * S, sm, s>>>(A.mat(0), B.mat(0), (const block_q8_1 *) ya, (const block_q8_1 *) yb, oa, ob, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ys, os); break;
            case 4: k_mv_fast_pair<T, 4><<<g, 64 * S, sm, s>>>(A.mat(0), B.mat(0), (const block_q8_1 *) ya, (const block_q8_1 *) yb, oa, ob, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ys, os); break;
            case 5: k_mv_fast_pair<T, 5><<<g, 64 * S, sm, s>>>(A.mat(0), B.mat(0), (const block_q8_1 *) ya, (const block_q8_1 *) yb, oa, ob, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ys, os); break;
            case 6: k_mv_fast_pair<T, 6><<<g, 64 * S, sm, s>>>(A.mat(0), B.mat(0), (const block_q8_1 *) ya, (const block_q8_1 *) yb, oa, ob, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ys, os); break;
            case 7: k_mv_fast_pair<T, 7><<<g, 64 * S, sm, s>>>(A.mat(0), B.mat(0), (const block_q8_1 *) ya, (const block_q8_1 *) yb, oa, ob, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ys, os); break;
            default: k_mv_fast_pair<T, 8><<<g, 64 * S, sm, s>>>(A.mat(0), B.mat(0), (const block_q8_1 *) ya, (const block_q8_1 *) yb, oa, ob, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ys, os); break;
        }
        return true;
    }
    return false;
}

bool mv_q8_pair(const DevMat & A, const void * ya, float * oa, const DevMat & B, const void * yb, float * ob, hipStream_t s, int nt, int64_t ys,
                int64_t os) {
    static const bool off = getenv("G9_PAIR") && atoi(getenv("G9_PAIR")) == 0;
    if (off || g_generic || !A.quant() || !B.quant() || A.L.row || B.L.row) return false;
    const V4Layout & a = A.L, & b = B.L;
    if (a.type != b.type || a.K != b.K || a.N != b.N || a.n_rg != b.n_rg || a.nsb_full != b.nsb_full || a.rem != b.rem ||
        a.W_tail != b.W_tail || a.rg_bytes != b.rg_bytes) return false;
    switch (a.type) {
#define C(T) case T: return launch_pair<T>(A, ya, oa, B, yb, ob, s, nt, ys, os);
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return false;
    }
}

bool mv_q8_quad(const DevMat * const W[4], const void * const y[4], float * const o[4], hipStream_t s, const F32Jobs * f, int nt,
                const int64_t * os) {
    static const bool off = getenv("G9_PAIR") && atoi(getenv("G9_PAIR")) == 0;
    if (off || g_generic) return false;
    const V4Layout & a = W[0]->L;
    for (int i = 0; i < 4; ++i) {
        if (!W[i]->quant() || W[i]->L.row) return false;
        const V4Layout & b = W[i]->L;
        if (a.type != b.type || a.K != b.K || a.nsb_full != b.nsb_full || a.rem != b.rem || a.W_tail != b.W_tail || a.rg_bytes != b.rg_bytes)
            return false;
    }
    switch (a.type) {
#define C(T) case T: return launch_quad<T>(W, y, o, s, f, nt, os);
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return false;
    }
}

// MoE prefill: items (expert, first row) of NT rows each, blockIdx.z = the item
template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FASTN_WPE))) k_mv_fastn_items(const uint8_t * __restrict__ W0,
        size_t mat_bytes, const int2 * __restrict__ items, const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t os, int N,
        int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const int2 it = items[blockIdx.z];
    if ((it.x >> 16) <= 0) return;   // a (0, 0) filler item (G5: the word carries the rows; this path computes all NT)
    mv_fast_body<T, NT, 0>(W0 + (size_t) (it.x & 0xFFFF) * mat_bytes, y + (int64_t) it.y * ys, ys, out + (int64_t) it.y * os, os, N, nsb_full, rem,
                           W_tail, rg_bytes, 0);
}

// items: (expert | rows << 16, first row) (G5): the item computes only its rows; a (0, 0) filler item returns
template <ggml_type T, int NT>
__global__ void __launch_bounds__(512) k_mv_q8_items(const uint8_t * __restrict__ W0, size_t mat_bytes, const int2 * __restrict__ items,
        const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t os, int N, int nsb_full, int rem, int W_tail, size_t rg_bytes) {
    const int2 it = items[blockIdx.z];
    const int nr = it.x >> 16;
    if (nr <= 0) return;
    mv_q8_body<T, NT>(W0 + (size_t) (it.x & 0xFFFF) * mat_bytes, y + (int64_t) it.y * ys, ys, out + (int64_t) it.y * os, os, N, nsb_full, rem,
                      W_tail, rg_bytes, 0, nr);
}

// G15: the q8_1 blocks' int8 values as halves, a block (32 halves = 64 bytes) laid out for mv_q8_body_x4f16:
// 4 groups of 4 half2: for a qs dword i the pairs (y_i[j], y_{i+4}[j]), j = 0..3
__global__ void __launch_bounds__(256) k_q8_to_f16_x4(const block_q8_1 * __restrict__ y, int64_t ys, __half * __restrict__ y16, int64_t ys16,
        int nb, int bpr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nb) return;
    const int r = idx / bpr, blk = idx - r * bpr;
    const block_q8_1 & b = y[(int64_t) r * ys + blk];
    const int * q = (const int *) b.qs;
    uint4 * o = (uint4 *) (y16 + (int64_t) r * ys16 + (int64_t) blk * 32);
    auto h2 = [](int lo, int hi) { return x4_u2h(__halves2half2(__int2half_rn(lo), __int2half_rn(hi))); };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v0 = q[i], v1 = q[i + 4];
        o[i] = make_uint4(h2((int8_t) (v0 & 0xFF), (int8_t) (v1 & 0xFF)), h2((int8_t) ((v0 >> 8) & 0xFF), (int8_t) ((v1 >> 8) & 0xFF)),
                          h2((int8_t) ((v0 >> 16) & 0xFF), (int8_t) ((v1 >> 16) & 0xFF)),
                          h2((int8_t) ((v0 >> 24) & 0xFF), (int8_t) ((v1 >> 24) & 0xFF)));
    }
}

// G15: the MXFP4 items in fp16 (mv_q8_body_x4f16): y16 = the q8_1 blocks' values as halves, ys16 halves a row.
// G19: NT 16 -- an expert's weights are read once for up to 16 rows (the chunk's ~10 rows an expert) and the per-block
// expansion is amortised over twice the columns.
template <int NT>
__global__ void __launch_bounds__(512) k_mv_q8_items_x4(const uint8_t * __restrict__ W0, size_t mat_bytes, const int2 * __restrict__ items,
        const __half * __restrict__ y16, int64_t ys16, const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ out, int64_t os,
        int N, int nsb_full, size_t rg_bytes) {
    const int2 it = items[blockIdx.z];
    const int nr = it.x >> 16;
    if (nr <= 0) return;
    mv_q8_body_x4f16<NT>(W0 + (size_t) (it.x & 0xFFFF) * mat_bytes, y16 + (int64_t) it.y * ys16, ys16, y + (int64_t) it.y * ys, ys,
                          out + (int64_t) it.y * os, os, N, nsb_full, rg_bytes, 0, nr);
}

__global__ void __launch_bounds__(512) k_mv_q8_ids_x4(const uint8_t * __restrict__ W0, size_t mat_bytes, const int * __restrict__ ids,
        const __half * __restrict__ y16, int64_t yz16, const block_q8_1 * __restrict__ y, int64_t yz, float * __restrict__ out, int64_t oz,
        int N, int nsb_full, size_t rg_bytes) {
    const int z = blockIdx.z;
    mv_q8_body_x4f16<1>(W0 + (size_t) ids[z] * mat_bytes, y16 + z * yz16, yz16, y + z * yz, yz, out + z * oz, oz, N, nsb_full, rg_bytes, 0, 1);
}

template <ggml_type T> static int items_nt() {
    if constexpr (Fast<T>::ok) { if (!g_generic) return 8; }
    const int m = mv_q8_nt_mask(T);
    return m >> 8 & 1 ? 8 : m >> 4 & 1 ? 4 : m >> 2 & 1 ? 2 : 1;
}

bool mv_x4f16() { static const bool v = !getenv("G9_MX4_F16") || atoi(getenv("G9_MX4_F16")) != 0; return v; }

template <ggml_type T>
static void launch_items(const DevMat & W, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s,
                         const __half * y16 = nullptr, int64_t ys16 = 0) {
    const V4Layout & L = W.L;
    const int S = waves_for(L), nt = items_nt<T>();
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) n);
    if constexpr (T == GGML_TYPE_MXFP4)
        if (y16 && L.rem == 0 && mv_x4f16()) {
            if (mv_q8_items_nt_y16(W) >= 16) {
                // NT 16 fills the reduce buffer: 4 waves a block (16 KB LDS) keeps 3 blocks a CU
                const int S16 = std::min(S, 4);
                k_mv_q8_items_x4<16><<<grid, 64 * S16, 16 * S16 * 64 * sizeof(float), s>>>(W.d, L.mat_bytes, it, y16, ys16, y, ys, out, os,
                                                                                          (int) L.N, (int) L.nsb_full, L.rg_bytes);
            }
            else
                k_mv_q8_items_x4<8><<<grid, 64 * S, 8 * S * 64 * sizeof(float), s>>>(W.d, L.mat_bytes, it, y16, ys16, y, ys, out, os,
                                                                                     (int) L.N, (int) L.nsb_full, L.rg_bytes);
            return;
        }
#define G9_IA W.d, L.mat_bytes, it, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes
    if constexpr (Fast<T>::ok) {
        if (!g_generic) { k_mv_fastn_items<T, 8><<<grid, 64 * S, 8 * S * 64 * sizeof(float), s>>>(G9_IA); return; }
    }
    if (nt == 8) k_mv_q8_items<T, 8><<<grid, 64 * S, 8 * S * 64 * sizeof(float), s>>>(G9_IA);
    else if (nt == 4) k_mv_q8_items<T, 4><<<grid, 64 * S, 4 * S * 64 * sizeof(float), s>>>(G9_IA);
    else if (nt == 2) k_mv_q8_items<T, 2><<<grid, 64 * S, 2 * S * 64 * sizeof(float), s>>>(G9_IA);
    else k_mv_q8_items<T, 1><<<grid, 64 * S, 1 * S * 64 * sizeof(float), s>>>(G9_IA);
#undef G9_IA
}

#define G9_ITEM_TYPES(C) C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) \
    C(GGML_TYPE_Q2_0) C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) \
    C(GGML_TYPE_Q6_K) C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S) \
    C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)

int mv_q8_items_nt_y16(const DevMat & W) {
    if (W.L.row || !W.quant()) return 0;
    if (W.L.type == GGML_TYPE_MXFP4) {
        if (!(mv_x4f16() && W.L.rem == 0)) return 0;
        return getenv("G9_MX4_IT8") && *getenv("G9_MX4_IT8") ? 8 : 16;   // G9_MX4_IT8: 8-row items (A/B)
    }
    return mv_q8_items_nt(W);
}

int mv_q8_items_nt(const DevMat & W) {
    if (W.L.row || !W.quant()) return 0;
    switch (W.L.type) {
#define C(T) case T: return items_nt<T>();
        G9_ITEM_TYPES(C)
#undef C
        default: return 0;
    }
}

bool mv_q8_items(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s,
                 const void * y16, int64_t ys16) {
    if (W.L.row || !W.quant() || n < 1) return false;
    const int2 * it = (const int2 *) items;
    const block_q8_1 * yb = (const block_q8_1 *) y;
    const __half * y16h = (const __half *) y16;
    switch (W.L.type) {
#define C(T) case T: launch_items<T>(W, it, n, yb, ys, out, os, s, y16h, ys16); return true;
        G9_ITEM_TYPES(C)
#undef C
        default: return false;
    }
}
#undef G9_ITEM_TYPES

static int ids_waves(const V4Layout & L);

bool mv_q8_ids2(const DevMat & A, const DevMat & B, const int * ids, int nz, const void * y, int64_t yz, float * oa, float * ob, int64_t oz,
                hipStream_t s) {
    const V4Layout & L = A.L;
    static const bool off = getenv("G9_IDS2") && atoi(getenv("G9_IDS2")) == 0;
    if (off || L.row || B.L.row || !A.quant() || nz < 1 || A.L.type != B.L.type || A.L.N != B.L.N || A.L.K != B.L.K ||
        A.L.mat_bytes != B.L.mat_bytes || A.L.rg_bytes != B.L.rg_bytes || A.L.n_rg != B.L.n_rg) return false;
    const int S = ids_waves(L);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) (2 * nz));
    const block_q8_1 * yb = (const block_q8_1 *) y;
    switch (L.type) {
#define C(T) case T:         if constexpr (Fast<T>::ok) { if (!g_generic) { k_mv_fast_ids2<T><<<grid, 64 * S, S * 64 * sizeof(float), s>>>(A.d, B.d, L.mat_bytes, ids, nz,             yb, yz, oa, ob, oz, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes); return true; } }         k_mv_q8_ids2<T><<<grid, 64 * S, S * 64 * sizeof(float), s>>>(A.d, B.d, L.mat_bytes, ids, nz, yb, yz, oa, ob, oz, (int) L.N, (int) L.nsb_full,             L.rem, L.W_tail, L.rg_bytes); return true;
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return false;
    }
}

static int ids_waves(const V4Layout & L) {
    // exploration: waves a block (1..8) for the grouped kernels; G9_IDS_SL / G9_IDS_SS only for >= 9 / < 9 superblocks a row
    static const int ids_s = getenv("G9_IDS_S") ? atoi(getenv("G9_IDS_S")) : 0;
    static const int ids_sl = getenv("G9_IDS_SL") ? atoi(getenv("G9_IDS_SL")) : ids_s, ids_ss = getenv("G9_IDS_SS") ? atoi(getenv("G9_IDS_SS")) : ids_s;
    static const bool ids_rule = !getenv("G9_IDS_RULE") || atoi(getenv("G9_IDS_RULE")) != 0;
    int want = L.nsb() >= 9 ? ids_sl : ids_ss;
    // measured (Inkling GSQ, IQ1_S..IQ3_S gate_up, 4.5 superblocks a row): 3 waves a block 76.9 -> 78.2 tok/s against
    // the G9_WAVES rule (5); 2 and 4 slower. Changes the sums. G9_IDS_RULE=0: the G9_WAVES rule.
    if (want <= 0 && ids_rule && L.nsb() < 9) want = 3;
    const int tv = tune_get(TUNE_IDS_S, L.type, L.N, L.K);
    if (tv > 0) want = tv;
    return want > 0 ? (int) std::min<int64_t>(std::min(want, 8), std::max<int64_t>(1, L.nsb())) : waves_for(L);
}

bool mv_q8_ids(const DevMat & W, const int * ids, int nz, const void * y, int64_t yz, float * out, int64_t oz, hipStream_t s,
               const void * y16, int64_t yz16) {
    const V4Layout & L = W.L;
    if (L.row || !W.quant() || nz < 1) return false;
    const int S = ids_waves(L);
    static const bool ids_log = getenv("G9_IDS_LOG") != nullptr;
    if (ids_log) fprintf(stderr, "ids %s N %lld nsb %lld rem %d n_rg %lld S %d\n", ggml_type_name(L.type), (long long) L.N, (long long) L.nsb_full, L.rem, (long long) L.n_rg, S);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) nz);
    const block_q8_1 * yb = (const block_q8_1 *) y;
    if (L.type == GGML_TYPE_MXFP4 && y16 && L.rem == 0 && mv_x4f16()) {
        k_mv_q8_ids_x4<<<grid, 64 * S, S * 64 * sizeof(float), s>>>(W.d, L.mat_bytes, ids, (const __half *) y16, yz16, yb, yz, out, oz, (int) L.N,
                                                                   (int) L.nsb_full, L.rg_bytes);
        return true;
    }
    switch (L.type) {
#define C(T) case T: \
        if constexpr (Fast<T>::ok) { if (!g_generic) { k_mv_fast_ids<T><<<grid, 64 * S, S * 64 * sizeof(float), s>>>(W.d, L.mat_bytes, ids, yb, yz, out, oz, \
            (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes); return true; } } \
        k_mv_q8_ids<T><<<grid, 64 * S, S * 64 * sizeof(float), s>>>(W.d, L.mat_bytes, ids, yb, yz, out, oz, (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, \
            L.rg_bytes); return true;
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return false;
    }
}

// G15: the q8_1 blocks' values as halves for mv_q8_body_x4f16
void mv_q8_to_f16_x4(const void * y, int64_t ys, void * y16, int64_t ys16, int rows, int64_t K, hipStream_t s) {
    const int bpr = (int) (K / 32), nb = rows * bpr;
    if (nb < 1) return;
    k_q8_to_f16_x4<<<(unsigned) ((nb + 255) / 256), 256, 0, s>>>((const block_q8_1 *) y, ys, (__half *) y16, ys16, nb, bpr);
}

} // namespace g9
