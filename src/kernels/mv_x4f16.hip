// NemoChonk's fp16 MXFP4 prefill path (G15/G19) on the upstream mv kernel layout: our own TU.
// (The fork carried it in mv_ids.hip / mv_prelude.inc before the merge with vega-bench/gfx900-mi25.)
#include "mv_fast.inc"

namespace g9 {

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


bool mv_x4f16() { static const bool v = !getenv("G9_MX4_F16") || atoi(getenv("G9_MX4_F16")) != 0; return v; }

int mv_q8_items_nt_y16(const DevMat & W) {
    if (W.L.row || !W.quant()) return 0;
    if (W.L.type == GGML_TYPE_MXFP4) {
        if (!(mv_x4f16() && W.L.rem == 0)) return 0;
        return getenv("G9_MX4_IT8") && *getenv("G9_MX4_IT8") ? 8 : 16;   // G9_MX4_IT8: 8-row items (A/B)
    }
    return mv_q8_items_nt(W);
}

void mv_q8_to_f16_x4(const void * y, int64_t ys, void * y16, int64_t ys16, int rows, int64_t K, hipStream_t s) {
    const int bpr = (int) (K / 32), nb = rows * bpr;
    if (nb < 1) return;
    k_q8_to_f16_x4<<<(unsigned) ((nb + 255) / 256), 256, 0, s>>>((const block_q8_1 *) y, ys, (__half *) y16, ys16, nb, bpr);
}

bool mv_x4_ids(const DevMat & W, const int * ids, int nz, const __half * y16, int64_t yz16, const block_q8_1 * y, int64_t yz, float * out,
               int64_t oz, hipStream_t s) {
    const V4Layout & L = W.L;
    const int S = ids_waves(L);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) nz);
    k_mv_q8_ids_x4<<<grid, 64 * S, S * 64 * sizeof(float), s>>>(W.d, L.mat_bytes, ids, y16, yz16, y, yz, out, oz, (int) L.N, (int) L.nsb_full,
                                                                L.rg_bytes);
    return true;
}

bool mv_x4_items(const DevMat & W, const int2 * it, int n, const __half * y16, int64_t ys16, const block_q8_1 * y, int64_t ys, float * out,
                 int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    const int S = waves_for(L);
    const dim3 grid((unsigned) L.n_rg, 1, (unsigned) n);
    if (mv_q8_items_nt_y16(W) >= 16)   // NT 16 fills the reduce buffer: 4 waves a block (16 KB LDS) keeps 3 blocks a CU
        k_mv_q8_items_x4<16><<<grid, 64 * std::min(S, 4), 16 * std::min(S, 4) * 64 * sizeof(float), s>>>(
            W.d, L.mat_bytes, it, y16, ys16, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rg_bytes);
    else
        k_mv_q8_items_x4<8><<<grid, 64 * S, 8 * S * 64 * sizeof(float), s>>>(W.d, L.mat_bytes, it, y16, ys16, y, ys, out, os, (int) L.N,
                                                                             (int) L.nsb_full, L.rg_bytes);
    return true;
}

} // namespace g9
