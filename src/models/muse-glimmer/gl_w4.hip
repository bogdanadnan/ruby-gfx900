// k_gl_w4: Q4_K matvecs of 1 .. 16 columns, the weights read once (gl_w4.h has the why and the arithmetic). Moved out of
// glimmer.hip (Wave 2A) so Glimmer's passes and the DFlash-2 drafter run the same kernel. Built -ffp-contract=off (CMake).
#include "gl_w4.h"
#include <hip/hip_fp16.h>
#include <climits>
#include <stdexcept>

namespace g9 {
namespace {

struct w4_q8_1 { __half2 ds; int8_t qs[32]; };   // ggml block_q8_1 (36 bytes)
static_assert(sizeof(w4_q8_1) == 36, "q8_1");

#define GL_CAS __attribute__((address_space(4)))
#define GL_GAS __attribute__((address_space(1)))
typedef uint32_t gl_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t gl_u32x16 __attribute__((ext_vector_type(16)));
typedef uint32_t gl_u32x2 __attribute__((ext_vector_type(2)));

constexpr int GW_S = 8;        // waves a block (a row group); wave w takes superblocks w, w + 8, ..
constexpr int GW_REC = 32;     // dwords an activation record: 16 int16 pairs, d, d * sum q, padding (128 B: two scalar lines)
constexpr int GW_JOBS = GLW4_JOBS;
constexpr int GW_NT = GLW4_NT;

struct GlW4Job { const uint8_t * W; float * out; int64_t os; int64_t rowb; int64_t rgb; int N; int row; };
struct GlW4A { GlW4Job j[GW_JOBS]; int rg0[GW_JOBS + 1]; int nsb, nt; };

// record (32-block b, column t) at dword (b ntl + t) GW_REC: dwords 0 .. 15 glw4::rec_word; 16: d, 17: d * sum q (fp32,
// the sum of the int8s). Columns nt .. ntl - 1 are zero (a launch's padding column).
__global__ void __launch_bounds__(256) k_gl_w4y(const w4_q8_1 * __restrict__ y, int64_t ys, uint32_t * __restrict__ yl, int nb, int nt, int ntl) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= nb * ntl * 18) return;
    const int w = i % 18, r = i / 18, t = r % ntl, b = r / ntl;
    uint32_t v = 0;
    if (t < nt) {
        const w4_q8_1 * q = y + t * ys + b;
        if (w < 16) v = glw4::rec_word(q->qs, w);
        else {
            const float d = __low2float(q->ds);
            if (w == 16) v = __float_as_uint(d);
            else { int s = 0; for (int k = 0; k < 32; ++k) s += q->qs[k]; v = __float_as_uint(d * (float) s); }
        }
    }
    yl[(size_t) r * GW_REC + w] = v;
}

// scalar loads return in any order: a wait for one is a wait for all (mv_gfx900.hip's sync_s). Take the loaded value here,
// then issue the next load from p, which comes out of the asm: the next loads cannot move above the wait.
template <typename P, typename V> static __device__ __forceinline__ void gl_sync_s(P & p, const V & v) {
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+s"(p) : "s"(v));
#endif
}

// (float) sum over 16 pairs of w[k] . y[k] (int16 halves): v_pk_mad_i16 chains, the halves added (sign-extended) at the end
static __device__ __forceinline__ float gl_dot16(const uint32_t (&w)[16], const gl_u32x16 & y) {
    uint32_t r = 0;
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("v_pk_mul_lo_u16 %0, %1, %9\n\tv_pk_mad_i16 %0, %2, %10, %0\n\tv_pk_mad_i16 %0, %3, %11, %0\n\tv_pk_mad_i16 %0, %4, %12, %0\n\t"
        "v_pk_mad_i16 %0, %5, %13, %0\n\tv_pk_mad_i16 %0, %6, %14, %0\n\tv_pk_mad_i16 %0, %7, %15, %0\n\tv_pk_mad_i16 %0, %8, %16, %0"
        : "=&v"(r) : "v"(w[0]), "v"(w[1]), "v"(w[2]), "v"(w[3]), "v"(w[4]), "v"(w[5]), "v"(w[6]), "v"(w[7]),
          "s"(y[0]), "s"(y[1]), "s"(y[2]), "s"(y[3]), "s"(y[4]), "s"(y[5]), "s"(y[6]), "s"(y[7]));
    asm volatile("v_pk_mad_i16 %0, %1, %9, %0\n\tv_pk_mad_i16 %0, %2, %10, %0\n\tv_pk_mad_i16 %0, %3, %11, %0\n\tv_pk_mad_i16 %0, %4, %12, %0\n\t"
        "v_pk_mad_i16 %0, %5, %13, %0\n\tv_pk_mad_i16 %0, %6, %14, %0\n\tv_pk_mad_i16 %0, %7, %15, %0\n\tv_pk_mad_i16 %0, %8, %16, %0\n\t"
        "v_add_u32_sdwa %0, sext(%0), sext(%0) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:WORD_1\n\tv_cvt_f32_i32_e32 %0, %0"
        : "+&v"(r) : "v"(w[8]), "v"(w[9]), "v"(w[10]), "v"(w[11]), "v"(w[12]), "v"(w[13]), "v"(w[14]), "v"(w[15]),
          "s"(y[8]), "s"(y[9]), "s"(y[10]), "s"(y[11]), "s"(y[12]), "s"(y[13]), "s"(y[14]), "s"(y[15]));
#else
    (void) w; (void) y;
#endif
    return __uint_as_float(r);
}

// a superblock's 9 quads of this lane's row: ROW (ggml rows, 144 B blocks) or v4 (lane-major quads 1 KiB apart)
static __device__ __forceinline__ void gl_w4_load(gl_u32x4 (&w)[9], const uint8_t * p, int64_t qst) {
#pragma unroll
    for (int q = 0; q < 9; ++q) w[q] = __builtin_nontemporal_load((const GL_GAS gl_u32x4 *) (p + q * qst));
}

template <int NT>
__global__ void __launch_bounds__(GW_S * 64) k_gl_w4(GlW4A A, const uint32_t * __restrict__ ylg) {
    __shared__ float red[NT][GW_S * 64];
    const int lane = threadIdx.x % 64, wv = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    int i = 0;
#pragma unroll
    for (int z = 1; z < GW_JOBS; ++z) i += (int) blockIdx.x >= A.rg0[z];
    const uint8_t * Wm = A.j[i].W;
    const int N = A.j[i].N, rg = blockIdx.x - A.rg0[i], row = rg * 64 + lane;
    const uint8_t * lp;
    int64_t sbs, qst;
    if (A.j[i].row) { lp = Wm + (int64_t) min(row, N - 1) * A.j[i].rowb; sbs = 144; qst = 16; }
    else { lp = Wm + (int64_t) rg * A.j[i].rgb + lane * 16; sbs = 36 * 256; qst = 1024; }
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    const int nsb = A.nsb;
    if (wv < nsb) {
        constexpr int64_t SBR = 8 * NT * GW_REC;   // dwords of a superblock's records
        const GL_CAS uint32_t * q = (const GL_CAS uint32_t *) ylg + (int64_t) wv * SBR;
        gl_u32x16 n = *(const GL_CAS gl_u32x16 *) q;
        gl_u32x2 nd = *(const GL_CAS gl_u32x2 *) (q + 16);
        gl_u32x4 wn[9];
        gl_w4_load(wn, lp + wv * sbs, qst);
#pragma clang loop unroll(disable)
        for (int j = wv; j < nsb; j += GW_S) {
            uint32_t r[36];
#pragma unroll
            for (int k = 0; k < 9; ++k) { r[4 * k] = wn[k].x; r[4 * k + 1] = wn[k].y; r[4 * k + 2] = wn[k].z; r[4 * k + 3] = wn[k].w; }
            if (j + GW_S < nsb) gl_w4_load(wn, lp + (j + GW_S) * sbs, qst);
            const float dx = __half2float(__ushort_as_half((unsigned short) (r[0] & 0xFFFFu)));
            const float dy = __half2float(__ushort_as_half((unsigned short) (r[0] >> 16)));
#pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                int sc, mm;
                glw4::scale_min(r, sb, sc, mm);
                const float dsc = dx * (float) sc, dm = dy * (float) mm;
                uint32_t wq[16];
                glw4::unpack(r, sb, wq);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    gl_sync_s(q, n[15]); gl_sync_s(q, nd[1]);
                    const gl_u32x16 y = n;
                    const gl_u32x2 yd = nd;
                    // the next record: this superblock's next, or (after the last) the next superblock of this wave's (past the end:
                    // the scratch has GW_S superblocks of room)
                    const int64_t nx = sb == 7 && t == NT - 1 ? GW_S * SBR : (int64_t) (sb * NT + t + 1) * GW_REC;
                    n = *(const GL_CAS gl_u32x16 *) (q + nx);
                    nd = *(const GL_CAS gl_u32x2 *) (q + nx + 16);
                    const float f = gl_dot16(wq, y);
                    acc[t] = fmaf(__uint_as_float(yd[0]) * dsc, f, acc[t]);
                    acc[t] = fmaf(-__uint_as_float(yd[1]), dm, acc[t]);
                }
            }
            q += GW_S * SBR;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) red[t][wv * 64 + lane] = acc[t];
    __syncthreads();
    if (wv == 0 && row < N) {
        float * const out = A.j[i].out;
        const int64_t os = A.j[i].os;
        for (int t = 0; t < A.nt; ++t) {
            float s = 0.0f;
#pragma unroll
            for (int v = 0; v < GW_S; ++v) s += red[t][v * 64 + lane];
            out[t * os + row] = s;
        }
    }
}

// columns a launch for cw real ones: 1, else even (the kernels instantiated)
int ntl_of(int cw) { return cw == 1 ? 1 : (cw + 1) & ~1; }

} // namespace

bool gl_w4_ok(const DevMat & W) {
    const V4Layout & L = W.L;
    if (L.type != GGML_TYPE_Q4_K || L.n_mat != 1 || L.r4 || L.rem || L.K % 256 || L.K / 256 > INT_MAX / GW_S) return false;
    return L.row ? L.row_bytes == (size_t) (L.K / 256) * 144 : L.g == 1 && L.W == 36 && L.nsb_full == L.K / 256;
}

size_t gl_w4_rec_bytes(int64_t K, int nt) {
    // records for nsb + GW_S superblocks (the read ahead past the last one)
    return (size_t) (K / 256 + GW_S) * 8 * ntl_of(nt < GW_NT ? nt : GW_NT) * GW_REC * 4;
}

void gl_w4_mv(const DevMat * const * W, int nw, const void * xq, float * const * out, const int64_t * os, int nt, hipStream_t st, DevBuf & yl) {
    if (nw < 1 || nw > GW_JOBS) throw std::runtime_error("gl_w4_mv: 1 .. 4 matrices");
    if (nt < 1) return;
    const int64_t K = W[0]->L.K, nb = K / 32, nsb = K / 256;
    GlW4A A{};
    A.nsb = (int) nsb;
    A.rg0[0] = 0;
    for (int j = 0; j < nw; ++j) {
        const V4Layout & L = W[j]->L;
        if (L.K != K) throw std::runtime_error("gl_w4_mv: K differs");
        A.j[j] = GlW4Job{W[j]->mat(0), out[j], os[j], (int64_t) L.row_bytes, (int64_t) L.rg_bytes, (int) L.N, L.row ? 1 : 0};
        A.rg0[j + 1] = A.rg0[j] + (int) ((L.N + 63) / 64);
    }
    for (int j = nw; j < GW_JOBS; ++j) A.rg0[j + 1] = A.rg0[nw];
    const int nl = (nt + GW_NT - 1) / GW_NT;
    for (int l = 0, c0 = 0; l < nl; ++l) {
        const int cw = (nt - c0) / (nl - l), ntl = ntl_of(cw);
        const size_t need = gl_w4_rec_bytes(K, cw);
        if (yl.n < need) yl.alloc(need);
        const int ny = (int) (nb * ntl * 18);
        k_gl_w4y<<<(ny + 255) / 256, 256, 0, st>>>((const w4_q8_1 *) xq + (size_t) c0 * nb, nb, yl.as<uint32_t>(), (int) nb, cw, ntl);
        GlW4A a = A;
        a.nt = cw;
        for (int j = 0; j < nw; ++j) a.j[j].out = out[j] + (size_t) c0 * os[j];
        const dim3 g((unsigned) A.rg0[GW_JOBS]);
        const uint32_t * y = yl.as<uint32_t>();
        switch (ntl) {
            case 1:  k_gl_w4<1><<<g, GW_S * 64, 0, st>>>(a, y); break;
            case 2:  k_gl_w4<2><<<g, GW_S * 64, 0, st>>>(a, y); break;
            case 4:  k_gl_w4<4><<<g, GW_S * 64, 0, st>>>(a, y); break;
            case 6:  k_gl_w4<6><<<g, GW_S * 64, 0, st>>>(a, y); break;
            case 8:  k_gl_w4<8><<<g, GW_S * 64, 0, st>>>(a, y); break;
            case 10: k_gl_w4<10><<<g, GW_S * 64, 0, st>>>(a, y); break;
            case 12: k_gl_w4<12><<<g, GW_S * 64, 0, st>>>(a, y); break;
            case 14: k_gl_w4<14><<<g, GW_S * 64, 0, st>>>(a, y); break;
            default: k_gl_w4<16><<<g, GW_S * 64, 0, st>>>(a, y); break;
        }
        c0 += cw;
    }
}

} // namespace g9
