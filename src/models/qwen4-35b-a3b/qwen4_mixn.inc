// The hc mixer for NT = 2 .. 24 columns in one launch, every weight read once for all columns (G9_HC_FN=0: k_hc_norm_b + k_hc_down_b +
// k_hc_up_h). Each number is k_q4_hcdown<3> + k_q4_hcup<12>'s, in their order. Design after quartz's 8-row mix kernels (hc_di / hc_upq,
// https://github.com/iacopPBK/gfx906-quartz, MIT). Not while another stream uses the card: the barriers need all 60 blocks resident.
__device__ unsigned long long g9_hcfn_arrive;
static __device__ __forceinline__ void hcfn_bar() {   // every block of this launch; gridDim.x fixed at 60
    __threadfence(); __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned long long a = atomicAdd(&g9_hcfn_arrive, 1ull), G = gridDim.x, target = (a / G + 1) * G;
        while (__hip_atomic_load(&g9_hcfn_arrive, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
}
// hcfn_bar in two halves: arrive (returns tid 0's target), then wait; loads issued between the two overlap the wait
// (gfx900 has no back-off barrier: every s_barrier waits for all outstanding loads, so loads before the arrival delay it)
static __device__ __forceinline__ unsigned long long hcfn_arrive() {
    __threadfence(); __syncthreads();
    unsigned long long target = 0;
    if (threadIdx.x == 0) { const unsigned long long a = atomicAdd(&g9_hcfn_arrive, 1ull), G = gridDim.x; target = (a / G + 1) * G; }
    return target;
}
static __device__ __forceinline__ void hcfn_wait(unsigned long long target) {
    if (threadIdx.x == 0)
        while (__hip_atomic_load(&g9_hcfn_arrive, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) __builtin_amdgcn_s_sleep(1);
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
}
// G9_HC_CS (row split, qwen4_host.inc): the columns cut between the cards. This card mixes its NT columns (the pointers
// below start at its first), the other card the np columns from p0; the blocks after the norm blocks apply the other
// card's columns' inject to R (bo w, as a norm block does), and each up block swaps its xo values with the other card's
// block of the same index through the row split's buffers (block 0 the new injects too). Every number is one card's.
struct HcCs {
    int on, np, p0, pad;                             // on 2: the other card's columns of R are not kept (G9_HC_OWN)
    QInt<&Q4Step::seq2> seq;
    float * R; const float * bo, * inj;              // column 0 of all columns
    float * xo; block_q8_1 * qo; float * inj_new;    // column 0 of all columns
    int * mine; const int * other; int * fm; const int * fo; int * err; unsigned long long lim;
};
constexpr int HC_FS = 16, HC_CAP = 8 * 64 + 64, HC_OFF = 1 << 16;   // flag stride (TS_FS), ints a block, after k_ffn's
// 60 blocks (5 row groups of down x 12), all resident: norm + q8_1 of each stream | barrier | down, split-K 12 | barrier | partial sums,
// silu, inject | barrier | up, gate, mix. Weights are loaded while a block waits. yq: [NT][hc][E / 32], yl8: [NT][RK / 32] scratch
template <int NT> __global__ void __launch_bounds__(256) k_hcfn(const uint8_t * __restrict__ Wd, size_t rg_bytes, const uint8_t * __restrict__ Wu, size_t rgu_bytes,
        float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj, float * __restrict__ inj_new, const float * __restrict__ w,
        block_q8_1 * yq, float * part, int64_t ps, int NL, float * scb, float eps, block_q8_1 * yl8, float * __restrict__ xo, block_q8_1 * __restrict__ qo,
        const HcCs X) {
    const int xsq = X.seq.get();
    constexpr int m = 3, ks = 12, NSB = Q4_E / 64, NI = (NSB + 4 * m - 1) / (4 * m), NY = Q4_RK / 32 * 9;
    const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64, b = blockIdx.x;
    const uint32_t cpf = g9_code_pf<17>(b * 256 + tid);
    const int bx = b % 5, by = b / 5, s = by / m, p = by % m;
    uint32_t wv[NI][17];
    const uint8_t * base = Wd + (size_t) bx * rg_bytes;
    const int wl = bx == 4 ? lane & 3 : lane;   // the 5th row group: 4 inject rows, the rest padding (not read: their sums are not kept)
    const bool nb = b < NT * Q4_HC;   // a norm block (column ht, stream hs)
    const int hs = b % Q4_HC, ht = b / Q4_HC;
    float4 * x4 = (float4 *) (R + ((int64_t) ht * Q4_HC + hs) * Q4_E) + 2 * tid; const float4 * w4 = (const float4 *) (w + (int64_t) hs * Q4_E) + 2 * tid;
#if G9_HCF_XF   // the norm's inputs before the down weights (k_q4_hcf's G9_HCF_XF): the norm waits for these only
    float4 xa = make_float4(0.0f, 0.0f, 0.0f, 0.0f), xb = xa, wa = xa, wb = xa, ba = xa, bb = xa;
    float injs = 0.0f;
    if (nb) {
        xa = x4[0]; xb = x4[1]; wa = w4[0]; wb = w4[1];
        if (bo) { const float4 * b4 = (const float4 *) (bo + (int64_t) ht * Q4_E) + 2 * tid; ba = b4[0]; bb = b4[1]; injs = inj[ht * Q4_HC + hs]; }
    }
    __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
    for (int i = 0; i < NI; ++i) {   // no branch around a load with G9_HCF_XF, as k_q4_hcf
        const int js = p * 4 + wave + i * 4 * m;
        if (G9_HCF_XF || js < NSB) q8v4_load(base + (size_t) (s * NSB + (js < NSB ? js : NSB - 1)) * 17 * 256, wl, wv[i]);
    }
    g9_code_pf_done(cpf);
    if (nb) {
        __shared__ float sh[4];
        const int c = hs, t = ht;
#if G9_HCF_XF
        const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-injs))) : 0.0f;
#else
        const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[t * Q4_HC + c]))) : 0.0f;
        const float4 xa = x4[0], xb = x4[1], wa = w4[0], wb = w4[1];
#endif
        float v[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        const float wv8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        if (bo) {
#if !G9_HCF_XF
            const float4 * b4 = (const float4 *) (bo + (int64_t) t * Q4_E) + 2 * tid; const float4 ba = b4[0], bb = b4[1];
#endif
            const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
            x4[0] = make_float4(v[0], v[1], v[2], v[3]); x4[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
        ss = g9_block_sum256(ss, sh);
        const float sc = rsqrtf(ss / Q4_E + eps);
        if (tid == 0) scb[t * Q4_HC + c] = sc;
        float y[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = sc * v[k] * wv8[k];
        q8_1_store8(y, yq + ((int64_t) t * Q4_HC + c) * (Q4_E / 32), tid);
    } else if constexpr (NT <= 8) {
        if (X.on == 1 && bo && b < (NT + X.np) * Q4_HC) {   // the other card's column pt, stream b % hc: R += bo w
            const int pt = X.p0 + b / Q4_HC - NT, s2 = b % Q4_HC;
            float4 * y4 = (float4 *) (X.R + ((int64_t) pt * Q4_HC + s2) * Q4_E) + 2 * tid;
            const float4 * b4 = (const float4 *) (X.bo + (int64_t) pt * Q4_E) + 2 * tid;
            const float4 ya = y4[0], yb = y4[1], ba = b4[0], bb = b4[1];
            const float wi = 2.0f * (1.0f / (1.0f + expf(-X.inj[pt * Q4_HC + s2])));
            float v[8] = {ya.x, ya.y, ya.z, ya.w, yb.x, yb.y, yb.z, yb.w};
            const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
            y4[0] = make_float4(v[0], v[1], v[2], v[3]); y4[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
    }
    if constexpr (NT <= 8) {   // nt 16 split 8 + 8: 64 streams on 60 blocks, blocks 0 .. 3 also apply peer inject b + 60
        if (X.on == 1 && bo && b + 60 < (NT + X.np) * Q4_HC) {
            const int b2 = b + 60, pt = X.p0 + b2 / Q4_HC - NT, s2 = b2 % Q4_HC;
            float4 * y4 = (float4 *) (X.R + ((int64_t) pt * Q4_HC + s2) * Q4_E) + 2 * tid;
            const float4 * b4 = (const float4 *) (X.bo + (int64_t) pt * Q4_E) + 2 * tid;
            const float4 ya = y4[0], yb = y4[1], ba = b4[0], bb = b4[1];
            const float wi = 2.0f * (1.0f / (1.0f + expf(-X.inj[pt * Q4_HC + s2])));
            float v[8] = {ya.x, ya.y, ya.z, ya.w, yb.x, yb.y, yb.z, yb.w};
            const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
            y4[0] = make_float4(v[0], v[1], v[2], v[3]); y4[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
    }
    if constexpr (NT * Q4_HC > 60) {   // NT 16: 64 norms on 60 blocks, blocks 0 .. 3 also take norm b + 60 (the same math, plain loads)
        const int b2 = b + 60;
        if (b2 < NT * Q4_HC) {
            __shared__ float sh2[4];
            const int c = b2 % Q4_HC, t = b2 / Q4_HC;
            float4 * x4b = (float4 *) (R + ((int64_t) t * Q4_HC + c) * Q4_E) + 2 * tid;
            const float4 * w4b = (const float4 *) (w + (int64_t) c * Q4_E) + 2 * tid;
            const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[t * Q4_HC + c]))) : 0.0f;
            const float4 xa2 = x4b[0], xb2 = x4b[1], wa2 = w4b[0], wb2 = w4b[1];
            float v[8] = {xa2.x, xa2.y, xa2.z, xa2.w, xb2.x, xb2.y, xb2.z, xb2.w};
            const float wv8[8] = {wa2.x, wa2.y, wa2.z, wa2.w, wb2.x, wb2.y, wb2.z, wb2.w};
            if (bo) {
                const float4 * b4 = (const float4 *) (bo + (int64_t) t * Q4_E) + 2 * tid; const float4 ba2 = b4[0], bb2 = b4[1];
                const float bv[8] = {ba2.x, ba2.y, ba2.z, ba2.w, bb2.x, bb2.y, bb2.z, bb2.w};
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
                x4b[0] = make_float4(v[0], v[1], v[2], v[3]); x4b[1] = make_float4(v[4], v[5], v[6], v[7]);
            }
            float ss = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
            ss = g9_block_sum256(ss, sh2);
            const float sc = rsqrtf(ss / Q4_E + eps);
            if (tid == 0) scb[t * Q4_HC + c] = sc;
            float y[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) y[k] = sc * v[k] * wv8[k];
            q8_1_store8(y, yq + ((int64_t) t * Q4_HC + c) * (Q4_E / 32), tid);
        }
    }
    hcfn_bar();
    {
        __shared__ int yl[NT][4][NI][18];
        __shared__ float red[NT][4][64];
        for (int k = lane; k < NT * NI * 18; k += 64) {
            const int t = k / (NI * 18), i = k / 18 % NI, js = p * 4 + wave + i * 4 * m;
            if (js < NSB) yl[t][wave][i][k % 18] = ((const int *) (yq + ((int64_t) t * Q4_HC + s) * (Q4_E / 32) + 2 * js))[k % 18];
        }
        g9_lsync();
#if G9_HCF_ROLL
#pragma unroll 1   // gfx900: one copy of a column's dots (instruction fetch); each column's sum in the same order
#else
#pragma unroll
#endif
        for (int t = 0; t < NT; ++t) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < NI; ++i) if (p * 4 + wave + i * 4 * m < NSB) q8v4_dot(wv[i], yl[t][wave][i], acc);
            red[t][wave][lane] = acc;
        }
        g9_lsync();
        const int row = bx * 64 + lane;
        if (row < NL) for (int t = wave; t < NT; t += 4) part[by * ps + (int64_t) t * NL + row] = ((red[t][0][lane] + red[t][1][lane]) + red[t][2][lane]) + red[t][3][lane];
    }
    const bool up = b < Q4_E / 64;
    const int c = b * 64 + lane;   // stream = wave
    uint32_t wu[Q4_RK / 64][17]; float x[NT], wc = 0;
#if G9_HCF_XF
    const unsigned long long tg2 = hcfn_arrive();
#endif
    if (up) {
        const uint8_t * bu = Wu + (size_t) (wave * (Q4_E / 64) + b) * rgu_bytes;
#pragma unroll
        for (int j = 0; j < Q4_RK / 64; ++j) q8v4_load(bu + (size_t) j * 17 * 256, lane, wu[j]);
        wc = w[(int64_t) wave * Q4_E + c];
#pragma unroll
        for (int t = 0; t < NT; ++t) x[t] = __hip_atomic_load(R + ((int64_t) t * Q4_HC + wave) * Q4_E + c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
#if G9_HCF_XF
    hcfn_wait(tg2);
#else
    hcfn_bar();
#endif
    __shared__ int yg[NT * NY];
    auto lo = [&](int t) {
        const float * q0 = part + (int64_t) t * NL;
        float pv[ks], pi[ks];
#pragma unroll
        for (int q = 0; q < ks; ++q) pv[q] = q0[q * ps + tid];
        const bool in = tid < Q4_HC && (NT != 2 || b == 0);
        if (in) {
#pragma unroll
            for (int q = 0; q < ks; ++q) pi[q] = q0[q * ps + Q4_RK + tid];
        }
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < ks; ++q) a += pv[q];
        const float v = a * (1.0f / (float) Q4_HC);
        q8_1_store_f(v / (1.0f + expf(-v)), (NT == 2 ? (block_q8_1 *)yg : yl8) + t * (Q4_RK / 32), tid);
        if (in) {
            float e = 0.0f;
#pragma unroll
            for (int q = 0; q < ks; ++q) e += pi[q];
            inj_new[t * Q4_HC + tid] = e * (1.0f / (float) Q4_HC);
        }
    };
    if constexpr (NT == 2) {
        // The second grid barrier already published every down partial.
        // Rebuild the two rank vectors in each consuming block's LDS,
        // trading L2 reads for one grid barrier and the global Q8 staging.
        // Only block zero writes the next layer's injection weights.
        if (!up) return;
#pragma unroll
        for (int t = 0; t < NT; ++t) lo(t);
    } else {
        if (b >= 60 - NT) lo(59 - b);
        hcfn_bar();
        if (!up) return;
        for (int k = tid; k < NT * NY; k += 256) yg[k] = ((const int *) yl8)[k];
    }
    float sc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) sc[t] = scb[t * Q4_HC + wave];
    __shared__ float gs[NT][Q4_HC][64];
    g9_lsync();
#if G9_HCF_ROLL
    // gfx900: one copy of a column's dots, column t's x / sc moved into slot 0 a trip (register arrays stay static)
#pragma unroll 1
    for (int t = 0; t < NT; ++t) {
        float g = 0.0f;
#pragma unroll
        for (int j = 0; j < Q4_RK / 64; ++j) q8v4_dot(wu[j], yg + t * NY + j * 18, g);
        const float xn = sc[0] * x[0] * wc;
        gs[t][wave][lane] = xn * (1.0f / (1.0f + expf(-g)));
#pragma unroll
        for (int k = 0; k + 1 < NT; ++k) { x[k] = x[k + 1]; sc[k] = sc[k + 1]; }
    }
#else
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float g = 0.0f;
#pragma unroll
        for (int j = 0; j < Q4_RK / 64; ++j) q8v4_dot(wu[j], yg + t * NY + j * 18, g);
        const float xn = sc[t] * x[t] * wc;
        gs[t][wave][lane] = xn * (1.0f / (1.0f + expf(-g)));
    }
#endif
    g9_lsync();
    for (int t = wave; t < NT; t += 4) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < Q4_HC; ++k) a += gs[t][k][lane];
        a *= 1.0f / (float) Q4_HC;
        xo[(int64_t) t * Q4_E + c] = a;
        q8_1_store_f(a, qo + (int64_t) t * (Q4_E / 32), c);
        if constexpr (NT <= 8) if (X.on) X.mine[(xsq & 1) * (1 << 17) + HC_OFF + b * HC_CAP + t * 64 + lane] = __float_as_int(a);
    }
    if constexpr (NT <= 8) {
        if (!X.on) return;
        const int o = (xsq & 1) * (1 << 17) + HC_OFF + b * HC_CAP;
        if constexpr (NT == 2) if (b == 0) __threadfence_block();   // NT == 2 skips the 3rd grid barrier after b == 0 wrote inj_new
        if (b == 0 && tid < NT * Q4_HC) X.mine[o + NT * 64 + tid] = __float_as_int(inj_new[tid]);   // written before the last barrier (or fenced above for NT == 2)
        __threadfence_system(); __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(X.fm + (b * 2 + (xsq & 1)) * HC_FS, xsq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            const unsigned long long t0 = wall_clock64();
            while (__hip_atomic_load(X.fo + (b * 2 + (xsq & 1)) * HC_FS, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - xsq < 0) {
                __builtin_amdgcn_s_sleep(1);
                if (wall_clock64() - t0 > X.lim) { atomicAdd(X.err, 1); break; }
            }
        }
        __syncthreads(); __threadfence_system();
        for (int t = wave; t < X.np; t += 4) {
            const float a = __int_as_float(X.other[o + t * 64 + lane]);
            X.xo[(int64_t) (X.p0 + t) * Q4_E + c] = a;
            q8_1_store_f(a, X.qo + (int64_t) (X.p0 + t) * (Q4_E / 32), c);
        }
        if (b == 0 && tid < X.np * Q4_HC) X.inj_new[X.p0 * Q4_HC + tid] = __int_as_float(X.other[o + X.np * 64 + tid]);
    }
}

// ---------------------------------------------------------------- k_hcw: the hc mixer of 1 .. 4 columns, two groups of waves a block (G9_HC_W)
// k_q4_hcf / k_hcfn kept the memory idle while the down dots and the grid barriers ran, then loaded the up weights (2.2 of a
// mixer's 5.0 MB). Here a block has 8 waves: waves 0 .. 3 load the down weights and run the down dots; waves 4 .. 7 compute
// the norms (wave 4 + t: column t) and, in the 32 up blocks, then load the up weights, which stream in behind the down
// weights while the dots run and the block waits at the barriers (g9_lsync: the LDS-only barriers leave loads in flight).
// The vector cache returns loads in order, so a block's loads are issued in the order they are needed: norm inputs, down
// weights, up weights. One grid barrier (k_hcfn: three): each block norms its own stream, each up block sums the partials.
// Dots: packed 16-bit (g9_dot.h), the weight words split once for all columns.
// Every number is computed with k_q4_hcf's / k_hcfn's operations in their order, so all three give the same bits.
struct HcwArgs {
    const uint8_t * Wd, * Wu; size_t rg, rgu;
    float * R; const float * bo, * inj; float * inj_new; const float * w;
    float * part; int64_t ps; int NL; float * scb; float eps; float * xo; block_q8_1 * qo;
    unsigned long long * ts;   // G9_HCF_TS (debug): per-block times since the block's start, null: off
    float * yf; int lpb, t0;   // the block input's q8_1 values unpacked for the layer's mv9 launch (hcw_out), null: not wanted; the first column's number
    uint32_t * yr;             // k_hcx: the normed rows, [column][stream][64 blocks][HXW]
};
// q8_1_store_f, and with yf the same values unpacked for mv9's scalar loads (Mv9Buf::yf, column t of lpb = mv9_lpb(nt) lines a block)
static __device__ __forceinline__ void hcw_out(float v, block_q8_1 * __restrict__ row, int k, float * __restrict__ yf, int lpb, int t) {
    const float amax = q4_max32(fabsf(v));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
    const int sum = q4_sum32(q);
    const __half2 ds = make_half2(d, d * sum);
    block_q8_1 * b = row + k / 32;
    b->qs[k % 32] = q;
    if (k % 32 == 0) b->ds = ds;
    if (yf) {
        float * o = yf + (size_t) (k / 32) * lpb * 16;
        o[(lpb & 1 ? 16 : 32) + 32 * t + k % 32] = (float) (int) q;   // mv9_v0(lpb)
        if (k % 32 == 0) o[t] = q8_h2f(__builtin_bit_cast(uint32_t, ds) & 0xFFFFu);
    }
}
constexpr int HY = 18;   // words of a q8_1 block here: 16 pairs (bytes 0, 2 | 1, 3 of each word as 16-bit halves), its scale (float), 1 spare
// 4 consecutive values y of each lane, lanes 8 k .. 8 k + 7 hold q8_1 block k of row: q8_1_store8's d and q
static __device__ __forceinline__ void hcw_q8(const float (&y)[4], uint32_t * row, int lane) {
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) amax = fmaxf(amax, fabsf(y[k]));
    amax = fmaxf(amax, g9_dppf<0xB1>(amax));
    amax = fmaxf(amax, g9_dppf<0x4E>(amax));
    amax = fmaxf(amax, g9_dppf<0x141>(amax));   // row_half_mirror: the other 4 lanes of the 8
    const float d = amax / 127.0f;
    int q[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) q[k] = amax == 0.0f ? 0 : (int) roundf(y[k] / d);
    uint32_t * b = row + (lane / 8) * HY;
    *(uint2 *) (b + 2 * (lane % 8)) = make_uint2(((uint32_t) q[0] & 0xFFFFu) | ((uint32_t) q[2] << 16), ((uint32_t) q[1] & 0xFFFFu) | ((uint32_t) q[3] << 16));
    if (lane % 8 == 0) b[16] = __float_as_uint(q8_h2f(__builtin_bit_cast(uint32_t, make_half2(d, d)) & 0xFFFFu));
}
// q8v4_dot for NT columns: one superblock (2 blocks, one a trip), y: column 0's two blocks, st: words a column. See fm_q8
// for the sums (two products a 16-bit half, from 0x8000, widened by v_sad_u16)
template <int NT, int BW = HY>
static __device__ __forceinline__ void hcw_dot(const uint32_t (&w)[17], const uint32_t * y, int st, uint32_t bias, float (&acc)[NT]) {
    uint32_t v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = __builtin_amdgcn_alignbyte(w[k + 1], w[k], 2);
    float dw = q8_h2f(w[0] & 0xFFFFu);
#pragma unroll 1
    for (int bk = 0; bk < 2; ++bk) {
        uint32_t e[8], o[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) { e[k] = g9_sx_even(v[k]); o[k] = g9_sx_odd(v[k]); }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint32_t * yt = y + t * st + bk * BW;
            uint32_t yy[16];
#pragma unroll
            for (int k = 0; k < 8; ++k) { const uint2 q = ((const uint2 *) yt)[k]; yy[2 * k] = q.x; yy[2 * k + 1] = q.y; }
            const float dd = dw * __uint_as_float(yt[16]);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const uint32_t a = g9_pkmadv(o[2 * h], yy[4 * h + 1], g9_pkmadv(e[2 * h], yy[4 * h], bias));
                const uint32_t b = g9_pkmadv(o[2 * h + 1], yy[4 * h + 3], g9_pkmadv(e[2 * h + 1], yy[4 * h + 2], bias));
                acc[t] += dd * (float) (int) __builtin_amdgcn_sad_u16(a, 0u, __builtin_amdgcn_sad_u16(b, 0u, 0xFFFE0000u));
            }
        }
        dw = q8_h2f(w[8] >> 16);
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = w[9 + k];
    }
}
constexpr int HCW_KB = 15;   // g9_code_pf: no more than the kernel's code
template <int NT> __global__ void __launch_bounds__(512) k_hcw(const HcwArgs A, const HcCs X) {
    const int xsq = X.seq.get();
    static_assert(NT >= 1 && NT <= 4, "k_hcw: a wave a column");
    constexpr int m = 3, ks = 12, NSB = Q4_E / 64, NI = 3, YD = 24 * HY, YU = Q4_RK / 32 * HY;
    const int tid = threadIdx.x, lane = tid % 64, sw = __builtin_amdgcn_readfirstlane(tid / 64), b = blockIdx.x;
    const uint32_t cpf = g9_code_pf<HCW_KB>(b * 512 + tid);
    const unsigned long long ts0 = A.ts ? wall_clock64() : 0;
#define HW_TS(k) if (A.ts && tid % 256 == 0) A.ts[b * 16 + (k)] += wall_clock64() - ts0;
    const int bx = b % 5, by = b / 5, s = by / m, p = by % m, ni = p < 2 ? 3 : 2;   // down: row group, stream, third of its superblocks
    const bool up = b < Q4_E / 64;
    const int c = b * 64 + lane;   // up: the block's 64 channels
    __shared__ __align__(16) uint32_t yl[NT][YD], yu[NT][YU];   // the stream's blocks this block's down needs; the up's input
    __shared__ float red[NT][4][64], gs[NT][Q4_HC][64], scl[4], scu[4][Q4_HC], ijn[4][Q4_HC];
    uint32_t bias;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("v_mov_b32 %0, 0x80008000" : "=v"(bias));
#else
    bias = 0x80008000u;
#endif
    if (sw >= 4) {
        // ================ norms, then the up half
        const int us = sw - 4, t = us;
        float x[NT], bv[NT], ij[NT], wc = 0.0f;
        const float * b0 = A.bo ? A.bo : A.R;   // no inject yet: the loads stay (no branch around them), their values are not used
        float4 xv[8], bb[8], wv[NI];
        float injs = 0.0f;
        if (t < NT) {   // elements 256 j + 4 lane .. + 3: contiguous a load, 8 lanes a q8_1 block
            const float4 * xp = (const float4 *) (A.R + ((int64_t) t * Q4_HC + s) * Q4_E) + lane, * bp = (const float4 *) (b0 + (int64_t) (A.bo ? t : 0) * Q4_E) + lane,
                         * wp = (const float4 *) (A.w + (int64_t) s * Q4_E) + lane;
#pragma unroll
            for (int j = 0; j < 8; ++j) xv[j] = xp[64 * j];
#pragma unroll
            for (int j = 0; j < 8; ++j) bb[j] = bp[64 * j];
#pragma unroll
            for (int i = 0; i < NI; ++i) { const int j = 3 * i + p; wv[i] = wp[64 * (j < 8 ? j : 7)]; }
            if (A.bo) injs = A.inj[t * Q4_HC + s];
        }
        if (up) {   // R is rewritten (by this thread) after the grid barrier only
#pragma unroll
            for (int q = 0; q < NT; ++q) { x[q] = A.R[((int64_t) q * Q4_HC + us) * Q4_E + c]; bv[q] = b0[(int64_t) (A.bo ? q : 0) * Q4_E + c]; ij[q] = A.inj[q * Q4_HC + us]; }
            wc = A.w[(int64_t) us * Q4_E + c];
        }
        g9_lsync();   // 1: the norm's loads are issued, the down weights may follow
        if (t < NT) {
            const float wi = 2.0f * (1.0f / (1.0f + expf(-injs)));
            float v[8][4], sj[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float xx[4] = {xv[j].x, xv[j].y, xv[j].z, xv[j].w}, bj[4] = {bb[j].x, bb[j].y, bb[j].z, bb[j].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) v[j][k] = A.bo ? xx[k] + bj[k] * wi : xx[k];
                // a thread of the 256-thread norm holds 8 values: here lanes 2 i, 2 i + 1; its sum runs on from the even to the odd lane
                float a = v[j][0] * v[j][0];
#pragma unroll
                for (int k = 1; k < 4; ++k) a += v[j][k] * v[j][k];
                a = g9_dppf<0xA0>(a) + v[j][0] * v[j][0];
#pragma unroll
                for (int k = 1; k < 4; ++k) a += v[j][k] * v[j][k];
                sj[j] = g9_dppf<0xF5>(a);
            }
            // block_sum<256>'s butterfly: thread xor 32 is load j xor 1, xor 16 .. 1 lane xor 32 .. 2; then the 4 wave sums in order
            float ss = 0.0f, sv[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) { sv[q] = sj[2 * q] + sj[2 * q + 1]; sv[q] += __shfl_xor(sv[q], 32, 64); }
#pragma unroll
            for (int q = 0; q < 4; ++q) sv[q] += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(sv[q]), 0x401F));
#pragma unroll
            for (int q = 0; q < 4; ++q) { sv[q] += g9_dppf<0x128>(sv[q]); sv[q] += g9_dppf<0x124>(sv[q]); sv[q] += g9_dppf<0x4E>(sv[q]); ss += sv[q]; }
            const float sc = rsqrtf(ss / Q4_E + A.eps);
            if (lane == 0) scl[t] = sc;
#pragma unroll
            for (int i = 0; i < NI; ++i) {   // superblocks 4 p .. 4 p + 3 + 12 i: load j = 3 i + p (past the end: not used)
                const int j1 = 3 * i + 1 < 8 ? 3 * i + 1 : 7, j2 = 3 * i + 2 < 8 ? 3 * i + 2 : 7;
                const float ww[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w};
                float y[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) y[k] = sc * (p == 0 ? v[3 * i][k] : p == 1 ? v[j1][k] : v[j2][k]) * ww[k];
                hcw_q8(y, yl[t] + i * 8 * HY, lane);
            }
        }
        if (up && A.bo) {
#pragma unroll
            for (int q = 0; q < NT; ++q) x[q] += bv[q] * (2.0f * (1.0f / (1.0f + expf(-ij[q]))));
        }
        g9_lsync();   // 2: yl
        HW_TS(8)
        uint32_t wu[Q4_RK / 64][17];
        if (up) {
            const uint8_t * bu = A.Wu + (size_t) (us * (Q4_E / 64) + b) * A.rgu;
#pragma unroll
            for (int j = 0; j < Q4_RK / 64; ++j) q8v4_load(bu + (size_t) j * 17 * 256, lane, wu[j]);
        }
        g9_lsync();   // 3: red
        g9_lsync();   // 4: the partials are in memory
        if (!up) {   // the other card's columns (G9_HC_CS): their inject into this card's R, 4 values a lane
            if (X.on == 1 && A.bo) goto peer;
            return;
        }
        g9_lsync();   // 5: the grid barrier
        g9_lsync();   // 6: yu, scu
        HW_TS(9)
        {
            float g[NT];
#pragma unroll
            for (int q = 0; q < NT; ++q) g[q] = 0.0f;
#pragma unroll 1
            for (int j = 0; j < Q4_RK / 64; ++j) {
                hcw_dot<NT>(wu[0], yu[0] + j * 2 * HY, YU, bias, g);
#pragma unroll
                for (int q = 0; q + 1 < Q4_RK / 64; ++q)
#pragma unroll
                    for (int i = 0; i < 17; ++i) wu[q][i] = wu[q + 1][i];
            }
#pragma unroll
            for (int q = 0; q < NT; ++q) {
                if (A.bo) A.R[((int64_t) q * Q4_HC + us) * Q4_E + c] = x[q];
                const float xn = scu[q][us] * x[q] * wc;
                gs[q][us][lane] = xn * (1.0f / (1.0f + expf(-g[q])));
            }
        }
        g9_lsync();   // 7: gs
        HW_TS(10)
    } else {
        // ================ the down half, then the up's input and the sums over the streams
        g9_lsync();   // 1
        uint32_t wv[NI][17];
        {
            const uint8_t * base = A.Wd + (size_t) bx * A.rg + (size_t) (s * NSB + p * 4 + sw) * 17 * 256;
            const int wl = bx == 4 ? lane & 3 : lane;   // the 5th row group: 4 inject rows, the rest padding (not read: their sums are not kept)
#pragma unroll
            for (int i = 0; i < NI; ++i) if (i < ni) q8v4_load(base + (size_t) (i * 4 * m) * 17 * 256, wl, wv[i]);
        }
        g9_code_pf_done(cpf);
        g9_lsync();   // 2
        HW_TS(0)
        {
            float acc[NT];
#pragma unroll
            for (int q = 0; q < NT; ++q) acc[q] = 0.0f;
#pragma unroll 1
            for (int i = 0; i < ni; ++i) {
                hcw_dot<NT>(wv[0], yl[0] + (i * 8 + sw * 2) * HY, YD, bias, acc);
#pragma unroll
                for (int q = 0; q + 1 < NI; ++q)
#pragma unroll
                    for (int k = 0; k < 17; ++k) wv[q][k] = wv[q + 1][k];
            }
#pragma unroll
            for (int q = 0; q < NT; ++q) red[q][sw][lane] = acc[q];
        }
        if (bx == 0 && p == 0 && sw == 0 && lane < NT) A.scb[lane * Q4_HC + s] = scl[lane];
        g9_lsync();   // 3
        HW_TS(1)
        if (sw < NT) {
            const int row = bx * 64 + lane;
            if (row < A.NL) A.part[by * A.ps + (int64_t) sw * A.NL + row] = ((red[sw][0][lane] + red[sw][1][lane]) + red[sw][2][lane]) + red[sw][3][lane];
        }
        __threadfence();
        g9_lsync();   // 4
        unsigned long long target = 0;
        if (tid == 0) { const unsigned long long a = atomicAdd(&g9_hcfn_arrive, 1ull), G = gridDim.x; target = (a / G + 1) * G; }
        HW_TS(2)
        if (A.ts && tid == 0) A.ts[b * 16 + 15] += 1;
        if (!up) {
            if (X.on == 1 && A.bo) goto peer;
            return;
        }
        if (tid == 0)
            while (__hip_atomic_load(&g9_hcfn_arrive, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) __builtin_amdgcn_s_sleep(1);
        g9_lsync();   // 5
        HW_TS(3)
        __builtin_amdgcn_buffer_wbinvl1();   // the partials and scb were written by other CUs
        if (sw < NT) {   // column sw: the 12 partials' sum, silu, q8_1; the new inject
            const float * q0 = A.part + (int64_t) sw * A.NL;
            float4 pv[ks];
            float pi[ks], cs = 0.0f;
#pragma unroll
            for (int q = 0; q < ks; ++q) pv[q] = ((const float4 *) (q0 + q * A.ps))[lane];
            if (lane < Q4_HC) {
                cs = A.scb[sw * Q4_HC + lane];
#pragma unroll
                for (int q = 0; q < ks; ++q) pi[q] = q0[q * A.ps + Q4_RK + lane];
            }
            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f}, y[4];
#pragma unroll
            for (int q = 0; q < ks; ++q) { a[0] += pv[q].x; a[1] += pv[q].y; a[2] += pv[q].z; a[3] += pv[q].w; }
#pragma unroll
            for (int k = 0; k < 4; ++k) { const float v = a[k] * (1.0f / (float) Q4_HC); y[k] = v / (1.0f + expf(-v)); }
            hcw_q8(y, yu[sw], lane);
            if (lane < Q4_HC) {
                scu[sw][lane] = cs;
                if (b == 0) {
                    float e = 0.0f;
#pragma unroll
                    for (int q = 0; q < ks; ++q) e += pi[q];
                    e *= 1.0f / (float) Q4_HC;
                    A.inj_new[sw * Q4_HC + lane] = e; ijn[sw][lane] = e;
                }
            }
        }
        g9_lsync();   // 6
        HW_TS(4)
        g9_lsync();   // 7
        if (sw < NT) {
            float a = 0.0f;
#pragma unroll
            for (int k = 0; k < Q4_HC; ++k) a += gs[sw][k][lane];
            a *= 1.0f / (float) Q4_HC;
            A.xo[(int64_t) sw * Q4_E + c] = a;
            hcw_out(a, A.qo + (int64_t) sw * (Q4_E / 32), c, A.yf, A.lpb, A.t0 + sw);
            if (X.on) X.mine[(xsq & 1) * (1 << 17) + HC_OFF + b * HC_CAP + sw * 64 + lane] = __float_as_int(a);
        }
        HW_TS(5)
    }
    if (X.on) {   // k_hcfn's swap of xo and the new injects
        const int o = (xsq & 1) * (1 << 17) + HC_OFF + b * HC_CAP;
        if (b == 0 && tid < NT * Q4_HC) X.mine[o + NT * 64 + tid] = __float_as_int(ijn[tid / Q4_HC][tid % Q4_HC]);
        __threadfence_system(); __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(X.fm + (b * 2 + (xsq & 1)) * HC_FS, xsq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            const unsigned long long t0 = wall_clock64();
            while (__hip_atomic_load(X.fo + (b * 2 + (xsq & 1)) * HC_FS, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - xsq < 0) {
                __builtin_amdgcn_s_sleep(1);
                if (wall_clock64() - t0 > X.lim) { atomicAdd(X.err, 1); break; }
            }
        }
        __syncthreads(); __threadfence_system();
        for (int t = sw; t < X.np; t += 8) {
            const float a = __int_as_float(X.other[o + t * 64 + lane]);
            X.xo[(int64_t) (X.p0 + t) * Q4_E + c] = a;
            hcw_out(a, X.qo + (int64_t) (X.p0 + t) * (Q4_E / 32), c, A.yf, A.lpb, X.p0 + t);
        }
        if (b == 0 && tid < X.np * Q4_HC) X.inj_new[X.p0 * Q4_HC + tid] = __int_as_float(X.other[o + X.np * 64 + tid]);
        if (sw < 4) { HW_TS(6) }
    }
    return;
peer:
    {   // blocks 32 .. 59 hold 28 x 512 lanes: at most 7 columns of 2048 float4 (np <= NT + 1)
        const int f = (b - Q4_E / 64) * 512 + tid, q = Q4_HC * Q4_E / 4;
        if (f < X.np * q) {
            const int pt = X.p0 + f / q, s2 = f % q / (Q4_E / 4), i = f % (Q4_E / 4);
            float4 * y4 = (float4 *) (X.R + ((int64_t) pt * Q4_HC + s2) * Q4_E) + i;
            const float4 ya = *y4, ba = ((const float4 *) (X.bo + (int64_t) pt * Q4_E))[i];
            const float wi = 2.0f * (1.0f / (1.0f + expf(-X.inj[pt * Q4_HC + s2])));
            *y4 = make_float4(ya.x + ba.x * wi, ya.y + ba.y * wi, ya.z + ba.z * wi, ya.w + ba.w * wi);
        }
    }
#undef HW_TS
}

// ---------------------------------------------------------------- k_hcx: the hc mixer of 4 .. 12 columns a card, 64 blocks (G9_HC_X)
// For 9 .. 24 columns cut between the cards (HcCs). k_hcfn did these with 60 blocks of 4 waves, SDWA dots, the up half of all columns on
// 32 blocks and three grid barriers. Here, with k_hcw's two groups of waves a block and its packed dots:
//   waves 4 .. 7 norm one (column, stream) on blocks 0 .. 4 NT - 1 and apply one of the other card's injects on blocks 32 .. 63 |
//   grid barrier | waves 0 .. 3 the down dots of all columns on blocks 0 .. 59, while waves 4 .. 7 load the up weights | grid barrier |
//   every block the partial sums and the up dots of half of the columns (blocks b and b + 32: the same 64 channels, so their weights
//   are read from HBM once and from L2 once) | swap with the other card's block of the same index.
// The vector cache returns loads in order: the first down superblocks are asked for before the first barrier, the rest after the normed
// rows. All 64 compute units must hold a block at once: its own arrival counter (never shared with the 60-block kernels: a
// counter off a multiple of the grid hangs), and every wait has the row split's deadline. Same operations in the same order as k_hcfn.
__device__ unsigned long long g9_hcx_arrive;
constexpr int HXW = 20;   // words of a q8_1 block here: hcw_q8's 16 and the scale, 3 spare (whole float4s)
static __device__ __forceinline__ void hcx_bar(const HcCs & X) {   // the calling thread only: arrive, wait for the launch's other 63
    const unsigned long long a = atomicAdd(&g9_hcx_arrive, 1ull), target = (a / 64 + 1) * 64, t0 = wall_clock64();
    while (__hip_atomic_load(&g9_hcx_arrive, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
        __builtin_amdgcn_s_sleep(1);
        if (wall_clock64() - t0 > X.lim) { atomicAdd(X.err, 1); break; }
    }
}
constexpr int HCX_KB = 14;
template <int NT> __global__ void __launch_bounds__(512) k_hcx(const HcwArgs A, const HcCs X) {
    const int xsq = X.seq.get();
    static_assert(NT >= 4 && NT <= 12, "k_hcx: 4 .. 12 columns");
    constexpr int m = 3, ks = 12, NSB = Q4_E / 64, NI = 3, K = (NT + 1) / 2, YD = 24 * HXW, YU = Q4_RK / 32 * HY;
    const int tid = threadIdx.x, lane = tid % 64, sw = __builtin_amdgcn_readfirstlane(tid / 64), b = blockIdx.x;
    const uint32_t cpf = g9_code_pf<HCX_KB>(b * 512 + tid);
    const unsigned long long ts0 = A.ts ? wall_clock64() : 0;
#define HX_TS(k) if (A.ts && tid % 256 == 0) A.ts[b * 16 + (k)] += wall_clock64() - ts0;
    const bool dn = b < 60;                        // a down block: row group bx, stream s, third p of its superblocks
    const int db = dn ? b : 59, bx = db % 5, by = db / 5, s = by / m, p = by % m, ni = p < 2 ? 3 : 2;
    const int ub = b % 32, uh = b / 32, c = ub * 64 + lane, c0 = uh * K, nc = uh ? NT - K : K;   // up: the block's 64 channels, its columns
    const int nrm = b < NT * Q4_HC ? 1 : 0, pr = b - 32;                                       // own (column, stream) b; the other card's
    const bool peer = X.on == 1 && pr >= 0 && pr < X.np * Q4_HC && A.bo;
    __shared__ __align__(16) uint32_t yl[NT][YD], yu[K][YU];
    __shared__ float red[NT][4][64], gs[K][Q4_HC][64], sh[4], ijn[K][Q4_HC];
    uint32_t bias;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("v_mov_b32 %0, 0x80008000" : "=v"(bias));
#else
    bias = 0x80008000u;
#endif
    // the normed rows of the streams a down block needs: every thread some float4s of them
    constexpr int SH = NT * YD / 4 <= 1024 ? 2 : 3;
    static_assert(NT * YD / 4 <= 512 * SH, "k_hcx: SH float4s a thread");
    auto st_load = [&](uint4 (&v)[SH]) {
#pragma unroll
        for (int h = 0; h < SH; ++h) {
            const int k0 = tid + 512 * h, k = k0 < NT * YD / 4 ? k0 : tid, t = k / (YD / 4), r = k % (YD / 4), bk = r / (HXW / 4), i = bk / 8,
                      j = 8 * (3 * i + p) + bk % 8;   // block j of the stream
            v[h] = ((const uint4 *) (A.yr + (size_t) ((t * Q4_HC + s) * 64 + (j < 64 ? j : 63)) * HXW))[r % (HXW / 4)];
        }
    };
    auto st_put = [&](const uint4 (&v)[SH]) {
#pragma unroll
        for (int h = 0; h < SH; ++h) { const int k = tid + 512 * h; if (k < NT * YD / 4) ((uint4 *) yl[k / (YD / 4)])[k % (YD / 4)] = v[h]; }
    };
    if (sw >= 4) {
        // ================ the norms and the other card's injects, then the up weights and dots
        const int u = tid - 256, us = sw - 4;
        {
            const int n0 = peer ? pr : nrm ? b : 0, ht = n0 / Q4_HC, hs = n0 % Q4_HC;
            float * R = peer ? X.R + (size_t) X.p0 * Q4_HC * Q4_E : A.R;
            const float * bo = peer ? X.bo + (size_t) X.p0 * Q4_E : A.bo ? A.bo : A.R, * ij = peer ? X.inj + X.p0 * Q4_HC : A.inj;
            float4 * x4 = (float4 *) (R + ((int64_t) ht * Q4_HC + hs) * Q4_E) + 2 * u;
            const float4 * w4 = (const float4 *) (A.w + (int64_t) hs * Q4_E) + 2 * u, * b4 = (const float4 *) (bo + (int64_t) ht * Q4_E) + 2 * u;
            const float4 xa = x4[0], xb = x4[1], ba = b4[0], bb = b4[1], wa = w4[0], wb = w4[1];
            const float injs = ij[ht * Q4_HC + hs];
            g9_lsync();   // 1: the loads the first barrier waits for are out, the down weights may follow
            if (nrm || peer) {
                float v[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w}, wv8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
                if (A.bo) {
                    const float wi = 2.0f * (1.0f / (1.0f + expf(-injs)));
#pragma unroll
                    for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
                    x4[0] = make_float4(v[0], v[1], v[2], v[3]); x4[1] = make_float4(v[4], v[5], v[6], v[7]);
                }
                if (nrm) {
                    float ss = 0.0f;
#pragma unroll
                    for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
                    ss = g9_sum64(ss);   // g9_block_sum256 on waves 4 .. 7
                    if (lane == 0) sh[us] = ss;
                    g9_lsync();
                    ss = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) ss += sh[i];
                    const float sc = rsqrtf(ss / Q4_E + A.eps);
                    if (u == 0) A.scb[b] = sc;
                    float amax = 0.0f, y[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) { y[k] = sc * v[k] * wv8[k]; amax = fmaxf(amax, fabsf(y[k])); }
                    amax = fmaxf(amax, g9_dppf<0xB1>(amax)); amax = fmaxf(amax, g9_dppf<0x4E>(amax));   // a q8_1 block: 4 lanes
                    const float d = amax / 127.0f;
                    uint32_t q[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) q[k] = (uint32_t) (amax == 0.0f ? 0 : (int) roundf(y[k] / d)) & 0xFFFFu;
                    uint4 * o = (uint4 *) (A.yr + (size_t) (b * 64 + u / 4) * HXW);
                    o[u % 4] = make_uint4(q[0] | q[2] << 16, q[1] | q[3] << 16, q[4] | q[6] << 16, q[5] | q[7] << 16);
                    if (u % 4 == 0) o[4] = make_uint4(__float_as_uint(q8_h2f(__builtin_bit_cast(uint32_t, make_half2(d, d)) & 0xFFFFu)), 0u, 0u, 0u);
                }
            }
        }
        __threadfence();
        g9_lsync();   // 2: stored
        HX_TS(8)
        if (tid == 256) hcx_bar(X);
        g9_lsync();   // 3: the first grid barrier
        __builtin_amdgcn_buffer_wbinvl1();
        HX_TS(9)
        float xn[K];
        {
            float x[K], sc[K];
            uint4 sv[SH];
#pragma unroll
            for (int q = 0; q < K; ++q) { const int t = c0 + q < NT ? c0 + q : 0; x[q] = A.R[((int64_t) t * Q4_HC + us) * Q4_E + c]; sc[q] = A.scb[t * Q4_HC + us]; }
            const float wc = A.w[(int64_t) us * Q4_E + c];
            st_load(sv);
#pragma unroll
            for (int q = 0; q < K; ++q) xn[q] = sc[q] * x[q] * wc;
            st_put(sv);
        }
        g9_lsync();   // 4: yl
        uint32_t wu[Q4_RK / 64][17];
        {   // plain loads: the other block of the same channels finds them in L2
            const uint8_t * bu = A.Wu + (size_t) (us * (Q4_E / 64) + ub) * A.rgu;
#pragma unroll
            for (int j = 0; j < Q4_RK / 64; ++j) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const q4u4 v = ((const Q4G q4u4 *) (bu + (size_t) j * 17 * 256 + q * 1024))[lane];
                    wu[j][4 * q] = v.x; wu[j][4 * q + 1] = v.y; wu[j][4 * q + 2] = v.z; wu[j][4 * q + 3] = v.w;
                }
                wu[j][16] = ((const Q4G uint32_t *) (bu + (size_t) j * 17 * 256 + 4096))[lane];
            }
        }
        g9_lsync();   // 5: red
        g9_lsync();   // 6: the partials are in memory
        g9_lsync();   // 7: the second grid barrier
        g9_lsync();   // 8: yu
        HX_TS(10)
        {
            float g[K];
#pragma unroll
            for (int q = 0; q < K; ++q) g[q] = 0.0f;
#pragma unroll 1
            for (int j = 0; j < Q4_RK / 64; ++j) {
                hcw_dot<K>(wu[0], yu[0] + j * 2 * HY, YU, bias, g);
#pragma unroll
                for (int q = 0; q + 1 < Q4_RK / 64; ++q)
#pragma unroll
                    for (int i = 0; i < 17; ++i) wu[q][i] = wu[q + 1][i];
            }
#pragma unroll
            for (int q = 0; q < K; ++q) gs[q][us][lane] = xn[q] * (1.0f / (1.0f + expf(-g[q])));
        }
        g9_lsync();   // 9: gs
        HX_TS(11)
    } else {
        // ================ the down half, then the up's input and the sums over the streams
        g9_lsync();   // 1
        const int wl = dn && bx < 4 ? lane : lane & 3;   // the 5th row group holds 4 rows (blocks past 59: not used)
        uint32_t wv[NI][17];
        const uint8_t * base = A.Wd + (size_t) bx * A.rg + (size_t) (s * NSB + p * 4 + sw) * 17 * 256;
        q8v4_load(base, wl, wv[0]);
        if (nrm) g9_lsync();   // the norm's sum
        g9_code_pf_done(cpf);
        g9_lsync();   // 2
        g9_lsync();   // 3
        __builtin_amdgcn_buffer_wbinvl1();
        uint4 sv[SH];
        st_load(sv);
#pragma unroll
        for (int i = 1; i < NI; ++i) q8v4_load(base + (size_t) ((i < ni ? i : ni - 1) * 4 * m) * 17 * 256, i < ni ? wl : lane & 3, wv[i]);
        st_put(sv);
        g9_lsync();   // 4
        HX_TS(0)
        if (dn) {
            float acc[NT];
#pragma unroll
            for (int q = 0; q < NT; ++q) acc[q] = 0.0f;
#pragma unroll 1
            for (int i = 0; i < ni; ++i) {
                hcw_dot<NT, HXW>(wv[0], yl[0] + (i * 8 + sw * 2) * HXW, YD, bias, acc);
#pragma unroll
                for (int q = 0; q + 1 < NI; ++q)
#pragma unroll
                    for (int k = 0; k < 17; ++k) wv[q][k] = wv[q + 1][k];
            }
#pragma unroll
            for (int q = 0; q < NT; ++q) red[q][sw][lane] = acc[q];
        }
        g9_lsync();   // 5
        HX_TS(1)
        {
            const int row = bx * 64 + lane;
            if (dn && row < A.NL)
#pragma unroll
                for (int t = sw; t < NT; t += 4) A.part[by * A.ps + (int64_t) t * A.NL + row] = ((red[t][0][lane] + red[t][1][lane]) + red[t][2][lane]) + red[t][3][lane];
        }
        __threadfence();
        g9_lsync();   // 6
        HX_TS(2)
        if (A.ts && tid == 0) A.ts[b * 16 + 15] += 1;
        if (tid == 0) hcx_bar(X);
        g9_lsync();   // 7
        HX_TS(3)
        __builtin_amdgcn_buffer_wbinvl1();   // the partials were written by other CUs
#pragma unroll
        for (int h = 0; h < (K + 3) / 4; ++h) if (const int cq = sw + 4 * h; cq < nc) {   // column c0 + cq: the 12 partials' sum, silu, q8_1; the new inject
            const int t = c0 + cq;
            const float * q0 = A.part + (int64_t) t * A.NL;
            float4 pv[ks];
            float pi[ks];
#pragma unroll
            for (int q = 0; q < ks; ++q) pv[q] = ((const float4 *) (q0 + q * A.ps))[lane];
            if (ub == 0 && lane < Q4_HC)
#pragma unroll
                for (int q = 0; q < ks; ++q) pi[q] = q0[q * A.ps + Q4_RK + lane];
            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f}, y[4];
#pragma unroll
            for (int q = 0; q < ks; ++q) { a[0] += pv[q].x; a[1] += pv[q].y; a[2] += pv[q].z; a[3] += pv[q].w; }
#pragma unroll
            for (int k = 0; k < 4; ++k) { const float v = a[k] * (1.0f / (float) Q4_HC); y[k] = v / (1.0f + expf(-v)); }
            hcw_q8(y, yu[cq], lane);
            if (ub == 0 && lane < Q4_HC) {
                float e = 0.0f;
#pragma unroll
                for (int q = 0; q < ks; ++q) e += pi[q];
                e *= 1.0f / (float) Q4_HC;
                A.inj_new[t * Q4_HC + lane] = e; ijn[cq][lane] = e;
            }
        }
        g9_lsync();   // 8
        HX_TS(4)
        g9_lsync();   // 9
#pragma unroll
        for (int h = 0; h < (K + 3) / 4; ++h) if (const int cq = sw + 4 * h; cq < nc) {
            const int t = c0 + cq;
            float a = 0.0f;
#pragma unroll
            for (int k = 0; k < Q4_HC; ++k) a += gs[cq][k][lane];
            a *= 1.0f / (float) Q4_HC;
            A.xo[(int64_t) t * Q4_E + c] = a;
            hcw_out(a, A.qo + (int64_t) t * (Q4_E / 32), c, A.yf, A.lpb, A.t0 + t);
            X.mine[(xsq & 1) * (1 << 17) + HC_OFF + b * HC_CAP + cq * 64 + lane] = __float_as_int(a);
        }
        HX_TS(5)
    }
    {   // the swap: this block's columns against the other card's block b (its half of X.np columns)
        const int o = (xsq & 1) * (1 << 17) + HC_OFF + b * HC_CAP, Kp = (X.np + 1) / 2, p1 = uh * Kp, np = uh ? X.np - Kp : Kp;
        if (ub == 0 && tid < nc * Q4_HC) X.mine[o + 512 + tid] = __float_as_int(ijn[tid / Q4_HC][tid % Q4_HC]);
        __threadfence_system(); __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(X.fm + (b * 2 + (xsq & 1)) * HC_FS, xsq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            const unsigned long long t0 = wall_clock64();
            while (__hip_atomic_load(X.fo + (b * 2 + (xsq & 1)) * HC_FS, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - xsq < 0) {
                __builtin_amdgcn_s_sleep(1);
                if (wall_clock64() - t0 > X.lim) { atomicAdd(X.err, 1); break; }
            }
        }
        __syncthreads(); __threadfence_system();
        if (sw < np) {
            const int t = X.p0 + p1 + sw;
            const float a = __int_as_float(X.other[o + sw * 64 + lane]);
            X.xo[(int64_t) t * Q4_E + c] = a;
            hcw_out(a, X.qo + (int64_t) t * (Q4_E / 32), c, A.yf, A.lpb, t);
        }
        if (ub == 0 && tid < np * Q4_HC) X.inj_new[(X.p0 + p1) * Q4_HC + tid] = __int_as_float(X.other[o + 512 + tid]);
        if (sw < 4) { HX_TS(6) }
    }
#undef HX_TS
}
