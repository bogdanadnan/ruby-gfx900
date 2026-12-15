// Two-card row split (G9_RSPLIT=a,b), included by qwen35.hip after tsplit.inc (inside namespace g9).
//
// Two ranks as in tsplit.inc, but every matrix is cut by its OUTPUT rows and the halves are exchanged whole: each number is
// computed by one card with the one-card arithmetic, so the result is the one-card result bit for bit. Cut so far: the
// trunk's routed experts (most of the weights); everything else is mirrored.
//
// k_ffn is a layer's router, routed + shared experts and their sum in one launch (the arithmetic of k_q4_router, k_q4_gu
// and k_q4_down), with both exchanges inside: 60 blocks of 8 waves that pass grid barriers together, so all must be
// resident at once (one block a CU; a block that cannot start would keep the others waiting: every wait has a deadline).

namespace rs {
constexpr int BT = 512, NE = 256, KX = 8, FF = 512, FS = TS_FS;
struct FfnArgs {
    const float * Wr, * ws; const uint8_t * Wg, * Wu, * Wd, * Sg, * Su, * Sd;
    size_t gm, gr, dm, dr, sgr, sdr;        // matrix and row-group bytes: gate / up, down, shared gate, shared down
    const float * x; const block_q8_1 * y; float * lg; int * ids; float * wts, * sg; block_q8_1 * hq, * shq; float * out;
    unsigned * bar; int card, two;          // two: rows split over 2 cards
    int dcol;                               // G9_RS_FFN_COL: the routed down cut by columns (this card's 256 channels, all rows)
    int ord;                                // G9_RS_ORD: more than one column, repeats of an expert side by side, plain loads
    int * mine; const int * other; int * fm; const int * fo; int * err; unsigned long long lim; float scale;
    unsigned long long * ts;                // G9_FFN_TS: per-block phase ticks (debug), null: off
    float * shx; unsigned * shf;            // one column: the shared expert's down rows, computed by idle blocks, and their flags
};
#define RS_TS(ph) if (A.ts && threadIdx.x == 0) { const unsigned long long n_ = wall_clock64(); A.ts[blockIdx.x * 16 + (ph)] += n_ - tp_; tp_ = n_; }
__device__ __forceinline__ void gbar(const FfnArgs & A, unsigned gen) {
    unsigned * c = A.bar;
    __threadfence(); __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(c, 1u);
        const unsigned long long t0 = wall_clock64();   // a block that never starts (grid not resident at once) must not hang the card
        while ((int) (__hip_atomic_load(c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - gen * gridDim.x) < 0) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > A.lim) { atomicAdd(A.err, 1); break; }
        }
    }
    __syncthreads();
    __builtin_amdgcn_buffer_wbinvl1();
}
// this block's n ints at src (LDS) to the other card's block with the same index, and its ints back into src
__device__ __forceinline__ void xswap(const FfnArgs & A, int * src, int n, int cap, int seq, int sp = -1) {
    const int b = blockIdx.x, o = (seq & 1) * (1 << 17) + b * cap;
    for (int i = threadIdx.x; i < n; i += BT) A.mine[o + i] = src[i];
    __threadfence_system(); __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_store(A.fm + (b * 2 + (seq & 1)) * FS, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const unsigned long long t0 = wall_clock64();
        while (__hip_atomic_load(A.fo + (b * 2 + (seq & 1)) * FS, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq < 0) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > A.lim) { atomicAdd(A.err, 1); break; }
        }
        if (A.ts && sp >= 0) A.ts[b * 16 + sp] += wall_clock64() - t0;
    }
    __syncthreads(); __threadfence_system();
    for (int i = threadIdx.x; i < n; i += BT) src[i] = A.other[o + i];
    __syncthreads();
}
constexpr int MR = 12;   // most rounds (items a block) of a phase

// v4_words, or with tl plain loads that stay in L2 (more than one column: the items of an expert that several columns
// picked run side by side, so the later reads of its words hit L2 instead of HBM)
template <int W>
static __device__ __forceinline__ void v4_words_tl(const uint8_t * __restrict__ sb, int lane, uint32_t (&w)[W], bool tl) {
    if (!tl) { v4_words<W>(sb, lane, w); return; }
    constexpr int Q = W / 4;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const q4u4 v = ((const Q4G q4u4 *) (sb + q * 1024))[lane];
        w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int k = 4 * Q; k < W; ++k) w[k] = ((const Q4G uint32_t *) (sb + Q * 1024 + (k - 4 * Q) * 256))[lane];
}

// gfx900: a cold instruction cache line costs about 0.25 us, and straight-line code runs once a launch, so k_ffn was bound
// by instruction fetch (the emulated sdot4 makes a K-quant superblock ~600 instructions). kq_sb_r is kq_sb for Q4_K / Q5_K
// with the same arithmetic in the same order: the words are still loaded at once, but the 8 sub-blocks run 2 a trip through
// one copy of the code, the next trip's qs words moved into place (24 v_mov a trip).
template <ggml_type T>
static __device__ __forceinline__ void kq_sb_r(const uint8_t * __restrict__ sb, int lane, const int * __restrict__ yb, const int * __restrict__ ysum,
                                               float & acc, bool tl = false) {
    constexpr bool q5 = T == GGML_TYPE_Q5_K;
    constexpr int W = Q4K<T>::W, QS = q5 ? 12 : 4, SC = 4;   // first qs word; scale bytes
    uint32_t w[W];
    v4_words_tl<W>(sb, lane, w, tl);
    const float d = q8_h2f(w[0] & 0xFFFFu), dmin = q8_h2f(w[0] >> 16);
    uint32_t scp[2] = {0u, 0u}, mp[2] = {0u, 0u};   // q4k_blk's (sc, m) of sub-block ib in byte ib % 4 of word ib / 4
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t sc, m;
        if (ib < 4) { sc = q4rd8(w, SC + ib) & 63; m = q4rd8(w, SC + ib + 4) & 63; }
        else {
            sc = (q4rd8(w, SC + ib + 4) & 0xF) | ((q4rd8(w, SC + ib - 4) >> 6) << 4);
            m = (q4rd8(w, SC + ib + 4) >> 4) | ((q4rd8(w, SC + ib) >> 6) << 4);
        }
        scp[ib / 4] |= sc << (8 * (ib % 4)); mp[ib / 4] |= m << (8 * (ib % 4));
    }
    float sd = 0.0f, sm = 0.0f;
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const uint32_t scw = j < 2 ? scp[0] : scp[1], mw = j < 2 ? mp[0] : mp[1];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ib = 2 * j + sub, sh = 16 * (j & 1) + 8 * sub;
            const int sc = (int) ((scw >> sh) & 0xFFu), m = (int) ((mw >> sh) & 0xFFu);
            const int * y = yb + ib * 9;
            int dot = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t q = (w[QS + k] >> (4 * sub)) & 0x0F0F0F0Fu;
                if constexpr (q5) q |= ((w[4 + k] >> ib) & 0x01010101u) << 4;
                dot = g9_sdot4((int) q, y[1 + k], dot, false);
            }
            const float d8 = q8_h2f((uint32_t) y[0] & 0xFFFFu);
            sd += d8 * (float) (dot * sc);
            sm += d8 * (float) (ysum[ib] * m);
        }
#pragma unroll
        for (int k = 0; k < 24; ++k) w[QS + k] = w[QS + 8 + k];
    }
    acc += d * sd - dmin * sm;
}
// q6k_blk<53, 0> rolled the same way: one Q6_K block in w (ql @0, qh @128, int8 scales @192, d @208), the same arithmetic in
// the same order. Trip j runs sub-blocks 2j, 2j + 1: ql words 0..15 (low nibbles on even trips, high on odd), qh words
// 32..39 (bits 4 (j & 1) + 2 s), scale word 48; the scale words move down one a trip, ql / qh by 16 / 8 after the odd ones.
// Unrolled, the down of a Q6_K layer made k_ffn 47 KB (over the 32 KB instruction cache) and spilled.
static __device__ __forceinline__ float q6k_blk_r(uint32_t (&w)[53], const int * __restrict__ yb, const int * __restrict__ ys16) {
    const float d = q8_h2f(w[52] & 0xFFFFu);
    float sf = 0.0f;
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int ns = 4 * (j & 1);
        const uint32_t scw = w[48];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int ib = 2 * j + s;
            const int * y = yb + ib * 9;
            const float d8 = q8_h2f((uint32_t) y[0] & 0xFFFFu);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int dot = 0;
#pragma unroll
                for (int k = 4 * h; k < 4 * h + 4; ++k) {
                    const uint32_t q = ((w[8 * s + k] >> ns) & 0x0F0F0F0Fu) | (((w[32 + k] >> (ns + 2 * s)) & 0x03030303u) << 4);
                    dot = g9_sdot4((int) q, y[1 + k], dot, false);
                }
                const int sc = (int) (int8_t) ((scw >> (8 * (2 * s + h))) & 0xFFu);
                sf += d8 * (float) ((dot - 32 * ys16[2 * ib + h]) * sc);
            }
        }
        w[48] = w[49]; w[49] = w[50]; w[50] = w[51];
        if (j & 1) {
#pragma unroll
            for (int k = 0; k < 16; ++k) w[k] = w[16 + k];
#pragma unroll
            for (int k = 0; k < 8; ++k) w[32 + k] = w[40 + k];
        }
    }
    return d * sf;
}
// k_ffn's first two phases, shared with k_ffm
static __device__ __forceinline__ void ffn_router(const FfnArgs & A, int C) {
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64, G = gridDim.x, b = blockIdx.x;
    // ---- router logits: a wave a row, all columns (the weights read once)
    for (int n = b * 8 + wave; n < NE + 1; n += 8 * G) {
        const float4 * w4 = (const float4 *) (n < NE ? A.Wr + (size_t) n * Q4_E : A.ws);
        float4 a4[Q4_E / 256];
#pragma unroll
        for (int k = 0; k < Q4_E / 256; ++k) a4[k] = w4[k * 64 + lane];
        float4 b4[Q4_E / 256], c4[Q4_E / 256];
#pragma unroll
        for (int k = 0; k < Q4_E / 256; ++k) b4[k] = ((const float4 *) A.x)[k * 64 + lane];
        for (int t = 0; t < C; ++t) {
            if (t + 1 < C) {   // the next column's x, in flight during this column's sum
                const float4 * x4 = (const float4 *) (A.x + (size_t) (t + 1) * Q4_E);
#pragma unroll
                for (int k = 0; k < Q4_E / 256; ++k) c4[k] = x4[k * 64 + lane];
            }
            float a = 0.0f;
#pragma unroll
            for (int k = 0; k < Q4_E / 256; ++k) { a += a4[k].x * b4[k].x; a += a4[k].y * b4[k].y; a += a4[k].z * b4[k].z; a += a4[k].w * b4[k].w; }
            a = g9_sum64(a);
#pragma unroll
            for (int k = 0; k < Q4_E / 256; ++k) b4[k] = c4[k];
            if (lane == 0) { if (n < NE) A.lg[t * NE + n] = a; else A.sg[t] = 1.0f / (1.0f + expf(-a)); }
        }
    }
}
static __device__ __forceinline__ void ffn_route(const FfnArgs & A, int C) {
    const int tid = threadIdx.x, wave = tid / 64, b = blockIdx.x;
    // ---- route: block t picks column t's experts (k_q4_router's selection)
    if (b < C) {
        __shared__ float sh[12], pv[256];   // sh: 4 maxima, then g9_block_sum256's 8 (every wave writes one)
        const int t = b, e = tid;
        const float l = e < NE ? A.lg[t * NE + e] : -INFINITY;
        if (wave < 4) sh[wave] = g9_max64(l);   // block_max<256>
        g9_lsync();
        const float mx = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3])), ex = e < NE ? expf(l - mx) : 0.0f, p = ex * (1.0f / g9_block_sum256(ex, sh + 4));
        if (e < 256) pv[e] = p;
        g9_lsync();
        if (e < 64) {
            float kv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) kv[j] = pv[e + 64 * j];
            int myid = 0; float myw = 0.0f, s = 0.0f;
#pragma unroll 1
            for (int k = 0; k < KX; ++k) {
                float bv = kv[0]; int bj = 0;
#pragma unroll
                for (int j = 1; j < 4; ++j) if (kv[j] > bv) { bv = kv[j]; bj = j; }
                const float m = g9_max64(bv);
                int bi = 0x7fffffff;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned long long msk = __ballot(bv == m && bj == j);
                    if (msk) { const int ln = __ffsll((long long) msk) - 1; bi = ln + 64 * j; if (e == ln) kv[j] = -INFINITY; break; }
                }
                if (e == k) { myid = bi; myw = m; }
                s += m;
            }
            if (e < KX) { A.ids[t * KX + e] = myid; A.wts[t * KX + e] = myw / fmaxf(s, 6.103515625e-5f) * A.scale; }
        }
    }
}
template <ggml_type TG, ggml_type TD>
__global__ void __launch_bounds__(BT) k_ffn(FfnArgs A, int C, unsigned gen, int seq) {
    const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64, G = gridDim.x, b = blockIdx.x;
    const uint32_t cpf = g9_code_pf<28>(b * 64 + tid);
    unsigned long long tp_ = A.ts && tid == 0 ? wall_clock64() : 0;
    const unsigned tok = gen;   // this launch's flag value (gen grows by 3 a launch)
    ffn_router(A, C);
    g9_code_pf_done(cpf);
    RS_TS(0)
    gbar(A, gen++);
    RS_TS(1)
    ffn_route(A, C);
    RS_TS(2)
    gbar(A, gen++);
    RS_TS(3)
    // ---- gate + up: items (expert row z of 9 C, row group), 8 waves each (k_q4_gu's body)
    const int nrg = A.two ? FF / 128 : FF / 64, r0 = A.two ? A.card * nrg : 0;
    const int nz = C * KX, nit = (nz + C) * nrg;
    {
        __shared__ int yi[Q4_E / 32 * 9], ysum[Q4_E / 32], ys16[Q4_E / 16];
        __shared__ float rg[8][64], ru[8][64];
        __shared__ int lh[MR * 18];
        // more than one column: the routed rows z in expert order (ties by z), so the items of an expert that several
        // columns picked run in the same round and its words, loaded plainly (tl), come from L2 after the first read.
        // Each item's sums are unchanged (the rows only move between blocks).
        __shared__ int zo[16 * KX], sid[16 * KX];
        const bool tl = C > 1 && A.ord;
        if (tl) {
            for (int z = tid; z < nz; z += BT) sid[z] = A.ids[z];
            __syncthreads();
            for (int z = tid; z < nz; z += BT) {
                const int e = sid[z];
                int rk = 0;
                for (int q = 0; q < nz; ++q) { const int f = sid[q]; rk += f < e || (f == e && q < z); }
                zo[rk] = z;
            }
            __syncthreads();
        }
        auto zof = [&](int zi) { return tl && zi < nz ? zo[zi] : zi; };
        int lt = -1, nr = 0;
        for (int i = b; i < nit; i += G, ++nr) {
            const int z = zof(i / nrg), r = r0 + i % nrg;
            const bool shx = z >= nz;
            const int t = shx ? z - nz : z / KX;
            if (t != lt) { __syncthreads(); q4_yload(A.y + (size_t) t * (Q4_E / 32), Q4_E / 32, yi, ysum, ys16); lt = t; }
            if (nr == 0) { RS_TS(10) }
            float ag = 0.0f, au = 0.0f;
            if (wave < 8) {
                if (TG == GGML_TYPE_Q8_0 || shx) {
                    const uint8_t * wg = shx ? A.Sg + (size_t) r * A.sgr : A.Wg + (size_t) A.ids[z] * A.gm + (size_t) r * A.gr;
                    const uint8_t * wu = shx ? A.Su + (size_t) r * A.sgr : A.Wu + (size_t) A.ids[z] * A.gm + (size_t) r * A.gr;
#pragma unroll 1   // rolled: straight-line code that runs once a launch is bound by instruction fetch on gfx900
                    for (int q = 0; q < Q4_E / 512; ++q) {
                        const int sb = wave + 8 * q;
                        uint32_t wv[17], wx[17];
                        v4_words_tl<17>(wg + (size_t) sb * 17 * 256, lane, wv, tl); v4_words_tl<17>(wu + (size_t) sb * 17 * 256, lane, wx, tl);
                        q8v4_dot(wv, yi + sb * 2 * 9, ag); q8v4_dot(wx, yi + sb * 2 * 9, au);
                    }
                } else if constexpr (TG != GGML_TYPE_Q8_0) {
                    constexpr int W = Q4K<TG>::W, GG = Q4K<TG>::G;
                    const size_t off = (size_t) A.ids[z] * A.gm + (size_t) r * A.gr;
                    for (int sb = wave; sb < Q4_E / (256 * GG); sb += 8) {
#pragma unroll 1   // gate then up through the same code (instruction fetch, see above); each sum as before
                        for (int m2 = 0; m2 < 2; ++m2) {
                            float a = m2 ? au : ag;
                            kq_sb_r<TG>((m2 ? A.Wu : A.Wg) + off + (size_t) sb * W * 256, lane, yi + sb * 8 * GG * 9, ysum + sb * 8 * GG, a, tl);
                            if (m2) au = a; else ag = a;
                        }
                    }
                }
                rg[wave][lane] = ag; ru[wave][lane] = au;
            }
            __syncthreads();
            if (nr == 0) { RS_TS(11) }
            if (wave == 0) {
                float g = 0.0f, u = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) { g += rg[k][lane]; u += ru[k][lane]; }
                q8_1_store_f((g / (1.0f + expf(-g))) * u, (block_q8_1 *) (lh + nr * 18), lane);
            }
            __syncthreads();
        }
        auto put = [&](int rr) {   // the items' q8_1 blocks to VRAM; rr: their first row group (mine, then the other card's)
            for (int k = tid; k < nr * 18; k += BT) {
                const int i = b + (k / 18) * G, z = zof(i / nrg), r = rr + i % nrg;
                int * d = (int *) (z >= nz ? A.shq + (size_t) (z - nz) * (FF / 32) : A.hq + (size_t) z * (FF / 32)) + r * 18;
                d[k % 18] = lh[k];
            }
        };
        RS_TS(4)
        put(r0);
        if (A.two) { if (nr && !A.dcol) { xswap(A, lh, nr * 18, 256, seq, 12); put(nrg - r0); } ++seq; }   // dcol: the down needs only this card's half
        RS_TS(5)
    }
    gbar(A, gen++);
    RS_TS(6)
    // ---- down: items (column, row group), a wave an expert + the shared one (k_q4_down's body)
    {
        constexpr int NB = FF / 32;
        __shared__ int yi[KX * NB * 9], ysum[KX * NB], ys16[KX * NB * 2];
        __shared__ float dn[8][64];
        __shared__ float lo[MR * 64], lo2[MR * 64];
        // dcol: every row group, K = this card's half of the hidden (q8_1 blocks bo .. bo + nbl of each row; shared expert
        // q8v4 superblocks s0b .. s1b of its whole matrix)
        const bool dc = A.two && A.dcol;
        const int nbl = dc ? NB / 2 : NB, bo = dc ? A.card * (NB / 2) : 0;
        const int s0b = dc ? A.card * (FF / 128) : 0, s1b = s0b + (dc ? FF / 128 : FF / 64);
        const int ng = dc ? Q4_E / 64 : A.two ? Q4_E / 128 : Q4_E / 64, g0 = A.two && !dc ? A.card * ng : 0, k = wave;
        // more than one column: items row group major (the same rows of every column side by side: an expert that several
        // columns picked, and the shared expert, are read once from HBM and then from L2, with plain loads, tld)
        const bool tld = C > 1 && A.ord;
        auto it_t = [&](int i) { return tld ? i % C : i / ng; };
        auto it_r = [&](int i) { return tld ? i / C : i % ng; };
        // one column: blocks with no routed item compute the shared expert's rows (item i in block G - 1 - i) at the same time
        const bool hlp = A.shx && C * ng * 2 <= G;
        if (hlp && b >= G - C * ng) {
            const int i = G - 1 - b, t = i / ng, r = g0 + i % ng;
            if (wave == 0) {
                const uint8_t * base = A.Sd + (size_t) r * A.sdr;
                const int * yb = (const int *) (A.shq + (size_t) t * NB);
                float a = 0.0f;
#pragma unroll 1
                for (int sb = s0b; sb < s1b; sb += 2) {
                    uint32_t wv[17], wx[17];
                    q8v4_load(base + (size_t) sb * 17 * 256, lane, wv); q8v4_load(base + (size_t) (sb + 1) * 17 * 256, lane, wx);
                    q8v4_dot(wv, yb + sb * 2 * 9, a); q8v4_dot(wx, yb + (sb + 1) * 2 * 9, a);
                }
                A.shx[i * 64 + lane] = a;
                __threadfence();
                if (lane == 0) __hip_atomic_store(A.shf + i, tok, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        int nr = 0, lt = -1;
        for (int i = b; i < C * ng; i += G, ++nr) {
            const int t = it_t(i), r = g0 + it_r(i);
            if (t != lt) {
                __syncthreads();
                const int * s0 = (const int *) (A.hq + (size_t) t * KX * NB);
                for (int q = tid; q < KX * nbl * 9; q += BT) { const int kk = q / (nbl * 9), j = q % (nbl * 9); yi[q] = s0[(kk * NB + bo) * 9 + j]; }
                __syncthreads();
                for (int q = tid; q < KX * nbl; q += BT) {
                    int l0 = 0, h0 = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) { l0 = g9_sdot4(0x01010101, yi[q * 9 + 1 + j], l0, false); h0 = g9_sdot4(0x01010101, yi[q * 9 + 5 + j], h0, false); }
                    ysum[q] = l0 + h0; ys16[2 * q] = l0; ys16[2 * q + 1] = h0;
                }
                __syncthreads();
                lt = t;
            }
            if (nr == 0) { RS_TS(14) }
            float a = 0.0f;
            const int * yb = yi + k * nbl * 9;
            if (TD == GGML_TYPE_Q8_0) {
                const uint8_t * base = A.Wd + (size_t) A.ids[t * KX + k] * A.dm + (size_t) r * A.dr;
#pragma unroll 1
                for (int sb = 0; sb < nbl / 2; sb += 2) {
                    uint32_t wv[17], wx[17];
                    v4_words_tl<17>(base + (size_t) sb * 17 * 256, lane, wv, tld); v4_words_tl<17>(base + (size_t) (sb + 1) * 17 * 256, lane, wx, tld);
                    q8v4_dot(wv, yb + sb * 2 * 9, a); q8v4_dot(wx, yb + (sb + 1) * 2 * 9, a);
                }
            } else if constexpr (TD != GGML_TYPE_Q8_0) {
                constexpr int W = Q4K<TD>::W, GG = Q4K<TD>::G;
                const uint8_t * base = A.Wd + (size_t) A.ids[t * KX + k] * A.dm + (size_t) r * A.dr;
                if constexpr (TD == GGML_TYPE_Q6_K) {
                    // dc: one ggml block a row, v4's tail layout (a word every 256 bytes). Else the row's one v4 superblock
                    // (FF = 512: 2 blocks, 105 words, the second from byte 210), a block a trip: quads 13 bk .. + 12 and
                    // one more word, the second block moved 2 bytes down (q4rd32's alignbyte), so both blocks run
                    // through one copy of q6k_blk_r and a gets block 0 then block 1, as kq_sb added them
                    static_assert(FF == 512 && W == 105, "one v4 Q6_K superblock a row");
                    const int nbk = dc ? 1 : 2;
#pragma unroll 1
                    for (int bk = 0; bk < nbk; ++bk) {
                        uint32_t w6[53];
                        if (dc) {
                            if (tld) {
#pragma unroll
                                for (int q = 0; q < 53; ++q) w6[q] = ((const Q4G uint32_t *) (base + q * 256))[lane];
                            } else {
#pragma unroll
                                for (int q = 0; q < 53; ++q) w6[q] = __builtin_nontemporal_load((const Q4G uint32_t *) (base + q * 256) + lane);
                            }
                        } else {
                            const uint8_t * s6 = base + (size_t) bk * 13 * 1024;
#pragma unroll
                            for (int q = 0; q < 13; ++q) {
                                const q4u4 v = __builtin_nontemporal_load((const Q4G q4u4 *) (s6 + q * 1024) + lane);
                                w6[4 * q] = v.x; w6[4 * q + 1] = v.y; w6[4 * q + 2] = v.z; w6[4 * q + 3] = v.w;
                            }
                            // word 52 of block 0 is quad 13's first; word 104 (block 1's last) is v4's tail word
                            w6[52] = __builtin_nontemporal_load(bk ? (const Q4G uint32_t *) (base + 26 * 1024) + lane
                                                                   : (const Q4G uint32_t *) (base + 13 * 1024) + 4 * lane);
                            if (bk) {
#pragma unroll
                                for (int q = 0; q < 53; ++q) w6[q] = __builtin_amdgcn_alignbyte(q < 52 ? w6[q + 1] : 0u, w6[q], 2);
                            }
                        }
                        a += q6k_blk_r(w6, yb + bk * 8 * 9, ys16 + 2 * k * nbl + 16 * bk);
                    }
                } else {
#pragma unroll 1
                    for (int sb = 0; sb < nbl / 8; ++sb) kq_sb_r<TD>(base + (size_t) sb * W * 256, lane, yb + sb * 8 * 9, ysum + k * nbl + sb * 8, a, tld);
                }
            }
            dn[k][lane] = a;
            __syncthreads();
            if (k == 0) {
                float s = 0.0f;
                for (int j = 0; j < KX; ++j) s += A.wts[t * KX + j] * dn[j][lane];
                lo[nr * 64 + lane] = s;
            }
            __syncthreads();
        }
        RS_TS(7)
        if (hlp) {   // the helper's rows (nr is 0 or 1 here)
            if (nr && tid == 0) {
                const unsigned long long t0 = wall_clock64();
                while ((int) (__hip_atomic_load(A.shf + b, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) - tok) < 0) {
                    __builtin_amdgcn_s_sleep(1);
                    if (wall_clock64() - t0 > A.lim) { atomicAdd(A.err, 1); break; }
                }
            }
            __syncthreads();
            if (nr && wave == 0) lo[lane] += __hip_atomic_load(A.shx + b * 64 + lane, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) * A.sg[b / ng];
        }
        // dcol: the shared expert's 4 superblocks (this card's half) of item j on waves 4 (j % 2) .. + 3, two items a pass,
        // the 4 partials added in superblock order
        else if (dc) {
            __shared__ float shp[2][4][64];
            for (int j0 = 0; j0 < nr; j0 += 2) {
                const int j = j0 + wave / 4, q = wave % 4;
                if (j < nr) {
                    const int i = b + j * G, t = it_t(i), r = it_r(i), sb = s0b + q;
                    uint32_t wv[17];
                    v4_words_tl<17>(A.Sd + (size_t) r * A.sdr + (size_t) sb * 17 * 256, lane, wv, tld);
                    float a = 0.0f;
                    q8v4_dot(wv, (const int *) (A.shq + (size_t) t * NB) + sb * 2 * 9, a);
                    shp[wave / 4][q][lane] = a;
                }
                __syncthreads();
                if (wave < 2 && j0 + wave < nr) {
                    const int jj = j0 + wave, t = it_t(b + jj * G);
                    lo[jj * 64 + lane] += (((shp[wave][0][lane] + shp[wave][1][lane]) + shp[wave][2][lane]) + shp[wave][3][lane]) * A.sg[t];
                }
                __syncthreads();
            }
        }
        // the shared expert: item j of this block in wave j % 8, all at once
        else for (int j = wave; j < nr; j += 8) {
            const int i = b + j * G, t = it_t(i), r = g0 + it_r(i);
            const uint8_t * base = A.Sd + (size_t) r * A.sdr;
            const int * yb = (const int *) (A.shq + (size_t) t * NB);
            float a = 0.0f;
#pragma unroll 1
            for (int sb = s0b; sb < s1b; sb += 2) {
                uint32_t wv[17], wx[17];
                q8v4_load(base + (size_t) sb * 17 * 256, lane, wv); q8v4_load(base + (size_t) (sb + 1) * 17 * 256, lane, wx);
                q8v4_dot(wv, yb + sb * 2 * 9, a); q8v4_dot(wx, yb + (sb + 1) * 2 * 9, a);
            }
            lo[j * 64 + lane] += a * A.sg[t];
        }
        __syncthreads();
        RS_TS(8)
        auto put = [&](int gg) { for (int q = tid; q < nr * 64; q += BT) { const int i = b + (q / 64) * G; A.out[(size_t) it_t(i) * Q4_E + (gg + it_r(i)) * 64 + q % 64] = lo[q]; } };
        if (dc) {   // the other card's partial of the same rows; own + other (commutative: both cards get the same floats)
            if (nr) {
                for (int q = tid; q < nr * 64; q += BT) lo2[q] = lo[q];
                xswap(A, (int *) lo, nr * 64, 1024, seq, 13);
                for (int q = tid; q < nr * 64; q += BT) { const int i = b + (q / 64) * G; A.out[(size_t) it_t(i) * Q4_E + it_r(i) * 64 + q % 64] = lo2[q] + lo[q]; }
            }
            ++seq;
        } else {
            put(g0);
            if (A.two) { if (nr) { xswap(A, (int *) lo, nr * 64, 1024, seq, 13); put(ng - g0); } ++seq; }
        }
        RS_TS(9)
        if (A.ts && tid == 0) A.ts[b * 16 + 15] += 1;
        if (A.ts && b == 0 && tid == 0) {   // debug: distinct routed experts of this launch's columns (after the timed phases)
            int nd = 0;
            for (int z = 0; z < C * KX; ++z) { bool f = true; for (int q = 0; q < z; ++q) if (A.ids[q] == A.ids[z]) { f = false; break; } nd += f; }
            A.ts[60 * 16] += nd;
        }
    }
}

// ---------------------------------------------------------------- k_ffm: k_ffn for several columns, an expert read once (G9_RS_FFM)
// Columns of a pass often pick the same experts (5 columns: 40 slots, about 22 experts). k_ffn ran every slot on its own: the
// weights came from L2 but were loaded and unpacked again. Here the slots are grouped by expert into chunks of at most
// FM columns: gate + up items are (chunk, row group), the down's units (chunk, row group) on single waves, each loading and
// unpacking its weights once and running the dots of all the chunk's columns (packed 16-bit, g9_dot.h). The activations are
// staged as records in VRAM that the waves read into scalar registers, so no phase waits for an LDS staging. The slots'
// down values go to VRAM; after a fourth grid barrier a wave an output row group sums them in k_ffn's order and swaps the
// halves. Column-cut down only (dcol). Every number is computed with k_ffn's operations in k_ffn's order.
#ifndef G9_FFM_M
#define G9_FFM_M 3
#endif
constexpr int FFM_KB = 16;   // g9_code_pf: no more than the kernel's code
constexpr int FM = G9_FFM_M, YR = 20, FMC = 16 * KX + 16;   // columns a chunk; record words; most chunks
struct FfmBuf { uint32_t * yp, * hp, * sp; float * dn, * sd; };   // records of x [C][64], routed hidden [C KX][8], shared hidden [C][8]; down values [C KX][E], [C][E]
typedef uint32_t fm_u16 __attribute__((ext_vector_type(16), aligned(4)));
typedef uint32_t fm_u4 __attribute__((ext_vector_type(4), aligned(4)));
#define Q4C __attribute__((address_space(4)))
// LLVM takes constant-address loads for invariant: the records' pointers pass through an asm after the grid barrier that ends
// their writes, so no read of them can move above it
#if defined(__HIP_DEVICE_COMPILE__)
#define FM_PIN(p) asm volatile("" : "+s"(p));
#else
#define FM_PIN(p)
#endif
// one q8_1 block s (9 words) as a record: words 0 .. 15 the bytes (0, 2), (1, 3) of each word as 16-bit pairs, 16 its scale
// (float), 17 the byte sum, 18 / 19 what the dots of type T start from: Q5_K -16 (pair sums), Q6_K -32 (pair sums of each
// 16 values), so a half's true sum stays in 16 bits (q - 16, q - 32 times +-127)
template <ggml_type T> static __device__ __forceinline__ void fm_rec(const uint32_t (&s)[9], uint32_t * r) {
    uint32_t v[16], h[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        uint32_t a = 0u;
#pragma unroll
        for (int k = 4 * g; k < 4 * g + 4; ++k) { v[2 * k] = g9_sx_even(s[1 + k]); v[2 * k + 1] = g9_sx_odd(s[1 + k]); a = g9_pkadd(a, g9_pkadd(v[2 * k], v[2 * k + 1])); }
        h[g] = a;
    }
    const uint32_t al = g9_pkadd(h[0], h[1]);
    const g9_us2 c = T == GGML_TYPE_Q6_K ? (g9_us2) {32, 32} : (g9_us2) {16, 16};
    auto neg = [&](uint32_t x) { return __builtin_bit_cast(uint32_t, (g9_us2) ((g9_us2) {0, 0} - __builtin_bit_cast(g9_us2, x) * c)); };
    const uint32_t i0 = T == GGML_TYPE_Q5_K ? neg(al) : T == GGML_TYPE_Q6_K ? neg(h[0]) : 0u, i1 = T == GGML_TYPE_Q6_K ? neg(h[1]) : 0u;
    uint4 * o = (uint4 *) r;
#pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = make_uint4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
    o[4] = make_uint4(__float_as_uint(q8_h2f(s[0] & 0xFFFFu)), (uint32_t) g9_hadd16(al), i0, i1);
}
// the records of block ib of each column of a chunk, in scalar registers (yr: wave-uniform; unused columns repeat column 0)
#define FM_LOAD(ib) fm_u16 yy[FM]; fm_u4 yd[FM]; _Pragma("unroll") for (int c = 0; c < FM; ++c) { \
        const uint32_t * p_ = yr[c] + (ib) * YR; yy[c] = *(const Q4C fm_u16 *) p_; yd[c] = *(const Q4C fm_u4 *) (p_ + 16); }
// kq_sb_r for n columns: the sub-block's bytes split once, then 16 packed multiply-adds a column
template <ggml_type T> static __device__ __forceinline__ void fm_kq(const uint8_t * __restrict__ sb, int lane, const uint32_t * const (&yr)[FM], int n, float (&acc)[FM]) {
    constexpr bool q5 = T == GGML_TYPE_Q5_K;
    constexpr int W = Q4K<T>::W, QS = q5 ? 12 : 4, SC = 4;
    uint32_t w[W];
    v4_words_tl<W>(sb, lane, w, true);
    const float d = q8_h2f(w[0] & 0xFFFFu), dmin = q8_h2f(w[0] >> 16);
    uint32_t scp[2] = {0u, 0u}, mp[2] = {0u, 0u};
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t sc, m;
        if (ib < 4) { sc = q4rd8(w, SC + ib) & 63; m = q4rd8(w, SC + ib + 4) & 63; }
        else {
            sc = (q4rd8(w, SC + ib + 4) & 0xF) | ((q4rd8(w, SC + ib - 4) >> 6) << 4);
            m = (q4rd8(w, SC + ib + 4) >> 4) | ((q4rd8(w, SC + ib) >> 6) << 4);
        }
        scp[ib / 4] |= sc << (8 * (ib % 4)); mp[ib / 4] |= m << (8 * (ib % 4));
    }
    float sd[FM], sm[FM];
#pragma unroll
    for (int c = 0; c < FM; ++c) sd[c] = sm[c] = 0.0f;
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const uint32_t scw = j < 2 ? scp[0] : scp[1], mw = j < 2 ? mp[0] : mp[1];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ib = 2 * j + sub, sh = 16 * (j & 1) + 8 * sub;
            FM_LOAD(ib)
            const int sc = (int) ((scw >> sh) & 0xFFu), m = (int) ((mw >> sh) & 0xFFu);
            uint32_t e[8], o[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if constexpr (q5) {
                    const uint32_t q = ((w[QS + k] >> (4 * sub)) & 0x0F0F0F0Fu) | (((w[4 + k] >> ib) & 0x01010101u) << 4);
                    e[k] = q & 0x00FF00FFu; o[k] = g9_pklshr(q, 8);
                } else {
                    e[k] = (w[QS + k] >> (4 * sub)) & 0x000F000Fu;
                    o[k] = sub ? g9_pklshr(w[QS + k], 12) : (w[QS + k] >> 8) & 0x000F000Fu;
                }
            }
#pragma unroll
            for (int c = 0; c < FM; ++c) if (c < n) {
                uint32_t a = q5 ? g9_pkmad(e[0], yy[c][0], yd[c][2]) : g9_pkmul(e[0], yy[c][0]);
                a = g9_pkmad(o[0], yy[c][1], a);
#pragma unroll
                for (int k = 1; k < 8; ++k) { a = g9_pkmad(e[k], yy[c][2 * k], a); a = g9_pkmad(o[k], yy[c][2 * k + 1], a); }
                const int ys = (int) yd[c][1], dot = g9_hadd16(a) + (q5 ? 16 * ys : 0);
                const float d8 = __uint_as_float(yd[c][0]);
                sd[c] += d8 * (float) __mul24(dot, sc);
                sm[c] += d8 * (float) __mul24(ys, m);
            }
        }
#pragma unroll
        for (int k = 0; k < 24; ++k) w[QS + k] = w[QS + 8 + k];
    }
#pragma unroll
    for (int c = 0; c < FM; ++c) acc[c] += d * sd[c] - dmin * sm[c];
}
// q6k_blk_r for n columns (the record's words 18 / 19 carry the - 32 sum y of each 16 values)
static __device__ __forceinline__ void fm_q6(uint32_t (&w)[53], const uint32_t * const (&yr)[FM], int n, float (&acc)[FM]) {
    const float d = q8_h2f(w[52] & 0xFFFFu);
    float sf[FM];
#pragma unroll
    for (int c = 0; c < FM; ++c) sf[c] = 0.0f;
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int ns = 4 * (j & 1);
        const uint32_t scw = w[48];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int ib = 2 * j + s;
            FM_LOAD(ib)
            uint32_t e[8], o[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t q = ((w[8 * s + k] >> ns) & 0x0F0F0F0Fu) | (((w[32 + k] >> (ns + 2 * s)) & 0x03030303u) << 4);
                e[k] = q & 0x00FF00FFu; o[k] = g9_pklshr(q, 8);
            }
            const int s0 = (int) (int8_t) ((scw >> (16 * s)) & 0xFFu), s1 = (int) (int8_t) ((scw >> (16 * s + 8)) & 0xFFu);
#pragma unroll
            for (int c = 0; c < FM; ++c) if (c < n) {
                const float d8 = __uint_as_float(yd[c][0]);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t a = yd[c][2 + h];
#pragma unroll
                    for (int k = 4 * h; k < 4 * h + 4; ++k) { a = g9_pkmad(e[k], yy[c][2 * k], a); a = g9_pkmad(o[k], yy[c][2 * k + 1], a); }
                    sf[c] += d8 * (float) __mul24(g9_hadd16(a), h ? s1 : s0);
                }
            }
        }
        w[48] = w[49]; w[49] = w[50]; w[50] = w[51];
        if (j & 1) {
#pragma unroll
            for (int k = 0; k < 16; ++k) w[k] = w[16 + k];
#pragma unroll
            for (int k = 0; k < 8; ++k) w[32 + k] = w[40 + k];
        }
    }
#pragma unroll
    for (int c = 0; c < FM; ++c) acc[c] += d * sf[c];
}
// q8v4_dot for n columns: one q8_0 superblock (2 blocks, one a trip). A word's two products a half start from 0x8000 (bias,
// in a vector register), so v_sad_u16 adds both halves unsigned: + 65536 a word, taken off in the start value.
static __device__ __forceinline__ void fm_q8(const uint32_t (&w)[17], uint32_t bias, const uint32_t * const (&yr)[FM], int n, float (&acc)[FM]) {
    uint32_t v[16];
#pragma unroll
    for (int k = 0; k < 8; ++k) { v[k] = __builtin_amdgcn_alignbyte(w[k + 1], w[k], 2); v[8 + k] = w[9 + k]; }
    float dw = q8_h2f(w[0] & 0xFFFFu);
    const float dw1 = q8_h2f(w[8] >> 16);
#pragma unroll 1
    for (int bk = 0; bk < 2; ++bk) {
        FM_LOAD(bk)
        uint32_t e[8], o[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) { e[k] = g9_sx_even(v[k]); o[k] = g9_sx_odd(v[k]); }
#pragma unroll
        for (int c = 0; c < FM; ++c) if (c < n) {
            const float dd = dw * __uint_as_float(yd[c][0]);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const uint32_t a = g9_pkmad(o[2 * h], yy[c][4 * h + 1], g9_pkmad(e[2 * h], yy[c][4 * h], bias));
                const uint32_t b = g9_pkmad(o[2 * h + 1], yy[c][4 * h + 3], g9_pkmad(e[2 * h + 1], yy[c][4 * h + 2], bias));
                acc[c] += dd * (float) (int) __builtin_amdgcn_sad_u16(a, 0u, __builtin_amdgcn_sad_u16(b, 0u, 0xFFFE0000u));
            }
        }
        dw = dw1;
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = v[8 + k];
    }
}
template <ggml_type TG, ggml_type TD>
__global__ void __launch_bounds__(BT) k_ffm(FfnArgs A, FfmBuf B, int C, unsigned gen, int seq) {
    const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64, G = gridDim.x, b = blockIdx.x;
    const uint32_t cpf = g9_code_pf<FFM_KB>(b * 64 + tid);
    unsigned long long tp_ = A.ts && tid == 0 ? wall_clock64() : 0;
    const int sw = __builtin_amdgcn_readfirstlane(wave), gw = b * 8 + sw;   // this wave's numbers in scalar registers
    ffn_router(A, C);
    {   // column t's q8_1 row as records, a block a lane, on a wave past the router's rows
        const int t = gw - (NE + 1);
        if (t >= 0 && t < C) {
            static_assert(Q4_E / 32 == 64, "k_ffm: a q8_1 block of x a lane");
            uint32_t s[9];
            const uint32_t * src = (const uint32_t *) (A.y + (size_t) t * 64 + lane);
#pragma unroll
            for (int k = 0; k < 9; ++k) s[k] = src[k];
            fm_rec<TG>(s, B.yp + ((size_t) t * 64 + lane) * YR);
        }
    }
    g9_code_pf_done(cpf);
    RS_TS(0)
    gbar(A, gen++);
    RS_TS(1)
    ffn_route(A, C);
    RS_TS(2)
    gbar(A, gen++);
    __builtin_amdgcn_s_dcache_inv();
    FM_PIN(B.yp)
    RS_TS(3)
    // ---- the chunks, experts ascending, an expert's slots ascending (every block the same): ce expert, cn slots, cz the slots
    const int nz = C * KX, NS = (C + FM - 1) / FM;   // NS: the shared expert's chunks, after the routed ones
    __shared__ int ce[FMC], cn[FMC], cz[FMC * FM], ncs;
    {
        __shared__ unsigned em[256][4];
        __shared__ unsigned long long lv[16][4];
        for (int i = tid; i < 1024; i += BT) em[0][i] = 0u;
        g9_lsync();
        if (tid < nz) atomicOr(&em[A.ids[tid]][tid / 32], 1u << (tid % 32));
        g9_lsync();
        if (sw < 4) {
            const int L = NS;   // an expert holds at most C slots
            unsigned m[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) m[k] = em[tid][k];
            const int cnt = __popc(m[0]) + __popc(m[1]) + __popc(m[2]) + __popc(m[3]);
            int at = 0;
            for (int l = 0; l < L; ++l) {
                const unsigned long long bm = __ballot(cnt > l * FM);
                if (lane == 0) lv[l][wave] = bm;
                at += __mbcnt_hi((unsigned) (bm >> 32), __mbcnt_lo((unsigned) bm, 0));
            }
            g9_lsync();
            int nc_ = 0;
            for (int l = 0; l < L; ++l)
#pragma unroll
                for (int w2 = 0; w2 < 4; ++w2) { const int q = __popcll(lv[l][w2]); nc_ += q; if (w2 < wave) at += q; }
            if (tid == 0) ncs = nc_;
            int p = 0;
#pragma unroll 1
            for (int k = 0; k < 4; ++k)
                for (unsigned r = m[k]; r; r &= r - 1u, ++p) {
                    const int c = at + p / FM;
                    cz[c * FM + p % FM] = 32 * k + __ffs((int) r) - 1;
                    if (p % FM == 0) { ce[c] = tid; cn[c] = cnt - p < FM ? cnt - p : FM; }
                }
        } else g9_lsync();
        g9_lsync();
    }
    const int nc = __builtin_amdgcn_readfirstlane(ncs), NC = nc + NS;
    // chunk c: n columns, their slots z (the shared expert: columns), its expert
#define FM_CHUNK(c) const bool shx = (c) >= nc; int n, e, z[FM]; \
        if (shx) { n = C - ((c) - nc) * FM; if (n > FM) n = FM; e = 0; _Pragma("unroll") for (int q = 0; q < FM; ++q) z[q] = ((c) - nc) * FM + (q < n ? q : 0); } \
        else { n = __builtin_amdgcn_readfirstlane(cn[c]); e = __builtin_amdgcn_readfirstlane(ce[c]); \
               _Pragma("unroll") for (int q = 0; q < FM; ++q) z[q] = __builtin_amdgcn_readfirstlane(cz[(c) * FM + (q < n ? q : 0)]); }
    uint32_t bias;
#if defined(__HIP_DEVICE_COMPILE__)
    asm("v_mov_b32 %0, 0x80008000" : "=v"(bias));
#else
    bias = 0x80008000u;
#endif
    RS_TS(10)
    // ---- gate + up: items (chunk, row group of this card's half), a wave a superblock of 256 columns
    {
        __shared__ float rg[FM][8][64], ru[FM][8][64];
        __shared__ int lh[FM * 18];
        const int r0 = A.card * 4;
        for (int i = b; i < NC * 4; i += G) {
            const int ci = i / 4, r = r0 + i % 4;
            FM_CHUNK(ci)
            const uint32_t * yr[FM];
#pragma unroll
            for (int q = 0; q < FM; ++q) yr[q] = B.yp + (size_t) (((shx ? z[q] : z[q] / KX) * 64 + sw * 8) * YR);
            float ag[FM], au[FM];
#pragma unroll
            for (int q = 0; q < FM; ++q) ag[q] = au[q] = 0.0f;
            if (shx) {
#pragma unroll 1
                for (int h = 0; h < Q4_E / 512; ++h) {   // superblock sw + 8 h: blocks 2 (sw + 8 h), + 1
                    const size_t o = (size_t) r * A.sgr + (size_t) (sw + 8 * h) * 17 * 256;
                    const uint32_t * ys[FM];
#pragma unroll
                    for (int q = 0; q < FM; ++q) ys[q] = B.yp + (size_t) ((z[q] * 64 + (sw + 8 * h) * 2) * YR);
#pragma unroll 1
                    for (int m2 = 0; m2 < 2; ++m2) {
                        uint32_t wv[17];
                        v4_words_tl<17>((m2 ? A.Su : A.Sg) + o, lane, wv, true);
                        float a[FM];
#pragma unroll
                        for (int q = 0; q < FM; ++q) a[q] = m2 ? au[q] : ag[q];
                        fm_q8(wv, bias, ys, n, a);
#pragma unroll
                        for (int q = 0; q < FM; ++q) if (m2) au[q] = a[q]; else ag[q] = a[q];
                    }
                }
            } else {
                static_assert(Q4K<TG>::G == 1 && Q4_E / 256 == 8, "k_ffm: one gate / up superblock a wave");
                const size_t o = (size_t) e * A.gm + (size_t) r * A.gr + (size_t) sw * Q4K<TG>::W * 256;
#pragma unroll 1
                for (int m2 = 0; m2 < 2; ++m2) {
                    float a[FM];
#pragma unroll
                    for (int q = 0; q < FM; ++q) a[q] = 0.0f;
                    fm_kq<TG>((m2 ? A.Wu : A.Wg) + o, lane, yr, n, a);
#pragma unroll
                    for (int q = 0; q < FM; ++q) if (m2) au[q] = a[q]; else ag[q] = a[q];
                }
            }
#pragma unroll
            for (int q = 0; q < FM; ++q) if (q < n) { rg[q][wave][lane] = ag[q]; ru[q][wave][lane] = au[q]; }
            g9_lsync();
            if (i == b) { RS_TS(11) }
            if (wave < n) {
                float g = 0.0f, u = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) { g += rg[wave][k][lane]; u += ru[wave][k][lane]; }
                q8_1_store_f((g / (1.0f + expf(-g))) * u, (block_q8_1 *) (lh + wave * 18), lane);
            }
            g9_lsync();
            if (tid < 2 * n) {   // the 2 q8_1 blocks of each slot as records
                uint32_t s[9];
#pragma unroll
                for (int k = 0; k < 9; ++k) s[k] = (uint32_t) lh[tid * 9 + k];
                int zt = z[0];
#pragma unroll
                for (int q = 1; q < FM; ++q) if (tid / 2 == q) zt = z[q];
                fm_rec<TD>(s, (shx ? B.sp : B.hp) + (size_t) ((zt * 8 + (r - r0) * 2 + tid % 2) * YR));
            }
            g9_lsync();
        }
    }
    RS_TS(4)
    gbar(A, gen++);
    __builtin_amdgcn_s_dcache_inv();
    FM_PIN(B.hp) FM_PIN(B.sp)
    RS_TS(6)
    // ---- down: units (chunk, output row group), each on one wave; this card's 256 hidden channels
    for (int un = gw; un < NC * (Q4_E / 64); un += G * 8) {
        const int ci = un % NC, r = un / NC;
        FM_CHUNK(ci)
        const uint32_t * yr[FM];
#pragma unroll
        for (int q = 0; q < FM; ++q) yr[q] = (shx ? B.sp : B.hp) + (size_t) (z[q] * 8 * YR);
        float a[FM];
#pragma unroll
        for (int q = 0; q < FM; ++q) a[q] = 0.0f;
        if (shx) {   // the 4 superblocks' values added in their order
#pragma unroll 1
            for (int sb = 0; sb < FF / 128; ++sb) {
                uint32_t wv[17];
                v4_words_tl<17>(A.Sd + (size_t) r * A.sdr + (size_t) (A.card * (FF / 128) + sb) * 17 * 256, lane, wv, true);
                float p[FM];
                const uint32_t * ys[FM];
#pragma unroll
                for (int q = 0; q < FM; ++q) { p[q] = 0.0f; ys[q] = yr[q] + (size_t) (sb * 2 * YR); }
                fm_q8(wv, bias, ys, n, p);
#pragma unroll
                for (int q = 0; q < FM; ++q) a[q] = sb ? a[q] + p[q] : p[q];
            }
        } else {
            const uint8_t * base = A.Wd + (size_t) e * A.dm + (size_t) r * A.dr;
            if constexpr (TD == GGML_TYPE_Q6_K) {
                uint32_t w6[53];   // v4's tail layout
#pragma unroll
                for (int q = 0; q < 53; ++q) w6[q] = ((const Q4G uint32_t *) (base + q * 256))[lane];
                fm_q6(w6, yr, n, a);
            } else fm_kq<TD>(base, lane, yr, n, a);
        }
#pragma unroll
        for (int q = 0; q < FM; ++q) if (q < n) (shx ? B.sd : B.dn)[(size_t) z[q] * Q4_E + r * 64 + lane] = a[q];
    }
    RS_TS(7)
    gbar(A, gen++);
    RS_TS(8)
    // ---- the columns' sums, a wave an output row group; the other card's half of the hidden through xswap's protocol
    {
        ++seq;
        constexpr int NG = Q4_E / 64;
        const int o = (seq & 1) * (1 << 17) + b * 1024;
        static_assert((16 * NG + 59) / 60 <= 16, "k_ffm: two sums a wave");
        float own[2] = {0.0f, 0.0f};
        for (int h = 0; h < 2; ++h) {
            const int j = wave + 8 * h, i = b + j * G;
            if (i >= C * NG) break;
            const int t = i / NG, row = (i % NG) * 64 + lane;
            float v[KX], wt[KX];
#pragma unroll
            for (int k = 0; k < KX; ++k) { v[k] = B.dn[(size_t) (t * KX + k) * Q4_E + row]; wt[k] = A.wts[t * KX + k]; }
            const float sv = B.sd[(size_t) t * Q4_E + row], sg = A.sg[t];
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < KX; ++k) s += wt[k] * v[k];
            s += sv * sg;
            if (h) own[1] = s; else own[0] = s;
            A.mine[o + j * 64 + lane] = __float_as_int(s);
        }
        if (b < C * NG) {
            __threadfence_system(); __syncthreads();
            if (tid == 0) {
                __hip_atomic_store(A.fm + (b * 2 + (seq & 1)) * FS, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                const unsigned long long t0 = wall_clock64();
                while (__hip_atomic_load(A.fo + (b * 2 + (seq & 1)) * FS, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - seq < 0) {
                    __builtin_amdgcn_s_sleep(1);
                    if (wall_clock64() - t0 > A.lim) { atomicAdd(A.err, 1); break; }
                }
                if (A.ts) A.ts[b * 16 + 13] += wall_clock64() - t0;
            }
            __syncthreads(); __threadfence_system();
            for (int h = 0; h < 2; ++h) {
                const int j = wave + 8 * h, i = b + j * G;
                if (i >= C * NG) break;
                A.out[(size_t) (i / NG) * Q4_E + (i % NG) * 64 + lane] = (h ? own[1] : own[0]) + __int_as_float(A.other[o + j * 64 + lane]);
            }
        }
    }
    RS_TS(9)
    if (A.ts && tid == 0) A.ts[b * 16 + 15] += 1;
    if (A.ts && b == 0 && tid == 0) {
        int nd = 0;
        for (int c = 0; c < nc; ++c) nd += c == 0 || ce[c] != ce[c - 1];
        A.ts[60 * 16] += nd;
    }
#undef FM_CHUNK
#undef FM_LOAD
}
} // namespace rs

// src [n][w ints, ss apart] is this rank's half of the rows of dst (ds apart): rank r's half starts at int r w. Both halves -> dst
__global__ void __launch_bounds__(256) k_rs_join(const int * __restrict__ src, int64_t ss, int * __restrict__ dst, int64_t ds, int w, int n, int rank,
        int * __restrict__ mine, const int * __restrict__ other, int * f_mine, const int * f_other, int seq, int * err, unsigned long long limit) {
    const int g0 = blockIdx.x * 256 + threadIdx.x, gn = gridDim.x * 256, n4 = n * w / 4, w4 = w / 4;
    const bool put = src != dst + rank * w;
    for (int i = g0; i < n4; i += gn) {
        const int r = i / w4, c = (i % w4) * 4;
        const int4 v = *(const int4 *) (src + r * ss + c);
        ((int4 *) mine)[i] = v;
        if (put) *(int4 *) (dst + r * ds + rank * w + c) = v;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile int *) (f_mine + blockIdx.x * TS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + blockIdx.x * TS_FS;
        const unsigned long long t0 = wall_clock64();
        while (*fo - seq < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = g0; i < n4; i += gn) *(int4 *) (dst + (i / w4) * ds + (rank ^ 1) * w + (i % w4) * 4) = ((const int4 *) other)[i];
}

// rows src [n][w ints, ss apart] -> dst (ds apart)
__global__ void __launch_bounds__(256) k_rs_copy(const int * __restrict__ src, int64_t ss, int * __restrict__ dst, int64_t ds, int w, int n) {
    const int w4 = w / 4;
    const int64_t n4 = (int64_t) n * w4;
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n4; i += (int64_t) gridDim.x * 256)
        *(int4 *) (dst + (i / w4) * ds + (i % w4) * 4) = *(const int4 *) (src + (i / w4) * ss + (i % w4) * 4);
}

// shares TsComm::sum's buffers, flags and sequence numbers. From G9_RS_DMA KiB (default 128; 0: never) the halves move with
// the copy engine: a kernel writes host memory at a third of the link's rate
void TsComm::join(int r, const void * src, int64_t ss, void * dst, int64_t ds, int w, int n, hipStream_t s) {
    const int step = (int) (TS_FLOATS / w);
    for (int o = 0; o < n; o += step) {
        const int m = std::min(step, n - o);
        const uint32_t q = ++seq[r];
        const int slot = q & 1, nb = std::max(1, std::min(TS_NB, (m * w + 2047) / 2048));
        int * fm = dflags[r] + (size_t) (r * 2 + slot) * TS_NB * TS_FS, * fo = dflags[r] + (size_t) ((r ^ 1) * 2 + slot) * TS_NB * TS_FS;
        static const size_t dma = (size_t) (getenv("G9_RS_DMA") ? atoll(getenv("G9_RS_DMA")) : 128) << 10;
        const size_t by = (size_t) m * w * 4;
        if (dma && by >= dma) {
            const int * sp = (const int *) src + o * ss;
            int * dp = (int *) dst + o * ds, * out = (int *) stg[r], * in = out + TS_FLOATS;
            const unsigned gb = (unsigned) std::min<size_t>(240, (by / 16 + 255) / 256);
            if (ss != w) { k_rs_copy<<<gb, 256, 0, s>>>(sp, ss, out, w, w, m); } else out = (int *) sp;
            G9_CK(hipMemcpyAsync(buf[r] + slot * TS_FLOATS, out, by, hipMemcpyDeviceToHost, s));
            k_rs_join<<<1, 256, 0, s>>>(sp, ss, dp, ds, w, 0, r, (int *) dbuf[r][r], (const int *) dbuf[r][r ^ 1], fm, fo, (int) q, derr[r], limit[r]);
            G9_CK(hipMemcpyAsync(in, buf[r ^ 1] + slot * TS_FLOATS, by, hipMemcpyHostToDevice, s));
            if (sp != dp + r * w) k_rs_copy<<<gb, 256, 0, s>>>(out, w, dp + r * w, ds, w, m);
            k_rs_copy<<<gb, 256, 0, s>>>(in, w, dp + (r ^ 1) * w, ds, w, m);
            continue;
        }
        k_rs_join<<<nb, 256, 0, s>>>((const int *) src + o * ss, ss, (int *) dst + o * ds, ds, w, m, r, (int *) dbuf[r][r] + slot * TS_FLOATS,
                                     (const int *) dbuf[r][r ^ 1] + slot * TS_FLOATS, fm, fo, (int) q, derr[r], limit[r]);
    }
}

// layer il's FFN on xn_ (nt columns) -> t_, both cards; false: not applicable (nothing run)
bool Qwen35::q4_moe_rs(int il, int nt) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, F = c.expert_ff, K = c.n_expert_used;
    const DevMat & Wg = M(L(il, "ffn_gate_exps.weight")), & Wu = M(L(il, "ffn_up_exps.weight")), & Wd = M(L(il, "ffn_down_exps.weight"));
    const DevMat & Sg = M(L(il, "ffn_gate_shexp.weight")), & Su = M(L(il, "ffn_up_shexp.weight")), & Sd = M(L(il, "ffn_down_shexp.weight"));
    const float * ws = Vv(L(il, "ffn_gate_inp_shexp.weight"));
    if (K != rs::KX || F != rs::FF || E != Q4_E || c.n_expert != rs::NE || !ws || nt > 16) return false;
    auto ok = [](const DevMat & W, int64_t K_, int64_t N_, bool shared) {
        const ggml_type t = W.L.type;
        const int sb = t == GGML_TYPE_Q8_0 ? 64 : t == GGML_TYPE_Q6_K ? 512 : 256;
        return !W.L.row && (t == GGML_TYPE_Q8_0 || (!shared && (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K))) && W.L.K == K_ &&
               W.L.N == N_ && W.L.rem == 0 && W.L.nsb_full == K_ / sb && W.L.n_rg == N_ / 64 && (!shared || W.L.n_mat == 1);
    };
    const bool fcol = Wd.L.K == F / 2;   // G9_RS_FFN_COL (tsplit.inc rs_fcol): half the columns, every row
    auto okd = [&](const DevMat & W) {
        if (!fcol) return ok(W, F, E / 2, false);
        if (W.L.type == GGML_TYPE_Q6_K)   // one 210-byte block a row: v4's tail layout only (53 words)
            return !W.L.row && W.L.K == F / 2 && W.L.N == E && W.L.nsb_full == 0 && W.L.rem == 1 && W.L.W_tail == 53 && W.L.n_rg == E / 64;
        return ok(W, F / 2, E, false);
    };
    if (!ok(Wg, E, F / 2, false) || !ok(Wu, E, F / 2, false) || !okd(Wd) || !ok(Sg, E, F, true) || !ok(Su, E, F, true) || !ok(Sd, F, E, true) ||
        Wg.L.type != Wu.L.type || Wg.L.mat_bytes != Wu.L.mat_bytes || Wg.L.rg_bytes != Wu.L.rg_bytes || Sg.L.rg_bytes != Su.L.rg_bytes) return false;
    const ggml_type tg = Wg.L.type, td = Wd.L.type;
    auto * kern = tg == GGML_TYPE_Q8_0 && td == GGML_TYPE_Q8_0 ? rs::k_ffn<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>
                : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q5_K ? rs::k_ffn<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K>
                : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q6_K ? rs::k_ffn<GGML_TYPE_Q4_K, GGML_TYPE_Q6_K>
                : tg == GGML_TYPE_Q5_K && td == GGML_TYPE_Q5_K ? rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K>
                : tg == GGML_TYPE_Q5_K && td == GGML_TYPE_Q6_K ? rs::k_ffn<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K> : nullptr;
    if (!kern) return false;
    const float * x = xn_.as<float>();
    if (q8_src_ != x) { quantize_q8_1(x, q8_.p, E, nt, st_); q8_src_ = x; }
    const int r = ts_rank_;
    TsComm & C = *comm_;
    if (!rs_bar_.p) { rs_bar_.alloc(256); G9_CK(hipMemsetAsync(rs_bar_.p, 0, 256, st_)); }
    rs::FfnArgs A{};
    A.Wr = Vv(L(il, "ffn_gate_inp.weight")); A.ws = ws;
    A.gm = Wg.L.mat_bytes; A.gr = Wg.L.rg_bytes; A.dm = Wd.L.mat_bytes; A.dr = Wd.L.rg_bytes; A.sgr = Sg.L.rg_bytes; A.sdr = Sd.L.rg_bytes;
    // the kernel counts row groups over the whole matrix; the routed experts hold this rank's half only
    A.Wg = Wg.d - (size_t) r * (F / 128) * A.gr; A.Wu = Wu.d - (size_t) r * (F / 128) * A.gr;
    A.Wd = fcol ? Wd.d : Wd.d - (size_t) r * (E / 128) * A.dr; A.dcol = fcol;
    static const int ord = getenv("G9_RS_ORD") ? atoi(getenv("G9_RS_ORD")) : 1;
    A.ord = ord;
    A.Sg = Sg.mat(0); A.Su = Su.mat(0); A.Sd = Sd.mat(0);
    A.x = x; A.y = (const block_q8_1 *) q8_.p; A.lg = mlog_.as<float>();
    A.ids = msel_.as<int>(); A.wts = (float *) (A.ids + (size_t) mnb_ * K); A.sg = A.wts + (size_t) mnb_ * K;
    A.hq = (block_q8_1 *) mhq_.p; A.shq = (block_q8_1 *) q8b_.p; A.out = t_.as<float>();
    A.bar = rs_bar_.as<unsigned>(); A.card = r; A.two = 1;
    A.mine = C.rb[r][r]; A.other = C.rb[r][r ^ 1]; A.fm = C.rf[r][r]; A.fo = C.rf[r][r ^ 1]; A.err = C.derr[r]; A.lim = C.limit[r];
    A.scale = c.expert_weights_scale;
    static const bool shh = !getenv("G9_RS_SHH") || atoi(getenv("G9_RS_SHH")) != 0;   // one column: shared expert down on idle blocks
    static float * shx[16] = {};
    if (shh && nt == 1 && ts_dev_ < 16) {
        if (!shx[ts_dev_]) { G9_CK(hipMalloc((void **) &shx[ts_dev_], 64 * 64 * 4 + 64 * 4)); G9_CK(hipMemsetAsync(shx[ts_dev_], 0, 64 * 64 * 4 + 64 * 4, st_)); }
        A.shx = shx[ts_dev_]; A.shf = (unsigned *) (shx[ts_dev_] + 64 * 64);
    }
    // G9_FFN_TS=N (debug): per-phase ticks, printed every N launches (N < 2: 4000) for each column count separately
    static const bool ts_on = getenv("G9_FFN_TS") != nullptr;
    static const long ts_every = ts_on && atoi(getenv("G9_FFN_TS")) > 1 ? atoi(getenv("G9_FFN_TS")) : 4000;
    static unsigned long long * tsb[2][9] = {};
    static long tsn[2][9] = {};
    if (ts_on && nt <= 8) {
        if (!tsb[r][nt]) { G9_CK(hipMalloc((void **) &tsb[r][nt], 64 * 16 * 8)); G9_CK(hipMemsetAsync(tsb[r][nt], 0, 64 * 16 * 8, st_)); }
        A.ts = tsb[r][nt];
    }
    // G9_RS_FFM=N: from N columns k_ffm (an expert several columns picked is read once), 0: k_ffn always. Same numbers.
    // Default: 2 columns and from 4 (two MI25s, UD-Q4_K_XL, ms a pass: 2 columns 4.44 -> 4.00, 4 5.92 -> 5.61, 8 8.96 -> 8.15; 3
    // 4.74 -> 5.08, where 72 items are a full round of 60 blocks and a fifth of one, so k_ffn keeps 3).
    static const int ffm = getenv("G9_RS_FFM") ? atoi(getenv("G9_RS_FFM")) : -1;
    const bool use_ffm = ffm < 0 ? nt == 2 || nt >= 4 : ffm > 0 && nt >= ffm;
    auto * kern2 = !fcol ? nullptr
                 : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q5_K ? rs::k_ffm<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K>
                 : tg == GGML_TYPE_Q4_K && td == GGML_TYPE_Q6_K ? rs::k_ffm<GGML_TYPE_Q4_K, GGML_TYPE_Q6_K>
                 : tg == GGML_TYPE_Q5_K && td == GGML_TYPE_Q5_K ? rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K>
                 : tg == GGML_TYPE_Q5_K && td == GGML_TYPE_Q6_K ? rs::k_ffm<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K> : nullptr;
    static float * fmb[16] = {};
    if (kern2 && use_ffm && ts_dev_ < 16) {
        constexpr size_t ny = 16 * 64 * rs::YR, nh = 16 * rs::KX * 8 * rs::YR, ns = 16 * 8 * rs::YR, nd = (size_t) 16 * rs::KX * Q4_E, nsd = (size_t) 16 * Q4_E;
        if (!fmb[ts_dev_]) G9_CK(hipMalloc((void **) &fmb[ts_dev_], (ny + nh + ns + nd + nsd) * 4));   // 1.4 MB
        rs::FfmBuf B;
        B.yp = (uint32_t *) fmb[ts_dev_]; B.hp = B.yp + ny; B.sp = B.hp + nh; B.dn = (float *) (B.sp + ns); B.sd = B.dn + nd;
        // one swap a call: seq2 + 1, so the two halves of the swap buffer still alternate (the other card may be reading the last)
        kern2<<<60, rs::BT, 0, st_>>>(A, B, nt, rs_gen_ + 1, (int) C.seq2[r]);
        rs_gen_ += 4; C.seq2[r] += 1;
    } else {
    kern<<<60, rs::BT, 0, st_>>>(A, nt, rs_gen_ + 1, (int) (C.seq2[r] + 1));
    rs_gen_ += 3; C.seq2[r] += 2;
    }
    if (A.ts && ++tsn[r][nt] % ts_every == 0) {
        unsigned long long h[64 * 16];
        G9_CK(hipStreamSynchronize(st_));
        G9_CK(hipMemcpy(h, tsb[r][nt], sizeof h, hipMemcpyDeviceToHost));
        G9_CK(hipMemsetAsync(tsb[r][nt], 0, sizeof h, st_));
        int khz = 0; G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, ts_dev_));
        const double us = 1e3 / khz;
        static const char * nm[16] = {"router", "gbar1", "route", "gbar2", "gu", "xswap1", "gbar3", "down", "shared", "xswap2", "gu.y", "gu.dot", "spin1", "spin2", "dn.y", "n"};
        std::string l;
        double tot0 = 0;
        for (int k = 0; k < 15; ++k) {
            if (!*nm[k]) continue;
            double mx = 0, sm = 0; int nb = 0;
            for (int bb = 0; bb < 60; ++bb) { if (!h[bb * 16 + 15]) continue; const double v = h[bb * 16 + k] * us / h[bb * 16 + 15]; mx = std::max(mx, v); sm += v; ++nb; }
            if (k != 12 && k != 13) tot0 += h[k] * us / std::max<unsigned long long>(1, h[15]);
            char c[96]; snprintf(c, 96, " %s %.1f/%.1f/%.1f", nm[k], h[k] * us / std::max<unsigned long long>(1, h[15]), nb ? sm / nb : 0, mx); l += c;
        }
        fprintf(stderr, "ffn-ts card %d nt %d, %llu calls (us: block0/mean/max):%s | block0 total %.1f | distinct experts %.2f\n", r, nt, h[15], l.c_str(), tot0,
                (double) h[60 * 16] / std::max<unsigned long long>(1, h[15]));
    }
    return true;
}
