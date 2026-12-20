// The MoE prefill MMQ items kernels (mv_mmq.inc, mmq_kq.inc). Split out of mv.hip so the kernels
// compile in parallel TUs.
#include "mv_prelude.inc"
#include "mv_fast.inc"
#include "mv_mmq.inc"
#include "mmq_kq.inc"

static bool g_mmq_k = false;   // mv_set_mmq_k
void mv_set_mmq_k(bool on) { g_mmq_k = on && !(getenv("G9_MMQ_K") && atoi(getenv("G9_MMQ_K")) == 0); }

int mv_mmq_cols(const DevMat & W) {
    static const int env = getenv("G9_MMQ_NC") ? atoi(getenv("G9_MMQ_NC")) : 16;   // measured: 16 > 8 > 32 > 64 (Inkling UD prefill)
    const V4Layout & L = W.L;
    // a partial superblock: only k_mmqk_items' one-block tail of a two-block K-quant (Q6_K rows of 256: G9_RS_FFN_COL's expert down)
    const bool tail1 = L.rem == 1 && L.type == GGML_TYPE_Q6_K && g_mmq_k;
    if (L.row || !W.quant() || (L.rem != 0 && !tail1) || g_generic) return 0;
    static const bool iq4 = !getenv("G9_MMQ_IQ4") || atoi(getenv("G9_MMQ_IQ4")) != 0;   // 0: IQ4_XS experts on the items matvec
    static const bool iq3 = !getenv("G9_MMQ_IQ3") || atoi(getenv("G9_MMQ_IQ3")) != 0;   // 0: IQ3_XXS / IQ3_S experts on the items matvec
    const bool kq = L.type == GGML_TYPE_Q4_K || L.type == GGML_TYPE_Q5_K || L.type == GGML_TYPE_Q6_K || (iq4 && L.type == GGML_TYPE_IQ4_XS) ||
                    (iq3 && (L.type == GGML_TYPE_IQ3_XXS || L.type == GGML_TYPE_IQ3_S));
    if (L.type != GGML_TYPE_NVFP4 && L.type != GGML_TYPE_Q8_0 && !(kq && g_mmq_k)) return 0;
    if (tune_get(TUNE_MMQ_ON, L.type, L.N, L.K) == 0) return 0;
    const int tv = tune_get(TUNE_MMQ_NC, L.type, L.N, L.K);
    if (tv == 8 || tv == 16 || tv == 32 || tv == 64) return tv;
    return env == 8 || env == 32 || env == 64 ? env : 16;
}

template <ggml_type T>
static void launch_mmqk(const DevMat & W, int nc, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    static const int kq_env = getenv("G9_MMQ_KQ") ? atoi(getenv("G9_MMQ_KQ")) : 0;
    const int tk = tune_get(TUNE_MMQ_K, L.type, L.N, L.K);
    if constexpr (T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K || T == GGML_TYPE_Q6_K)   // k_mmq_kq: K-quants only
    if ((tk >= 0 ? tk : kq_env) == 1 && L.rem == 0) {   // k_mmq_kq: 128-row tiles, 256 threads (no partial superblock)
        for (int i0 = 0; i0 < n; i0 += 65535) {
            const dim3 grid((unsigned) (L.n_rg + 1) / 2, (unsigned) std::min(65535, n - i0)), blk(64, KQ_NW);
#define G9_KA W.d, L.mat_bytes, it + i0, y, ys, out, os, (int) L.N, (int) L.n_rg, (int) L.nsb_full, L.rg_bytes
            if (nc == 8) k_mmq_kq<T, 8><<<grid, blk, 0, s>>>(G9_KA);
            else if (nc == 16) k_mmq_kq<T, 16><<<grid, blk, 0, s>>>(G9_KA);
            else if (nc == 64) k_mmq_kq<T, 64><<<grid, blk, 0, s>>>(G9_KA);
            else k_mmq_kq<T, 32><<<grid, blk, 0, s>>>(G9_KA);
#undef G9_KA
        }
        return;
    }
    for (int i0 = 0; i0 < n; i0 += 65535) {   // grid y <= 65535
        const dim3 grid((unsigned) L.n_rg, (unsigned) std::min(65535, n - i0));
#define G9_MA W.d, L.mat_bytes, it + i0, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rg_bytes, L.rem
        // G9_MMQK_TB (K-quants, NC 8 / 16): the activation words of TB tokens loaded behind one wait (default 4; 1: one
        // a token). Qwen4 35B pp ABBA vs 1: 512 +4.4 %, 1024 +3.5 %, 4K +2.8 %, 16K +1.2 %, 32K +1.6 %; bit-identical
        static const int tb = getenv("G9_MMQK_TB") ? atoi(getenv("G9_MMQK_TB")) : 4;
        constexpr bool kq3 = T == GGML_TYPE_Q4_K || T == GGML_TYPE_Q5_K || T == GGML_TYPE_Q6_K;
        if (kq3 && tb == 2 && nc == 8) k_mmqk_items<T, 8, kq3 ? 2 : 1><<<grid, 64, 0, s>>>(G9_MA);
        else if (kq3 && tb == 4 && nc == 8) k_mmqk_items<T, 8, kq3 ? 4 : 1><<<grid, 64, 0, s>>>(G9_MA);
        else if (kq3 && tb == 2 && nc == 16) k_mmqk_items<T, 16, kq3 ? 2 : 1><<<grid, 64, 0, s>>>(G9_MA);
        else if (kq3 && tb == 4 && nc == 16) k_mmqk_items<T, 16, kq3 ? 4 : 1><<<grid, 64, 0, s>>>(G9_MA);
        else if (nc == 8) k_mmqk_items<T, 8><<<grid, 64, 0, s>>>(G9_MA);
        else if (nc == 16) k_mmqk_items<T, 16><<<grid, 64, 0, s>>>(G9_MA);
        else if (nc == 64) k_mmqk_items<T, 64><<<grid, 64, 0, s>>>(G9_MA);
        else k_mmqk_items<T, 32><<<grid, 64, 0, s>>>(G9_MA);
#undef G9_MA
    }
}

template <ggml_type T>
static void launch_mmq(const DevMat & W, int nc, const int2 * it, int n, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    for (int i0 = 0; i0 < n; i0 += 65535) {   // grid y <= 65535
        const dim3 grid((unsigned) L.n_rg, (unsigned) std::min(65535, n - i0));
#define G9_MA W.d, L.mat_bytes, it + i0, y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rg_bytes
        if (nc == 8) k_mmq_items<T, 8><<<grid, 64, 0, s>>>(G9_MA);
        else if (nc == 16) k_mmq_items<T, 16><<<grid, 64, 0, s>>>(G9_MA);
        else if (nc == 64) k_mmq_items<T, 64><<<grid, 64, 0, s>>>(G9_MA);
        else k_mmq_items<T, 32><<<grid, 64, 0, s>>>(G9_MA);
#undef G9_MA
    }
}

bool mv_mmq_items(const DevMat & W, const int * items, int n, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const int nc = mv_mmq_cols(W);
    if (!nc || n < 1) return false;
    const int2 * it = (const int2 *) items;
    const block_q8_1 * yb = (const block_q8_1 *) y;
    switch (W.L.type) {
        case GGML_TYPE_NVFP4: launch_mmq<GGML_TYPE_NVFP4>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q8_0:  launch_mmq<GGML_TYPE_Q8_0>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q4_K:  launch_mmqk<GGML_TYPE_Q4_K>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q5_K:  launch_mmqk<GGML_TYPE_Q5_K>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_Q6_K:  launch_mmqk<GGML_TYPE_Q6_K>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_IQ4_XS: launch_mmqk<GGML_TYPE_IQ4_XS>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_IQ3_XXS: launch_mmqk<GGML_TYPE_IQ3_XXS>(W, nc, it, n, yb, ys, out, os, s); return true;
        case GGML_TYPE_IQ3_S: launch_mmqk<GGML_TYPE_IQ3_S>(W, nc, it, n, yb, ys, out, os, s); return true;
        default: return false;
    }
}

} // namespace g9
