// The v4 matvecs (mv_fast.inc) and the dispatch of mv_q8 / mv_f32. Split out of mv.hip so the
// kernels compile in parallel TUs (the launch wrappers instantiate the __global__ templates, so
// they live with the kernels they launch).
#include "mv_prelude.inc"

// mv_row.hip (the ROW layout kernels)
void mv_row_cols(int nc, const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s);
bool mv_row_q6k(int nc, const DevMat & W, int64_t m, const block_q8_1 * y, float * out, int64_t ys, int64_t os, hipStream_t s);
bool mv_row_wide(int nt, const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s);

#include "mv_fast.inc"

template <ggml_type T, int NT>
static void launch_q8(const DevMat & Wd, int64_t m, const void * y, int64_t ys, float * out, int64_t os, int ks, int64_t ps, hipStream_t s) {
    const V4Layout & L = Wd.L;
    const int S = waves_for(L);
    if constexpr (Fast<T>::ok) {
        if (!g_generic) {
            static const bool nt_old = getenv("G9_FASTN_OLD") != nullptr;   // A/B: 2..8 columns in the 4-wave kernel
            if (NT == 1 || nt_old)
                k_mv_fast<T, NT><<<dim3((unsigned) L.n_rg, ks), 64 * S, NT * S * 64 * sizeof(float), s>>>(Wd.mat(m), (const block_q8_1 *) y, ys, out, os,
                    (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ps);
            else {
                static const int fv = getenv("G9_FASTN_V") ? atoi(getenv("G9_FASTN_V")) : 2;   // mv_fast.inc variants (NT 2..4)
#define G9_FN(V) k_mv_fastn<T, NT, V><<<dim3((unsigned) L.n_rg, ks), 64 * S, NT * S * 64 * sizeof(float), s>>>(Wd.mat(m), (const block_q8_1 *) y, ys, out, os,                     (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ps)
                if (NT > 4 || fv == 0) G9_FN(0);
                else if constexpr (NT <= 4) { if (fv == 1) G9_FN(1); else if (fv == 2) G9_FN(2); else if (fv == 3) G9_FN(3); else G9_FN(4); }
#undef G9_FN
            }
            return;
        }
    }
    k_mv_q8<T, NT><<<dim3((unsigned) L.n_rg, ks), 64 * S, NT * S * 64 * sizeof(float), s>>>(Wd.mat(m), (const block_q8_1 *) y, ys, out, os,
        (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, ps);
}

template <ggml_type T, int NT>
static void launch_f(const DevMat & Wd, int64_t m, const float * x, int64_t xs, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = Wd.L;
    const int S = waves_for(L);
    k_mv_f<T, NT><<<(unsigned) L.n_rg, 64 * S, NT * S * 64 * sizeof(float), s>>>(Wd.mat(m), x, xs, out, os,
        (int) L.N, (int) L.nsb_full, L.rem, L.W_tail, L.rg_bytes, 0);
}

template <int NT>
static void dispatch_q8(const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, int ks, int64_t ps, hipStream_t s) {
    switch (W.L.type) {
#define C(T) case T: launch_q8<T, NT>(W, m, y, ys, out, os, ks, ps, s); break;
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: throw std::runtime_error(std::string("mv_q8: no kernel for ") + ggml_type_name(W.L.type));
    }
}

// Column counts the v4 path may launch at once, as a bit mask (bit c = c columns). The per-type fast kernels take
// 1/2/3/4/8. The generic k_mv_q8 (K-quants and the other types without a fast kernel) spills at high column counts:
// Q4_K / Q5_K at 3 columns spill ~470 B a lane and run 13-14x the one-column time (2 + 1 launches: ~2.8x). A count is
// allowed when its scratch is at most G9_V4_SPILL bytes (default 256) over the one-column kernel's; the rest split.
template <ggml_type T, int NT> static int q8_scratch() {
    static const int r = [] { hipFuncAttributes a{};
        return hipFuncGetAttributes(&a, (const void *) k_mv_q8<T, NT>) == hipSuccess ? (int) a.localSizeBytes : 0; }();
    return r;
}
template <ggml_type T> static int q8_nt_mask() {
    if constexpr (Fast<T>::ok) { if (!g_generic) return 0x11E; }
    static const int m = [] {
        static const int lim = getenv("G9_V4_SPILL") ? atoi(getenv("G9_V4_SPILL")) : 256;
        const int s1 = q8_scratch<T, 1>();
        const int sc[4] = {q8_scratch<T, 2>(), q8_scratch<T, 3>(), q8_scratch<T, 4>(), q8_scratch<T, 8>()}, nc[4] = {2, 3, 4, 8};
        int r = 2;
        for (int i = 0; i < 4; ++i) if (lim < 0 || sc[i] <= s1 + lim) r |= 1 << nc[i];
        if (getenv("G9_V4_SPILL_LOG")) fprintf(stderr, "v4 columns: type %s scratch 1/2/3/4/8 = %d/%d/%d/%d/%d -> mask 0x%x\n",
            ggml_type_name(T), s1, sc[0], sc[1], sc[2], sc[3], r);
        return r;
    }();
    return m;
}
static int q8_nt_mask(ggml_type t) {
    switch (t) {
#define C(T) case T: return q8_nt_mask<T>();
        C(GGML_TYPE_Q4_0) C(GGML_TYPE_Q4_1) C(GGML_TYPE_Q5_0) C(GGML_TYPE_Q5_1) C(GGML_TYPE_Q8_0) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0)
        C(GGML_TYPE_MXFP4) C(GGML_TYPE_NVFP4) C(GGML_TYPE_Q2_K) C(GGML_TYPE_Q3_K) C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_Q6_K)
        C(GGML_TYPE_IQ2_XXS) C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ3_S) C(GGML_TYPE_IQ1_S)
        C(GGML_TYPE_IQ1_M) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_IQ4_XS)
#undef C
        default: return 0x11E;
    }
}

template <int NT>
static void dispatch_f(const DevMat & W, int64_t m, const float * x, int64_t xs, float * out, int64_t os, hipStream_t s) {
    switch (W.L.type) {
        case GGML_TYPE_F32:  launch_f<GGML_TYPE_F32, NT>(W, m, x, xs, out, os, s); break;
        case GGML_TYPE_F16:  launch_f<GGML_TYPE_F16, NT>(W, m, x, xs, out, os, s); break;
        case GGML_TYPE_BF16: launch_f<GGML_TYPE_BF16, NT>(W, m, x, xs, out, os, s); break;
        default: throw std::runtime_error(std::string("mv_f32: not a float type: ") + ggml_type_name(W.L.type));
    }
}

// 5 and 6 columns in one launch (Qwen4's dense Q8_0 and its Q6_K lm head: MTP verify past depth 3, 5 / 6 batched columns);
// 4 + 1 and 4 + 2 cost a second pass over the weights. G9_MV_NC6=0: split as before.
template <int NT>
static bool mv_wide(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s, int ks, int64_t ps) {
    static const bool on = !getenv("G9_MV_NC6") || atoi(getenv("G9_MV_NC6")) != 0;
    const V4Layout & L = W.L;
    if (!on || g_generic) return false;
    if (L.row) return L.type == GGML_TYPE_Q6_K && !L.r4 && (L.K / 32 + 255) / 256 == 1 &&
                      mv_row_q6k(NT, W, m, y, out, ys, os, s);
    if (L.type != GGML_TYPE_Q8_0) return false;
    launch_q8<GGML_TYPE_Q8_0, NT>(W, m, y, ys, out, os, ks, ps, s);
    return true;
}

#include "mv_wide.inc"

void mv_q8(const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, int nt, hipStream_t s, int ks, int64_t ps) {
    const block_q8_1 * yb = (const block_q8_1 *) y;
    if (nt == 5 && mv_wide<5>(W, m, yb, ys, out, os, s, ks, ps)) return;
    if (nt == 6 && mv_wide<6>(W, m, yb, ys, out, os, s, ks, ps)) return;
    if (nt >= 2 && nt <= 8 && mv_q4kn(W, m, yb, ys, out, os, nt, s, ks, ps)) return;
    if (nt >= 5 && nt <= 8 && mv_wide_n(W, m, yb, ys, out, os, nt, s, ks, ps)) return;
    if (W.L.row) {   // ks is always 1 here (mv_splits)
        const int cmax = (W.L.K / 32 + 255) / 256 <= 2 ? 4 : 2;   // row_launch1: chunks a thread x columns <= 8
        while (nt > 0) {
            const int c = nt >= cmax ? cmax : nt;
            mv_row_cols(c, W, m, yb, ys, out, os, s);
            yb += c * ys; out += c * os; nt -= c;
        }
        return;
    }
    static const bool v4one = getenv("G9_V4_NT1") != nullptr;   // ruby test: v4 matrices one column a launch
    const int mask = q8_nt_mask(W.L.type);
    while (nt > 0) {
        int c = v4one ? 1 : nt >= 8 ? 8 : nt >= 4 ? 4 : nt == 3 ? 3 : nt >= 2 ? 2 : 1;
        c = mv_v4_max(W.L.type, c);
        while (c > 1 && !(mask >> c & 1)) c = c == 8 ? 4 : c - 1;
        if (c == 8) dispatch_q8<8>(W, m, yb, ys, out, os, ks, ps, s);
        else if (c == 4) dispatch_q8<4>(W, m, yb, ys, out, os, ks, ps, s);
        else if (c == 3) dispatch_q8<3>(W, m, yb, ys, out, os, ks, ps, s);
        else if (c == 2) dispatch_q8<2>(W, m, yb, ys, out, os, ks, ps, s);
        else dispatch_q8<1>(W, m, yb, ys, out, os, ks, ps, s);
        yb += c * ys; out += c * os; nt -= c;
    }
}

void mv_f32(const DevMat & W, int64_t m, const float * x, int64_t xs, float * out, int64_t os, int nt, hipStream_t s) {
    while (nt > 0) {
        const int c = nt >= 4 ? 4 : nt >= 2 ? 2 : 1;
        if (c == 4) dispatch_f<4>(W, m, x, xs, out, os, s);
        else if (c == 2) dispatch_f<2>(W, m, x, xs, out, os, s);
        else dispatch_f<1>(W, m, x, xs, out, os, s);
        x += c * xs; out += c * os; nt -= c;
    }
}

// exported to the other TUs (mv_ids.hip: items_nt, mv.hip: nothing)
int mv_q8_nt_mask(ggml_type t) { return q8_nt_mask(t); }

} // namespace g9
