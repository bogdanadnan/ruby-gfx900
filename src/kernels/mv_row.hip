// The ROW layout kernels (mv_row.inc): the fork's per-type matvecs, the fused GLU and the R4 pseudo
// types. Split out of mv.hip so the kernels compile in parallel TUs.
#include "mv_prelude.inc"
#include "mv_row.inc"

static bool row_type(ggml_type t) {
    switch (t) {
#define C(T) case T: return RowOk<T>::ok;
        C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_IQ4_XS) C(GGML_TYPE_Q6_K) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_Q3_K)
        C(GGML_TYPE_IQ3_S) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ2_XXS)
        C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_Q2_K) C(GGML_TYPE_IQ1_S)
#undef C
        default: return false;
    }
}

bool row_possible(ggml_type t, int64_t K, int64_t n_mat) {
    static const bool iq1 = !getenv("G9_ROW_IQ1") || atoi(getenv("G9_ROW_IQ1")) != 0;
    if (t == GGML_TYPE_IQ1_S && !iq1) return false;
    return row_type(t) && n_mat == 1 && K % 256 == 0 && K <= 32768;   // the fork's rules (no expert ids yet)
}

static ggml_type r4_ptype(const V4Layout & L) {   // the kernel type of a ROW matrix (R4: a ruby pseudo type)
    switch (L.r4) { case 1: return G9_R4X; case 2: return G9_R4S; case 3: return G9_R42; case 4: case 5: return G9_R42H; default: return L.type; }
}

int row_kernel_type(const V4Layout & L) { return (int) (L.row ? r4_ptype(L) : L.type); }

template <int NC>
static void dispatch_row(const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    bool ran = false;
    switch (r4_ptype(L)) {
#define C(T) case T: ran = row_launch<T, NC>(W.mat(m), (const block_q8_1 *) y, out, (int) L.K, (int) L.N, L.row_bytes, ys, os, s); break;
        C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_IQ4_XS) C(GGML_TYPE_Q6_K) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_Q3_K)
        C(GGML_TYPE_IQ3_S) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ2_XXS)
        C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_Q2_K) C(G9_R4X) C(G9_R4S) C(G9_R42) C(G9_R42H) C(GGML_TYPE_IQ1_S)
#undef C
        default: break;
    }
    if (!ran) throw std::runtime_error(std::string("mv_q8: ROW layout has no kernel for ") + ggml_type_name(L.type));
}

bool mv_q8_glu_ok(const DevMat & up, const DevMat & gate) {
    static const bool off = getenv("G9_NO_GLU") != nullptr;
    const V4Layout & L = up.L;
    if (off || !L.row || !gate.L.row || gate.L.type != L.type || gate.L.r4 != L.r4 || gate.L.K != L.K || gate.L.N != L.N) return false;
    if ((L.K / 32 + 255) / 256 > 8) return false;   // row_launch1: cpt * 1 <= 8
    switch (r4_ptype(L)) {
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_IQ4_XS: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ4_NL: case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ3_S: case GGML_TYPE_Q1_0: case GGML_TYPE_Q2_0: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS: case GGML_TYPE_Q2_K: case G9_R4X: case G9_R4S: case G9_R42: case G9_R42H: case GGML_TYPE_IQ1_S: return true;
        default: return false;
    }
}

bool mv_q8_glu(const DevMat & up, const DevMat & gate, const void * y, float * out, hipStream_t s) {
    static const bool off = getenv("G9_NO_GLU") != nullptr;
    const V4Layout & L = up.L;
    if (off || !L.row || !gate.L.row || gate.L.type != L.type || gate.L.r4 != L.r4 || gate.L.K != L.K || gate.L.N != L.N) return false;
    switch (r4_ptype(L)) {
#define C(T) case T: return row_launch_glu<T>(up.mat(0), gate.mat(0), (const block_q8_1 *) y, out, (int) L.K, (int) L.N, L.row_bytes, s);
        C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K) C(GGML_TYPE_IQ4_XS) C(GGML_TYPE_Q6_K) C(GGML_TYPE_IQ4_NL) C(GGML_TYPE_Q3_K)
        C(GGML_TYPE_IQ3_S) C(GGML_TYPE_Q1_0) C(GGML_TYPE_Q2_0) C(GGML_TYPE_IQ2_S) C(GGML_TYPE_IQ3_XXS) C(GGML_TYPE_IQ2_XXS)
        C(GGML_TYPE_IQ2_XS) C(GGML_TYPE_Q2_K) C(G9_R4X) C(G9_R4S) C(G9_R42) C(G9_R42H) C(GGML_TYPE_IQ1_S)
#undef C
        default: return false;
    }
}

// the ROW columns of mv_q8 (dispatch_row) and mv_wide's 5 / 6 column Q6_K case
void mv_row_cols(int nc, const DevMat & W, int64_t m, const void * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    if (nc == 4) dispatch_row<4>(W, m, y, ys, out, os, s);
    else if (nc == 3) dispatch_row<3>(W, m, y, ys, out, os, s);
    else if (nc == 2) dispatch_row<2>(W, m, y, ys, out, os, s);
    else dispatch_row<1>(W, m, y, ys, out, os, s);
}

bool mv_row_q6k(int nc, const DevMat & W, int64_t m, const block_q8_1 * y, float * out, int64_t ys, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    if (nc == 5) return row_launch<GGML_TYPE_Q6_K, 5>(W.mat(m), y, out, (int) L.K, (int) L.N, L.row_bytes, ys, os, s);
    if (nc == 6) return row_launch<GGML_TYPE_Q6_K, 6>(W.mat(m), y, out, (int) L.K, (int) L.N, L.row_bytes, ys, os, s);
    return false;
}

template <int NT>
static bool mv_row_wide8(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    if ((L.K / 32 + 255) / 256 != 1) return false;   // one chunk a lane: NT columns of activations in registers
#define C(T) case T: return row_launch<T, NT>(W.mat(m), y, out, (int) L.K, (int) L.N, L.row_bytes, ys, os, s);
    if constexpr (NT == 5 || NT == 8) switch (r4_ptype(L)) {
        C(G9_R4X) C(G9_R4S) C(GGML_TYPE_IQ4_XS) C(GGML_TYPE_IQ2_XXS)
        default: break;
    }
    if constexpr (NT == 5 || NT == 6) switch (r4_ptype(L)) {
        C(GGML_TYPE_Q4_K) C(GGML_TYPE_Q5_K)
        default: break;
    }
    if constexpr (NT == 5) switch (r4_ptype(L)) {
        C(GGML_TYPE_Q3_K) C(GGML_TYPE_IQ1_S) C(GGML_TYPE_Q2_K)
        default: break;
    }
#undef C
    return false;
}

// the ROW wide cases of mv_wide8 (mv_fast.hip)
bool mv_row_wide(int nt, const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t s) {
    switch (nt) {
        case 5: return mv_row_wide8<5>(W, m, y, ys, out, os, s);
        case 6: return mv_row_wide8<6>(W, m, y, ys, out, os, s);
        case 7: return mv_row_wide8<7>(W, m, y, ys, out, os, s);
        case 8: return mv_row_wide8<8>(W, m, y, ys, out, os, s);
        default: return false;
    }
}

} // namespace g9
