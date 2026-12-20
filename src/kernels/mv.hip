// Matrix-vector products on v4-packed weights: this file keeps the layout rules (pick_layout), the
// tune table and quantize_q8_1. The kernels and their launches are in mv_fast.hip (v4 / fast, mv_q8,
// mv_f32), mv_row.hip (the ROW layout), mv_mmq.hip (the MMQ prefill items) and mv_ids.hip (the MoE
// decode and items matvecs); the shared declarations are in mv_prelude.inc.
#include "mv_prelude.inc"

bool DevMat::quant() const {
    return !(L.type == GGML_TYPE_F32 || L.type == GGML_TYPE_F16 || L.type == GGML_TYPE_BF16);
}

// ggml-cuda quantize_q8_1 math: d = amax / 127, q = round(x / d), ds = (d, d * sum q)
__global__ void k_quantize_q8_1(const float * __restrict__ x, block_q8_1 * __restrict__ y, int64_t K, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n % 32 == 0, so whole 32-groups exit together
    const float xi = x[i];
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    const int64_t t = i / K, k = i % K;
    block_q8_1 * b = y + t * (K / QK8_1) + k / QK8_1;
    b->qs[k % QK8_1] = q;
    if (k % QK8_1 == 0) b->ds = make_half2(d, d * sum);
}

void quantize_q8_1(const float * x, void * y, int64_t K, int nt, hipStream_t s) {
    const int64_t n = K * nt;
    k_quantize_q8_1<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, (block_q8_1 *) y, K, n);
}

bool g_generic = getenv("G9_GENERIC") != nullptr;
void mv_force_generic(bool on) { g_generic = on; }

// ---- tune table (tune_get / tune_set / tune_load in mv.h): -1 = unset (the built-in rule)
static int g_tune[TUNE_NKEYS][GGML_TYPE_COUNT];
static std::unordered_map<uint64_t, int> g_tune_shape;   // (key, type, N, K) entries
static bool g_tune_init = [] { for (auto & r : g_tune) for (int & v : r) v = -1; return true; }();
static const char * const g_tune_names[TUNE_NKEYS] = {"mv_s", "ids_s", "ks", "mmq_on", "mmq_nc", "mmq_k", "gks"};
static uint64_t tune_shape_key(int k, int t, int64_t N, int64_t K) {
    return (uint64_t) k << 56 | (uint64_t) t << 48 | ((uint64_t) N & 0xFFFFFF) << 24 | ((uint64_t) K & 0xFFFFFF);
}
static bool g_tune_rec = false;
static std::unordered_map<uint64_t, int64_t> g_tune_seen;   // tune_record: lookups by (key, type, N, K)
void tune_record(bool on) { g_tune_rec = on; if (on) g_tune_seen.clear(); }
std::string tune_seen() {
    std::string s;
    char b[256];
    for (auto & e : g_tune_seen) {
        const uint64_t x = e.first;
        snprintf(b, sizeof b, "%s %s/%lldx%lld %lld\n", g_tune_names[x >> 56], ggml_type_name((ggml_type) (x >> 48 & 0xFF)),
                 (long long) (x >> 24 & 0xFFFFFF), (long long) (x & 0xFFFFFF), (long long) e.second);
        s += b;
    }
    return s;
}
int tune_get(TuneKey k, ggml_type t, int64_t N, int64_t K) {
    if (g_tune_rec) ++g_tune_seen[tune_shape_key(k, t, N, K)];
    if (!g_tune_shape.empty() && N > 0) {
        auto it = g_tune_shape.find(tune_shape_key(k, t, N, K));
        if (it != g_tune_shape.end()) return it->second;
    }
    return t >= 0 && t < GGML_TYPE_COUNT ? g_tune[k][t] : -1;
}
bool tune_set(const std::string & key, const std::string & type, int v, std::string * err) {
    int k = -1;
    for (int i = 0; i < TUNE_NKEYS; ++i) if (key == g_tune_names[i]) k = i;
    if (k < 0) { if (err) *err = "unknown tune key " + key; return false; }
    std::string tn = type;
    int64_t N = 0, K = 0;
    const size_t sl = type.find('/');   // TYPE/NxK: one matrix shape
    if (sl != std::string::npos) {
        tn = type.substr(0, sl);
        if (sscanf(type.c_str() + sl + 1, "%lldx%lld", (long long *) &N, (long long *) &K) != 2) { if (err) *err = "bad shape " + type; return false; }
    }
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * nm = ggml_type_name((ggml_type) t);
        if (tn != "*" && (!nm || tn != nm)) continue;
        if (N > 0) { if (v < 0) g_tune_shape.erase(tune_shape_key(k, t, N, K)); else g_tune_shape[tune_shape_key(k, t, N, K)] = v; }
        else g_tune[k][t] = v;
        if (tn != "*") return true;
    }
    if (tn != "*") { if (err) *err = "unknown type " + tn; return false; }
    return true;
}
int tune_load(const std::string & path) {
    FILE * f = fopen(path.c_str(), "r");
    if (!f) return -1;
    char line[512];
    int n = 0;
    while (fgets(line, sizeof line, f)) {
        char key[64], type[128];
        int v;
        if (line[0] == '#' || sscanf(line, "%63s %127s %d", key, type, &v) != 3) continue;
        std::string err;
        if (tune_set(key, type, v, &err)) ++n; else fprintf(stderr, "tune %s: %s\n", path.c_str(), err.c_str());
    }
    fclose(f);
    return n;
}
std::string tune_dump() {
    std::string s;
    char b[256];
    for (int k = 0; k < TUNE_NKEYS; ++k)
        for (int t = 0; t < GGML_TYPE_COUNT; ++t)
            if (g_tune[k][t] >= 0) { snprintf(b, sizeof b, "%s %s %d\n", g_tune_names[k], ggml_type_name((ggml_type) t), g_tune[k][t]); s += b; }
    for (auto & e : g_tune_shape) {
        const uint64_t x = e.first;
        snprintf(b, sizeof b, "%s %s/%lldx%lld %d\n", g_tune_names[x >> 56], ggml_type_name((ggml_type) (x >> 48 & 0xFF)),
                 (long long) (x >> 24 & 0xFFFFFF), (long long) (x & 0xFFFFFF), e.second);
        s += b;
    }
    return s;
}

static bool g_multi = false;   // mv_set_multi

V4Layout pick_layout(ggml_type t, int64_t K, int64_t N, int64_t n_mat) {
    static const char * env0 = getenv("G9_LAYOUT");
    const char * env = env0 ? env0 : g_multi ? "row" : nullptr;   // multi-column use (MTP verify): ROW wherever it applies
    const bool can = row_possible(t, K, n_mat);
    // the fork's speed is the floor: ROW wherever it applies, except the shapes where v4 measured faster
    // (g9-mvtest side by side on the 4 Qwen3.8-27B files, 2026-11-29, baseline/20261129-2137/cmp-all.txt). ffn gate/up
    // (5120 x 17408) stay ROW for IQ4_XS / Q4_K / Q5_K (v4 0-4% ahead alone) so the fused gate+up+SWIGLU kernel runs.
    // q8_0 matrices of <= 64 rows (ssm_alpha / ssm_beta): raw rows for the fused GDN kernel (no matvec takes them)
    if (t == GGML_TYPE_Q8_0 && N <= 64 && n_mat == 1 && !getenv("G9_NO_FUSE")) return row_layout(t, K, N, n_mat);
    bool row = can;
    if (can && N > 1024) {
        const bool down = K >= 2 * N, gu = K == 5120 && N == 17408;   // down: the ffn_down shape (17408 x 5120)
        switch (t) {
            case GGML_TYPE_IQ2_S:  row = N == 12288; break;                             // else v4 x1.1-1.3
            case GGML_TYPE_IQ2_XS: row = N == 5120 || N == 12288; break;                // else v4 x1.1-1.2
            case GGML_TYPE_IQ4_NL: row = false; break;                                  // v4 x1.1-1.3
            case GGML_TYPE_IQ4_XS: row = N == 12288 || K == 6144 || N > 65536 || gu; break;
            case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: row = !(down || N == 6144); break;
            case GGML_TYPE_Q2_K:   row = N <= 65536; break;                             // the tied 248320-row head: v4
            default: break;
        }
    }
    if (env && !strcmp(env, "v4")) row = false;
    if (env && !strcmp(env, "row")) row = can;
    // (ruby, g9-mvtest on every UD-IQ3_XXS shape at 1-4 columns, 2026-12-08, scratch/q27p/mvt) the IQ2 / IQ3 / IQ4_XS
    // ffn_down (K >= 2N) is faster on v4 at every column count (IQ3_S 17408x5120: 473 / 422 / 367 GB/s at 1 / 2 / 3
    // columns vs ROW 415 / 281 / 164; IQ4_XS 586 / 555 / 437 vs 524 / 376 / 218). Multi-column use (MTP verify):
    // IQ4_XS on v4 at every N > 1024 (5120x17408 2 / 3 columns 656 / 591 vs 530 / 363), and the IQ3 / IQ2_XXS
    // 17408-row gate / up (IQ3_XXS 469 / 412 vs 388 / 403). G9_LAYOUT_V4RULE=0: off.
    static const bool v4rule = !getenv("G9_LAYOUT_V4RULE") || atoi(getenv("G9_LAYOUT_V4RULE")) != 0;
    const bool iq = t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ3_XXS ||
                    t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ4_XS;
    if (v4rule && can && iq && N > 1024 && n_mat == 1 && !(env0 && (!strcmp(env0, "row") || !strcmp(env0, "v4")))) {
        if (K >= 2 * N) return v4_layout(t, K, N, n_mat);
        if (g_multi && (t == GGML_TYPE_IQ4_XS || (N == 17408 && (t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ2_XXS))))
            return v4_layout(t, K, N, n_mat);
    }
    // R4 (ruby): lossless 4-bit repack (repack.h) of the IQ3 / IQ2 matrices where it measured faster than both ROW and v4
    // (g9-mvtest on the 4 Qwen files, baseline/r4-20261130-0039 and r4iq2-20261130-0112). Never ffn_down (K >= 2N:
    // x0.75-1.0). IQ3_XXS / IQ3_S: every other shape. IQ2_XXS: not 6144 / 5120 rows (tie / x0.95). IQ2_XS / IQ2_S: not
    // 10240 (tie with v4) or 17408 (v4 x1.04-1.06). G9_R4 = 1 (default) IQ3 only, 2 IQ3 + IQ2, 0 off. IQ2 is off by
    // default: in the model it saves 0.1 ms a token (GSQ IQ2_S rocprof, IQ2 matvecs 9.84 -> 9.74 ms), decode unchanged.
    static const int r4 = getenv("G9_R4") ? atoi(getenv("G9_R4")) : 1;
    if (can && r4 && r4_type(t) && K < 2 * N && !(env && !strcmp(env, "v4"))) {
        bool use = t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S;
        if (r4 >= 2 && t == GGML_TYPE_IQ2_XXS) use = N <= 1024 || N >= 10240;
        if (r4 >= 2 && (t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S)) use = N <= 1024 || N == 5120 || N == 6144 || N == 12288;
        if (use) return row4_layout(t, K, N, n_mat);
    }
    return row ? row_layout(t, K, N, n_mat) : v4_layout(t, K, N, n_mat);
}

void mv_set_multi(bool on) {
    if (getenv("G9_MULTI") && !atoi(getenv("G9_MULTI"))) on = false;
    g_multi = on;
}

int mv_splits(const DevMat & W) {
    const V4Layout & L = W.L;
    if (L.row) return 1;
    const int tv = tune_get(TUNE_KS, L.type, L.Nf(), L.K);   // callers size the partials from this (<= 16)
    if (tv > 0) return std::min(tv, 16);
    if (L.rgf() >= 30) return 1;                       // enough row groups to fill the card
    const int S = waves_for(L);
    return (int) std::max<int64_t>(1, std::min<int64_t>(16, L.nsb() / S));
}

} // namespace g9
