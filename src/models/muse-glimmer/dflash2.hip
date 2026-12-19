// DFlash-2 drafter for Muse Glimmer 1.5 (dflash2.h). The graph follows llama.cpp's llama_model_dflash (MIT): build_inject
// (the ring), build_layers with build_dflash2_conv, build_logits and build_dflash2_selector; the walk follows
// common_speculative_impl_draft_dflash2::draft. The window attention, norms and q8_1 packing follow ruby's Qwen4 DFlash2
// (src/models/qwen4-35b-a3b/dflash2.hip), widened to 16 rows, 32 / 8 heads, a 2304-row ring and no causal mask.
#include "dflash2.h"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include "gemm.h"
#include "model.h"

namespace g9 {

using namespace dfl2;

static std::string B(int l, const char * s) { return "blk." + std::to_string(l) + "." + s; }

// ---------------------------------------------------------------------------------------------------------------------
// metadata

DFlash2Spec DFlash2Spec::read(const GGUFFile & f) {
    auto need = [&](bool ok, const std::string & what) { if (!ok) throw std::runtime_error("dflash2: " + f.path() + ": " + what); };
    need(f.arch() == "dflash", "architecture '" + f.arch() + "', not dflash");
    need(f.find("selector_hidden.weight") && f.find(B(0, "attn_conv_proj.weight")), "a DFlash drafter without the DFlash-2 selector / convolutions");
    DFlash2Spec s;
    s.n_layer = (int) f.get_int(".block_count");
    s.n_embd = (int) f.get_int(".embedding_length");
    s.n_ff = (int) f.get_int(".feed_forward_length");
    s.n_head = (int) f.get_int(".attention.head_count");
    s.n_head_kv = (int) f.get_int(".attention.head_count_kv");
    s.head_dim = (int) f.get_int(".attention.key_length");
    s.block_size = (int) f.get_int(".block_size");
    s.conv_kernel = (int) f.get_int(".conv_kernel_size");
    s.conv_group = (int) f.get_int(".conv_group_size");
    s.sel_rank = (int) f.get_int(".selector_rank");
    s.sel_top_k = (int) f.get_int(".selector_top_k");
    s.swa = (int) f.get_int(".attention.sliding_window", 0);
    s.causal = f.get_int(".attention.causal", 1) != 0;
    s.eps = (float) f.get_f(".attention.layer_norm_rms_epsilon");
    s.rope_base = (float) f.get_f(".rope.freq_base");
    s.logit_scale = (float) f.get_f(".logit_scale", 0.0);
    s.softcap = (float) f.get_f(".final_logit_softcapping", 0.0);
    s.softcap_post = f.get_int(".selector_softcap_after_correction", 0) != 0;
    s.mask_token = (int) f.get_int("tokenizer.ggml.mask_token_id", -1);
    const auto want = [&](int v, int w, const char * k) { need(v == w, std::string(k) + " = " + std::to_string(v) + ", this build expects " + std::to_string(w)); };
    want(s.n_layer, NL, "block_count"); want(s.n_embd, E, "embedding_length"); want(s.n_ff, F, "feed_forward_length");
    want(s.n_head, NH, "head_count"); want(s.n_head_kv, NKV, "head_count_kv"); want(s.head_dim, HD, "key_length");
    want((int) f.get_int(".attention.value_length", HD), HD, "value_length");
    want(s.block_size, T, "block_size"); want(s.conv_kernel, KC, "conv_kernel_size"); want(s.conv_group, GS, "conv_group_size");
    want(s.sel_rank, RK, "selector_rank"); want(s.sel_top_k, TOP, "selector_top_k"); want(s.swa, WIN, "sliding_window");
    need(!s.causal, "a causal drafter (this one attends to the whole block)");
    need(s.mask_token >= 0, "no tokenizer.ggml.mask_token_id");
    const auto pat = f.get_int_arr(".attention.sliding_window_pattern", NL);
    for (int l = 0; l < NL; ++l) need(pat[l] != 0, "layer " + std::to_string(l) + " is not a sliding-window layer");
    const auto tl = f.get_int_arr(".target_layers");
    need((int) tl.size() == NTAP, "target_layers: " + std::to_string(tl.size()) + " entries, expected 5");
    for (int i = 0; i < NTAP; ++i) { need(tl[i] >= 0, "a negative target layer"); s.taps[i] = (int) tl[i]; }
    // graph options llama.cpp would apply that this port does not: refuse rather than draft from a different graph
    for (const char * k : {".embedding_scale", ".attention.scale", ".attention.value_scale", ".rope.dimension_sections", ".attention.rope_pattern",
                           ".rope.scaling.type", ".rope.scale_linear", ".dsv4.hc_mult", ".hyper_connection.count", ".attention.kv_lora_rank"})
        need(!f.has(k), std::string("key ") + k + " (not supported by this port)");
    const std::string act = f.get_str(".hidden_activation", "silu");
    need(act == "silu", "hidden_activation " + act);
    const std::string tap = f.get_str(".target_feature_tap", "layer_input");
    need(tap == "layer_input", "target_feature_tap " + tap);
    const TensorInfo * pr = f.find("selector_predecessor.weight");
    s.n_vocab = pr ? pr->ne[1] : 0;
    return s;
}

const std::vector<Dfl2Expect> & dflash2_expected() {
    static const std::vector<Dfl2Expect> v = [] {
        std::vector<Dfl2Expect> e;
        const ggml_type Q = GGML_TYPE_Q4_K, BF = GGML_TYPE_BF16, TQ = GGML_TYPE_TQ1_0, F32 = GGML_TYPE_F32, NO = GGML_TYPE_COUNT;
        e.push_back({"selector_hidden.weight", {E, RK, 1}, BF, TQ, Dfl2Role::Small});
        e.push_back({"selector_predecessor.weight", {RK, -1, 1}, BF, TQ, Dfl2Role::SelRows});   // -1: the vocabulary
        e.push_back({"selector_successor.weight", {RK, -1, 1}, BF, TQ, Dfl2Role::SelRows});
        e.push_back({"fc.weight", {TW, E, 1}, Q, NO, Dfl2Role::MatQ4K});
        e.push_back({"enc.output_norm.weight", {E, 1, 1}, F32, NO, Dfl2Role::Vec});
        e.push_back({"output_norm.weight", {E, 1, 1}, F32, NO, Dfl2Role::Vec});
        for (int l = 0; l < NL; ++l) {
            e.push_back({B(l, "attn_conv_base"), {E, KC, 2}, F32, NO, Dfl2Role::ConvBase});
            e.push_back({B(l, "attn_conv_proj.weight"), {E, NPROJ, 1}, BF, TQ, Dfl2Role::Small});
            e.push_back({B(l, "attn_norm.weight"), {E, 1, 1}, F32, NO, Dfl2Role::Vec});
            e.push_back({B(l, "ffn_down.weight"), {F, E, 1}, Q, NO, Dfl2Role::MatQ4K});
            e.push_back({B(l, "ffn_gate.weight"), {E, F, 1}, Q, NO, Dfl2Role::MatQ4K});
            e.push_back({B(l, "ffn_up.weight"), {E, F, 1}, Q, NO, Dfl2Role::MatQ4K});
            e.push_back({B(l, "ffn_conv_base"), {E, KC, 2}, F32, NO, Dfl2Role::ConvBase});
            e.push_back({B(l, "ffn_conv_proj.weight"), {E, NPROJ, 1}, BF, TQ, Dfl2Role::Small});
            e.push_back({B(l, "ffn_norm.weight"), {E, 1, 1}, F32, NO, Dfl2Role::Vec});
            e.push_back({B(l, "attn_k_norm.weight"), {HD, 1, 1}, F32, NO, Dfl2Role::Vec});
            e.push_back({B(l, "attn_k.weight"), {E, NKV * HD, 1}, Q, NO, Dfl2Role::MatQ4K});
            e.push_back({B(l, "attn_output.weight"), {NH * HD, E, 1}, Q, NO, Dfl2Role::MatQ4K});
            e.push_back({B(l, "attn_q_norm.weight"), {HD, 1, 1}, F32, NO, Dfl2Role::Vec});
            e.push_back({B(l, "attn_q.weight"), {E, NH * HD, 1}, Q, NO, Dfl2Role::MatQ4K});
            e.push_back({B(l, "attn_v.weight"), {E, NKV * HD, 1}, Q, NO, Dfl2Role::MatQ4K});
        }
        return e;
    }();
    return v;
}

Dfl2Manifest dflash2_manifest(const GGUFFile & f) {
    Dfl2Manifest m;
    std::map<std::string, const Dfl2Expect *> want;
    for (const auto & e : dflash2_expected()) want[e.name] = &e;
    int64_t vocab = -1;
    for (const TensorInfo & t : f.tensors()) {
        m.type_counts[type_name(t.type)]++;
        m.bytes += t.nbytes;
        auto it = want.find(t.name);
        if (it == want.end()) { m.unexpected.push_back(t.name); continue; }
        const Dfl2Expect & e = *it->second;
        std::string why;
        if (t.type != e.type && t.type != e.alt)
            why = std::string("type ") + type_name(t.type) + ", expected " + type_name(e.type) + (e.alt != GGML_TYPE_COUNT ? std::string(" or ") + type_name(e.alt) : "");
        for (int d = 0; d < 3 && why.empty(); ++d) {
            int64_t w = e.ne[d];
            if (w == -1) { if (vocab < 0) vocab = t.ne[d]; w = vocab; }
            if (t.ne[d] != w) why = "ne[" + std::to_string(d) + "] = " + std::to_string(t.ne[d]) + ", expected " + std::to_string(w);
        }
        if (why.empty() && t.ne[3] != 1) why = "4-d";
        if (why.empty()) m.matched.push_back(t.name); else m.bad.push_back(t.name + ": " + why);
        want.erase(it);
    }
    for (auto & kv : want) m.missing.push_back(kv.first);
    return m;
}

DFlash2Host DFlash2Host::build(const GGUFFile & f, const DFlash2Spec & s) {
    const Dfl2Manifest m = dflash2_manifest(f);
    if (!m.ok()) {
        std::string why = "dflash2: " + f.path() + ": tensors do not match the Muse Glimmer 1.5 drafter:";
        for (auto & n : m.missing) why += " missing " + n + ";";
        for (auto & n : m.unexpected) why += " unexpected " + n + ";";
        for (auto & n : m.bad) why += " " + n + ";";
        throw std::runtime_error(why);
    }
    DFlash2Host h;
    for (const auto & e : dflash2_expected()) {
        const TensorInfo & t = f.at(e.name);
        if (e.role == Dfl2Role::Small) {
            h.small[e.name] = dflash2_small(t.type, f.data(t), t.ne[0], t.ne[1]);
        } else if (e.role == Dfl2Role::SelRows) {
            if (h.sel_type != GGML_TYPE_COUNT && h.sel_type != t.type) throw std::runtime_error("dflash2: selector tables of two types");
            h.sel_type = t.type;
            auto & dst = e.name == "selector_predecessor.weight" ? h.sel_pred : h.sel_succ;
            dst.assign(f.data(t), f.data(t) + t.nbytes);
            if (t.ne[1] != s.n_vocab) throw std::runtime_error("dflash2: selector tables of different vocabularies");
        }
    }
    h.conv_base.resize((size_t) NL * 2 * 2 * KC * E);
    for (int l = 0; l < NL; ++l)
        for (int k = 0; k < 2; ++k) {
            const TensorInfo & t = f.at(B(l, k ? "ffn_conv_base" : "attn_conv_base"));
            memcpy(h.conv_base.data() + ((size_t) l * 2 + k) * 2 * KC * E, f.data(t), t.nbytes);   // [side][tap][E]: the file's order
        }
    return h;
}

Dfl2Small dflash2_small(ggml_type t, const uint8_t * src, int64_t K, int64_t N) {
    if (K % TQ1_QK || N % 32) throw std::runtime_error("dflash2: a small matrix of " + std::to_string(K) + " x " + std::to_string(N));
    Dfl2Small r;
    r.type = t; r.K = K; r.N = N;
    if (t == GGML_TYPE_BF16) {
        r.bf.resize((size_t) K * N);
        memcpy(r.bf.data(), src, r.bf.size() * 2);
    } else if (t == GGML_TYPE_TQ1_0) {
        r.codes.resize(tq1r_code_bytes(K, N) / 4);
        r.d.resize(tq1r_scale_bytes(K, N) / 4);
        tq1r_pack(src, K, N, r.codes.data(), r.d.data());
    } else throw std::runtime_error(std::string("dflash2: small matrices are BF16 or TQ1_0, not ") + type_name(t));
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------
// the target's helpers

std::function<void(int32_t, float *)> DFlash2Target::embed_from(const GGUFFile & f, const TensorInfo & te) {
    const GGUFFile * pf = &f; const TensorInfo * pt = &te;
    return [pf, pt](int32_t id, float * row) { embed_row(*pf, *pt, id, row); };
}

std::function<void(const float *, const void *, int, float *, int64_t, hipStream_t)> DFlash2Target::lm_head_from(const DevMat & W) {
    const DevMat * pw = &W;
    return [pw](const float *, const void * hq8, int rows, float * logits, int64_t ld, hipStream_t st) {
        mv_q8(*pw, 0, hq8, E / 32, logits, ld, rows, st);
    };
}

// ---------------------------------------------------------------------------------------------------------------------
// kernels

namespace {

struct block_q8_1 { __half2 ds; int8_t qs[32]; };
static_assert(sizeof(block_q8_1) == 36, "q8_1");
constexpr int PW = 2 + HD;                                   // attention partial: max, sum, HD values
constexpr size_t PLANE = (size_t) CAP * HD;                  // halves of one [CAP][HD] ring plane

// element i (i % 32 = the thread's place in its half wave) of a row -> its q8_1 block (quantize_q8_1's numbers)
__device__ __forceinline__ void q8_lane(float v, block_q8_1 * y, int i) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    block_q8_1 * b = y + i / 32;
    b->qs[i % 32] = q;
    if (i % 32 == 0) b->ds = make_half2(d, d * sum);
}
__device__ __forceinline__ float wsum(float s) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
    return s;
}
__device__ __forceinline__ float bsum256(float s, float * sh) {
    s = wsum(s);
    if (threadIdx.x % 64 == 0) sh[threadIdx.x / 64] = s;
    __syncthreads();
    return sh[0] + sh[1] + sh[2] + sh[3];
}

constexpr int EJ = E / 256;   // 26 elements a thread in the row kernels

__global__ void __launch_bounds__(256) k_fill_mask(const float * __restrict__ m, float * __restrict__ x) {   // grid (EJ, T - 1): rows 1..
    const int i = blockIdx.x * 256 + threadIdx.x;
    x[(size_t) (blockIdx.y + 1) * E + i] = m[i];
}

// rows: xn = rms(x) w (xn may be null), q = its q8_1. A block a row
__global__ void __launch_bounds__(256) k_norm(const float * __restrict__ x, const float * __restrict__ w, float eps, float * __restrict__ xn,
                                              block_q8_1 * __restrict__ q) {
    __shared__ float sh[4];
    const float * xr = x + (size_t) blockIdx.x * E;
    float v[EJ], s = 0.0f;
#pragma unroll
    for (int j = 0; j < EJ; ++j) { v[j] = xr[j * 256 + threadIdx.x]; s += v[j] * v[j]; }
    const float sc = rsqrtf(bsum256(s, sh) / E + eps);
#pragma unroll
    for (int j = 0; j < EJ; ++j) {
        const int i = j * 256 + threadIdx.x;
        const float y = sc * v[j] * w[i];
        if (xn) xn[(size_t) blockIdx.x * E + i] = y;
        q8_lane(y, q + (size_t) blockIdx.x * (E / 32), i);
    }
}

// conv side 0 of xn -> q8_1 (the next matvecs' input). A block a row
__global__ void __launch_bounds__(256) k_conv0(const float * __restrict__ xn, const float * __restrict__ dyn, const float * __restrict__ base,
                                               block_q8_1 * __restrict__ q) {
#pragma unroll
    for (int j = 0; j < EJ; ++j) {
        const int i = j * 256 + threadIdx.x;
        q8_lane(conv_elem(xn, dyn, base, blockIdx.x, 0, i), q + (size_t) blockIdx.x * (E / 32), i);
    }
}
// x += conv side 1 of o; xn = rms(x) w and its q8_1
__global__ void __launch_bounds__(256) k_conv1(const float * __restrict__ o, const float * __restrict__ dyn, const float * __restrict__ base,
                                               float * __restrict__ x, const float * __restrict__ w, float eps, float * __restrict__ xn,
                                               block_q8_1 * __restrict__ q) {
    __shared__ float sh[4];
    const int row = blockIdx.x;
    float v[EJ], s = 0.0f;
#pragma unroll
    for (int j = 0; j < EJ; ++j) {
        const int i = j * 256 + threadIdx.x;
        v[j] = x[(size_t) row * E + i] + conv_elem(o, dyn, base, row, 1, i);   // conv reads o (rows row, row - 1), never x
        x[(size_t) row * E + i] = v[j];
        s += v[j] * v[j];
    }
    const float sc = rsqrtf(bsum256(s, sh) / E + eps);
#pragma unroll
    for (int j = 0; j < EJ; ++j) {
        const int i = j * 256 + threadIdx.x;
        const float y = sc * v[j] * w[i];
        xn[(size_t) row * E + i] = y;
        q8_lane(y, q + (size_t) row * (E / 32), i);
    }
}
__global__ void __launch_bounds__(256) k_glu(const float * __restrict__ g, const float * __restrict__ u, block_q8_1 * __restrict__ q) {   // grid (F / 256, rows)
    const int i = blockIdx.x * 256 + threadIdx.x;
    const size_t a = (size_t) blockIdx.y * F + i;
    const float z = g[a];
    q8_lane(z / (1.0f + expf(-z)) * u[a], q + (size_t) blockIdx.y * (F / 32), i);
}

// rms norm h w, then NeoX rope at pos (pairs r, r + 64) of one 128-wide head; 64 threads
__device__ __forceinline__ float2 norm_rope(const float * h, const float * w, float eps, float base, int pos) {
    const int r = threadIdx.x;
    const float a = h[r], b = h[r + 64], s = rsqrtf(wsum(a * a + b * b) / HD + eps);
    const float an = s * a * w[r], bn = s * b * w[r + 64];
    float sn, cs;
    sincosf((float) pos * powf(base, -2.0f * r / HD), &sn, &cs);
    return make_float2(an * cs - bn * sn, bn * cs + an * sn);
}
__global__ void __launch_bounds__(64) k_qk(float * __restrict__ q, const float * __restrict__ qw, float * __restrict__ k, const float * __restrict__ kw,
                                           float eps, float base, int pos) {   // grid (NH + NKV, T)
    const int hb = blockIdx.x, row = blockIdx.y;
    float * h = hb < NH ? q + ((size_t) row * NH + hb) * HD : k + ((size_t) row * NKV + hb - NH) * HD;
    const float2 v = norm_rope(h, hb < NH ? qw : kw, eps, base, pos + row);
    h[threadIdx.x] = v.x; h[threadIdx.x + 64] = v.y;
}

// ring rows of n fed rows at positions pos0 .. : grid (NL * NKV, n). fk / fv [NL][ING][NKV * HD]
struct KNorms { const float * w[NL]; };
__global__ void __launch_bounds__(64) k_store(const float * __restrict__ fk, const float * __restrict__ fv, KNorms kn, __half * __restrict__ ring,
                                              int pos0, float eps, float base) {
    const int l = blockIdx.x / NKV, kv = blockIdx.x % NKV, r = blockIdx.y, t = threadIdx.x, pos = pos0 + r;
    const size_t src = (((size_t) l * ING + r) * NKV + kv) * HD;
    const float2 k = norm_rope(fk + src, kn.w[l], eps, base, pos);
    __half * K = ring + ((size_t) l * NKV + kv) * 2 * PLANE + (size_t) (pos % CAP) * HD, * V = K + PLANE;
    K[t] = __float2half_rn(k.x); K[t + 64] = __float2half_rn(k.y);
    V[t] = __float2half_rn(fv[src + t]); V[t + 64] = __float2half_rn(fv[src + t + 64]);
}

struct AttnA { const __half * ring; int pos, lo, n, cks; };
// window attention, no causal mask: grid (NSPL key ranges, NH / 2 head pairs). 256 threads = 32 queries (2 heads x 16 rows)
// x 8 lanes of 16 dims; keys 16 at a time through LDS: the ring rows [lo, lo + n) (positions), then the block's own 16
// rows. A ring key at position kp is seen by row r iff pos + r - kp < WIN; every block key is seen by every row.
__global__ void __launch_bounds__(256) k_attn(const float * __restrict__ q, const float * __restrict__ kb, const float * __restrict__ vb, int l,
                                              AttnA a, float * __restrict__ part) {
    __shared__ float4 ks[16][HD / 4], vs[16][HD / 4];
    const int sp = blockIdx.x;
    const int lo = a.lo, ns = a.n, total = ns + T, cks = a.cks;
    const int th = threadIdx.x, qi = th >> 3, g = th & 7, r = qi & 15, h = blockIdx.y * 2 + (qi >> 4), kv = h / GQA;
    const __half * K = a.ring + ((size_t) l * NKV + kv) * 2 * PLANE, * Vr = K + PLANE;
    const float4 * qr4 = (const float4 *) (q + ((size_t) r * NH + h) * HD);
    constexpr float SC = 1.4426950408889634f / 11.313708498984761f;   // log2(e) / sqrt(128)
    float4 qr[4], acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { const float4 v = qr4[8 * j + g]; qr[j] = make_float4(v.x * SC, v.y * SC, v.z * SC, v.w * SC); acc[j] = make_float4(0, 0, 0, 0); }
    float m = -3e30f, sum = 0.0f;
    const int p_lo = sp * cks, p_hi = min(total, p_lo + cks), lt = th >> 4, lc = th & 15;
    for (int p0 = p_lo; p0 < p_hi; p0 += 16) {
        const int p = p0 + lt;
        float k8[8] = {}, v8[8] = {};
        if (p < p_hi) {
            if (p >= ns) {
                const size_t o = ((size_t) (p - ns) * NKV + kv) * HD + lc * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) { k8[j] = kb[o + j]; v8[j] = vb[o + j]; }
            } else {
                const size_t o = (size_t) ((lo + p) % CAP) * HD + lc * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) { k8[j] = __half2float(K[o + j]); v8[j] = __half2float(Vr[o + j]); }
            }
        }
        __syncthreads();
        ks[lt][2 * lc] = make_float4(k8[0], k8[1], k8[2], k8[3]); ks[lt][2 * lc + 1] = make_float4(k8[4], k8[5], k8[6], k8[7]);
        vs[lt][2 * lc] = make_float4(v8[0], v8[1], v8[2], v8[3]); vs[lt][2 * lc + 1] = make_float4(v8[4], v8[5], v8[6], v8[7]);
        __syncthreads();
        float d[16], e8[8], e4[4], s[2];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float x = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) { const float4 c = ks[k][8 * j + g]; x += qr[j].x * c.x; x += qr[j].y * c.y; x += qr[j].z * c.z; x += qr[j].w * c.w; }
            d[k] = x;
        }
        // reduce-scatter over the 8 lanes: lane g ends with the scores of keys 2 g and 2 g + 1
#pragma unroll
        for (int k = 0; k < 8; ++k) { const bool hi = g & 4; e8[k] = (hi ? d[8 + k] : d[k]) + __shfl_xor(hi ? d[k] : d[8 + k], 4, 8); }
#pragma unroll
        for (int k = 0; k < 4; ++k) { const bool hi = g & 2; e4[k] = (hi ? e8[4 + k] : e8[k]) + __shfl_xor(hi ? e8[k] : e8[4 + k], 2, 8); }
#pragma unroll
        for (int k = 0; k < 2; ++k) { const bool hi = g & 1; s[k] = (hi ? e4[2 + k] : e4[k]) + __shfl_xor(hi ? e4[k] : e4[2 + k], 1, 8); }
        float tm = -3e30f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int pk = p0 + 2 * g + k;
            const bool ok = pk < p_hi && (pk >= ns || a.pos + r - (lo + pk) < WIN);
            s[k] = ok ? s[k] : -3e30f;
            tm = fmaxf(tm, s[k]);
        }
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor(tm, o, 8));
        const float mn = fmaxf(m, tm), corr = m < -1e30f ? 0.0f : exp2f(m - mn);
        float pw[2], ls = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) { pw[k] = s[k] > -1e30f ? exp2f(s[k] - mn) : 0.0f; ls += pw[k]; }
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) ls += __shfl_xor(ls, o, 8);
        sum = sum * corr + ls;
        m = mn;
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[j].x *= corr; acc[j].y *= corr; acc[j].z *= corr; acc[j].w *= corr; }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float w = __shfl(k & 1 ? pw[1] : pw[0], k >> 1, 8);
#pragma unroll
            for (int j = 0; j < 4; ++j) { const float4 c = vs[k][8 * j + g]; acc[j].x += w * c.x; acc[j].y += w * c.y; acc[j].z += w * c.z; acc[j].w += w * c.w; }
        }
    }
    float * o = part + (((size_t) sp * NH + h) * T + r) * PW;
    if (g == 0) { o[0] = m; o[1] = sum; }
#pragma unroll
    for (int j = 0; j < 4; ++j) { const int b = 2 + (8 * j + g) * 4; o[b] = acc[j].x; o[b + 1] = acc[j].y; o[b + 2] = acc[j].z; o[b + 3] = acc[j].w; }
}
__global__ void __launch_bounds__(128) k_merge(const float * __restrict__ part, block_q8_1 * __restrict__ q, int nsp) {   // grid (NH, T)
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    const float * Bp = part + ((size_t) h * T + r) * PW;
    constexpr size_t ST = (size_t) NH * T * PW;
    float m = -3e30f, l = 0.0f, o = 0.0f;
    for (int s = 0; s < nsp; ++s) m = fmaxf(m, Bp[s * ST]);
    for (int s = 0; s < nsp; ++s) {
        const float * p = Bp + s * ST;
        if (p[0] <= -1e30f) continue;
        const float e = exp2f(p[0] - m);
        l += p[1] * e; o += p[2 + d] * e;
    }
    q8_lane(o / l, q + (size_t) r * (NH * HD / 32), h * HD + d);
}

// small-matrix matvec of up to 16 fp32 columns: out[t][n] (ldo floats apart) = sum_k W[n][k] x[t][k]. grid N / 32, 256
// threads = 32 rows x 8 lanes; a lane owns 32 of each 256 weights (TQ1R: two code dwords and the block scale; BF16: 64
// bytes of its row) and all 16 columns; x tiles through LDS. Per lane: sum of 32 in j order (x scale), blocks in order,
// then the 8 lanes by xor 1, 2, 4.
template <bool TQ>
__global__ void __launch_bounds__(256) k_smv(const uint32_t * __restrict__ codes, const float * __restrict__ dsc, const uint16_t * __restrict__ bf,
                                             int nb, const float * __restrict__ x, int64_t ldx, int nt, float * __restrict__ out, int64_t ldo) {
    __shared__ float xs[T][8][33];
    const int tid = threadIdx.x, s = tid & 7, row = blockIdx.x * 32 + (tid >> 3);
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        __syncthreads();
#pragma unroll
        for (int t = 0; t < T; ++t) xs[t][tid >> 5][tid & 31] = t < nt ? x[(size_t) t * ldx + (size_t) b * TQ1_QK + tid] : 0.0f;
        __syncthreads();
        if (TQ) {
            const uint2 c = *(const uint2 *) (codes + ((size_t) row * nb + b) * TQ1R_WORDS + 2 * s);
            const float dd = dsc[(size_t) row * nb + b];
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] += dd * tq1r_dot32(c.x, c.y, &xs[t][s][0]);
        } else {
            union { uint4 q[4]; uint16_t h[32]; } w;
            const uint4 * src = (const uint4 *) (bf + (size_t) row * nb * TQ1_QK + (size_t) b * TQ1_QK + 32 * s);
#pragma unroll
            for (int j = 0; j < 4; ++j) w.q[j] = src[j];
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t] += bf16_dot32(w.h, &xs[t][s][0]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
        v += __shfl_xor(v, 1, 8); v += __shfl_xor(v, 2, 8); v += __shfl_xor(v, 4, 8);
        acc[t] = v;
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
        if (t % 8 == s && t < nt) out[(size_t) t * ldo + row] = acc[t];
}

// top-k, pass 1: grid (NSEG, rows). The TOP best (value after the logit transform, then id) of a segment of a row
__global__ void __launch_bounds__(256) k_topk1(const float * __restrict__ logits, int64_t ld, int nv, float scale, float cap,
                                               float * __restrict__ pv, int * __restrict__ pid) {
    __shared__ float sv[4]; __shared__ int si[4]; __shared__ int win;
    const int row = blockIdx.y, seg = blockIdx.x, tid = threadIdx.x, lane = tid & 63, w = tid >> 6;
    const int L = (nv + NSEG - 1) / NSEG, beg = seg * L, end = min(nv, beg + L);
    float v[TOP]; int id[TOP];
#pragma unroll
    for (int j = 0; j < TOP; ++j) { v[j] = -INFINITY; id[j] = 0x7fffffff; }
    const float * lr = logits + (size_t) row * ld;
    for (int j = beg + tid; j < end; j += 256) {
        const float xv = logit_xform(lr[j], scale, cap);
        if (xv == xv) topk_push(v, id, xv, j);
    }
    for (int k = 0; k < TOP; ++k) {
        float bv = v[0]; int bi = id[0];
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 64); const int oi = __shfl_xor(bi, o, 64);
            if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[w] = bv; si[w] = bi; }
        __syncthreads();
        if (tid == 0) {
            float cv = sv[0]; int ci = si[0];
            for (int q = 1; q < 4; ++q) if (better(sv[q], si[q], cv, ci)) { cv = sv[q]; ci = si[q]; }
            const size_t o = ((size_t) row * NSEG + seg) * TOP + k;
            pv[o] = cv; pid[o] = ci; win = ci;
        }
        __syncthreads();
        if (id[0] == win) topk_pop(v, id);
    }
}
// top-k, pass 2: grid rows, NSEG * TOP = 256 threads, one candidate each: its rank among the row's 256 is its place
__global__ void __launch_bounds__(256) k_topk2(const float * __restrict__ pv, const int * __restrict__ pid, int * __restrict__ cid,
                                               float * __restrict__ cval) {
    __shared__ float sv[NSEG * TOP]; __shared__ int si[NSEG * TOP];
    const int row = blockIdx.x, i = threadIdx.x;
    const float v = pv[(size_t) row * NSEG * TOP + i]; const int id = pid[(size_t) row * NSEG * TOP + i];
    sv[i] = v; si[i] = id;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < NSEG * TOP; ++j) rank += better(sv[j], si[j], v, id);
    if (rank < TOP) { cid[row * TOP + rank] = id; cval[row * TOP + rank] = v; }
}

// the selector lattice: grid P positions (position i + 1 of the block), 256 threads. Predecessors: the anchor (i = 0)
// or position i's candidates; scores [pred][cand] = lattice_score(pred row * gate, succ row, unary)
__global__ void __launch_bounds__(256) k_lattice(const int * __restrict__ cid, const float * __restrict__ cval, const float * __restrict__ gate,
                                                 const uint8_t * __restrict__ tpred, const uint8_t * __restrict__ tsucc, bool tq1, int anchor,
                                                 float cap_post, LatticeRow * __restrict__ lat) {
    __shared__ float cond[TOP][RK + 1], succ[TOP][RK + 1];
    const int i = blockIdx.x, e = threadIdx.x, np = i == 0 ? 1 : TOP;
    const float gv = gate[(size_t) i * RK + e];
    for (int p = 0; p < np; ++p) {
        const int tok = i == 0 ? anchor : cid[(i - 1) * TOP + p];
        cond[p][e] = sel_value(tpred, tq1, tok, e) * gv;
    }
    for (int c = 0; c < TOP; ++c) succ[c][e] = sel_value(tsucc, tq1, cid[i * TOP + c], e);
    __syncthreads();
    const int p = e >> 4, c = e & 15;
    if (p < np) {
        const float s = lattice_score(cond[p], succ[c], cval[i * TOP + c], cap_post);
        if (np == 1) for (int pp = 0; pp < TOP; ++pp) lat[i].s[pp][c] = s;   // llama.cpp repeats the anchor's row
        else lat[i].s[p][c] = s;
    }
    if (e < TOP) lat[i].id[e] = cid[i * TOP + e];
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// the drafter

DFlash2Drafter::DFlash2Drafter(const std::string & path, int64_t n_vocab, DFlash2Target target, hipStream_t st, Opts o)
    : tgt_(std::move(target)), opt_(o), st_(st) {
    if (!tgt_.embed || !tgt_.lm_head) throw std::runtime_error("dflash2: the target's embed and lm_head are both needed");
    GGUFFile f;
    f.open(path);
    spec_ = DFlash2Spec::read(f);
    if (spec_.n_vocab != n_vocab)
        throw std::runtime_error("dflash2: selector tables have " + std::to_string(spec_.n_vocab) + " rows, the target " + std::to_string(n_vocab) + " tokens");
    if (spec_.mask_token >= n_vocab) throw std::runtime_error("dflash2: mask token outside the vocabulary");
    DFlash2Host h = DFlash2Host::build(f, spec_);
    lscale_ = std::isnan(opt_.logit_scale) ? spec_.logit_scale : opt_.logit_scale;
    const float cap = std::isnan(opt_.softcap) ? spec_.softcap : opt_.softcap;
    cap_pre_ = spec_.softcap_post ? 0.0f : cap;
    cap_post_ = spec_.softcap_post ? cap : 0.0f;
    opt_.n_max = std::max(1, std::min(opt_.n_max, P));

    w_ = std::make_unique<Weights>();
    w_->load(f, [](const TensorInfo & t) { return t.type == GGML_TYPE_Q4_K; },
             [](const TensorInfo & t) { return t.type == GGML_TYPE_TQ1_0 || t.name.find("conv_base") != std::string::npos; }, false);
    size_t tb = 0;
    for (auto & kv : h.small) tb += kv.second.bytes() + 768;
    sm_arena_.alloc(tb);
    size_t off = 0;
    auto put = [&](const void * src, size_t n) {
        uint8_t * p = sm_arena_.as<uint8_t>() + off;
        if (n) G9_CK(hipMemcpy(p, src, n, hipMemcpyHostToDevice));
        off += (n + 255) / 256 * 256;
        return (const void *) p;
    };
    for (auto & kv : h.small) {
        const Dfl2Small & m = kv.second;
        SmallDev & d = sm_[kv.first];
        d.type = m.type; d.K = m.K; d.N = m.N;
        d.bf = (const uint16_t *) put(m.bf.data(), m.bf.size() * 2);
        d.codes = (const uint32_t *) put(m.codes.data(), m.codes.size() * 4);
        d.d = (const float *) put(m.d.data(), m.d.size() * 4);
    }
    sel_tq1_ = h.sel_type == GGML_TYPE_TQ1_0;
    sel_.alloc(h.sel_pred.size() + h.sel_succ.size());
    G9_CK(hipMemcpy(sel_.p, h.sel_pred.data(), h.sel_pred.size(), hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(sel_.as<uint8_t>() + h.sel_pred.size(), h.sel_succ.data(), h.sel_succ.size(), hipMemcpyHostToDevice));
    cbase_.alloc(h.conv_base.size() * 4);
    G9_CK(hipMemcpy(cbase_.p, h.conv_base.data(), cbase_.n, hipMemcpyHostToDevice));

    x_.alloc((size_t) T * E * 4); xn_.alloc((size_t) T * E * 4);
    qa_.alloc((size_t) T * (E / 32) * 36); qb_.alloc((size_t) T * (F / 32) * 36); dyn_.alloc((size_t) T * NPROJ * 4);
    q_.alloc((size_t) T * NH * HD * 4); k_.alloc((size_t) T * NKV * HD * 4); v_.alloc((size_t) T * NKV * HD * 4);
    part_.alloc((size_t) NSPL * NH * T * PW * 4);
    g_.alloc((size_t) T * F * 4); u_.alloc((size_t) T * F * 4); mrow_.alloc((size_t) E * 4);
    fq_.alloc((size_t) ING * (TW / 32) * 36); fo_.alloc((size_t) ING * E * 4); fx_.alloc((size_t) ING * E * 4);
    fk_.alloc((size_t) NL * ING * NKV * HD * 4); fv_.alloc((size_t) NL * ING * NKV * HD * 4);
    logits_.alloc((size_t) P * n_vocab * 4);
    cand_.alloc((size_t) P * NSEG * TOP * 4 * 2); cval_.alloc((size_t) P * NSEG * TOP * 4 * 2);
    lat_.alloc((size_t) P * sizeof(LatticeRow)); gate_.alloc((size_t) T * RK * 4);
    G9_CK(hipHostMalloc((void **) &erow_h_, (size_t) E * 4, hipHostMallocDefault));
    G9_CK(hipHostMalloc((void **) &lat_h_, (size_t) P * sizeof(LatticeRow), hipHostMallocDefault));
    std::vector<float> m(E);
    tgt_.embed(spec_.mask_token, m.data());
    G9_CK(hipMemcpy(mrow_.p, m.data(), (size_t) E * 4, hipMemcpyHostToDevice));
    fprintf(stderr, "dflash2: %s: %.2f GiB on the card (Q4_K %.2f, conv / selector_hidden %.3f, selector tables %.3f), taps at target layers %d %d %d %d %d, mask %d\n",
            path.c_str(), weight_bytes() / 1073741824.0, w_->bytes() / 1073741824.0, tb / 1073741824.0, sel_.n / 1073741824.0, spec_.taps[0],
            spec_.taps[1], spec_.taps[2], spec_.taps[3], spec_.taps[4], spec_.mask_token);
}

DFlash2Drafter::~DFlash2Drafter() {
    if (erow_h_) (void) hipHostFree(erow_h_);
    if (lat_h_) (void) hipHostFree(lat_h_);
}

size_t DFlash2Drafter::weight_bytes() const { return w_->bytes() + sm_arena_.n + sel_.n + cbase_.n; }

size_t DFlash2Drafter::scratch_bytes(int64_t n_vocab) {
    size_t b = (size_t) T * E * 4 * 2 + (size_t) T * (E / 32) * 36 + (size_t) T * (F / 32) * 36 + (size_t) T * NPROJ * 4;
    b += (size_t) T * (NH + 2 * NKV) * HD * 4 + (size_t) NSPL * NH * T * PW * 4 + (size_t) T * F * 4 * 2 + (size_t) E * 4;
    b += (size_t) ING * (TW / 32) * 36 + (size_t) ING * E * 4 * 2 + (size_t) NL * ING * NKV * HD * 4 * 2;
    b += (size_t) P * n_vocab * 4 + (size_t) P * NSEG * TOP * 16 + (size_t) P * sizeof(LatticeRow) + (size_t) T * RK * 4;
    return b;
}

const DevMat & DFlash2Drafter::M(const std::string & n) const { return w_->mat(n); }
const float * DFlash2Drafter::V(const std::string & n) const { return w_->vec(n); }

void DFlash2Drafter::mvq(const std::string & n, const void * q8, int K, float * out, int nt) {
    const DevMat & W = M(n);
    mv_q8(W, 0, q8, K / 32, out, W.L.N, nt, st_);
}

void DFlash2Drafter::smv(const std::string & n, const float * x, float * out, int nt) {
    const SmallDev & W = sm_.at(n);
    if (nt < 1 || nt > T || W.N % 32) throw std::runtime_error("dflash2: smv shape");
    if (W.type == GGML_TYPE_TQ1_0) k_smv<true><<<(unsigned) (W.N / 32), 256, 0, st_>>>(W.codes, W.d, W.bf, (int) (W.K / TQ1_QK), x, W.K, nt, out, W.N);
    else k_smv<false><<<(unsigned) (W.N / 32), 256, 0, st_>>>(W.codes, W.d, W.bf, (int) (W.K / TQ1_QK), x, W.K, nt, out, W.N);
}

void DFlash2Drafter::trim(DFlash2Ctx & c, int n_keep) {
    if (n_keep < c.hi) c.hi = std::max(0, n_keep);
    if (c.lo > c.hi) c.lo = c.hi;
}

void DFlash2Drafter::ingest_rows(DFlash2Ctx & c, const float * taps, int n, int pos0) {
    // fc + enc.output_norm, then each layer's K (k_norm + rope at the position) and V, into the ring
    float * fo = fo_.as<float>(), * fx = fx_.as<float>(), * fk = fk_.as<float>(), * fv = fv_.as<float>();
    const size_t kr = (size_t) ING * NKV * HD;
    if (gemm_ && n >= 16) {
        gemm_->run(M("fc.weight"), taps, TW, fo, E, n);
        k_norm<<<n, 256, 0, st_>>>(fo, V("enc.output_norm.weight"), spec_.eps, fx, (block_q8_1 *) fq_.p);
        for (int l = 0; l < NL; ++l) {
            gemm_->run(M(B(l, "attn_k.weight")), fx, E, fk + l * kr, NKV * HD, n);
            gemm_->run(M(B(l, "attn_v.weight")), fx, E, fv + l * kr, NKV * HD, n);
        }
    } else {
        quantize_q8_1(taps, fq_.p, TW, n, st_);
        mvq("fc.weight", fq_.p, TW, fo, n);
        k_norm<<<n, 256, 0, st_>>>(fo, V("enc.output_norm.weight"), spec_.eps, nullptr, (block_q8_1 *) fq_.p);
        for (int l = 0; l < NL; ++l) {
            mvq(B(l, "attn_k.weight"), fq_.p, E, fk + l * kr, n);
            mvq(B(l, "attn_v.weight"), fq_.p, E, fv + l * kr, n);
        }
    }
    KNorms kn{};
    for (int l = 0; l < NL; ++l) kn.w[l] = V(B(l, "attn_k_norm.weight"));
    k_store<<<dim3(NL * NKV, n), 64, 0, st_>>>(fk, fv, kn, c.ring.as<__half>(), pos0, spec_.eps, spec_.rope_base);
}

int DFlash2Drafter::ingest_plan(DFlash2Ctx & c, int & n, int & pos0) {
    if (pos0 < c.hi) trim(c, pos0);
    if (pos0 > c.hi) c.lo = c.hi = pos0;   // a gap: the context before it is not contiguous with what follows
    if (c.hi == c.lo) c.lo = c.hi = pos0;
    const int skip = std::max(0, n - CAP);  // the ring keeps CAP positions: earlier rows of a long chunk would be overwritten
    n -= skip; pos0 += skip;
    c.hi = pos0 + n;
    c.lo = std::max(c.lo, c.hi - CAP);
    return skip;
}

void DFlash2Drafter::ingest(DFlash2Ctx & c, const float * taps, int n, int pos0) {
    if (n <= 0) return;
    if (pos0 < 0) throw std::runtime_error("dflash2: ingest at a negative position");
    if (!c.ring.p) { c.ring.alloc(DFlash2Ctx::bytes()); c.reset(); }
    const int skip = ingest_plan(c, n, pos0);
    taps += (size_t) skip * TW;
    for (int i = 0; i < n; i += ING) ingest_rows(c, taps + (size_t) i * TW, std::min(ING, n - i), pos0 + i);
}

void DFlash2Drafter::draft_queue(DFlash2Ctx & c, int32_t id_last, int pos) {
    if (pending_) G9_CK(hipStreamSynchronize(st_));   // the pinned anchor row / lattice of an unfinished draft
    if (!c.ring.p) { c.ring.alloc(DFlash2Ctx::bytes()); c.reset(); }
    if (pos < c.hi) trim(c, pos);   // rows at or past the anchor's position are stale
    AttnA a{};
    a.ring = c.ring.as<__half>();
    a.pos = pos;
    a.lo = std::max(c.lo, pos - (WIN - 1));
    a.n = std::max(0, c.hi - a.lo);
    if (a.n == 0) a.lo = pos;
    const int total = a.n + T;
    a.cks = std::max(16, ((total + NSPL - 1) / NSPL + 15) / 16 * 16);
    const int nsp = (total + a.cks - 1) / a.cks;

    float * x = x_.as<float>(), * xn = xn_.as<float>(), * dyn = dyn_.as<float>(), * o = fo_.as<float>();
    block_q8_1 * qa = (block_q8_1 *) qa_.p, * qb = (block_q8_1 *) qb_.p;
    tgt_.embed(id_last, erow_h_);
    G9_CK(hipMemcpyAsync(x, erow_h_, (size_t) E * 4, hipMemcpyHostToDevice, st_));
    k_fill_mask<<<dim3(EJ, T - 1), 256, 0, st_>>>(mrow_.as<float>(), x);
    k_norm<<<T, 256, 0, st_>>>(x, V(B(0, "attn_norm.weight")), spec_.eps, xn, qa);
    for (int l = 0; l < NL; ++l) {
        const float * ca = cbase_.as<float>() + (size_t) l * 2 * 2 * KC * E, * cf = ca + 2 * KC * E;
        smv(B(l, "attn_conv_proj.weight"), xn, dyn, T);
        k_conv0<<<T, 256, 0, st_>>>(xn, dyn, ca, qb);
        mvq(B(l, "attn_q.weight"), qb, E, q_.as<float>(), T);
        mvq(B(l, "attn_k.weight"), qb, E, k_.as<float>(), T);
        mvq(B(l, "attn_v.weight"), qb, E, v_.as<float>(), T);
        k_qk<<<dim3(NH + NKV, T), 64, 0, st_>>>(q_.as<float>(), V(B(l, "attn_q_norm.weight")), k_.as<float>(), V(B(l, "attn_k_norm.weight")),
                                                 spec_.eps, spec_.rope_base, pos);
        k_attn<<<dim3(NSPL, NH / 2), 256, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), l, a, part_.as<float>());
        k_merge<<<dim3(NH, T), 128, 0, st_>>>(part_.as<float>(), qb, nsp);
        mvq(B(l, "attn_output.weight"), qb, NH * HD, o, T);
        k_conv1<<<T, 256, 0, st_>>>(o, dyn, ca, x, V(B(l, "ffn_norm.weight")), spec_.eps, xn, qa);
        smv(B(l, "ffn_conv_proj.weight"), xn, dyn, T);
        k_conv0<<<T, 256, 0, st_>>>(xn, dyn, cf, qb);
        mvq(B(l, "ffn_gate.weight"), qb, E, g_.as<float>(), T);
        mvq(B(l, "ffn_up.weight"), qb, E, u_.as<float>(), T);
        k_glu<<<dim3(F / 256, T), 256, 0, st_>>>(g_.as<float>(), u_.as<float>(), qb);
        mvq(B(l, "ffn_down.weight"), qb, F, o, T);
        k_conv1<<<T, 256, 0, st_>>>(o, dyn, cf, x, V(l + 1 < NL ? B(l + 1, "attn_norm.weight") : "output_norm.weight"), spec_.eps, xn, qa);
    }
    // head over rows 1 .. P: the selector gate, the target's logits, top-16, the lattice
    const int64_t nv = spec_.n_vocab;
    smv("selector_hidden.weight", xn + E, gate_.as<float>(), P);
    tgt_.lm_head(xn + E, qa + E / 32, P, logits_.as<float>(), nv, st_);
    float * pv = cval_.as<float>() + (size_t) P * TOP;   // pass-1 scratch after the final candidates
    int * pid = cand_.as<int>() + (size_t) P * TOP;
    k_topk1<<<dim3(NSEG, P), 256, 0, st_>>>(logits_.as<float>(), nv, (int) nv, lscale_, cap_pre_, pv, pid);
    k_topk2<<<P, NSEG * TOP, 0, st_>>>(pv, pid, cand_.as<int>(), cval_.as<float>());
    k_lattice<<<P, 256, 0, st_>>>(cand_.as<int>(), cval_.as<float>(), gate_.as<float>(), sel_.as<uint8_t>(), sel_.as<uint8_t>() + sel_.n / 2, sel_tq1_,
                                  id_last, cap_post_, lat_.as<LatticeRow>());
    G9_CK(hipMemcpyAsync(lat_h_, lat_.p, (size_t) P * sizeof(LatticeRow), hipMemcpyDeviceToHost, st_));
    last_anchor_ = id_last;
    pending_ = 1;
}

int DFlash2Drafter::draft_finish(int32_t * out, float * conf, int n_max, float p_min) {
    if (!pending_) return 0;
    G9_CK(hipStreamSynchronize(st_));
    pending_ = 0;
    const int n = std::max(0, std::min(n_max < 0 ? opt_.n_max : n_max, P));
    return walk(lat_h_, n, p_min < 0 ? opt_.p_min : p_min, out, conf);
}

} // namespace g9
