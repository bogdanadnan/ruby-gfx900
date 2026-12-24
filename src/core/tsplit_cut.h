// The two-card tensor split's cut (G9_TSPLIT=a,b; qwen3.8-27b/tsplit.inc): a rank's half-width config and which half of
// each tensor it loads. Shared by the loader (Qwen35's constructor) and the fit check (fit.cpp), so the fit check sizes a
// card with the same cut the loader makes.
#pragma once
#include <cstdlib>
#include <stdexcept>
#include <string>
#include "config.h"
#include "gguf_file.h"
#include "model.h"

namespace g9 {

// the half-width config of a rank; throws when a dimension does not halve
inline QwenConfig ts_config(const QwenConfig & c0) {
    QwenConfig c = c0;
    auto half = [](int & v, const char * what) {
        if (v % 2) throw std::runtime_error(std::string("tensor split: odd ") + what + " (" + std::to_string(v) + ")");
        v /= 2;
    };
    half(c.n_head, "attention head count");
    half(c.n_head_kv, "KV head count");
    half(c.ssm_k_heads, "GDN k head count");
    half(c.ssm_v_heads, "GDN v head count");
    half(c.ssm_inner, "GDN inner size");
    half(c.n_ff, "feed-forward width");
    if (c.moe) {
        half(c.expert_ff, "expert width");
        half(c.shexp_ff, "shared expert width");
        if (c.expert_ff % 256 || c.shexp_ff % 256) throw std::runtime_error("tensor split: half expert width % 256");
    } else if (c.n_ff % 256) throw std::runtime_error("tensor split: half feed-forward width % 256");
    if (c.n_head < 1 || c.n_head_kv < 1) throw std::runtime_error("tensor split: no attention head left");
    return c;
}

// the row split's config of a rank (G9_RSPLIT=a,b): half the attention and GDN heads (each with its own KV rows and state), the rest whole
inline QwenConfig rs_config(const QwenConfig & c0) {
    QwenConfig c = c0;
    for (int * v : {&c.n_head, &c.n_head_kv, &c.ssm_k_heads, &c.ssm_v_heads, &c.ssm_inner}) {
        if (*v % 2) throw std::runtime_error("row split: an odd head count");
        *v /= 2;
    }
    return c;
}

// the cut of tensor t (full config c): dim 1 rows, dim 0 row elements; every `chunk` of them is halved. dim -1: mirrored
inline TensorSlice ts_slice(const QwenConfig & c, const TensorInfo & t) {
    if (t.name.rfind("blk.", 0) != 0) return {};
    const size_t dot = t.name.find('.', 4);
    if (dot == std::string::npos) return {};
    const int il = std::stoi(t.name.substr(4));
    const std::string n = t.name.substr(dot + 1);
    const int64_t hd = c.head_dim, kd = c.key_dim(), hk = c.ssm_k_heads;
    if (n == "attn_q.weight") return {1, 2 * c.n_head * hd};
    if (n == "attn_k.weight" || n == "attn_v.weight") return {1, c.n_head_kv * hd};
    if (n == "attn_output.weight") return {0, c.n_head * hd};
    if (c.is_recr[il]) {
        if (n == "attn_qkv_gate.weight" || n == "attn_qkv.weight" || n == "attn_gate.weight" || n == "ssm_conv1d.weight") return {1, kd};
        if (n == "ssm_beta_alpha.weight" || n == "ssm_beta.weight" || n == "ssm_alpha.weight") return {1, hk};
        if (n == "ssm_dt.bias" || n == "ssm_a") return {0, hk};
        if (n == "ssm_out.weight") return {0, kd};
    }
    for (const char * s : {"ffn_gate.weight", "ffn_up.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_gate_shexp.weight",
                           "ffn_up_shexp.weight"})
        if (n == s) return {1, t.ne[1]};
    if (n == "ffn_gate_up_exps.weight") return {1, c.expert_ff};
    for (const char * s : {"ffn_down.weight", "ffn_down_exps.weight", "ffn_down_shexp.weight"})
        if (n == s) return {0, t.ne[0]};
    return {};
}

// ---- Muse Glimmer (glimmer.hip, G9_TSPLIT=a,b): rank r keeps q heads [r H / 2, (r + 1) H / 2) with their kv heads
// (H / Hkv q heads a kv head, so the halves line up), its heads' columns of attn_output, half of the FFN hidden width
// (gate / up rows, down columns). Norms mirrored; the lm head on rank 0 only (glimmer_ts_skip).
inline GlimmerConfig glimmer_ts_config(const GlimmerConfig & c0) {
    GlimmerConfig c = c0;
    if (c.n_head_kv % 2 || c.n_head % 2) throw std::runtime_error("tensor split: odd head count (" + std::to_string(c.n_head) + " q / " +
                                                                  std::to_string(c.n_head_kv) + " kv)");
    c.n_head /= 2; c.n_head_kv /= 2;
    if (c.n_ff % 512) throw std::runtime_error("tensor split: half feed-forward width % 256");
    c.n_ff /= 2;
    return c;
}

// G9_GL_TS_LM (default 1): split output.weight 50/50 across both cards in G9_TSPLIT (halves lm_head time & frees 378 MB on card 0)
inline bool glimmer_ts_lm_on() {
    static const bool v = !(getenv("G9_GL_TS_LM") && atoi(getenv("G9_GL_TS_LM")) == 0);
    return v;
}

inline TensorSlice glimmer_ts_slice(const GlimmerConfig & c, const TensorInfo & t) {
    if (t.name == "output.weight" && glimmer_ts_lm_on() && c.n_vocab % 2 == 0) return {1, c.n_vocab};
    if (t.name.rfind("blk.", 0) != 0) return {};
    const size_t dot = t.name.find('.', 4);
    if (dot == std::string::npos) return {};
    const std::string n = t.name.substr(dot + 1);
    const int64_t hq = (int64_t) c.n_head * c.head_dim, hk = (int64_t) c.n_head_kv * c.head_dim;
    if (n == "attn_q.weight" || n == "attn_gate.weight") return {1, hq};
    if (n == "attn_k.weight" || n == "attn_v.weight") return {1, hk};
    if (n == "attn_output.weight") return {0, hq};
    if (n == "ffn_gate.weight" || n == "ffn_up.weight") return {1, t.ne[1]};
    if (n == "ffn_down.weight") return {0, t.ne[0]};
    return {};
}

// a tensor a Glimmer rank does not upload: the token embedding (host lookup; tied: also the lm head, rank 0 only) and, on
// rank 1, the lm head (unless split across both ranks). rank -1: one card
inline bool glimmer_skip(const TensorInfo & t, int rank, bool tied) {
    if (t.name == "token_embd.weight") return !tied || rank == 1;
    if (t.name == "output.weight") return rank == 1 && (!glimmer_ts_lm_on() || t.ne[1] % 2 != 0);
    return false;
}

} // namespace g9
