// g9-loader-test [QWEN4_FILE1 [HEAD.gguf [WRONG_HEAD.gguf]]]: CPU only, no GPU. The GGUF loader against crafted files:
// every truncation of a small file's header, random header corruption (each case in a child process, so a crash is a
// FAIL with the input saved), split files with a missing part (G9_GGUF_PARTS), zero head counts (no SIGFPE), blk.<i>
// names, the Qwen4 n-gram table row check, matrix types without a decode or prefill kernel (G9_LOAD_CHECK), the fit check
// under the tensor split (G9_TSPLIT).
// With a Qwen4 file 1 (its n-gram table not beside it is fine): it opens, its config loads, every matrix has kernels;
// HEAD must pass the MTP head check and WRONG_HEAD must fail it. Last line: "loader: N checks, all passed" or FAILs.
#include "gguf_file.h"
#include "gguf.h"
#include "config.h"
#include "model.h"
#include "mtp_head.h"
#include "fit.h"
#include "qwen35.h"
#include "tsplit_cut.h"
#include <functional>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

using namespace g9;

static int n_ok = 0, n_fail = 0;
static void check(bool c, const std::string & what) {
    if (c) ++n_ok; else { ++n_fail; printf("FAIL %s\n", what.c_str()); }
}

static std::string g_dir;
static std::string tmp(const std::string & n) { return g_dir + "/" + n; }

static std::vector<uint8_t> slurp(const std::string & p) {
    std::vector<uint8_t> v;
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) return v;
    fseek(f, 0, SEEK_END); v.resize((size_t) ftell(f)); fseek(f, 0, SEEK_SET);
    if (!v.empty() && fread(v.data(), 1, v.size(), f) != v.size()) v.clear();
    fclose(f);
    return v;
}
static void spit(const std::string & p, const uint8_t * d, size_t n) {
    FILE * f = fopen(p.c_str(), "wb");
    if (n) fwrite(d, 1, n, f);
    fclose(f);
}

// a small GGUF: arch, extra keys (set by kv), tensors given as (name, type, ne0, ne1, ne2)
struct T { std::string name; ggml_type type; int64_t ne0, ne1, ne2; };
static void write_gguf(const std::string & path, const std::string & arch, const std::vector<T> & ts,
                       void (*kv)(gguf_context *) = nullptr) {
    ggml_init_params ip = {64 << 20, nullptr, false};
    ggml_context * ctx = ggml_init(ip);
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", arch.c_str());
    if (kv) kv(g);
    std::mt19937 rng(7);
    for (auto & t : ts) {
        ggml_tensor * x = ggml_new_tensor_3d(ctx, t.type, t.ne0, t.ne1, t.ne2);
        ggml_set_name(x, t.name.c_str());
        uint8_t * d = (uint8_t *) x->data;
        for (size_t i = 0; i < ggml_nbytes(x); ++i) d[i] = (uint8_t) (rng() & 0x3F);   // fp16 scales stay small and finite
        gguf_add_tensor(g, x);
    }
    gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
}

// fn in a child: 0 its result, else a signal (a crash), or 99 for "threw"
static int in_child(const std::function<int()> & fn) {
    fflush(stdout);
    const pid_t p = fork();
    if (p == 0) {
        if (!getenv("G9_LT_VERBOSE")) { FILE * n = freopen("/dev/null", "w", stderr); (void) n; }
        int r = 98;
        try { r = fn(); } catch (const std::exception &) { r = 99; }
        _exit(r);
    }
    int st = 0;
    waitpid(p, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1000 + WTERMSIG(st);
}

static int try_open(const std::string & p) {   // 0 opened (and every tensor inside the file), 99 threw
    GGUFFile f;
    f.open(p);
    for (auto & t : f.tensors()) if (t.offset + t.nbytes > f.file_size()) return 3;
    return 0;
}

int main(int argc, char ** argv) {
    char tpl[] = "/tmp/g9-loader-test-XXXXXX";
    if (!mkdtemp(tpl)) { printf("FAIL mkdtemp\n"); return 1; }
    g_dir = tpl;

    // ---- G9_GGUF_PARTS=0 first (its switch is read once a process): a missing part is an error, as 2.1.2
    auto qkv = [](gguf_context * g) {
        gguf_set_val_u16(g, "split.count", 2); gguf_set_val_u16(g, "split.no", 0); gguf_set_val_i32(g, "split.tensors.count", 3);
    };
    const std::vector<T> two = {{"token_embd.weight", GGML_TYPE_F32, 64, 8, 1}, {"output.weight", GGML_TYPE_Q8_0, 64, 8, 1}};
    write_gguf(tmp("q4-00001-of-00002.gguf"), "qwen4exp", two, qkv);
    check(in_child([] { setenv("G9_GGUF_PARTS", "0", 1); return try_open(tmp("q4-00001-of-00002.gguf")); }) == 99,
          "G9_GGUF_PARTS=0: a missing part is an error");

    // ---- a valid file opens; every truncation of it throws (never a crash)
    const std::vector<T> base = {{"a.weight", GGML_TYPE_Q4_K, 256, 4, 1}, {"b.weight", GGML_TYPE_F32, 16, 2, 1},
                                 {"blk.0.ffn_down_exps.weight", GGML_TYPE_IQ2_S, 256, 2, 3}};
    write_gguf(tmp("ok.gguf"), "test", base, [](gguf_context * g) {
        gguf_set_val_u32(g, "test.block_count", 1);
        const int32_t a[3] = {1, 2, 3};
        gguf_set_arr_data(g, "test.arr", GGUF_TYPE_INT32, a, 3);
        gguf_set_val_str(g, "test.s", "hello");
    });
    check(in_child([] { return try_open(tmp("ok.gguf")); }) == 0, "a valid file opens");
    const std::vector<uint8_t> ok = slurp(tmp("ok.gguf"));
    {
        GGUFFile f; f.open(tmp("ok.gguf"));
        check(f.tensors().size() == 3 && f.find("b.weight") && f.at("a.weight").nbytes == 4 * 144, "valid file: tensor table");
    }
    size_t need = 0;   // the end of the last tensor's data: past it only the alignment padding, so a cut there still opens
    { GGUFFile f; f.open(tmp("ok.gguf")); for (auto & t : f.tensors()) need = std::max(need, t.offset + t.nbytes); }
    int bad = 0, crash = 0;
    for (size_t L = 0; L < need; L += (L < 4096 ? 1 : 97)) {
        spit(tmp("cut.gguf"), ok.data(), L);
        const int r = in_child([] { return try_open(tmp("cut.gguf")); });
        if (r >= 1000) { ++crash; if (crash == 1) spit(tmp("crash-cut.gguf"), ok.data(), L); }
        else if (r != 99) ++bad;
    }
    check(crash == 0, "truncated files: " + std::to_string(crash) + " crashed (first saved as " + tmp("crash-cut.gguf") + ")");
    check(bad == 0, "truncated files: " + std::to_string(bad) + " opened anyway");

    // ---- random corruption of the header (1-4 bytes): an error or a file whose tensors are all inside it, never a crash
    {
        gguf_init_params gp = {true, nullptr};
        gguf_context * g = gguf_init_from_file(tmp("ok.gguf").c_str(), gp);
        const size_t hdr = gguf_get_data_offset(g);
        gguf_free(g);
        std::mt19937 rng(12345);
        int crashes = 0, wrong = 0, opened = 0;
        const int N = getenv("G9_LT_FUZZ") ? atoi(getenv("G9_LT_FUZZ")) : 3000;
        for (int it = 0; it < N; ++it) {
            std::vector<uint8_t> v = ok;
            const int nf = 1 + (int) (rng() % 4);
            for (int k = 0; k < nf; ++k) {
                const size_t at = rng() % hdr;
                v[at] = (rng() % 3 == 0) ? (uint8_t) 0xFF : (uint8_t) (v[at] ^ (1u << (rng() % 8)));
            }
            spit(tmp("fz.gguf"), v.data(), v.size());
            const int r = in_child([] { return try_open(tmp("fz.gguf")); });
            if (r >= 1000) { if (!crashes++) spit(tmp("crash-fuzz.gguf"), v.data(), v.size()); }
            else if (r == 0) ++opened;
            else if (r != 99) ++wrong;
        }
        printf("fuzz: %d corrupted headers: %d opened, %d errors, %d crashed\n", N, opened, N - opened - wrong - crashes, crashes);
        check(crashes == 0, "corrupted headers: " + std::to_string(crashes) + " crashed (first saved as " + tmp("crash-fuzz.gguf") + ")");
        check(wrong == 0, "corrupted headers: " + std::to_string(wrong) + " opened with a tensor past the end");
    }

    // ---- split files: a Qwen4 file 1 without its n-gram table part opens; anything else missing is an error
    {
        GGUFFile f; f.open(tmp("q4-00001-of-00002.gguf"));
        check(f.n_missing() == 1 && f.missing_files().size() == 1, "qwen4 file 1, table part missing: opens, 1 tensor missing");
        bool said = false;
        try { f.at("per_layer_token_embd.weight"); } catch (const std::exception & e) { said = strstr(e.what(), "not found") != nullptr; }
        check(said, "a tensor of the missing part: the error names the missing file");
    }
    write_gguf(tmp("q4b-00001-of-00002.gguf"), "qwen4exp", two, [](gguf_context * g) {   // two tensors missing: not just the table
        gguf_set_val_u16(g, "split.count", 2); gguf_set_val_u16(g, "split.no", 0); gguf_set_val_i32(g, "split.tensors.count", 4); });
    check(in_child([] { return try_open(tmp("q4b-00001-of-00002.gguf")); }) == 99, "qwen4 file 1, 2 tensors missing: an error");
    write_gguf(tmp("ot-00001-of-00002.gguf"), "qwen35", two, qkv);
    check(in_child([] { return try_open(tmp("ot-00001-of-00002.gguf")); }) == 99, "another arch, part missing: an error");
    write_gguf(tmp("q4c-00001-of-00002.gguf"), "qwen4exp", {two[0], two[1], {"per_layer_token_embd.weight", GGML_TYPE_F32, 16, 4, 1}},
               [](gguf_context * g) { gguf_set_val_u16(g, "split.count", 2); gguf_set_val_u16(g, "split.no", 0); gguf_set_val_i32(g, "split.tensors.count", 4); });
    check(in_child([] { return try_open(tmp("q4c-00001-of-00002.gguf")); }) == 99, "qwen4 file 1 holding the table, part missing: an error");
    // both parts present: as before
    write_gguf(tmp("q4d-00001-of-00002.gguf"), "qwen4exp", two, qkv);
    write_gguf(tmp("q4d-00002-of-00002.gguf"), "qwen4exp", {{"per_layer_token_embd.weight", GGML_TYPE_F32, 16, 4, 1}},
               [](gguf_context * g) { gguf_set_val_u16(g, "split.count", 2); gguf_set_val_u16(g, "split.no", 1); });
    {
        GGUFFile f; f.open(tmp("q4d-00001-of-00002.gguf"));
        check(f.n_missing() == 0 && f.n_files() == 2 && f.find("per_layer_token_embd.weight"), "both parts present: one table");
    }

    // ---- zero head counts: a config error, not SIGFPE
    auto q4keys = [](gguf_context * g) {
        gguf_set_val_u32(g, "qwen4exp.block_count", 2); gguf_set_val_u32(g, "qwen4exp.embedding_length", 64);
        gguf_set_val_u32(g, "qwen4exp.expert_count", 4); gguf_set_val_u32(g, "qwen4exp.expert_used_count", 2);
        gguf_set_val_u32(g, "qwen4exp.expert_feed_forward_length", 32); gguf_set_val_u32(g, "qwen4exp.expert_shared_feed_forward_length", 32);
        gguf_set_val_u32(g, "qwen4exp.context_length", 4096);
        gguf_set_val_u32(g, "qwen4exp.attention.head_count", 0); gguf_set_val_u32(g, "qwen4exp.attention.head_count_kv", 0);
    };
    write_gguf(tmp("heads0.gguf"), "qwen4exp", {{"token_embd.weight", GGML_TYPE_F32, 64, 8, 1}}, q4keys);
    check(in_child([] { GGUFFile f; f.open(tmp("heads0.gguf")); load_config(f); return 0; }) == 99, "head_count 0: a config error, no crash");
    write_gguf(tmp("ssm0.gguf"), "qwen4exp", {{"token_embd.weight", GGML_TYPE_F32, 64, 8, 1}}, [](gguf_context * g) {
        gguf_set_val_u32(g, "qwen4exp.block_count", 2); gguf_set_val_u32(g, "qwen4exp.embedding_length", 64);
        gguf_set_val_u32(g, "qwen4exp.expert_count", 4); gguf_set_val_u32(g, "qwen4exp.expert_used_count", 2);
        gguf_set_val_u32(g, "qwen4exp.expert_feed_forward_length", 32); gguf_set_val_u32(g, "qwen4exp.expert_shared_feed_forward_length", 32);
        gguf_set_val_u32(g, "qwen4exp.context_length", 4096);
        gguf_set_val_u32(g, "qwen4exp.attention.head_count", 2); gguf_set_val_u32(g, "qwen4exp.attention.head_count_kv", 1);
        gguf_set_val_f32(g, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        gguf_set_val_u32(g, "qwen4exp.ssm.conv_kernel", 4); gguf_set_val_u32(g, "qwen4exp.ssm.inner_size", 64);
        gguf_set_val_u32(g, "qwen4exp.ssm.state_size", 32); gguf_set_val_u32(g, "qwen4exp.ssm.time_step_rank", 0);
        gguf_set_val_u32(g, "qwen4exp.ssm.group_count", 0);
    });
    check(in_child([] { GGUFFile f; f.open(tmp("ssm0.gguf")); load_config(f); return 0; }) == 99, "ssm heads 0: a config error, no crash");

    // ---- blk.<i> names
    check(blk_index("blk.0.attn_q.weight") == 0 && blk_index("blk.40.x") == 40, "blk_index: blk.<i>.");
    check(blk_index("blk.x.y") == -1 && blk_index("blk.5x.y") == -1 && blk_index("blk.-1.y") == -1 && blk_index("blk.7") == -1 &&
          blk_index("output.weight") == -1 && blk_index("blk.99999999999.y") == -1, "blk_index: not blk.<i>.");

    // ---- the n-gram table must hold every row the heads read
    {
        QwenConfig c;
        c.ple_ngram = 3; c.ple_heads_per = 2; c.ple_dim = 16;
        c.ple_off = {0, 100, 200, 300}; c.ple_vocab = {100, 100, 100, 50};
        TensorInfo t; t.name = "per_layer_token_embd.weight"; t.type = GGML_TYPE_F32; t.ne[0] = 16; t.ne[1] = 350;
        bool threw = false;
        try { check_ple_table(c, t, "x"); } catch (const std::exception &) { threw = true; }
        check(!threw, "n-gram table with every row: accepted");
        t.ne[1] = 349; threw = false;
        try { check_ple_table(c, t, "x"); } catch (const std::exception &) { threw = true; }
        check(threw, "n-gram table one row short: refused");
        t.ne[1] = 350; t.ne[0] = 8; threw = false;
        try { check_ple_table(c, t, "x"); } catch (const std::exception &) { threw = true; }
        check(threw, "n-gram table of another row width: refused");
    }

    // ---- matrix types without a decode or prefill kernel
    {
        auto mk = [](const char * n, ggml_type ty, int64_t ne1, int64_t ne2) {
            TensorInfo t; t.name = n; t.type = ty; t.ne[0] = 2048; t.ne[1] = ne1; t.ne[2] = ne2; t.n_dims = ne2 > 1 ? 3 : 2; return t;
        };
        check(matrix_kernel_gap(mk("blk.0.attn_q.weight", GGML_TYPE_IQ2_S, 4096, 1)).empty(), "IQ2_S dense: kernels");
        check(matrix_kernel_gap(mk("blk.0.ffn_gate_exps.weight", GGML_TYPE_IQ1_M, 512, 256)).empty(), "IQ1_M experts: kernels");
        check(matrix_kernel_gap(mk("blk.0.ffn_gate_exps.weight", GGML_TYPE_Q2_0, 512, 256)).empty(), "Q2_0 experts: kernels");
        check(!matrix_kernel_gap(mk("blk.0.attn_q.weight", GGML_TYPE_Q2_0, 4096, 1)).empty(), "Q2_0 dense: no prefill kernel");
        check(!matrix_kernel_gap(mk("blk.0.attn_q.weight", GGML_TYPE_MXFP4, 4096, 1)).empty(), "MXFP4 dense: no prefill kernel");
        check(!matrix_kernel_gap(mk("blk.0.ffn_gate_exps.weight", GGML_TYPE_BF16, 512, 256)).empty(), "BF16 experts: no grouped kernel");
        check(!matrix_kernel_gap(mk("blk.0.attn_q.weight", GGML_TYPE_Q8_K, 4096, 1)).empty(), "Q8_K: no kernel");
        check(matrix_kernel_gap(mk("output.weight", GGML_TYPE_Q2_0, 248320, 1)).empty(), "Q2_0 output.weight: decode only, fine");
        check(matrix_kernel_gap(mk("blk.0.ssm_beta_alpha.weight", GGML_TYPE_Q4_K, 64, 1)).empty(), "GDN alpha / beta: raw rows");
    }

    // ---- VRAM checkpoints the fit check counts and the server keeps (G9_CKPT_VRAM, PR #5): InkEngine (one slot) and
    // InkSlots allocate ckpt_vram_per_slot(n_slots), fit_ink is given the same; g9-info --fit and fit_qwen_ctx count
    // fit_ckpt_vram, 0 under a split
    {
        const char * keep[] = {"G9_CKPT_VRAM", "G9_RSPLIT", "G9_TSPLIT", "G9_SPLIT"};
        std::vector<std::pair<std::string, std::string>> was;
        for (const char * v : keep) if (getenv(v)) was.push_back({v, getenv(v)});
        for (const char * v : keep) unsetenv(v);
        check(ckpt_vram_per_slot(1) == 4 && ckpt_vram_per_slot(2) == 2 && ckpt_vram_per_slot(4) == 1 && ckpt_vram_per_slot(8) == 1,
              "ckpt: unset, max(1, 4 / slots) (one slot: the 4 InkEngine kept before)");
        check(fit_ckpt_vram(1) == 4 && !ckpt_split_host(), "ckpt: g9-info --fit, one card: 4");
        setenv("G9_CKPT_VRAM", "0", 1);
        check(ckpt_vram_per_slot(1) == 0 && ckpt_vram_per_slot(3) == 0 && fit_ckpt_vram(1) == 0, "ckpt: G9_CKPT_VRAM=0, none in VRAM, one slot too");
        setenv("G9_CKPT_VRAM", "6", 1);
        check(ckpt_vram_per_slot(1) == 6 && ckpt_vram_per_slot(2) == 6, "ckpt: G9_CKPT_VRAM=6 a slot");
        for (const char * sv : {"G9_RSPLIT", "G9_TSPLIT", "G9_SPLIT"}) {
            setenv(sv, "0,1", 1);
            check(ckpt_split_host() && fit_ckpt_vram(1) == 0 && ckpt_vram_per_slot(1) == 6, std::string("ckpt: ") + sv + ": none in VRAM for Qwen, Inkling's own count unchanged");
            unsetenv(sv);
        }
        setenv("G9_RSPLIT", "", 1);
        check(!ckpt_split_host() && fit_ckpt_vram(1) == 6, "ckpt: an empty split variable is no split");
        for (const char * v : keep) unsetenv(v);
        for (auto & [k, v] : was) setenv(k.c_str(), v.c_str(), 1);
    }

    // ---- the fit check under the tensor split (G9_TSPLIT=a,b): each card sizes a half-width rank (tsplit_cut.h), the
    // head on rank 0 only. 2.1.3 sized one card with the whole model, so Qwen3.8-27B Q6_K (20.6 GB) never fit two 16 GB cards.
    // A Qwen3.8-27B-shaped dense model, two blocks (GDN, attention), q8_0 matrices.
    {
        QwenConfig c;
        c.n_layer = c.n_layer_all = 2; c.is_recr = {true, false};
        c.n_embd = 512; c.n_ff = 512; c.n_vocab = 1024;
        c.n_head = 4; c.n_head_kv = 2; c.head_dim = 64;
        c.ssm_conv = 4; c.ssm_inner = 256; c.ssm_state = 32; c.ssm_v_heads = 8; c.ssm_k_heads = 4;   // key_dim 128, conv_dim 512
        const int E = c.n_embd, F = c.n_ff, CD = c.conv_dim();
        const ggml_type Q = GGML_TYPE_Q8_0, R = GGML_TYPE_F32;
        std::vector<T> ts = {{"token_embd.weight", Q, E, c.n_vocab, 1}, {"output.weight", Q, E, c.n_vocab, 1}, {"output_norm.weight", R, E, 1, 1}};
        for (int il = 0; il < 2; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            for (const char * n : {"attn_norm.weight", "post_attention_norm.weight"}) ts.push_back({b + n, R, E, 1, 1});
            ts.push_back({b + "ffn_gate.weight", Q, E, F, 1}); ts.push_back({b + "ffn_up.weight", Q, E, F, 1}); ts.push_back({b + "ffn_down.weight", Q, F, E, 1});
            if (c.is_recr[il]) {
                ts.push_back({b + "attn_qkv.weight", Q, E, CD, 1}); ts.push_back({b + "attn_gate.weight", Q, E, c.ssm_inner, 1});
                ts.push_back({b + "ssm_conv1d.weight", R, c.ssm_conv, CD, 1});
                ts.push_back({b + "ssm_beta.weight", Q, E, c.ssm_v_heads, 1}); ts.push_back({b + "ssm_alpha.weight", Q, E, c.ssm_v_heads, 1});
                ts.push_back({b + "ssm_dt.bias", R, c.ssm_v_heads, 1, 1}); ts.push_back({b + "ssm_a", R, c.ssm_v_heads, 1, 1});
                ts.push_back({b + "ssm_norm.weight", R, c.ssm_state, 1, 1}); ts.push_back({b + "ssm_out.weight", Q, c.ssm_inner, E, 1});
            } else {
                ts.push_back({b + "attn_q.weight", Q, E, 2 * c.n_head * c.head_dim, 1});
                ts.push_back({b + "attn_k.weight", Q, E, c.n_head_kv * c.head_dim, 1}); ts.push_back({b + "attn_v.weight", Q, E, c.n_head_kv * c.head_dim, 1});
                ts.push_back({b + "attn_output.weight", Q, c.n_head * c.head_dim, E, 1});
                ts.push_back({b + "attn_q_norm.weight", R, c.head_dim, 1, 1}); ts.push_back({b + "attn_k_norm.weight", R, c.head_dim, 1, 1});
            }
        }
        write_gguf(tmp("ts27.gguf"), "qwen35", ts);
        try {
            GGUFFile f; f.open(tmp("ts27.gguf"));
            int cut = 0, cut_ok = 0;   // every tensor ts_slice cuts halves as Weights::load requires
            for (auto & t : f.tensors()) {
                const TensorSlice s = ts_slice(c, t);
                if (s.dim < 0) continue;
                ++cut;
                cut_ok += s.dim <= 1 && s.chunk >= 2 && s.chunk % 2 == 0 && t.ne[s.dim] % s.chunk == 0 && (s.dim || (s.chunk / 2) % ggml_blck_size(t.type) == 0);
            }
            check(cut == 18 && cut_ok == cut, "fit, tensor split: the crafted model's 18 cut tensors all halve (" + std::to_string(cut_ok) + " of " + std::to_string(cut) + ")");
            const FitPlan w = fit_qwen_est(f, c, false, false, 0, "", 0, c.n_layer, true);
            const FitPlan h = fit_qwen_est(f, c, false, false, 0, "", 0, 0, true);   // the head alone: output.weight + output_norm
            const FitPlan r0 = fit_qwen_ts_est(f, c, false, false, 0, "", 0), r1 = fit_qwen_ts_est(f, c, false, false, 0, "", 1);
            const size_t norm = ((size_t) E * 4 + 255) / 256 * 256 + 256;
            check(r0.weights - r1.weights == h.weights - norm, "fit, tensor split: rank 0 holds output.weight, rank 1 does not");
            check(r1.weights < w.weights * 0.6 && r1.weights > w.weights * 0.4 && r0.weights < w.weights,
                  "fit, tensor split: a rank holds about half the weights (" + std::to_string(r0.weights) + " / " + std::to_string(r1.weights) +
                  " of " + std::to_string(w.weights) + ")");
            check(r0.per_token * 2 == w.per_token && r1.per_token == r0.per_token && r0.per_token_all * 2 == w.per_token_all,
                  "fit, tensor split: half the KV heads, half the KV cache a card");
            check(r0.per_slot * 2 == w.per_slot && r0.fixed < w.fixed, "fit, tensor split: half the GDN state a card, smaller buffers");
            // the bug: a card with room for a rank and 4096 tokens refused the model as a whole
            FitPlan a = r0, whole = w;
            a.free = whole.free = r0.need(4096, 1);
            check(a.max_ctx(1) >= 4096 && whole.max_ctx(1) < 4096, "fit, tensor split: a card with room for its rank fits, the whole model's figure would not");
            QwenConfig odd = c; odd.n_head_kv = 3;
            bool threw = false;
            try { fit_qwen_ts_est(f, odd, false, false, 0, "", 0); } catch (const std::exception &) { threw = true; }
            check(threw, "fit, tensor split: an odd KV head count is refused, as the loader does");
        } catch (const std::exception & e) { check(false, std::string("fit, tensor split: ") + e.what()); }
    }

    // ---- a real Qwen4 file 1 (CPU: header, config, kernels, MTP head match)
    if (argc > 1) {
        const std::string mp = argv[1];
        try {
            GGUFFile f; f.open(mp);
            const ModelConfig mc = load_config(f);
            check(mc.arch == Arch::QWEN35 && mc.qwen.qwen4, mp + ": a qwen4exp config");
            int gaps = 0;
            for (auto & t : f.tensors())
                if (qwen35_is_mat(t, true) && t.name != "token_embd.weight" && t.name != "per_layer_token_embd.weight" && !matrix_kernel_gap(t).empty()) { ++gaps; printf("  %s %s: %s\n", t.name.c_str(), ggml_type_name(t.type), matrix_kernel_gap(t).c_str()); }
            check(gaps == 0, mp + ": every matrix has decode and prefill kernels");
            printf("%s: %zu tensors, %d files, %lld missing (%s)\n", mp.c_str(), f.tensors().size(), f.n_files(), (long long) f.n_missing(),
                   f.missing_files().empty() ? "-" : f.missing_files()[0].c_str());
            if (argc > 2) {
                bool threw = false; std::string why;
                try { resolve_mtp_head(mp, f, mc.qwen, argv[2]); } catch (const std::exception & e) { threw = true; why = e.what(); }
                check(!threw, std::string(argv[2]) + ": matches the model" + (why.empty() ? "" : " (" + why + ")"));
            }
            if (argc > 3) {
                bool threw = false; std::string why;
                try { resolve_mtp_head(mp, f, mc.qwen, argv[3]); } catch (const std::exception & e) { threw = true; why = e.what(); }
                printf("  wrong head: %s\n", why.c_str());
                check(threw, std::string(argv[3]) + ": refused for this model");
            }
        } catch (const std::exception & e) { check(false, mp + ": " + e.what()); }
    }

    if (n_fail) printf("loader: %d of %d checks FAILED (inputs in %s)\n", n_fail, n_ok + n_fail, g_dir.c_str());   // a temp dir: gone with the container
    else printf("loader: %d checks, all passed\n", n_ok);
    return n_fail ? 1 : 0;
}
