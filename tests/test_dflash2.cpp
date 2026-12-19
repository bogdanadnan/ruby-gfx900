// CPU tests of the Muse Glimmer 1.5 DFlash-2 drafter (src/models/muse-glimmer/dflash2.{h,hip}, src/kernels/tq1.h).
// No GPU work: nothing here calls HIP. Usage: test_dflash2 <dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf>
//   1. the file's metadata and all 81 tensors against the drafter's manifest (none missing / unexpected / mis-shaped),
//      every Q4_K matrix has an upload layout, and the host image (TQ1R repack) builds
//   2. the 13 small tensors are BF16 in the published file (type id 30; byte spans = 2 bytes a weight): bf16_f32 against
//      ggml's bf16 to_float on every weight. TQ1_0 (no tensor on disk has it): tq1.h's dequantiser and the TQ1R repack
//      against ggml's dequantize_row_tq1_0, bit for bit, on blocks ggml quantises from the file's conv projections plus
//      blocks that put all 256 byte values in every code byte; fp16 scales on all 65536 values
//   3. the math the kernels share with the host (dfl2:: in dflash2.h), each against a reference written from llama.cpp's
//      graph: the grouped convolution (build_dflash2_conv), the small matvec (k_smv's sum order, BF16 and TQ1R), the two-pass top-k
//      (k_topk1 / k_topk2), and the selector lattice + greedy walk (build_dflash2_selector + the dflash2 draft walk) on
//      the file's real selector tables
#include "dflash2.h"
#include "model.h"
#include "ggml.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace g9;
using namespace g9::dfl2;

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, ...) do { if (cond) { ++g_pass; } else { ++g_fail; printf("  FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---------------------------------------------------------------------------------------------------------------------
// 1. manifest

static void test_manifest(const GGUFFile & f, DFlash2Spec & spec) {
    printf("[1] metadata + tensor manifest\n");
    spec = DFlash2Spec::read(f);
    printf("  arch dflash: layers %d, E %d, F %d, heads %d / %d x %d, block %d, conv %d x group %d, selector rank %d top %d, swa %d, causal %d\n",
           spec.n_layer, spec.n_embd, spec.n_ff, spec.n_head, spec.n_head_kv, spec.head_dim, spec.block_size, spec.conv_kernel, spec.conv_group,
           spec.sel_rank, spec.sel_top_k, spec.swa, (int) spec.causal);
    printf("  taps [%d %d %d %d %d], mask %d, eps %g, rope base %g, logit_scale %g, softcap %g (post %d), vocab %lld\n", spec.taps[0], spec.taps[1],
           spec.taps[2], spec.taps[3], spec.taps[4], spec.mask_token, spec.eps, spec.rope_base, spec.logit_scale, spec.softcap, (int) spec.softcap_post,
           (long long) spec.n_vocab);
    CHECK(spec.taps[0] == 2 && spec.taps[1] == 14 && spec.taps[2] == 26 && spec.taps[3] == 38 && spec.taps[4] == 50, "target layers");
    CHECK(spec.mask_token == 201818, "mask token %d", spec.mask_token);
    CHECK(spec.n_vocab == 202048, "vocab %lld", (long long) spec.n_vocab);
    CHECK(std::fabs(spec.rope_base - 500000.0f) < 1 && std::fabs(spec.eps - 1e-5f) < 1e-9f, "rope / eps");

    const Dfl2Manifest m = dflash2_manifest(f);
    printf("  file: %zu tensors, %.3f GiB; expected %zu; matched %zu, missing %zu, unexpected %zu, mis-shaped %zu\n", f.tensors().size(),
           m.bytes / 1073741824.0, dflash2_expected().size(), m.matched.size(), m.missing.size(), m.unexpected.size(), m.bad.size());
    for (auto & n : m.missing) printf("    missing %s\n", n.c_str());
    for (auto & n : m.unexpected) printf("    unexpected %s\n", n.c_str());
    for (auto & n : m.bad) printf("    bad %s\n", n.c_str());
    printf("  types:");
    for (auto & kv : m.type_counts) printf(" %s %d", kv.first.c_str(), kv.second);
    printf("\n");
    CHECK(f.tensors().size() == 81 && dflash2_expected().size() == 81, "81 tensors");
    CHECK(m.ok(), "manifest");
    int nq = 0, nt = 0, nb = 0, nf = 0;
    for (const auto & t : f.tensors()) { nq += t.type == GGML_TYPE_Q4_K; nt += t.type == GGML_TYPE_TQ1_0; nb += t.type == GGML_TYPE_BF16; nf += t.type == GGML_TYPE_F32; }
    printf("  Q4_K %d, BF16 %d, TQ1_0 %d, F32 %d\n", nq, nb, nt, nf);
    CHECK(nq == 36 && nb + nt == 13 && nf == 32, "type counts Q4_K %d BF16 %d TQ1_0 %d F32 %d", nq, nb, nt, nf);

    // every Q4_K matrix has a matvec layout (what Weights::load uploads it as)
    int nl = 0; size_t lb = 0;
    for (const auto & t : f.tensors())
        if (t.type == GGML_TYPE_Q4_K) {
            const V4Layout L = weight_layout(t);
            CHECK(L.type == GGML_TYPE_Q4_K && L.K == t.ne[0] && L.N == t.ne[1], "layout of %s", t.name.c_str());
            ++nl; lb += L.bytes;
        }
    printf("  Q4_K upload layouts: %d matrices, %.3f GiB\n", nl, lb / 1073741824.0);

    const double t0 = now_s();
    DFlash2Host h = DFlash2Host::build(f, spec);
    size_t tb = 0;
    for (auto & kv : h.small) tb += kv.second.bytes();
    printf("  host image in %.2f s: %zu small matrices (%s, %.1f MiB), selector tables (%s) %.1f + %.1f MiB, conv bases %.1f KiB\n", now_s() - t0,
           h.small.size(), type_name(h.small.begin()->second.type), tb / 1048576.0, type_name(h.sel_type), h.sel_pred.size() / 1048576.0,
           h.sel_succ.size() / 1048576.0, h.conv_base.size() * 4 / 1024.0);
    CHECK(h.small.size() == 11, "11 small matrices (10 conv_proj + selector_hidden)");
    const size_t rowb = h.sel_type == GGML_TYPE_TQ1_0 ? TQ1_BYTES : RK * 2;
    CHECK(h.sel_pred.size() == (size_t) spec.n_vocab * rowb && h.sel_succ.size() == h.sel_pred.size(), "selector table bytes");
    CHECK(h.conv_base.size() == (size_t) NL * 2 * 2 * KC * E, "conv bases");
    const size_t vram = lb + tb + h.sel_pred.size() * 2 + h.conv_base.size() * 4;
    printf("  drafter weights on the card: %.3f GiB (+ %.1f MiB scratch, + %.1f MiB a context)\n", vram / 1073741824.0,
           DFlash2Drafter::scratch_bytes(spec.n_vocab) / 1048576.0, DFlash2Ctx::bytes() / 1048576.0);
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. TQ1_0

static void test_tq1(const GGUFFile & f, const DFlash2Spec & spec) {
    printf("[2] BF16 on the file's 13 small tensors; TQ1_0 vs ggml's dequantize_row_tq1_0 (bit-exact)\n");
    // fp16 scales
    int bad16 = 0;
    for (uint32_t u = 0; u < 65536; ++u) {
        const float a = tq1_h2f((uint16_t) u), b = ggml_fp16_to_fp32((ggml_fp16_t) u);
        if (memcmp(&a, &b, 4) != 0 && !(std::isnan(a) && std::isnan(b))) ++bad16;
    }
    CHECK(bad16 == 0, "fp16 -> fp32: %d of 65536 differ", bad16);
    printf("  fp16 scales: 65536 values, %d differ\n", bad16);

    // BF16: every weight of the 13 tensors, as the kernels read them (bf16_f32) vs ggml
    double t0 = now_s();
    size_t nw = 0, badb = 0;
    std::vector<float> ref;
    for (const auto & t : f.tensors()) {
        if (t.type != GGML_TYPE_BF16) continue;
        const int64_t K = t.ne[0], N = t.ne[1];
        ref.resize(K);
        const size_t rb = ggml_row_size(t.type, K);
        CHECK(t.nbytes == (size_t) K * N * 2, "%s: %zu bytes, not 2 a weight", t.name.c_str(), t.nbytes);
        for (int64_t r = 0; r < N; ++r) {
            const uint8_t * row = f.data(t) + (size_t) r * rb;
            ggml_get_type_traits(GGML_TYPE_BF16)->to_float(row, ref.data(), K);
            for (int64_t i = 0; i < K; ++i) {
                uint16_t b; memcpy(&b, row + 2 * i, 2);
                const float v = bf16_f32(b);
                badb += memcmp(&v, &ref[i], 4) != 0;
            }
            nw += K;
        }
    }
    printf("  BF16: %zu weights of the file's BF16 tensors in %.1f s, %zu differ from ggml\n", nw, now_s() - t0, badb);
    CHECK(badb == 0, "bf16 differs on %zu weights", badb);

    // TQ1_0: blocks ggml quantises from the file's conv projections (real weight statistics), plus byte-coverage blocks
    const auto * tr = ggml_get_type_traits(GGML_TYPE_TQ1_0);
    CHECK(tr->type_size == TQ1_BYTES && tr->blck_size == TQ1_QK, "ggml block_tq1_0 size %zu / %lld", tr->type_size, (long long) tr->blck_size);
    t0 = now_s();
    std::vector<uint8_t> blocks;
    int64_t nrows = 0;
    const int64_t K = E;
    for (int l = 0; l < NL; ++l)
        for (const char * k : {"attn_conv_proj.weight", "ffn_conv_proj.weight"}) {
            const TensorInfo & t = f.at("blk." + std::to_string(l) + "." + k);
            std::vector<float> w((size_t) K * t.ne[1]);
            for (int64_t r = 0; r < t.ne[1]; ++r)
                ggml_get_type_traits(t.type)->to_float(f.data(t) + (size_t) r * ggml_row_size(t.type, K), w.data() + (size_t) r * K, K);
            const size_t rb = ggml_row_size(GGML_TYPE_TQ1_0, K), o = blocks.size();
            blocks.resize(o + rb * t.ne[1]);
            ggml_quantize_chunk(GGML_TYPE_TQ1_0, w.data(), blocks.data() + o, 0, t.ne[1], K, nullptr);
            nrows += t.ne[1];
        }
    // coverage: 256 rows of 26 blocks; block b of row r has byte (r + 7 m + b) & 255 at code byte m, and a scale drawn
    // from every fp16 class (normal, subnormal, negative, zero, large)
    const uint16_t scales[] = {0x3c00, 0x0001, 0x03ff, 0x8400, 0x0000, 0x7bff, 0x2e66, 0xb555};
    std::vector<uint8_t> cov((size_t) 256 * (K / TQ1_QK) * TQ1_BYTES);
    for (int r = 0; r < 256; ++r)
        for (int b = 0; b < K / TQ1_QK; ++b) {
            uint8_t * blk = cov.data() + ((size_t) r * (K / TQ1_QK) + b) * TQ1_BYTES;
            for (int m = 0; m < 52; ++m) blk[m] = (uint8_t) (r + 7 * m + b);
            memcpy(blk + 52, &scales[(r + b) % 8], 2);
        }
    blocks.insert(blocks.end(), cov.begin(), cov.end());
    nrows += 256;
    std::vector<float> a(K), m(K), rep(K);
    std::vector<uint32_t> codes((size_t) (K / TQ1_QK) * TQ1R_WORDS); std::vector<float> d(K / TQ1_QK);
    size_t bad_deq = 0, bad_rep = 0;
    int counts[3] = {};
    const size_t rb = ggml_row_size(GGML_TYPE_TQ1_0, K);
    for (int64_t r = 0; r < nrows; ++r) {
        const uint8_t * row = blocks.data() + (size_t) r * rb;
        tr->to_float(row, a.data(), K);
        tq1_dequant_row(row, m.data(), K);
        tq1r_pack(row, K, 1, codes.data(), d.data());
        tq1r_unpack_row(codes.data(), d.data(), K, 0, rep.data());
        for (int64_t i = 0; i < K; ++i) {
            bad_deq += memcmp(&a[i], &m[i], 4) != 0;
            bad_rep += memcmp(&a[i], &rep[i], 4) != 0;
            counts[tq1_code(row + (i / TQ1_QK) * TQ1_BYTES, (int) (i % TQ1_QK))]++;
        }
    }
    printf("  TQ1_0: %lld rows x %lld weights (%lld blocks: %lld quantised by ggml from the conv projections, %d byte-coverage) in %.1f s\n",
           (long long) nrows, (long long) K, (long long) (nrows * (K / TQ1_QK)), (long long) ((nrows - 256) * (K / TQ1_QK)), 256 * (int) (K / TQ1_QK),
           now_s() - t0);
    printf("  trits -1 %d, 0 %d, +1 %d; weights differing from ggml: dequant %zu, TQ1R round trip %zu\n", counts[0], counts[1], counts[2], bad_deq, bad_rep);
    CHECK(bad_deq == 0, "tq1_dequant_row differs from ggml on %zu weights", bad_deq);
    CHECK(bad_rep == 0, "TQ1R round trip differs from ggml on %zu weights", bad_rep);
    CHECK(counts[0] > 0 && counts[1] > 0 && counts[2] > 0, "all three trits occur");
    // every byte value at every code byte position (52 positions x 256 values)
    int seen = 0;
    for (int mpos = 0; mpos < 52; ++mpos) {
        bool hit[256] = {};
        for (int r = 0; r < 256; ++r) hit[(uint8_t) (r + 7 * mpos)] = true;
        for (bool h : hit) seen += h;
    }
    CHECK(seen == 52 * 256, "byte coverage %d", seen);
    (void) spec;
}

// ---------------------------------------------------------------------------------------------------------------------
// 3a. grouped convolution vs a literal emulation of build_dflash2_conv's ggml ops

static void test_conv(const GGUFFile & f) {
    printf("[3a] DFlash-2 grouped conv vs build_dflash2_conv (ggml op emulation)\n");
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int NB = 2, NT = NB * T;   // two blocks: the tap must not read across a block boundary
    std::vector<float> x((size_t) NT * E), dyn((size_t) NT * NPROJ);
    for (auto & v : x) v = nd(rng);
    for (auto & v : dyn) v = 0.1f * nd(rng);
    double worst = 0;
    for (int layer : {0, 4})
        for (int kind = 0; kind < 2; ++kind) {
            const TensorInfo & bt = f.at("blk." + std::to_string(layer) + (kind ? ".ffn_conv_base" : ".attn_conv_base"));
            const float * base = (const float *) f.data(bt);   // ggml [E, KC, 2]: element (c, k, side) at c + E k + E KC side
            for (int side = 0; side < 2; ++side) {
                // ggml: coeffs [n_groups, kernel, 2, n_tokens] view at side -> [G, KC, nt]; repeat to [GS, G, KC, nt];
                // base_side [GS, G, KC] at side; weight_all = coeff + base; term_tap = weight_all[.., tap, t] * pad(blocks)
                std::vector<float> ref((size_t) NT * E, 0.0f);
                const int n_taps = std::min(KC, T);
                for (int tap = 0; tap < n_taps; ++tap)
                    for (int t = 0; t < NT; ++t) {
                        const int b = t / T, s = t % T;
                        for (int c = 0; c < E; ++c) {
                            const int j = c % GS, g = c / GS;
                            const float coeff = dyn[(size_t) t * NPROJ + g + (size_t) NG * tap + (size_t) NG * KC * side];
                            const float bs = base[(size_t) side * E * KC + j + (size_t) GS * g + (size_t) E * tap];
                            const float w = coeff + bs;
                            const float val = s >= tap ? x[((size_t) b * T + s - tap) * E + c] : 0.0f;
                            const float term = w * val;
                            ref[(size_t) t * E + c] = tap == 0 ? term : ref[(size_t) t * E + c] + term;
                        }
                    }
                // dflash2.h's conv_elem takes base as [side][tap][E] = the file's order
                double md = 0;
                for (int t = 0; t < NT; ++t) {
                    const int blk = t / T;
                    for (int c = 0; c < E; ++c) {
                        // conv_elem indexes rows of one block: pass the block's base pointers
                        const float y = conv_elem(x.data() + (size_t) blk * T * E, dyn.data() + (size_t) blk * T * NPROJ, base, t % T, side, c);
                        md = std::max(md, (double) std::fabs(y - ref[(size_t) t * E + c]));
                    }
                }
                worst = std::max(worst, md);
            }
        }
    printf("  layers 0 / 4, attention + FFN bases, sides 0 / 1, 2 blocks of 16 rows: max |conv_elem - ggml| = %.3g\n", worst);
    CHECK(worst < 1e-5, "conv differs by %g", worst);
}

// 3b. small matvec: k_smv's arithmetic on the host (BF16 and TQ1R) vs a double-precision ggml-dequantised reference
static std::vector<float> smv_host(const Dfl2Small & W, const float * x, int nt) {
    const int nb = (int) (W.K / TQ1_QK);
    std::vector<float> out((size_t) nt * W.N);
    for (int64_t n = 0; n < W.N; ++n)
        for (int t = 0; t < nt; ++t) {
            float lane[8] = {};
            for (int b = 0; b < nb; ++b)
                for (int s = 0; s < 8; ++s) {
                    const float * xs = x + (size_t) t * W.K + (size_t) b * TQ1_QK + 32 * s;
                    if (W.type == GGML_TYPE_TQ1_0) {
                        const uint32_t * c = W.codes.data() + ((size_t) n * nb + b) * TQ1R_WORDS + 2 * s;
                        lane[s] += W.d[(size_t) n * nb + b] * tq1r_dot32(c[0], c[1], xs);
                    } else lane[s] += bf16_dot32(W.bf.data() + (size_t) n * W.K + (size_t) b * TQ1_QK + 32 * s, xs);
                }
            // the kernel's butterfly over 8 lanes (xor 1, 2, 4): every lane ends with the same sum
            const float a = lane[0] + lane[1], b = lane[2] + lane[3], c = lane[4] + lane[5], d = lane[6] + lane[7];
            out[(size_t) t * W.N + n] = (a + b) + (c + d);
        }
    return out;
}

static void check_smv(const char * label, const Dfl2Small & W, const std::vector<float> & deq, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int nt = T;
    std::vector<float> x((size_t) nt * W.K);
    for (auto & v : x) v = nd(rng);
    const auto got = smv_host(W, x.data(), nt);
    double maxrel = 0, maxabs = 0;
    for (int64_t n = 0; n < W.N; ++n)
        for (int tt = 0; tt < nt; ++tt) {
            double s = 0, sa = 0;
            for (int64_t k = 0; k < W.K; ++k) {
                const double p = (double) deq[(size_t) n * W.K + k] * x[(size_t) tt * W.K + k];
                s += p; sa += std::fabs(p);
            }
            const double e = std::fabs(got[(size_t) tt * W.N + n] - s);
            maxabs = std::max(maxabs, e);
            maxrel = std::max(maxrel, e / (sa + 1e-30));
        }
    printf("  %-36s %-5s [%lld x %lld] x 16 columns: max |err| %.3g, max |err| / sum|terms| %.3g\n", label, type_name(W.type), (long long) W.K,
           (long long) W.N, maxabs, maxrel);
    CHECK(maxrel < 1e-5, "%s: relative error %g", label, maxrel);
}

static void test_smv(const GGUFFile & f, const DFlash2Host & h) {
    printf("[3b] small matvec (kernel sum order, BF16 and TQ1R) vs ggml dequant (double)\n");
    std::mt19937 rng(11);
    for (const char * name : {"blk.0.attn_conv_proj.weight", "blk.3.ffn_conv_proj.weight", "selector_hidden.weight"}) {
        const Dfl2Small & W = h.small.at(name);
        const TensorInfo & t = f.at(name);
        std::vector<float> deq((size_t) W.K * W.N);
        for (int64_t n = 0; n < W.N; ++n) ggml_get_type_traits(t.type)->to_float(f.data(t) + (size_t) n * ggml_row_size(t.type, W.K), deq.data() + (size_t) n * W.K, W.K);
        check_smv(name, W, deq, rng);
        if (t.type != GGML_TYPE_TQ1_0) {   // the same matrix through TQ1_0 (ggml quantises it), as a TQ1R matrix
            std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_TQ1_0, W.K) * W.N);
            ggml_quantize_chunk(GGML_TYPE_TQ1_0, deq.data(), q.data(), 0, W.N, W.K, nullptr);
            const Dfl2Small Q = dflash2_small(GGML_TYPE_TQ1_0, q.data(), W.K, W.N);
            for (int64_t n = 0; n < W.N; ++n) ggml_get_type_traits(GGML_TYPE_TQ1_0)->to_float(q.data() + (size_t) n * ggml_row_size(GGML_TYPE_TQ1_0, W.K), deq.data() + (size_t) n * W.K, W.K);
            check_smv((std::string(name) + " as TQ1_0").c_str(), Q, deq, rng);
        }
    }
}

// 3c. two-pass top-k: k_topk1 / k_topk2 emulated with the shared topk_push / topk_pop / better, vs a full sort
static void topk_kernels_host(const float * logits, int nv, float scale, float cap, int32_t * cid, float * cval) {
    std::vector<float> pv(NSEG * TOP); std::vector<int> pid(NSEG * TOP);
    const int L = (nv + NSEG - 1) / NSEG;
    for (int seg = 0; seg < NSEG; ++seg) {
        const int beg = seg * L, end = std::min(nv, beg + L);
        std::vector<std::array<float, TOP>> v(256); std::vector<std::array<int, TOP>> id(256);
        for (int th = 0; th < 256; ++th) {
            v[th].fill(-INFINITY); id[th].fill(0x7fffffff);
            for (int j = beg + th; j < end; j += 256) {
                const float xv = logit_xform(logits[j], scale, cap);
                if (xv == xv) topk_push(v[th].data(), id[th].data(), xv, j);
            }
        }
        for (int k = 0; k < TOP; ++k) {
            float bv = -INFINITY; int bi = 0x7fffffff;
            for (int th = 0; th < 256; ++th) if (better(v[th][0], id[th][0], bv, bi)) { bv = v[th][0]; bi = id[th][0]; }
            pv[seg * TOP + k] = bv; pid[seg * TOP + k] = bi;
            for (int th = 0; th < 256; ++th) if (id[th][0] == bi) topk_pop(v[th].data(), id[th].data());
        }
    }
    for (int i = 0; i < NSEG * TOP; ++i) {
        int rank = 0;
        for (int j = 0; j < NSEG * TOP; ++j) rank += better(pv[j], pid[j], pv[i], pid[i]);
        if (rank < TOP) { cid[rank] = pid[i]; cval[rank] = pv[i]; }
    }
}

static void topk_ref(const float * logits, int nv, float scale, float cap, int32_t * cid, float * cval) {
    std::vector<int> idx(nv);
    std::iota(idx.begin(), idx.end(), 0);
    std::vector<float> v(nv);
    for (int i = 0; i < nv; ++i) v[i] = logit_xform(logits[i], scale, cap);
    std::partial_sort(idx.begin(), idx.begin() + TOP, idx.end(), [&](int a, int b) { return v[a] > v[b] || (v[a] == v[b] && a < b); });
    for (int k = 0; k < TOP; ++k) { cid[k] = idx[k]; cval[k] = v[idx[k]]; }
}

static void test_topk(int nv) {
    printf("[3c] two-pass top-16 (16 segments x 256 lanes, rank merge) vs a full sort\n");
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 4.0f);
    int bad = 0, cases = 0;
    std::vector<float> lg(nv);
    for (int c = 0; c < 8; ++c) {
        for (auto & v : lg) v = nd(rng);
        if (c & 1) for (auto & v : lg) v = std::round(v * 2.0f) / 2.0f;              // heavy ties
        if (c == 2) for (int k = 0; k < 40; ++k) lg[nv - 1 - k] = 100.0f;           // the winners in the last segment
        if (c == 4) lg[12345] = NAN;                                                // a NaN is never a candidate
        const float scale = c >= 6 ? 0.1961161f : 0.0f, cap = c == 7 ? 20.0f : 0.0f;
        int32_t a[TOP], b[TOP]; float av[TOP], bv[TOP];
        topk_kernels_host(lg.data(), nv, scale, cap, a, av);
        topk_ref(lg.data(), nv, scale, cap, b, bv);
        ++cases;
        if (memcmp(a, b, sizeof a) || memcmp(av, bv, sizeof av)) {
            ++bad;
            printf("  case %d differs: first ids %d/%d %d/%d\n", c, a[0], b[0], a[1], b[1]);
        }
    }
    printf("  %d cases over %d logits (ties, NaN, winners in one segment, logit scale / softcap): %d differ\n", cases, nv, bad);
    CHECK(bad == 0, "top-k differs in %d cases", bad);
}

// 3d. lattice + walk on the file's selector, vs llama.cpp's semantics written out directly
struct LatRef { std::vector<int32_t> ids; std::vector<float> score; };   // per position: [TOP] ids, [pred][cand] scores

static void test_selector(const GGUFFile & f, const DFlash2Host & h, const DFlash2Spec & spec) {
    printf("[3d] selector lattice + greedy walk vs build_dflash2_selector + the dflash2 walk (real selector tables)\n");
    const int nv = (int) spec.n_vocab;
    const TensorInfo & th = f.at("selector_hidden.weight"), & tp = f.at("selector_predecessor.weight"), & ts = f.at("selector_successor.weight");
    std::vector<float> Wh((size_t) RK * E);
    for (int r = 0; r < RK; ++r) ggml_get_type_traits(th.type)->to_float(f.data(th) + (size_t) r * ggml_row_size(th.type, E), Wh.data() + (size_t) r * E, E);
    auto row_of = [&](const TensorInfo & t, int tok, float * out) { ggml_get_type_traits(t.type)->to_float(f.data(t) + (size_t) tok * ggml_row_size(t.type, RK), out, RK); };
    const bool tq = h.sel_type == GGML_TYPE_TQ1_0;

    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> tokd(0, nv - 1);
    int runs = 0, id_bad = 0, walk_bad = 0, walkp_bad = 0, drafted = 0;
    double sc_worst = 0;
    for (int run = 0; run < 6; ++run) {
        // h: rows 1..P of the drafter's output_norm (unit rms), logits: peaked like an LM's
        std::vector<float> hrow((size_t) P * E), lg((size_t) P * nv);
        for (auto & v : hrow) v = nd(rng);
        for (int i = 0; i < P; ++i) {
            float * l = lg.data() + (size_t) i * nv;
            for (int v = 0; v < nv; ++v) l[v] = 2.0f * nd(rng);
            for (int k = 0; k < 24; ++k) l[tokd(rng)] += 8.0f + 4.0f * nd(rng);
        }
        const int anchor = tokd(rng);

        // ---- reference: llama.cpp's graph, written out (gate = selector_hidden . t_embd; top_k; get_rows; mul; mul_mat; + unary)
        std::vector<LatRef> ref(P);
        for (int i = 0; i < P; ++i) {
            std::vector<double> gate(RK);
            for (int r = 0; r < RK; ++r) { double s = 0; for (int k = 0; k < E; ++k) s += (double) Wh[(size_t) r * E + k] * hrow[(size_t) i * E + k]; gate[r] = s; }
            ref[i].ids.resize(TOP); std::vector<float> un(TOP);
            topk_ref(lg.data() + (size_t) i * nv, nv, 0.0f, 0.0f, ref[i].ids.data(), un.data());
            const int npred = i == 0 ? 1 : TOP;
            ref[i].score.assign(TOP * TOP, 0.0f);
            std::vector<float> pr(RK), su(RK);
            for (int p = 0; p < npred; ++p) {
                row_of(tp, i == 0 ? anchor : ref[i - 1].ids[p], pr.data());
                for (int c = 0; c < TOP; ++c) {
                    row_of(ts, ref[i].ids[c], su.data());
                    double s = 0;
                    for (int r = 0; r < RK; ++r) s += (double) su[r] * ((double) pr[r] * gate[r]);
                    ref[i].score[p * TOP + c] = (float) (s + un[c]);
                }
            }
            if (npred == 1) for (int p = 1; p < TOP; ++p) for (int c = 0; c < TOP; ++c) ref[i].score[p * TOP + c] = ref[i].score[c];   // ggml_repeat_4d
        }
        // the walk, as common_speculative_impl_draft_dflash2::draft (greedy, p_min)
        auto ref_walk = [&](float p_min, std::vector<int32_t> & out) {
            int pred = 0;
            for (int i = 0; i < P; ++i) {
                const float * scores = ref[i].score.data() + (size_t) pred * TOP;
                pred = (int) std::distance(scores, std::max_element(scores, scores + TOP));
                if (p_min > 0.0f) {
                    float sum = 0.0f;
                    for (int k = 0; k < TOP; ++k) sum += std::exp(scores[k] - scores[pred]);
                    if (1.0f / sum < p_min) break;
                }
                out.push_back(ref[i].ids[pred]);
            }
        };

        // ---- the drafter's arithmetic: k_smv for the gate, k_topk1/2, k_lattice (lattice_score on sel_value rows), walk
        const auto gate = smv_host(h.small.at("selector_hidden.weight"), hrow.data(), P);
        std::vector<LatticeRow> lat(P);
        for (int i = 0; i < P; ++i) {
            float cval[TOP];
            topk_kernels_host(lg.data() + (size_t) i * nv, nv, 0.0f, 0.0f, lat[i].id, cval);
            const int npred = i == 0 ? 1 : TOP;
            std::vector<float> cond((size_t) TOP * RK), succ((size_t) TOP * RK);
            for (int p = 0; p < npred; ++p) {
                const int tok = i == 0 ? anchor : lat[i - 1].id[p];
                for (int e = 0; e < RK; ++e) cond[(size_t) p * RK + e] = sel_value(h.sel_pred.data(), tq, tok, e) * gate[(size_t) i * RK + e];
            }
            for (int c = 0; c < TOP; ++c)
                for (int e = 0; e < RK; ++e) succ[(size_t) c * RK + e] = sel_value(h.sel_succ.data(), tq, lat[i].id[c], e);
            for (int p = 0; p < TOP; ++p)
                for (int c = 0; c < TOP; ++c)
                    lat[i].s[p][c] = lattice_score(cond.data() + (size_t) (npred == 1 ? 0 : p) * RK, succ.data() + (size_t) c * RK, cval[c], 0.0f);
        }
        for (int i = 0; i < P; ++i) {
            if (memcmp(lat[i].id, ref[i].ids.data(), TOP * 4)) ++id_bad;
            for (int k = 0; k < TOP * TOP; ++k) sc_worst = std::max(sc_worst, (double) std::fabs((&lat[i].s[0][0])[k] - ref[i].score[k]));
        }
        int32_t out[P]; float conf[P];
        const int n = walk(lat.data(), P, 0.0f, out, conf);
        std::vector<int32_t> rw; ref_walk(0.0f, rw);
        if (n != (int) rw.size() || !std::equal(rw.begin(), rw.end(), out)) ++walk_bad;
        const int np = walk(lat.data(), P, 0.5f, out, conf);
        std::vector<int32_t> rp; ref_walk(0.5f, rp);
        if (np != (int) rp.size() || !std::equal(rp.begin(), rp.end(), out)) ++walkp_bad;
        drafted += n;
        if (run == 0) {
            printf("  run 0: anchor %d -> draft", anchor);
            for (int k = 0; k < n; ++k) printf(" %d(%.2f)", out[k], conf[k]);
            printf("; with p_min 0.5: %d tokens\n", np);
        }
        ++runs;
    }
    printf("  %d runs x %d positions: candidate sets differing %d, max |score - ref| %.3g, walks differing %d (p_min 0.5: %d), %d tokens drafted\n",
           runs, P, id_bad, sc_worst, walk_bad, walkp_bad, drafted);
    CHECK(id_bad == 0, "candidates differ at %d positions", id_bad);
    CHECK(sc_worst < 1e-3, "scores differ by %g", sc_worst);
    CHECK(walk_bad == 0 && walkp_bad == 0, "walks differ (%d, %d)", walk_bad, walkp_bad);
}

// 3e. context ring bookkeeping (no GPU: the ring buffer itself is not touched)
static void test_ring() {
    printf("[3e] context ring: ingest / trim / rollback bookkeeping\n");
    DFlash2Ctx c;
    auto ingest = [&](int n, int pos0) { return DFlash2Drafter::ingest_plan(c, n, pos0); };   // ingest() minus the kernels
    const int skip = ingest(5000, 0);
    CHECK(skip == 5000 - CAP && c.lo == 5000 - CAP && c.hi == 5000, "long prefill keeps the last CAP rows (%d: %d, %d)", skip, c.lo, c.hi);
    ingest(16, 5000);   // verify rows of a whole block
    DFlash2Drafter::trim(c, 5000 + 3);   // 2 drafts accepted + the anchor
    CHECK(c.hi == 5003 && c.lo == 5016 - CAP, "trim after verification (%d, %d)", c.lo, c.hi);
    CHECK(5003 - (WIN - 1) >= c.lo, "the next draft's whole window is still in the ring");
    ingest(4, 5001);    // re-ingest over the tail: implicit trim
    CHECK(c.hi == 5005, "overlapping ingest trims (%d)", c.hi);
    ingest(1, 9000);    // a gap drops the old context
    CHECK(c.lo == 9000 && c.hi == 9001, "gap (%d, %d)", c.lo, c.hi);
    printf("  ok\n");
}

int main(int argc, char ** argv) {
    const std::string path = argc > 1 ? argv[1] : "/mnt/nvme/models/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf";
    printf("test_dflash2: %s\n", path.c_str());
    try {
        GGUFFile f;
        f.open(path);
        DFlash2Spec spec;
        test_manifest(f, spec);
        test_tq1(f, spec);
        const DFlash2Host h = DFlash2Host::build(f, spec);
        test_conv(f);
        test_smv(f, h);
        test_topk((int) spec.n_vocab);
        test_selector(f, h, spec);
        test_ring();
    } catch (const std::exception & e) {
        printf("  FAIL exception: %s\n", e.what());
        ++g_fail;
    }
    printf("test_dflash2: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
