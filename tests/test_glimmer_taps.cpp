// Muse Glimmer 1.5 on the GPU: the DFlash-2 taps of a layer split (G9_SPLIT) reach the home card.
//
//   test_glimmer_taps MODEL.gguf [--n LEN (64)]          (G9_SPLIT / G9_TSPLIT, as g9-gen)
//
// The drafter's five taps {2, 14, 26, 38, 50} sit on four different sides of a 4-side hybrid, so four of the five slots
// have to ride the hops. One pass with all five, then one pass for each layer alone: the 5-slot buffer's slot j must be
// bit-identical to the one-layer run's slot 0, the home pair's two cards must hold the same rows, and the tap of layer 0
// must be the token embedding. Not a CMake target: link it by hand against build/libg9core.a (as tests/test_glimmer_state.cpp).
#include "glimmer.h"
#include "../src/models/muse-glimmer/dflash2.h"
#include "config.h"
#include "model.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace g9;
static int g_fail = 0;
static void check(bool ok, const std::string & what) { printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str()); fflush(stdout); g_fail += !ok; }

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_glimmer_taps MODEL.gguf [--n LEN]\n"); return 2; }
    int LEN = 64;
    for (int i = 2; i < argc; ++i) if (!strcmp(argv[i], "--n") && i + 1 < argc) LEN = atoi(argv[++i]);
    GGUFFile f;
    f.open(argv[1]);
    const ModelConfig mc = load_config(f);
    GlimmerOptions go;
    go.n_ctx = LEN + 64;
    Glimmer m(f, mc.glim, go);
    G9_CK(hipSetDevice(m.home_device()));
    const int E = mc.glim.n_embd;
    const bool ts = m.tsplit() && m.lm_split();
    if (ts) m.set_tap_both(true);
    std::vector<int32_t> T(LEN);
    uint32_t s = 7;
    auto rnd = [&] { s = s * 1664525u + 1013904223u; return s >> 8; };
    for (int i = 0; i < LEN; ++i) T[i] = 1000 + (int32_t) (rnd() % 60000);

    // one pass with these tap layers: this rank's buffer and (tensor split) rank 1's, [nt][nj * E]
    auto run = [&](const std::vector<int> & layers, std::vector<float> & h0, std::vector<float> & h1) {
        m.reset();
        m.set_tap_layers(layers);
        m.prefill(T.data(), LEN);
        G9_CK(hipStreamSynchronize(m.stream()));
        const size_t n = (size_t) m.tap_rows() * layers.size() * E;
        if (m.tap_rows() != LEN) { printf("  FAIL tap_rows %d, expected %d\n", m.tap_rows(), LEN); ++g_fail; }
        h0.resize(n);
        G9_CK(hipMemcpy(h0.data(), m.tap_buffer(), n * 4, hipMemcpyDeviceToHost));
        h1.clear();
        if (ts) {
            h1.resize(n);
            G9_CK(hipMemcpy(h1.data(), m.tap_buffer_rank(1), n * 4, hipMemcpyDeviceToHost));
        }
        return n;
    };

    const std::vector<int> L5 = {2, 14, 26, 38, 50};
    std::vector<float> a, a1, b, b1;
    const size_t n5 = run(L5, a, a1);
    printf("%s: %s, %zu floats a pass (%zu a row)\n", argv[1],
           m.lsplit() ? (m.tsplit() ? "hybrid" : "layer split") : (m.tsplit() ? "tensor split" : "one card"), n5,
           L5.size() * (size_t) E);
    for (size_t j = 0; j < L5.size(); ++j) {
        const float * p = a.data() + j * E;
        double sum = 0; int bad = 0;
        for (int r = 0; r < m.tap_rows(); ++r)
            for (int i = 0; i < E; ++i) { float v = a[((size_t) r * L5.size() + j) * E + i]; sum += fabs(v); bad += !std::isfinite(v); }
        check(bad == 0 && sum > 1e-3, "slot " + std::to_string(j) + " (layer " + std::to_string(L5[j]) + "): finite, non-zero (|sum| " + std::to_string(sum) + ")");
    }
    if (ts) check(a == a1, "both ranks of the home pair hold the same rows");
    // every slot must hold a different layer's residual
    bool differ = true;
    for (size_t j = 0; j < L5.size() && differ; ++j)
        for (size_t k = j + 1; k < L5.size() && differ; ++k)
            for (int r = 0; r < m.tap_rows() && differ; ++r)
                if (!memcmp(a.data() + ((size_t) r * L5.size() + j) * E, a.data() + ((size_t) r * L5.size() + k) * E, (size_t) E * 4)) differ = false;
    check(differ, "the five slots differ");
    // one pass a layer: its slot 0 is the same bytes as the 5-tap run's slot j
    for (size_t j = 0; j < L5.size(); ++j) {
        run({L5[j]}, b, b1);
        int bad = 0;
        for (int r = 0; r < m.tap_rows(); ++r)
            bad += memcmp(a.data() + ((size_t) r * L5.size() + j) * E, b.data() + (size_t) r * E, (size_t) E * 4) != 0;
        check(bad == 0, "slot " + std::to_string(j) + " (layer " + std::to_string(L5[j]) + ") = the one-layer run's rows");
        if (ts) check(b == b1, "  layer " + std::to_string(L5[j]) + ": both ranks agree");
    }
    // the tap of layer 0 is the residual entering layer 0: rms(embedding), no weight (glimmer.hip pass: mix MODE 0)
    {
        run({0}, b, b1);
        DFlash2Target tg;
        tg.embed = DFlash2Target::embed_from(f, f.at("token_embd.weight"));
        std::vector<float> row(E);
        const float eps = mc.glim.eps;
        double md = 0, mx = 0;
        for (int r = 0; r < m.tap_rows(); ++r) {
            tg.embed(T[r], row.data());
            double ss = 0;
            for (int i = 0; i < E; ++i) ss += (double) row[i] * (double) row[i];
            const float sf = 1.0f / sqrtf((float) (ss / E) + eps);
            for (int i = 0; i < E; ++i) {
                const double ref = (double) row[i] * sf;
                md = std::max(md, fabs((double) b[(size_t) r * E + i] - ref));
                mx = std::max(mx, fabs(ref));
            }
        }
        check(md <= 1e-4 * mx, "tap of layer 0 = rms(token embedding) (max |diff| " + std::to_string(md) + " of " + std::to_string(mx) + ")");
    }
    printf("%s\n", g_fail ? "FAILED" : "PASS");
    return g_fail ? 1 : 0;
}
