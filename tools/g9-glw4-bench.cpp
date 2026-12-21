// g9-glw4-bench MODEL.gguf [--nt N] [--iters I] [--match SUBSTR]
// Per-shape bandwidth of the Muse Glimmer decode matvecs on the model's own Q4_K tensors: k_gl_w4 (gl_w4_mv) and
// mv_q8, at nt columns (default 1 = decode). Bytes = the matrix's own Q4_K size: GB/s tells how far a kernel is from
// the die's streaming peak. Only the named tensors are loaded.
#include "gguf_file.h"
#include "config.h"
#include "model.h"
#include "mv.h"
#include "gl_w4.h"
#include "tsplit_cut.h"
#include "device.h"
#include "ggml.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>

using namespace g9;

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-glw4-bench MODEL.gguf [--nt N] [--iters I] [--match SUBSTR]\n"); return 1; }
    int nt = 1, iters = 200;
    bool half = false, pairs = false;
    std::string match = "blk.0.";
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--nt")) nt = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters")) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--match")) match = argv[++i];
        else if (!strcmp(argv[i], "--half")) half = true;       // the hybrid rank 0's shapes (glimmer_ts_config/slice)
        else if (!strcmp(argv[i], "--pairs")) pairs = true;     // also time mv_q8_glu / mv_q8_pair where they apply
    }
    GGUFFile f;
    f.open(argv[1]);
    const ModelConfig mc = load_config(f);
    if (mc.arch != Arch::GLIMMER) { fprintf(stderr, "%s: not a muse-glimmer model\n", argv[1]); return 1; }
    // only the tensors we measure: a name filter over the matrices glimmer would load
    std::vector<std::string> names;
    for (const TensorInfo & t : f.tensors())
        if (t.n_dims >= 2 && t.name.find(match) != std::string::npos && t.type == GGML_TYPE_Q4_K) names.push_back(t.name);
    if (names.empty()) { fprintf(stderr, "no Q4_K matrices match \"%s\"\n", match.c_str()); return 1; }
    std::function<TensorSlice(const TensorInfo &)> slice;
    if (half) slice = [&](const TensorInfo & t) { return glimmer_ts_slice(mc.glim, t); };
    Weights w;
    w.load(f, [](const TensorInfo &) { return true; }, [&](const TensorInfo & t) {
        for (const auto & n : names) if (n == t.name) return false;
        return true;
    }, false, slice, 0);
    hipStream_t st;
    G9_CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    int dev = 0;
    G9_CK(hipGetDevice(&dev));
    printf("%s  nt %d  iters %d  card %d\n%-34s %6s %6s %8s %10s %10s %10s %10s\n", f.path().c_str(), nt, iters, dev, "tensor", "N", "K",
           "MB", "w4 us", "w4 GB/s", "mv us", "mv GB/s");
    DevBuf yl, out, yq;
    double tot_w4 = 0, tot_mv = 0, tot_b = 0;
    for (const auto & n : names) {
        const DevMat & W = w.mat(n);
        const int64_t K = W.L.K, N = W.L.N, nb = K / 32;
        const size_t bytes = (size_t) W.L.mat_bytes;
        yq.alloc((size_t) nt * nb * 36);
        out.alloc((size_t) nt * N * 4);
        std::vector<float> x((size_t) nt * K);
        for (size_t i = 0; i < x.size(); ++i) x[i] = (float) ((int) (i % 97) - 48) * 0.01f;
        DevBuf xd;
        xd.alloc(x.size() * 4);
        G9_CK(hipMemcpy(xd.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
        quantize_q8_1(xd.as<float>(), yq.p, K, nt, st);
        G9_CK(hipStreamSynchronize(st));
        const bool ok = gl_w4_ok(W);
        float * const optr = (float *) out.p;
        double w4_us = 0, mv_us = 0;
        if (ok) {
            const DevMat * w1 = &W;
            const int64_t os = N;
            for (int i = 0; i < 5; ++i) gl_w4_mv(&w1, 1, yq.p, &optr, &os, nt, st, yl);
            G9_CK(hipStreamSynchronize(st));
            const double t0 = now_s();
            for (int i = 0; i < iters; ++i) gl_w4_mv(&w1, 1, yq.p, &optr, &os, nt, st, yl);
            G9_CK(hipStreamSynchronize(st));
            w4_us = (now_s() - t0) / iters * 1e6;
        }
        {
            for (int i = 0; i < 5; ++i) mv_q8(W, 0, yq.p, nb, out.as<float>(), N, nt, st);
            G9_CK(hipStreamSynchronize(st));
            const double t0 = now_s();
            for (int i = 0; i < iters; ++i) mv_q8(W, 0, yq.p, nb, out.as<float>(), N, nt, st);
            G9_CK(hipStreamSynchronize(st));
            mv_us = (now_s() - t0) / iters * 1e6;
        }
        const double b = (double) bytes;
        printf("%-34s %6lld %6lld %8.1f %10.1f %10.1f %10.1f %10.1f%s\n", n.c_str(), (long long) N, (long long) K, b / 1e6, w4_us,
               ok ? b / w4_us / 1e3 : 0.0, mv_us, b / mv_us / 1e3, ok ? "" : "  (gl_w4_ok: no)");
        tot_w4 += w4_us; tot_mv += mv_us; tot_b += b;
    }
    printf("total %.1f MB: w4 %.1f us (%.1f GB/s), mv_q8 %.1f us (%.1f GB/s)\n", tot_b / 1e6, tot_w4, tot_b / tot_w4 / 1e3, tot_mv,
           tot_b / tot_mv / 1e3);
    if (pairs) {   // the fused one-launch paths decode takes with G9_GL_W4=2
        const DevMat * fg = w.find_mat("blk.0.ffn_gate.weight"), * fu = w.find_mat("blk.0.ffn_up.weight");
        const DevMat * q = w.find_mat("blk.0.attn_q.weight"), * ag = w.find_mat("blk.0.attn_gate.weight");
        DevBuf yq, o1, o2;
        if (fg && fu) {
            yq.alloc((size_t) q8_bytes(fg->L.K));
            o1.alloc((size_t) fg->L.N * 4);
            std::vector<float> x(fg->L.K, 0.01f);
            DevBuf xd;
            xd.alloc(x.size() * 4);
            G9_CK(hipMemcpy(xd.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
            quantize_q8_1(xd.as<float>(), yq.p, fg->L.K, 1, st);
            const bool okg = mv_q8_glu_ok(*fu, *fg);
            if (okg) {
                for (int i = 0; i < 5; ++i) mv_q8_glu(*fu, *fg, yq.p, (float *) o1.p, st);
                G9_CK(hipStreamSynchronize(st));
                const double t0 = now_s();
                for (int i = 0; i < iters; ++i) mv_q8_glu(*fu, *fg, yq.p, (float *) o1.p, st);
                G9_CK(hipStreamSynchronize(st));
                const double us = (now_s() - t0) / iters * 1e6;
                const double by = (double) (fu->L.mat_bytes + fg->L.mat_bytes);
                printf("mv_q8_glu (gate+up, 1 col): %.1f us, %.1f GB/s\n", us, by / us / 1e3);
            } else printf("mv_q8_glu: not for these shapes\n");
        }
        if (q && ag) {
            DevBuf yq2, oa, ob;
            yq2.alloc((size_t) q8_bytes(q->L.K));
            oa.alloc((size_t) q->L.N * 4);
            ob.alloc((size_t) ag->L.N * 4);
            std::vector<float> x(q->L.K, 0.01f);
            DevBuf xd;
            xd.alloc(x.size() * 4);
            G9_CK(hipMemcpy(xd.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
            quantize_q8_1(xd.as<float>(), yq2.p, q->L.K, 1, st);
            for (int i = 0; i < 5; ++i) mv_q8_pair(*q, yq2.p, (float *) oa.p, *ag, yq2.p, (float *) ob.p, st);
            G9_CK(hipStreamSynchronize(st));
            const double t0 = now_s();
            for (int i = 0; i < iters; ++i) mv_q8_pair(*q, yq2.p, (float *) oa.p, *ag, yq2.p, (float *) ob.p, st);
            G9_CK(hipStreamSynchronize(st));
            const double us = (now_s() - t0) / iters * 1e6;
            const double by = (double) (q->L.mat_bytes + ag->L.mat_bytes);
            printf("mv_q8_pair (q+gate, 1 col): %.1f us, %.1f GB/s\n", us, by / us / 1e3);
        }
    }
    return 0;
}
