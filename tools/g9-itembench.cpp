// g9-itembench MODEL.gguf [--tensor SUBSTR] [--window W] [--experts E]: the MoE prefill item kernel on real weights:
// items of up to W rows per expert (the prefill's grouping) against mv_q8_ids (a row a pair) and a single dense mv_q8,
// in GB/s of weight bytes read and GMAC/s of the columns computed.
#include "gguf_file.h"
#include "config.h"
#include "repack.h"
#include "mv.h"
#include "device.h"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <string>
#include <functional>
#include <algorithm>

using namespace g9;

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-itembench MODEL.gguf [--window W] [--experts E]\n"); return 1; }
    std::string match = "ffn_up_exps";
    int W = 8, EX = 64, T = 8;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--tensor")) match = argv[++i];
        else if (!strcmp(argv[i], "--window")) W = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--experts")) EX = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tokens")) T = atoi(argv[++i]);
    }
    GGUFFile f; f.open(argv[1]);
    const ModelConfig mc = load_config(f);
    const TensorInfo * tp = nullptr;
    for (auto & t : f.tensors()) if (t.name.find(match) != std::string::npos && t.n_dims >= 3 && t.ne[2] > 1) { tp = &t; break; }
    if (!tp) { fprintf(stderr, "no tensor %s\n", match.c_str()); return 1; }
    const int64_t K = tp->ne[0], N = tp->ne[1], nmat = tp->ne[2] * tp->ne[3];
    printf("%s type %s K %lld N %lld experts %lld\n", tp->name.c_str(), type_name(tp->type), (long long) K, (long long) N, (long long) nmat);
    const int ex = std::min<int>(EX, (int) nmat);
    // the same expert's raw rows copied ex times (a pack of ex matrices, the same v4 layout the engine uses)
    V4Layout L = v4_layout(tp->type, K, N, ex);
    std::vector<uint8_t> raw((size_t) (tp->type == GGML_TYPE_MXFP4 ? ggml_row_size(tp->type, K) : ggml_row_size(tp->type, K)) * N * ex);
    {
        const size_t rb = ggml_row_size(tp->type, K), one = rb * (size_t) N;
        for (int e = 0; e < ex; ++e) memcpy(raw.data() + (size_t) e * one, f.data(*tp), one);
    }
    std::vector<uint8_t> pk(L.bytes);
    v4_pack(L, raw.data(), pk.data());
    raw.clear(); raw.shrink_to_fit();
    hipStream_t st; G9_CK(hipStreamCreate(&st));
    DevBuf dw(L.bytes); G9_CK(hipMemcpy(dw.p, pk.data(), L.bytes, hipMemcpyHostToDevice));
    DevMat M{L, dw.as<uint8_t>()};
    // rows: EXT tokens a expert, grouped into items of W rows
    const int EXT = ((T + W - 1) / W) * W;   // rows an expert's items occupy (padded to the item width)
    const int nt_rows = ex * EXT;
    std::vector<int> items;    // (expert, first y row)
    for (int e = 0; e < ex; ++e)
        for (int r = 0; r < EXT; r += W) { items.push_back(e); items.push_back(e * EXT + r); }
    const int n_it = (int) items.size() / 2;
    std::vector<float> x((size_t) nt_rows * K, 0.0f);
    std::mt19937 rng(3); std::normal_distribution<float> nd(0.f, 1.f);
    for (auto & v : x) v = nd(rng);
    DevBuf dx(x.size() * 4), dq(q8_bytes(K) * nt_rows), dout((size_t) nt_rows * N * 4);
    G9_CK(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    quantize_q8_1(dx.as<float>(), dq.p, K, nt_rows, st);
    DevBuf dit((items.size() + 2) * 4), dids((size_t) nt_rows * 4);
    { std::vector<int> ids; for (int e = 0; e < ex; ++e) for (int r = 0; r < EXT; ++r) ids.push_back(e);
      G9_CK(hipMemcpy(dids.p, ids.data(), ids.size() * 4, hipMemcpyHostToDevice)); }
    G9_CK(hipMemcpy(dit.p, items.data(), items.size() * 4, hipMemcpyHostToDevice));
    hipEvent_t e0, e1; G9_CK(hipEventCreate(&e0)); G9_CK(hipEventCreate(&e1));
    auto timeit = [&](const char * name, double bytes, double macs, const std::function<void()> & run) {
        for (int i = 0; i < 3; ++i) run();
        G9_CK(hipStreamSynchronize(st));
        double best = 1e30;
        for (int trial = 0; trial < 5; ++trial) {
            G9_CK(hipEventRecord(e0, st));
            for (int i = 0; i < 10; ++i) run();
            G9_CK(hipEventRecord(e1, st)); G9_CK(hipEventSynchronize(e1));
            float ms; G9_CK(hipEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms * 1e3 / 10);
        }
        printf("  %-22s %8.1f us   %6.1f GB/s  %6.1f GMAC/s\n", name, best, bytes / (best * 1e-6) / 1e9, macs / (best * 1e-6) / 1e9);
    };
    const double ysb = (double) q8_bytes(K);
    printf("items %d x %d rows (W %d), tokens a expert %d, padded rows %d, useful %d\n", n_it, W, W, T, nt_rows, ex * T);
    timeit("mv_q8_items", (double) n_it * (double) (K * N) * (((double) L.bytes / (double) ex / (double) (K * N))), (double) n_it * W * K * N,
           [&] { mv_q8_items(M, dit.as<int>(), n_it, dq.p, K / 32, dout.as<float>(), N, st); });
    timeit("mv_q8_ids", (double) nt_rows * (double) (K * N) * (((double) L.bytes / (double) ex / (double) (K * N))), (double) nt_rows * K * N,
           [&] { mv_q8_ids(M, dids.as<int>(), nt_rows, dq.p, K / 32, dout.as<float>(), N, st); });
    for (int nt = 1; nt <= 8; nt *= 2)
        timeit(nt == 1 ? "mv_q8 nt=1" : nt == 2 ? "mv_q8 nt=2" : nt == 4 ? "mv_q8 nt=4" : "mv_q8 nt=8",
               (double) (K * N) * (((double) L.bytes / (double) ex / (double) (K * N))), (double) nt * K * N,
               [&] { mv_q8(M, 0, dq.p, K / 32, dout.as<float>(), N, nt, st); });
    (void) ysb;
    return 0;
}
