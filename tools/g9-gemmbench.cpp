// g9-gemmbench MODEL.gguf [--tensor SUBSTR] [--nt N]: Gemm::run (fp16 dequant + rocBLAS) on one real matrix: ms and
// TFLOPS of the GEMM, and the dequant separately (G9_GEMM_PROF=1: ms g9 prints dq/mm in Gemm itself).
#include "gguf_file.h"
#include "config.h"
#include "repack.h"
#include "gemm.h"
#include "mv.h"
#include "device.h"
#include <cstdio>
#include <cstring>
#include <chrono>
#include <random>
#include <vector>
#include <string>

using namespace g9;

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: g9-gemmbench MODEL.gguf [--tensor S] [--nt N]\n"); return 1; }
    std::string match = "blk.0.ffn_up.weight";
    int NT = 256;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--tensor")) match = argv[++i];
        else if (!strcmp(argv[i], "--nt")) NT = atoi(argv[++i]);
    }
    GGUFFile f; f.open(argv[1]);
    const ModelConfig mc = load_config(f);
    const TensorInfo * tp = nullptr;
    for (auto & t : f.tensors()) if (t.name == match) { tp = &t; break; }
    if (!tp) { fprintf(stderr, "no tensor %s\n", match.c_str()); return 1; }
    const int64_t K = tp->ne[0], N = tp->ne[1];
    printf("%s type %s K %lld N %lld nt %d\n", tp->name.c_str(), type_name(tp->type), (long long) K, (long long) N, NT);
    V4Layout L = v4_layout(tp->type, K, N, 1);
    std::vector<uint8_t> pk(L.bytes);
    v4_pack(L, f.data(*tp), pk.data());
    hipStream_t st; G9_CK(hipStreamCreate(&st));
    DevBuf dw(L.bytes); G9_CK(hipMemcpy(dw.p, pk.data(), L.bytes, hipMemcpyHostToDevice));
    DevMat M{L, dw.as<uint8_t>()};
    std::mt19937 rng(5); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) NT * K);
    for (auto & v : x) v = nd(rng);
    DevBuf dx(x.size() * 4), dout((size_t) NT * N * 4);
    G9_CK(hipMemcpy(dx.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    Gemm g(st);
    if (getenv("G9_GB_HOST")) {   // host time per call only: 5 calls, first excluded, and a second shape (same process)
        std::vector<double> ms;
        for (int i = 0; i < 5; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            g.begin(); g.run(M, dx.as<float>(), K, dout.as<float>(), N, NT);
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        printf("  dev 0 host ms per call:");
        for (double v : ms) printf(" %.3f", v);
        printf("\n");
        // the same shape on a second device (another card's module cache): is the cost per device?
        G9_CK(hipSetDevice(1));
        hipStream_t st2; G9_CK(hipStreamCreateWithFlags(&st2, hipStreamNonBlocking));
        DevBuf dw2(L.bytes), dx2((size_t) NT * K * 4), do2((size_t) NT * N * 4);
        G9_CK(hipMemcpy(dw2.p, pk.data(), L.bytes, hipMemcpyHostToDevice));
        G9_CK(hipMemcpy(dx2.p, dx.p, dx2.n, hipMemcpyDeviceToDevice));
        DevMat M2{L, dw2.as<uint8_t>()};
        Gemm g2(st2);
        printf("  dev 1 host ms per call:");
        for (int i = 0; i < 5; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            g2.begin(); g2.run(M2, dx2.as<float>(), K, do2.as<float>(), N, NT);
            printf(" %.3f", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        printf("\n");
        return 0;
    }
    hipEvent_t e0, e1; G9_CK(hipEventCreate(&e0)); G9_CK(hipEventCreate(&e1));
    auto run = [&] { g.begin(); g.run(M, dx.as<float>(), K, dout.as<float>(), N, NT); };
    for (int i = 0; i < 3; ++i) run();
    G9_CK(hipStreamSynchronize(st));
    double best = 1e30;
    for (int trial = 0; trial < 5; ++trial) {
        G9_CK(hipEventRecord(e0, st));
        for (int i = 0; i < 5; ++i) run();
        G9_CK(hipEventRecord(e1, st)); G9_CK(hipEventSynchronize(e1));
        float ms; G9_CK(hipEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms / 5.0);
    }
    const double macs = (double) NT * K * N;
    printf("  %8.2f ms  %6.1f GMAC/s  %6.1f TFLOPS  dq %.2f mm %.2f ms\n", best, macs / best / 1e6, 2.0 * macs / best / 1e9, g.dq_ms, g.mm_ms);
    return 0;
}
