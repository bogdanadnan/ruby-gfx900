// g9-attnbench: Gemm::attn (the shared prefill attention) at NemoChonk's attention shape: nt tokens of 8 query heads on
// one 256-dim kv head, against a f16 cache of nkmax rows.
#include "gemm.h"
#include "device.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "repack.h"
#include "ggml.h"
#include "mv.h"

using namespace g9;

int main(int argc, char ** argv) {
    const int nt = argc > 1 ? atoi(argv[1]) : 256;
    const int nhead = argc > 2 ? atoi(argv[2]) : 8;
    const int hd = 256, nkv = 1;
    const int pbase = argc > 3 ? atoi(argv[3]) : 0;
    const int nkmax = pbase + nt;
    hipStream_t st; G9_CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    G9_CK(hipSetDevice(0));
    DevBuf dq((size_t) nt * nhead * hd * 4), dao((size_t) nt * nhead * hd * 4);
    DevBuf dk((size_t) nkmax * nkv * hd * 2), dv((size_t) nkmax * nkv * hd * 2);
    std::vector<float> hq((size_t) nt * nhead * hd);
    std::mt19937 rng(1); std::normal_distribution<float> nd(0.f, 1.f);
    for (auto & v : hq) v = nd(rng);
    G9_CK(hipMemcpy(dq.p, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
    {   // real-shaped data (the zeros of the first version made every score 0)
        std::vector<uint16_t> hk((size_t) nkmax * nkv * hd), hv((size_t) nkmax * nkv * hd);
        for (auto & v : hk) v = ggml_fp32_to_fp16(nd(rng));
        for (auto & v : hv) v = ggml_fp32_to_fp16(nd(rng));
        G9_CK(hipMemcpy(dk.p, hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
        G9_CK(hipMemcpy(dv.p, hv.data(), hv.size() * 2, hipMemcpyHostToDevice));
    }
    Gemm g(st);
    hipEvent_t e0, e1; G9_CK(hipEventCreate(&e0)); G9_CK(hipEventCreate(&e1));
    // mimic the prefill: a dense GEMM cycle (begin + run) before each attention call, so the dequant prefetch stream is
    // busy at the same time and the rocBLAS handle sees mixed shapes
    static const bool inter = getenv("G9_AB_INTER") != nullptr;
    V4Layout Lw = v4_layout(GGML_TYPE_Q8_0, 3072, 1536, 1);
    DevBuf dw(Lw.bytes), dx((size_t) nt * 3072 * 4), dout((size_t) nt * 1536 * 4);
    std::vector<uint8_t> hw(Lw.bytes, 0);
    G9_CK(hipMemcpy(dw.p, hw.data(), Lw.bytes, hipMemcpyHostToDevice));
    DevMat W{Lw, dw.as<uint8_t>()};
    G9_CK(hipMemset(dx.p, 0, dx.n));
    auto run = [&] {
        if (inter) { g.begin(); g.run(W, dx.as<float>(), 3072, dout.as<float>(), 1536, nt); }
        g.attn(dq.as<float>(), dk.p, dv.p, nullptr, dao.as<float>(), nt, pbase, nhead, nkv, hd, 0.0625f);
    };
    for (int i = 0; i < 3; ++i) run();
    G9_CK(hipStreamSynchronize(st));
    double best = 1e30;
    for (int trial = 0; trial < 5; ++trial) {
        G9_CK(hipEventRecord(e0, st));
        for (int i = 0; i < 10; ++i) run();
        G9_CK(hipEventRecord(e1, st)); G9_CK(hipEventSynchronize(e1));
        float ms; G9_CK(hipEventElapsedTime(&ms, e0, e1)); best = std::min(best, ms * 1e3 / 10.0);
    }
    const double macs = 2.0 * (double) nkmax * nhead * nt * hd;
    printf("attn nt %d heads %d pbase %d: %8.1f us  %6.1f GMAC/s  %6.1f TFLOPS\n", nt, nhead, pbase, best, macs / best / 1e3, 2.0 * macs / best / 1e6);
    return 0;
}
