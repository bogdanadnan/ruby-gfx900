// Standalone fixture: the row-split MoE (qwen4_rsplit_kern.inc) on two cards, one Qwen4-35B-A3B FFN a launch,
// random weights of the production layouts, the exchange through host memory (as G9_RS_P2P=0). After the
// fastRedLLM fixtures: fixed geometry, repeated launches, per-grid timing, the timeout counter read back.
//
//   g9-rsffn --grid 56 --iters 200 --c 1 [--ffn 1|0]
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <thread>
#include <chrono>
#include <vector>

#include <hip/hip_fp16.h>
#include "ggml.h"
#include "g9_dot.h"
#include "dgraph.h"
#include "repack.h"

// as dflash2.hip (the model TU's q8_1 block; the math of mv.hip's k_quantize_q8_1)
struct block_q8_1 { __half2 ds; int8_t qs[32]; };
constexpr int QK8_1 = 32;
static_assert(sizeof(block_q8_1) == 36, "q8_1");

static void ck(hipError_t e, const char * w) { if (e != hipSuccess) { fprintf(stderr, "%s: %s\n", w, hipGetErrorString(e)); exit(1); } }

namespace g9 {
struct Q4Step { int seq, seq2, seq3, gen, m9, kstep, past, row, pos, poff, conv, pcp, hcb; };
__device__ Q4Step g_q4_step;
template <int Q4Step::*N> struct QInt : DInt {
    __host__ __device__ QInt(int v_ = 0) : DInt(v_) {}
    __host__ __device__ QInt(const DInt & d) : DInt(d) {}
    __device__ __forceinline__ int get() const { return DInt::get(dint_base(g_q4_step.*N)); }
};
constexpr int TS_FS = 16;
// as qwen35.hip: block_sum<BS> / block_max<BS> (qwen4_dec.inc uses them)
template <int BS>
static __device__ __forceinline__ float block_sum(float v, float * sh) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    if (BS > 64) {
        const int w = threadIdx.x / 64, l = threadIdx.x % 64;
        __syncthreads();
        if (l == 0) sh[w] = v;
        __syncthreads();
        v = 0.0f;
        for (int i = 0; i < BS / 64; ++i) v += sh[i];
    }
    return v;
}
template <int BS>
static __device__ __forceinline__ float block_max(float v, float * sh) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 64));
    if (BS > 64) {
        const int w = threadIdx.x / 64, l = threadIdx.x % 64;
        __syncthreads();
        if (l == 0) sh[w] = v;
        __syncthreads();
        v = sh[0];
        for (int i = 1; i < BS / 64; ++i) v = fmaxf(v, sh[i]);
    }
    return v;
}
#include "qwen4_dec.inc"
#include "qwen4_rsplit_kern.inc"

// the fixture\x27s q8_1 (mv.hip\x27s k_quantize_q8_1)
__global__ void k_q8_1(const float * __restrict__ x, block_q8_1 * __restrict__ y, int64_t K, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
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
} // namespace g9

using namespace g9;

struct Rank {
    int dev = 0;
    hipStream_t st = nullptr;
    float * x = nullptr, * lg = nullptr, * wts = nullptr, * sg = nullptr, * out = nullptr, * Wr = nullptr, * ws = nullptr;
    block_q8_1 * y = nullptr, * hq = nullptr, * shq = nullptr;
    int * ids = nullptr, * mine = nullptr, * other = nullptr, * fm = nullptr, * fo = nullptr, * err = nullptr;
    unsigned * bar = nullptr;
    unsigned long long lim = 0;
    uint8_t * Wg = nullptr, * Wu = nullptr, * Wd = nullptr, * Sg = nullptr, * Su = nullptr, * Sd = nullptr;
    float * shx = nullptr; unsigned * shf = nullptr;
    uint32_t * fmb = nullptr;
    rs::FfmBuf B{};
    rs::FfnArgs A{};
    int seq = 0, seq2 = 0;
};

static void * dev_alloc(int dev, size_t bytes, int fill = -1) {
    void * p = nullptr;
    ck(hipSetDevice(dev), "setdev"); ck(hipMalloc(&p, bytes), "hipMalloc");
    if (fill >= 0) { ck(hipMemset(p, fill, bytes), "memset"); ck(hipDeviceSynchronize(), "sync"); }
    return p;
}

int main(int argc, char ** argv) {
    int grid = 56, iters = 200, C = 1, a = 0, b = 1, use_ffm = 1;
    const char * dump = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--grid") && i + 1 < argc) grid = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--c") && i + 1 < argc) C = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ffn") && i + 1 < argc) use_ffm = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dev") && i + 1 < argc) sscanf(argv[++i], "%d,%d", &a, &b);
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
    }
    const int64_t E = Q4_E, F = rs::FF, NEI = rs::NE;
    const V4Layout Lg = v4_layout(GGML_TYPE_Q4_K, E, F / 2, NEI), Ld = v4_layout(GGML_TYPE_Q5_K, F / 2, E, NEI);
    const V4Layout Lsg = v4_layout(GGML_TYPE_Q8_0, E, F, 1), Lsd = v4_layout(GGML_TYPE_Q8_0, F, E, 1);

    Rank R[2];
    const int devs[2] = {a, b};
    const int64_t RS_INTS = (int64_t) 1 << 18, RS_FLAGS = 2 * 64 * TS_FS;
    const unsigned hfl = hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped;
    int * rbuf[2] = {}, * rflg[2] = {};
    for (int q = 0; q < 2; ++q) {
        ck(hipHostMalloc((void **) &rbuf[q], RS_INTS * 4, hfl), "hostMalloc rbuf");
        ck(hipHostMalloc((void **) &rflg[q], RS_FLAGS * 4, hfl), "hostMalloc rflg");
        memset(rbuf[q], 0, RS_INTS * 4); memset(rflg[q], 0, RS_FLAGS * 4);
    }
    int * herr = nullptr;
    ck(hipHostMalloc((void **) &herr, 64, hfl), "hostMalloc err"); *herr = 0;

    // shapes of FfmBuf (as q4_moe_rs)
    const size_t N_ = rs::CM, ny = N_ * 64 * rs::YR, nh = N_ * rs::KX * 8 * rs::YR, ns = N_ * 8 * rs::YR, nd = N_ * rs::KX * Q4_E, nsd = N_ * Q4_E;
    for (int r = 0; r < 2; ++r) {
        Rank & K = R[r];
        K.dev = devs[r];
        ck(hipSetDevice(K.dev), "setdev");
        ck(hipStreamCreateWithFlags(&K.st, hipStreamNonBlocking), "stream");
        K.x = (float *) dev_alloc(K.dev, E * C * 4);
        K.y = (block_q8_1 *) dev_alloc(K.dev, (size_t) C * (E / 32) * sizeof(block_q8_1));
        K.lg = (float *) dev_alloc(K.dev, (size_t) C * NEI * 4);
        K.ids = (int *) dev_alloc(K.dev, rs::KX * C * 4);
        K.wts = (float *) dev_alloc(K.dev, rs::KX * C * 4);
        K.sg = (float *) dev_alloc(K.dev, C * 4);
        K.hq = (block_q8_1 *) dev_alloc(K.dev, (size_t) C * rs::KX * rs::FF / 32 * 36 + 256);
        K.shq = (block_q8_1 *) dev_alloc(K.dev, (size_t) C * rs::FF / 32 * 36 + 256);
        K.out = (float *) dev_alloc(K.dev, C * E * 4);
        K.bar = (unsigned *) dev_alloc(K.dev, 1024, 0);
        K.shx = (float *) dev_alloc(K.dev, 64 * 64 * 4 + 64 * 4, 0);
        K.shf = (unsigned *) (K.shx + 64 * 64);
        K.Wr = (float *) dev_alloc(K.dev, NEI * E * 4, 0x3c);
        K.ws = (float *) dev_alloc(K.dev, E * 4, 0x3c);
        K.Wg = (uint8_t *) dev_alloc(K.dev, Lg.bytes, 0x22);
        K.Wu = (uint8_t *) dev_alloc(K.dev, Lg.bytes, 0x22);
        K.Wd = (uint8_t *) dev_alloc(K.dev, Ld.bytes, 0x22);
        K.Sg = (uint8_t *) dev_alloc(K.dev, Lsg.bytes, 0x11);
        K.Su = (uint8_t *) dev_alloc(K.dev, Lsg.bytes, 0x11);
        K.Sd = (uint8_t *) dev_alloc(K.dev, Lsd.bytes, 0x11);
        K.fmb = (uint32_t *) dev_alloc(K.dev, (ny + nh + ns + nd + nsd) * 4, 0);
        K.B.yp = K.fmb; K.B.hp = K.B.yp + ny; K.B.sp = K.B.hp + nh; K.B.dn = (float *) (K.B.sp + ns); K.B.sd = K.B.dn + nd;
        ck(hipHostGetDevicePointer((void **) &K.mine, rbuf[r], 0), "devptr mine");
        ck(hipHostGetDevicePointer((void **) &K.other, rbuf[r ^ 1], 0), "devptr other");
        ck(hipHostGetDevicePointer((void **) &K.fm, rflg[r], 0), "devptr fm");
        ck(hipHostGetDevicePointer((void **) &K.fo, rflg[r ^ 1], 0), "devptr fo");
        ck(hipHostGetDevicePointer((void **) &K.err, herr, 0), "devptr err");
        int khz = 0;
        ck(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, K.dev), "khz");
        K.lim = (unsigned long long) (khz > 0 ? khz : 100000) * 1000ull * 30ull;
        // activations
        std::vector<float> hx((size_t) E * C);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = (float) ((int) (i * 37 % 101) - 50) / 64.0f;
        ck(hipMemcpyAsync(K.x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice, K.st), "x");
        k_q8_1<<<(unsigned) ((E * C + 255) / 256), 256, 0, K.st>>>(K.x, K.y, E, E * C);
        rs::FfnArgs & A = K.A;
        A.Wr = K.Wr; A.ws = K.ws;
        A.Wg = K.Wg; A.Wu = K.Wu; A.Wd = K.Wd; A.Sg = K.Sg; A.Su = K.Su; A.Sd = K.Sd;
        A.gm = Lg.mat_bytes; A.gr = Lg.rg_bytes; A.dm = Ld.mat_bytes; A.dr = Ld.rg_bytes; A.sgr = Lsg.rg_bytes; A.sdr = Lsd.rg_bytes;
        A.x = K.x; A.y = K.y; A.lg = K.lg; A.ids = K.ids; A.wts = K.wts; A.sg = K.sg; A.hq = K.hq; A.shq = K.shq; A.out = K.out;
        A.bar = K.bar; A.card = r; A.two = 1; A.dcol = 1; A.ord = 1;
        A.mine = K.mine; A.other = K.other; A.fm = K.fm; A.fo = K.fo; A.err = K.err; A.lim = K.lim;
        A.scale = 1.0f; A.ts = nullptr;
        A.shx = C == 1 ? K.shx : nullptr; A.shf = C == 1 ? K.shf : nullptr;
        A.oc0 = 0; A.oc1 = 0; A.Wb = nullptr;
        ck(hipStreamSynchronize(K.st), "sync init");
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto run = [&](int r) {
        Rank & K = R[r];
        ck(hipSetDevice(K.dev), "setdev");
        const int FM = C <= 1 ? 1 : (C == 2 ? 2 : 3);
        const int rounds = (int) ((Q4_E / 64 + grid / 2 - 1) / (grid / 2));   // k_ffm: row groups a pair takes
        for (int i = 0; i < iters; ++i) {
            const int g = K.seq + 1;
            if (use_ffm) {
                if (FM == 1) rs::k_ffm<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, 1><<<grid, rs::BT, 0, K.st>>>(K.A, K.B, C, QInt<&Q4Step::gen>(g), QInt<&Q4Step::seq2>(K.seq2));
                else if (FM == 2) rs::k_ffm<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, 2><<<grid, rs::BT, 0, K.st>>>(K.A, K.B, C, QInt<&Q4Step::gen>(g), QInt<&Q4Step::seq2>(K.seq2));
                else rs::k_ffm<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, 3><<<grid, rs::BT, 0, K.st>>>(K.A, K.B, C, QInt<&Q4Step::gen>(g), QInt<&Q4Step::seq2>(K.seq2));
                K.seq += 2; K.seq2 += rounds;
            } else {
                rs::k_ffn<GGML_TYPE_Q4_K, GGML_TYPE_Q5_K><<<grid, rs::BT, 0, K.st>>>(K.A, C, QInt<&Q4Step::gen>(g), QInt<&Q4Step::seq2>(K.seq2 + 1));
                K.seq += 3; K.seq2 += 2;
            }
        }
        ck(hipStreamSynchronize(K.st), "sync end");
    };
    std::thread t1([&] { run(1); });
    run(0);
    t1.join();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // results
    std::vector<float> ho((size_t) E * C);
    ck(hipSetDevice(R[0].dev), "setdev");
    ck(hipMemcpy(ho.data(), R[0].out, ho.size() * 4, hipMemcpyDeviceToHost), "out");
    double s2 = 0; int bad = 0;
    for (float v : ho) { if (!std::isfinite(v)) ++bad; else s2 += (double) v * v; }
    if (dump) { FILE * f = fopen(dump, "wb"); if (f) { fwrite(ho.data(), 4, ho.size(), f); fclose(f); } }
    printf("grid %d  c %d  %s  iters %d: %.1f us a launch (%.2f ms a launch-pair), out rms %.4g, non-finite %d, err %d\n",
           grid, C, use_ffm ? "k_ffm" : "k_ffn", iters, ms * 1000.0 / iters, ms / iters, sqrt(s2 / (double) ho.size()), bad, *herr);
    return 0;
}
