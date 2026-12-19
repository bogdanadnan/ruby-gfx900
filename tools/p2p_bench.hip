// p2p_bench: can two cards exchange TsComm-style (G9_RS_P2P, src/models/qwen3.8-27b/rs_p2p.inc) through each other's VRAM, and is it faster
// than pinned host memory? k_ts_sum's protocol (per-block flags, 2 slots, __threadfence_system, volatile poll with a 2 s timeout, 256 floats a
// block up to 8 blocks; 16 blocks from 256 KiB) with each rank's outbox in pinned host memory or in the READER's VRAM (uncached; the writer
// stores over P2P, the reader polls and reads its own memory): host, one way (1->0, 0->1), symmetric. Every word is checked.
//   build:  hipcc -O2 --offload-arch=gfx900 tools/p2p_bench.hip -o p2p_bench
//   run:    p2p_bench [ITERS=100] [REPS=15] [LARGE=0]   (LARGE=1: 256 KiB, 1 MiB, 4 MiB)
// persistent: ITERS exchanges in one launch a card (the barrier alone); launch-each: one launch an exchange, back to back (host wall time).
// Two MI25s (Skylake-W, PCIe 3, 16 GiB BAR each), wave 10: bench/verification/w10-p2p.txt
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>
#include <thread>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); exit(1); } } while (0)

constexpr int NB = 16, FS = 16;
constexpr size_t SLOT = 1 << 20;   // ints a slot (4 MiB)

__device__ __forceinline__ unsigned long long wc() { return __builtin_amdgcn_s_memrealtime(); }

struct Args {
    int * mine; const int * other; int * fm; const int * fo; int * err; int * bad; unsigned long long * t;
    int n; int rank; int iters; int seq0; unsigned long long limit;
};

// one exchange (seq) per iteration; iters iterations in one launch
__global__ void __launch_bounds__(256) k_x(Args a) {
    for (int it = 0; it < a.iters; ++it) {
        const int seq = a.seq0 + it, sl = seq & 1;
        int * mine = a.mine + sl * SLOT; const int * other = a.other + sl * SLOT;
        int * fm = a.fm + sl * NB * FS; const int * fo = a.fo + sl * NB * FS;
        const int gt = blockIdx.x * 256 + threadIdx.x, gn = gridDim.x * 256;
        for (int i = gt; i < a.n; i += gn) mine[i] = (seq << 18) ^ (i << 1) ^ a.rank;
        __threadfence_system();
        __syncthreads();
        __shared__ int stop;
        if (threadIdx.x == 0) {
            stop = 0;
            *(volatile int *) (fm + blockIdx.x * FS) = seq;
            __threadfence_system();
            const volatile int * f = fo + blockIdx.x * FS;
            const unsigned long long t0 = wc();
            while (*f - seq < 0) {
                __builtin_amdgcn_s_sleep(2);
                if (wc() - t0 > a.limit) { atomicMax(a.err, seq); stop = 1; break; }
            }
            if (blockIdx.x == 0 && it == 0) a.t[0] = wc();
        }
        __syncthreads();
        if (stop) return;
        __threadfence_system();
        int nbad = 0;
        for (int i = gt; i < a.n; i += gn) nbad += other[i] != ((seq << 18) ^ (i << 1) ^ (a.rank ^ 1));
        if (nbad) atomicAdd(a.bad, nbad);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) a.t[1] = wc();
}

struct Place { const char * name; bool p2p[2]; };   // p2p[r]: rank r's outbox lives in card r^1's VRAM

int main(int argc, char ** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 100, reps = argc > 2 ? atoi(argv[2]) : 15;
    int nd = 0; CK(hipGetDeviceCount(&nd));
    if (nd < 2) { printf("need 2 devices, have %d\n", nd); return 1; }
    for (int d = 0; d < 2; ++d) {
        hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, d));
        char bus[32]; CK(hipDeviceGetPCIBusId(bus, sizeof bus, d));
        printf("dev %d: %s %s %s mem %zu\n", d, p.name, p.gcnArchName, bus, (size_t) p.totalGlobalMem);
    }
    int can[2] = {};
    CK(hipDeviceCanAccessPeer(&can[0], 0, 1));
    CK(hipDeviceCanAccessPeer(&can[1], 1, 0));
    printf("hipDeviceCanAccessPeer(0,1)=%d  hipDeviceCanAccessPeer(1,0)=%d\n", can[0], can[1]);
    for (int r = 0; r < 2; ++r) {
        CK(hipSetDevice(r));
        hipError_t e = hipDeviceEnablePeerAccess(r ^ 1, 0);
        printf("hipDeviceEnablePeerAccess dev %d -> %d: %s\n", r, r ^ 1, hipGetErrorString(e));
        if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) can[r] = 0;
        (void) hipGetLastError();
    }
    int khz = 0; CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
    const double tick_us = 1000.0 / khz;
    printf("wall clock %d kHz\n", khz);

    // buffers: host outbox per rank (2 slots + flags), VRAM outbox per rank on the other card (uncached; fine-grained fallback)
    const unsigned hf = hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped;
    const size_t bytes = 2 * SLOT * 4 + 2 * NB * FS * 4;
    void * hbuf[2], * vbuf[2] = {};
    const char * vkind[2] = {"-", "-"};
    for (int r = 0; r < 2; ++r) {
        CK(hipHostMalloc(&hbuf[r], bytes, hf));
        memset(hbuf[r], 0, bytes);
        if (!can[r]) continue;
        CK(hipSetDevice(r ^ 1));
        vkind[r] = "uncached";
        if (hipExtMallocWithFlags(&vbuf[r], bytes, hipDeviceMallocUncached) != hipSuccess) {
            (void) hipGetLastError(); vkind[r] = "fine-grained";
            CK(hipExtMallocWithFlags(&vbuf[r], bytes, hipDeviceMallocFinegrained));
        }
        CK(hipMemset(vbuf[r], 0, bytes));
        CK(hipDeviceSynchronize());
    }
    printf("rank0 outbox in card1 VRAM: %s   rank1 outbox in card0 VRAM: %s\n", vkind[0], vkind[1]);
    int * err[2], * bad[2]; unsigned long long * tt[2];
    for (int r = 0; r < 2; ++r) {
        CK(hipSetDevice(r));
        CK(hipMalloc(&err[r], 4)); CK(hipMalloc(&bad[r], 4)); CK(hipMalloc(&tt[r], 16));
    }
    hipStream_t st[2];
    for (int r = 0; r < 2; ++r) { CK(hipSetDevice(r)); CK(hipStreamCreateWithFlags(&st[r], hipStreamNonBlocking)); }

    std::vector<Place> places = {{"host", {false, false}}, {"p2p 1->0", {false, true}}, {"p2p 0->1", {true, false}}, {"p2p sym", {true, true}}};
    std::vector<int> sizes = {64, 4096, 16384, 65536};   // bytes
    if (argc > 3 && atoi(argv[3])) sizes = {262144, 1048576, 4194304};
    int seq = 1;
    int total_bad = 0, total_err = 0;
    printf("\n%-10s %7s %3s | %-28s | %-28s | bad err\n", "placement", "bytes", "nb", "persistent us/exch med (min)", "launch-each us/exch med (min)");
    for (const Place & P : places) {
        if ((P.p2p[0] && !vbuf[0]) || (P.p2p[1] && !vbuf[1])) { printf("%-10s skipped (no peer access)\n", P.name); continue; }
        for (int by : sizes) {
            const int n = by / 4, nb = by > 65536 ? 16 : std::max(1, std::min(8, (n + 255) / 256));
            Args a[2];
            for (int r = 0; r < 2; ++r) {
                char * ob = (char *) (P.p2p[r] ? vbuf[r] : hbuf[r]);
                // device pointer to rank r's outbox: the same address on both cards (UVA; peer mapping / mapped host)
                a[r].mine = (int *) ob; a[r].fm = (int *) (ob + 2 * SLOT * 4);
            }
            for (int r = 0; r < 2; ++r) {
                a[r].other = a[r ^ 1].mine; a[r].fo = a[r ^ 1].fm;
                a[r].err = err[r]; a[r].bad = bad[r]; a[r].t = tt[r]; a[r].n = n; a[r].rank = r; a[r].limit = (unsigned long long) khz * 1000ull * 2;
            }
            std::vector<double> pers, lau;
            for (int rep = 0; rep < reps; ++rep) {
                for (int r = 0; r < 2; ++r) { CK(hipSetDevice(r)); CK(hipMemsetAsync(err[r], 0, 4, st[r])); CK(hipMemsetAsync(bad[r], 0, 4, st[r])); CK(hipStreamSynchronize(st[r])); }
                // persistent: iters exchanges in one launch per card; time on card 0 from its first barrier to its end
                for (int r = 0; r < 2; ++r) { a[r].iters = iters; a[r].seq0 = seq; CK(hipSetDevice(r)); k_x<<<nb, 256, 0, st[r]>>>(a[r]); CK(hipGetLastError()); }
                seq += iters;
                for (int r = 0; r < 2; ++r) { CK(hipSetDevice(r)); CK(hipStreamSynchronize(st[r])); }
                unsigned long long t[2]; int e = 0, b = 0;
                for (int r = 0; r < 2; ++r) {
                    int e1, b1; CK(hipMemcpy(&e1, err[r], 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(&b1, bad[r], 4, hipMemcpyDeviceToHost));
                    e |= e1; b += b1;
                }
                CK(hipSetDevice(0)); CK(hipMemcpy(t, tt[0], 16, hipMemcpyDeviceToHost));
                total_bad += b; total_err += e != 0;
                if (e) { printf("  TIMEOUT at seq %d\n", e); break; }
                pers.push_back((t[1] - t[0]) * tick_us / (iters - 1));
                // launch-each: iters launches of one exchange each per card, back to back; host wall time / iters
                for (int r = 0; r < 2; ++r) { a[r].iters = 1; }
                const auto h0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it)
                    for (int r = 0; r < 2; ++r) { a[r].seq0 = seq + it; CK(hipSetDevice(r)); k_x<<<nb, 256, 0, st[r]>>>(a[r]); }
                for (int r = 0; r < 2; ++r) { CK(hipSetDevice(r)); CK(hipStreamSynchronize(st[r])); }
                const auto h1 = std::chrono::steady_clock::now();
                seq += iters;
                e = 0; b = 0;
                for (int r = 0; r < 2; ++r) {
                    int e1, b1; CK(hipMemcpy(&e1, err[r], 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(&b1, bad[r], 4, hipMemcpyDeviceToHost));
                    e |= e1; b += b1;
                }
                total_bad += b; total_err += e != 0;
                if (e) { printf("  TIMEOUT (launch) at seq %d\n", e); break; }
                lau.push_back(std::chrono::duration<double, std::micro>(h1 - h0).count() / iters);
            }
            auto med = [](std::vector<double> v) { if (v.empty()) return -1.0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
            auto mn = [](const std::vector<double> & v) { return v.empty() ? -1.0 : *std::min_element(v.begin(), v.end()); };
            printf("%-10s %7d %3d | %10.2f (%7.2f)          | %10.2f (%7.2f)          | %d %d\n", P.name, by, nb, med(pers), mn(pers), med(lau), mn(lau),
                   total_bad, total_err);
        }
    }
    printf("\nTOTAL bad words %d, timeouts %d\n", total_bad, total_err);
    return total_bad || total_err;
}
