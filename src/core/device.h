// GPU helpers shared by host code: error checks, device buffers, streams.
#pragma once
#include <algorithm>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

inline void (*g9_ck_hook)(const char *, int, const char *) = nullptr;   // G9_KMARK: called before a G9_CK abort
#define G9_CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    if (g9_ck_hook) g9_ck_hook(__FILE__, __LINE__, #x); \
    fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorString(e_), __FILE__, __LINE__, #x); abort(); } } while (0)

// ROCm sends a host-device copy over 16 KB through the SDMA engine, which stalls a busy stream ~2 ms (the PLE rows of a
// step with 3+ columns): copies up to 64 KB run as shader blits instead. Set before the first HIP call (ROCclr reads it
// when the runtime starts), in every program that includes this header; a value the user set wins.
inline const bool g9_blit_copy_default = (setenv("GPU_FORCE_BLIT_COPY_SIZE", "64", 0), true);
// The runtime's host memory (queues, signals, hipHostMalloc) as driver memory, not as pages of this process: when Linux moves
// or swaps such a page (another program reads large files), the driver stops all GPU queues of the process until it is
// mapped again, 10 ms to seconds each (/sys/class/kfd/kfd/proc/*/stats_*/evicted_ms). Read when the runtime starts.
// That memory comes from one pool for all cards and programs (Linux: half of the RAM). Bytes left in it, or -1 if unknown:
inline long long g9_pinned_room() {
    long long tot = -1, used = 0;
    for (int i = 0; i < 64; ++i)
        for (int k = 0; k < 2; ++k) {
            const std::string p = "/sys/class/drm/card" + std::to_string(i) + "/device/mem_info_gtt_" + (k ? "used" : "total");
            if (FILE * f = fopen(p.c_str(), "r")) { long long v = 0; if (fscanf(f, "%lld", &v) == 1) { if (k) used += v; else tot = std::max(tot, v); } fclose(f); }
        }
    return tot < 0 ? -1 : std::max(0ll, tot - used);
}
constexpr long long G9_PINNED_SPARE = 1536ll << 20;   // left in the pool for the runtime and the small buffers
inline const bool g9_userptr_default = [] {   // a pool that is full already (another program's): the old way, so that we start at all
    const long long r = g9_pinned_room();
    if (r < 0 || r >= G9_PINNED_SPARE) setenv("HSA_USERPTR_FOR_PAGED_MEM", "0", 0);
    return true;
}();

namespace g9 {

[[noreturn]] void out_of_vram(size_t bytes);   // a readable message (sizes, what to try) and exit(2)

// one device allocation; move-only
struct DevBuf {
    void * p = nullptr;
    size_t n = 0;
    DevBuf() = default;
    explicit DevBuf(size_t bytes) { alloc(bytes); }
    ~DevBuf() { release(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    DevBuf(DevBuf && o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    DevBuf & operator=(DevBuf && o) noexcept { release(); p = o.p; n = o.n; o.p = nullptr; o.n = 0; return *this; }
    void alloc(size_t bytes) {
        release();
        if (bytes) { hipError_t e = hipMalloc(&p, bytes); if (e == hipErrorOutOfMemory) out_of_vram(bytes); G9_CK(e); }
        n = bytes;
    }
    void release() { if (p) (void) hipFree(p); p = nullptr; n = 0; }
    template <class T> T * as() const { return (T *) p; }
};

size_t device_free_bytes();
size_t device_total_bytes();

} // namespace g9
