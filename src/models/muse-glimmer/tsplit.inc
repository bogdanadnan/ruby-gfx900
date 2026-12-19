// Two-card tensor split for Glimmer (G9_TSPLIT=a,b), included by glimmer.hip (inside namespace g9).
//
// The same scheme as qwen3.8-27b/tsplit.inc (Qwen35's), cut down to what a dense attention model needs: two Glimmer
// objects ("ranks"), each a half-width copy (glimmer_ts_config / glimmer_ts_slice, tsplit_cut.h). The residual stream,
// the norms and so every layer's input are mirrored; only the attention output projection and the FFN down projection
// give partial rows, which ts_sum adds after each (two all-reduces a layer). Rank 0 is the object the tools hold; it runs
// each public call on the caller's thread while a worker thread runs the same call on rank 1. Only rank 0 has the lm head.
//
// The all-reduce goes through pinned host memory (no peer copies: they fault on a box with a 16 GB BAR on one card). One
// kernel a rank: its blocks copy their share of x out, raise a flag each, spin for the peer's flag of the same block,
// add. Both ranks add the same two fp32 numbers, so their results are bit-identical and the mirrored residual cannot drift.

constexpr int GTS_NB = 64;                        // blocks of the all-reduce kernel at most (each with its own flag)
constexpr int GTS_FS = 16;                        // ints between flags (a cache line)
constexpr size_t GTS_FLOATS = (size_t) 1 << 20;   // floats a launch (4 MiB); longer sums take several

__global__ void __launch_bounds__(256) k_gl_ts_sum(float * __restrict__ x, float * __restrict__ mine, const float * __restrict__ other,
        int n, int * f_mine, const int * f_other, int seq, int * err, unsigned long long limit) {
    const int sl = seq & 1;
    mine += sl * GTS_FLOATS; other += sl * GTS_FLOATS; f_mine += sl * (GTS_NB * GTS_FS); f_other += sl * (GTS_NB * GTS_FS);
    const int gt = blockIdx.x * 256 + threadIdx.x, gn = gridDim.x * 256, n4 = n / 4;
    for (int i = gt; i < n4; i += gn) ((float4 *) mine)[i] = ((const float4 *) x)[i];
    if (gt < n - 4 * n4) mine[4 * n4 + gt] = x[4 * n4 + gt];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile int *) (f_mine + blockIdx.x * GTS_FS) = seq;
        __threadfence_system();
        const volatile int * fo = f_other + blockIdx.x * GTS_FS;
        const unsigned long long t0 = wall_clock64();
        while (*fo - seq < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (wall_clock64() - t0 > limit) { *(volatile int *) err = seq; break; }   // never hang the card
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = gt; i < n4; i += gn) {
        const float4 a = ((const float4 *) x)[i], b = ((const float4 *) other)[i];
        ((float4 *) x)[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
    if (gt < n - 4 * n4) x[4 * n4 + gt] += other[4 * n4 + gt];
}

// the pinned buffers: per rank 2 slots (a rank is at most one sum ahead of its peer: the next sum waits for the peer's
// flags of this one) and their flags. Slot = seq & 1.
struct GlTsComm {
    int dev[2] = {0, 1};
    float * buf[2] = {};      // host: 2 slots of GTS_FLOATS a rank
    int * flags = nullptr;    // [rank][slot][GTS_NB] x GTS_FS
    int * err = nullptr;
    float * dbuf[2][2] = {};  // device pointers: [card of rank r][buffer of rank q]
    int * dfl[2][2] = {};     // [card of rank r][flags of rank q]
    int * derr[2] = {};
    unsigned long long limit[2] = {};
    uint32_t seq[2] = {0, 0};
    static constexpr size_t FLAG_INTS = (size_t) 2 * 2 * GTS_NB * GTS_FS;

    GlTsComm(int a, int b) {
        dev[0] = a; dev[1] = b;
        const unsigned fl = hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped;
        for (int r = 0; r < 2; ++r) G9_CK(hipHostMalloc((void **) &buf[r], 2 * GTS_FLOATS * 4, fl));
        G9_CK(hipHostMalloc((void **) &flags, FLAG_INTS * 4, fl));
        G9_CK(hipHostMalloc((void **) &err, 64, fl));
        memset(flags, 0, FLAG_INTS * 4);
        *err = 0;
        int prev = 0;
        G9_CK(hipGetDevice(&prev));
        for (int r = 0; r < 2; ++r) {
            G9_CK(hipSetDevice(dev[r]));
            int * df = nullptr;
            for (int q = 0; q < 2; ++q) G9_CK(hipHostGetDevicePointer((void **) &dbuf[r][q], buf[q], 0));
            G9_CK(hipHostGetDevicePointer((void **) &df, flags, 0));
            for (int q = 0; q < 2; ++q) dfl[r][q] = df + (size_t) q * 2 * GTS_NB * GTS_FS;
            G9_CK(hipHostGetDevicePointer((void **) &derr[r], err, 0));
            int khz = 0;
            G9_CK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev[r]));
            limit[r] = (unsigned long long) (khz > 0 ? khz : 100000) * 1000ull * 30ull;   // 30 s
        }
        G9_CK(hipSetDevice(prev));
    }
    ~GlTsComm() {
        for (int r = 0; r < 2; ++r) if (buf[r]) (void) hipHostFree(buf[r]);
        if (flags) (void) hipHostFree(flags);
        if (err) (void) hipHostFree(err);
    }
    // rank r's partial x[0, n) plus the other rank's, in place, on stream s of rank r's card
    void sum(int r, float * x, size_t n, hipStream_t s) {
        for (size_t o = 0; o < n; o += GTS_FLOATS) {
            const int m = (int) std::min(GTS_FLOATS, n - o);
            const uint32_t q = ++seq[r];
            const int nb = std::max(1, std::min(GTS_NB, (m + 255) / 256));
            k_gl_ts_sum<<<nb, 256, 0, s>>>(x + o, dbuf[r][r], dbuf[r][r ^ 1], m, dfl[r][r], dfl[r][r ^ 1], (int) q, derr[r], limit[r]);
        }
    }
    void check() const {
        if (*(volatile int *) err) {
            fprintf(stderr, "g9: glimmer tensor split: an all-reduce waited 30 s for the other card (sum %d): the two ranks diverged\n", *err);
            abort();
        }
    }
};

// rank 1's host thread: one job at a time
class GlTsWorker {
public:
    explicit GlTsWorker(int dev) : th_([this, dev] { loop(dev); }) {}
    ~GlTsWorker() {
        { std::lock_guard<std::mutex> l(m_); quit_ = true; posted_.fetch_add(1); }
        cv_.notify_one();
        th_.join();
    }
    void post(std::function<void()> f) {
        { std::lock_guard<std::mutex> l(m_); job_ = std::move(f); posted_.fetch_add(1); }
        cv_.notify_one();
    }
    // waits for the posted job; returns what it threw (null: nothing)
    std::exception_ptr wait() {
        while (done_.load(std::memory_order_acquire) != posted_.load()) std::this_thread::yield();
        std::exception_ptr e = ex_;
        ex_ = nullptr;
        return e;
    }
private:
    void loop(int dev) {
        G9_CK(hipSetDevice(dev));
        uint64_t seen = 0;
        for (;;) {
            const auto t0 = std::chrono::steady_clock::now();   // spin a little (decode posts every few ms), then sleep
            while (posted_.load() == seen && std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(2))
                std::this_thread::yield();
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return posted_.load() != seen; });
                seen = posted_.load();
                if (quit_) return;
                f = std::move(job_);
            }
            try { f(); } catch (...) { ex_ = std::current_exception(); }
            done_.store(seen, std::memory_order_release);
        }
    }
    std::mutex m_;
    std::condition_variable cv_;
    std::function<void()> job_;
    std::atomic<uint64_t> posted_{0}, done_{0};
    std::exception_ptr ex_;
    bool quit_ = false;
    std::thread th_;   // last: starts after the members above exist
};

// what rank 0 owns. Destroyed in reverse: the worker (joined) first, then rank 1, then the comm
struct GlTsGroup {
    GlTsComm comm;
    std::unique_ptr<Glimmer> peer;
    std::unique_ptr<GlTsWorker> worker;
    bool inside = false;   // a fanned-out call is running: its inner calls (prefill -> pass ..) stay local
    GlTsGroup(int a, int b) : comm(a, b) {}
};
