// A checker for decode graphs (src/core/dgraph.h): a graph replays its kernels with the arguments of the pass it was captured in, so an
// argument that changes from pass to pass is a silent error. With G9_GRAPH_CHECK=1 nothing is captured: every pass runs its launches,
// and this library (LD_PRELOAD) compares each one's kernel, grid, block, shared bytes and argument bytes with the first pass of its key.
//   build:  clang++ -O2 -std=gnu++17 -shared -fPIC -I/opt/rocm/include -D__HIP_PLATFORM_AMD__=1 tools/dgraph_check.cpp -o dgraph_check.so -ldl
//   sizes:  tools/dgraph_args.py BINARY > args.txt      (kernel name, then the size of every argument)
//   run:    G9_GRAPH_CHECK=1 G9_GRAPH_ARGS=args.txt LD_PRELOAD=./dgraph_check.so g9-gen ...
#include <hip/hip_runtime_api.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
struct Launch { const void * fn; dim3 g, b; size_t shm; std::string args; };
struct Key { std::vector<Launch> l; long passes = 0; };
std::mutex mu;
std::unordered_map<const void *, std::string> & names() { static auto * m = new std::unordered_map<const void *, std::string>; return *m; }   // filled by static constructors
std::unordered_map<std::string, std::vector<int>> sizes;
std::map<uint64_t, Key> keys;
std::set<std::string> said;
long n_cmp = 0, n_bad = 0, n_other = 0;
thread_local Key * cur = nullptr;
thread_local size_t at = 0;
thread_local bool first = false;

void say(const std::string & what) { if (said.insert(what).second) fprintf(stderr, "graph check: %s\n", what.c_str()); }
void load() {
    static bool done = false;
    if (done) return;
    done = true;
    std::ifstream f(getenv("G9_GRAPH_ARGS") ? getenv("G9_GRAPH_ARGS") : "args.txt");
    std::string ln;
    while (std::getline(f, ln)) { std::stringstream s(ln); std::string n; s >> n; int v; auto & z = sizes[n]; while (s >> v) z.push_back(v); }
    if (sizes.empty()) { fprintf(stderr, "graph check: no argument sizes (G9_GRAPH_ARGS)\n"); exit(2); }
}
struct End { ~End() {
    size_t nl = 0; long rep = 0;
    for (auto & k : keys) { nl += k.second.l.size(); rep += k.second.passes > 1; }
    fprintf(stderr, "graph check: %zu keys (%ld seen again), %zu launches in them, %ld compared, %ld differ, %ld copies or events inside a graph\n", keys.size(), rep, nl, n_cmp, n_bad, n_other);
} } at_end;
template <class F> F next(const char * n) { return (F) dlsym(RTLD_NEXT, n); }
void other(const char * n) { if (cur) { std::lock_guard<std::mutex> g(mu); ++n_other; say(std::string(n) + " inside a graph"); } }
} // namespace

extern "C" {
void g9_dgraph_mark(uint64_t key, void *, int end) {
    std::lock_guard<std::mutex> g(mu);
    load();
    if (!end) { cur = &keys[key]; first = cur->passes == 0; at = 0; return; }
    if (!first && at != cur->l.size()) { ++n_bad; say("a pass of " + std::to_string(at) + " launches, the first had " + std::to_string(cur->l.size())); }
    ++cur->passes; cur = nullptr;
}
void __hipRegisterFunction(void ** m, const void * host, char * dev, const char * name, unsigned tl, void * tid, void * bid, dim3 * bd, dim3 * gd, int * ws) {
    { std::lock_guard<std::mutex> g(mu); names()[host] = name; }
    next<decltype(&__hipRegisterFunction)>("__hipRegisterFunction")(m, host, dev, name, tl, tid, bid, bd, gd, ws);
}
hipError_t hipLaunchKernel(const void * fn, dim3 gd, dim3 bd, void ** args, size_t shm, hipStream_t s) {
    if (cur) {
        std::lock_guard<std::mutex> g(mu);
        const std::string & n = names()[fn];
        auto z = sizes.find(n);
        if (z == sizes.end()) { ++n_bad; say("no argument sizes for " + n); }
        else {
            Launch l{fn, gd, bd, shm, {}};
            for (size_t i = 0; i < z->second.size(); ++i) l.args.append((const char *) args[i], z->second[i]);
            if (first) cur->l.push_back(std::move(l));
            else if (at >= cur->l.size()) { ++n_bad; say("one launch more: " + n); }
            else {
                const Launch & a = cur->l[at]; ++n_cmp;
                if (a.fn != fn) { ++n_bad; say("launch " + std::to_string(at) + ": " + n + ", the first pass had " + names()[a.fn]); }
                else if (a.g.x != gd.x || a.g.y != gd.y || a.g.z != gd.z || a.b.x != bd.x || a.b.y != bd.y || a.b.z != bd.z || a.shm != shm) { ++n_bad; say("grid of " + n); }
                else if (a.args != l.args) {
                    ++n_bad;
                    size_t o = 0;
                    for (size_t i = 0; i < z->second.size(); o += z->second[i++])
                        if (a.args.compare(o, z->second[i], l.args, o, z->second[i])) {
                            size_t k = 0; while (a.args[o + k] == l.args[o + k]) ++k;
                            say("argument " + std::to_string(i) + " of " + n + " (" + std::to_string(z->second[i]) + " bytes, from byte " + std::to_string(k) + ")");
                        }
                }
            }
        }
        ++at;
    }
    static auto f = next<decltype(&hipLaunchKernel)>("hipLaunchKernel");
    return f(fn, gd, bd, args, shm, s);
}
hipError_t hipMemcpyAsync(void * d, const void * s, size_t n, hipMemcpyKind k, hipStream_t st) {
    other("hipMemcpyAsync");
    static auto f = next<decltype(&hipMemcpyAsync)>("hipMemcpyAsync");
    return f(d, s, n, k, st);
}
hipError_t hipMemsetAsync(void * d, int v, size_t n, hipStream_t st) {
    other("hipMemsetAsync");
    static auto f = next<decltype(&hipMemsetAsync)>("hipMemsetAsync");
    return f(d, v, n, st);
}
hipError_t hipEventRecord(hipEvent_t e, hipStream_t st) {
    other("hipEventRecord");
    static auto f = next<hipError_t (*)(hipEvent_t, hipStream_t)>("hipEventRecord");
    return f(e, st);
}
}
