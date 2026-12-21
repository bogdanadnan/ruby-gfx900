#include "ggml-backend.h"
#include <hip/hip_runtime_api.h>
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace g9 {

// VRAM the GPU encoder needs on top of the projector file: its compute buffer at the largest image (Qwen3-VL:
// 4,194,304 pixels; on gfx906 the card's use grew by 925 MiB over the loaded server), and room for the engine's own
// later allocations (fit counts them, but they are not all made at load)
static constexpr size_t VISION_GPU_WORK = (size_t) 1024 << 20;
static constexpr size_t VISION_GPU_KEEP = (size_t) 1024 << 20;

// The encoder's device. Unset or 0: the CPU (the default: its replies match the CPU-encoded ones of 1.1.x; the GPU
// encoder's differ in wording on the release gate's images, not yet checked numerically). 1: a Ruby HIP device.
// auto: a HIP device when one has the free VRAM (the model is loaded by now) for the projector and its buffers, else the CPU.
// The card is the one with the most VRAM free (a model on the GPUs leaves the idle cards, or a side with room, to the
// encoder); G9_VISION_DEV=n picks card n. (Under G9_SPLIT the engine's cards hold little free, so an idle card is used.)
static const char * configure_vision_backend(mtmd_context_params & params, const std::string & mmproj) {
    const char * flag = std::getenv("G9_VISION_GPU");
    const bool autosel = flag && std::strcmp(flag, "auto") == 0, forced = flag && std::strcmp(flag, "1") == 0;
    params.use_gpu = false;
    if (!forced && !autosel) return "CPU";

    int cur = 0, nd = 0;
    if (hipGetDevice(&cur) != hipSuccess || hipGetDeviceCount(&nd) != hipSuccess || nd < 1) {
        if (autosel) return "CPU";
        throw std::runtime_error("Vision: cannot query the Ruby HIP devices; G9_VISION_GPU=1 needs HIP");
    }
    struct stat st {};
    const size_t file = stat(mmproj.c_str(), &st) == 0 ? (size_t) st.st_size : 0;
    const size_t need = file + VISION_GPU_WORK + VISION_GPU_KEEP;
    const char * de = std::getenv("G9_VISION_DEV");
    const int want = de && *de ? std::atoi(de) : -1;   // -1: any card
    int pick = -1;
    size_t pick_free = 0;
    for (int d = 0; d < nd; ++d) {
        if (want >= 0 && d != want) continue;
        if (hipSetDevice(d) != hipSuccess) continue;
        size_t free = 0, total = 0;
        if (hipMemGetInfo(&free, &total) != hipSuccess) continue;
        if (want == d) { pick = d; pick_free = free; break; }   // the card asked for, room or not
        if (free >= need && free > pick_free) { pick = d; pick_free = free; }
    }
    (void) hipSetDevice(cur);
    if (pick < 0) {
        if (autosel) {
            fprintf(stderr, "Vision: image encoder on the CPU: no card has the %.1f GB of VRAM free it needs "
                            "(a smaller --ctx leaves room; G9_VISION_GPU=0 picks the CPU without this note)\n", need / 1e9);
            return "CPU";
        }
        throw std::runtime_error("Vision: no Ruby HIP device has " + std::to_string(need >> 20) + " MB of VRAM free for the encoder");
    }
    const std::string name = "ROCm" + std::to_string(pick);
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
    if (!dev) {
        if (autosel) return "CPU";   // a build without -DGGML_HIP=ON
        throw std::runtime_error("Vision: " + name + " unavailable for G9_VISION_GPU=1; configure with -DGGML_HIP=ON");
    }
    params.use_gpu = true;
    params.device = dev;
    fprintf(stderr, "Vision: image encoder on %s (%.1f GB of VRAM free, needs %.1f GB)\n", name.c_str(), pick_free / 1e9, need / 1e9);
    return ggml_backend_dev_name(dev);
}

} // namespace g9
