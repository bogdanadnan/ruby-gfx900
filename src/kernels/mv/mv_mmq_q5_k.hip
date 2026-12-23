// MoE prefill MMQ: Q5_K, and its G9_R11_MMQ kernels
#include "mv_mmq.inc"

namespace g9 {
G9_INST_MMQK(GGML_TYPE_Q5_K, false)
G9_INST_MMQK(GGML_TYPE_Q5_K, true)
} // namespace g9
