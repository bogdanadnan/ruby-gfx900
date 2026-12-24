// MoE prefill MMQ: Q4_K, and its G9_R11_MMQ kernels
#include "mv_mmq.inc"

namespace g9 {
G9_INST_MMQK(GGML_TYPE_Q4_K, false)
G9_INST_MMQK(GGML_TYPE_Q4_K, true)
} // namespace g9
