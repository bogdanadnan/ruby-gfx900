// Generic v4 matvecs: Q6_K, dense (the MoE launches: mv_generic_q6_k_moe.hip)
#include "mv_generic.inc"

namespace g9 {
G9_INST_GEN(GGML_TYPE_Q6_K, 1)
G9_INST_GEN(GGML_TYPE_Q6_K, 2)
G9_INST_GEN(GGML_TYPE_Q6_K, 3)
G9_INST_GEN(GGML_TYPE_Q6_K, 4)
G9_INST_GEN(GGML_TYPE_Q6_K, 8)
} // namespace g9
