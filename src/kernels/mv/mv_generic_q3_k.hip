// Generic v4 matvecs: Q3_K, dense (the MoE launches: mv_generic_q3_k_moe.hip)
#include "mv_generic.inc"

namespace g9 {
G9_INST_GEN(GGML_TYPE_Q3_K, 1)
G9_INST_GEN(GGML_TYPE_Q3_K, 2)
G9_INST_GEN(GGML_TYPE_Q3_K, 3)
G9_INST_GEN(GGML_TYPE_Q3_K, 4)
G9_INST_GEN(GGML_TYPE_Q3_K, 8)
} // namespace g9
