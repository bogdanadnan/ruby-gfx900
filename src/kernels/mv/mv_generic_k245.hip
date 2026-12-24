// Generic v4 matvecs: Q2_K, Q4_K, Q5_K (mv_common.cuh)
#include "mv_generic.inc"

namespace g9 {
G9_INST_GEN_ALL(GGML_TYPE_Q2_K)
G9_INST_GEN_ALL(GGML_TYPE_Q4_K)
G9_INST_GEN_ALL(GGML_TYPE_Q5_K)
} // namespace g9
