// CPU-only fallback stub when llama.cpp is built without GGML_CUDA.

#include "cuda_quantize.h"

extern "C" {

int qa_cuda_quant_available(void) {
    return 0;
}

int qa_cuda_quant_supports_type(int ggml_type_id) {
    (void) ggml_type_id;
    return 0;
}

int qa_cuda_quantize_rows(
    int             target_type,
    int             src_fmt,
    const void    * src_data,
    const uint8_t * src_scales,
    void          * dst_data,
    int64_t         n_rows,
    int64_t         n_per_row,
    int64_t         rows_per_expert,
    const float   * imatrix,
    int64_t         imatrix_n_experts,
    int             max_vram_mb) {
    (void) target_type;
    (void) src_fmt;
    (void) src_data;
    (void) src_scales;
    (void) dst_data;
    (void) n_rows;
    (void) n_per_row;
    (void) rows_per_expert;
    (void) imatrix;
    (void) imatrix_n_experts;
    (void) max_vram_mb;
    return -1;
}

} // extern "C"
