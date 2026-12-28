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

int qa_cuda_imatrix_reduce_dense(
    int           dev_id,
    const float * d_src1,
    int64_t       ne0,
    int64_t       n_rows,
    int64_t       row_stride_floats,
    float       * h_sum_sq_out,
    float       * h_sum_out) {
    (void) dev_id;
    (void) d_src1;
    (void) ne0;
    (void) n_rows;
    (void) row_stride_floats;
    (void) h_sum_sq_out;
    (void) h_sum_out;
    return -1;
}

int qa_cuda_imatrix_reduce_moe(
    int             dev_id,
    const float   * d_src1,
    int64_t         ne0,
    int64_t         ne1,
    int64_t         n_tokens,
    int64_t         nb1_floats,
    int64_t         nb2_floats,
    const int32_t * ids_ptr,
    int             ids_on_device,
    int64_t         n_ids,
    int64_t         ids_nb1_i32,
    int64_t         n_experts,
    float         * h_sum_sq_out,
    float         * h_sum_out,
    int64_t       * h_counts_out) {
    (void) dev_id;
    (void) d_src1;
    (void) ne0;
    (void) ne1;
    (void) n_tokens;
    (void) nb1_floats;
    (void) nb2_floats;
    (void) ids_ptr;
    (void) ids_on_device;
    (void) n_ids;
    (void) ids_nb1_i32;
    (void) n_experts;
    (void) h_sum_sq_out;
    (void) h_sum_out;
    (void) h_counts_out;
    return -1;
}

int qa_cuda_score_logits_batch(
    int                  n_tokens,
    int                  n_vocab,
    const float * const * logits_ptrs,
    const uint16_t * const * ref_logp_ptrs,
    const int32_t      * ref_top1,
    const int32_t      * target_tok,
    qa_cuda_token_score * out_scores) {
    (void) n_tokens;
    (void) n_vocab;
    (void) logits_ptrs;
    (void) ref_logp_ptrs;
    (void) ref_top1;
    (void) target_tok;
    (void) out_scores;
    return -1;
}

} // extern "C"
