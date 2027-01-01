#pragma once

// Native CUDA quantization accelerator for llama-quant-advisor (Phase 2 & 2b).
//
// Features:
//   - Bit-accurate ports of ggml-quants.c superblock encoders for all 15 K/IQ formats:
//     Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL,
//     IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S
//     with full imatrix (`quant_weights`) and non-imatrix (`ref`) parity.
//   - Direct on-GPU decoding of F32, BF16, F16, and MXFP8 (FP8 E4M3FN + UE8M0 [1,32] scales)
//     eliminating Python FP32 dequantization and cutting PCIe H2D traffic up to 3.88x.
//   - Bounded-VRAM double-buffered streaming across all eligible CUDA GPUs in parallel
//     (sharded by SM count, respecting free VRAM margins alongside loaded inference models).
//   - Plain C ABI for direct use from C++ (swapper.cpp) and Python ctypes (build_from_safetensors.py).

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum qa_cuda_src_fmt {
    QA_CUDA_SRC_F32          = 0, // float[n_rows * n_per_row]
    QA_CUDA_SRC_BF16         = 1, // uint16_t BF16[n_rows * n_per_row]
    QA_CUDA_SRC_F16          = 2, // uint16_t IEEE FP16[n_rows * n_per_row]
    QA_CUDA_SRC_MXFP8        = 3, // uint8_t FP8 E4M3FN[n_rows * n_per_row] + uint8_t UE8M0 scales[n_rows * (n_per_row/32)]
    QA_CUDA_SRC_FP8_BLOCK128 = 4, // uint8_t FP8 E4M3FN[n_rows * n_per_row] + float32 scales[n_rows * ceil(n_per_row/128)]
    QA_CUDA_SRC_MXFP4        = 5, // uint8_t raw ggml block_mxfp4[n_rows * (n_per_row/32) * 17] (scales = NULL)
} qa_cuda_src_fmt;

// Returns the number of usable CUDA devices (0 on CPU-only builds or if QA_NO_CUDA_QUANT=1).
int qa_cuda_quant_available(void);

// Returns 1 if `ggml_type_id` is accelerated by the CUDA quantizer, 0 otherwise.
int qa_cuda_quant_supports_type(int ggml_type_id);

// Quantize a 2D or 3D (MoE) tensor on CUDA across all eligible GPUs.
//
// Parameters:
//   target_type       : ggml_type enum int (Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL)
//   src_fmt           : qa_cuda_src_fmt (F32, BF16, F16, MXFP8)
//   src_data          : host pointer to contiguous [n_rows, n_per_row] input weights
//   src_scales        : host pointer to contiguous [n_rows, n_per_row/32] UE8M0 scales (MXFP8 only; NULL otherwise)
//   dst_data          : host pointer to output buffer of size n_rows * ggml_row_size(target_type, n_per_row)
//   n_rows            : total number of rows (ne[1] * ne[2] * ne[3])
//   n_per_row         : row width ne[0] (must be multiple of QK_K=256 for K/IQ4_XS, 32 for Q8_0/IQ4_NL/MXFP8)
//   rows_per_expert   : rows per expert slice (ne[1]); for 2D tensors pass n_rows
//   imatrix           : optional host pointer to float[imatrix_n_experts * n_per_row] importance weights (NULL = non-imatrix)
//   imatrix_n_experts : number of expert rows in `imatrix` (1 for 2D, ne[2] for 3D MoE; 0 when imatrix == NULL)
//   max_vram_mb       : per-GPU scratch cap in MiB (<= 0 uses default 256 MiB or QA_CUDA_QUANT_MEM_MB env var)
//
// Returns 0 on success, non-zero if unsupported / insufficient free VRAM / CUDA error (caller should fall back to CPU).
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
    int             max_vram_mb);

// GPU-side imatrix sum-of-squares & activation-sum reduction for dense MUL_MAT activations
// already resident on CUDA device `dev_id` (copies back only 2*ne0 floats instead of ne0*n_rows!).
// Returns 0 on success, non-zero to fall back to CPU.
int qa_cuda_imatrix_reduce_dense(
    int           dev_id,
    const float * d_src1,
    int64_t       ne0,
    int64_t       n_rows,
    int64_t       row_stride_floats,
    float       * h_sum_sq_out,
    float       * h_sum_out);

// GPU-side imatrix reduction for routed MoE MUL_MAT_ID activations resident on CUDA device `dev_id`.
// `ids_on_device` = 1 if `ids_ptr` is on the same GPU `dev_id`, 0 if `ids_ptr` is a host pointer.
// Returns 0 on success, non-zero to fall back to CPU.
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
    int64_t       * h_counts_out);

typedef struct qa_cuda_token_score {
    double  kld;
    double  ref_nll;
    double  cand_nll;
    int32_t has_nll;
    int32_t top1_miss;
    int32_t top5_miss;
} qa_cuda_token_score;

// GPU-accelerated exact double-accumulated KLD / top1 / top5 / NLL scoring for a batch of tokens.
// `logits_ptrs[t]` points to `n_vocab` host FP32 candidate logits for token `t`.
// `ref_logp_ptrs[t]` points to `n_vocab` host IEEE FP16 reference log-probabilities for token `t`.
// Returns 0 on success, non-zero to fall back to CPU.
int qa_cuda_score_logits_batch(
    int                  n_tokens,
    int                  n_vocab,
    const float * const * logits_ptrs,
    const uint16_t * const * ref_logp_ptrs,
    const int32_t      * ref_top1,
    const int32_t      * target_tok,
    qa_cuda_token_score * out_scores);

#ifdef __cplusplus
}
#endif
