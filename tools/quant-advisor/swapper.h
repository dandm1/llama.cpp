#pragma once

// On-demand source GGUF reader, Tier-0 CPU imatrix-MSE scorer, and dual-mode in-memory tensor hot-swapper:
//   - Path A (in-place fake-quant): when loaded tensors are F32/F16/BF16, quantizes -> dequantizes back to
//     loaded type and writes into the existing buffer (zero context rebuild, zero core patches).
//   - Path B (standalone buffer swap): when loaded tensors are already quantized (e.g. ~290 GB GLM-5.2 base),
//     allocates a standalone ggml_backend_buffer_t on the same buft, swaps {type, nb[], data, buffer},
//     and restores cleanly afterward.
// Supports swapping an arbitrary batch of tensors simultaneously (for coupled blocks, Trust-Region steps,
// and whole-model recipe verification) with ZERO temporary candidate GGUF files on disk.

#include "ggml-backend.h"
#include "ggml.h"
#include "imatrix_blend.h"
#include "llama.h"
#include "schema.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct quant_advisor_source_tensor {
    std::string path;
    size_t      data_offset = 0;
    size_t      nbytes      = 0;
    ggml_type   type        = GGML_TYPE_F32;
    int64_t     ne[4]       = { 1, 1, 1, 1 };
};

// Indexes a single or split source GGUF (BF16/F16/F32/Q8_0) without loading weights into RAM.
struct quant_advisor_source_index {
    std::map<std::string, quant_advisor_source_tensor> tensors;

    bool open(const std::string & first_gguf_path, std::string & err);
    const quant_advisor_source_tensor * find(const std::string & name) const;

    // Tier-0 CPU heuristic: compute imatrix-weighted quantization MSE for tensor `name` at `target_type`
    // streaming row slices off disk (zero model forward passes, tiny RAM footprint).
    bool compute_imatrix_mse(const std::string & name,
                             ggml_type target_type,
                             const std::vector<float> & importance,
                             double & mse_out,
                             size_t & qbytes_out,
                             std::string & err,
                             int n_threads = 0) const;
};

// Saved state for one swapped ggml_tensor copy so it can be restored cleanly
struct quant_advisor_saved_tensor {
    ggml_tensor *           tensor     = nullptr;
    bool                    in_place   = false;
    std::string             src_name;
    // Path B saved metadata
    ggml_type               orig_type   = GGML_TYPE_F32;
    size_t                  orig_nb[4]  = { 0, 0, 0, 0 };
    void *                  orig_data   = nullptr;
    ggml_backend_buffer_t   orig_buffer = nullptr;
    ggml_backend_buffer_t   temp_buffer = nullptr;
};

struct quant_advisor_swap_guard {
    const quant_advisor_source_index *     source = nullptr;
    std::vector<quant_advisor_saved_tensor> saved;
    bool                                   types_changed = false; // true if Path B changed any tensor->type

    quant_advisor_swap_guard() = default;
    ~quant_advisor_swap_guard();

    quant_advisor_swap_guard(const quant_advisor_swap_guard &) = delete;
    quant_advisor_swap_guard & operator=(const quant_advisor_swap_guard &) = delete;

    // Swap a set of (tensor_name -> target_type) onto the loaded model simultaneously.
    // Returns true on success; call restore() (or let destructor run) to revert all tensors.
    bool apply(const llama_model * model,
               const quant_advisor_source_index & src,
               const quant_advisor_blended_imatrix * imat,
               const std::map<std::string, ggml_type> & overrides,
               std::string & err,
               int n_threads = 0);

    bool restore(std::string & err);
};
