#pragma once

// On-demand source tensor reader (supports BOTH GGUF files and Hugging Face safetensors directories!),
// Tier-0 CPU imatrix-MSE scorer, and dual-mode in-memory tensor hot-swapper:
//   - GGUF source: direct C++ split-GGUF row reader (F32/F16/BF16/Q8_0).
//   - Safetensors directory source: persistent lazy bridge to llama.cpp's conversion/ (safetensors_provider.py),
//     zero intermediate BF16 GGUF written to disk, exact architecture transforms.
//   - Path A (in-place fake-quant): when loaded tensors are F32/F16/BF16.
//   - Path B (standalone buffer swap): when loaded tensors are already quantized (e.g. Q8_K_XL or ~290 GB base).

#include "ggml-backend.h"
#include "ggml.h"
#include "imatrix_blend.h"
#include "llama.h"
#include "schema.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

struct quant_advisor_source_tensor {
    std::string path;
    size_t      data_offset = 0;
    size_t      nbytes      = 0;
    ggml_type   type        = GGML_TYPE_F32;
    int64_t     ne[4]       = { 1, 1, 1, 1 };
    bool        from_bridge = false;
};

struct quant_advisor_source_options {
    std::string python_bin;            // empty = auto-detect (QUANT_ADVISOR_PYTHON / vllm / llamacpp / python3)
    std::string repo_root;             // empty = auto-detect llama.cpp repo containing conversion/
    bool        no_merge_shared = false;
    std::string lora_path;             // optional PEFT LoRA adapter dir or adapter_model.safetensors
    float       lora_scale      = 1.0f;
};

// Locate Python interpreter and llama.cpp repo root (shared by swapper & build)
std::string quant_advisor_detect_python(const std::string & explicit_bin);
std::string quant_advisor_detect_repo_root(const std::string & explicit_root);

// Indexes a single/split GGUF OR a Hugging Face safetensors directory without loading all weights into RAM.
struct quant_advisor_source_index {
    struct bridge_proc;
    struct native_cache_entry {
        int                  fmt    = 0;
        int64_t              n_rows = 0;
        int64_t              ne0    = 0;
        std::vector<uint8_t> data;
        std::vector<uint8_t> scales;
    };

    std::map<std::string, quant_advisor_source_tensor>       tensors;
    bool                                                     is_safetensors = false;
    bool                                                     has_lora       = false;
    std::unique_ptr<bridge_proc>                             bridge;
    mutable std::map<std::string, native_cache_entry>        native_cache;
    mutable size_t                                           native_cache_bytes = 0;

    quant_advisor_source_index();
    ~quant_advisor_source_index();
    quant_advisor_source_index(const quant_advisor_source_index &) = delete;
    quant_advisor_source_index & operator=(const quant_advisor_source_index &) = delete;

    bool open(const std::string & path, std::string & err, const quant_advisor_source_options & opts = {});
    void close();

    const quant_advisor_source_tensor * find(const std::string & name) const;

    // Cache full raw native bytes (MXFP8/BF16/F16/F32) of a band's tensors in host RAM
    // so multi-quant sweeps read NVMe once per band instead of once per quant type.
    bool cache_native_tensors(const std::vector<std::string> & names, size_t max_bytes, std::string & err) const;
    // Thread-safe helper for async background prefetch of the next band into an external map
    // (never mutates `native_cache`; bridge I/O is synchronized via bridge->mu).
    bool read_native_tensors_into(const std::vector<std::string> & names,
                                  size_t max_bytes,
                                  std::map<std::string, native_cache_entry> & out_map,
                                  size_t & out_bytes,
                                  std::string & err) const;
    void install_native_cache(std::map<std::string, native_cache_entry> && staged, size_t staged_bytes) const;
    void clear_native_cache() const;
    const native_cache_entry * find_native_cache(const std::string & name) const;

    // Read rows [row0, row0 + nr) of tensor `name` as contiguous FP32 (works identically for GGUF & safetensors).
    bool read_rows_f32(const std::string & name, int64_t row0, int64_t nr, std::vector<float> & f32_out, std::string & err) const;

    // Read rows [row0, row0 + nr) in compact native format (MXFP8/BF16/F16/F32) for zero-dequant CUDA quantization.
    // `fmt_out` uses qa_cuda_src_fmt values (0=F32, 1=BF16, 2=F16, 3=MXFP8).
    bool read_rows_native(const std::string & name,
                          int64_t row0,
                          int64_t nr,
                          int & fmt_out,
                          std::vector<uint8_t> & data_out,
                          std::vector<uint8_t> & scales_out,
                          std::string & err) const;

    // Hint the safetensors bridge to materialize `name` asynchronously on a background thread (no-op for GGUF).
    void prefetch(const std::string & name) const;

    // Tier-0 CPU heuristic: compute imatrix-weighted quantization MSE for tensor `name` at `target_type`.
    bool compute_imatrix_mse(const std::string & name,
                             ggml_type target_type,
                             const std::vector<float> & importance,
                             double & mse_out,
                             size_t & qbytes_out,
                             std::string & err,
                             int n_threads = 0) const;

    // Fast single-read Tier-0 MSE: reads tensor `name` once and evaluates all `types` in one pass.
    bool compute_imatrix_mse_multi(const std::string & name,
                                   const std::vector<ggml_type> & types,
                                   const std::vector<float> & importance,
                                   std::vector<double> & mse_out,
                                   std::vector<size_t> & qbytes_out,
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
    // Tight-VRAM eviction state (when orig_buffer was a standalone GPU buffer evicted to host RAM)
    bool                       evicted_orig      = false;
    ggml_backend_buffer_type_t evicted_orig_buft = nullptr;
    std::vector<uint8_t>       evicted_orig_bytes;
    // Sparse active-row in-place fake-quant backup (for giant host-RAM tables like 195 GiB Engram PLE)
    bool                       sparse_rows = false;
    std::vector<int64_t>       sparse_row_ids;
    std::vector<uint8_t>       sparse_orig_bytes;
};

struct quant_advisor_raw_scratch {
    uint8_t * data = nullptr;
    size_t    cap  = 0;

    quant_advisor_raw_scratch() = default;
    ~quant_advisor_raw_scratch();
    quant_advisor_raw_scratch(const quant_advisor_raw_scratch &) = delete;
    quant_advisor_raw_scratch & operator=(const quant_advisor_raw_scratch &) = delete;

    // Grow backing allocation without zero-initializing pages (avoids multi-GiB page-fault + munmap TLB shootdowns).
    uint8_t * ensure(size_t need_bytes);
    void      release();
};

struct quant_advisor_swap_scratch {
    quant_advisor_raw_scratch quantized;
    std::vector<float>        f32_buf;
    std::vector<uint8_t>      nat_data;
    std::vector<uint8_t>      nat_scales;

    void release();
};

struct quant_advisor_swap_guard {
    const quant_advisor_source_index *      source = nullptr;
    std::vector<quant_advisor_saved_tensor> saved;
    std::map<std::string, ggml_type>        applied_types;
    bool                                    types_changed = false;
    // Reusable host scratch buffers kept warm across tensors/bands to eliminate page-fault & munmap stalls
    quant_advisor_swap_scratch              scratch;
    // Optional callback into quant_advisor_stream_model::replace_standalone_buffer for VRAM eviction
    std::function<bool(ggml_backend_buffer_t, ggml_backend_buffer_t)> replace_owned_buffer;
    // Optional active row indices for giant sparse lookup tables (e.g. per_layer_token_embd.weight)
    std::map<std::string, std::vector<int64_t>> sparse_active_rows;

    quant_advisor_swap_guard() = default;
    ~quant_advisor_swap_guard();

    quant_advisor_swap_guard(const quant_advisor_swap_guard &) = delete;
    quant_advisor_swap_guard & operator=(const quant_advisor_swap_guard &) = delete;

    bool apply(const llama_model * model,
               const quant_advisor_source_index & src,
               const quant_advisor_blended_imatrix * imat,
               const std::map<std::string, ggml_type> & overrides,
               std::string & err,
               int n_threads = 0);

    // Incrementally transition active swaps to match `target_overrides`, restoring only
    // removed/changed tensors and re-quantizing only added/changed tensors.
    bool apply_delta(const llama_model * model,
                     const quant_advisor_source_index & src,
                     const quant_advisor_blended_imatrix * imat,
                     const std::map<std::string, ggml_type> & target_overrides,
                     bool & any_type_changed,
                     size_t & n_tensors_swapped,
                     std::string & err,
                     int n_threads = 0);

    bool restore(std::string & err);

    // Fast teardown path when the owning llama_model is about to be destroyed:
    // frees temporary swap buffers without re-uploading evicted original tensors to GPU.
    void discard_for_teardown();
};
