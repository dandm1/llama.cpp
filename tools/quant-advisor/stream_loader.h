#pragma once

// Zero-disk direct-to-VRAM/RAM & 2-slot ring-buffer streaming model loader for llama-quant-advisor.
// Eliminates writing 250–740 GiB temporary baseline/anchor GGUFs to disk:
//   - Generates or loads a ~5 MB metadata-only skeleton GGUF with no_alloc=true.
//   - Auto-selects the lossless baseline dtype from safetensors (MXFP8 -> Q8_0, BF16 -> BF16, F16 -> F16, F32 -> F32)
//     unless explicitly overridden by the user.
//   - Tier A (Full VRAM): populates all weights directly into GPU VRAM buffers.
//   - Tier B (VRAM + Host RAM): fills GPUs first, overflows remaining tensors into host RAM.
//   - Tier C (2-Slot Ring Stream + RAM LRU Cache): keeps non-MoE tensors resident in VRAM,
//     aliases all MoE layers onto a 2-slot VRAM ring buffer driven by ggml_backend_sched's
//     callback_eval with async background prefetching and host-RAM LRU caching for looped layers.

#include "ggml-backend.h"
#include "imatrix_collect.h"
#include "llama.h"
#include "schema.h"
#include "swapper.h"

#include <atomic>
#include <cstdint>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

enum quant_advisor_load_tier {
    QUANT_ADVISOR_TIER_FULL_VRAM   = 0,
    QUANT_ADVISOR_TIER_VRAM_RAM    = 1,
    QUANT_ADVISOR_TIER_RING_STREAM = 2,
};

struct quant_advisor_stream_options {
    std::string                  source_path;        // safetensors directory OR GGUF file
    std::string                  skeleton_gguf_path; // ~5 MB skeleton GGUF (auto-generated if empty & source is dir)
    std::string                  baseline_type = "auto"; // "auto" | "bf16" | "f16" | "f32" | "q8_0" | "q4_K" | "q2_K" ...
    int32_t                      n_gpu_layers  = 999;
    llama_split_mode             split_mode    = LLAMA_SPLIT_MODE_LAYER;
    int                          n_quant_threads = 0;
    double                       ram_reserve_gib = 16.0; // host RAM reserved for OS + buffers
    double                       vram_reserve_gib = 4.0; // per-GPU reserve for compute/KV buffers
    bool                         load_mtp         = false; // true to load NextN/MTP draft layers into memory
    std::vector<std::string>     tensor_buft_overrides;
    quant_advisor_source_options source_opts;
    const quant_advisor_blended_imatrix * imatrix = nullptr; // optional (used when building quantized working anchor)
    // Optional explicit layer execution order for looped transformers (e.g., [0..53, 26..53, 54..77]).
    // If empty, auto-inferred from sorted MoE layer indices.
    std::vector<int32_t>         layer_exec_order;
};

// Generate a ~5 MB metadata-only skeleton GGUF from a safetensors directory via build_from_safetensors.py --skeleton-only.
bool quant_advisor_generate_skeleton_gguf(const std::string & safetensors_dir,
                                          const std::string & out_skeleton_path,
                                          const std::string & default_type,
                                          const std::string & backbone_type,
                                          const quant_advisor_source_options & source_opts,
                                          std::string & err);

// Auto-detect lossless baseline type ("q8_0" for MXFP8/FP8, "bf16"/"f16"/"f32" for float sources).
ggml_type quant_advisor_resolve_baseline_type(const std::string & requested,
                                              const quant_advisor_source_index & src);

struct quant_advisor_stream_model {
    llama_model *                     model = nullptr;
    quant_advisor_load_tier           tier  = QUANT_ADVISOR_TIER_FULL_VRAM;
    ggml_type                         resolved_type = GGML_TYPE_Q8_0;
    std::string                       generated_skeleton_path; // cleaned up only if temp

    // Owned backend buffers (freed after llama_model_free)
    std::vector<ggml_backend_buffer_t> owned_buffers;
    // Standalone 1-to-1 per-tensor buffers (safe to evict & free on tight-VRAM swaps)
    std::unordered_map<ggml_backend_buffer_t, size_t> standalone_buf_idx;

    // Replace/evict a standalone owned buffer:
    //   - (old_buf != nullptr, new_buf == nullptr): frees old_buf and removes it from owned_buffers (returns true iff standalone)
    //   - (old_buf == nullptr, new_buf != nullptr): registers a restored standalone buffer into owned_buffers
    bool replace_standalone_buffer(ggml_backend_buffer_t old_buf, ggml_backend_buffer_t new_buf);

    // Tier C ring-streaming state
    struct moe_layer_tensors {
        int32_t                    layer = -1;
        std::vector<ggml_tensor *> tensors;      // ordered: gate_exps, up_exps, down_exps (or gate_up_exps, down_exps)
        std::vector<std::string>   names;
        std::vector<size_t>        byte_sizes;
        std::string                trigger_name; // final MoE tensor of this layer (e.g. blk.L.ffn_down_exps.weight)
        int                        ring_slot = 0;
    };

    const quant_advisor_source_index *     src_ref     = nullptr;
    const quant_advisor_blended_imatrix *  imat_ref    = nullptr;
    int                                    n_threads   = 0;

    std::vector<moe_layer_tensors>          moe_layers;
    std::unordered_map<int32_t, size_t>     layer_to_idx;
    std::unordered_map<std::string, int32_t> trigger_to_layer;
    std::vector<int32_t>                    moe_visit_order; // ordered MoE layer visits per forward pass
    std::unordered_map<int32_t, int>        layer_visit_counts;
    bool                                    has_looped_layers = false;
    size_t                                  visit_cursor = 0;

    // 2-slot ring buffer: ring_bufs[slot][role_idx]
    ggml_backend_buffer_t                   ring_slot_bufs[2] = { nullptr, nullptr };
    int32_t                                 slot_loaded_layer[2] = { -1, -1 };

    // Optional host-RAM LRU cache of already-materialized MoE layers (each entry = blob per tensor in layer)
    size_t                                  ram_cache_budget_bytes = 0;
    size_t                                  ram_cache_used_bytes   = 0;
    struct cached_layer_entry {
        std::vector<std::vector<uint8_t>> blobs;
        size_t                            total_bytes = 0;
        std::list<int32_t>::iterator      lru_it;
    };
    std::list<int32_t>                                   lru_order;
    std::unordered_map<int32_t, cached_layer_entry>      ram_cache;
    std::mutex                                           cache_mu;

    // Async prefetch of next MoE layer into the non-active ring slot
    struct prefetch_result {
        int32_t                           layer = -1;
        int                               slot  = 0;
        std::vector<std::vector<uint8_t>> blobs;
        bool                              ok    = false;
        std::string                       error;
    };
    std::future<prefetch_result>            pending_prefetch;
    int32_t                                 pending_layer = -1;
    int                                     pending_slot  = -1;

    // Optional composed imatrix collector invoked during the same eval callback
    quant_advisor_imatrix_collector *       imatrix_collector = nullptr;
    // Optional tracker collecting exact GET_ROWS row indices accessed on per_layer_token_embd
    std::set<int64_t> *                     ple_row_tracker = nullptr;
    std::string                             stream_error;
    int64_t                                 pass_start_us = 0;
    size_t                                  pass_lru_hits = 0;

    quant_advisor_stream_model() = default;
    ~quant_advisor_stream_model();

    quant_advisor_stream_model(const quant_advisor_stream_model &) = delete;
    quant_advisor_stream_model & operator=(const quant_advisor_stream_model &) = delete;

    // Load model from skeleton + source_index into VRAM / VRAM+RAM / 2-slot ring buffer.
    bool load(const quant_advisor_stream_options & opts,
              const quant_advisor_source_index & src,
              std::string & err);

    // Must be called before each llama_decode() pass in Tier C so the first MoE layer is resident.
    bool prepare_decode_pass(std::string & err);

    // Attach this loader's composed callback (ring stream + optional imatrix) to cparams before llama_init_from_model.
    void attach_eval_callback(llama_context_params & cparams);

    // Release model & all owned buffers.
    void close();

    // Static ggml_backend_sched_eval_callback trampoline
    static bool eval_callback(struct ggml_tensor * t, bool ask, void * user_data);

private:
    bool materialize_tensor_bytes(const std::string & name,
                                  const int64_t ne[4],
                                  ggml_type target_type,
                                  std::vector<uint8_t> & out_bytes,
                                  std::string & err,
                                  const std::string & prefetch_next = "") const;

    bool load_layer_into_slot_sync(int32_t layer, int slot, std::string & err);
    void start_prefetch_async(int32_t layer, int slot);
    bool finish_prefetch_into_slot(int32_t expected_layer, int expected_slot, std::string & err);
    void upload_layer_blobs_to_slot(size_t m_idx, int slot, const std::vector<std::vector<uint8_t>> & blobs);
    bool on_eval_node(struct ggml_tensor * t, bool ask);
};

struct quant_advisor_materialize_stats {
    size_t n_native_fast   = 0; // MXFP8 / FP8_BLOCK128 / BF16 / F16 direct pread
    size_t n_f32_fallback  = 0; // F32 Python fallback
    size_t n_cuda_quant    = 0; // quantized on CUDA
    size_t n_cpu_fallback  = 0; // quantized on CPU fallback
    double read_ipc_sec    = 0.0;
    double quant_sec       = 0.0;
};

// Materialize a single tensor from `src` into exact `target_type` bytes (zero-copy for matching native F32/BF16/F16,
// CUDA-accelerated for supported quant formats, multi-threaded CPU fallback otherwise).
bool quant_advisor_materialize_tensor(const quant_advisor_source_index & src,
                                      const quant_advisor_blended_imatrix * imat,
                                      const std::string & name,
                                      const int64_t ne[4],
                                      ggml_type target_type,
                                      std::vector<uint8_t> & out_bytes,
                                      std::string & err,
                                      int n_threads = 0,
                                      const std::string & prefetch_next = "",
                                      std::vector<uint8_t> * scratch_data = nullptr,
                                      std::vector<uint8_t> * scratch_scales = nullptr,
                                      quant_advisor_materialize_stats * stats = nullptr);
