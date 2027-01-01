#pragma once

// Portable JSON schemas connecting the 4 decoupled quant-advisor processes:
//   1. inspect / profile -> inventory.json, sensitivity.json, blended .imatrix
//   2. bench             -> hardware_<host>.json (runs on target PC with zero model weights)
//   3. solve             -> recipe_<host>.json + preset_<host>.ini (offline HiGHS MILP, zero GPU/weights)
//   4. verify / build    -> Trust-Region real-KLD optimization + whole-model swap polish + llama-quantize

#include "ggml.h"
#include "inventory.h"
#include "measure.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

// v1 default candidate quant ladder (11 types, 2.5–8.5 bpw)
std::vector<ggml_type> quant_advisor_default_ladder();

// parse a single ggml_type name (case-insensitive, e.g. "Q4_K", "iq3_s"); returns GGML_TYPE_COUNT on error
ggml_type quant_advisor_parse_type(const std::string & name);

// parse a comma-separated ladder string; throws std::runtime_error on invalid entries
std::vector<ggml_type> quant_advisor_parse_ladder(const std::string & csv);

// quant-invariant effective type (handles block-size divisibility fallbacks cleanly)
ggml_type quant_advisor_effective_type(const int64_t ne[4], bool quantizable, ggml_type fixed_type, ggml_type requested);

// exact byte size for a tensor of shape ne[4] at type q
size_t quant_advisor_tensor_nbytes(const int64_t ne[4], ggml_type type);

// native sub-8-bit precision ceiling for a group (e.g. GGML_TYPE_MXFP4 when all quantizable tensors
// in the group ship natively as MXFP4 in the source checkpoint); returns GGML_TYPE_COUNT if uncapped.
struct quant_advisor_inventory;
struct quant_advisor_group_desc;
ggml_type quant_advisor_group_native_ceiling(const quant_advisor_inventory & inv,
                                             const quant_advisor_group_desc & g);

// classify a tensor's fine-grained architectural role (for coupled functional block grouping)
std::string quant_advisor_classify_role(const std::string & name, fit_advisor_tensor_kind kind);

//
// Multi-metric quality bundle (overall + per-corpus breakdown)
//

struct quant_advisor_corpus_metrics {
    double   mean_kld  = 0.0;
    double   p95_kld   = 0.0;
    double   max_kld   = 0.0;
    double   top1_drop = 0.0; // fraction of tokens where argmax differs from reference
    double   top5_drop = 0.0; // fraction of tokens where reference argmax falls outside top-5
    double   kld_se    = 0.0;
    double   ref_ppl   = 0.0; // perplexity of reference model on scored ground-truth tokens
    double   cand_ppl  = 0.0; // perplexity of candidate model on scored ground-truth tokens
    double   delta_ppl = 0.0; // cand_ppl - ref_ppl (directional quality delta)
    uint32_t n_tokens  = 0;
};

struct quant_advisor_metrics {
    quant_advisor_corpus_metrics overall;
    std::map<std::string, quant_advisor_corpus_metrics> by_corpus;

    // compute domain-weighted aggregate using corpus_weights (empty = equal weight / overall)
    quant_advisor_corpus_metrics weighted(const std::map<std::string, double> & corpus_weights) const;
};

//
// 1. inventory.json (100% quant-invariant model geometry + coupled groups)
//

struct quant_advisor_tensor_desc {
    std::string             name;
    int64_t                 ne[4] = { 1, 1, 1, 1 };
    int32_t                 layer = -1;
    fit_advisor_tensor_kind kind  = FIT_ADVISOR_TENSOR_GLOBAL;
    std::string             role;
    bool                    quantizable = false;
    ggml_type               fixed_type  = GGML_TYPE_F32;

    // graph profile (independent of weight quant types)
    int      op_tg        = 0;
    int      node_idx_tg  = -1;
    size_t   act_bytes_tg = 0;
    bool     is_matmul_tg = false;

    int      op_pp        = 0;
    int      node_idx_pp  = -1;
    size_t   act_bytes_pp = 0;
    bool     is_matmul_pp = false;

    int64_t n_elements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
};

struct quant_advisor_group_desc {
    std::string             id;          // e.g. "L00_attn", "L00_ffn_gu", "L00_ffn_down", "B0_exps_gu"
    std::string             label;
    int32_t                 layer_begin  = -1; // inclusive, -1 for non-layer global tensors
    int32_t                 layer_end    = -1; // exclusive
    std::string             role;
    fit_advisor_tensor_kind kind         = FIT_ADVISOR_TENSOR_GLOBAL;
    bool                    pinned       = false;
    ggml_type               pinned_type  = GGML_TYPE_Q8_0;
    std::vector<size_t>     tensor_indices;
};

struct quant_advisor_mem_profile_entry {
    ggml_type type_k                  = GGML_TYPE_F16;
    ggml_type type_v                  = GGML_TYPE_F16;
    uint32_t  ubatch_ref              = 512;
    double    ctx_fixed_bytes         = 0.0; // fixed per-slot context state (SSM/DeltaNet, SWA-capped layers)
    double    ctx_bytes_per_tok       = 0.0; // linear context bytes/token across trunk (KV + DSA indexer + any arch cache)
    double    compute_fixed_bytes     = 0.0; // base compute buffer at ubatch_ref (vocab logits, MoE/attn scratch)
    double    compute_bytes_per_tok   = 0.0; // compute buffer growth per n_ctx token
    double    mtp_ctx_fixed_bytes     = 0.0; // MTP fixed per-slot context state
    double    mtp_ctx_bytes_per_tok   = 0.0; // MTP linear context bytes/token
    double    mtp_compute_extra_bytes = 0.0; // extra target/draft compute buffer when draft-mtp is active
};

struct quant_advisor_inventory {
    int         version = 1;
    std::string model_name;
    std::string arch;

    uint32_t n_layer       = 0;
    uint32_t n_layer_nextn = 0;
    uint32_t n_expert      = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_ff_exp      = 0;
    uint32_t n_ctx_train   = 0;

    uint32_t n_embd        = 0;
    uint32_t n_embd_out    = 0;
    uint32_t n_head        = 0;
    uint32_t n_head_kv     = 0;
    uint32_t head_size     = 0;
    uint32_t head_size_v   = 0;
    bool     is_mla        = false;
    bool     tied_head     = false;

    // forward-pass executions per token per layer (default 1; >1 for Loop Transformer blocks)
    std::vector<uint32_t> layer_exec_count;

    // per-layer / global graph op counts (from no_alloc graph profile)
    uint32_t              n_batch_pp    = 512;
    std::vector<uint32_t> ops_per_layer_tg;
    std::vector<uint32_t> ops_per_layer_pp;
    uint32_t              ops_global_tg = 0;
    uint32_t              ops_global_pp = 0;

    std::vector<quant_advisor_tensor_desc>      tensors;
    std::vector<quant_advisor_group_desc>       groups;
    std::vector<quant_advisor_mem_profile_entry> mem_profiles;

    bool   is_moe() const { return n_expert > 0; }
    size_t group_bytes(const quant_advisor_group_desc & g, ggml_type requested) const;
    int64_t total_elements() const;
    int64_t trunk_elements() const; // excludes NextN/MTP draft layers (t.layer >= n_layer)
    const quant_advisor_mem_profile_entry * find_mem_profile(ggml_type tk, ggml_type tv) const;

    // build default coupled functional groups (granularity: 0 = per-layer, >0 = band size in layers)
    void build_default_groups(int layer_band_size = 0);

    bool save(const std::string & path, std::string & err) const;
    bool load(const std::string & path, std::string & err);
};

//
// 2. sensitivity.json (hardware-independent, multi-anchor, multi-corpus quality database)
//

struct quant_advisor_probe_entry {
    std::string           group_id;
    ggml_type             type         = GGML_TYPE_Q4_K;
    size_t                bytes        = 0;
    double                imatrix_mse  = 0.0; // Tier-0 CPU weighted MSE
    bool                  kld_probed   = false;
    bool                  interpolated = false; // true when filled via bracketed rate-distortion interpolation or joint-FFN split
    quant_advisor_metrics delta;                // marginal delta relative to anchor base
};

struct quant_advisor_window_record {
    std::string              window_id;
    std::string              bg_type;           // e.g. "q8_0", "bf16"
    std::vector<std::string> group_ids;
    double                   actual_gain_kld    = 0.0; // anchor_base_kld - window_base_kld
    double                   sum_single_kld     = 0.0; // sum over g in W of (cand(g->anchor|W) - window_base_kld)
    double                   interaction_ratio  = 1.0; // actual_gain_kld / sum_single_kld
};

struct quant_advisor_anchor {
    std::string                        name;             // e.g. "anchor_3.1bpw"
    double                             base_bpw = 0.0;
    std::map<std::string, std::string> base_group_types; // group_id -> type_name
    quant_advisor_metrics              base_metrics;     // actual whole-model metrics of anchor vs BF16/Q8_0
    std::vector<quant_advisor_probe_entry>   entries;
    std::vector<quant_advisor_window_record> windows;    // optional per-window interaction records from --window-bg

    const quant_advisor_probe_entry * find(const std::string & group_id, ggml_type type) const;
    void upsert(const quant_advisor_probe_entry & e);
    void upsert_window(const quant_advisor_window_record & w);
};

struct quant_advisor_kv_entry {
    ggml_type             type_k   = GGML_TYPE_F16;
    ggml_type             type_v   = GGML_TYPE_F16;
    uint32_t              eval_ctx = 0;
    quant_advisor_metrics delta;
};

struct quant_advisor_mtp_corpus_stats {
    std::vector<double> accept_by_depth; // [d] = P(draft token d+1 accepted | previous d accepted)
    std::vector<double> cum_by_depth;    // [d] = P(first d+1 draft tokens all accepted) = prod_{j<=d} accept_by_depth[j]
    uint32_t            n_positions = 0;

    // Exact expected tokens generated per verification step at draft length `depth` (1-based)
    double tokens_per_step(uint32_t depth) const;
};

struct quant_advisor_mtp_entry {
    std::string anchor_name;
    ggml_type   mtp_type   = GGML_TYPE_Q8_0;
    double      mtp_accept = 0.75; // summary depth-1 acceptance
    double      mtp_decay  = 0.85; // summary average step decay
    quant_advisor_mtp_corpus_stats                        overall;
    std::map<std::string, quant_advisor_mtp_corpus_stats> by_corpus;

    // Domain-weighted acceptance curve (linear in cum_by_depth for exact expected tokens/step)
    quant_advisor_mtp_corpus_stats weighted(const std::map<std::string, double> & corpus_weights) const;
};

struct quant_advisor_verified_record {
    std::string                        recipe_hash;
    std::string                        target_host;
    double                             bpw               = 0.0;
    double                             predicted_kld     = 0.0;
    double                             interaction_ratio = 1.0; // actual / predicted
    quant_advisor_metrics              actual_metrics;
    std::map<std::string, std::string> group_types;
};

struct quant_advisor_sensitivity {
    int                           version = 1;
    std::string                   model_name;
    std::string                   imatrix_blend_hash;
    std::map<std::string, double> imatrix_blend; // corpus -> weight
    std::vector<std::string>      corpora;

    std::vector<quant_advisor_anchor>          anchors;
    std::vector<quant_advisor_kv_entry>        kv_entries;
    std::vector<quant_advisor_mtp_entry>       mtp_entries;
    std::vector<quant_advisor_verified_record> verified_recipes;

    // select the anchor whose base_bpw is closest to target_bpw (nullptr if empty)
    const quant_advisor_anchor * closest_anchor(double target_bpw) const;
    quant_advisor_anchor *       find_anchor(const std::string & name);

    bool save(const std::string & path, std::string & err) const;
    bool load(const std::string & path, std::string & err);
};

//
// 3. hardware_<host>.json (portable target-machine memory + microbenchmark profile)
//

struct quant_advisor_hw_device {
    std::string name;            // e.g. "CUDA0", "CPU"
    std::string buft;            // e.g. "CUDA0", "CPU"
    std::string fingerprint_key; // matches fit_advisor_measurements::devices key
    int64_t     total_memory      = 0;
    int64_t     free_memory       = 0;
    int64_t     margin            = 0;
    bool        is_cpu            = false;
    int32_t     offload_min_batch = 0;
};

struct quant_advisor_hardware {
    int         version = 1;
    std::string hostname;
    std::string measured_at;

    std::vector<quant_advisor_hw_device> devices; // GPUs in order, CPU last
    fit_advisor_measurements             measurements;

    bool save(const std::string & path, std::string & err) const;
    bool load(const std::string & path, std::string & err);
};

//
// 4. recipe_<host>.json (joint quant + placement solution, ready for verify & build)
//

struct quant_advisor_recipe {
    int         version = 1;
    std::string model_name;
    std::string target_host;
    std::string anchor_used;
    std::string imatrix_blend_hash;
    std::string workload = "chat";

    std::map<std::string, std::string> group_types;   // group_id -> ggml_type name
    std::map<std::string, std::string> tensor_types;  // tensor_name -> ggml_type name
    std::map<std::string, std::string> tensor_devices; // tensor_name -> device buft ("CUDA0", "CPU")
    std::map<uint32_t, std::string>    layer_homes;   // layer_idx -> device buft ("CUDA0", "CPU")
    std::map<std::string, std::string> group_devices; // group_id -> device buft
    std::map<std::string, uint64_t>    device_used_bytes; // device buft -> estimated allocated bytes (0 for excluded GPUs)

    ggml_type kv_type_k   = GGML_TYPE_F16;
    ggml_type kv_type_v   = GGML_TYPE_F16;
    uint32_t  n_ctx       = 8192;
    uint32_t  n_slots     = 1;
    uint32_t  n_ubatch    = 512;
    int8_t    flash_attn  = 1;
    bool      use_mtp     = false;
    uint32_t  mtp_draft_n = 0;
    std::string mtp_type; // chosen quant type for MTP layers when use_mtp == true
    double    mtp_accept  = 0.75;
    double    mtp_decay   = 0.85;
    std::vector<double> mtp_accept_by_depth; // domain-weighted per-depth acceptance curve used by solve

    size_t   predicted_bytes      = 0;
    double   predicted_bpw        = 0.0;
    double   predicted_gen_tps    = 0.0;
    double   predicted_prompt_tps = 0.0;
    double   predicted_request_us = 0.0;
    quant_advisor_corpus_metrics predicted_metrics;

    bool                  verified = false;
    quant_advisor_metrics verified_metrics;

    std::string quantize_cmd;
    std::string server_ini;

    std::string hash() const;

    bool save(const std::string & path, std::string & err) const;
    bool load(const std::string & path, std::string & err);
};
