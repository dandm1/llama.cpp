#pragma once

// Process 1: quant-advisor profile + reusable multi-corpus whole-model logit evaluator.
// Computes exact mean_kld, p95_kld, max_kld, top1_drop, top5_drop across separate named corpora
// (poetry, literature, dialogue, reasoning, code, long_ctx) against saved reference logits.

#include "imatrix_blend.h"
#include "llama.h"
#include "schema.h"
#include "stream_loader.h"
#include "swapper.h"

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

struct quant_advisor_corpus_file {
    std::string label; // e.g. "poetry", "literature", "code"
    std::string path;  // text file path
    int         n_chunks = 4;
};

// parse "poetry=poetry.txt,literature=lit.txt,code=code.txt"
std::vector<quant_advisor_corpus_file> quant_advisor_parse_corpora(const std::string & spec, int default_chunks = 4);

// Reference log-probabilities for one named corpus (stored compactly in FP16 + reference top-1 IDs)
struct quant_advisor_ref_corpus {
    std::string              label;
    int32_t                  n_ctx     = 512;
    int32_t                  n_chunks  = 0;
    int32_t                  first_tok = 256;
    int32_t                  n_scored  = 0;
    int32_t                  n_vocab   = 0;
    std::vector<llama_token> tokens;
    std::vector<uint16_t>    base_logp; // [n_chunks * n_scored * n_vocab] FP16 log-softmax
    std::vector<int32_t>     ref_top1;  // [n_chunks * n_scored] argmax token id of reference model
};

// Binary persistence of captured reference logits (reusable across profile, verify, and offline eval-gguf)
bool quant_advisor_save_ref_logits(const std::vector<quant_advisor_ref_corpus> & ref_corpora,
                                   const std::string & path,
                                   std::string & err);
bool quant_advisor_load_ref_logits(const std::string & path,
                                   std::vector<quant_advisor_ref_corpus> & ref_corpora,
                                   std::string & err);

// Reusable whole-model evaluator shared by `profile`, `verify`, and `eval-gguf`
struct quant_advisor_eval_session {
    llama_model *                      model     = nullptr;
    llama_context *                    ctx       = nullptr;
    llama_context_params               cparams   = {};
    quant_advisor_source_index         source;
    std::unique_ptr<quant_advisor_stream_model> stream_model; // non-null when working model was loaded zero-disk
    quant_advisor_blended_imatrix      imatrix;
    bool                               has_imatrix = false;
    std::vector<quant_advisor_ref_corpus> ref_corpora;
    quant_advisor_swap_guard           active_guard;
    int                                n_threads       = 0;
    int                                n_quant_threads = 0;
    int                                active_pack     = 1;
    int32_t                            seq_batch       = 512;

    ~quant_advisor_eval_session();

    // Load working model, index source GGUF, optionally blend imatrix, and compute/load reference logits.
    // If load_ref_logits_path is non-empty, skips loading ref_model completely and loads saved logits.
    // If save_ref_logits_path is non-empty, writes captured reference logits to disk atomically.
    bool init(const std::string & work_model_path,
              const std::string & source_gguf_path,
              const std::string & ref_model_path,
              const std::vector<quant_advisor_imatrix_source> & imatrix_sources,
              const std::vector<quant_advisor_corpus_file> & corpora,
              int32_t n_ctx,
              int32_t n_batch,
              int32_t n_gpu_layers,
              int     n_threads_in,
              std::string & err,
              const quant_advisor_source_options & source_opts = {},
              bool parse_special = false,
              const std::string & save_ref_logits_path = "",
              const std::string & load_ref_logits_path = "",
              const std::vector<std::string> & tensor_buft_overrides = {},
              bool skip_determinism_check = false,
              int  pack_chunks = 1,
              bool op_offload = true,
              int  n_quant_threads_in = 0,
              const std::string & work_model_type = "",
              bool load_mtp = false,
              llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER);

    // Adopt an already-loaded zero-disk stream_model + blended imatrix + captured ref_corpora
    // (used by single-load `calibrate` to avoid reloading 740 GiB between baseline and profile).
    bool init_from_loaded(std::unique_ptr<quant_advisor_stream_model> loaded_stream,
                          const std::string & source_path,
                          const quant_advisor_source_options & source_opts,
                          quant_advisor_blended_imatrix && blended_imat,
                          bool has_imat,
                          std::vector<quant_advisor_ref_corpus> && captured_refs,
                          int32_t n_ctx,
                          int32_t n_batch,
                          int     n_threads_in,
                          int     n_quant_threads_in,
                          int     pack_chunks,
                          bool    op_offload,
                          llama_split_mode split_mode,
                          std::string & err);

    // Evaluate the currently loaded model (no swaps) against the reference logits
    bool evaluate_current(quant_advisor_metrics & out, std::string & err);

    // Hot-swap a map of (tensor_name -> ggml_type), evaluate real whole-model metrics, then restore.
    bool evaluate_overrides(const std::map<std::string, ggml_type> & overrides,
                            quant_advisor_metrics & out,
                            std::string & err);

    // Incrementally transition active_guard to `overrides` (re-swapping only changed tensors) and evaluate.
    bool evaluate_overrides_incremental(const std::map<std::string, ggml_type> & overrides,
                                        quant_advisor_metrics & out,
                                        size_t & n_swapped,
                                        std::string & err);

    // Restore any active incremental swaps and free temporary buffers.
    bool reset_incremental_swaps(std::string & err);

    // Re-create llama_context (fast, <1s) after a Path B tensor type change or KV type change
    bool rebuild_context(ggml_type type_k, ggml_type type_v, std::string & err);
};

struct quant_advisor_profile_options {
    std::string inventory_path;
    std::string work_model_path;   // loaded anchor model (BF16/F16 for Qwen 27B, or ~290 GB base for GLM-5.2)
    std::string source_gguf_path;  // high-precision source GGUF on disk (BF16 or Q8_0) for re-quantizing groups
    std::string ref_model_path;    // reference model for baseline logits (empty = same as source_gguf_path)
    std::string sensitivity_path;  // output sensitivity.json (appended if already exists!)
    std::string anchor_name;       // e.g. "anchor_3.1bpw"
    std::vector<quant_advisor_imatrix_source> imatrix_sources;
    std::vector<quant_advisor_corpus_file>    corpora;
    std::vector<ggml_type>                    ladder; // empty = v1 11-type ladder
    int32_t n_ctx           = 512;
    int32_t n_batch         = 512;
    int32_t n_gpu_layers    = -1;
    llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER;
    int     n_threads       = 0;
    int     n_quant_threads = 0;     // 0 = auto (cgroup-aware, capped at 32)
    int     pack_chunks     = 1;     // 0 = auto-size to fit free VRAM; >1 packs independent chunks in one llama_decode
    bool    op_offload      = true;  // false = run CPU-resident layers directly on CPU threads
    bool    probe_kv        = true;
    int32_t kv_eval_ctx     = 4096;
    bool    probe_mtp       = true;  // measure multi-depth per-domain MTP acceptance across quant types when n_layer_nextn > 0
    int     mtp_max_depth   = 5;     // max speculative draft depth d=1..mtp_max_depth to measure
    int     mtp_rollout_toks = 32;   // target greedy rollout tokens per prompt for exact multi-depth MTP verification
    bool    mse_only        = false; // Tier-0 CPU imatrix-MSE only (fast dry run, zero inference)
    bool    skip_mse      = false; // skip Tier-0 MSE and run direct GPU KLD probing only
    bool    parse_special = false; // tokenize special chat control tags (<think>, <|assistant|>, etc.)
    std::string save_ref_logits_path;
    std::string load_ref_logits_path;
    std::vector<std::string> tensor_buft_overrides; // e.g. "blk\\.(3|4)\\.ffn_.*_exps\\.weight=CPU"
    quant_advisor_source_options source_opts;

    // Zero-disk working model type when work_model_path is a safetensors directory (e.g. "auto", "q4_K", "q2_K", "bf16")
    std::string work_model_type;
    // Sliding high-precision background window during profiling:
    // "auto" (resolves to lossless source type: q8_0 for MXFP8, bf16/f16/f32 for float sources; auto-skips if anchor already matches),
    // "none" (disabled), or explicit ggml_type ("q8_0", "bf16", "f16", "f32").
    std::string window_bg      = "none";
    double      window_mem_gib = 0.0; // 0 = auto-size (collapses 100% into VRAM when anchor + window fit in VRAM)

    // Smart profiling acceleration ("Sim D"):
    // 1) Byte-share cap: groups < min_full_probe_share of total model bytes only probe the top non-anchor rung (e.g. q6_K).
    // 2) Online coupled adaptive bisection + marginal-slope early stop + floor anchor (bracketed 2^(-rd_alpha*bpw) interpolation, zero extrapolation).
    // 3) Joint FFN probing: pairs *_ffn_exps_gu + *_ffn_exps_down (and large dense *_ffn_gu + *_ffn_down) across the ladder + 2 gu-only split probes.
    double min_full_probe_share = 0.005;  // 0.0 disables byte-share cap
    bool   adaptive_bisection   = true;   // false probes the full ladder sequentially
    double bisect_tol           = 0.0020; // max |linear - rd| curvature uncertainty before midpoint backfill
    double max_probe_slope      = 0.50;   // marginal slope ceiling (dKLD / saved_model_frac)
    double min_slope_dkld       = 0.0005; // minimum dKLD to trigger slope early-stop
    double rd_alpha             = 1.75;   // rate-distortion exponent (2^(-rd_alpha * bpw))
    bool   floor_anchor         = true;   // probe lowest ladder rung after early-stop so skipped rungs stay bracketed
    bool   joint_ffn_probe      = true;   // joint gate+up+down probing + 2-point gu_share split
    bool   pool_byte_cap        = true;   // pool <min_full_probe_share groups into role buckets (embd_out/attn/shared_ffn)
};

// Pure adaptive-ladder & joint-FFN attribution helpers (directly unit-testable)
struct quant_advisor_adaptive_config {
    bool   enabled      = true;
    double bisect_tol   = 0.0020;
    double max_slope    = 0.50;
    double min_dkld     = 0.0005;
    double rd_alpha     = 1.75;
    bool   floor_anchor = true;
};

struct quant_advisor_adaptive_result {
    std::map<ggml_type, quant_advisor_metrics> deltas;
    std::set<ggml_type>                        measured;
    ggml_type                                  stop_type = GGML_TYPE_COUNT;
};

double quant_advisor_type_bpw(ggml_type t);
double quant_advisor_rd_weight(double b, double b_hi, double b_lo, double alpha = 1.75);
quant_advisor_metrics quant_advisor_interp_metrics(const quant_advisor_metrics & m_hi,
                                                   const quant_advisor_metrics & m_lo,
                                                   double w);
quant_advisor_metrics quant_advisor_scale_metrics(const quant_advisor_metrics & m_joint,
                                                  double s_overall,
                                                  const std::map<std::string, double> & s_by_corpus);
quant_advisor_metrics quant_advisor_subtract_metrics(const quant_advisor_metrics & a,
                                                     const quant_advisor_metrics & b);

bool quant_advisor_run_adaptive_ladder(
    const std::vector<ggml_type> & ladder_non_anchor,
    double group_ref_bytes,
    double total_model_bytes,
    double anchor_bpw,
    const quant_advisor_adaptive_config & cfg,
    const std::function<bool(ggml_type q, quant_advisor_metrics & out_delta, std::string & err)> & probe_fn,
    quant_advisor_adaptive_result & out,
    std::string & err);

void quant_advisor_split_joint_ffn(
    const std::map<ggml_type, quant_advisor_metrics> & joint_deltas,
    ggml_type split_hi,
    const quant_advisor_metrics & gu_delta_hi,
    ggml_type split_lo,
    const quant_advisor_metrics & gu_delta_lo,
    std::map<ggml_type, quant_advisor_metrics> & out_gu_deltas,
    std::map<ggml_type, quant_advisor_metrics> & out_dn_deltas);

// Partition movable inventory groups into contiguous architectural windows fitting within `budget_bytes` delta.
// Keeps paired groups sharing [layer_begin, layer_end) together whenever possible and respects layer_exec_count boundaries.
std::vector<std::vector<size_t>> quant_advisor_partition_windows(
    const quant_advisor_inventory & inv,
    const std::map<std::string, std::string> & base_group_types,
    ggml_type bg_type,
    size_t budget_bytes);

// Pooled byte-cap role bucketing & proportional byte-share attribution (unit-testable)
std::string quant_advisor_byte_cap_pool_name(const quant_advisor_group_desc & g);
std::vector<quant_advisor_metrics> quant_advisor_distribute_pooled_delta(
    const quant_advisor_metrics & pooled_delta,
    const std::vector<size_t> & group_bytes);

bool quant_advisor_profile(const quant_advisor_profile_options & opts,
                           quant_advisor_sensitivity & out,
                           std::string & err);

// Stage 1: Zero-disk baseline run (skeleton + inspect + per-domain & long_ctx imatrix + ref_probe/val/val_long logits)
struct quant_advisor_baseline_options {
    std::string source_path;          // safetensors directory OR GGUF file
    std::string out_dir;              // output directory for skeleton.gguf, inventory.json, imatrices_base/, ref_*.bin
    std::string baseline_type = "auto"; // "auto" | "bf16" | "f16" | "f32" | "q8_0"
    int         layer_band_size = 8;

    std::vector<quant_advisor_corpus_file> imatrix_corpora;
    int32_t                                imatrix_ctx = 512;
    std::string                            long_imatrix_path;
    int32_t                                long_ctx    = 4096;
    int                                    long_imatrix_chunks = 25;

    std::vector<quant_advisor_corpus_file> probe_corpora;
    int32_t                                probe_ctx   = 512;
    std::vector<quant_advisor_corpus_file> val_corpora;
    int32_t                                val_ctx     = 512;
    std::vector<quant_advisor_corpus_file> val_long_corpora;
    int32_t                                val_long_ctx = 4096;

    int32_t n_gpu_layers    = 999;
    llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER;
    int     n_threads       = 0;
    int     n_quant_threads = 0;
    int     pack_chunks     = 0;     // 0 = auto-size to fit free VRAM; >1 explicit pack count
    bool    op_offload      = true;
    bool    parse_special   = false;
    bool    force_rerun     = false;
    double  ram_reserve_gib = 16.0;
    double  vram_reserve_gib = 4.0;
    quant_advisor_source_options source_opts;
};

bool quant_advisor_run_baseline(const quant_advisor_baseline_options & opts, std::string & err);

// Unified single-load calibration: loads the model ONCE into VRAM (including MTP),
// collects all domain + long_ctx imatrices, blends them in memory, captures ref_probe.bin
// using the exact same eval context/pack (0.000000 base KLD floor), and immediately runs
// Sim D sensitivity probing + KV sweep + MTP sweep with zero model reload.
struct quant_advisor_calibrate_options {
    quant_advisor_baseline_options baseline;
    quant_advisor_profile_options  profile;
    double                         long_imatrix_weight = 1.0; // weight of long_ctx.imatrix in balanced blend
    std::string                    blended_imatrix_name = "imatrix_balanced.gguf";
};

bool quant_advisor_calibrate(const quant_advisor_calibrate_options & opts,
                             quant_advisor_sensitivity & out,
                             std::string & err);

// Read-only whole-model GGUF evaluation against saved reference logits or a reference GGUF
struct quant_advisor_eval_gguf_options {
    std::string model_path;
    std::string ref_model_path;
    std::string save_ref_logits_path;
    std::string load_ref_logits_path;
    std::vector<quant_advisor_corpus_file> corpora;
    int32_t   n_ctx         = 512;
    int32_t   n_batch       = 512;
    int32_t   n_gpu_layers  = -1;
    llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER;
    int       n_threads     = 0;
    int       pack_chunks   = 1;
    bool      op_offload    = true;
    ggml_type type_k        = GGML_TYPE_F16;
    ggml_type type_v        = GGML_TYPE_F16;
    bool      parse_special = false;
    std::vector<std::string> tensor_buft_overrides;
};

bool quant_advisor_eval_gguf(const quant_advisor_eval_gguf_options & opts,
                             quant_advisor_metrics & out,
                             std::string & err);
