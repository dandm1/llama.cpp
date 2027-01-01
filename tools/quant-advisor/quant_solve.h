#pragma once

// Process 3: quant-advisor solve
// Pure offline Joint (device, quant_type) HiGHS MILP + outer KV/MTP search.
// Operates exclusively on portable JSON files (inventory.json + sensitivity.json + hardware_<host>.json):
// ZERO GPUs and ZERO model weights required! Can plan optimal quants for any remote computer in seconds.

#include "cost.h"
#include "schema.h"

#include <map>
#include <string>
#include <vector>

enum quant_advisor_solve_mode {
    QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED, // minimize quality cost subject to gen_tps >= min_gen_tps (or t_req <= max_req)
    QUANT_ADVISOR_MODE_MIN_TIME_FOR_KLD,  // minimize request time subject to total_kld <= max_kld
    QUANT_ADVISOR_MODE_WEIGHTED,          // minimize quality_cost + time_weight * t_request_s
    QUANT_ADVISOR_MODE_ELASTIC,           // dimensionless relative KLD + separate gen/pp elasticities + soft ReLUs + headroom + GPU exclusion
};

struct quant_advisor_solve_options {
    std::string                   workload = "chat";
    quant_advisor_solve_mode      mode     = QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED;

    uint32_t                      n_ctx       = 8192;
    uint32_t                      n_slots     = 1;
    uint32_t                      concurrency = 0;      // 0 = same as n_slots; 1..n_slots = avg active slots (duty cycle)
    double                        slot_duty_cycle = 1.0; // used when concurrency == 0 (e.g. 0.5 -> half of n_slots active)
    std::vector<uint32_t>         ubatch_opts   = { 512, 2048, 4096 };
    bool                          allow_mtp     = true;
    uint32_t                      max_mtp_depth = 5;    // max speculative draft depth d=1..max_mtp_depth to evaluate
    uint32_t                      pin_mtp_depth = 0;    // 0 = auto (collapsed optimal depths), >0 = pin exact depth
    std::string                   pin_mtp_type;         // empty = auto, else e.g. "q4_K"
    std::vector<ggml_type>        ladder;     // empty = v1 default ladder
    std::vector<std::pair<ggml_type, ggml_type>> kv_opts = {
        { GGML_TYPE_F16,  GGML_TYPE_F16  },
        { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 },
    };

    // Adjustable Quality <-> Speed & Domain weights
    double                        min_gen_tps    = 0.0;  // 0 = unconstrained (max quality that fits!)
    double                        max_request_s  = 0.0;  // optional alternative to min_gen_tps
    double                        max_kld        = 0.05; // used in MIN_TIME_FOR_KLD mode
    double                        time_weight    = 0.0;  // used in WEIGHTED mode
    std::map<std::string, double> corpus_weights;        // e.g. {"poetry": 2.0, "literature": 2.0, "code": 0.5}

    // Elastic multi-objective & soft ReLU guideline controls (QUANT_ADVISOR_MODE_ELASTIC)
    double                        e_gen                 = 0.20;  // relative KLD elasticity for gen speed (% rel KLD per % gen time)
    double                        e_pp                  = 0.05;  // relative KLD elasticity for prompt speed (% rel KLD per % pp time)
    double                        target_gen_tps        = 0.0;   // soft ReLU guideline gen tok/s (0 = none)
    double                        target_pp_tps         = 0.0;   // soft ReLU guideline pp tok/s (0 = none)
    bool                          hard_speed_floor      = false; // true = also enforce target_gen_tps as strict hard floor
    double                        soft_speed_knee       = 0.15;  // 2nd ReLU hinge at (1 + knee) * target time
    double                        beta_slow_1           = 0.15;  // gentle ReLU slope for 0..knee below target
    double                        beta_slow_2           = 1.50;  // steeper ReLU slope beyond knee below target
    double                        vram_headroom_frac    = 0.94;  // soft VRAM headroom ReLU threshold per GPU (1.0 disables)
    double                        vram_headroom_penalty = 0.04;  // dimensionless rel-KLD penalty going 94% -> 100% per GPU
    double                        free_gpu_bonus        = 0.0;   // dimensionless rel-KLD bonus for leaving an entire GPU at 0 MiB
    double                        max_band_kld_thresh   = 0.0;   // optional per-band max KLD ceiling ReLU (0 = off, e.g. 0.06)
    double                        max_band_kld_penalty  = 0.50;  // slope above max_band_kld_thresh
    double                        kld_scale_override    = 0.0;   // 0 = auto (max(0.025, estimated feasible KLD floor))

    // Soft-gate hinge penalties (slack variables s_m >= 0 added linearly to HiGHS objective)
    // Calibrated ~10x gentler than legacy defaults so mean_kld drives quant allocation without tail outliers.
    double                        p95_kld_threshold   = 0.45;
    double                        p95_kld_penalty     = 0.05;
    double                        top1_drop_threshold = 0.25;
    double                        top1_drop_penalty   = 0.15;

    // Role minimum quant floors (e.g. {"attn": "q6_K", "output": "q6_K", "ffn_exps_down": "q3_K"})
    std::map<std::string, std::string> role_min_quant;

    // Runtime compatibility controls
    bool                          mainline_compat         = false; // strict mainline llama.cpp compat (no -old, no per-dev op-offload, no --load-mode)
    bool                          allow_old               = true;  // allow --override-layer-device (false enforces contiguous layer homes)
    bool                          allow_per_dev_op_offload = true; // allow comma-separated --op-offload-min-batch
    bool                          allow_load_mode         = true;  // allow --load-mode (false emits --no-mmap instead)

    // Optional Trust-Region constraint: limit how many groups may change from prev_group_types
    std::map<std::string, std::string> prev_group_types;
    int                           max_group_changes = 0; // 0 = disabled

    // Optional explicit anchor override (empty = auto-pick closest to feasible bpw)
    std::string                   anchor_name;
    double                        time_limit_s = 30.0;
    double                        mip_rel_gap  = 2e-3;

    // Hosting coexistence constraints (play nicely with other processes / shared workstations)
    std::vector<std::string>      allowed_gpus;          // empty = all GPUs; e.g. {"0","1"} or {"CUDA0","CUDA2"} or {"none"}
    bool                          gpu_only         = false; // true = disallow CPU offload for all compute layers & KV (only token_embd/PLE may reside on CPU)
    bool                          ple_mmap         = false; // true = treat CPU-pinned per_layer_token_embd (Engram/PLE) as lazy NVMe-mmap (128 MiB RAM working set)
    double                        reserve_ram_gib  = 0.0; // extra CPU RAM (GiB) kept strictly free for OS / other processes
    double                        reserve_vram_gib = 0.0; // extra per-GPU VRAM (GiB) kept free (e.g. for display / desktop apps)
    std::map<std::string, double> per_gpu_reserve_gib;    // per-card extra VRAM reserve (e.g. {"CUDA0": 6.0})

    // For emitted CLI commands
    std::string                   source_gguf_hint = "model-q8_0.gguf";
    std::string                   imatrix_hint     = "imatrix-blended.gguf";
    std::string                   output_gguf_hint = "model-custom.gguf";
};

struct quant_advisor_solve_result {
    bool                 ok = false;
    std::string          error;
    quant_advisor_recipe recipe;
    double               solve_time_s = 0.0;
    bool                 optimal      = false;
    double               slack_p95    = 0.0;
    double               slack_top1   = 0.0;
    double               pred_obj     = 0.0;
    int                  gpus_used    = 0;
};

// Apply a named elasticity preset ("max-quality" | "quality" | "balanced" | "fast" | "max-speed")
bool quant_advisor_apply_solve_preset(const std::string & preset, quant_advisor_solve_options & opts);

// Load structured JSON solve options (used by --solve-config and the Quant Studio UI backend)
bool quant_advisor_load_solve_config(const std::string & path, quant_advisor_solve_options & opts, std::string & err);

// Solve a single point on the Quality <-> Speed curve
quant_advisor_solve_result quant_advisor_solve(const quant_advisor_inventory & inv,
                                               const quant_advisor_sensitivity & sens,
                                               const quant_advisor_hardware & hw,
                                               const quant_advisor_solve_options & opts);

// Sweep N Pareto points from max-quality to max-speed for the target hardware
std::vector<quant_advisor_solve_result> quant_advisor_solve_pareto(const quant_advisor_inventory & inv,
                                                                   const quant_advisor_sensitivity & sens,
                                                                   const quant_advisor_hardware & hw,
                                                                   const quant_advisor_solve_options & opts,
                                                                   int n_points = 8);

// Helper: populate recipe.tensor_types, quantize_cmd, and server_ini from group_types + placement
void quant_advisor_format_recipe_outputs(const quant_advisor_inventory & inv,
                                         const quant_advisor_hardware & hw,
                                         const quant_advisor_solve_options & opts,
                                         quant_advisor_recipe & recipe);
