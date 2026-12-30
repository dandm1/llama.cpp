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
};

struct quant_advisor_solve_options {
    std::string                   workload = "chat";
    quant_advisor_solve_mode      mode     = QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED;

    uint32_t                      n_ctx       = 8192;
    uint32_t                      n_slots     = 1;
    std::vector<uint32_t>         ubatch_opts   = { 512, 2048, 4096 };
    bool                          allow_mtp     = true;
    uint32_t                      max_mtp_depth = 5;    // max speculative draft depth d=1..max_mtp_depth to evaluate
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

    // Soft-gate hinge penalties (slack variables s_m >= 0 added linearly to HiGHS objective)
    // Calibrated as collapse guardrails so mean_kld drives quant allocation rather than noisy additive top1_drop.
    double                        p95_kld_threshold   = 0.30;
    double                        p95_kld_penalty     = 1.0;
    double                        top1_drop_threshold = 0.18;
    double                        top1_drop_penalty   = 1.0;

    // Optional Trust-Region constraint: limit how many groups may change from prev_group_types
    std::map<std::string, std::string> prev_group_types;
    int                           max_group_changes = 0; // 0 = disabled

    // Optional explicit anchor override (empty = auto-pick closest to feasible bpw)
    std::string                   anchor_name;
    double                        time_limit_s = 30.0;

    // Hosting coexistence constraints (play nicely with other processes / shared workstations)
    std::vector<std::string>      allowed_gpus;          // empty = all GPUs; e.g. {"0","1"} or {"CUDA0","CUDA2"} or {"none"}
    bool                          gpu_only         = false; // true = disallow CPU offload for all compute layers & KV (only token_embd/PLE may reside on CPU)
    double                        reserve_ram_gib  = 0.0; // extra CPU RAM (GiB) kept strictly free for OS / other processes
    double                        reserve_vram_gib = 0.0; // extra per-GPU VRAM (GiB) kept free (e.g. for display / desktop apps)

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
};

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
