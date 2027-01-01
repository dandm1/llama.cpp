#pragma once

// exact placement for one search key: a mixed-integer program chooses every layer's home device and every movable tensor group's device jointly under per-device memory budgets.
// the objective sums fixed-tensor, KV-attention and op-overhead costs per layer home, hop and split penalties on layer crossings, and execution plus excursion costs on movable groups.

#include "allocation.h"
#include "cost.h"

#include <cstdint>
#include <string>
#include <vector>

// a movable unit: the expert tensors of a layer together, or one large measured tensor; layer is its home layer
struct fit_advisor_group {
    std::vector<size_t> idx;
    size_t   bytes            = 0;
    size_t   max_tensor_bytes = 0;
    uint32_t layer            = 0;
};

struct fit_advisor_solve_input {
    const fit_advisor_inventory                * inv          = nullptr;
    const fit_advisor_graph_profile            * gp           = nullptr;
    const std::vector<fit_advisor_cost_device> * devices      = nullptr; // allocation devices, the CPU last
    const fit_advisor_pair_table               * pairs        = nullptr;
    const fit_advisor_workload                 * wl           = nullptr;
    const std::vector<std::string>             * device_bufts = nullptr;

    fit_advisor_allocation         base;   // flags, ubatch, slots, drafting; every tensor starts at its layer's home
    std::vector<fit_advisor_group> groups; // what may move away from its layer via -ot

    // per allocation device: bytes available for (model weights + context + compute), and compute buffer terms
    std::vector<int64_t> budget;
    std::vector<int64_t> compute_layers;
    std::vector<int64_t> compute_copies;
    std::vector<int64_t> compute_store;
    std::vector<int64_t> copies_ref_bytes;
    int64_t  ctx_per_layer       = 0;
    int64_t  ctx_per_draft_layer = 0;
    uint32_t n_ctx_train         = 0;

    double time_limit_s      = 30;
    // tie-break towards contiguous, whole-layer layouts: fraction of reference home request time added per boundary crossing and away group
    double move_penalty_frac = 0;
    const std::vector<int> * seed_block_homes = nullptr;
    const std::vector<int> * seed_group_devs  = nullptr;
};

struct fit_advisor_solve_result {
    bool        ok = false;
    std::string error;
    fit_advisor_allocation alloc;
    double objective_us = 0; // the program's objective at the solution, request microseconds
    int    n_blocks     = 0;
    int    n_groups     = 0;
    int    n_vars       = 0;
    double t_solve_s    = 0;
    bool   optimal      = false; // false: a feasible solution within the time limit, not proven optimal
    std::vector<int> block_homes;
    std::vector<int> group_devs;
};

fit_advisor_solve_result fit_advisor_solve_placement(const fit_advisor_solve_input & in);

// ---- Unified Joint Placement + Quantization MILP ----
// Pure fit-advisor is the special case where every quant unit has options.size() == 1.
// In quant-advisor mode, each layer's sub-units (attn, ffn, ffn_exps_gu, ffn_exps_down, global, mtp)
// pick (device, quant_type) jointly under the exact same fit-advisor cost model, PCIe pair table,
// exec_count multiplicity, scratch_layers/scratch_store budgets, and MTP acceptance curves.

struct fit_advisor_quant_option {
    ggml_type type         = GGML_TYPE_F16;
    size_t    bytes        = 0;
    double    mean_kld     = 0.0;
    double    p95_kld      = 0.0;
    double    top1_drop    = 0.0;
    double    extra_cost   = 0.0; // optional per-option KLD-equivalent penalty (e.g. per-band KLD ceiling ReLU)
    bool      changed_prev = false; // differs from previous recipe (for trust-region step cap)
};

// A movable placement unit (e.g. one layer's atomic ffn_exps stack, or standalone token_embd)
struct fit_advisor_placement_unit {
    uint32_t layer          = 0;
    int      home_block     = -1;    // >= 0: home block index; < 0: global unit (no layer home excursion)
    bool     allow_cpu_only = false; // true for token_embd/PLE GET_ROWS allowed on CPU even under gpu_only
    bool     force_cpu_only = false; // true for CPU-pinned Engram/PLE tables (never placed on GPU)
    size_t   max_bytes_ref  = 0;     // reference max tensor bytes for copy_share sizing
    size_t   act_bytes_ver  = 0;     // activation bytes moved on excursion during verification/gen
    size_t   act_bytes_pp   = 0;     // activation bytes moved on excursion during prefill
};

// A quantizable unit coupled to either a placement unit (placement_unit >= 0) or a home block (block_idx >= 0)
struct fit_advisor_quant_unit {
    std::string id;                    // e.g. "L26_ffn_exps_gu" or "G_output"
    std::string parent_group_id;       // band id for backward-compatible reporting
    std::vector<size_t> tensor_idx;    // indices into inv.tensors
    int  placement_unit = -1;          // >= 0: shares device x[placement_unit, k]
    int  block_idx      = -1;          // >= 0 (when placement_unit < 0): follows home block y[block_idx, k]
    bool allow_cpu_only = false;
    bool force_cpu_only = false;
    bool is_mtp         = false;
    bool is_token_embd  = false;       // row lookup (1/n_vocab per token), not a dense matmul
    std::vector<fit_advisor_quant_option> options; // size == 1 -> fixed quant (pure fit-advisor)
};

enum fit_advisor_quant_mode {
    FIT_ADVISOR_QMODE_MIN_KLD_FOR_SPEED = 0, // minimize KLD + slacks subject to gen_tps >= min_gen_tps / req_s <= max_request_s
    FIT_ADVISOR_QMODE_MIN_TIME_FOR_KLD  = 1, // minimize request time subject to total_kld <= max_kld (pure fit-advisor when |Q|==1)
    FIT_ADVISOR_QMODE_WEIGHTED          = 2, // minimize KLD + slacks + time_weight * request_s
    FIT_ADVISOR_QMODE_ELASTIC           = 3, // dimensionless relative KLD + separate gen/pp elasticities + soft ReLUs + headroom + GPU exclusion
};

struct fit_advisor_quant_solve_input {
    const fit_advisor_inventory                * inv          = nullptr;
    const fit_advisor_graph_profile            * gp           = nullptr;
    const std::vector<fit_advisor_cost_device> * devices      = nullptr; // allocation GPUs (0..nd-1), CPU at index nd
    const fit_advisor_pair_table               * pairs        = nullptr;
    const fit_advisor_workload                 * wl           = nullptr;
    const std::vector<std::string>             * device_bufts = nullptr; // GPU bufts only (size == nd)

    fit_advisor_allocation                base;
    std::vector<fit_advisor_placement_unit> placement_units;
    std::vector<fit_advisor_quant_unit>     quant_units;

    // Per-GPU memory model (size == nd): budget = free - margin - safety_pad; compute_* already includes scratch_*
    std::vector<int64_t> budget;
    std::vector<int64_t> compute_layers;
    std::vector<int64_t> compute_copies;
    std::vector<int64_t> compute_store;
    std::vector<int64_t> copies_ref_bytes;
    int64_t  host_budget         = -1;    // < 0 = unlimited; >= 0 = max CPU RAM bytes for weights + host KV (0 = zero room)
    bool     has_cpu             = true;  // false when hardware profile has GPUs only
    bool     gpu_only            = false; // disallow CPU for compute layers & KV (except allow_cpu_only units)
    int64_t  ctx_per_layer       = 0;
    int64_t  ctx_per_draft_layer = 0;
    int64_t  ctx_fixed_bytes     = 0;     // e.g. SSM/recurrent fixed state shared across layer-holding GPUs
    uint32_t n_ctx_train         = 0;
    bool     mem_profile_exact   = false; // true when ctx_per_layer came from no_alloc mem_profile (already includes loop sharing)

    // Objective & constraints
    fit_advisor_quant_mode mode = FIT_ADVISOR_QMODE_MIN_KLD_FOR_SPEED;
    double min_gen_tps          = 0.0;
    double max_request_s        = 0.0;
    double max_kld              = 0.05;
    double time_weight          = 0.0;
    double base_kld             = 0.0;
    double base_p95             = 0.0;
    double base_top1            = 0.0;
    double p95_kld_threshold    = 0.45;
    double p95_kld_penalty      = 0.05;
    double top1_drop_threshold  = 0.25;
    double top1_drop_penalty    = 0.15;
    int    max_unit_changes     = 0;      // trust-region cap on changed quant units (0 = disabled)

    // Elastic multi-objective & soft ReLU guideline controls (FIT_ADVISOR_QMODE_ELASTIC)
    double e_gen                  = 0.20;  // relative KLD elasticity for gen speed (% rel KLD per % gen time)
    double e_pp                   = 0.05;  // relative KLD elasticity for prompt speed (% rel KLD per % pp time)
    double kld_scale              = 0.0;   // 0 = auto (max(0.025, estimated floor))
    double ref_gen_us_per_tok     = 0.0;   // 0 = auto (analytic GPU baseline gen us/tok)
    double ref_pp_us_per_tok      = 0.0;   // 0 = auto (analytic GPU baseline pp us/tok)
    double target_gen_tps         = 0.0;   // soft ReLU guideline gen tok/s (0 = none)
    double target_pp_tps          = 0.0;   // soft ReLU guideline pp tok/s (0 = none)
    bool   hard_speed_floor       = false; // true = enforce target_gen_tps as strict hard inequality too
    double soft_speed_knee        = 0.15;  // 2nd ReLU hinge at (1 + knee) * target_time
    double beta_slow_1            = 0.15;  // gentle ReLU slope for 0..knee below target
    double beta_slow_2            = 1.50;  // steeper ReLU slope beyond knee below target
    double vram_headroom_frac     = 0.94;  // soft VRAM headroom ReLU threshold per GPU (1.0 disables)
    double vram_headroom_penalty  = 0.04;  // dimensionless rel-KLD penalty going from headroom_frac -> 100% per GPU
    double free_gpu_bonus         = 0.0;   // dimensionless rel-KLD benefit for leaving an entire GPU completely empty (0 MiB)
    bool   contiguous_layer_homes = false; // true = monotonic GPU indices across layer homes (mainline llama.cpp: no -old!)

    double time_limit_s         = 30.0;
    double mip_rel_gap          = 2e-3;
    double move_penalty_frac    = 5e-4;
    int    threads              = 0;     // 0 = HiGHS default; 1 = single-threaded (safe for outer parallel workers)
};

struct fit_advisor_quant_solve_result {
    bool        ok = false;
    std::string error;
    fit_advisor_allocation alloc;
    std::vector<int>       block_homes;
    std::vector<int>       unit_devices;       // chosen device per quant_unit (0..nd-1 or DEV_CPU)
    std::vector<int>       unit_option_idx;    // chosen option index per quant_unit
    std::vector<ggml_type> unit_types;         // chosen ggml_type per quant_unit

    double t_solve_s       = 0.0;
    bool   optimal         = false;
    double slack_p95       = 0.0;
    double slack_top1      = 0.0;
    size_t total_bytes     = 0;
    size_t host_bytes      = 0;
    double pred_kld        = 0.0;
    double pred_p95        = 0.0;
    double pred_top1       = 0.0;
    double pred_req_us     = 0.0;
    double pred_gen_step_us = 0.0;
    double pred_gen_tps    = 0.0;
    double pred_prompt_tps = 0.0;
    double pred_obj        = 0.0;
    int    gpus_used       = 0;
    std::vector<size_t> gpu_used_bytes;
};

fit_advisor_quant_solve_result fit_advisor_solve_quant_placement(const fit_advisor_quant_solve_input & in);
