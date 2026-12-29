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
