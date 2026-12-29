#pragma once

// search over allocations
//
// a memory model is built from a few probes up front (context per layer, compute of layer-running and store-only cards, prompt offload copy slots, scratch).
// for every key (ubatch, slots, drafting) a mixed-integer program places every layer's home and every movable tensor group jointly, then finalists are polished and probed through the real loader.

#include "allocation.h"
#include "cost.h"
#include "inventory.h"
#include "probe.h"

#include <string>
#include <vector>

struct fit_advisor_search_options {
    std::vector<uint32_t> ubatch_options = { 512, 1024, 2048 };
    uint32_t n_ctx      = 0;     // 0 = model default
    uint32_t max_slots  = 1;     // from the workload's concurrency
    int8_t base_flash_attn    = -1;   // the user's -fa
    bool   base_no_kv_offload = false;
    // tie-break towards contiguous, whole-layer layouts: each -old range and away tensor group adds this fraction of request time
    double layout_bias = 5e-4;
    uint32_t n_finalists = 3;    // keys (ubatch, slots, drafting) that go through polish and the real probe
    // On MoE models, keep small per-layer dense tensors attached to their layer home in the MILP by default
    // (10x fewer binary vars -> faster optimal HiGHS solves); set true to allow moving every >=1 MiB tensor in MILP.
    bool fine_tensor_placement = false;
};

struct fit_advisor_search_result {
    bool ok = false;
    std::string name;
    fit_advisor_allocation alloc;
    fit_advisor_candidate  cand;
    fit_advisor_projection proj;
    fit_advisor_cost       cost;
    fit_advisor_workload   wl;      // the workload with the chosen ubatch
    int n_probes = 0;
    int n_cells  = 0;
    int n_solves = 0;
    double seed_request_us = 0;    // the best DP seed, for reporting what annealing added
};

fit_advisor_search_result fit_advisor_search(const fit_advisor_inventory & inv, fit_advisor_probe & probe,
                                             const std::vector<std::string> & device_bufts,
                                             const fit_advisor_graph_profile & gp,
                                             const std::vector<fit_advisor_cost_device> & cost_devs,
                                             const fit_advisor_pair_table & pairs,
                                             const fit_advisor_workload & wl_base,
                                             const fit_advisor_search_options & opts);
