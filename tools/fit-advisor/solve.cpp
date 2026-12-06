#include "solve.h"

#include "log.h"

#include <algorithm>
#include <cmath>
#include <map>

#include "Highs.h"

namespace {

constexpr int64_t UNIT = 1024 * 1024;

} // namespace

fit_advisor_solve_result fit_advisor_solve_placement(const fit_advisor_solve_input & in) {
    fit_advisor_solve_result r;
    if (!in.inv || !in.gp || !in.devices || !in.pairs || !in.wl || !in.device_bufts) {
        r.error = "missing inputs";
        return r;
    }
    const fit_advisor_inventory & inv = *in.inv;
    const fit_advisor_graph_profile & gp = *in.gp;
    const std::vector<fit_advisor_cost_device> & devices = *in.devices;
    const fit_advisor_workload & wl = *in.wl;
    const size_t nd = in.device_bufts->size();            // allocation devices (cards)
    const size_t nk = nd + 1;                             // placement choices: the cards, then the CPU
    const uint32_t n_layer_all = inv.n_layer + inv.n_layer_nextn;
    const uint32_t n_slots     = std::max<uint32_t>(1, in.base.n_slots);
    if (in.capacity.size() < nd || in.base.tensor_device.size() != inv.tensors.size()) {
        r.error = "capacity or base allocation of the wrong size";
        return r;
    }
    auto dev_of = [&](size_t k) -> int { return k < nd ? (int) k : fit_advisor_allocation::DEV_CPU; };

    const int64_t t0 = ggml_time_us();

    // ---- the groups come from the search; here the draft block is gathered as a unit with its own home: the MTP
    // layers with the main model's output head they share, or a separate draft model with its own head. everything
    // else that stays where the base puts it is counted per card
    const bool separate_draft = inv.draft_component() >= 0;
    auto counts = [&](size_t i) {
        return !(inv.is_draft(i) && !wl.use_mtp);
    };
    auto of_draft_block = [&](size_t i) {
        const auto & t = inv.tensors[i];
        if (t.kind == FIT_ADVISOR_TENSOR_TOKEN_EMBD) {
            return false; // the input layer stays on the CPU
        }
        return inv.is_draft(i) || (!separate_draft && (t.kind == FIT_ADVISOR_TENSOR_OUTPUT || t.kind == FIT_ADVISOR_TENSOR_GLOBAL));
    };
    const std::vector<fit_advisor_group> & groups = in.groups;
    std::vector<bool> in_group(inv.tensors.size(), false);
    for (const auto & g : groups) {
        for (const size_t i : g.idx) in_group[i] = true;
    }
    std::vector<int64_t> fixed_bytes(nd, 0); // bytes of tensors that stay where the base puts them, per card
    std::vector<size_t>  block_idx;          // the draft block's tensors
    int64_t block_bytes = 0;
    const bool move_block = in.move_draft_block && wl.use_mtp && inv.n_layer_draft() > 0;
    for (size_t i = 0; i < inv.tensors.size(); i++) {
        const auto & t = inv.tensors[i];
        if (!counts(i) || in_group[i]) {
            continue;
        }
        if (move_block && of_draft_block(i)) {
            block_idx.push_back(i);
            block_bytes += (int64_t) t.nbytes;
            continue;
        }
        const int d = in.base.tensor_device[i];
        if (d >= 0 && (size_t) d < nd) {
            fixed_bytes[d] += (int64_t) t.nbytes;
        }
    }
    // a tied head's copy of the token embedding sits with the output layer, a draft model's with the draft block
    for (uint32_t c = 0; c < inv.components.size(); c++) {
        const int64_t bytes = (int64_t) inv.tied_head_bytes(c);
        if (bytes == 0 || (c > 0 && !wl.use_mtp)) {
            continue;
        }
        if (move_block && (c > 0 || !separate_draft)) {
            block_bytes += bytes;
            continue;
        }
        const int d = in.base.layer_device(c > 0 ? inv.draft_layer_begin() : n_layer_all, n_layer_all);
        if (d >= 0 && (size_t) d < nd) {
            fixed_bytes[d] += bytes;
        }
    }
    r.n_groups = (int) groups.size();

    // ---- costs: request time of a group on each choice, plus the excursion penalty when it runs away from home
    const uint32_t batch_gen = std::max<uint32_t>(1, std::min(wl.concurrency, n_slots));
    const uint32_t n_ub      = std::max<uint32_t>(1, wl.n_ubatch);
    const double   n_pp      = std::ceil((double) wl.prompt_tokens / n_ub);
    const uint32_t depth     = wl.use_mtp && inv.n_layer_draft() > 0 ? wl.mtp_draft_n_default() : 0;
    const double   n_gen     = wl.gen_tokens / wl.tokens_per_step(depth);
    const uint32_t batch_ver = batch_gen * (1 + depth);
    auto excursion_us = [&](int home, int dev) -> double {
        // the op's activations go to the device holding the weight and back, each step; at the prompt batch a CPU
        // weight is copied to the home instead (priced in the tensor's own cost), a weight on another card is not
        if (dev == home) {
            return 0;
        }
        const double gen = fit_advisor_excursion_us(inv, devices, *in.pairs, home, dev, batch_ver) + wl.split_extra_us;
        double pp = 0;
        if (dev >= 0) {
            pp = fit_advisor_excursion_us(inv, devices, *in.pairs, home, dev, n_ub) + wl.split_extra_us;
        }
        return n_gen * gen + n_pp * pp;
    };
    std::vector<double> cost(groups.size() * nk, 0.0);
    for (size_t g = 0; g < groups.size(); g++) {
        for (size_t k = 0; k < nk; k++) {
            const int dev = dev_of(k);
            double c = 0;
            for (const size_t i : groups[g].idx) {
                c += fit_advisor_tensor_request_us(inv, gp, i, dev, devices, wl, n_slots, groups[g].home);
            }
            cost[g * nk + k] = c + excursion_us(groups[g].home, dev);
        }
    }
    // the layout bias: a flat price per group away from home, scaled to the request time of the groups at home so
    // that it only decides between layouts the cost model cannot tell apart
    double move_penalty_us = 0;
    if (in.move_penalty_frac > 0) {
        double at_home = 0;
        for (size_t g = 0; g < groups.size(); g++) {
            const int home = groups[g].home;
            if (home >= 0 && (size_t) home < nk) {
                at_home += cost[g * nk + (size_t) home];
            }
        }
        move_penalty_us = in.move_penalty_frac * at_home;
        for (size_t g = 0; g < groups.size(); g++) {
            for (size_t k = 0; k < nk; k++) {
                if (dev_of(k) != groups[g].home) {
                    cost[g * nk + k] += move_penalty_us;
                }
            }
        }
    }
    // the draft block on each card: its tensors' request time there, the draft decode's overhead on that device, and
    // the crossing from the last trunk layer's device when it differs
    std::vector<double> block_cost(nd, 0.0);
    const int last_trunk_dev = in.base.layer_device(inv.n_layer > 0 ? inv.n_layer - 1 : 0, n_layer_all);
    if (move_block) {
        for (size_t k = 0; k < nd; k++) {
            double c = 0;
            for (const size_t i : block_idx) {
                c += fit_advisor_tensor_request_us(inv, gp, i, (int) k, devices, wl, n_slots, (int) k);
            }
            c += n_gen * depth * wl.mtp_draft_extra_for((int) k, nd);
            if ((int) k != last_trunk_dev) {
                c += n_gen * (fit_advisor_hop_us(inv, devices, *in.pairs, last_trunk_dev, (int) k, batch_ver) + wl.split_extra_us)
                   + n_pp  * (fit_advisor_hop_us(inv, devices, *in.pairs, last_trunk_dev, (int) k, n_ub) + wl.split_extra_us);
            }
            if ((int) k != last_trunk_dev) {
                c += move_penalty_us;
            }
            block_cost[k] = c;
        }
    }

    // ---- the program
    const int n_x = (int) (groups.size() * nk);
    const int n_h = move_block ? (int) nd : 0;
    const int n_cols = n_x + n_h;
    r.n_vars = n_cols;
    HighsModel model;
    HighsLp & lp = model.lp_;
    lp.num_col_ = n_cols;
    lp.col_cost_.assign(n_cols, 0.0);
    lp.col_lower_.assign(n_cols, 0.0);
    lp.col_upper_.assign(n_cols, 1.0);
    lp.integrality_.assign(n_cols, HighsVarType::kInteger);
    for (int c = 0; c < n_x; c++) {
        lp.col_cost_[c] = cost[c];
    }
    for (int k = 0; k < n_h; k++) {
        lp.col_cost_[n_x + k] = block_cost[k];
    }
    // rows: one choice per group, one choice for the block, the capacity of every card. built row-wise
    std::vector<double>  row_lower, row_upper;
    std::vector<HighsInt> a_start, a_index;
    std::vector<double>  a_value;
    auto begin_row = [&](double lo, double hi) { row_lower.push_back(lo); row_upper.push_back(hi); a_start.push_back((HighsInt) a_index.size()); };
    for (size_t g = 0; g < groups.size(); g++) {
        begin_row(1.0, 1.0);
        for (size_t k = 0; k < nk; k++) {
            a_index.push_back((HighsInt) (g * nk + k));
            a_value.push_back(1.0);
        }
    }
    if (move_block) {
        begin_row(1.0, 1.0);
        for (int k = 0; k < n_h; k++) {
            a_index.push_back((HighsInt) (n_x + k));
            a_value.push_back(1.0);
        }
    }
    for (size_t d = 0; d < nd; d++) {
        const double cap = (double) (in.capacity[d] - fixed_bytes[d]) / UNIT;
        begin_row(-kHighsInf, cap);
        for (size_t g = 0; g < groups.size(); g++) {
            a_index.push_back((HighsInt) (g * nk + d));
            a_value.push_back((double) groups[g].bytes / UNIT);
        }
        if (move_block) {
            a_index.push_back((HighsInt) (n_x + d));
            a_value.push_back((double) block_bytes / UNIT);
        }
    }
    a_start.push_back((HighsInt) a_index.size());
    lp.num_row_ = (HighsInt) row_lower.size();
    lp.row_lower_ = row_lower;
    lp.row_upper_ = row_upper;
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.start_ = a_start;
    lp.a_matrix_.index_ = a_index;
    lp.a_matrix_.value_ = a_value;
    lp.sense_ = ObjSense::kMinimize;

    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs.setOptionValue("time_limit", in.time_limit_s);
    // half a percent of the modelled request time is inside the model's own accuracy; proving the last tenth of a
    // percent is what took tens of seconds per key on a large mixture of experts across four cards
    highs.setOptionValue("mip_rel_gap", 5e-3);
    if (highs.passModel(model) != HighsStatus::kOk) {
        r.error = "HiGHS rejected the model";
        return r;
    }
    if (in.seed && (int) in.seed->size() == n_cols) {
        // the previous key's solution as a starting point: neighbouring keys differ by a few layers
        HighsSolution start;
        start.col_value = *in.seed;
        start.value_valid = true;
        highs.setSolution(start);
    }
    const HighsStatus st = highs.run();
    const HighsModelStatus ms = highs.getModelStatus();
    r.t_solve_s = (ggml_time_us() - t0) * 1e-6;
    if (st == HighsStatus::kError || ms == HighsModelStatus::kInfeasible || ms == HighsModelStatus::kUnboundedOrInfeasible) {
        r.error = ms == HighsModelStatus::kInfeasible ? "no placement fits the capacities" : "HiGHS failed";
        return r;
    }
    const HighsSolution & sol = highs.getSolution();
    if (!sol.value_valid || (int) sol.col_value.size() < n_cols) {
        r.error = ms == HighsModelStatus::kTimeLimit
            ? "HiGHS returned no solution within the time limit"
            : "HiGHS returned no solution (" + highs.modelStatusToString(ms) + ")";
        return r;
    }
    r.optimal      = ms == HighsModelStatus::kOptimal;
    r.objective_us = highs.getInfo().objective_function_value;
    r.solution     = sol.col_value;

    // ---- the allocation
    r.alloc = in.base;
    for (size_t g = 0; g < groups.size(); g++) {
        size_t best = 0;
        for (size_t k = 1; k < nk; k++) {
            if (sol.col_value[g * nk + k] > sol.col_value[g * nk + best]) {
                best = k;
            }
        }
        for (const size_t i : groups[g].idx) {
            r.alloc.tensor_device[i] = dev_of(best);
        }
    }
    if (move_block) {
        size_t best = 0;
        for (size_t k = 1; k < nd; k++) {
            if (sol.col_value[n_x + k] > sol.col_value[n_x + best]) {
                best = k;
            }
        }
        for (uint32_t il = inv.draft_layer_begin(); il < inv.draft_layer_begin() + inv.n_layer_draft(); il++) {
            r.alloc = r.alloc.with_layer_home(inv, il, (int) best);
        }
        // a separate draft model leaves the main model's output layer where it is
        if (!separate_draft) {
            r.alloc = r.alloc.with_layer_home(inv, n_layer_all, (int) best);
        }
    }
    r.ok = true;
    return r;
}
