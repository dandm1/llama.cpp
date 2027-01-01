#include "solve.h"

#include "log.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "Highs.h"

namespace {

constexpr int64_t UNIT = 1024 * 1024;

fit_advisor_tensor_use use_at_batch(const fit_advisor_graph_profile & gp, size_t tensor_idx, uint32_t batch) {
    if (batch <= 4) {
        return tensor_idx < gp.use_tg.size() ? gp.use_tg[tensor_idx] : fit_advisor_tensor_use{};
    }
    fit_advisor_tensor_use u = tensor_idx < gp.use_pp.size() ? gp.use_pp[tensor_idx] : fit_advisor_tensor_use{};
    if (gp.n_batch_pp > 0 && batch < gp.n_batch_pp) {
        u.act_bytes = (size_t) ((double) u.act_bytes * batch / gp.n_batch_pp);
    }
    return u;
}

// activation bytes moved out on the first op and back on the last op of a group's excursion at a batch size
size_t group_act_ends_bytes(const fit_advisor_graph_profile & gp, const fit_advisor_group & g, uint32_t batch) {
    int first_node = -1, last_node = -1;
    size_t first_bytes = 0, last_bytes = 0;
    for (const size_t i : g.idx) {
        const fit_advisor_tensor_use u = use_at_batch(gp, i, batch);
        if (u.op == 0) {
            continue;
        }
        if (first_node < 0 || u.node_idx < first_node) {
            first_node  = u.node_idx;
            first_bytes = u.act_bytes;
        }
        if (last_node < 0 || u.node_idx > last_node) {
            last_node  = u.node_idx;
            last_bytes = u.act_bytes;
        }
    }
    return first_bytes + last_bytes;
}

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
    const size_t nd = in.device_bufts->size(); // allocation devices (cards)
    const size_t nk = nd + 1;                  // placement choices: the cards, then the CPU
    const uint32_t n_layer_all = inv.n_layer + inv.n_layer_nextn;
    const uint32_t n_slots     = std::max<uint32_t>(1, in.base.n_slots);
    if (nd == 0 || devices.size() < nk || in.budget.size() < nd ||
        in.compute_layers.size() < nd || in.compute_copies.size() < nd ||
        in.compute_store.size() < nd || in.copies_ref_bytes.size() < nd ||
        in.base.tensor_device.size() != inv.tensors.size()) {
        r.error = "inputs or base allocation of the wrong size";
        return r;
    }
    auto dev_of    = [&](size_t k)  -> int    { return k < nd ? (int) k : fit_advisor_allocation::DEV_CPU; };
    auto choice_of = [&](int dev)   -> size_t { return dev >= 0 && (size_t) dev < nd ? (size_t) dev : nd; };

    const int64_t t0 = ggml_time_us();

    // home blocks: every trunk layer chooses its own home; the output head (with any in-file MTP layers) ends the trunk chain; a separate draft model forms its own block (-devd)
    const bool separate_draft = inv.draft_component() >= 0;
    const bool active_draft   = wl.use_mtp && inv.n_layer_draft() > 0;
    const size_t n_layers_total = active_draft ? std::max<size_t>((size_t) n_layer_all + 1, inv.layers.size()) : (size_t) n_layer_all + 1;

    struct home_block {
        std::vector<uint32_t> layers;
        std::vector<size_t>   tensors;
        int64_t fixed_weight_bytes = 0;
        int64_t ctx_bytes          = 0;
        bool    runs_layer         = false; // counts towards per[d] in the memory model (holds a context layer)
        bool    has_draft_begin    = false;
    };
    std::vector<home_block> blocks;
    std::vector<int> block_of_layer(n_layers_total, -1);

    for (uint32_t il = 0; il < inv.n_layer; il++) {
        home_block b;
        b.layers     = { il };
        b.ctx_bytes  = in.base.no_kv_offload ? 0 : in.ctx_per_layer;
        b.runs_layer = true;
        block_of_layer[il] = (int) blocks.size();
        blocks.push_back(std::move(b));
    }
    if (!separate_draft) {
        home_block b;
        for (uint32_t il = inv.n_layer; il <= n_layer_all; il++) {
            b.layers.push_back(il);
            block_of_layer[il] = (int) blocks.size();
        }
        if (active_draft) {
            b.ctx_bytes       = in.base.no_kv_offload ? 0 : (int64_t) inv.n_layer_draft() * in.ctx_per_layer;
            b.runs_layer      = !inv.draft_shares_kv();
            b.has_draft_begin = true;
        }
        blocks.push_back(std::move(b));
    } else {
        home_block bo;
        for (uint32_t il = inv.n_layer; il <= n_layer_all; il++) {
            if (active_draft && inv.is_draft_layer(il)) {
                continue;
            }
            bo.layers.push_back(il);
            block_of_layer[il] = (int) blocks.size();
        }
        blocks.push_back(std::move(bo));
        if (active_draft) {
            home_block bd;
            for (uint32_t il = inv.draft_layer_begin(); il < inv.draft_layer_begin() + inv.n_layer_draft(); il++) {
                bd.layers.push_back(il);
                if (il < block_of_layer.size()) {
                    block_of_layer[il] = (int) blocks.size();
                }
            }
            bd.ctx_bytes       = (in.base.no_kv_offload || inv.draft_shares_kv()) ? 0 : (int64_t) inv.n_layer_draft() * in.ctx_per_draft_layer;
            bd.runs_layer      = !inv.draft_shares_kv();
            bd.has_draft_begin = true;
            blocks.push_back(std::move(bd));
        }
    }
    const size_t n_chain = (size_t) inv.n_layer + 1; // 0 .. inv.n_layer - 1 followed by the main output block
    const size_t nb      = blocks.size();
    const size_t nt      = n_chain > 1 ? n_chain - 1 : 0;

    auto counts = [&](size_t i) {
        return !(inv.is_draft(i) && !wl.use_mtp);
    };
    const std::vector<fit_advisor_group> & groups = in.groups;
    const size_t ng = groups.size();
    std::vector<bool> in_group(inv.tensors.size(), false);
    std::vector<size_t> group_block(ng, 0);
    for (size_t g = 0; g < ng; g++) {
        const int b = groups[g].layer < block_of_layer.size() ? block_of_layer[groups[g].layer] : -1;
        if (b < 0) {
            r.error = "group refers to an unplaced layer";
            return r;
        }
        group_block[g] = (size_t) b;
        for (const size_t i : groups[g].idx) {
            in_group[i] = true;
        }
    }

    for (size_t i = 0; i < inv.tensors.size(); i++) {
        const auto & t = inv.tensors[i];
        if (!counts(i) || in_group[i] || t.kind == FIT_ADVISOR_TENSOR_TOKEN_EMBD) {
            continue;
        }
        const uint32_t hl = inv.home_layer(i);
        const int b = hl < block_of_layer.size() ? block_of_layer[hl] : -1;
        if (b >= 0) {
            blocks[b].fixed_weight_bytes += (int64_t) t.nbytes;
            blocks[b].tensors.push_back(i);
        }
    }
    for (uint32_t c = 0; c < inv.components.size(); c++) {
        const int64_t bytes = (int64_t) inv.tied_head_bytes(c);
        if (bytes == 0 || (c > 0 && !wl.use_mtp)) {
            continue;
        }
        const uint32_t hl = c > 0 ? inv.draft_layer_begin() : n_layer_all;
        const int b = hl < block_of_layer.size() ? block_of_layer[hl] : -1;
        if (b >= 0) {
            blocks[b].fixed_weight_bytes += bytes;
        }
    }
    r.n_blocks = (int) nb;
    r.n_groups = (int) ng;

    // costs of home blocks (fixed weights, KV attention, per-node op overhead, draft decode extra), chain transitions, and movable groups
    const uint32_t batch_gen = std::max<uint32_t>(1, std::min(wl.concurrency, n_slots));
    const uint32_t n_ub      = std::max<uint32_t>(1, wl.n_ubatch);
    const double   n_pp      = std::ceil((double) wl.prompt_tokens / n_ub);
    uint32_t       depth     = active_draft ? wl.mtp_draft_n_default() : 0;
    if (inv.draft_depth_max() > 0) {
        depth = std::min(depth, inv.draft_depth_max());
    }
    const double   n_gen       = wl.gen_tokens / wl.tokens_per_step(depth);
    const uint32_t batch_ver   = batch_gen * (1 + depth);
    const uint32_t n_ctx_total = in.base.n_ctx > 0 ? in.base.n_ctx : in.n_ctx_train;
    const uint32_t n_ctx_slot  = std::max<uint32_t>(1, n_ctx_total / n_slots);
    const double   fill_frac   = std::min(1.0, (wl.prompt_tokens + wl.gen_tokens / 2.0) / n_ctx_slot);
    const double   active_frac = (double) batch_gen / n_slots;
    const double   dft_runs    = (inv.draft_is_block() ? 1.0 : (double) depth) + (inv.draft_follows_target() ? 1.0 : 0.0);

    auto ops_of = [&](uint32_t il, uint32_t batch) -> uint32_t {
        const bool pp = batch > 4;
        if (il == n_layer_all) {
            return pp ? gp.ops_global_pp : gp.ops_global_tg;
        }
        const auto & v = pp ? gp.ops_per_layer_pp : gp.ops_per_layer_tg;
        return il < v.size() ? v[il] : 0u;
    };

    std::vector<double> block_cost(nb * nk, 0.0);
    for (size_t b = 0; b < nb; b++) {
        for (size_t h = 0; h < nk; h++) {
            const int dev = dev_of(h);
            double c = 0;
            for (const size_t i : blocks[b].tensors) {
                c += fit_advisor_tensor_request_us(inv, gp, i, dev, devices, wl, n_slots, dev);
            }
            if (!in.base.no_kv_offload && blocks[b].ctx_bytes > 0) {
                const double rate = fit_advisor_device_attn_rate(devices[h].meas, in.base.flash_attn);
                if (rate > 0) {
                    const double a_step = (double) blocks[b].ctx_bytes * fill_frac * active_frac / rate * 1e6;
                    const double a_pp   = a_step * n_ub * (wl.prompt_tokens / 2.0) / std::max(1.0, fill_frac * n_ctx_slot);
                    if (b < inv.n_layer) {
                        double gen_mul = 1.0;
                        if (active_draft && inv.draft_shares_kv()) {
                            gen_mul += (inv.draft_is_block() ? 1.0 : (double) depth) *
                                       ((double) inv.n_layer_draft() / std::max<uint32_t>(1, inv.n_layer));
                        }
                        c += n_gen * gen_mul * a_step + n_pp * a_pp;
                    } else if (active_draft && !inv.draft_shares_kv()) {
                        c += n_gen * dft_runs * a_step + n_pp * a_pp;
                    }
                }
            }
            const double op_ovh = devices[h].meas ? devices[h].meas->op_overhead_us : 0.0;
            if (op_ovh > 0) {
                for (const uint32_t il : blocks[b].layers) {
                    if (il != n_layer_all && inv.is_draft_layer(il)) {
                        if (active_draft) {
                            const double g_ops = (inv.draft_is_block() ? (double) ops_of(il, batch_ver) : (double) depth * ops_of(il, batch_gen))
                                               + (inv.draft_follows_target() ? (double) ops_of(il, batch_ver) : 0.0);
                            const double p_ops = inv.draft_shares_kv() ? 0.0 : n_pp * ops_of(il, n_ub);
                            c += (n_gen * g_ops + p_ops) * op_ovh;
                        }
                    } else {
                        c += (n_gen * ops_of(il, batch_ver) + n_pp * ops_of(il, n_ub)) * op_ovh;
                    }
                }
            }
            if (active_draft && blocks[b].has_draft_begin) {
                c += n_gen * (inv.draft_is_block() ? 1.0 : (double) depth) * wl.mtp_draft_extra_for(dev, nd);
            }
            block_cost[b * nk + h] = c;
        }
    }

    std::vector<size_t> act_ver(ng, 0), act_pp(ng, 0);
    for (size_t g = 0; g < ng; g++) {
        act_ver[g] = group_act_ends_bytes(gp, groups[g], batch_ver);
        act_pp[g]  = group_act_ends_bytes(gp, groups[g], n_ub);
    }
    auto excursion_at = [&](int home_dev, int dev, uint32_t batch, size_t act_bytes) -> double {
        int exec_dev = dev;
        if (dev == fit_advisor_allocation::DEV_CPU) {
            const int taker = fit_advisor_offload_taker(devices, batch, home_dev, &wl);
            if (taker >= 0) {
                exec_dev = taker;
            }
        }
        if (exec_dev == home_dev) {
            return 0;
        }
        double exc = fit_advisor_excursion_us(inv, devices, *in.pairs, home_dev, exec_dev, batch) + wl.split_extra_us;
        const size_t ia = choice_of(home_dev);
        const size_t ib = choice_of(exec_dev);
        if (ia < in.pairs->size() && ib < (*in.pairs)[ia].size() && (*in.pairs)[ia][ib].gb_s > 0) {
            exc += (double) act_bytes / ((*in.pairs)[ia][ib].gb_s * 1e9) * 1e6;
        }
        return exc;
    };

    std::vector<double> group_cost(ng * nk * nk, 0.0);
    for (size_t g = 0; g < ng; g++) {
        const double exec_mul = groups[g].layer < inv.layers.size()
            ? (double) std::max<uint32_t>(1u, inv.layers[groups[g].layer].exec_count) : 1.0;
        for (size_t h = 0; h < nk; h++) {
            const int home_dev = dev_of(h);
            for (size_t k = 0; k < nk; k++) {
                const int dev = dev_of(k);
                double c = 0;
                for (const size_t i : groups[g].idx) {
                    c += fit_advisor_tensor_request_us(inv, gp, i, dev, devices, wl, n_slots, home_dev);
                }
                c += exec_mul * (n_gen * excursion_at(home_dev, dev, batch_ver, act_ver[g])
                               + n_pp  * excursion_at(home_dev, dev, n_ub,      act_pp[g]));
                group_cost[(g * nk + h) * nk + k] = c;
            }
        }
    }

    // tie-break scale: reference request time with everything on the first card
    double move_penalty_us = 0;
    if (in.move_penalty_frac > 0) {
        double ref_us = 0;
        for (size_t b = 0; b < nb; b++) {
            ref_us += block_cost[b * nk + 0];
        }
        for (size_t g = 0; g < ng; g++) {
            ref_us += group_cost[(g * nk + 0) * nk + 0];
        }
        move_penalty_us = in.move_penalty_frac * ref_us;
        for (size_t g = 0; g < ng; g++) {
            for (size_t h = 0; h < nk; h++) {
                for (size_t k = 0; k < nk; k++) {
                    if (k != h) {
                        group_cost[(g * nk + h) * nk + k] += move_penalty_us;
                    }
                }
            }
        }
    }

    std::vector<double> trans_cost(nt * nk * nk, 0.0);
    for (size_t h1 = 0; h1 < nk; h1++) {
        for (size_t h2 = 0; h2 < nk; h2++) {
            if (h1 == h2) {
                continue;
            }
            const int d1 = dev_of(h1);
            const int d2 = dev_of(h2);
            double c = n_gen * (fit_advisor_hop_us(inv, devices, *in.pairs, d1, d2, batch_ver) + wl.split_extra_us)
                     + n_pp  * (fit_advisor_hop_us(inv, devices, *in.pairs, d1, d2, n_ub)      + wl.split_extra_us)
                     + move_penalty_us;
            // slight preference for natural -ngl / -ts order (CPU -> card 0 -> card 1 ...) on exact ties
            if (d1 > d2) {
                c += 0.1 * move_penalty_us;
            }
            for (size_t b = 0; b < nt; b++) {
                trans_cost[(b * nk + h1) * nk + h2] = c;
            }
        }
    }

    // ---- the program
    // away_gpu[g, d] >= x[g, d] - y[block(g), d] prices excursions onto GPU d without an nk^2 matrix per group;
    // z_cpu[g, h] = y[block(g), h] * x[g, nd] prices CPU offloads and prompt copy buffers exactly per home device
    std::vector<size_t> ref_home_for_gpu(nd, 0);
    for (size_t k = 0; k < nd; k++) {
        size_t best_h = nd;
        double best_r = -1.0;
        for (size_t h = 0; h < nd; h++) {
            if (h != k) {
                const double r_h = fit_advisor_device_rate(devices[h]);
                if (r_h > best_r) {
                    best_r = r_h;
                    best_h = h;
                }
            }
        }
        ref_home_for_gpu[k] = best_h;
    }

    const size_t off_x    = nb * nk;
    const size_t off_l    = off_x + ng * nk;
    const size_t off_a    = off_l + nd;
    const size_t off_c    = off_a + nd;
    const size_t off_step = off_c + nd;
    const size_t off_away = off_step + nt * nk;
    const size_t off_zcpu = off_away + ng * nd;
    const int    n_cols   = (int) (off_zcpu + ng * nk);

    auto col_y          = [&](size_t b, size_t h) -> HighsInt { return (HighsInt) (b * nk + h); };
    auto col_x          = [&](size_t g, size_t k) -> HighsInt { return (HighsInt) (off_x + g * nk + k); };
    auto col_has_layer  = [&](size_t d)           -> HighsInt { return (HighsInt) (off_l + d); };
    auto col_has_any    = [&](size_t d)           -> HighsInt { return (HighsInt) (off_a + d); };
    auto col_copy_share = [&](size_t d)           -> HighsInt { return (HighsInt) (off_c + d); };
    auto col_step       = [&](size_t b, size_t h) -> HighsInt { return (HighsInt) (off_step + b * nk + h); };
    auto col_away_gpu   = [&](size_t g, size_t d) -> HighsInt { return (HighsInt) (off_away + g * nd + d); };
    auto col_z_cpu      = [&](size_t g, size_t h) -> HighsInt { return (HighsInt) (off_zcpu + g * nk + h); };

    r.n_vars = n_cols;
    HighsModel model;
    HighsLp & lp = model.lp_;
    lp.num_col_ = n_cols;
    lp.col_cost_.assign(n_cols, 0.0);
    lp.col_lower_.assign(n_cols, 0.0);
    lp.col_upper_.assign(n_cols, 1.0);
    lp.integrality_.assign(n_cols, HighsVarType::kContinuous);
    for (size_t c = 0; c < off_c; c++) {
        lp.integrality_[c] = HighsVarType::kInteger;
    }
    for (size_t b = 0; b < nb; b++) {
        for (size_t h = 0; h < nk; h++) {
            lp.col_cost_[col_y(b, h)] = block_cost[b * nk + h];
        }
    }
    for (size_t h2 = 0; h2 < nk; h2++) {
        const size_t h1 = h2 < nd ? ref_home_for_gpu[h2] : 0;
        const double tc = h1 == h2 ? move_penalty_us : trans_cost[(0 * nk + h1) * nk + h2];
        for (size_t b = 0; b < nt; b++) {
            lp.col_cost_[col_step(b, h2)] = tc;
        }
    }
    for (size_t g = 0; g < ng; g++) {
        for (size_t d = 0; d < nd; d++) {
            const double at_home = group_cost[(g * nk + d) * nk + d];
            const size_t rh      = ref_home_for_gpu[d];
            const double away    = group_cost[(g * nk + rh) * nk + d];
            lp.col_cost_[col_x(g, d)]        = at_home;
            lp.col_cost_[col_away_gpu(g, d)] = std::max(0.0, away - at_home);
        }
        for (size_t h = 0; h < nk; h++) {
            lp.col_cost_[col_z_cpu(g, h)] = group_cost[(g * nk + h) * nk + nd];
        }
    }

    std::vector<double>   row_lower, row_upper;
    std::vector<HighsInt> a_start, a_index;
    std::vector<double>   a_value;
    auto begin_row = [&](double lo, double hi) {
        row_lower.push_back(lo);
        row_upper.push_back(hi);
        a_start.push_back((HighsInt) a_index.size());
    };
    auto push_term = [&](HighsInt col, double val) {
        a_index.push_back(col);
        a_value.push_back(val);
    };

    // one home per block, one device per group
    for (size_t b = 0; b < nb; b++) {
        begin_row(1.0, 1.0);
        for (size_t h = 0; h < nk; h++) {
            push_term(col_y(b, h), 1.0);
        }
    }
    for (size_t g = 0; g < ng; g++) {
        begin_row(1.0, 1.0);
        for (size_t k = 0; k < nk; k++) {
            push_term(col_x(g, k), 1.0);
        }
    }

    // adjacent block crossings: step[b, h] >= y[b + 1, h] - y[b, h]
    for (size_t b = 0; b < nt; b++) {
        for (size_t h = 0; h < nk; h++) {
            begin_row(-kHighsInf, 0.0);
            push_term(col_y(b, h), -1.0);
            push_term(col_y(b + 1, h), 1.0);
            push_term(col_step(b, h), -1.0);
        }
    }

    // off-home GPU excursions and exact home-coupled CPU placements
    for (size_t g = 0; g < ng; g++) {
        const size_t b = group_block[g];
        for (size_t d = 0; d < nd; d++) {
            begin_row(-kHighsInf, 0.0);
            push_term(col_y(b, d), -1.0);
            push_term(col_x(g, d), 1.0);
            push_term(col_away_gpu(g, d), -1.0);
        }
        begin_row(0.0, 0.0);
        push_term(col_x(g, nd), -1.0);
        for (size_t h = 0; h < nk; h++) {
            push_term(col_z_cpu(g, h), 1.0);
        }
        for (size_t h = 0; h < nk; h++) {
            begin_row(-kHighsInf, 0.0);
            push_term(col_y(b, h), -1.0);
            push_term(col_z_cpu(g, h), 1.0);
        }
    }

    // per-card compute buffer state: disaggregated 2-var bounds keep has_layer and has_any at 1 in the LP relaxation
    for (size_t d = 0; d < nd; d++) {
        for (size_t b = 0; b < nb; b++) {
            if (blocks[b].runs_layer) {
                begin_row(-kHighsInf, 0.0);
                push_term(col_y(b, d), 1.0);
                push_term(col_has_layer(d), -1.0);
            } else if (blocks[b].fixed_weight_bytes > 0) {
                begin_row(-kHighsInf, 0.0);
                push_term(col_y(b, d), 1.0);
                push_term(col_has_any(d), -1.0);
            }
        }
        begin_row(-kHighsInf, 0.0);
        for (size_t b = 0; b < nb; b++) {
            if (blocks[b].runs_layer) {
                push_term(col_y(b, d), -1.0);
            }
        }
        push_term(col_has_layer(d), 1.0);

        begin_row(-kHighsInf, 0.0);
        push_term(col_has_layer(d), 1.0);
        push_term(col_has_any(d), -1.0);

        for (size_t g = 0; g < ng; g++) {
            begin_row(-kHighsInf, 0.0);
            push_term(col_x(g, d), 1.0);
            push_term(col_has_any(d), -1.0);
        }

        begin_row(-kHighsInf, 0.0);
        for (size_t b = 0; b < nb; b++) {
            if (!blocks[b].runs_layer && blocks[b].fixed_weight_bytes > 0) {
                push_term(col_y(b, d), -1.0);
            }
        }
        for (size_t g = 0; g < ng; g++) {
            push_term(col_x(g, d), -1.0);
        }
        push_term(col_has_layer(d), -1.0);
        push_term(col_has_any(d), 1.0);

        if (in.compute_copies[d] > 0 && in.copies_ref_bytes[d] > 0) {
            for (size_t g = 0; g < ng; g++) {
                const double ratio = std::min(1.0, (double) groups[g].max_tensor_bytes / (double) in.copies_ref_bytes[d]);
                if (ratio > 0) {
                    begin_row(-kHighsInf, 0.0);
                    push_term(col_copy_share(d), -1.0);
                    push_term(col_z_cpu(g, d), ratio);
                }
            }
        }
    }

    // per-card memory budget: weights + context + compute <= budget[d]
    for (size_t d = 0; d < nd; d++) {
        begin_row(-kHighsInf, (double) in.budget[d] / UNIT);
        for (size_t b = 0; b < nb; b++) {
            const double mib = (double) (blocks[b].fixed_weight_bytes + blocks[b].ctx_bytes) / UNIT;
            if (mib != 0) {
                push_term(col_y(b, d), mib);
            }
        }
        for (size_t g = 0; g < ng; g++) {
            const double mib = (double) groups[g].bytes / UNIT;
            if (mib != 0) {
                push_term(col_x(g, d), mib);
            }
        }
        const double layer_delta = (double) (in.compute_layers[d] - in.compute_store[d]) / UNIT;
        if (layer_delta != 0) {
            push_term(col_has_layer(d), layer_delta);
        }
        const double store_mib = (double) in.compute_store[d] / UNIT;
        if (store_mib != 0) {
            push_term(col_has_any(d), store_mib);
        }
        const double copies_mib = (double) in.compute_copies[d] / UNIT;
        if (copies_mib != 0) {
            push_term(col_copy_share(d), copies_mib);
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
    // half a percent of modelled request time is within model accuracy; proving 0.1% stalls on symmetric 4-card MoE packings
    highs.setOptionValue("mip_rel_gap", 5e-3);
    if (highs.passModel(model) != HighsStatus::kOk) {
        r.error = "HiGHS rejected the model";
        return r;
    }

    // warm-start from the caller's seed when feasible, else build a fast-card-first greedy seed so root cut separation starts with a tight primal bound
    auto try_set_seed = [&](const std::vector<int> & bh, const std::vector<int> & gd) -> bool {
        if (bh.size() != nb || gd.size() != ng) {
            return false;
        }
        std::vector<double>  sv(n_cols, 0.0);
        std::vector<bool>    any_layer(nd, false), any_item(nd, false);
        std::vector<double>  max_copy(nd, 0.0);
        std::vector<int64_t> used_bytes(nd, 0);
        for (size_t b = 0; b < nb; b++) {
            const size_t h = choice_of(bh[b]);
            sv[col_y(b, h)] = 1.0;
            if (h < nd) {
                used_bytes[h] += blocks[b].fixed_weight_bytes + blocks[b].ctx_bytes;
                if (blocks[b].runs_layer) {
                    any_layer[h] = true;
                    any_item[h]  = true;
                } else if (blocks[b].fixed_weight_bytes > 0) {
                    any_item[h] = true;
                }
            }
        }
        for (size_t g = 0; g < ng; g++) {
            const size_t h = choice_of(bh[group_block[g]]);
            const size_t k = choice_of(gd[g]);
            sv[col_x(g, k)] = 1.0;
            if (k < nd) {
                if (k != h) {
                    sv[col_away_gpu(g, k)] = 1.0;
                }
                used_bytes[k] += (int64_t) groups[g].bytes;
                any_item[k] = true;
            } else {
                sv[col_z_cpu(g, h)] = 1.0;
                if (h < nd && in.compute_copies[h] > 0 && in.copies_ref_bytes[h] > 0) {
                    max_copy[h] = std::max(max_copy[h], std::min(1.0, (double) groups[g].max_tensor_bytes / (double) in.copies_ref_bytes[h]));
                }
            }
        }
        for (size_t b = 0; b < nt; b++) {
            const size_t h1 = choice_of(bh[b]);
            const size_t h2 = choice_of(bh[b + 1]);
            if (h1 != h2) {
                sv[col_step(b, h2)] = 1.0;
            }
        }
        for (size_t d = 0; d < nd; d++) {
            sv[col_has_layer(d)]  = any_layer[d] ? 1.0 : 0.0;
            sv[col_has_any(d)]    = any_item[d]  ? 1.0 : 0.0;
            sv[col_copy_share(d)] = max_copy[d];
            const int64_t cmp = any_layer[d]
                ? in.compute_layers[d] + (int64_t) std::llround(max_copy[d] * in.compute_copies[d])
                : (any_item[d] ? in.compute_store[d] : 0);
            if (used_bytes[d] + cmp > in.budget[d]) {
                return false;
            }
        }
        HighsSolution start;
        start.col_value   = std::move(sv);
        start.value_valid = true;
        highs.setSolution(start);
        return true;
    };

    std::vector<std::vector<size_t>> groups_of_block(nb);
    for (size_t g = 0; g < ng; g++) {
        groups_of_block[group_block[g]].push_back(g);
    }

    bool seeded = false;
    if (in.seed_block_homes && in.seed_group_devs) {
        seeded = try_set_seed(*in.seed_block_homes, *in.seed_group_devs);
    }
    if (!seeded) {
        std::vector<size_t> gpu_order(nd);
        for (size_t d = 0; d < nd; d++) {
            gpu_order[d] = d;
        }
        std::stable_sort(gpu_order.begin(), gpu_order.end(), [&](size_t a, size_t b) {
            const double ra = fit_advisor_device_rate(devices[a]);
            const double rb = fit_advisor_device_rate(devices[b]);
            return ra != rb ? ra > rb : in.budget[a] > in.budget[b];
        });
        const size_t fast_d = gpu_order[0];

        int64_t total_need = 0, total_avail = 0;
        for (size_t b = 0; b < nb; b++) {
            total_need += blocks[b].fixed_weight_bytes + blocks[b].ctx_bytes;
        }
        for (size_t g = 0; g < ng; g++) {
            total_need += (int64_t) groups[g].bytes;
        }
        for (size_t d = 0; d < nd; d++) {
            total_avail += std::max<int64_t>(0, in.budget[d] - in.compute_layers[d]);
        }
        const bool reserve_copies = total_need > total_avail;

        auto is_exp_group = [&](size_t g) {
            return !groups[g].idx.empty() && inv.tensors[groups[g].idx[0]].kind == FIT_ADVISOR_TENSOR_FFN_EXPS;
        };
        auto block_dense_bytes = [&](size_t b) {
            int64_t bytes = blocks[b].fixed_weight_bytes + blocks[b].ctx_bytes;
            for (const size_t g : groups_of_block[b]) {
                if (!is_exp_group(g)) {
                    bytes += (int64_t) groups[g].bytes;
                }
            }
            return bytes;
        };
        const size_t alt_d = (!reserve_copies && nd > 1) ? gpu_order.back() : nd;
        auto block_gain_per_byte = [&](size_t b) {
            double gain = block_cost[b * nk + alt_d] - block_cost[b * nk + fast_d];
            for (const size_t g : groups_of_block[b]) {
                if (!is_exp_group(g)) {
                    gain += group_cost[(g * nk + alt_d) * nk + alt_d] - group_cost[(g * nk + fast_d) * nk + fast_d];
                }
            }
            return gain / std::max<double>(1.0, (double) block_dense_bytes(b));
        };
        std::vector<size_t> block_order(nb);
        for (size_t b = 0; b < nb; b++) {
            block_order[b] = b;
        }
        std::stable_sort(block_order.begin(), block_order.end(), [&](size_t a, size_t b) {
            return block_gain_per_byte(a) > block_gain_per_byte(b);
        });

        std::vector<int>     gbh(nb, fit_advisor_allocation::DEV_CPU);
        std::vector<int>     ggd(ng, fit_advisor_allocation::DEV_CPU);
        std::vector<bool>    g_placed(ng, false);
        std::vector<int64_t> used(nd, 0);
        std::vector<bool>    any_l(nd, false), any_i(nd, false);
        std::vector<double>  max_cp(nd, 0.0);

        // place each block with its non-expert tensors on the fastest card that fits it, falling back to the block's home alone
        for (const size_t b : block_order) {
            const int64_t full_b = block_dense_bytes(b);
            const int64_t home_b = blocks[b].fixed_weight_bytes + blocks[b].ctx_bytes;
            auto try_place_block = [&](bool with_dense) -> bool {
                const int64_t need = with_dense ? full_b : home_b;
                for (const size_t d : gpu_order) {
                    double wc = max_cp[d];
                    if (reserve_copies && in.compute_copies[d] > 0 && in.copies_ref_bytes[d] > 0) {
                        for (const size_t g : groups_of_block[b]) {
                            if (!with_dense || is_exp_group(g)) {
                                wc = std::max(wc, std::min(1.0, (double) groups[g].max_tensor_bytes / (double) in.copies_ref_bytes[d]));
                            }
                        }
                    }
                    const bool nl = any_l[d] || blocks[b].runs_layer;
                    const bool ni = any_i[d] || nl || need > 0;
                    const int64_t cmp = nl ? in.compute_layers[d] + (int64_t) std::llround(wc * in.compute_copies[d])
                                           : (ni ? in.compute_store[d] : 0);
                    if (used[d] + need + cmp <= in.budget[d]) {
                        gbh[b]    = (int) d;
                        used[d]  += need;
                        any_l[d]  = nl;
                        any_i[d]  = ni;
                        max_cp[d] = wc;
                        if (with_dense) {
                            for (const size_t g : groups_of_block[b]) {
                                if (!is_exp_group(g)) {
                                    ggd[g]      = (int) d;
                                    g_placed[g] = true;
                                }
                            }
                        }
                        return true;
                    }
                }
                return false;
            };
            if (!try_place_block(true)) {
                try_place_block(false);
            }
        }

        std::vector<size_t> group_order;
        for (size_t g = 0; g < ng; g++) {
            if (!g_placed[g]) {
                group_order.push_back(g);
            }
        }
        std::stable_sort(group_order.begin(), group_order.end(), [&](size_t a, size_t b) {
            const size_t ha = choice_of(gbh[group_block[a]]);
            const size_t hb = choice_of(gbh[group_block[b]]);
            const double ga = (group_cost[(a * nk + ha) * nk + nd] - group_cost[(a * nk + ha) * nk + fast_d]) / std::max<size_t>(1, groups[a].bytes);
            const double gb = (group_cost[(b * nk + hb) * nk + nd] - group_cost[(b * nk + hb) * nk + fast_d]) / std::max<size_t>(1, groups[b].bytes);
            return ga > gb;
        });

        auto avail_on = [&](size_t d) {
            const int64_t cmp = any_l[d] ? in.compute_layers[d] + (int64_t) std::llround(max_cp[d] * in.compute_copies[d])
                                         : in.compute_store[d];
            return in.budget[d] - used[d] - cmp;
        };
        for (const size_t g : group_order) {
            const int hd = gbh[group_block[g]];
            if (hd >= 0 && avail_on((size_t) hd) >= (int64_t) groups[g].bytes) {
                ggd[g]    = hd;
                used[hd] += (int64_t) groups[g].bytes;
                any_i[hd] = true;
                continue;
            }
            for (const size_t d : gpu_order) {
                if ((int) d != hd && avail_on(d) >= (int64_t) groups[g].bytes) {
                    ggd[g]   = (int) d;
                    used[d] += (int64_t) groups[g].bytes;
                    any_i[d] = true;
                    break;
                }
            }
        }

        // displace small groups into other cards' slack when that frees room for a larger CPU-resident group at lower request time
        auto g_cost = [&](size_t g, int dev) {
            return group_cost[(g * nk + choice_of(gbh[group_block[g]])) * nk + choice_of(dev)];
        };
        for (const size_t g_cpu : group_order) {
            if (ggd[g_cpu] != fit_advisor_allocation::DEV_CPU) {
                continue;
            }
            for (const size_t d_tgt : gpu_order) {
                const int64_t need = (int64_t) groups[g_cpu].bytes - avail_on(d_tgt);
                if (need <= 0) {
                    break;
                }
                const double gain = g_cost(g_cpu, fit_advisor_allocation::DEV_CPU) - g_cost(g_cpu, (int) d_tgt);
                if (gain <= 0) {
                    continue;
                }
                struct cand_ev {
                    size_t g;
                    double penalty_per_byte;
                };
                std::vector<cand_ev> cands;
                for (size_t g = 0; g < ng; g++) {
                    if (ggd[g] != (int) d_tgt || groups[g].bytes >= groups[g_cpu].bytes) {
                        continue;
                    }
                    double best_pen = 1e300;
                    for (const size_t d_dst : gpu_order) {
                        if (d_dst != d_tgt && avail_on(d_dst) >= (int64_t) groups[g].bytes) {
                            best_pen = std::min(best_pen, g_cost(g, (int) d_dst) - g_cost(g, (int) d_tgt));
                        }
                    }
                    if (best_pen < 1e299) {
                        cands.push_back({ g, best_pen / std::max<size_t>(1, groups[g].bytes) });
                    }
                }
                std::stable_sort(cands.begin(), cands.end(), [](const cand_ev & a, const cand_ev & b) {
                    return a.penalty_per_byte < b.penalty_per_byte;
                });
                std::vector<int64_t> sim_avail(nd, 0);
                for (size_t d = 0; d < nd; d++) {
                    sim_avail[d] = avail_on(d);
                }
                std::vector<std::pair<size_t, size_t>> moves;
                int64_t freed = 0;
                double  pen_sum = 0;
                for (const auto & ce : cands) {
                    if (freed >= need) {
                        break;
                    }
                    size_t best_dst = nd;
                    double best_pen = 1e300;
                    for (const size_t d_dst : gpu_order) {
                        if (d_dst != d_tgt && sim_avail[d_dst] >= (int64_t) groups[ce.g].bytes) {
                            const double p = g_cost(ce.g, (int) d_dst) - g_cost(ce.g, (int) d_tgt);
                            if (p < best_pen) {
                                best_pen = p;
                                best_dst = d_dst;
                            }
                        }
                    }
                    if (best_dst < nd) {
                        sim_avail[best_dst] -= (int64_t) groups[ce.g].bytes;
                        freed   += (int64_t) groups[ce.g].bytes;
                        pen_sum += best_pen;
                        moves.push_back({ ce.g, best_dst });
                    }
                }
                if (freed >= need && pen_sum < gain) {
                    for (const auto & [gm, dst] : moves) {
                        used[d_tgt] -= (int64_t) groups[gm].bytes;
                        used[dst]   += (int64_t) groups[gm].bytes;
                        ggd[gm]      = (int) dst;
                        any_i[dst]   = true;
                    }
                    used[d_tgt] += (int64_t) groups[g_cpu].bytes;
                    ggd[g_cpu]   = (int) d_tgt;
                    any_i[d_tgt] = true;
                    break;
                }
            }
        }
        try_set_seed(gbh, ggd);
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

    // ---- extract decisions, coalesce identical trunk layers to eliminate mip_rel_gap islands, and build the allocation
    r.block_homes.resize(nb, fit_advisor_allocation::DEV_CPU);
    for (size_t b = 0; b < nb; b++) {
        size_t best = 0;
        for (size_t h = 1; h < nk; h++) {
            if (sol.col_value[col_y(b, h)] > sol.col_value[col_y(b, best)]) {
                best = h;
            }
        }
        r.block_homes[b] = dev_of(best);
    }
    r.group_devs.resize(ng, fit_advisor_allocation::DEV_CPU);
    for (size_t g = 0; g < ng; g++) {
        size_t best = 0;
        for (size_t k = 1; k < nk; k++) {
            if (sol.col_value[col_x(g, k)] > sol.col_value[col_x(g, best)]) {
                best = k;
            }
        }
        r.group_devs[g] = dev_of(best);
    }

    if (inv.n_layer > 1) {
        bool uniform_trunk = true;
        for (size_t b = 1; b < inv.n_layer && uniform_trunk; b++) {
            if (blocks[b].fixed_weight_bytes != blocks[0].fixed_weight_bytes ||
                blocks[b].ctx_bytes != blocks[0].ctx_bytes ||
                groups_of_block[b].size() != groups_of_block[0].size()) {
                uniform_trunk = false;
                break;
            }
            for (size_t h = 0; h < nk && uniform_trunk; h++) {
                if (std::fabs(block_cost[b * nk + h] - block_cost[h]) > 1e-3) {
                    uniform_trunk = false;
                }
            }
            for (size_t j = 0; j < groups_of_block[0].size() && uniform_trunk; j++) {
                const size_t g0 = groups_of_block[0][j];
                const size_t gb = groups_of_block[b][j];
                if (groups[gb].bytes != groups[g0].bytes || groups[gb].max_tensor_bytes != groups[g0].max_tensor_bytes) {
                    uniform_trunk = false;
                    break;
                }
                for (size_t hk = 0; hk < nk * nk && uniform_trunk; hk++) {
                    if (std::fabs(group_cost[gb * nk * nk + hk] - group_cost[g0 * nk * nk + hk]) > 1e-3) {
                        uniform_trunk = false;
                    }
                }
            }
        }
        if (uniform_trunk) {
            struct bundle {
                int              home;
                std::vector<int> gdevs;
            };
            std::vector<bundle> bundles(inv.n_layer);
            std::vector<int>    uniq;
            for (size_t b = 0; b < inv.n_layer; b++) {
                bundles[b].home = r.block_homes[b];
                for (const size_t g : groups_of_block[b]) {
                    bundles[b].gdevs.push_back(r.group_devs[g]);
                }
                if (std::find(uniq.begin(), uniq.end(), r.block_homes[b]) == uniq.end()) {
                    uniq.push_back(r.block_homes[b]);
                }
            }
            std::sort(uniq.begin(), uniq.end());
            std::vector<int> best_perm = uniq;
            double best_tc = 1e300;
            const size_t tail_h = choice_of(r.block_homes[inv.n_layer]);
            do {
                double tc = 0;
                for (size_t i = 0; i + 1 < uniq.size(); i++) {
                    tc += trans_cost[(0 * nk + choice_of(uniq[i])) * nk + choice_of(uniq[i + 1])];
                }
                tc += trans_cost[(0 * nk + choice_of(uniq.back())) * nk + tail_h];
                if (tc < best_tc) {
                    best_tc   = tc;
                    best_perm = uniq;
                }
            } while (std::next_permutation(uniq.begin(), uniq.end()));

            auto rank_of = [&](int d) {
                return (int) (std::find(best_perm.begin(), best_perm.end(), d) - best_perm.begin());
            };
            std::stable_sort(bundles.begin(), bundles.end(), [&](const bundle & a, const bundle & b) {
                const int ra = rank_of(a.home), rb = rank_of(b.home);
                return ra != rb ? ra < rb : a.gdevs < b.gdevs;
            });
            for (size_t b = 0; b < inv.n_layer; b++) {
                r.block_homes[b] = bundles[b].home;
                for (size_t j = 0; j < groups_of_block[b].size(); j++) {
                    r.group_devs[groups_of_block[b][j]] = bundles[b].gdevs[j];
                }
            }
        }
    }

    std::vector<int> layer_homes(n_layers_total, fit_advisor_allocation::DEV_CPU);
    for (size_t b = 0; b < nb; b++) {
        for (const uint32_t il : blocks[b].layers) {
            if (il < layer_homes.size()) {
                layer_homes[il] = r.block_homes[b];
            }
        }
    }
    r.alloc = in.base.with_layer_homes(inv, nd, layer_homes);
    for (size_t g = 0; g < ng; g++) {
        for (const size_t i : groups[g].idx) {
            r.alloc.tensor_device[i] = r.group_devs[g];
        }
    }
    r.ok = true;
    return r;
}

fit_advisor_quant_solve_result fit_advisor_solve_quant_placement(const fit_advisor_quant_solve_input & in) {
    fit_advisor_quant_solve_result r;
    if (!in.inv || !in.gp || !in.devices || !in.pairs || !in.wl || !in.device_bufts) {
        r.error = "missing inputs";
        return r;
    }
    const fit_advisor_inventory & inv = *in.inv;
    const fit_advisor_graph_profile & gp = *in.gp;
    const std::vector<fit_advisor_cost_device> & devices = *in.devices;
    const fit_advisor_workload & wl = *in.wl;
    const size_t nd = in.device_bufts->size(); // GPU allocation devices (may be 0 for CPU-only!)
    const size_t nk = nd + 1;                  // 0..nd-1 = GPUs, nd = CPU
    const uint32_t n_layer_all = inv.n_layer + inv.n_layer_nextn;
    const uint32_t n_slots     = std::max<uint32_t>(1u, in.base.n_slots);
    if (devices.size() < nk || in.budget.size() < nd ||
        in.compute_layers.size() < nd || in.compute_copies.size() < nd ||
        in.compute_store.size() < nd || in.copies_ref_bytes.size() < nd) {
        r.error = "inputs of the wrong size";
        return r;
    }
    if (nd == 0 && !in.has_cpu) {
        r.error = "no devices available";
        return r;
    }

    auto dev_of    = [&](size_t k) -> int    { return k < nd ? (int) k : fit_advisor_allocation::DEV_CPU; };
    auto choice_of = [&](int dev)  -> size_t { return dev >= 0 && (size_t) dev < nd ? (size_t) dev : nd; };
    const bool enforce_gpu_only = in.gpu_only && nd > 0;
    const bool cpu_allowed_global = in.has_cpu;

    const int64_t t0 = ggml_time_us();

    // Home blocks: one per trunk layer (0..n_layer-1), plus output/MTP tail block
    const bool active_draft = wl.use_mtp && inv.n_layer_draft() > 0;
    const size_t n_layers_total = std::max<size_t>((size_t) n_layer_all + 1, inv.layers.size());

    struct home_block {
        std::vector<uint32_t> layers;
        int64_t ctx_bytes  = 0;
        bool    runs_layer = false;
        bool    has_draft  = false;
    };
    std::vector<home_block> blocks;
    std::vector<int> block_of_layer(n_layers_total, -1);

    for (uint32_t il = 0; il < inv.n_layer; il++) {
        home_block b;
        b.layers = { il };
        const double exec_kv_mult = in.mem_profile_exact
            ? 1.0
            : (il < inv.layers.size() ? (double) std::max<uint32_t>(1u, inv.layers[il].exec_count) : 1.0);
        b.ctx_bytes  = in.base.no_kv_offload ? 0 : (int64_t) std::llround((double) in.ctx_per_layer * exec_kv_mult);
        b.runs_layer = true;
        block_of_layer[il] = (int) blocks.size();
        blocks.push_back(std::move(b));
    }
    {
        home_block tail;
        for (uint32_t il = inv.n_layer; il <= n_layer_all; il++) {
            tail.layers.push_back(il);
            if (il < block_of_layer.size()) {
                block_of_layer[il] = (int) blocks.size();
            }
        }
        if (active_draft) {
            tail.ctx_bytes  = (in.base.no_kv_offload || inv.draft_shares_kv())
                ? 0 : (int64_t) inv.n_layer_draft() * in.ctx_per_draft_layer;
            tail.runs_layer = !inv.draft_shares_kv();
            tail.has_draft  = true;
        }
        blocks.push_back(std::move(tail));
    }
    const size_t nb = blocks.size();
    const size_t nt = nb > 1 ? nb - 1 : 0;
    const size_t np = in.placement_units.size();
    const size_t nu = in.quant_units.size();

    // Workload timing parameters (unified with fit-advisor cost model!)
    const uint32_t batch_gen   = std::max<uint32_t>(1u, std::min(wl.concurrency, n_slots));
    const uint32_t n_ub        = std::max<uint32_t>(1u, wl.n_ubatch);
    const double   n_pp        = std::ceil((double) wl.prompt_tokens / (double) n_ub);
    const uint32_t depth       = active_draft ? wl.mtp_draft_n : 0;
    const double   tok_step    = wl.tokens_per_step(depth);
    const double   n_gen       = (double) wl.gen_tokens / std::max(1.0, tok_step);
    const uint32_t batch_ver   = batch_gen * (1u + depth);
    const uint32_t n_ctx_total = in.base.n_ctx > 0 ? in.base.n_ctx : std::max<uint32_t>(1u, in.n_ctx_train);
    const uint32_t n_ctx_slot  = std::max<uint32_t>(1u, n_ctx_total / n_slots);
    const double   fill_frac   = std::min(1.0, ((double) wl.prompt_tokens + (double) wl.gen_tokens / 2.0) / (double) n_ctx_slot);
    const double   active_frac = (double) batch_gen / (double) n_slots;
    const double   dft_runs    = active_draft ? ((inv.draft_is_block() ? 1.0 : (double) depth) + (inv.draft_follows_target() ? 1.0 : 0.0)) : 0.0;

    // Rollback overhead per generation step when drafting
    double rollback_step_us = 0.0;
    if (active_draft && depth > 0 && wl.mtp_rollback_us > 0.0) {
        double p_all = 1.0;
        for (uint32_t k = 1; k <= depth; k++) {
            p_all *= wl.mtp_accept_at(k);
        }
        rollback_step_us = (1.0 - p_all) * wl.mtp_rollback_us;
    }

    auto ops_of = [&](uint32_t il, uint32_t batch) -> uint32_t {
        const bool pp = batch > 4;
        if (il == n_layer_all) {
            return pp ? gp.ops_global_pp : gp.ops_global_tg;
        }
        const auto & v = pp ? gp.ops_per_layer_pp : gp.ops_per_layer_tg;
        return il < v.size() ? v[il] : 0u;
    };

    // Per-block KV attention + op-overhead costs (both request_us and gen_step_us)
    std::vector<double> block_req_us(nb * nk, 0.0);
    std::vector<double> block_gen_us(nb * nk, 0.0);
    for (size_t b = 0; b < nb; b++) {
        const double exec_mul = (b < inv.layers.size())
            ? (double) std::max<uint32_t>(1u, inv.layers[b].exec_count) : 1.0;
        for (size_t h = 0; h < nk; h++) {
            const int dev = dev_of(h);
            double req = 0.0, gstep = 0.0;
            if (!in.base.no_kv_offload && blocks[b].ctx_bytes > 0) {
                const double rate = fit_advisor_device_attn_rate(devices[h].meas, in.base.flash_attn);
                const double eff_rate = rate > 0.0 ? rate : (devices[h].is_cpu ? 60e9 : 400e9);
                const double a_step = (double) blocks[b].ctx_bytes * fill_frac * active_frac / eff_rate * 1e6;
                const double a_pp   = a_step * (double) n_ub * ((double) wl.prompt_tokens / 2.0) / std::max(1.0, fill_frac * (double) n_ctx_slot);
                if (b < inv.n_layer) {
                    double gen_mul = exec_mul;
                    if (active_draft && inv.draft_shares_kv()) {
                        gen_mul += (inv.draft_is_block() ? 1.0 : (double) depth) *
                                   ((double) inv.n_layer_draft() / std::max<uint32_t>(1u, inv.n_layer));
                    }
                    gstep += gen_mul * a_step;
                    req   += n_gen * gen_mul * a_step + n_pp * exec_mul * a_pp;
                } else if (active_draft && !inv.draft_shares_kv()) {
                    gstep += dft_runs * a_step;
                    req   += n_gen * dft_runs * a_step + n_pp * a_pp;
                }
            }
            const double op_ovh = devices[h].meas ? devices[h].meas->op_overhead_us : 0.0;
            if (op_ovh > 0.0) {
                for (const uint32_t il : blocks[b].layers) {
                    if (il != n_layer_all && inv.is_draft_layer(il)) {
                        if (active_draft) {
                            const double g_ops = (inv.draft_is_block() ? (double) ops_of(il, batch_ver) : (double) depth * ops_of(il, batch_gen))
                                               + (inv.draft_follows_target() ? (double) ops_of(il, batch_ver) : 0.0);
                            const double p_ops = inv.draft_shares_kv() ? 0.0 : n_pp * ops_of(il, n_ub);
                            gstep += g_ops * op_ovh;
                            req   += (n_gen * g_ops + p_ops) * op_ovh;
                        }
                    } else {
                        gstep += (double) ops_of(il, batch_ver) * op_ovh;
                        req   += (n_gen * (double) ops_of(il, batch_ver) + n_pp * (double) ops_of(il, n_ub)) * op_ovh;
                    }
                }
            }
            if (active_draft && blocks[b].has_draft) {
                const double de = (inv.draft_is_block() ? 1.0 : (double) depth) * wl.mtp_draft_extra_for(dev, nd);
                gstep += de;
                req   += n_gen * de;
            }
            block_req_us[b * nk + h] = req;
            block_gen_us[b * nk + h] = gstep;
        }
    }

    // Excursion helper (identical to fit_advisor_solve_placement!)
    auto excursion_at = [&](int home_dev, int dev, uint32_t batch, size_t act_bytes) -> double {
        int exec_dev = dev;
        if (dev == fit_advisor_allocation::DEV_CPU) {
            const int taker = fit_advisor_offload_taker(devices, batch, home_dev, &wl);
            if (taker >= 0) {
                exec_dev = taker;
            }
        }
        if (exec_dev == home_dev) {
            return 0.0;
        }
        double exc = fit_advisor_excursion_us(inv, devices, *in.pairs, home_dev, exec_dev, batch) + wl.split_extra_us;
        const size_t ia = choice_of(home_dev);
        const size_t ib = choice_of(exec_dev);
        if (ia < in.pairs->size() && ib < (*in.pairs)[ia].size() && (*in.pairs)[ia][ib].gb_s > 0.0) {
            exc += (double) act_bytes / ((*in.pairs)[ia][ib].gb_s * 1e9) * 1e6;
        }
        return exc;
    };

    // Reference fastest-PCIe GPU for baseline CPU offload prefill pricing
    int ref_cpu_home = nd > 0 ? 0 : fit_advisor_allocation::DEV_CPU;
    {
        double best_h2d = -1.0;
        for (size_t d = 0; d < nd; d++) {
            const double rate = devices[d].meas
                ? (wl.pinned_cpu_weights && devices[d].meas->copy.h2d_pinned_gb_s > 0.0
                    ? devices[d].meas->copy.h2d_pinned_gb_s : devices[d].meas->copy.h2d_gb_s)
                : 0.0;
            if (rate > best_h2d) {
                best_h2d = rate;
                ref_cpu_home = (int) d;
            }
        }
    }

    // Reference home GPU for off-home GPU excursion pricing
    std::vector<size_t> ref_home_for_gpu(nd, 0);
    for (size_t k = 0; k < nd; k++) {
        size_t best_h = nd;
        double best_r = -1.0;
        for (size_t h = 0; h < nd; h++) {
            if (h != k) {
                const double rh = fit_advisor_device_rate(devices[h]);
                if (rh > best_r) {
                    best_r = rh;
                    best_h = h;
                }
            }
        }
        ref_home_for_gpu[k] = best_h;
    }

    // Per-quant-unit option costs on each device (exact fit_advisor_tensor_cost_us + exec_count!)
    struct w_var {
        size_t u_idx  = 0;
        size_t k_idx  = 0;
        size_t q_idx  = 0;
        size_t bytes  = 0;
        double req_us = 0.0;
        double gen_us = 0.0;
        double kld        = 0.0;
        double extra_cost = 0.0;
        double p95        = 0.0;
        double top1   = 0.0;
        bool   changed_prev = false;
    };
    std::vector<w_var> w_vars;
    std::vector<std::vector<std::vector<int>>> unit_dev_w(nu, std::vector<std::vector<int>>(nk));

    auto eval_unit_cost = [&](const fit_advisor_quant_unit & u, const fit_advisor_quant_option & opt, size_t k, int home_dev, double & out_gen, double & out_req) {
        out_gen = 0.0;
        out_req = 0.0;
        const int dev = dev_of(k);
        if (u.is_token_embd) {
            // GET_ROWS lookup reads ~1 row per token (1/65536 of full embedding table)
            const double bw = devices[k].meas
                ? std::max(1e9, fit_advisor_device_rate(devices[k]))
                : (devices[k].is_cpu ? 60e9 : 400e9);
            const double row_bytes = std::max(4096.0, (double) opt.bytes / 65536.0);
            const double us_ver = (row_bytes * (double) batch_ver / bw) * 1e6;
            const double us_pp  = (row_bytes * (double) n_ub / bw) * 1e6;
            out_gen = us_ver;
            out_req = n_gen * us_ver + n_pp * us_pp;
            return;
        }
        // Distribute opt.bytes across u.tensor_idx proportionally to reference tensor bytes
        size_t ref_sum = 0;
        for (const size_t ti : u.tensor_idx) {
            if (ti < inv.tensors.size()) {
                ref_sum += std::max<size_t>(1, inv.tensors[ti].nbytes);
            }
        }
        for (const size_t ti : u.tensor_idx) {
            if (ti >= inv.tensors.size()) {
                continue;
            }
            fit_advisor_tensor t = inv.tensors[ti];
            t.type   = opt.type;
            t.nbytes = ref_sum > 0 ? (size_t) std::llround((double) opt.bytes * (double) std::max<size_t>(1, t.nbytes) / (double) ref_sum) : opt.bytes;
            const double exec_mul = (t.layer >= 0 && (size_t) t.layer < inv.layers.size())
                ? (double) std::max<uint32_t>(1u, inv.layers[(size_t) t.layer].exec_count) : 1.0;

            fit_advisor_tensor_use u_ver = use_at_batch(gp, ti, batch_ver);
            fit_advisor_tensor_use u_gen1 = use_at_batch(gp, ti, batch_gen);
            fit_advisor_tensor_use u_pp  = use_at_batch(gp, ti, n_ub);
            // If synthetic offline graph_profile has op == 0 for a matmul tensor, default to MUL_MAT/MUL_MAT_ID
            auto ensure_use = [&](fit_advisor_tensor_use & uu) {
                if (uu.op == 0) {
                    uu.op = (t.kind == FIT_ADVISOR_TENSOR_FFN_EXPS) ? GGML_OP_MUL_MAT_ID : GGML_OP_MUL_MAT;
                    uu.is_matmul = (t.kind != FIT_ADVISOR_TENSOR_LAYER_OTHER && t.kind != FIT_ADVISOR_TENSOR_GLOBAL);
                }
            };
            ensure_use(u_ver);
            ensure_use(u_gen1);
            ensure_use(u_pp);

            const double c_pp = (u.is_mtp && inv.draft_shares_kv())
                ? 0.0
                : exec_mul * n_pp * fit_advisor_tensor_cost_us(inv, t, u_pp, dev, devices, n_ub, home_dev, &wl);
            double c_gstep = 0.0;
            if (!u.is_mtp) {
                c_gstep = exec_mul * fit_advisor_tensor_cost_us(inv, t, u_ver, dev, devices, batch_ver, home_dev, &wl);
            } else if (active_draft && depth > 0) {
                const double c_d1 = fit_advisor_tensor_cost_us(inv, t, u_gen1, dev, devices, batch_gen, home_dev, &wl);
                const double c_dv = fit_advisor_tensor_cost_us(inv, t, u_ver,  dev, devices, batch_ver, home_dev, &wl);
                c_gstep = inv.draft_is_block() ? c_dv : (double) depth * c_d1;
                if (inv.draft_follows_target()) {
                    c_gstep += c_dv;
                }
            }
            out_gen += c_gstep;
            out_req += n_gen * c_gstep + c_pp;
        }
    };

    // For pinned/single-option units attached to a block or placement unit, fold bytes & costs directly
    // onto y[b, k] or x[p, k] instead of allocating redundant binary w variables + equality rows!
    std::vector<bool> unit_folded(nu, false);
    std::vector<int64_t> block_fixed_bytes(nb * nk, 0);
    std::vector<int64_t> pu_fixed_bytes(np * nk, 0);
    std::vector<double>  pu_fixed_req_us(np * nk, 0.0);
    std::vector<double>  pu_fixed_gen_us(np * nk, 0.0);
    std::vector<double>  pu_fixed_kld(np, 0.0);
    std::vector<double>  pu_fixed_p95(np, 0.0);
    std::vector<double>  pu_fixed_top1(np, 0.0);
    double folded_base_kld  = 0.0;
    double folded_base_p95  = 0.0;
    double folded_base_top1 = 0.0;

    for (size_t u = 0; u < nu; u++) {
        const auto & qu = in.quant_units[u];
        if (qu.options.size() == 1 && !qu.options[0].changed_prev &&
            ((qu.placement_unit >= 0 && (size_t) qu.placement_unit < np) ||
             (qu.placement_unit < 0 && qu.block_idx >= 0 && (size_t) qu.block_idx < nb))) {
            const auto & opt = qu.options[0];
            unit_folded[u] = true;
            folded_base_kld  += opt.mean_kld;
            folded_base_p95  += opt.p95_kld;
            folded_base_top1 += opt.top1_drop;
            for (size_t k = 0; k < nk; k++) {
                const bool is_cpu = (k == nd);
                if (is_cpu && (!cpu_allowed_global || (enforce_gpu_only && !qu.allow_cpu_only))) {
                    continue;
                }
                if (!is_cpu && qu.force_cpu_only && cpu_allowed_global) {
                    continue;
                }
                const int home_for_cost = is_cpu ? ref_cpu_home : dev_of(k);
                double g_us = 0.0, r_us = 0.0;
                eval_unit_cost(qu, opt, k, home_for_cost, g_us, r_us);
                if (qu.placement_unit >= 0) {
                    const size_t p = (size_t) qu.placement_unit;
                    pu_fixed_bytes[p * nk + k]  += (int64_t) opt.bytes;
                    pu_fixed_gen_us[p * nk + k] += g_us;
                    pu_fixed_req_us[p * nk + k] += r_us;
                } else {
                    const size_t b = (size_t) qu.block_idx;
                    block_fixed_bytes[b * nk + k] += (int64_t) opt.bytes;
                    block_gen_us[b * nk + k]      += g_us;
                    block_req_us[b * nk + k]      += r_us;
                }
            }
            continue;
        }
        for (size_t k = 0; k < nk; k++) {
            const bool is_cpu = (k == nd);
            if (is_cpu && (!cpu_allowed_global || (enforce_gpu_only && !qu.allow_cpu_only))) {
                continue;
            }
            if (!is_cpu && qu.force_cpu_only && cpu_allowed_global) {
                continue;
            }
            const int home_for_cost = is_cpu ? ref_cpu_home : dev_of(k);
            for (size_t qi = 0; qi < qu.options.size(); qi++) {
                const auto & opt = qu.options[qi];
                double g_us = 0.0, r_us = 0.0;
                eval_unit_cost(qu, opt, k, home_for_cost, g_us, r_us);
                w_var wv;
                wv.u_idx        = u;
                wv.k_idx        = k;
                wv.q_idx        = qi;
                wv.bytes        = opt.bytes;
                wv.gen_us       = g_us;
                wv.req_us       = r_us;
                wv.kld          = opt.mean_kld;
                wv.extra_cost   = opt.extra_cost;
                wv.p95          = opt.p95_kld;
                wv.top1         = opt.top1_drop;
                wv.changed_prev = opt.changed_prev;
                const int wid = (int) w_vars.size();
                w_vars.push_back(wv);
                unit_dev_w[u][k].push_back(wid);
            }
        }
    }

    // Placement unit excursion & home-coupled CPU PCIe differential costs
    std::vector<double> away_req_us(np * nd, 0.0);
    std::vector<double> away_gen_us(np * nd, 0.0);
    std::vector<double> zcpu_req_us(np * nk, 0.0);
    std::vector<double> zcpu_gen_us(np * nk, 0.0);

    // Precompute reference mid-ladder bytes per placement unit for PCIe home-differential pricing
    std::vector<size_t> pu_mid_bytes(np, 0);
    for (size_t u = 0; u < nu; u++) {
        const auto & qu = in.quant_units[u];
        if (qu.placement_unit >= 0 && (size_t) qu.placement_unit < np && !qu.options.empty()) {
            pu_mid_bytes[(size_t) qu.placement_unit] += qu.options[qu.options.size() / 2].bytes;
        }
    }

    for (size_t p = 0; p < np; p++) {
        const auto & pu = in.placement_units[p];
        if (pu.home_block < 0) {
            continue;
        }
        const bool is_draft_pu = active_draft && inv.is_draft_layer(pu.layer);
        const double exec_mul = (pu.layer < inv.layers.size())
            ? (double) std::max<uint32_t>(1u, inv.layers[pu.layer].exec_count) : 1.0;
        const size_t act_bytes_d1 = batch_ver > 0
            ? std::max<size_t>(1, (pu.act_bytes_ver * (size_t) batch_gen) / (size_t) batch_ver)
            : pu.act_bytes_ver;
        auto pu_gen_excursion = [&](int from_dev, int to_dev) -> double {
            if (!is_draft_pu) {
                return exec_mul * excursion_at(from_dev, to_dev, batch_ver, pu.act_bytes_ver);
            }
            if (depth == 0) {
                return 0.0;
            }
            const double e_d1 = excursion_at(from_dev, to_dev, batch_gen, act_bytes_d1);
            const double e_dv = excursion_at(from_dev, to_dev, batch_ver, pu.act_bytes_ver);
            double eg = inv.draft_is_block() ? e_dv : (double) depth * e_d1;
            if (inv.draft_follows_target()) {
                eg += e_dv;
            }
            return eg;
        };
        const double pp_mul = (is_draft_pu && inv.draft_shares_kv()) ? 0.0 : exec_mul;
        for (size_t d = 0; d < nd; d++) {
            const int rh = dev_of(ref_home_for_gpu[d]);
            const double eg = pu_gen_excursion(rh, (int) d);
            const double ep = pp_mul * excursion_at(rh, (int) d, n_ub, pu.act_bytes_pp);
            away_gen_us[p * nd + d] = eg;
            away_req_us[p * nd + d] = n_gen * eg + n_pp * ep;
        }
        // Reference PCIe prefill copy time at ref_cpu_home
        auto cpu_prefill_copy_us = [&](int h_dev) -> double {
            if (pp_mul <= 0.0) {
                return 0.0;
            }
            const int taker = fit_advisor_offload_taker(devices, n_ub, h_dev, &wl);
            if (taker < 0 || !devices[(size_t) taker].meas) {
                return 0.0;
            }
            const auto & cp = devices[(size_t) taker].meas->copy;
            const double rate = (wl.pinned_cpu_weights && cp.h2d_pinned_gb_s > 0.0) ? cp.h2d_pinned_gb_s : cp.h2d_gb_s;
            if (rate <= 0.0 || pu_mid_bytes[p] == 0) {
                return 0.0;
            }
            double share = 1.0;
            if (inv.n_expert > 0 && inv.n_expert_used > 0) {
                const double uniform = 1.0 - std::pow(1.0 - (double) inv.n_expert_used / (double) inv.n_expert, (double) n_ub);
                share = wl.expert_coverage > 0.0 ? wl.expert_coverage : std::min(uniform, n_ub >= 256 ? 0.6 : 1.0);
            }
            return pp_mul * n_pp * ((double) pu_mid_bytes[p] * share / (rate * 1e9) * 1e6);
        };
        const double ref_copy_pp = cpu_prefill_copy_us(ref_cpu_home);
        for (size_t h = 0; h < nk; h++) {
            const int h_dev = dev_of(h);
            const double eg = pu_gen_excursion(h_dev, fit_advisor_allocation::DEV_CPU);
            const double ep = pp_mul * excursion_at(h_dev, fit_advisor_allocation::DEV_CPU, n_ub, pu.act_bytes_pp);
            const double diff_pp = std::max(0.0, cpu_prefill_copy_us(h_dev) - ref_copy_pp);
            zcpu_gen_us[p * nk + h] = eg;
            zcpu_req_us[p * nk + h] = n_gen * eg + n_pp * ep + diff_pp;
        }
    }

    // Layer boundary crossing costs
    std::vector<double> step_req_us(nk, 0.0);
    std::vector<double> step_gen_us(nk, 0.0);
    for (size_t h2 = 0; h2 < nk; h2++) {
        const size_t h1 = h2 < nd ? ref_home_for_gpu[h2] : 0;
        if (h1 == h2) {
            continue;
        }
        const int d1 = dev_of(h1);
        const int d2 = dev_of(h2);
        const double hg = fit_advisor_hop_us(inv, devices, *in.pairs, d1, d2, batch_ver) + wl.split_extra_us;
        const double hp = fit_advisor_hop_us(inv, devices, *in.pairs, d1, d2, n_ub)      + wl.split_extra_us;
        step_gen_us[h2] = hg;
        step_req_us[h2] = n_gen * hg + n_pp * hp;
    }

    // Column layout
    const size_t off_y     = 0;
    const size_t off_x     = off_y + nb * nk;
    const size_t off_w     = off_x + np * nk;
    const size_t off_l     = off_w + w_vars.size();
    const size_t off_a     = off_l + nd;
    const size_t off_c     = off_a + nd;
    const size_t off_step  = off_c + nd;
    const size_t off_away  = off_step + nt * nk;
    const size_t off_zcpu  = off_away + np * nd;
    const size_t col_sp95  = off_zcpu + np * nk;
    const size_t col_st1   = col_sp95 + 1;
    const size_t off_hr    = col_st1 + 1;
    const size_t col_sg1   = off_hr + nd;
    const size_t col_sg2   = col_sg1 + 1;
    const size_t col_sp1   = col_sg2 + 1;
    const size_t col_sp2   = col_sp1 + 1;
    const int    n_cols    = (int) (col_sp2 + 1);

    auto col_y          = [&](size_t b, size_t h) -> HighsInt { return (HighsInt) (off_y + b * nk + h); };
    auto col_x          = [&](size_t p, size_t k) -> HighsInt { return (HighsInt) (off_x + p * nk + k); };
    auto col_w          = [&](size_t wid)         -> HighsInt { return (HighsInt) (off_w + wid); };
    auto col_has_layer  = [&](size_t d)           -> HighsInt { return (HighsInt) (off_l + d); };
    auto col_has_any    = [&](size_t d)           -> HighsInt { return (HighsInt) (off_a + d); };
    auto col_copy_share = [&](size_t d)           -> HighsInt { return (HighsInt) (off_c + d); };
    auto col_step       = [&](size_t b, size_t h) -> HighsInt { return (HighsInt) (off_step + b * nk + h); };
    auto col_away_gpu   = [&](size_t p, size_t d) -> HighsInt { return (HighsInt) (off_away + p * nd + d); };
    auto col_z_cpu      = [&](size_t p, size_t h) -> HighsInt { return (HighsInt) (off_zcpu + p * nk + h); };
    auto col_hr         = [&](size_t d)           -> HighsInt { return (HighsInt) (off_hr + d); };

    HighsModel model;
    HighsLp & lp = model.lp_;
    lp.num_col_ = n_cols;
    lp.col_cost_.assign(n_cols, 0.0);
    lp.col_lower_.assign(n_cols, 0.0);
    lp.col_upper_.assign(n_cols, 1.0);
    lp.integrality_.assign(n_cols, HighsVarType::kContinuous);
    for (size_t c = 0; c < off_c; c++) {
        lp.integrality_[c] = HighsVarType::kInteger;
    }
    lp.col_upper_[col_sp95] = kHighsInf;
    lp.col_upper_[col_st1]  = kHighsInf;
    for (size_t d = 0; d < nd; d++) {
        lp.col_upper_[col_hr(d)] = kHighsInf;
    }
    lp.col_upper_[col_sg1]  = kHighsInf;
    lp.col_upper_[col_sg2]  = kHighsInf;
    lp.col_upper_[col_sp1]  = kHighsInf;
    lp.col_upper_[col_sp2]  = kHighsInf;

    // Enforce CPU disallow rules on y and x
    for (size_t b = 0; b < nb; b++) {
        if (!cpu_allowed_global || enforce_gpu_only) {
            lp.col_upper_[col_y(b, nd)] = 0.0;
        }
    }
    for (size_t p = 0; p < np; p++) {
        if (!cpu_allowed_global || (enforce_gpu_only && !in.placement_units[p].allow_cpu_only)) {
            lp.col_upper_[col_x(p, nd)] = 0.0;
        }
        if (in.placement_units[p].force_cpu_only && cpu_allowed_global) {
            for (size_t d = 0; d < nd; d++) {
                lp.col_upper_[col_x(p, d)] = 0.0;
            }
        }
    }

    // Objective scaling by mode:
    // - FIT_ADVISOR_QMODE_ELASTIC: dimensionless relative KLD (KLD / kld_scale) + separate normalized
    //   gen/pp elasticities (e_gen, e_pp) + 2-segment soft ReLU speed targets + VRAM headroom + GPU exclusion.
    // - Legacy modes preserved cleanly for backward compatibility.
    const bool is_elastic = (in.mode == FIT_ADVISOR_QMODE_ELASTIC);
    const bool speed_unconstrained = (in.mode == FIT_ADVISOR_QMODE_MIN_KLD_FOR_SPEED && in.min_gen_tps <= 0.0 && in.max_request_s <= 0.0);
    const double t_scale = (in.mode == FIT_ADVISOR_QMODE_MIN_KLD_FOR_SPEED) ? (speed_unconstrained ? 1e-5 : 1e-9)
                         : (in.mode == FIT_ADVISOR_QMODE_MIN_TIME_FOR_KLD)  ? 1.0
                         : in.time_weight;

    auto pp_of = [&](double r_us, double g_us) -> double {
        return std::max(0.0, r_us - n_gen * g_us);
    };

    double eff_kld_scale = in.kld_scale > 1e-6 ? in.kld_scale : std::max(0.025, in.base_kld + folded_base_kld + 0.01);
    double eff_ref_gen   = in.ref_gen_us_per_tok;
    double eff_ref_pp    = in.ref_pp_us_per_tok;
    if (is_elastic && (eff_ref_gen <= 1.0 || eff_ref_pp <= 1.0)) {
        // Auto-compute fast GPU0 reference step times (per single generated token & per single prompt token)
        const size_t ref_k = nd > 0 ? 0 : nd;
        double rg = rollback_step_us, rp = 0.0;
        for (size_t b = 0; b < nb; b++) {
            rg += block_gen_us[b * nk + ref_k];
            rp += pp_of(block_req_us[b * nk + ref_k], block_gen_us[b * nk + ref_k]);
        }
        for (size_t p = 0; p < np; p++) {
            rg += pu_fixed_gen_us[p * nk + ref_k];
            rp += pp_of(pu_fixed_req_us[p * nk + ref_k], pu_fixed_gen_us[p * nk + ref_k]);
        }
        for (size_t u = 0; u < nu; u++) {
            if (unit_folded[u] || unit_dev_w[u][ref_k].empty()) { continue; }
            const int mid_wid = unit_dev_w[u][ref_k][unit_dev_w[u][ref_k].size() / 2];
            rg += w_vars[(size_t) mid_wid].gen_us;
            rp += pp_of(w_vars[(size_t) mid_wid].req_us, w_vars[(size_t) mid_wid].gen_us);
        }
        if (eff_ref_gen <= 1.0) {
            eff_ref_gen = std::max(100.0, rg / std::max(1.0, tok_step * (double) batch_gen));
        }
        if (eff_ref_pp <= 1.0) {
            eff_ref_pp = std::max(10.0, rp / std::max(1.0, (double) wl.prompt_tokens));
        }
    }

    const double k_scale = is_elastic ? (1.0 / eff_kld_scale)
                         : ((in.mode == FIT_ADVISOR_QMODE_MIN_TIME_FOR_KLD) ? 1e-4 : 1.0);
    const double g_scale = is_elastic ? (in.e_gen / std::max(1.0, eff_ref_gen * tok_step * (double) batch_gen)) : 0.0;
    const double p_scale = is_elastic ? (in.e_pp  / std::max(1.0, eff_ref_pp  * std::max(1.0, (double) wl.prompt_tokens))) : 0.0;

    auto lat_cost = [&](double r_us, double g_us) -> double {
        if (is_elastic) {
            return g_scale * g_us + p_scale * pp_of(r_us, g_us);
        }
        return t_scale * (r_us * 1e-6);
    };

    for (size_t b = 0; b < nb; b++) {
        for (size_t h = 0; h < nk; h++) {
            lp.col_cost_[col_y(b, h)] = lat_cost(block_req_us[b * nk + h], block_gen_us[b * nk + h]);
        }
    }
    for (size_t b = 0; b < nt; b++) {
        for (size_t h = 0; h < nk; h++) {
            lp.col_cost_[col_step(b, h)] = lat_cost(step_req_us[h], step_gen_us[h]);
        }
    }
    for (size_t p = 0; p < np; p++) {
        for (size_t k = 0; k < nk; k++) {
            if (pu_fixed_req_us[p * nk + k] != 0.0 || pu_fixed_gen_us[p * nk + k] != 0.0) {
                lp.col_cost_[col_x(p, k)] += lat_cost(pu_fixed_req_us[p * nk + k], pu_fixed_gen_us[p * nk + k]);
            }
        }
        for (size_t d = 0; d < nd; d++) {
            lp.col_cost_[col_away_gpu(p, d)] = lat_cost(away_req_us[p * nd + d], away_gen_us[p * nd + d]);
        }
        for (size_t h = 0; h < nk; h++) {
            lp.col_cost_[col_z_cpu(p, h)] = lat_cost(zcpu_req_us[p * nk + h], zcpu_gen_us[p * nk + h]);
        }
    }
    for (size_t wid = 0; wid < w_vars.size(); wid++) {
        const auto & wv = w_vars[wid];
        lp.col_cost_[col_w(wid)] = k_scale * (wv.kld + wv.extra_cost) + lat_cost(wv.req_us, wv.gen_us);
    }
    lp.col_cost_[col_sp95] = (in.mode == FIT_ADVISOR_QMODE_MIN_TIME_FOR_KLD) ? 0.0 : (in.p95_kld_penalty * k_scale);
    lp.col_cost_[col_st1]  = (in.mode == FIT_ADVISOR_QMODE_MIN_TIME_FOR_KLD) ? 0.0 : (in.top1_drop_penalty * k_scale);

    // GPU exclusion bonus & soft VRAM headroom / soft speed ReLU costs (active in ELASTIC or when free_gpu_bonus > 0)
    // Add a small deterministic tie-breaker on col_has_any(d) favoring keeping faster / lower-index cards
    // active and freeing slower (lower memory BW / slower PCIe) or higher-index cards first when cards are near-tied.
    if (in.free_gpu_bonus > 0.0) {
        double max_score = 1.0;
        std::vector<double> card_score(nd, 1.0);
        for (size_t d = 0; d < nd; d++) {
            double bw = 1.0;
            double pcie = 1.0;
            if (d < devices.size() && devices[d].meas) {
                const auto & dm = *devices[d].meas;
                auto it = dm.matmul.find("q4_K");
                if (it != dm.matmul.end() && it->second.bytes_per_s > 0.0) {
                    bw = it->second.bytes_per_s * 1e-9;
                } else {
                    for (const auto & [k, v] : dm.matmul) {
                        if (v.supported && v.bytes_per_s > 0.0) { bw = v.bytes_per_s * 1e-9; break; }
                    }
                }
                const double h2d = dm.copy.h2d_pinned_gb_s > 0.0 ? dm.copy.h2d_pinned_gb_s : dm.copy.h2d_gb_s;
                if (h2d > 0.0) { pcie = h2d; }
            }
            // Combine memory bandwidth + PCIe link speed into a preference score (higher = better card to keep)
            card_score[d] = bw * (1.0 + 0.02 * std::min(64.0, pcie));
            max_score = std::max(max_score, card_score[d]);
        }
        // In ELASTIC mode, free_gpu_bonus is already dimensionless (fraction of baseline KLD per GPU,
        // e.g. 0.05 = willing to trade ~5% relative KLD or speed to leave 1 GPU completely free) so it
        // behaves consistently across Hybrid (KLD ~0.02) and tight VRAM-only (KLD ~0.30).
        const double fgb_scale = is_elastic ? 1.0 : k_scale;
        for (size_t d = 0; d < nd; d++) {
            const double slow_frac = std::clamp(1.0 - card_score[d] / max_score, 0.0, 1.0);
            const double idx_frac  = (nd > 1) ? ((double) d / (double) (nd - 1)) : 0.0;
            // Up to +15% higher keep-cost on the slowest card + up to +4% on highest index -> deterministic free order
            const double mult = 1.0 + 0.15 * slow_frac + 0.04 * idx_frac;
            lp.col_cost_[col_has_any(d)] += in.free_gpu_bonus * mult * fgb_scale;
        }
    }
    const bool use_headroom = (is_elastic || in.vram_headroom_penalty > 0.0) &&
                              in.vram_headroom_frac > 0.0 && in.vram_headroom_frac < 0.999 &&
                              in.vram_headroom_penalty > 0.0;
    if (use_headroom) {
        const double hr_scale = is_elastic ? 1.0 : k_scale;
        for (size_t d = 0; d < nd; d++) {
            const double cap_mib  = std::max(1.0, (double) in.budget[d] / (double) UNIT);
            const double band_mib = std::max(1.0, (1.0 - in.vram_headroom_frac) * cap_mib);
            lp.col_cost_[col_hr(d)] = (in.vram_headroom_penalty * hr_scale) / band_mib;
        }
    }
    if (is_elastic && in.target_gen_tps > 0.0) {
        lp.col_cost_[col_sg1] = in.beta_slow_1;
        lp.col_cost_[col_sg2] = std::max(0.0, in.beta_slow_2 - in.beta_slow_1);
    }
    if (is_elastic && in.target_pp_tps > 0.0) {
        lp.col_cost_[col_sp1] = 0.5 * in.beta_slow_1;
        lp.col_cost_[col_sp2] = 0.5 * std::max(0.0, in.beta_slow_2 - in.beta_slow_1);
    }

    std::vector<double>   row_lower, row_upper;
    std::vector<HighsInt> a_start, a_index;
    std::vector<double>   a_value;
    auto begin_row = [&](double lo, double hi) {
        row_lower.push_back(lo);
        row_upper.push_back(hi);
        a_start.push_back((HighsInt) a_index.size());
    };
    auto push_term = [&](HighsInt col, double val) {
        a_index.push_back(col);
        a_value.push_back(val);
    };

    // 1. One home per block, one device per placement unit
    for (size_t b = 0; b < nb; b++) {
        begin_row(1.0, 1.0);
        for (size_t h = 0; h < nk; h++) {
            push_term(col_y(b, h), 1.0);
        }
    }
    for (size_t p = 0; p < np; p++) {
        begin_row(1.0, 1.0);
        for (size_t k = 0; k < nk; k++) {
            push_term(col_x(p, k), 1.0);
        }
    }

    // 2. Couple each unfolded quant unit w[u, k, qi] to its placement_unit x[p, k] or home block y[b, k]
    for (size_t u = 0; u < nu; u++) {
        if (unit_folded[u]) {
            continue;
        }
        const auto & qu = in.quant_units[u];
        if (qu.placement_unit >= 0 && (size_t) qu.placement_unit < np) {
            const size_t p = (size_t) qu.placement_unit;
            for (size_t k = 0; k < nk; k++) {
                if (unit_dev_w[u][k].empty()) {
                    // Disallow x[p, k] if no quant option exists on device k
                    lp.col_upper_[col_x(p, k)] = 0.0;
                    continue;
                }
                begin_row(0.0, 0.0);
                for (const int wid : unit_dev_w[u][k]) {
                    push_term(col_w((size_t) wid), 1.0);
                }
                push_term(col_x(p, k), -1.0);
            }
        } else if (qu.block_idx >= 0 && (size_t) qu.block_idx < nb) {
            const size_t b = (size_t) qu.block_idx;
            for (size_t k = 0; k < nk; k++) {
                if (unit_dev_w[u][k].empty()) {
                    lp.col_upper_[col_y(b, k)] = 0.0;
                    continue;
                }
                begin_row(0.0, 0.0);
                for (const int wid : unit_dev_w[u][k]) {
                    push_term(col_w((size_t) wid), 1.0);
                }
                push_term(col_y(b, k), -1.0);
            }
        } else {
            // Unattached global quant unit: pick exactly one (k, qi)
            begin_row(1.0, 1.0);
            for (size_t k = 0; k < nk; k++) {
                for (const int wid : unit_dev_w[u][k]) {
                    push_term(col_w((size_t) wid), 1.0);
                }
            }
        }
    }

    // 3. Adjacent block crossings, off-home GPU excursions, and home-coupled CPU placements
    for (size_t b = 0; b < nt; b++) {
        for (size_t h = 0; h < nk; h++) {
            begin_row(-kHighsInf, 0.0);
            push_term(col_y(b, h), -1.0);
            push_term(col_y(b + 1, h), 1.0);
            push_term(col_step(b, h), -1.0);
        }
    }
    for (size_t p = 0; p < np; p++) {
        const int hb = in.placement_units[p].home_block;
        if (hb < 0 || (size_t) hb >= nb) {
            continue;
        }
        const size_t b = (size_t) hb;
        for (size_t d = 0; d < nd; d++) {
            begin_row(-kHighsInf, 0.0);
            push_term(col_y(b, d), -1.0);
            push_term(col_x(p, d), 1.0);
            push_term(col_away_gpu(p, d), -1.0);
        }
        begin_row(0.0, 0.0);
        push_term(col_x(p, nd), -1.0);
        for (size_t h = 0; h < nk; h++) {
            push_term(col_z_cpu(p, h), 1.0);
        }
        for (size_t h = 0; h < nk; h++) {
            begin_row(-kHighsInf, 0.0);
            push_term(col_y(b, h), -1.0);
            push_term(col_z_cpu(p, h), 1.0);
        }
    }

    // 4. Per-GPU compute+scratch state & copy buffers
    for (size_t d = 0; d < nd; d++) {
        for (size_t b = 0; b < nb; b++) {
            if (blocks[b].runs_layer) {
                begin_row(-kHighsInf, 0.0);
                push_term(col_y(b, d), 1.0);
                push_term(col_has_layer(d), -1.0);
            } else {
                begin_row(-kHighsInf, 0.0);
                push_term(col_y(b, d), 1.0);
                push_term(col_has_any(d), -1.0);
            }
        }
        begin_row(-kHighsInf, 0.0);
        push_term(col_has_layer(d), 1.0);
        push_term(col_has_any(d), -1.0);

        for (size_t p = 0; p < np; p++) {
            begin_row(-kHighsInf, 0.0);
            push_term(col_x(p, d), 1.0);
            push_term(col_has_any(d), -1.0);
        }
        // Link any unattached global quant units placed on GPU d to col_has_any(d)
        for (size_t u = 0; u < nu; u++) {
            if (unit_folded[u]) { continue; }
            const auto & qu = in.quant_units[u];
            if (qu.placement_unit < 0 && qu.block_idx < 0 && !unit_dev_w[u][d].empty()) {
                begin_row(-kHighsInf, 0.0);
                for (const int wid : unit_dev_w[u][d]) {
                    push_term(col_w((size_t) wid), 1.0);
                }
                push_term(col_has_any(d), -1.0);
            }
        }
        if (in.compute_copies[d] > 0 && in.copies_ref_bytes[d] > 0) {
            for (size_t p = 0; p < np; p++) {
                if (in.placement_units[p].home_block < 0) {
                    continue;
                }
                const double ratio = std::min(1.0, (double) in.placement_units[p].max_bytes_ref / (double) in.copies_ref_bytes[d]);
                if (ratio > 0.0) {
                    begin_row(-kHighsInf, 0.0);
                    push_term(col_copy_share(d), -1.0);
                    push_term(col_z_cpu(p, d), ratio);
                }
            }
        }
    }

    // 4b. Deterministic GPU activation dominance symmetry-breaking when free_gpu_bonus > 0:
    // If GPU `a` dominates GPU `b` on VRAM budget, matmul bandwidth, and PCIe link speed
    // (with lower index winning on near-ties within 1%), never activate `b` while `a` is empty.
    // This eliminates permutation symmetry across identical GPUs and guarantees slower/higher-index
    // cards are always freed first (e.g. 3060s before 3090s, half-PCIe cards before full-PCIe cards).
    if (in.free_gpu_bonus > 0.0 && nd > 1) {
        std::vector<double> gpu_bw(nd, 1.0), gpu_pcie(nd, 1.0);
        for (size_t d = 0; d < nd; d++) {
            if (d < devices.size() && devices[d].meas) {
                const auto & dm = *devices[d].meas;
                auto it = dm.matmul.find("q4_K");
                if (it != dm.matmul.end() && it->second.bytes_per_s > 0.0) {
                    gpu_bw[d] = it->second.bytes_per_s * 1e-9;
                } else {
                    for (const auto & [k, v] : dm.matmul) {
                        if (v.supported && v.bytes_per_s > 0.0) { gpu_bw[d] = v.bytes_per_s * 1e-9; break; }
                    }
                }
                const double h2d = dm.copy.h2d_pinned_gb_s > 0.0 ? dm.copy.h2d_pinned_gb_s : dm.copy.h2d_gb_s;
                if (h2d > 0.0) { gpu_pcie[d] = h2d; }
            }
        }
        auto strictly_or_tie_dominates = [&](size_t a, size_t b) -> bool {
            if (a == b) { return false; }
            const bool bud_ge  = (double) in.budget[a] >= 0.99 * (double) in.budget[b];
            const bool bw_ge   = gpu_bw[a]   >= 0.99 * gpu_bw[b];
            const bool pcie_ge = gpu_pcie[a] >= 0.99 * gpu_pcie[b];
            if (!bud_ge || !bw_ge || !pcie_ge) { return false; }
            const bool strict_better = (double) in.budget[a] > 1.01 * (double) in.budget[b]
                                    || gpu_bw[a]   > 1.01 * gpu_bw[b]
                                    || gpu_pcie[a] > 1.01 * gpu_pcie[b];
            return strict_better || (a < b);
        };
        for (size_t b = 0; b < nd; b++) {
            for (size_t a = 0; a < nd; a++) {
                if (strictly_or_tie_dominates(a, b) && !strictly_or_tie_dominates(b, a)) {
                    // has_any(b) <= has_any(a)
                    begin_row(-kHighsInf, 0.0);
                    push_term(col_has_any(b),  1.0);
                    push_term(col_has_any(a), -1.0);
                }
            }
        }
    }

    // 5. Per-GPU memory budgets (including ctx_fixed_bytes on layer-holding cards & folded fixed bytes)
    for (size_t d = 0; d < nd; d++) {
        begin_row(-kHighsInf, (double) in.budget[d] / (double) UNIT);
        for (size_t b = 0; b < nb; b++) {
            const int64_t b_bytes = blocks[b].ctx_bytes + block_fixed_bytes[b * nk + d];
            if (b_bytes > 0) {
                push_term(col_y(b, d), (double) b_bytes / (double) UNIT);
            }
        }
        for (size_t p = 0; p < np; p++) {
            if (pu_fixed_bytes[p * nk + d] > 0) {
                push_term(col_x(p, d), (double) pu_fixed_bytes[p * nk + d] / (double) UNIT);
            }
        }
        for (size_t wid = 0; wid < w_vars.size(); wid++) {
            if (w_vars[wid].k_idx == d && w_vars[wid].bytes > 0) {
                push_term(col_w(wid), (double) w_vars[wid].bytes / (double) UNIT);
            }
        }
        const int64_t layer_fixed = in.compute_layers[d] + (nd == 1 ? in.ctx_fixed_bytes : in.ctx_fixed_bytes / (int64_t) nd);
        const double layer_delta = (double) (layer_fixed - in.compute_store[d]) / (double) UNIT;
        if (layer_delta != 0.0) {
            push_term(col_has_layer(d), layer_delta);
        }
        const double store_mib = (double) in.compute_store[d] / (double) UNIT;
        if (store_mib != 0.0) {
            push_term(col_has_any(d), store_mib);
        }
        const double copies_mib = (double) in.compute_copies[d] / (double) UNIT;
        if (copies_mib != 0.0) {
            push_term(col_copy_share(d), copies_mib);
        }

        // Optional soft VRAM headroom ReLU: bytes_d - hr_d <= headroom_frac * budget_d
        if (use_headroom) {
            begin_row(-kHighsInf, in.vram_headroom_frac * (double) in.budget[d] / (double) UNIT);
            for (size_t b = 0; b < nb; b++) {
                const int64_t b_bytes = blocks[b].ctx_bytes + block_fixed_bytes[b * nk + d];
                if (b_bytes > 0) {
                    push_term(col_y(b, d), (double) b_bytes / (double) UNIT);
                }
            }
            for (size_t p = 0; p < np; p++) {
                if (pu_fixed_bytes[p * nk + d] > 0) {
                    push_term(col_x(p, d), (double) pu_fixed_bytes[p * nk + d] / (double) UNIT);
                }
            }
            for (size_t wid = 0; wid < w_vars.size(); wid++) {
                if (w_vars[wid].k_idx == d && w_vars[wid].bytes > 0) {
                    push_term(col_w(wid), (double) w_vars[wid].bytes / (double) UNIT);
                }
            }
            if (layer_delta != 0.0) {
                push_term(col_has_layer(d), layer_delta);
            }
            if (store_mib != 0.0) {
                push_term(col_has_any(d), store_mib);
            }
            if (copies_mib != 0.0) {
                push_term(col_copy_share(d), copies_mib);
            }
            push_term(col_hr(d), -1.0);
        }
    }

    // 6. Host CPU RAM budget (when bounded; < 0 = unlimited, 0 = zero room)
    if (cpu_allowed_global && in.host_budget >= 0) {
        begin_row(-kHighsInf, (double) in.host_budget / (double) UNIT);
        for (size_t b = 0; b < nb; b++) {
            const int64_t b_bytes = blocks[b].ctx_bytes + block_fixed_bytes[b * nk + nd];
            if (b_bytes > 0) {
                push_term(col_y(b, nd), (double) b_bytes / (double) UNIT);
            }
        }
        for (size_t p = 0; p < np; p++) {
            if (pu_fixed_bytes[p * nk + nd] > 0) {
                push_term(col_x(p, nd), (double) pu_fixed_bytes[p * nk + nd] / (double) UNIT);
            }
        }
        for (size_t wid = 0; wid < w_vars.size(); wid++) {
            if (w_vars[wid].k_idx == nd && w_vars[wid].bytes > 0) {
                push_term(col_w(wid), (double) w_vars[wid].bytes / (double) UNIT);
            }
        }
    }

    // 7. Soft-gate hinge constraints for p95_kld and top1_drop
    if (in.p95_kld_threshold > 0.0) {
        begin_row(-kHighsInf, in.p95_kld_threshold - in.base_p95 - folded_base_p95);
        for (size_t wid = 0; wid < w_vars.size(); wid++) {
            if (w_vars[wid].p95 != 0.0) {
                push_term(col_w(wid), w_vars[wid].p95);
            }
        }
        push_term(col_sp95, -1.0);
    }
    if (in.top1_drop_threshold > 0.0) {
        begin_row(-kHighsInf, in.top1_drop_threshold - in.base_top1 - folded_base_top1);
        for (size_t wid = 0; wid < w_vars.size(); wid++) {
            if (w_vars[wid].top1 != 0.0) {
                push_term(col_w(wid), w_vars[wid].top1);
            }
        }
        push_term(col_st1, -1.0);
    }

    // 8. Mode-specific speed floor or quality ceiling
    if (in.mode == FIT_ADVISOR_QMODE_MIN_KLD_FOR_SPEED) {
        if (in.min_gen_tps > 0.0) {
            const double max_step_us = (tok_step * (double) batch_gen / in.min_gen_tps) * 1e6 - rollback_step_us;
            begin_row(-kHighsInf, max_step_us);
            for (size_t wid = 0; wid < w_vars.size(); wid++) {
                if (w_vars[wid].gen_us != 0.0) {
                    push_term(col_w(wid), w_vars[wid].gen_us);
                }
            }
            for (size_t b = 0; b < nb; b++) {
                for (size_t h = 0; h < nk; h++) {
                    if (block_gen_us[b * nk + h] != 0.0) {
                        push_term(col_y(b, h), block_gen_us[b * nk + h]);
                    }
                }
            }
            for (size_t p = 0; p < np; p++) {
                for (size_t k = 0; k < nk; k++) {
                    if (pu_fixed_gen_us[p * nk + k] != 0.0) {
                        push_term(col_x(p, k), pu_fixed_gen_us[p * nk + k]);
                    }
                }
            }
            for (size_t b = 0; b < nt; b++) {
                for (size_t h = 0; h < nk; h++) {
                    if (step_gen_us[h] != 0.0) {
                        push_term(col_step(b, h), step_gen_us[h]);
                    }
                }
            }
            for (size_t p = 0; p < np; p++) {
                for (size_t d = 0; d < nd; d++) {
                    if (away_gen_us[p * nd + d] != 0.0) {
                        push_term(col_away_gpu(p, d), away_gen_us[p * nd + d]);
                    }
                }
                for (size_t h = 0; h < nk; h++) {
                    if (zcpu_gen_us[p * nk + h] != 0.0) {
                        push_term(col_z_cpu(p, h), zcpu_gen_us[p * nk + h]);
                    }
                }
            }
        }
        if (in.max_request_s > 0.0) {
            const double max_req_s = in.max_request_s - (n_gen * rollback_step_us * 1e-6);
            begin_row(-kHighsInf, max_req_s);
            for (size_t wid = 0; wid < w_vars.size(); wid++) {
                if (w_vars[wid].req_us != 0.0) {
                    push_term(col_w(wid), w_vars[wid].req_us * 1e-6);
                }
            }
            for (size_t b = 0; b < nb; b++) {
                for (size_t h = 0; h < nk; h++) {
                    if (block_req_us[b * nk + h] != 0.0) {
                        push_term(col_y(b, h), block_req_us[b * nk + h] * 1e-6);
                    }
                }
            }
            for (size_t p = 0; p < np; p++) {
                for (size_t k = 0; k < nk; k++) {
                    if (pu_fixed_req_us[p * nk + k] != 0.0) {
                        push_term(col_x(p, k), pu_fixed_req_us[p * nk + k] * 1e-6);
                    }
                }
            }
            for (size_t b = 0; b < nt; b++) {
                for (size_t h = 0; h < nk; h++) {
                    if (step_req_us[h] != 0.0) {
                        push_term(col_step(b, h), step_req_us[h] * 1e-6);
                    }
                }
            }
            for (size_t p = 0; p < np; p++) {
                for (size_t d = 0; d < nd; d++) {
                    if (away_req_us[p * nd + d] != 0.0) {
                        push_term(col_away_gpu(p, d), away_req_us[p * nd + d] * 1e-6);
                    }
                }
                for (size_t h = 0; h < nk; h++) {
                    if (zcpu_req_us[p * nk + h] != 0.0) {
                        push_term(col_z_cpu(p, h), zcpu_req_us[p * nk + h] * 1e-6);
                    }
                }
            }
        }
    } else if (in.mode == FIT_ADVISOR_QMODE_MIN_TIME_FOR_KLD) {
        begin_row(-kHighsInf, in.max_kld - in.base_kld - folded_base_kld);
        for (size_t wid = 0; wid < w_vars.size(); wid++) {
            if (w_vars[wid].kld != 0.0) {
                push_term(col_w(wid), w_vars[wid].kld);
            }
        }
    } else if (is_elastic) {
        auto emit_gen_terms = [&](double scale) {
            for (size_t wid = 0; wid < w_vars.size(); wid++) {
                if (w_vars[wid].gen_us != 0.0) { push_term(col_w(wid), w_vars[wid].gen_us * scale); }
            }
            for (size_t b = 0; b < nb; b++) {
                for (size_t h = 0; h < nk; h++) {
                    if (block_gen_us[b * nk + h] != 0.0) { push_term(col_y(b, h), block_gen_us[b * nk + h] * scale); }
                }
            }
            for (size_t p = 0; p < np; p++) {
                for (size_t k = 0; k < nk; k++) {
                    if (pu_fixed_gen_us[p * nk + k] != 0.0) { push_term(col_x(p, k), pu_fixed_gen_us[p * nk + k] * scale); }
                }
            }
            for (size_t b = 0; b < nt; b++) {
                for (size_t h = 0; h < nk; h++) {
                    if (step_gen_us[h] != 0.0) { push_term(col_step(b, h), step_gen_us[h] * scale); }
                }
            }
            for (size_t p = 0; p < np; p++) {
                for (size_t d = 0; d < nd; d++) {
                    if (away_gen_us[p * nd + d] != 0.0) { push_term(col_away_gpu(p, d), away_gen_us[p * nd + d] * scale); }
                }
                for (size_t h = 0; h < nk; h++) {
                    if (zcpu_gen_us[p * nk + h] != 0.0) { push_term(col_z_cpu(p, h), zcpu_gen_us[p * nk + h] * scale); }
                }
            }
        };
        auto emit_pp_terms = [&](double scale) {
            for (size_t wid = 0; wid < w_vars.size(); wid++) {
                const double pp = pp_of(w_vars[wid].req_us, w_vars[wid].gen_us);
                if (pp != 0.0) { push_term(col_w(wid), pp * scale); }
            }
            for (size_t b = 0; b < nb; b++) {
                for (size_t h = 0; h < nk; h++) {
                    const double pp = pp_of(block_req_us[b * nk + h], block_gen_us[b * nk + h]);
                    if (pp != 0.0) { push_term(col_y(b, h), pp * scale); }
                }
            }
            for (size_t p = 0; p < np; p++) {
                for (size_t k = 0; k < nk; k++) {
                    const double pp = pp_of(pu_fixed_req_us[p * nk + k], pu_fixed_gen_us[p * nk + k]);
                    if (pp != 0.0) { push_term(col_x(p, k), pp * scale); }
                }
            }
            for (size_t b = 0; b < nt; b++) {
                for (size_t h = 0; h < nk; h++) {
                    const double pp = pp_of(step_req_us[h], step_gen_us[h]);
                    if (pp != 0.0) { push_term(col_step(b, h), pp * scale); }
                }
            }
            for (size_t p = 0; p < np; p++) {
                for (size_t d = 0; d < nd; d++) {
                    const double pp = pp_of(away_req_us[p * nd + d], away_gen_us[p * nd + d]);
                    if (pp != 0.0) { push_term(col_away_gpu(p, d), pp * scale); }
                }
                for (size_t h = 0; h < nk; h++) {
                    const double pp = pp_of(zcpu_req_us[p * nk + h], zcpu_gen_us[p * nk + h]);
                    if (pp != 0.0) { push_term(col_z_cpu(p, h), pp * scale); }
                }
            }
        };

        if (in.target_gen_tps > 0.0) {
            const double t_tgt_step_us = (tok_step * (double) batch_gen / in.target_gen_tps) * 1e6;
            const double inv_t = 1.0 / std::max(1.0, t_tgt_step_us);
            const double rb_norm = rollback_step_us * inv_t;
            // 2-segment soft ReLU below target_gen_tps
            begin_row(-kHighsInf, 1.0 - rb_norm);
            emit_gen_terms(inv_t);
            push_term(col_sg1, -1.0);

            begin_row(-kHighsInf, (1.0 + std::max(0.01, in.soft_speed_knee)) - rb_norm);
            emit_gen_terms(inv_t);
            push_term(col_sg2, -1.0);

            if (in.hard_speed_floor) {
                begin_row(-kHighsInf, t_tgt_step_us - rollback_step_us);
                emit_gen_terms(1.0);
            }
        }
        if (in.target_pp_tps > 0.0) {
            const double t_tgt_pp_us = ((double) wl.prompt_tokens / in.target_pp_tps) * 1e6;
            const double inv_p = 1.0 / std::max(1.0, t_tgt_pp_us);
            begin_row(-kHighsInf, 1.0);
            emit_pp_terms(inv_p);
            push_term(col_sp1, -1.0);

            begin_row(-kHighsInf, 1.0 + std::max(0.01, in.soft_speed_knee));
            emit_pp_terms(inv_p);
            push_term(col_sp2, -1.0);
        }
    }

    // 8b. Mainline llama.cpp compatibility: monotonic GPU indices across consecutive layer homes
    // so -ts (tensor-split) alone represents all layer homes with ZERO -old (override-layer-device) flags!
    if (in.contiguous_layer_homes && nk > 1) {
        size_t prev_b = nb;
        for (size_t b = 0; b < nb; b++) {
            if (!blocks[b].runs_layer) { continue; }
            if (prev_b < nb) {
                begin_row(-kHighsInf, 0.0);
                for (size_t h = 1; h < nk; h++) {
                    push_term(col_y(prev_b, h),  (double) h);
                    push_term(col_y(b,      h), -(double) h);
                }
            }
            prev_b = b;
        }
    }

    // 9. Optional Trust-Region step-size cap
    if (in.max_unit_changes > 0) {
        bool any_changed = false;
        for (const auto & wv : w_vars) {
            if (wv.changed_prev) { any_changed = true; break; }
        }
        if (any_changed) {
            begin_row(-kHighsInf, (double) in.max_unit_changes);
            for (size_t wid = 0; wid < w_vars.size(); wid++) {
                if (w_vars[wid].changed_prev) {
                    push_term(col_w(wid), 1.0);
                }
            }
        }
    }

    a_start.push_back((HighsInt) a_index.size());
    lp.num_row_ = (HighsInt) row_lower.size();
    lp.row_lower_ = std::move(row_lower);
    lp.row_upper_ = std::move(row_upper);
    lp.a_matrix_.format_  = MatrixFormat::kRowwise;
    lp.a_matrix_.num_row_ = lp.num_row_;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.start_   = std::move(a_start);
    lp.a_matrix_.index_   = std::move(a_index);
    lp.a_matrix_.value_   = std::move(a_value);
    lp.sense_ = ObjSense::kMinimize;

    Highs highs;
    highs.setOptionValue("output_flag", false);
    if (in.threads > 0) {
        highs.setOptionValue("threads", in.threads);
    }
    highs.setOptionValue("time_limit", in.time_limit_s);
    highs.setOptionValue("mip_rel_gap", in.mip_rel_gap);
    if (highs.passModel(model) != HighsStatus::kOk) {
        r.error = "HiGHS rejected unified model";
        return r;
    }

    // Multi-start quality-aware greedy warm-start primal seed (~10-15 ms total):
    // Tries 7 initial GPU quant tiers (from highest quality down to smallest bytes) so GPUs never get
    // trapped packed full of tiny low-quality quants, places layer homes on fastest-PCIe GPUs first,
    // packs looped/highest-exec_count expert stacks onto store GPUs first, runs a greedy KLD + soft-gate
    // upgrade pass within VRAM/RAM/speed bounds, and hands HiGHS the lowest-objective feasible seed.
    {
        auto find_wid = [&](size_t u, size_t k, size_t qi) -> int {
            for (const int wid : unit_dev_w[u][k]) {
                if (w_vars[(size_t) wid].q_idx == qi) {
                    return wid;
                }
            }
            return -1;
        };

        // Pre-sort each unit's options by bytes ascending, and track best-KLD & unchanged options
        std::vector<std::vector<size_t>> sorted_qi(nu);
        std::vector<size_t> best_kld_qi(nu, 0), min_bytes_qi(nu, 0), unchanged_qi(nu, 0);
        for (size_t u = 0; u < nu; u++) {
            const auto & opts = in.quant_units[u].options;
            if (opts.empty()) { continue; }
            sorted_qi[u].resize(opts.size());
            std::iota(sorted_qi[u].begin(), sorted_qi[u].end(), 0);
            std::sort(sorted_qi[u].begin(), sorted_qi[u].end(), [&](size_t a, size_t b) {
                if (opts[a].bytes != opts[b].bytes) { return opts[a].bytes < opts[b].bytes; }
                return opts[a].mean_kld < opts[b].mean_kld;
            });
            min_bytes_qi[u] = sorted_qi[u].front();
            size_t bk = 0;
            for (size_t qi = 1; qi < opts.size(); qi++) {
                if (opts[qi].mean_kld < opts[bk].mean_kld - 1e-12 ||
                    (std::fabs(opts[qi].mean_kld - opts[bk].mean_kld) <= 1e-12 && opts[qi].bytes < opts[bk].bytes)) {
                    bk = qi;
                }
            }
            best_kld_qi[u] = bk;
            unchanged_qi[u] = min_bytes_qi[u];
            for (size_t qi = 0; qi < opts.size(); qi++) {
                if (!opts[qi].changed_prev) { unchanged_qi[u] = qi; break; }
            }
        }

        // Group quant units by block / placement unit for fast lookup
        std::vector<std::vector<size_t>> block_units(nb), pu_units(np);
        for (size_t u = 0; u < nu; u++) {
            const auto & qu = in.quant_units[u];
            if (qu.placement_unit >= 0 && (size_t) qu.placement_unit < np) {
                pu_units[(size_t) qu.placement_unit].push_back(u);
            } else if (qu.block_idx >= 0 && (size_t) qu.block_idx < nb) {
                block_units[(size_t) qu.block_idx].push_back(u);
            }
        }

        // Rank GPUs for layer homes by PCIe H2D bandwidth first (keeps op-offload copies on x16 cards), then compute rate
        std::vector<size_t> home_gpu_order(nd);
        std::iota(home_gpu_order.begin(), home_gpu_order.end(), 0);
        std::sort(home_gpu_order.begin(), home_gpu_order.end(), [&](size_t a, size_t b) {
            const double ha = devices[a].meas ? std::max(devices[a].meas->copy.h2d_pinned_gb_s, devices[a].meas->copy.h2d_gb_s) : 0.0;
            const double hb = devices[b].meas ? std::max(devices[b].meas->copy.h2d_pinned_gb_s, devices[b].meas->copy.h2d_gb_s) : 0.0;
            if (std::fabs(ha - hb) > 1.0) { return ha > hb; }
            return fit_advisor_device_rate(devices[a]) > fit_advisor_device_rate(devices[b]);
        });
        // Rank GPUs for weight storage by memory bandwidth
        std::vector<size_t> store_gpu_order(nd);
        std::iota(store_gpu_order.begin(), store_gpu_order.end(), 0);
        std::sort(store_gpu_order.begin(), store_gpu_order.end(), [&](size_t a, size_t b) {
            return fit_advisor_device_rate(devices[a]) > fit_advisor_device_rate(devices[b]);
        });

        // Order placement units: looped layers (exec_count > 1) FIRST, then by KLD sensitivity (highest delta KLD first!)
        std::vector<size_t> pu_order(np);
        std::iota(pu_order.begin(), pu_order.end(), 0);
        std::vector<double> pu_kld_span(np, 0.0);
        for (size_t p = 0; p < np; p++) {
            for (const size_t u : pu_units[p]) {
                const auto & opts = in.quant_units[u].options;
                if (opts.size() > 1) {
                    pu_kld_span[p] += std::max(0.0, opts[min_bytes_qi[u]].mean_kld - opts[best_kld_qi[u]].mean_kld);
                }
            }
        }
        std::sort(pu_order.begin(), pu_order.end(), [&](size_t a, size_t b) {
            const double ea = in.placement_units[a].layer < inv.layers.size() ? (double) inv.layers[in.placement_units[a].layer].exec_count : 1.0;
            const double eb = in.placement_units[b].layer < inv.layers.size() ? (double) inv.layers[in.placement_units[b].layer].exec_count : 1.0;
            if (ea != eb) { return ea > eb; } // looped layers FIRST!
            if (in.placement_units[a].allow_cpu_only != in.placement_units[b].allow_cpu_only) {
                return in.placement_units[a].allow_cpu_only < in.placement_units[b].allow_cpu_only;
            }
            return pu_kld_span[a] > pu_kld_span[b];
        });

        auto gpu_overhead = [&](size_t d, bool nl, bool na, double cs) -> int64_t {
            if (!na) { return 0; }
            const int64_t layer_fixed = in.compute_layers[d] + (nd == 1 ? in.ctx_fixed_bytes : in.ctx_fixed_bytes / (int64_t) nd);
            const int64_t base_ov = nl ? layer_fixed : in.compute_store[d];
            return base_ov + (int64_t) std::llround(cs * (double) in.compute_copies[d]);
        };

        const double max_step_us_lim = (in.mode == FIT_ADVISOR_QMODE_MIN_KLD_FOR_SPEED && in.min_gen_tps > 0.0)
            ? (tok_step * (double) batch_gen / in.min_gen_tps) * 1e6 : 1e300;
        const double max_req_us_lim = (in.mode == FIT_ADVISOR_QMODE_MIN_KLD_FOR_SPEED && in.max_request_s > 0.0)
            ? in.max_request_s * 1e6 : 1e300;
        const double max_kld_lim = (in.mode == FIT_ADVISOR_QMODE_MIN_TIME_FOR_KLD && in.max_kld > 0.0)
            ? in.max_kld : 1e300;
        const double lat_eps_seed = (in.mode == FIT_ADVISOR_QMODE_MIN_KLD_FOR_SPEED && in.min_gen_tps <= 0.0 && in.max_request_s <= 0.0)
            ? 1e-5 : 0.0;

        const double tier_fracs[] = { 1.0, 0.80, 0.65, 0.50, 0.35, 0.20, 0.0 };
        const size_t n_trials = (in.max_unit_changes > 0) ? 1 : (sizeof(tier_fracs) / sizeof(tier_fracs[0]));

        double best_seed_obj = 1e300;
        std::vector<double> best_sv;

        for (size_t tr = 0; tr < n_trials; tr++) {
            const double tf = tier_fracs[tr];
            std::vector<size_t> u_qi(nu, 0);
            for (size_t u = 0; u < nu; u++) {
                if (in.quant_units[u].options.empty()) { continue; }
                if (in.max_unit_changes > 0) {
                    u_qi[u] = unchanged_qi[u];
                } else if (in.quant_units[u].placement_unit < 0) {
                    // Dense block units (attn/norms/shexp) start high-quality on GPU unless tf == 0 fallback
                    u_qi[u] = (tf > 0.0) ? best_kld_qi[u] : min_bytes_qi[u];
                } else {
                    // Movable expert units: pick tier_frac index for GPU candidates (CPU overflow resets to min_bytes_qi)
                    const size_t nopt = sorted_qi[u].size();
                    const size_t idx  = std::min(nopt - 1, (size_t) std::llround(tf * (double) (nopt - 1)));
                    u_qi[u] = sorted_qi[u][idx];
                }
            }

            std::vector<int64_t> used_b(nk, 0);
            std::vector<bool>    has_l(nd, false), has_a(nd, false);
            std::vector<double>  c_share(nd, 0.0);
            std::vector<size_t>  b_home(nb, nd);
            std::vector<size_t>  p_dev(np, nd);

            // Step 1: Place layer homes onto GPUs (leaving room for copy buffer when CPU exists).
            // When contiguous_layer_homes is true (mainline llama.cpp: no -old), march monotonically
            // through 0 -> 1 -> ... -> nd-1 -> CPU so the warm-start seed is 100% primal-feasible!
            size_t mono_d = 0;
            for (size_t b = 0; b < nb; b++) {
                int64_t b_bytes = blocks[b].ctx_bytes;
                for (const size_t u : block_units[b]) {
                    b_bytes += (int64_t) in.quant_units[u].options[u_qi[u]].bytes;
                }
                bool placed = false;
                if (in.contiguous_layer_homes) {
                    for (size_t d = mono_d; d < nd; d++) {
                        const bool nl = has_l[d] || blocks[b].runs_layer;
                        const bool na = true;
                        const double cs = (cpu_allowed_global && !enforce_gpu_only && in.compute_copies[d] > 0) ? 1.0 : c_share[d];
                        const int64_t cap = use_headroom
                            ? (int64_t) std::llround(in.vram_headroom_frac * (double) in.budget[d])
                            : in.budget[d];
                        if (used_b[d] + b_bytes + gpu_overhead(d, nl, na, cs) <= cap) {
                            b_home[b] = d;
                            used_b[d] += b_bytes;
                            has_l[d]   = nl;
                            has_a[d]   = na;
                            c_share[d] = cs;
                            if (blocks[b].runs_layer) { mono_d = d; }
                            placed = true;
                            break;
                        }
                    }
                    if (!placed && use_headroom) {
                        for (size_t d = mono_d; d < nd; d++) {
                            const bool nl = has_l[d] || blocks[b].runs_layer;
                            const bool na = true;
                            const double cs = (cpu_allowed_global && !enforce_gpu_only && in.compute_copies[d] > 0) ? 1.0 : c_share[d];
                            if (used_b[d] + b_bytes + gpu_overhead(d, nl, na, cs) <= in.budget[d]) {
                                b_home[b] = d;
                                used_b[d] += b_bytes;
                                has_l[d]   = nl;
                                has_a[d]   = na;
                                c_share[d] = cs;
                                if (blocks[b].runs_layer) { mono_d = d; }
                                placed = true;
                                break;
                            }
                        }
                    }
                    if (!placed && blocks[b].runs_layer) { mono_d = nd; }
                } else {
                    for (const size_t d : home_gpu_order) {
                        const bool nl = has_l[d] || blocks[b].runs_layer;
                        const bool na = true;
                        const double cs = (cpu_allowed_global && !enforce_gpu_only && in.compute_copies[d] > 0) ? 1.0 : c_share[d];
                        if (used_b[d] + b_bytes + gpu_overhead(d, nl, na, cs) <= in.budget[d]) {
                            b_home[b] = d;
                            used_b[d] += b_bytes;
                            has_l[d]   = nl;
                            has_a[d]   = na;
                            c_share[d] = cs;
                            placed = true;
                            break;
                        }
                    }
                }
                if (!placed && cpu_allowed_global && !enforce_gpu_only) {
                    b_home[b] = nd;
                    used_b[nd] += b_bytes;
                } else if (!placed && nd > 0) {
                    size_t best_d = in.contiguous_layer_homes ? std::min(mono_d, nd - 1) : 0;
                    if (!in.contiguous_layer_homes) {
                        int64_t best_rem = -1e18;
                        for (size_t d = 0; d < nd; d++) {
                            const int64_t rem = in.budget[d] - used_b[d] - gpu_overhead(d, true, true, c_share[d]);
                            if (rem > best_rem) { best_rem = rem; best_d = d; }
                        }
                    }
                    b_home[b] = best_d;
                    used_b[best_d] += b_bytes;
                    has_l[best_d] = has_a[best_d] = true;
                    if (in.contiguous_layer_homes && blocks[b].runs_layer) { mono_d = best_d; }
                }
            }

            // Step 2: Pack movable expert placement units onto store-only GPUs first, then remaining GPU room
            std::fill(c_share.begin(), c_share.end(), 0.0);
            std::vector<size_t> pu_gpu_order = store_gpu_order;
            std::stable_sort(pu_gpu_order.begin(), pu_gpu_order.end(), [&](size_t a, size_t b) {
                return has_l[a] < has_l[b];
            });

            for (const size_t p : pu_order) {
                const auto & pu = in.placement_units[p];
                int64_t p_bytes = 0;
                for (const size_t u : pu_units[p]) {
                    p_bytes += (int64_t) in.quant_units[u].options[u_qi[u]].bytes;
                }
                bool placed = false;
                if (!(pu.force_cpu_only && cpu_allowed_global) &&
                    !(pu.allow_cpu_only && cpu_allowed_global && p_bytes > (int64_t) (512 * UNIT))) {
                    for (const size_t d : pu_gpu_order) {
                        const double cs_est = (has_l[d] && cpu_allowed_global && !enforce_gpu_only && in.compute_copies[d] > 0) ? 1.0 : c_share[d];
                        if (used_b[d] + p_bytes + gpu_overhead(d, has_l[d], true, cs_est) <= in.budget[d]) {
                            p_dev[p] = d;
                            used_b[d] += p_bytes;
                            has_a[d] = true;
                            placed = true;
                            break;
                        }
                    }
                }
                if (!placed) {
                    if (cpu_allowed_global && (!enforce_gpu_only || pu.allow_cpu_only)) {
                        // Overflow to CPU: start at smallest-bytes option so RAM & min_gen_tps stay feasible, then greedy-upgrade!
                        p_dev[p] = nd;
                        int64_t cpu_p_bytes = 0;
                        for (const size_t u : pu_units[p]) {
                            if (in.max_unit_changes == 0) {
                                u_qi[u] = min_bytes_qi[u];
                            }
                            cpu_p_bytes += (int64_t) in.quant_units[u].options[u_qi[u]].bytes;
                        }
                        used_b[nd] += cpu_p_bytes;
                        if (pu.home_block >= 0 && (size_t) pu.home_block < nb) {
                            const size_t hd = b_home[(size_t) pu.home_block];
                            if (hd < nd && in.copies_ref_bytes[hd] > 0) {
                                c_share[hd] = std::max(c_share[hd], std::min(1.0, (double) pu.max_bytes_ref / (double) in.copies_ref_bytes[hd]));
                            }
                        }
                    } else if (nd > 0) {
                        p_dev[p] = store_gpu_order[0];
                        used_b[p_dev[p]] += p_bytes;
                        has_a[p_dev[p]] = true;
                    }
                }
            }

            // Step 3: Compute current seed timing & quality totals
            double cur_gen_us = rollback_step_us;
            double cur_req_us = n_gen * rollback_step_us;
            double cur_kld    = in.base_kld  + folded_base_kld;
            double cur_p95    = in.base_p95  + folded_base_p95;
            double cur_top1   = in.base_top1 + folded_base_top1;
            for (size_t b = 0; b < nb; b++) {
                cur_gen_us += block_gen_us[b * nk + b_home[b]];
                cur_req_us += block_req_us[b * nk + b_home[b]];
            }
            for (size_t b = 0; b < nt; b++) {
                if (b_home[b + 1] != b_home[b]) {
                    cur_gen_us += step_gen_us[b_home[b + 1]];
                    cur_req_us += step_req_us[b_home[b + 1]];
                }
            }
            for (size_t p = 0; p < np; p++) {
                const size_t k = p_dev[p];
                cur_gen_us += pu_fixed_gen_us[p * nk + k];
                cur_req_us += pu_fixed_req_us[p * nk + k];
                const int hb = in.placement_units[p].home_block;
                if (hb >= 0 && (size_t) hb < nb) {
                    const size_t h = b_home[(size_t) hb];
                    if (k == nd) {
                        cur_gen_us += zcpu_gen_us[p * nk + h];
                        cur_req_us += zcpu_req_us[p * nk + h];
                    } else if (k != h) {
                        cur_gen_us += away_gen_us[p * nd + k];
                        cur_req_us += away_req_us[p * nd + k];
                    }
                }
            }
            int cur_changes = 0;
            for (size_t u = 0; u < nu; u++) {
                if (unit_folded[u]) { continue; }
                const auto & qu = in.quant_units[u];
                const size_t k = (qu.placement_unit >= 0) ? p_dev[(size_t) qu.placement_unit] : (qu.block_idx >= 0 ? b_home[(size_t) qu.block_idx] : nd);
                const int wid = find_wid(u, k, u_qi[u]);
                if (wid >= 0) {
                    const auto & wv = w_vars[(size_t) wid];
                    cur_gen_us += wv.gen_us;
                    cur_req_us += wv.req_us;
                    cur_kld    += wv.kld;
                    cur_p95    += wv.p95;
                    cur_top1   += wv.top1;
                    if (wv.changed_prev) { cur_changes++; }
                }
            }

            auto eval_obj = [&](double kld_v, double p95_v, double top1_v, double req_us_v, double gen_us_v) -> double {
                const double sp95 = (in.p95_kld_threshold > 0.0) ? std::max(0.0, p95_v - in.p95_kld_threshold) : 0.0;
                const double st1  = (in.top1_drop_threshold > 0.0) ? std::max(0.0, top1_v - in.top1_drop_threshold) : 0.0;
                const double q_obj = kld_v + in.p95_kld_penalty * sp95 + in.top1_drop_penalty * st1;
                if (is_elastic) {
                    double obj_v = k_scale * q_obj + lat_cost(req_us_v, gen_us_v);
                    if (in.target_gen_tps > 0.0) {
                        const double t_tgt = (tok_step * (double) batch_gen / in.target_gen_tps) * 1e6;
                        const double gn = gen_us_v / std::max(1.0, t_tgt);
                        obj_v += in.beta_slow_1 * std::max(0.0, gn - 1.0)
                               + std::max(0.0, in.beta_slow_2 - in.beta_slow_1) * std::max(0.0, gn - (1.0 + in.soft_speed_knee));
                    }
                    if (in.target_pp_tps > 0.0) {
                        const double t_tgt = ((double) wl.prompt_tokens / in.target_pp_tps) * 1e6;
                        const double pn = pp_of(req_us_v, gen_us_v) / std::max(1.0, t_tgt);
                        obj_v += 0.5 * in.beta_slow_1 * std::max(0.0, pn - 1.0)
                               + 0.5 * std::max(0.0, in.beta_slow_2 - in.beta_slow_1) * std::max(0.0, pn - (1.0 + in.soft_speed_knee));
                    }
                    return obj_v;
                }
                if (in.mode == FIT_ADVISOR_QMODE_MIN_TIME_FOR_KLD) {
                    return req_us_v * 1e-6;
                }
                if (in.mode == FIT_ADVISOR_QMODE_WEIGHTED) {
                    return q_obj + in.time_weight * (req_us_v * 1e-6);
                }
                return q_obj + lat_eps_seed * (req_us_v * 1e-6);
            };

            // Step 4: Greedy quality-objective upgrade pass (respecting VRAM, RAM, speed, and trust-region bounds)
            for (int iter = 0; iter < (int) nu * 5; iter++) {
                int best_u = -1;
                size_t best_qi = 0;
                double best_gain = 0.0;
                const double base_obj = eval_obj(cur_kld, cur_p95, cur_top1, cur_req_us, cur_gen_us);

                for (size_t u = 0; u < nu; u++) {
                    if (unit_folded[u] || in.quant_units[u].options.size() <= 1) { continue; }
                    const auto & qu = in.quant_units[u];
                    const size_t k = (qu.placement_unit >= 0) ? p_dev[(size_t) qu.placement_unit] : (qu.block_idx >= 0 ? b_home[(size_t) qu.block_idx] : nd);
                    const int wid_cur = find_wid(u, k, u_qi[u]);
                    if (wid_cur < 0) { continue; }
                    const auto & wc = w_vars[(size_t) wid_cur];
                    const int64_t cap_rem = (k < nd)
                        ? (in.budget[k] - used_b[k] - gpu_overhead(k, has_l[k], has_a[k], c_share[k]))
                        : (in.host_budget >= 0 ? (in.host_budget - used_b[nd]) : (int64_t) 1e18);

                    for (size_t qi = 0; qi < qu.options.size(); qi++) {
                        if (qi == u_qi[u]) { continue; }
                        const int wid_nxt = find_wid(u, k, qi);
                        if (wid_nxt < 0) { continue; }
                        const auto & wn = w_vars[(size_t) wid_nxt];
                        const double new_obj = eval_obj(cur_kld + wn.kld - wc.kld,
                                                        cur_p95 + wn.p95 - wc.p95,
                                                        cur_top1 + wn.top1 - wc.top1,
                                                        cur_req_us + wn.req_us - wc.req_us,
                                                        cur_gen_us + wn.gen_us - wc.gen_us);
                        const double dobj = base_obj - new_obj;
                        if (dobj <= 1e-12) { continue; }
                        const int64_t dbytes = (int64_t) wn.bytes - (int64_t) wc.bytes;
                        if (dbytes > cap_rem) { continue; }
                        const double dgen = wn.gen_us - wc.gen_us;
                        const double dreq = wn.req_us - wc.req_us;
                        if (cur_gen_us + dgen > max_step_us_lim) { continue; }
                        if (cur_req_us + dreq > max_req_us_lim) { continue; }
                        const int dchg = (wn.changed_prev ? 1 : 0) - (wc.changed_prev ? 1 : 0);
                        if (in.max_unit_changes > 0 && cur_changes + dchg > in.max_unit_changes) { continue; }

                        // Scale cost by whichever resource is tighter: VRAM/RAM bytes or gen_us latency!
                        const double byte_cost = std::max(1.0, (double) std::max<int64_t>(0, dbytes) / (double) UNIT);
                        const double gen_cost  = (max_step_us_lim < 1e200 && dgen > 0.0)
                            ? (1.0 + 10.0 * dgen / std::max(1.0, max_step_us_lim - cur_gen_us))
                            : (1.0 + std::max(0.0, dgen) * 0.002);
                        const double gain = dobj / (byte_cost * gen_cost);
                        if (gain > best_gain) {
                            best_gain = gain;
                            best_u    = (int) u;
                            best_qi   = qi;
                        }
                    }
                }
                if (best_u < 0) { break; }
                const size_t u = (size_t) best_u;
                const auto & qu = in.quant_units[u];
                const size_t k = (qu.placement_unit >= 0) ? p_dev[(size_t) qu.placement_unit] : (qu.block_idx >= 0 ? b_home[(size_t) qu.block_idx] : nd);
                const auto & wc = w_vars[(size_t) find_wid(u, k, u_qi[u])];
                const auto & wn = w_vars[(size_t) find_wid(u, k, best_qi)];
                used_b[k]   += (int64_t) wn.bytes - (int64_t) wc.bytes;
                cur_gen_us  += wn.gen_us - wc.gen_us;
                cur_req_us  += wn.req_us - wc.req_us;
                cur_kld     += wn.kld    - wc.kld;
                cur_p95     += wn.p95    - wc.p95;
                cur_top1    += wn.top1   - wc.top1;
                cur_changes += (wn.changed_prev ? 1 : 0) - (wc.changed_prev ? 1 : 0);
                u_qi[u]      = best_qi;
            }

            // Step 4b: Fast local 1-for-1 GPU<->CPU placement-unit swap polish (~2 ms):
            // Swaps a less KLD-sensitive GPU placement unit with a more sensitive CPU placement unit
            // (re-optimizing both units' quant tiers for their new device) whenever strictly feasible & better.
            if (in.max_unit_changes == 0 && cpu_allowed_global && !enforce_gpu_only && nd > 0 && np > 1) {
                auto pu_excursion_us = [&](size_t p, size_t dev, bool gen_only) -> double {
                    double t = gen_only ? pu_fixed_gen_us[p * nk + dev] : pu_fixed_req_us[p * nk + dev];
                    const int hb = in.placement_units[p].home_block;
                    if (hb >= 0 && (size_t) hb < nb) {
                        const size_t h = b_home[(size_t) hb];
                        if (dev == nd) {
                            t += gen_only ? zcpu_gen_us[p * nk + h] : zcpu_req_us[p * nk + h];
                        } else if (dev != h) {
                            t += gen_only ? away_gen_us[p * nd + dev] : away_req_us[p * nd + dev];
                        }
                    }
                    return t;
                };

                for (int sw = 0; sw < 16; sw++) {
                    const double base_obj = eval_obj(cur_kld, cur_p95, cur_top1, cur_req_us, cur_gen_us);
                    double best_dobj = 1e-7;
                    int best_pg = -1, best_pc = -1;
                    std::vector<size_t> best_pg_qis, best_pc_qis;

                    for (size_t pg = 0; pg < np; pg++) {
                        const size_t d = p_dev[pg];
                        if (d >= nd || pu_units[pg].empty()) { continue; }
                        // Current contribution of pg on GPU d
                        int64_t pg_old_b = 0;
                        double pg_old_gen = pu_excursion_us(pg, d, true);
                        double pg_old_req = pu_excursion_us(pg, d, false);
                        double pg_old_kld = 0.0, pg_old_p95 = 0.0, pg_old_t1 = 0.0;
                        for (const size_t u : pu_units[pg]) {
                            const int wid = unit_folded[u] ? -1 : find_wid(u, d, u_qi[u]);
                            if (wid >= 0) {
                                const auto & wv = w_vars[(size_t) wid];
                                pg_old_b   += (int64_t) wv.bytes;
                                pg_old_gen += wv.gen_us;
                                pg_old_req += wv.req_us;
                                pg_old_kld += wv.kld;
                                pg_old_p95 += wv.p95;
                                pg_old_t1  += wv.top1;
                            } else {
                                pg_old_b += (int64_t) in.quant_units[u].options[u_qi[u]].bytes;
                            }
                        }

                        // Target quant for pg on CPU: match ~same tier or step down to keep speed/RAM feasible
                        std::vector<size_t> pg_cpu_qis(pu_units[pg].size());
                        int64_t pg_new_b = 0;
                        double pg_new_gen = pu_excursion_us(pg, nd, true);
                        double pg_new_req = pu_excursion_us(pg, nd, false);
                        double pg_new_kld = 0.0, pg_new_p95 = 0.0, pg_new_t1 = 0.0;
                        bool pg_cpu_ok = true;
                        for (size_t i = 0; i < pu_units[pg].size(); i++) {
                            const size_t u = pu_units[pg][i];
                            const size_t qi = unit_folded[u] ? 0 : min_bytes_qi[u];
                            pg_cpu_qis[i] = qi;
                            const int wid = unit_folded[u] ? -1 : find_wid(u, nd, qi);
                            if (!unit_folded[u] && wid < 0) { pg_cpu_ok = false; break; }
                            if (wid >= 0) {
                                const auto & wv = w_vars[(size_t) wid];
                                pg_new_b   += (int64_t) wv.bytes;
                                pg_new_gen += wv.gen_us;
                                pg_new_req += wv.req_us;
                                pg_new_kld += wv.kld;
                                pg_new_p95 += wv.p95;
                                pg_new_t1  += wv.top1;
                            } else {
                                pg_new_b += (int64_t) in.quant_units[u].options[qi].bytes;
                            }
                        }
                        if (!pg_cpu_ok) { continue; }

                        const int64_t d_avail = in.budget[d] - (used_b[d] - pg_old_b) - gpu_overhead(d, has_l[d], has_a[d], c_share[d]);

                        for (size_t pc = 0; pc < np; pc++) {
                            if (p_dev[pc] != nd || in.placement_units[pc].allow_cpu_only || pu_units[pc].empty()) { continue; }
                            // Only swap same or higher exec_count onto GPU to avoid hurting speed
                            const uint32_t eg = in.placement_units[pg].layer < inv.layers.size() ? inv.layers[in.placement_units[pg].layer].exec_count : 1u;
                            const uint32_t ec = in.placement_units[pc].layer < inv.layers.size() ? inv.layers[in.placement_units[pc].layer].exec_count : 1u;
                            if (ec < eg) { continue; }

                            int64_t pc_old_b = 0;
                            double pc_old_gen = pu_excursion_us(pc, nd, true);
                            double pc_old_req = pu_excursion_us(pc, nd, false);
                            double pc_old_kld = 0.0, pc_old_p95 = 0.0, pc_old_t1 = 0.0;
                            for (const size_t u : pu_units[pc]) {
                                const int wid = unit_folded[u] ? -1 : find_wid(u, nd, u_qi[u]);
                                if (wid >= 0) {
                                    const auto & wv = w_vars[(size_t) wid];
                                    pc_old_b   += (int64_t) wv.bytes;
                                    pc_old_gen += wv.gen_us;
                                    pc_old_req += wv.req_us;
                                    pc_old_kld += wv.kld;
                                    pc_old_p95 += wv.p95;
                                    pc_old_t1  += wv.top1;
                                } else {
                                    pc_old_b += (int64_t) in.quant_units[u].options[u_qi[u]].bytes;
                                }
                            }

                            // Pack pc on GPU d at highest quality that fits in d_avail
                            std::vector<size_t> pc_gpu_qis(pu_units[pc].size());
                            int64_t pc_new_b = 0;
                            bool pc_fit = true;
                            for (size_t i = 0; i < pu_units[pc].size(); i++) {
                                const size_t u = pu_units[pc][i];
                                const size_t qi = unit_folded[u] ? 0 : min_bytes_qi[u];
                                pc_gpu_qis[i] = qi;
                                pc_new_b += (int64_t) in.quant_units[u].options[qi].bytes;
                            }
                            if (pc_new_b > d_avail) { continue; }
                            // Greedily upgrade pc's units inside d_avail
                            for (size_t i = 0; i < pu_units[pc].size(); i++) {
                                const size_t u = pu_units[pc][i];
                                if (unit_folded[u]) { continue; }
                                const int64_t rem = d_avail - pc_new_b;
                                const int64_t cur_ub = (int64_t) in.quant_units[u].options[pc_gpu_qis[i]].bytes;
                                size_t best_q = pc_gpu_qis[i];
                                double best_k = in.quant_units[u].options[best_q].mean_kld;
                                for (size_t qi = 0; qi < in.quant_units[u].options.size(); qi++) {
                                    if (find_wid(u, d, qi) < 0) { continue; }
                                    const int64_t nb_u = (int64_t) in.quant_units[u].options[qi].bytes;
                                    if (nb_u - cur_ub <= rem && in.quant_units[u].options[qi].mean_kld < best_k - 1e-12) {
                                        best_k = in.quant_units[u].options[qi].mean_kld;
                                        best_q = qi;
                                    }
                                }
                                pc_new_b += (int64_t) in.quant_units[u].options[best_q].bytes - cur_ub;
                                pc_gpu_qis[i] = best_q;
                            }

                            double pc_new_gen = pu_excursion_us(pc, d, true);
                            double pc_new_req = pu_excursion_us(pc, d, false);
                            double pc_new_kld = 0.0, pc_new_p95 = 0.0, pc_new_t1 = 0.0;
                            for (size_t i = 0; i < pu_units[pc].size(); i++) {
                                const size_t u = pu_units[pc][i];
                                const int wid = unit_folded[u] ? -1 : find_wid(u, d, pc_gpu_qis[i]);
                                if (!unit_folded[u] && wid < 0) { pc_fit = false; break; }
                                if (wid >= 0) {
                                    const auto & wv = w_vars[(size_t) wid];
                                    pc_new_gen += wv.gen_us;
                                    pc_new_req += wv.req_us;
                                    pc_new_kld += wv.kld;
                                    pc_new_p95 += wv.p95;
                                    pc_new_t1  += wv.top1;
                                }
                            }
                            if (!pc_fit) { continue; }

                            // Also check if pg on CPU can upgrade slightly within CPU RAM & speed slack!
                            const int64_t new_cpu_b = used_b[nd] - pc_old_b + pg_new_b;
                            if (in.host_budget >= 0 && new_cpu_b > in.host_budget) { continue; }
                            double new_gen = cur_gen_us - pg_old_gen - pc_old_gen + pg_new_gen + pc_new_gen;
                            double new_req = cur_req_us - pg_old_req - pc_old_req + pg_new_req + pc_new_req;
                            if (new_gen > max_step_us_lim || new_req > max_req_us_lim) { continue; }

                            // Try upgrading pg_cpu_qis with leftover speed & RAM slack
                            int64_t cpu_rem = (in.host_budget >= 0) ? (in.host_budget - new_cpu_b) : (int64_t) 1e18;
                            std::vector<size_t> try_pg_qis = pg_cpu_qis;
                            double try_pg_kld = pg_new_kld, try_pg_p95 = pg_new_p95, try_pg_t1 = pg_new_t1;
                            for (size_t i = 0; i < pu_units[pg].size(); i++) {
                                const size_t u = pu_units[pg][i];
                                if (unit_folded[u]) { continue; }
                                const auto & wc = w_vars[(size_t) find_wid(u, nd, try_pg_qis[i])];
                                size_t best_q = try_pg_qis[i];
                                double best_k = wc.kld;
                                for (size_t qi = 0; qi < in.quant_units[u].options.size(); qi++) {
                                    const int wid = find_wid(u, nd, qi);
                                    if (wid < 0) { continue; }
                                    const auto & wn = w_vars[(size_t) wid];
                                    const int64_t db = (int64_t) wn.bytes - (int64_t) wc.bytes;
                                    if (db <= cpu_rem &&
                                        new_gen + (wn.gen_us - wc.gen_us) <= max_step_us_lim &&
                                        new_req + (wn.req_us - wc.req_us) <= max_req_us_lim &&
                                        wn.kld < best_k - 1e-12) {
                                        best_k = wn.kld;
                                        best_q = qi;
                                    }
                                }
                                if (best_q != try_pg_qis[i]) {
                                    const auto & wn = w_vars[(size_t) find_wid(u, nd, best_q)];
                                    cpu_rem    -= (int64_t) wn.bytes - (int64_t) wc.bytes;
                                    new_gen    += wn.gen_us - wc.gen_us;
                                    new_req    += wn.req_us - wc.req_us;
                                    try_pg_kld += wn.kld  - wc.kld;
                                    try_pg_p95 += wn.p95  - wc.p95;
                                    try_pg_t1  += wn.top1 - wc.top1;
                                    try_pg_qis[i] = best_q;
                                }
                            }

                            // Check copy_share impact if pg moves to CPU
                            const int hb_g = in.placement_units[pg].home_block;
                            if (hb_g >= 0 && (size_t) hb_g < nb) {
                                const size_t hg = b_home[(size_t) hb_g];
                                if (hg < nd && in.copies_ref_bytes[hg] > 0) {
                                    const double cs_need = std::max(c_share[hg], std::min(1.0, (double) in.placement_units[pg].max_bytes_ref / (double) in.copies_ref_bytes[hg]));
                                    const int64_t hg_used = (hg == d) ? (used_b[d] - pg_old_b + pc_new_b) : used_b[hg];
                                    if (hg_used + gpu_overhead(hg, has_l[hg], has_a[hg], cs_need) > in.budget[hg]) { continue; }
                                }
                            }

                            const double cand_obj = eval_obj(
                                cur_kld  - pg_old_kld - pc_old_kld + try_pg_kld + pc_new_kld,
                                cur_p95  - pg_old_p95 - pc_old_p95 + try_pg_p95 + pc_new_p95,
                                cur_top1 - pg_old_t1  - pc_old_t1  + try_pg_t1  + pc_new_t1,
                                new_req, new_gen);
                            const double dobj = base_obj - cand_obj;
                            if (dobj > best_dobj) {
                                best_dobj   = dobj;
                                best_pg     = (int) pg;
                                best_pc     = (int) pc;
                                best_pg_qis = std::move(try_pg_qis);
                                best_pc_qis = std::move(pc_gpu_qis);
                            }
                        }
                    }

                    if (best_pg < 0 || best_pc < 0) { break; }
                    // Apply winning swap and recompute exact state
                    const size_t pg = (size_t) best_pg;
                    const size_t pc = (size_t) best_pc;
                    const size_t d  = p_dev[pg];
                    // Subtract old
                    cur_gen_us -= pu_excursion_us(pg, d, true)  + pu_excursion_us(pc, nd, true);
                    cur_req_us -= pu_excursion_us(pg, d, false) + pu_excursion_us(pc, nd, false);
                    for (const size_t u : pu_units[pg]) {
                        const int wid = unit_folded[u] ? -1 : find_wid(u, d, u_qi[u]);
                        if (wid >= 0) {
                            const auto & wv = w_vars[(size_t) wid];
                            used_b[d] -= (int64_t) wv.bytes; cur_gen_us -= wv.gen_us; cur_req_us -= wv.req_us;
                            cur_kld -= wv.kld; cur_p95 -= wv.p95; cur_top1 -= wv.top1;
                        } else { used_b[d] -= (int64_t) in.quant_units[u].options[u_qi[u]].bytes; }
                    }
                    for (const size_t u : pu_units[pc]) {
                        const int wid = unit_folded[u] ? -1 : find_wid(u, nd, u_qi[u]);
                        if (wid >= 0) {
                            const auto & wv = w_vars[(size_t) wid];
                            used_b[nd] -= (int64_t) wv.bytes; cur_gen_us -= wv.gen_us; cur_req_us -= wv.req_us;
                            cur_kld -= wv.kld; cur_p95 -= wv.p95; cur_top1 -= wv.top1;
                        } else { used_b[nd] -= (int64_t) in.quant_units[u].options[u_qi[u]].bytes; }
                    }
                    // Commit new devices & quants
                    p_dev[pg] = nd;
                    p_dev[pc] = d;
                    cur_gen_us += pu_excursion_us(pg, nd, true)  + pu_excursion_us(pc, d, true);
                    cur_req_us += pu_excursion_us(pg, nd, false) + pu_excursion_us(pc, d, false);
                    for (size_t i = 0; i < pu_units[pg].size(); i++) {
                        const size_t u = pu_units[pg][i];
                        u_qi[u] = best_pg_qis[i];
                        const int wid = unit_folded[u] ? -1 : find_wid(u, nd, u_qi[u]);
                        if (wid >= 0) {
                            const auto & wv = w_vars[(size_t) wid];
                            used_b[nd] += (int64_t) wv.bytes; cur_gen_us += wv.gen_us; cur_req_us += wv.req_us;
                            cur_kld += wv.kld; cur_p95 += wv.p95; cur_top1 += wv.top1;
                        } else { used_b[nd] += (int64_t) in.quant_units[u].options[u_qi[u]].bytes; }
                    }
                    for (size_t i = 0; i < pu_units[pc].size(); i++) {
                        const size_t u = pu_units[pc][i];
                        u_qi[u] = best_pc_qis[i];
                        const int wid = unit_folded[u] ? -1 : find_wid(u, d, u_qi[u]);
                        if (wid >= 0) {
                            const auto & wv = w_vars[(size_t) wid];
                            used_b[d] += (int64_t) wv.bytes; cur_gen_us += wv.gen_us; cur_req_us += wv.req_us;
                            cur_kld += wv.kld; cur_p95 += wv.p95; cur_top1 += wv.top1;
                        } else { used_b[d] += (int64_t) in.quant_units[u].options[u_qi[u]].bytes; }
                    }
                    const int hb_g = in.placement_units[pg].home_block;
                    if (hb_g >= 0 && (size_t) hb_g < nb) {
                        const size_t hg = b_home[(size_t) hb_g];
                        if (hg < nd && in.copies_ref_bytes[hg] > 0) {
                            c_share[hg] = std::max(c_share[hg], std::min(1.0, (double) in.placement_units[pg].max_bytes_ref / (double) in.copies_ref_bytes[hg]));
                        }
                    }
                }
            }

            // Step 5: Verify full primal feasibility and track the best-objective seed
            bool seed_ok = true;
            for (size_t d = 0; d < nd; d++) {
                if (used_b[d] + gpu_overhead(d, has_l[d], has_a[d], c_share[d]) > in.budget[d]) { seed_ok = false; }
            }
            if (cpu_allowed_global && in.host_budget >= 0 && used_b[nd] > in.host_budget) { seed_ok = false; }
            if (cur_gen_us > max_step_us_lim + 1.0 || cur_req_us > max_req_us_lim + 1.0) { seed_ok = false; }
            if (cur_kld > max_kld_lim + 1e-9) { seed_ok = false; }

            if (seed_ok) {
                const double seed_obj = eval_obj(cur_kld, cur_p95, cur_top1, cur_req_us, cur_gen_us);
                if (seed_obj < best_seed_obj) {
                    best_seed_obj = seed_obj;
                    best_sv.assign(n_cols, 0.0);
                    for (size_t b = 0; b < nb; b++) { best_sv[col_y(b, b_home[b])] = 1.0; }
                    for (size_t p = 0; p < np; p++) { best_sv[col_x(p, p_dev[p])] = 1.0; }
                    for (size_t d = 0; d < nd; d++) {
                        best_sv[col_has_layer(d)]  = has_l[d] ? 1.0 : 0.0;
                        best_sv[col_has_any(d)]    = has_a[d] ? 1.0 : 0.0;
                        best_sv[col_copy_share(d)] = c_share[d];
                    }
                    for (size_t b = 0; b < nt; b++) {
                        if (b_home[b + 1] != b_home[b]) { best_sv[col_step(b, b_home[b + 1])] = 1.0; }
                    }
                    for (size_t p = 0; p < np; p++) {
                        const int hb = in.placement_units[p].home_block;
                        if (hb < 0 || (size_t) hb >= nb) { continue; }
                        const size_t h = b_home[(size_t) hb];
                        if (p_dev[p] == nd) {
                            best_sv[col_z_cpu(p, h)] = 1.0;
                        } else if (p_dev[p] != h) {
                            best_sv[col_away_gpu(p, p_dev[p])] = 1.0;
                        }
                    }
                    for (size_t u = 0; u < nu; u++) {
                        if (unit_folded[u]) { continue; }
                        const auto & qu = in.quant_units[u];
                        const size_t k = (qu.placement_unit >= 0) ? p_dev[(size_t) qu.placement_unit] : (qu.block_idx >= 0 ? b_home[(size_t) qu.block_idx] : nd);
                        const int wid = find_wid(u, k, u_qi[u]);
                        if (wid >= 0) {
                            best_sv[col_w((size_t) wid)] = 1.0;
                        }
                    }
                    if (in.p95_kld_threshold > 0.0) {
                        best_sv[col_sp95] = std::max(0.0, cur_p95 - in.p95_kld_threshold);
                    }
                    if (in.top1_drop_threshold > 0.0) {
                        best_sv[col_st1] = std::max(0.0, cur_top1 - in.top1_drop_threshold);
                    }
                    if (use_headroom) {
                        for (size_t d = 0; d < nd; d++) {
                            const double tot_mib = (double) (used_b[d] + gpu_overhead(d, has_l[d], has_a[d], c_share[d])) / (double) UNIT;
                            const double hr_mib  = in.vram_headroom_frac * (double) in.budget[d] / (double) UNIT;
                            best_sv[col_hr(d)] = std::max(0.0, tot_mib - hr_mib);
                        }
                    }
                    if (is_elastic && in.target_gen_tps > 0.0) {
                        const double t_tgt = (tok_step * (double) batch_gen / in.target_gen_tps) * 1e6;
                        const double gn = cur_gen_us / std::max(1.0, t_tgt);
                        best_sv[col_sg1] = std::max(0.0, gn - 1.0);
                        best_sv[col_sg2] = std::max(0.0, gn - (1.0 + in.soft_speed_knee));
                    }
                    if (is_elastic && in.target_pp_tps > 0.0) {
                        const double t_tgt = ((double) wl.prompt_tokens / in.target_pp_tps) * 1e6;
                        const double pn = pp_of(cur_req_us, cur_gen_us) / std::max(1.0, t_tgt);
                        best_sv[col_sp1] = std::max(0.0, pn - 1.0);
                        best_sv[col_sp2] = std::max(0.0, pn - (1.0 + in.soft_speed_knee));
                    }
                }
            }
        }

        if (!best_sv.empty()) {
            HighsSolution hs;
            hs.col_value = std::move(best_sv);
            highs.setSolution(hs);
        }
    }
    const HighsStatus status = highs.run();
    r.t_solve_s = (ggml_time_us() - t0) * 1e-6;
    const HighsModelStatus mstat = highs.getModelStatus();
    if (status == HighsStatus::kError ||
        (mstat != HighsModelStatus::kOptimal && mstat != HighsModelStatus::kTimeLimit)) {
        r.error = "HiGHS infeasible or failed (" + highs.modelStatusToString(mstat) + ")";
        return r;
    }
    const auto & info = highs.getInfo();
    const auto & sol  = highs.getSolution().col_value;
    if (info.primal_solution_status != kSolutionStatusFeasible || (int) sol.size() != n_cols) {
        r.error = "HiGHS returned no feasible primal solution (" + highs.modelStatusToString(mstat) + ")";
        return r;
    }

    r.optimal    = (mstat == HighsModelStatus::kOptimal);
    r.slack_p95  = std::max(0.0, sol[col_sp95]);
    r.slack_top1 = std::max(0.0, sol[col_st1]);

    r.block_homes.assign(nb, fit_advisor_allocation::DEV_CPU);
    std::vector<int> pu_devs(np, fit_advisor_allocation::DEV_CPU);
    double tot_req_us = n_gen * rollback_step_us;
    double tot_gen_us = rollback_step_us;
    for (size_t b = 0; b < nb; b++) {
        size_t best_h = 0;
        double best_v = -1.0;
        for (size_t h = 0; h < nk; h++) {
            if (sol[col_y(b, h)] > best_v) {
                best_v = sol[col_y(b, h)];
                best_h = h;
            }
        }
        r.block_homes[b] = dev_of(best_h);
        tot_req_us += block_req_us[b * nk + best_h];
        tot_gen_us += block_gen_us[b * nk + best_h];
    }
    for (size_t p = 0; p < np; p++) {
        size_t best_k = 0;
        double best_v = -1.0;
        for (size_t k = 0; k < nk; k++) {
            if (sol[col_x(p, k)] > best_v) {
                best_v = sol[col_x(p, k)];
                best_k = k;
            }
        }
        pu_devs[p] = dev_of(best_k);
        tot_req_us += pu_fixed_req_us[p * nk + best_k];
        tot_gen_us += pu_fixed_gen_us[p * nk + best_k];
    }
    for (size_t b = 0; b < nt; b++) {
        for (size_t h = 0; h < nk; h++) {
            const double v = sol[col_step(b, h)];
            if (v > 0.5) {
                tot_req_us += step_req_us[h];
                tot_gen_us += step_gen_us[h];
            }
        }
    }
    for (size_t p = 0; p < np; p++) {
        for (size_t d = 0; d < nd; d++) {
            if (sol[col_away_gpu(p, d)] > 0.5) {
                tot_req_us += away_req_us[p * nd + d];
                tot_gen_us += away_gen_us[p * nd + d];
            }
        }
        for (size_t h = 0; h < nk; h++) {
            if (sol[col_z_cpu(p, h)] > 0.5) {
                tot_req_us += zcpu_req_us[p * nk + h];
                tot_gen_us += zcpu_gen_us[p * nk + h];
            }
        }
    }

    r.unit_devices.assign(nu, fit_advisor_allocation::DEV_CPU);
    r.unit_option_idx.assign(nu, 0);
    r.unit_types.assign(nu, GGML_TYPE_F16);
    double tot_kld  = in.base_kld  + folded_base_kld;
    double tot_p95  = in.base_p95  + folded_base_p95;
    double tot_top1 = in.base_top1 + folded_base_top1;
    size_t tot_bytes = 0, cpu_bytes = 0;

    for (size_t u = 0; u < nu; u++) {
        if (unit_folded[u]) {
            const auto & qu  = in.quant_units[u];
            const auto & opt = qu.options[0];
            const int dev = (qu.placement_unit >= 0 && (size_t) qu.placement_unit < np)
                ? pu_devs[(size_t) qu.placement_unit]
                : (qu.block_idx >= 0 && (size_t) qu.block_idx < nb ? r.block_homes[(size_t) qu.block_idx] : fit_advisor_allocation::DEV_CPU);
            r.unit_devices[u]    = dev;
            r.unit_option_idx[u] = 0;
            r.unit_types[u]      = opt.type;
            tot_bytes           += opt.bytes;
            if (dev == fit_advisor_allocation::DEV_CPU) {
                cpu_bytes += opt.bytes;
            }
            continue;
        }
        double best_v = -1.0;
        int best_wid  = -1;
        for (size_t k = 0; k < nk; k++) {
            for (const int wid : unit_dev_w[u][k]) {
                if (sol[col_w((size_t) wid)] > best_v) {
                    best_v   = sol[col_w((size_t) wid)];
                    best_wid = wid;
                }
            }
        }
        if (best_wid >= 0) {
            const auto & wv = w_vars[(size_t) best_wid];
            r.unit_devices[u]    = dev_of(wv.k_idx);
            r.unit_option_idx[u] = (int) wv.q_idx;
            r.unit_types[u]      = in.quant_units[u].options[wv.q_idx].type;
            tot_bytes           += wv.bytes;
            if (wv.k_idx == nd) {
                cpu_bytes += wv.bytes;
            }
            tot_req_us += wv.req_us;
            tot_gen_us += wv.gen_us;
            tot_kld    += wv.kld;
            tot_p95    += wv.p95;
            tot_top1   += wv.top1;
        }
    }

    // Populate fit_advisor_allocation so emit.cpp works identically for both tools!
    std::vector<int> layer_homes(n_layers_total, fit_advisor_allocation::DEV_CPU);
    for (size_t b = 0; b < nb; b++) {
        for (const uint32_t il : blocks[b].layers) {
            if (il < layer_homes.size()) {
                layer_homes[il] = r.block_homes[b];
            }
        }
    }
    r.alloc = in.base.with_layer_homes(inv, nd, layer_homes);
    for (size_t u = 0; u < nu; u++) {
        for (const size_t ti : in.quant_units[u].tensor_idx) {
            if (ti < r.alloc.tensor_device.size()) {
                r.alloc.tensor_device[ti] = r.unit_devices[u];
            }
        }
    }

    r.total_bytes      = tot_bytes;
    r.host_bytes       = cpu_bytes;
    r.pred_kld         = std::max(0.0, tot_kld);
    r.pred_p95         = std::max(0.0, tot_p95);
    r.pred_top1        = std::clamp(tot_top1, 0.0, 1.0);
    r.pred_req_us      = std::max(1.0, tot_req_us);
    r.pred_gen_step_us = std::max(1.0, tot_gen_us);
    r.pred_gen_tps     = (tok_step * (double) batch_gen) / (r.pred_gen_step_us * 1e-6);
    const double pp_us = std::max(1.0, r.pred_req_us - r.pred_gen_step_us * n_gen);
    r.pred_prompt_tps  = (double) wl.prompt_tokens / (pp_us * 1e-6);

    // Exact per-GPU allocated bytes & active GPU count (0 bytes for excluded GPUs)
    r.gpu_used_bytes.assign(nd, 0);
    r.gpus_used = 0;
    for (size_t d = 0; d < nd; d++) {
        if (sol[col_has_any(d)] <= 0.5) {
            continue;
        }
        ++r.gpus_used;
        int64_t ub = 0;
        for (size_t b = 0; b < nb; b++) {
            if (r.block_homes[b] == dev_of(d)) {
                ub += blocks[b].ctx_bytes + block_fixed_bytes[b * nk + d];
            }
        }
        for (size_t p = 0; p < np; p++) {
            if (pu_devs[p] == dev_of(d)) {
                ub += pu_fixed_bytes[p * nk + d];
            }
        }
        for (size_t u = 0; u < nu; u++) {
            if (!unit_folded[u] && r.unit_devices[u] == dev_of(d)) {
                ub += (int64_t) in.quant_units[u].options[(size_t) r.unit_option_idx[u]].bytes;
            }
        }
        const int64_t layer_fixed = in.compute_layers[d] + (nd == 1 ? in.ctx_fixed_bytes : in.ctx_fixed_bytes / (int64_t) nd);
        if (sol[col_has_layer(d)] > 0.5) {
            ub += layer_fixed;
        } else {
            ub += in.compute_store[d];
        }
        ub += (int64_t) std::llround(sol[col_copy_share(d)] * (double) in.compute_copies[d]);
        r.gpu_used_bytes[d] = (size_t) std::max<int64_t>(0, ub);
    }

    // Complete objective value including constant base KLD & rollback latency for apples-to-apples outer comparison
    const double const_obj = k_scale * (in.base_kld + folded_base_kld)
                           + lat_cost(n_gen * rollback_step_us, rollback_step_us);
    r.pred_obj = info.objective_function_value + const_obj;
    r.ok = true;
    return r;
}
