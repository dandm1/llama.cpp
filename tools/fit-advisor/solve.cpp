#include "solve.h"

#include "log.h"

#include <algorithm>
#include <cmath>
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
