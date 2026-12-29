#include "verify.h"

#include "llama-ext.h"
#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <set>
#include <sstream>

namespace {

std::map<std::string, ggml_type> recipe_to_tensor_overrides(const quant_advisor_inventory & inv,
                                                            const std::map<std::string, std::string> & group_types,
                                                            const std::map<std::string, std::string> * tensor_types = nullptr) {
    std::map<std::string, ggml_type> ov;
    if (tensor_types && !tensor_types->empty()) {
        for (const auto & td : inv.tensors) {
            if (!td.quantizable) {
                continue;
            }
            const auto it = tensor_types->find(td.name);
            if (it != tensor_types->end()) {
                const ggml_type req = quant_advisor_parse_type(it->second);
                if (req != GGML_TYPE_COUNT) {
                    ov[td.name] = quant_advisor_effective_type(td.ne, td.quantizable, td.fixed_type, req);
                }
            }
        }
        if (!ov.empty()) {
            return ov;
        }
    }
    for (const auto & g : inv.groups) {
        const auto it = group_types.find(g.id);
        if (it == group_types.end()) {
            continue;
        }
        const ggml_type req = quant_advisor_parse_type(it->second);
        if (req == GGML_TYPE_COUNT) {
            continue;
        }
        for (const size_t ti : g.tensor_indices) {
            const auto & td = inv.tensors[ti];
            if (!td.quantizable) {
                continue;
            }
            ov[td.name] = quant_advisor_effective_type(td.ne, td.quantizable, td.fixed_type, req);
        }
    }
    return ov;
}

double composite_real_score(const quant_advisor_metrics & m, const quant_advisor_solve_options & opts) {
    const auto cm = m.weighted(opts.corpus_weights);
    const double s_p95  = std::max(0.0, cm.p95_kld   - opts.p95_kld_threshold);
    const double s_top1 = std::max(0.0, cm.top1_drop - opts.top1_drop_threshold);
    return cm.mean_kld + opts.p95_kld_penalty * s_p95 + opts.top1_drop_penalty * s_top1;
}

std::string shell_quote(const std::string & s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out += c;
        }
    }
    out += "'";
    return out;
}

} // namespace

std::vector<std::vector<size_t>> quant_advisor_partition_verify_sections(
        const quant_advisor_inventory & inv,
        const std::map<std::string, std::string> & work_group_types,
        const std::map<std::string, std::string> & cand_group_types,
        size_t budget_bytes) {
    auto group_delta = [&](size_t gi) -> size_t {
        const auto & g = inv.groups[gi];
        const auto it_w = work_group_types.find(g.id);
        const auto it_c = cand_group_types.find(g.id);
        if (it_c == cand_group_types.end()) {
            return 0;
        }
        const ggml_type wt = it_w != work_group_types.end() ? quant_advisor_parse_type(it_w->second) : GGML_TYPE_Q2_K;
        const ggml_type ct = quant_advisor_parse_type(it_c->second);
        if (ct == GGML_TYPE_COUNT || ct == wt) {
            return 0;
        }
        const size_t bw = inv.group_bytes(g, wt != GGML_TYPE_COUNT ? wt : GGML_TYPE_Q2_K);
        const size_t bc = inv.group_bytes(g, ct);
        return bc > bw ? (bc - bw) : 0;
    };

    std::vector<size_t> all_movable;
    size_t total_delta = 0;
    for (size_t gi = 0; gi < inv.groups.size(); ++gi) {
        if (!inv.groups[gi].pinned && cand_group_types.count(inv.groups[gi].id)) {
            all_movable.push_back(gi);
            total_delta += group_delta(gi);
        }
    }
    if (all_movable.empty()) {
        return {};
    }
    if (budget_bytes == 0 || total_delta <= budget_bytes) {
        return { std::move(all_movable) };
    }

    auto exec_regime = [&](size_t gi) -> uint32_t {
        const auto & g = inv.groups[gi];
        if (g.layer_begin >= 0 && (size_t) g.layer_begin < inv.layer_exec_count.size()) {
            return std::max(1u, inv.layer_exec_count[(size_t) g.layer_begin]);
        }
        return 1u;
    };

    // Keep paired [layer_begin, layer_end) bands together whenever they fit in budget
    struct span_blk {
        int32_t             layer_begin = -1;
        int32_t             layer_end   = -1;
        uint32_t            regime      = 1;
        std::vector<size_t> gis;
        size_t              delta_bytes = 0;
    };
    std::map<std::pair<int32_t, int32_t>, span_blk> by_span;
    for (const size_t gi : all_movable) {
        const auto & g = inv.groups[gi];
        auto & sp = by_span[{ g.layer_begin, g.layer_end }];
        sp.layer_begin = g.layer_begin;
        sp.layer_end   = g.layer_end;
        sp.regime      = exec_regime(gi);
        sp.gis.push_back(gi);
        sp.delta_bytes += group_delta(gi);
    }

    std::vector<span_blk> blocks;
    for (auto & [_, sp] : by_span) {
        if (sp.delta_bytes > budget_bytes && sp.gis.size() > 1) {
            for (const size_t gi : sp.gis) {
                span_blk s;
                s.layer_begin = sp.layer_begin;
                s.layer_end   = sp.layer_end;
                s.regime      = sp.regime;
                s.gis         = { gi };
                s.delta_bytes = group_delta(gi);
                blocks.push_back(std::move(s));
            }
        } else {
            blocks.push_back(std::move(sp));
        }
    }

    std::vector<std::vector<size_t>> sections;
    std::vector<size_t> cur;
    size_t cur_b = 0;
    uint32_t cur_reg = 0;
    for (const auto & blk : blocks) {
        const bool reg_change = !cur.empty() && blk.regime != cur_reg;
        const bool over_mem   = !cur.empty() && (cur_b + blk.delta_bytes > budget_bytes);
        if (reg_change || over_mem) {
            sections.push_back(std::move(cur));
            cur.clear();
            cur_b = 0;
        }
        if (cur.empty()) {
            cur_reg = blk.regime;
        }
        cur.insert(cur.end(), blk.gis.begin(), blk.gis.end());
        cur_b += blk.delta_bytes;
    }
    if (!cur.empty()) {
        sections.push_back(std::move(cur));
    }
    return sections;
}

quant_advisor_verify_result quant_advisor_verify(const quant_advisor_verify_options & opts) {
    quant_advisor_verify_result res;
    quant_advisor_inventory inv;
    quant_advisor_sensitivity sens;
    quant_advisor_hardware hw;
    quant_advisor_recipe rec;

    if (!inv.load(opts.inventory_path, res.error) ||
        !sens.load(opts.sensitivity_path, res.error) ||
        !hw.load(opts.hardware_path, res.error) ||
        !rec.load(opts.recipe_in_path, res.error)) {
        return res;
    }

    quant_advisor_eval_session sess;
    if (!sess.init(opts.work_model_path, opts.source_gguf_path, opts.ref_model_path,
                   opts.imatrix_sources, opts.corpora, opts.n_ctx, opts.n_batch,
                   opts.n_gpu_layers, opts.n_threads, res.error, opts.source_opts,
                   opts.parse_special, opts.save_ref_logits_path, opts.load_ref_logits_path,
                   opts.tensor_buft_overrides, /*skip_determinism_check=*/false,
                   opts.pack_chunks, opts.op_offload, opts.n_quant_threads, opts.work_model_type,
                   /*load_mtp=*/false, opts.split_mode)) {
        return res;
    }

    // Inspect working model's loaded group types & host headroom to decide automatically between
    // global single-pass verify vs. block-coordinate section fallback (when candidate exceeds host RAM+VRAM).
    std::map<std::string, std::string> work_group_types;
    size_t cand_delta_bytes = 0;
    for (const auto & g : inv.groups) {
        ggml_type wt = g.pinned ? g.pinned_type : GGML_TYPE_Q2_K;
        if (!g.tensor_indices.empty()) {
            const auto copies = llama_quant_get_tensors(sess.model, inv.tensors[g.tensor_indices.front()].name.c_str());
            if (!copies.empty()) {
                wt = copies.front()->type;
            }
        }
        work_group_types[g.id] = ggml_type_name(wt);
        const auto it_c = rec.group_types.find(g.id);
        if (!g.pinned && it_c != rec.group_types.end()) {
            const ggml_type ct = quant_advisor_parse_type(it_c->second);
            if (ct != GGML_TYPE_COUNT && ct != wt) {
                const size_t bw = inv.group_bytes(g, wt);
                const size_t bc = inv.group_bytes(g, ct);
                if (bc > bw) {
                    cand_delta_bytes += (bc - bw);
                }
            }
        }
    }

    size_t verify_budget = 0;
    if (opts.verify_mem_gib > 0.0) {
        verify_budget = (size_t) (opts.verify_mem_gib * 1024.0 * 1024.0 * 1024.0);
    } else {
        size_t avail_vram = 0;
        bool first_gpu = true;
        for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(di);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
            size_t fb = 0, tb = 0;
            ggml_backend_dev_memory(dev, &fb, &tb);
            const size_t res_b = first_gpu ? (12ull * 1024 * 1024 * 1024) : (4ull * 1024 * 1024 * 1024);
            if (fb > res_b) { avail_vram += (fb - res_b); }
            first_gpu = false;
        }
        const size_t raw_ram   = llama_get_memory_available();
        const size_t ram_res   = 16ull * 1024 * 1024 * 1024;
        const size_t avail_ram = raw_ram > ram_res ? (raw_ram - ram_res) : 0;
        verify_budget = avail_vram + avail_ram;
    }

    const auto sections = quant_advisor_partition_verify_sections(inv, work_group_types, rec.group_types, verify_budget);
    const std::vector<ggml_type> ladder = opts.solve_opts.ladder.empty() ? quant_advisor_default_ladder() : opts.solve_opts.ladder;

    if (sections.size() > 1) {
        // Automatic block-coordinate section fallback when candidate recipe exceeds host memory!
        res.used_section_fallback = true;
        res.sections_verified     = (int) sections.size();
        LOG_INF("%s: candidate delta (%.2f GiB) exceeds host verify headroom (%.2f GiB) -> auto-falling back to %zu-section block-coordinate verify\n",
            __func__,
            (double) cand_delta_bytes / (1024.0 * 1024.0 * 1024.0),
            (double) verify_budget    / (1024.0 * 1024.0 * 1024.0),
            sections.size());

        auto section_overrides = [&](const std::vector<size_t> & sec_gis,
                                     const std::map<std::string, std::string> & gtypes) {
            std::map<std::string, std::string> sub;
            for (const size_t gi : sec_gis) {
                const auto & id = inv.groups[gi].id;
                const auto it = gtypes.find(id);
                if (it != gtypes.end()) {
                    sub[id] = it->second;
                }
            }
            return recipe_to_tensor_overrides(inv, sub);
        };

        const int swaps_per_sec = std::max(1, (opts.max_swap_polish + (int) sections.size() - 1) / (int) sections.size());
        quant_advisor_metrics last_metrics;
        double sum_init_kld = 0.0;
        double sum_final_kld = 0.0;

        for (size_t si = 0; si < sections.size(); ++si) {
            const auto & sec = sections[si];
            quant_advisor_metrics sec_m;
            size_t n_sw = 0;
            if (!sess.evaluate_overrides_incremental(section_overrides(sec, rec.group_types), sec_m, n_sw, res.error)) {
                return res;
            }
            double sec_score = composite_real_score(sec_m, opts.solve_opts);
            const double sec_init_kld = sec_m.weighted(opts.solve_opts.corpus_weights).mean_kld;
            sum_init_kld += sec_init_kld;

            LOG_INF("%s: [Section %zu/%zu] %zu groups (swapped %zu tensors): real KLD=%.6e p95=%.6e top1=%.4f\n",
                __func__, si + 1, sections.size(), sec.size(), n_sw,
                sec_init_kld, sec_m.overall.p95_kld, sec_m.overall.top1_drop);

            int tried = 0;
            for (size_t a_i = 0; a_i < sec.size() && tried < swaps_per_sec; ++a_i) {
                const auto & ga = inv.groups[sec[a_i]];
                const ggml_type qa = quant_advisor_parse_type(rec.group_types[ga.id]);
                auto it_a = std::find(ladder.begin(), ladder.end(), qa);
                if (it_a == ladder.end() || std::next(it_a) == ladder.end()) { continue; }
                const ggml_type qa_up = *std::next(it_a);
                const int64_t d_up = (int64_t) inv.group_bytes(ga, qa_up) - (int64_t) inv.group_bytes(ga, qa);

                for (size_t b_i = sec.size(); b_i-- > 0 && tried < swaps_per_sec; ) {
                    if (b_i == a_i) { continue; }
                    const auto & gb = inv.groups[sec[b_i]];
                    if (rec.group_devices[ga.id] != rec.group_devices[gb.id]) { continue; }
                    const ggml_type qb = quant_advisor_parse_type(rec.group_types[gb.id]);
                    auto it_b = std::find(ladder.begin(), ladder.end(), qb);
                    if (it_b == ladder.end() || it_b == ladder.begin()) { continue; }
                    const ggml_type qb_dn = *std::prev(it_b);
                    const int64_t d_dn = (int64_t) inv.group_bytes(gb, qb) - (int64_t) inv.group_bytes(gb, qb_dn);
                    if (d_dn < d_up) { continue; }

                    auto cand_types = rec.group_types;
                    cand_types[ga.id] = ggml_type_name(qa_up);
                    cand_types[gb.id] = ggml_type_name(qb_dn);
                    tried++;

                    quant_advisor_metrics sw_m;
                    size_t sw_n = 0;
                    if (!sess.evaluate_overrides_incremental(section_overrides(sec, cand_types), sw_m, sw_n, res.error)) {
                        return res;
                    }
                    const double sw_score = composite_real_score(sw_m, opts.solve_opts);
                    if (sw_score < sec_score - 1e-7) {
                        LOG_INF("%s: [Section %zu/%zu] accepted swap: %s (%s->%s) + %s (%s->%s), score %.6e -> %.6e\n",
                            __func__, si + 1, sections.size(),
                            ga.id.c_str(), ggml_type_name(qa), ggml_type_name(qa_up),
                            gb.id.c_str(), ggml_type_name(qb), ggml_type_name(qb_dn),
                            sec_score, sw_score);
                        rec.group_types = std::move(cand_types);
                        sec_m           = std::move(sw_m);
                        sec_score       = sw_score;
                        res.swaps_accepted++;
                        if (!opts.recipe_out_path.empty()) {
                            std::string ck_err;
                            rec.save(opts.recipe_out_path, ck_err);
                        }
                        break;
                    }
                }
            }
            sum_final_kld += sec_m.weighted(opts.solve_opts.corpus_weights).mean_kld;
            last_metrics   = sec_m;
        }

        std::string reset_err;
        sess.reset_incremental_swaps(reset_err);

        rec.verified         = true;
        rec.verified_metrics = last_metrics;
        quant_advisor_format_recipe_outputs(inv, hw, opts.solve_opts, rec);

        res.initial_real_kld = sum_init_kld / (double) sections.size();
        res.final_real_kld   = sum_final_kld / (double) sections.size();
        res.recipe           = rec;
        res.ok               = true;
        if (!opts.recipe_out_path.empty()) {
            if (!rec.save(opts.recipe_out_path, res.error)) {
                res.ok = false;
                return res;
            }
        }
        return res;
    }

    // Standard single-pass global verify (entire candidate recipe fits in host memory!)
    // 1. Measure true whole-model quality of the incoming recipe via incremental hot-swap
    quant_advisor_metrics cur_metrics;
    size_t n_swapped = 0;
    if (!sess.evaluate_overrides_incremental(recipe_to_tensor_overrides(inv, rec.group_types), cur_metrics, n_swapped, res.error)) {
        return res;
    }
    double cur_score = composite_real_score(cur_metrics, opts.solve_opts);
    res.initial_real_kld = cur_metrics.weighted(opts.solve_opts.corpus_weights).mean_kld;
    res.interaction_ratio = rec.predicted_metrics.mean_kld > 1e-9
        ? (res.initial_real_kld / rec.predicted_metrics.mean_kld)
        : 1.0;

    LOG_INF("%s: initial recipe (swapped %zu tensors): real KLD=%.6e (predicted=%.6e, interaction_ratio=%.2fx, p95=%.6e, top1_drop=%.4f)\n",
        __func__, n_swapped, res.initial_real_kld, rec.predicted_metrics.mean_kld, res.interaction_ratio,
        cur_metrics.overall.p95_kld, cur_metrics.overall.top1_drop);

    // 2. Trust-Region Sequential MILP: re-linearize locally around current recipe & verify every step on real KLD
    int K = std::max(1, opts.initial_trust_radius);

    for (int iter = 0; iter < opts.max_trust_iters && K >= 1; ++iter) {
        quant_advisor_solve_options tr_opts = opts.solve_opts;
        tr_opts.prev_group_types  = rec.group_types;
        tr_opts.max_group_changes = K;

        auto prop = quant_advisor_solve(inv, sens, hw, tr_opts);
        if (!prop.ok) {
            LOG_WRN("%s: trust-region iter %d (K=%d) infeasible: %s\n", __func__, iter, K, prop.error.c_str());
            K /= 2;
            continue;
        }
        if (prop.recipe.group_types == rec.group_types) {
            LOG_INF("%s: trust-region iter %d converged (no further group changes)\n", __func__, iter);
            break;
        }

        // Measure REAL whole-model KLD of proposed step (delta swap: only changed groups!)
        quant_advisor_metrics prop_metrics;
        size_t tr_swapped = 0;
        if (!sess.evaluate_overrides_incremental(recipe_to_tensor_overrides(inv, prop.recipe.group_types), prop_metrics, tr_swapped, res.error)) {
            return res;
        }
        const double prop_score = composite_real_score(prop_metrics, opts.solve_opts);
        const double actual_imp = cur_score - prop_score;
        const double pred_imp   = std::max(1e-9, rec.predicted_metrics.mean_kld - prop.recipe.predicted_metrics.mean_kld);
        const double rho        = actual_imp / pred_imp;

        LOG_INF("%s: TR iter %d (K=%d, delta_swapped=%zu): real_score %.6e -> %.6e (actual_imp=%+.6e, rho=%.2f)\n",
            __func__, iter, K, tr_swapped, cur_score, prop_score, actual_imp, rho);

        if (actual_imp > 0.0 && rho >= opts.min_accept_rho) {
            rec         = std::move(prop.recipe);
            cur_metrics = std::move(prop_metrics);
            cur_score   = prop_score;
            res.trust_iters_accepted++;
            if (!opts.recipe_out_path.empty()) {
                std::string ck_err;
                rec.save(opts.recipe_out_path, ck_err);
            }
        } else {
            // Destructive cross-layer interference detected -> reject and shrink trust region
            K /= 2;
        }
    }

    // 3. Budget-neutral whole-model paired swap polish (upgrade 1 group + downgrade 1 group on same device)
    std::vector<size_t> movable_groups;
    for (size_t gi = 0; gi < inv.groups.size(); ++gi) {
        if (!inv.groups[gi].pinned && rec.group_types.count(inv.groups[gi].id)) {
            movable_groups.push_back(gi);
        }
    }

    int swaps_tried = 0;
    for (size_t a_i = 0; a_i < movable_groups.size() && swaps_tried < opts.max_swap_polish; ++a_i) {
        const auto & ga = inv.groups[movable_groups[a_i]];
        const ggml_type qa = quant_advisor_parse_type(rec.group_types[ga.id]);
        auto it_a = std::find(ladder.begin(), ladder.end(), qa);
        if (it_a == ladder.end() || std::next(it_a) == ladder.end()) {
            continue;
        }
        const ggml_type qa_up = *std::next(it_a);
        const int64_t delta_bytes_up = (int64_t) inv.group_bytes(ga, qa_up) - (int64_t) inv.group_bytes(ga, qa);

        // Find a partner group on the same device whose 1-step downgrade frees >= delta_bytes_up
        for (size_t b_i = movable_groups.size(); b_i-- > 0 && swaps_tried < opts.max_swap_polish; ) {
            if (b_i == a_i) {
                continue;
            }
            const auto & gb = inv.groups[movable_groups[b_i]];
            if (rec.group_devices[ga.id] != rec.group_devices[gb.id]) {
                continue;
            }
            const ggml_type qb = quant_advisor_parse_type(rec.group_types[gb.id]);
            auto it_b = std::find(ladder.begin(), ladder.end(), qb);
            if (it_b == ladder.end() || it_b == ladder.begin()) {
                continue;
            }
            const ggml_type qb_dn = *std::prev(it_b);
            const int64_t delta_bytes_dn = (int64_t) inv.group_bytes(gb, qb) - (int64_t) inv.group_bytes(gb, qb_dn);
            if (delta_bytes_dn < delta_bytes_up) {
                continue;
            }

            auto cand_types = rec.group_types;
            cand_types[ga.id] = ggml_type_name(qa_up);
            cand_types[gb.id] = ggml_type_name(qb_dn);
            swaps_tried++;

            quant_advisor_metrics swap_m;
            size_t polish_swapped = 0;
            if (!sess.evaluate_overrides_incremental(recipe_to_tensor_overrides(inv, cand_types), swap_m, polish_swapped, res.error)) {
                return res;
            }
            const double swap_score = composite_real_score(swap_m, opts.solve_opts);
            if (swap_score < cur_score - 1e-7) {
                LOG_INF("%s: accepted paired swap (delta_swapped=%zu): %s (%s->%s) + %s (%s->%s), real_score %.6e -> %.6e\n",
                    __func__, polish_swapped, ga.id.c_str(), ggml_type_name(qa), ggml_type_name(qa_up),
                    gb.id.c_str(), ggml_type_name(qb), ggml_type_name(qb_dn), cur_score, swap_score);
                rec.group_types = std::move(cand_types);
                cur_metrics     = std::move(swap_m);
                cur_score       = swap_score;
                res.swaps_accepted++;
                break;
            }
        }
    }

    // Cleanly restore model tensors and release standalone swap buffers
    std::string reset_err;
    sess.reset_incremental_swaps(reset_err);

    // Finalize verified recipe & append record into sensitivity.json institutional memory
    rec.verified         = true;
    rec.verified_metrics = cur_metrics;
    quant_advisor_format_recipe_outputs(inv, hw, opts.solve_opts, rec);

    res.final_real_kld = cur_metrics.weighted(opts.solve_opts.corpus_weights).mean_kld;
    res.recipe         = rec;
    res.ok             = true;

    quant_advisor_verified_record vr;
    vr.recipe_hash       = rec.hash();
    vr.target_host       = rec.target_host;
    vr.bpw               = rec.predicted_bpw;
    vr.predicted_kld     = rec.predicted_metrics.mean_kld;
    vr.interaction_ratio = rec.predicted_metrics.mean_kld > 1e-9 ? (res.final_real_kld / rec.predicted_metrics.mean_kld) : 1.0;
    vr.actual_metrics    = cur_metrics;
    vr.group_types       = rec.group_types;
    sens.verified_recipes.push_back(std::move(vr));

    std::string save_err;
    sens.save(opts.sensitivity_path, save_err);
    if (!opts.recipe_out_path.empty()) {
        if (!rec.save(opts.recipe_out_path, res.error)) {
            res.ok = false;
            return res;
        }
    }
    return res;
}

bool quant_advisor_build(const quant_advisor_build_options & opts, std::string & cmd_out, std::string & err) {
    quant_advisor_recipe rec;
    if (!rec.load(opts.recipe_path, err)) {
        return false;
    }
    if (opts.source_gguf_path.empty() || opts.output_gguf_path.empty()) {
        err = "source_gguf_path and output_gguf_path are required";
        return false;
    }

    if (std::filesystem::is_directory(opts.source_gguf_path)) {
        // Direct streaming safetensors -> custom quantized GGUF (zero intermediate BF16 GGUF!)
        const std::string repo   = quant_advisor_detect_repo_root(opts.source_opts.repo_root);
        const std::string script = (std::filesystem::path(repo) / "tools" / "quant-advisor" / "build_from_safetensors.py").string();
        if (!std::filesystem::is_regular_file(script)) {
            err = "cannot locate build_from_safetensors.py at " + script;
            return false;
        }
        const std::string py = quant_advisor_detect_python(opts.source_opts.python_bin);
        std::ostringstream cmd;
        cmd << shell_quote(py) << " " << shell_quote(script)
            << " --model-dir " << shell_quote(opts.source_gguf_path)
            << " --repo-root " << shell_quote(repo)
            << " --recipe "    << shell_quote(opts.recipe_path)
            << " --out "       << shell_quote(opts.output_gguf_path);
        if (!opts.imatrix_path.empty()) {
            cmd << " --imatrix " << shell_quote(opts.imatrix_path);
        }
        if (opts.source_opts.no_merge_shared) {
            cmd << " --no-merge-shared";
        }
        if (!opts.source_opts.lora_path.empty()) {
            cmd << " --lora " << shell_quote(opts.source_opts.lora_path)
                << " --lora-scale " << opts.source_opts.lora_scale;
        }
        if (opts.dry_run) {
            cmd << " --dry-run";
        }
        cmd_out = cmd.str();
        if (opts.dry_run) {
            return true;
        }
        LOG_INF("%s: streaming custom GGUF directly from safetensors dir %s\n", __func__, opts.source_gguf_path.c_str());
        const int rc = std::system(cmd_out.c_str());
        if (rc != 0) {
            err = "build_from_safetensors.py exited with status " + std::to_string(rc);
            return false;
        }
        return true;
    }

    std::ostringstream cmd;
    cmd << shell_quote(opts.quantize_bin) << " --allow-requantize";
    if (!opts.imatrix_path.empty()) {
        cmd << " --imatrix " << shell_quote(opts.imatrix_path);
    }
    for (const auto & [tname, ttype] : rec.tensor_types) {
        cmd << " --tensor-type " << shell_quote(tname + "=" + ttype);
    }
    cmd << " " << shell_quote(opts.source_gguf_path)
        << " " << shell_quote(opts.output_gguf_path)
        << " Q4_K_M";
    if (opts.n_threads > 0) {
        cmd << " " << opts.n_threads;
    }

    cmd_out = cmd.str();
    if (opts.dry_run) {
        return true;
    }

    LOG_INF("%s: executing llama-quantize (%zu explicit tensor overrides)\n", __func__, rec.tensor_types.size());
    const int rc = std::system(cmd_out.c_str());
    if (rc != 0) {
        err = "llama-quantize exited with status " + std::to_string(rc);
        return false;
    }
    return true;
}
