#include "verify.h"

#include "llama-ext.h"
#include "log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

using json = nlohmann::json;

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

std::map<std::string, double> parse_corpus_weights_csv(const std::string & csv) {
    std::map<std::string, double> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const size_t eq = item.find('=');
        if (eq == std::string::npos) { continue; }
        out[item.substr(0, eq)] = std::stod(item.substr(eq + 1));
    }
    return out;
}

std::vector<std::string> parse_csv_tokens(const std::string & csv) {
    std::vector<std::string> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        while (!item.empty() && std::isspace((unsigned char) item.front())) { item.erase(item.begin()); }
        while (!item.empty() && std::isspace((unsigned char) item.back()))  { item.pop_back(); }
        if (!item.empty()) {
            out.push_back(std::move(item));
        }
    }
    return out;
}

bool imatrix_sources_equal(const std::vector<quant_advisor_imatrix_source> & a,
                           const std::vector<quant_advisor_imatrix_source> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].label != b[i].label || a[i].path != b[i].path || std::abs(a[i].weight - b[i].weight) > 1e-12) {
            return false;
        }
    }
    return true;
}

void inspect_session_work_types_and_budget(const quant_advisor_eval_session & sess,
                                           const quant_advisor_inventory & inv,
                                           double verify_mem_gib,
                                           std::map<std::string, std::string> & work_group_types_out,
                                           size_t & verify_budget_out) {
    work_group_types_out.clear();
    for (const auto & g : inv.groups) {
        ggml_type wt = g.pinned ? g.pinned_type : GGML_TYPE_Q2_K;
        if (!g.tensor_indices.empty()) {
            const auto copies = llama_quant_get_tensors(sess.model, inv.tensors[g.tensor_indices.front()].name.c_str());
            if (!copies.empty()) {
                wt = copies.front()->type;
            }
        }
        work_group_types_out[g.id] = ggml_type_name(wt);
    }

    if (verify_mem_gib > 0.0) {
        verify_budget_out = (size_t) (verify_mem_gib * 1024.0 * 1024.0 * 1024.0);
        return;
    }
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
    verify_budget_out      = avail_vram + avail_ram;
}

void set_group_tensor_types(const quant_advisor_inventory & inv,
                            const quant_advisor_group_desc & g,
                            ggml_type req,
                            std::map<std::string, std::string> & tensor_types) {
    for (const size_t ti : g.tensor_indices) {
        if (ti < inv.tensors.size() && inv.tensors[ti].quantizable) {
            const auto & td = inv.tensors[ti];
            const ggml_type eff = quant_advisor_effective_type(td.ne, td.quantizable, td.fixed_type, req);
            tensor_types[td.name] = ggml_type_name(eff);
        }
    }
}

bool write_ini_if_requested(const std::string & ini_path, const std::string & ini_body, std::string & err) {
    if (ini_path.empty()) {
        return true;
    }
    std::ofstream f(ini_path);
    if (!f) {
        err = "verify: failed writing INI preset: " + ini_path;
        return false;
    }
    f << ini_body;
    return true;
}

quant_advisor_verify_result verify_one_with_session(
        quant_advisor_eval_session & sess,
        const quant_advisor_inventory & inv,
        quant_advisor_sensitivity & sens,
        const quant_advisor_verify_options & opts,
        const std::map<std::string, std::string> & work_group_types,
        size_t verify_budget) {
    quant_advisor_verify_result res;
    quant_advisor_hardware hw;
    quant_advisor_recipe rec;

    if (!hw.load(opts.hardware_path, res.error) ||
        !rec.load(opts.recipe_in_path, res.error)) {
        return res;
    }

    size_t cand_delta_bytes = 0;
    for (const auto & g : inv.groups) {
        const auto it_w = work_group_types.find(g.id);
        const ggml_type wt = (it_w != work_group_types.end()) ? quant_advisor_parse_type(it_w->second) : GGML_TYPE_Q2_K;
        const auto it_c = rec.group_types.find(g.id);
        if (!g.pinned && it_c != rec.group_types.end()) {
            const ggml_type ct = quant_advisor_parse_type(it_c->second);
            if (ct != GGML_TYPE_COUNT && ct != wt) {
                const size_t bw = inv.group_bytes(g, wt != GGML_TYPE_COUNT ? wt : GGML_TYPE_Q2_K);
                const size_t bc = inv.group_bytes(g, ct);
                if (bc > bw) {
                    cand_delta_bytes += (bc - bw);
                }
            }
        }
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
                                     const std::map<std::string, std::string> & gtypes,
                                     const std::map<std::string, std::string> & ttypes) {
            std::map<std::string, std::string> sub_g;
            std::map<std::string, std::string> sub_t;
            for (const size_t gi : sec_gis) {
                const auto & g = inv.groups[gi];
                const auto it = gtypes.find(g.id);
                if (it != gtypes.end()) {
                    sub_g[g.id] = it->second;
                }
                if (!ttypes.empty()) {
                    for (const size_t ti : g.tensor_indices) {
                        const auto & tname = inv.tensors[ti].name;
                        const auto tit = ttypes.find(tname);
                        if (tit != ttypes.end()) {
                            sub_t[tname] = tit->second;
                        }
                    }
                }
            }
            return recipe_to_tensor_overrides(inv, sub_g, sub_t.empty() ? nullptr : &sub_t);
        };

        const int swaps_per_sec = std::max(1, (opts.max_swap_polish + (int) sections.size() - 1) / (int) sections.size());
        quant_advisor_metrics last_metrics;
        double sum_init_kld = 0.0;
        double sum_final_kld = 0.0;

        for (size_t si = 0; si < sections.size(); ++si) {
            const auto & sec = sections[si];
            quant_advisor_metrics sec_m;
            size_t n_sw = 0;
            if (!sess.evaluate_overrides_incremental(section_overrides(sec, rec.group_types, rec.tensor_types), sec_m, n_sw, res.error)) {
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

                    auto cand_types  = rec.group_types;
                    auto cand_ttypes = rec.tensor_types;
                    cand_types[ga.id] = ggml_type_name(qa_up);
                    cand_types[gb.id] = ggml_type_name(qb_dn);
                    if (!cand_ttypes.empty()) {
                        set_group_tensor_types(inv, ga, qa_up, cand_ttypes);
                        set_group_tensor_types(inv, gb, qb_dn, cand_ttypes);
                    }
                    tried++;

                    quant_advisor_metrics sw_m;
                    size_t sw_n = 0;
                    if (!sess.evaluate_overrides_incremental(section_overrides(sec, cand_types, cand_ttypes), sw_m, sw_n, res.error)) {
                        return res;
                    }
                    const double sw_score = composite_real_score(sw_m, opts.solve_opts);
                    if (sw_score < sec_score - 1e-7) {
                        LOG_INF("%s: [Section %zu/%zu] accepted swap: %s (%s->%s) + %s (%s->%s), score %.6e -> %.6e\n",
                            __func__, si + 1, sections.size(),
                            ga.id.c_str(), ggml_type_name(qa), ggml_type_name(qa_up),
                            gb.id.c_str(), ggml_type_name(qb), ggml_type_name(qb_dn),
                            sec_score, sw_score);
                        rec.group_types  = std::move(cand_types);
                        rec.tensor_types = std::move(cand_ttypes);
                        sec_m            = std::move(sw_m);
                        sec_score        = sw_score;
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
        if (!write_ini_if_requested(opts.ini_out_path, rec.server_ini, res.error)) {
            res.ok = false;
            return res;
        }
        return res;
    }

    // Standard single-pass global verify (entire candidate recipe fits in host memory!)
    // 1. Measure true whole-model quality of the incoming recipe via incremental hot-swap
    quant_advisor_metrics cur_metrics;
    size_t n_swapped = 0;
    if (!sess.evaluate_overrides_incremental(
            recipe_to_tensor_overrides(inv, rec.group_types, rec.tensor_types.empty() ? nullptr : &rec.tensor_types),
            cur_metrics, n_swapped, res.error)) {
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
        if (prop.recipe.group_types == rec.group_types && prop.recipe.tensor_types == rec.tensor_types) {
            LOG_INF("%s: trust-region iter %d converged (no further changes)\n", __func__, iter);
            break;
        }

        // Measure REAL whole-model KLD of proposed step (delta swap: only changed tensors!)
        quant_advisor_metrics prop_metrics;
        size_t tr_swapped = 0;
        if (!sess.evaluate_overrides_incremental(
                recipe_to_tensor_overrides(inv, prop.recipe.group_types, prop.recipe.tensor_types.empty() ? nullptr : &prop.recipe.tensor_types),
                prop_metrics, tr_swapped, res.error)) {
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

            auto cand_types  = rec.group_types;
            auto cand_ttypes = rec.tensor_types;
            cand_types[ga.id] = ggml_type_name(qa_up);
            cand_types[gb.id] = ggml_type_name(qb_dn);
            if (!cand_ttypes.empty()) {
                set_group_tensor_types(inv, ga, qa_up, cand_ttypes);
                set_group_tensor_types(inv, gb, qb_dn, cand_ttypes);
            }
            swaps_tried++;

            quant_advisor_metrics swap_m;
            size_t polish_swapped = 0;
            if (!sess.evaluate_overrides_incremental(
                    recipe_to_tensor_overrides(inv, cand_types, cand_ttypes.empty() ? nullptr : &cand_ttypes),
                    swap_m, polish_swapped, res.error)) {
                return res;
            }
            const double swap_score = composite_real_score(swap_m, opts.solve_opts);
            if (swap_score < cur_score - 1e-7) {
                LOG_INF("%s: accepted paired swap (delta_swapped=%zu): %s (%s->%s) + %s (%s->%s), real_score %.6e -> %.6e\n",
                    __func__, polish_swapped, ga.id.c_str(), ggml_type_name(qa), ggml_type_name(qa_up),
                    gb.id.c_str(), ggml_type_name(qb), ggml_type_name(qb_dn), cur_score, swap_score);
                rec.group_types  = std::move(cand_types);
                rec.tensor_types = std::move(cand_ttypes);
                cur_metrics      = std::move(swap_m);
                cur_score        = swap_score;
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
    if (!write_ini_if_requested(opts.ini_out_path, rec.server_ini, res.error)) {
        res.ok = false;
        return res;
    }
    return res;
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

    if (!inv.load(opts.inventory_path, res.error) ||
        !sens.load(opts.sensitivity_path, res.error)) {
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

    std::map<std::string, std::string> work_group_types;
    size_t verify_budget = 0;
    inspect_session_work_types_and_budget(sess, inv, opts.verify_mem_gib, work_group_types, verify_budget);

    return verify_one_with_session(sess, inv, sens, opts, work_group_types, verify_budget);
}

bool quant_advisor_load_verify_batch_spec(const std::string & json_path,
                                          const quant_advisor_verify_options & base_opts,
                                          std::vector<quant_advisor_verify_batch_job> & jobs_out,
                                          std::string & err) {
    jobs_out.clear();
    std::ifstream f(json_path);
    if (!f) {
        err = "verify batch: cannot open spec file: " + json_path;
        return false;
    }
    json root;
    try {
        f >> root;
    } catch (const std::exception & e) {
        err = std::string("verify batch: failed parsing JSON: ") + e.what();
        return false;
    }

    const json * arr = nullptr;
    if (root.is_array()) {
        arr = &root;
    } else if (root.is_object() && root.contains("jobs") && root["jobs"].is_array()) {
        arr = &root["jobs"];
    } else {
        err = "verify batch: spec must be a JSON array or an object with a 'jobs' array";
        return false;
    }

    for (size_t i = 0; i < arr->size(); ++i) {
        const auto & j = (*arr)[i];
        if (!j.is_object()) {
            err = "verify batch: job #" + std::to_string(i) + " is not a JSON object";
            return false;
        }
        quant_advisor_verify_batch_job job;
        job.solve_opts = base_opts.solve_opts;
        job.label           = j.value("label", std::string("job_") + std::to_string(i + 1));
        job.hardware_path   = j.value("hardware", base_opts.hardware_path);
        job.recipe_in_path  = j.value("recipe", std::string{});
        job.recipe_out_path = j.value("out", j.value("recipe_out", std::string{}));
        job.ini_out_path    = j.value("emit_ini", j.value("ini_out", std::string{}));

        if (job.hardware_path.empty() || job.recipe_in_path.empty()) {
            err = "verify batch: job '" + job.label + "' requires 'hardware' and 'recipe'";
            return false;
        }
        if (j.contains("imatrix")) {
            if (j["imatrix"].is_string()) {
                const std::string s = j["imatrix"].get<std::string>();
                if (!s.empty()) {
                    job.imatrix_sources = quant_advisor_parse_imatrix_spec(s);
                }
            } else if (j["imatrix"].is_array()) {
                for (const auto & item : j["imatrix"]) {
                    quant_advisor_imatrix_source src;
                    src.path   = item.value("path", std::string{});
                    src.weight = item.value("weight", 1.0);
                    if (!src.path.empty()) {
                        job.imatrix_sources.push_back(std::move(src));
                    }
                }
            }
        }
        if (j.contains("corpus_weight")) {
            if (j["corpus_weight"].is_string()) {
                const std::string s = j["corpus_weight"].get<std::string>();
                if (!s.empty()) {
                    job.solve_opts.corpus_weights = parse_corpus_weights_csv(s);
                }
            } else if (j["corpus_weight"].is_object()) {
                job.solve_opts.corpus_weights.clear();
                for (auto it = j["corpus_weight"].begin(); it != j["corpus_weight"].end(); ++it) {
                    job.solve_opts.corpus_weights[it.key()] = it.value().get<double>();
                }
            }
        }
        if (j.contains("ladder") && j["ladder"].is_string()) {
            const std::string s = j["ladder"].get<std::string>();
            if (!s.empty()) {
                job.solve_opts.ladder = quant_advisor_parse_ladder(s);
            }
        }
        if (j.contains("solve_ctx")) {
            job.solve_opts.n_ctx = j["solve_ctx"].get<uint32_t>();
        }
        if (j.contains("min_gen_tps")) {
            const double tps = j["min_gen_tps"].get<double>();
            if (tps > 0.0) {
                job.solve_opts.mode        = QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED;
                job.solve_opts.min_gen_tps = tps;
            } else {
                job.solve_opts.min_gen_tps = 0.0;
            }
        }
        if (j.contains("gpus")) {
            if (j["gpus"].is_string()) {
                job.solve_opts.allowed_gpus = parse_csv_tokens(j["gpus"].get<std::string>());
            } else if (j["gpus"].is_array()) {
                job.solve_opts.allowed_gpus.clear();
                for (const auto & g : j["gpus"]) {
                    job.solve_opts.allowed_gpus.push_back(g.get<std::string>());
                }
            }
        }
        if (j.contains("gpu_only"))         { job.solve_opts.gpu_only         = j["gpu_only"].get<bool>(); }
        if (j.contains("allow_mtp"))        { job.solve_opts.allow_mtp        = j["allow_mtp"].get<bool>(); }
        if (j.contains("mtp_max_depth"))    { job.solve_opts.max_mtp_depth    = j["mtp_max_depth"].get<uint32_t>(); }
        if (j.contains("reserve_ram_gib"))  { job.solve_opts.reserve_ram_gib  = j["reserve_ram_gib"].get<double>(); }
        if (j.contains("reserve_vram_gib")) { job.solve_opts.reserve_vram_gib = j["reserve_vram_gib"].get<double>(); }
        if (j.contains("time_limit"))       { job.solve_opts.time_limit_s     = j["time_limit"].get<double>(); }
        if (j.contains("trust_iters"))      { job.max_trust_iters             = j["trust_iters"].get<int>(); }
        if (j.contains("trust_radius"))     { job.initial_trust_radius        = j["trust_radius"].get<int>(); }
        if (j.contains("swap_polish"))      { job.max_swap_polish             = j["swap_polish"].get<int>(); }

        jobs_out.push_back(std::move(job));
    }
    return true;
}

bool quant_advisor_verify_batch(const quant_advisor_verify_options & base_opts,
                                const std::vector<quant_advisor_verify_batch_job> & jobs,
                                std::vector<quant_advisor_verify_result> & results_out,
                                std::string & err) {
    results_out.clear();
    if (jobs.empty()) {
        return true;
    }

    quant_advisor_inventory inv;
    quant_advisor_sensitivity sens;
    if (!inv.load(base_opts.inventory_path, err) ||
        !sens.load(base_opts.sensitivity_path, err)) {
        return false;
    }

    // Initialize the working model & eval session ONCE for the entire batch!
    std::vector<quant_advisor_imatrix_source> active_imat =
        !jobs[0].imatrix_sources.empty() ? jobs[0].imatrix_sources : base_opts.imatrix_sources;

    LOG_INF("%s: initializing single-load verify session for %zu batch job(s)\n", __func__, jobs.size());
    quant_advisor_eval_session sess;
    if (!sess.init(base_opts.work_model_path, base_opts.source_gguf_path, base_opts.ref_model_path,
                   active_imat, base_opts.corpora, base_opts.n_ctx, base_opts.n_batch,
                   base_opts.n_gpu_layers, base_opts.n_threads, err, base_opts.source_opts,
                   base_opts.parse_special, base_opts.save_ref_logits_path, base_opts.load_ref_logits_path,
                   base_opts.tensor_buft_overrides, /*skip_determinism_check=*/false,
                   base_opts.pack_chunks, base_opts.op_offload, base_opts.n_quant_threads, base_opts.work_model_type,
                   /*load_mtp=*/false, base_opts.split_mode)) {
        return false;
    }

    std::map<std::string, std::string> work_group_types;
    size_t verify_budget = 0;
    inspect_session_work_types_and_budget(sess, inv, base_opts.verify_mem_gib, work_group_types, verify_budget);

    results_out.resize(jobs.size());
    int n_failed = 0;
    std::string first_fail;

    for (size_t i = 0; i < jobs.size(); ++i) {
        const auto & job = jobs[i];
        LOG_INF("%s: === [Batch %zu/%zu] verifying %s (%s) ===\n",
            __func__, i + 1, jobs.size(), job.label.c_str(), job.recipe_in_path.c_str());

        // Re-blend imatrix in host RAM (<0.1s) only when this job uses different imatrix weights/files
        const auto & want_imat = !job.imatrix_sources.empty() ? job.imatrix_sources : base_opts.imatrix_sources;
        if (!imatrix_sources_equal(active_imat, want_imat)) {
            if (want_imat.empty()) {
                sess.imatrix     = quant_advisor_blended_imatrix{};
                sess.has_imatrix = false;
                active_imat.clear();
            } else {
                quant_advisor_blended_imatrix new_imat;
                std::string im_err;
                if (!quant_advisor_blend_imatrix(want_imat, new_imat, im_err)) {
                    results_out[i].ok    = false;
                    results_out[i].error = "imatrix blend failed: " + im_err;
                    LOG_ERR("%s: [%s] %s\n", __func__, job.label.c_str(), results_out[i].error.c_str());
                    if (first_fail.empty()) { first_fail = job.label + ": " + results_out[i].error; }
                    n_failed++;
                    continue;
                }
                sess.imatrix     = std::move(new_imat);
                sess.has_imatrix = true;
                active_imat      = want_imat;
            }
        }

        quant_advisor_verify_options job_opts = base_opts;
        job_opts.hardware_path   = job.hardware_path;
        job_opts.recipe_in_path  = job.recipe_in_path;
        job_opts.recipe_out_path = job.recipe_out_path;
        job_opts.ini_out_path    = job.ini_out_path;
        job_opts.imatrix_sources = want_imat;
        job_opts.solve_opts      = job.solve_opts;
        if (job.max_trust_iters      >= 0) { job_opts.max_trust_iters      = job.max_trust_iters; }
        if (job.initial_trust_radius >= 0) { job_opts.initial_trust_radius = job.initial_trust_radius; }
        if (job.max_swap_polish      >= 0) { job_opts.max_swap_polish      = job.max_swap_polish; }

        results_out[i] = verify_one_with_session(sess, inv, sens, job_opts, work_group_types, verify_budget);

        // Ensure swaps are always cleanly reset before the next job even if this job returned early on error
        if (!sess.active_guard.saved.empty()) {
            std::string r_err;
            sess.reset_incremental_swaps(r_err);
        }

        if (!results_out[i].ok) {
            LOG_ERR("%s: [%s] verify failed: %s\n", __func__, job.label.c_str(), results_out[i].error.c_str());
            if (first_fail.empty()) { first_fail = job.label + ": " + results_out[i].error; }
            n_failed++;
        }
    }

    if (n_failed > 0) {
        err = std::to_string(n_failed) + "/" + std::to_string(jobs.size()) + " batch verify job(s) failed (first: " + first_fail + ")";
        return false;
    }
    return true;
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
