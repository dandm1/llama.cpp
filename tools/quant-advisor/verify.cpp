#include "verify.h"

#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <sstream>

namespace {

std::map<std::string, ggml_type> recipe_to_tensor_overrides(const quant_advisor_inventory & inv,
                                                            const std::map<std::string, std::string> & group_types) {
    std::map<std::string, ggml_type> ov;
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
                   opts.pack_chunks, opts.op_offload, opts.n_quant_threads)) {
        return res;
    }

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
    const std::vector<ggml_type> ladder = opts.solve_opts.ladder.empty() ? quant_advisor_default_ladder() : opts.solve_opts.ladder;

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
