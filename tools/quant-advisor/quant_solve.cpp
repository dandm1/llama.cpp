#include "quant_solve.h"

#include "Highs.h"
#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <set>
#include <sstream>

namespace {

constexpr int64_t MB = 1024ll * 1024ll;

// Analytical KV cache bytes per trunk layer for (n_ctx, type_k, type_v)
int64_t kv_bytes_per_layer(const quant_advisor_inventory & inv, uint32_t n_ctx, ggml_type tk, ggml_type tv) {
    const uint32_t hdk = inv.head_size > 0 ? inv.head_size : 128;
    const uint32_t hdv = inv.head_size_v > 0 ? inv.head_size_v : hdk;
    const uint32_t nkv = inv.is_mla ? 1u : std::max(1u, inv.n_head_kv);
    const size_t k_row = ggml_row_size(tk, (int64_t) hdk * nkv);
    const size_t v_row = ggml_row_size(tv, (int64_t) hdv * nkv);
    return (int64_t) ((k_row + v_row) * (size_t) n_ctx);
}

// Interpolate seconds per stack byte for a single fit_advisor_moe_rate entry at batch b
double interp_moe_spb_ubatch(const fit_advisor_moe_rate & mr, uint32_t b) {
    auto it = mr.points.lower_bound((int) b);
    if (it == mr.points.end()) {
        return mr.points.rbegin()->second * ((double) b / (double) mr.points.rbegin()->first);
    }
    if (it == mr.points.begin() || it->first == (int) b) {
        return it->second;
    }
    auto prev = std::prev(it);
    const double t = (double) ((int) b - prev->first) / (double) (it->first - prev->first);
    return prev->second + t * (it->second - prev->second);
}

// Effective fraction of an MoE stack's weight bytes read/processed across batch b tokens
double moe_active_stack_frac(int n_expert, int n_expert_used, uint32_t b) {
    if (n_expert <= 0 || n_expert_used <= 0) {
        return 1.0;
    }
    const double p = std::clamp((double) n_expert_used / (double) n_expert, 1e-4, 1.0);
    if (b <= 1) {
        return p;
    }
    // Expected fraction of distinct experts touched by b tokens, blending bandwidth (distinct)
    // and compute (total token-expert pairs) smoothly across batch sizes
    const double distinct = 1.0 - std::pow(1.0 - p, (double) b);
    return std::max(p, distinct);
}

// Compute seconds per weight byte from a device's matmul or moe rate table at batch b
double rate_s_per_byte(const fit_advisor_device_measurements * meas,
                       const quant_advisor_inventory & inv,
                       fit_advisor_tensor_kind kind,
                       ggml_type type,
                       uint32_t batch) {
    if (!meas) {
        return 1e-10; // ~10 GB/s fallback
    }
    const uint32_t b = std::max(1u, batch);
    if (kind == FIT_ADVISOR_TENSOR_FFN_EXPS && inv.is_moe()) {
        const fit_advisor_moe_rate * mr = meas->find_moe(type, (int) inv.n_expert, (int) inv.n_expert_used,
                                                         (int64_t) inv.n_embd, (int64_t) inv.n_ff_exp);
        if (mr && mr->supported && !mr->points.empty()) {
            return interp_moe_spb_ubatch(*mr, b) / (double) b;
        }

        // Cross-geometry interpolation: collect all measured MoE entries for this quant type,
        // normalize each to seconds-per-active-byte, and log-linearly interpolate on expert
        // matrix size log2(k * m) (clamped to [min, max] measured size for safe extrapolation).
        const std::string tprefix = std::string(ggml_type_name(type)) + "/";
        const std::string texact  = ggml_type_name(type);
        struct moe_sample {
            double log_elems;
            double spb_active;
        };
        std::vector<moe_sample> samples;
        for (const auto & [key, val] : meas->moe) {
            if (!val.supported || val.points.empty() || val.n_expert <= 0 || val.n_expert_used <= 0) {
                continue;
            }
            if (key != texact && key.rfind(tprefix, 0) != 0) {
                continue;
            }
            const double elems = (val.k > 0 && val.m > 0) ? (double) val.k * (double) val.m : 4e6;
            const double af    = moe_active_stack_frac(val.n_expert, val.n_expert_used, b);
            const double spb_u = interp_moe_spb_ubatch(val, b);
            if (af > 0.0 && spb_u > 0.0) {
                samples.push_back({ std::log2(std::max(1.0, elems)), spb_u / af });
            }
        }
        if (!samples.empty()) {
            std::sort(samples.begin(), samples.end(),
                [](const moe_sample & a, const moe_sample & b_s) { return a.log_elems < b_s.log_elems; });
            const double target_elems = (inv.n_embd > 0 && inv.n_ff_exp > 0)
                ? (double) inv.n_embd * (double) inv.n_ff_exp : 4e6;
            const double target_log   = std::log2(std::max(1.0, target_elems));
            double spb_active = samples.front().spb_active;
            if (target_log <= samples.front().log_elems || samples.size() == 1) {
                spb_active = samples.front().spb_active;
            } else if (target_log >= samples.back().log_elems) {
                spb_active = samples.back().spb_active;
            } else {
                for (size_t i = 1; i < samples.size(); ++i) {
                    if (target_log <= samples[i].log_elems) {
                        const double denom = samples[i].log_elems - samples[i - 1].log_elems;
                        const double w = denom > 1e-6 ? (target_log - samples[i - 1].log_elems) / denom : 0.0;
                        spb_active = samples[i - 1].spb_active + w * (samples[i].spb_active - samples[i - 1].spb_active);
                        break;
                    }
                }
            }
            const double target_af = moe_active_stack_frac((int) inv.n_expert, (int) inv.n_expert_used, b);
            return (spb_active * target_af) / (double) b;
        }
    }

    const auto it = meas->matmul.find(ggml_type_name(type));
    if (it != meas->matmul.end() && it->second.supported && it->second.bytes_per_s > 0.0) {
        const double spb = fit_advisor_s_per_byte(it->second, b);
        if (kind == FIT_ADVISOR_TENSOR_FFN_EXPS && inv.is_moe()) {
            const double active = inv.n_expert > 0 ? (double) inv.n_expert_used / (double) inv.n_expert : 1.0;
            // For prompt batches, expected distinct experts touched scales towards coverage (~0.6 at large batch)
            const double touched = b <= 1 ? active : std::min(0.65, 1.0 - std::pow(1.0 - active, (double) b));
            return spb * touched / (double) b;
        }
        return spb;
    }

    // Fallback to device's best measured bandwidth
    double best_bw = 0.0;
    for (const auto & [k, r] : meas->matmul) {
        if (r.supported && r.bytes_per_s > best_bw) {
            best_bw = r.bytes_per_s;
        }
    }
    const double bw = best_bw > 0.0 ? best_bw : 50e9;
    const double active = (kind == FIT_ADVISOR_TENSOR_FFN_EXPS && inv.is_moe())
        ? (double) inv.n_expert_used / (double) inv.n_expert
        : 1.0;
    return active / (bw * (double) b);
}

// Microseconds per request for group `g` quantized to `q` sitting on device `dev_idx`
double group_request_us(const quant_advisor_inventory & inv,
                        const quant_advisor_group_desc & g,
                        ggml_type q,
                        size_t g_bytes,
                        const fit_advisor_device_measurements * meas,
                        const fit_advisor_workload & wl,
                        uint32_t gen_batch,
                        uint32_t n_gen_steps) {
    // Account for Loop Transformer execution multiplicity (exec_count = 2 for shared Loop layers)
    double avg_exec = 1.0;
    if (g.layer_begin >= 0 && g.layer_end > g.layer_begin && !inv.layer_exec_count.empty()) {
        double sum_e = 0.0;
        int cnt = 0;
        for (int32_t il = g.layer_begin; il < g.layer_end && (size_t) il < inv.layer_exec_count.size(); ++il) {
            sum_e += (double) std::max(1u, inv.layer_exec_count[(size_t) il]);
            ++cnt;
        }
        if (cnt > 0) {
            avg_exec = sum_e / (double) cnt;
        }
    }

    // Token / per-layer embedding tables use GET_ROWS (reads ~1 row per token, not a full matmul!)
    if (g.kind == FIT_ADVISOR_TENSOR_TOKEN_EMBD) {
        const double row_frac = 1.0 / 65536.0;
        const double spb_tg = rate_s_per_byte(meas, inv, g.kind, q, 1);
        const double tg_step_us = (double) g_bytes * row_frac * spb_tg * (double) gen_batch * 1e6;
        const double pp_us      = (double) g_bytes * row_frac * spb_tg * (double) wl.prompt_tokens * 1e6;
        return pp_us + tg_step_us * (double) n_gen_steps;
    }

    const uint32_t n_pp_ubatches = std::max(1u, (wl.prompt_tokens + wl.n_ubatch - 1) / std::max(1u, wl.n_ubatch));
    if (g.kind == FIT_ADVISOR_TENSOR_TOKEN_EMBD) {
        const double row_frac = 1.0 / 65536.0;
        const double spb_tg = rate_s_per_byte(meas, inv, g.kind, q, 1);
        return (double) g_bytes * row_frac * spb_tg * (double) gen_batch * 1e6;
    }
    const double spb_tg = rate_s_per_byte(meas, inv, g.kind, q, gen_batch);
    const double spb_pp = rate_s_per_byte(meas, inv, g.kind, q, wl.n_ubatch);

    const double tg_step_us = (double) g_bytes * spb_tg * (double) gen_batch * 1e6 * avg_exec;
    const double pp_us      = (double) g_bytes * spb_pp * (double) wl.n_ubatch * 1e6 * (double) n_pp_ubatches * avg_exec;

    return pp_us + tg_step_us * (double) n_gen_steps;
}

double group_gen_step_us(const quant_advisor_inventory & inv,
                         const quant_advisor_group_desc & g,
                         ggml_type q,
                         size_t g_bytes,
                         const fit_advisor_device_measurements * meas,
                         uint32_t gen_batch) {
    double avg_exec = 1.0;
    if (g.layer_begin >= 0 && g.layer_end > g.layer_begin && !inv.layer_exec_count.empty()) {
        double sum_e = 0.0;
        int cnt = 0;
        for (int32_t il = g.layer_begin; il < g.layer_end && (size_t) il < inv.layer_exec_count.size(); ++il) {
            sum_e += (double) std::max(1u, inv.layer_exec_count[(size_t) il]);
            ++cnt;
        }
        if (cnt > 0) {
            avg_exec = sum_e / (double) cnt;
        }
    }
    if (g.kind == FIT_ADVISOR_TENSOR_TOKEN_EMBD) {
        const double row_frac = 1.0 / 65536.0;
        const double spb_tg = rate_s_per_byte(meas, inv, g.kind, q, 1);
        return (double) g_bytes * row_frac * spb_tg * (double) gen_batch * 1e6;
    }
    const double spb_tg = rate_s_per_byte(meas, inv, g.kind, q, gen_batch);
    return (double) g_bytes * spb_tg * (double) gen_batch * 1e6 * avg_exec;
}

// Quality cost lookup for (group, type) from anchor (falls back to scaled MSE or monotone bpw estimate)
struct group_quality_cost {
    double mean_kld  = 0.0;
    double p95_kld   = 0.0;
    double top1_drop = 0.0;
};

group_quality_cost lookup_group_quality(const quant_advisor_anchor * anchor,
                                        const quant_advisor_group_desc & g,
                                        ggml_type q,
                                        const std::map<std::string, double> & corpus_weights) {
    group_quality_cost out;
    if (g.pinned) {
        return out;
    }
    if (anchor) {
        const auto * pe = anchor->find(g.id, q);
        if (pe && pe->kld_probed) {
            const auto cm = pe->delta.weighted(corpus_weights);
            out.mean_kld  = cm.mean_kld;
            out.p95_kld   = cm.p95_kld;
            out.top1_drop = cm.top1_drop;
            return out;
        }
        if (pe && pe->imatrix_mse > 0.0) {
            // Tier-0 fallback if KLD was not probed for this pair
            out.mean_kld  = pe->imatrix_mse;
            out.p95_kld   = pe->imatrix_mse * 3.0;
            out.top1_drop = std::min(1.0, std::sqrt(pe->imatrix_mse) * 0.2);
            return out;
        }
    }
    // Conservative monotonic fallback based on effective bits per weight
    const double bpw = 8.0 * (double) ggml_type_size(q) / (double) std::max<int64_t>(1, ggml_blck_size(q));
    const double pen = std::max(0.0, std::pow(2.0, 5.0 - bpw) * 1e-4);
    out.mean_kld  = pen;
    out.p95_kld   = pen * 3.0;
    out.top1_drop = pen * 2.0;
    return out;
}

// Build canonical -old and -ot strings + llama-quantize command
std::string build_quantize_cmd(const quant_advisor_recipe & r, const quant_advisor_solve_options & opts) {
    std::ostringstream ss;
    ss << "llama-quantize --allow-requantize";
    if (!opts.imatrix_hint.empty()) {
        ss << " --imatrix " << opts.imatrix_hint;
    }
    // Emit per-tensor overrides (sorted deterministically)
    for (const auto & [tname, ttype] : r.tensor_types) {
        ss << " --tensor-type " << tname << "=" << ttype;
    }
    ss << " " << opts.source_gguf_hint << " " << opts.output_gguf_hint << " Q4_K_M";
    return ss.str();
}

std::string escape_regex_literal(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (const char c : s) {
        if (c == '.' || c == '+' || c == '*' || c == '?' || c == '^' || c == '$' ||
            c == '(' || c == ')' || c == '[' || c == ']' || c == '{' || c == '}' || c == '|' || c == '\\') {
            out.push_back('\\');
        }
        out.push_back(c);
    }
    return out;
}

std::string build_server_ini(const quant_advisor_inventory & inv,
                             const quant_advisor_recipe & r,
                             const quant_advisor_solve_options & opts) {
    std::ostringstream ss;
    ss << "[" << (r.model_name.empty() ? "model" : r.model_name) << "-" << r.target_host << "]\n";
    ss << "model = " << opts.output_gguf_hint << "\n";
    ss << "ctx-size = " << r.n_ctx << "\n";
    ss << "parallel = " << r.n_slots << "\n";
    ss << "ubatch-size = " << r.n_ubatch << "\n";
    ss << "cache-type-k = " << ggml_type_name(r.kv_type_k) << "\n";
    ss << "cache-type-v = " << ggml_type_name(r.kv_type_v) << "\n";
    ss << "flash-attn = " << (r.flash_attn ? "on" : "off") << "\n";
    ss << "fit = off\n";
    ss << "n-gpu-layers = 999\n";

    bool has_cpu_placement = false;
    for (const auto & [gid, dev] : r.group_devices) {
        if (dev == "CPU") { has_cpu_placement = true; break; }
    }
    if (!has_cpu_placement) {
        for (const auto & [il, dev] : r.layer_homes) {
            if (dev == "CPU") { has_cpu_placement = true; break; }
        }
    }
    if (has_cpu_placement) {
        ss << "load-mode = none\n";
    }

    if (!opts.allowed_gpus.empty()) {
        std::vector<std::string> gpu_list;
        for (const auto & g : opts.allowed_gpus) {
            if (g != "none" && g != "NONE") {
                gpu_list.push_back(g);
            }
        }
        if (!gpu_list.empty()) {
            ss << "device = ";
            for (size_t i = 0; i < gpu_list.size(); ++i) {
                if (i > 0) { ss << ","; }
                ss << gpu_list[i];
            }
            ss << "\n";
        }
    }
    if (opts.reserve_ram_gib > 0.0 || opts.reserve_vram_gib > 0.0) {
        ss << "; coexistence reserves: ram=" << opts.reserve_ram_gib << " GiB, vram=" << opts.reserve_vram_gib << " GiB/GPU\n";
    }
    if (r.use_mtp && r.mtp_draft_n > 0) {
        ss << "spec-type = draft-mtp\n";
        ss << "spec-draft-n-max = " << r.mtp_draft_n << "\n";
    }
    // Emit layer-device overrides (-old)
    if (!r.layer_homes.empty()) {
        ss << "override-layer-device = ";
        bool first = true;
        for (const auto & [il, dev] : r.layer_homes) {
            if (!first) { ss << ","; }
            first = false;
            ss << il << "=" << dev;
        }
        ss << "\n";
    }
    // Emit compact override-tensor (-ot) regexes for every group placed away from its layer home (plus global tensors)
    // Grouped by (device, tensor_suffix) to match llama-fit-advisor's compact ^blk\.(L1|L2)\.suffix$=DEV format.
    std::map<std::pair<std::string, std::string>, std::set<int32_t>> layer_ot; // (dev, suffix) -> sorted layers
    std::vector<std::pair<std::string, std::string>> global_ot;                // (dev, exact tensor name)
    for (const auto & g : inv.groups) {
        const auto git = r.group_devices.find(g.id);
        if (git == r.group_devices.end()) {
            continue;
        }
        const std::string & dev = git->second;
        for (const size_t ti : g.tensor_indices) {
            if (ti >= inv.tensors.size()) {
                continue;
            }
            const auto & td = inv.tensors[ti];
            if (td.layer >= 0) {
                const auto lhit = r.layer_homes.find((uint32_t) td.layer);
                if (lhit != r.layer_homes.end() && lhit->second == dev) {
                    continue; // already lands on this layer's home device via override-layer-device
                }
                const std::string prefix = "blk." + std::to_string(td.layer) + ".";
                if (td.name.rfind(prefix, 0) == 0) {
                    layer_ot[{ dev, td.name.substr(prefix.size()) }].insert(td.layer);
                } else {
                    global_ot.emplace_back(dev, td.name);
                }
            } else {
                global_ot.emplace_back(dev, td.name);
            }
        }
    }
    std::vector<std::string> ot_rules;
    for (const auto & [dev, tname] : global_ot) {
        ot_rules.push_back("^" + escape_regex_literal(tname) + "$=" + dev);
    }
    for (const auto & [key, layers] : layer_ot) {
        const auto & [dev, suffix] = key;
        std::ostringstream ls;
        bool first_l = true;
        for (const int32_t l : layers) {
            if (!first_l) { ls << "|"; }
            first_l = false;
            ls << l;
        }
        ot_rules.push_back("^blk\\.(" + ls.str() + ")\\." + escape_regex_literal(suffix) + "$=" + dev);
    }
    if (!ot_rules.empty()) {
        ss << "override-tensor = ";
        for (size_t i = 0; i < ot_rules.size(); ++i) {
            if (i > 0) { ss << ","; }
            ss << ot_rules[i];
        }
        ss << "\n";
    }
    return ss.str();
}

// Inner solve for one fixed outer key (kv_type, ubatch, use_mtp, mtp_type, mtp_depth)
quant_advisor_solve_result solve_single_key(const quant_advisor_inventory & inv,
                                            const quant_advisor_sensitivity & sens,
                                            const quant_advisor_hardware & hw,
                                            const quant_advisor_solve_options & opts,
                                            ggml_type kv_k,
                                            ggml_type kv_v,
                                            uint32_t ubatch,
                                            bool use_mtp,
                                            ggml_type mtp_type_override,
                                            uint32_t mtp_depth_in,
                                            const quant_advisor_mtp_corpus_stats * mtp_stats,
                                            double mtp_accept_fallback,
                                            double mtp_decay_fallback,
                                            const quant_advisor_anchor * anchor) {
    quant_advisor_solve_result res;
    const size_t n_dev = hw.devices.size();
    if (n_dev == 0) {
        res.error = "hardware profile has no devices";
        return res;
    }

    fit_advisor_workload wl = fit_advisor_workload::preset(opts.workload);
    wl.n_ubatch    = ubatch;
    wl.concurrency = std::max(1u, opts.n_slots);
    wl.use_mtp     = use_mtp;
    wl.mtp_accept  = mtp_accept_fallback;
    wl.mtp_decay   = mtp_decay_fallback;

    const uint32_t mtp_depth = use_mtp ? std::max(1u, mtp_depth_in) : 0u;
    const double   tok_step  = use_mtp
        ? (mtp_stats ? mtp_stats->tokens_per_step(mtp_depth) : wl.tokens_per_step(mtp_depth))
        : 1.0;
    const uint32_t gen_batch   = wl.concurrency * (1u + mtp_depth);
    const uint32_t n_gen_steps = std::max(1u, (uint32_t) std::ceil((double) wl.gen_tokens / std::max(1.0, tok_step)));

    // KV quality delta from sensitivity.json
    quant_advisor_corpus_metrics kv_q;
    for (const auto & ke : sens.kv_entries) {
        if (ke.type_k == kv_k && ke.type_v == kv_v) {
            kv_q = ke.delta.weighted(opts.corpus_weights);
            break;
        }
    }

    // Lookup device measurement pointers
    std::vector<const fit_advisor_device_measurements *> dev_meas(n_dev, nullptr);
    for (size_t d = 0; d < n_dev; ++d) {
        const auto it = hw.measurements.devices.find(hw.devices[d].fingerprint_key);
        if (it != hw.measurements.devices.end()) {
            dev_meas[d] = &it->second;
        }
    }

    const std::vector<ggml_type> ladder = opts.ladder.empty() ? quant_advisor_default_ladder() : opts.ladder;
    const size_t n_groups = inv.groups.size();
    const uint32_t n_layers = inv.n_layer + (use_mtp ? inv.n_layer_nextn : 0u);
    const int64_t kv_per_full_layer = kv_bytes_per_layer(inv, opts.n_ctx, kv_k, kv_v);

    // Detect hybrid recurrent/linear-attention layers (e.g. Qwen3.5/3.8/4 DeltaNet, Jamba):
    // When `inv.mem_profiles` has a dynamically measured no_alloc llama.cpp breakdown for (kv_k, kv_v),
    // use the EXACT measured context cache (which automatically includes KV + DSA indexer + SSM + SWA + future caches)
    // and exact measured compute buffer size! Otherwise fall back to the analytical formula.
    const quant_advisor_mem_profile_entry * mem_prof = inv.find_mem_profile(kv_k, kv_v);
    std::vector<int64_t> layer_kv_bytes(n_layers, kv_per_full_layer);
    {
        std::vector<bool> has_ssm(n_layers, false);
        std::vector<bool> has_full_kv(n_layers, false);
        for (const auto & td : inv.tensors) {
            if (td.layer >= 0 && (uint32_t) td.layer < n_layers) {
                if (td.name.find("ssm_") != std::string::npos) {
                    has_ssm[(size_t) td.layer] = true;
                }
                if (td.name.find("attn_k.") != std::string::npos || td.name.find("attn_kv") != std::string::npos) {
                    has_full_kv[(size_t) td.layer] = true;
                }
            }
        }
        if (mem_prof != nullptr) {
            uint32_t n_ssm_trunk  = 0;
            uint32_t n_full_trunk = 0;
            for (uint32_t il = 0; il < inv.n_layer; ++il) {
                if (has_ssm[il] && !has_full_kv[il]) {
                    ++n_ssm_trunk;
                } else {
                    ++n_full_trunk;
                }
            }
            const double trunk_fixed  = mem_prof->ctx_fixed_bytes * (double) std::max(1u, opts.n_slots);
            const double trunk_linear = mem_prof->ctx_bytes_per_tok * (double) opts.n_ctx;
            for (uint32_t il = 0; il < inv.n_layer; ++il) {
                if (n_ssm_trunk > 0 && n_full_trunk > 0) {
                    if (has_ssm[il] && !has_full_kv[il]) {
                        layer_kv_bytes[il] = (int64_t) std::llround(trunk_fixed / (double) n_ssm_trunk);
                    } else {
                        layer_kv_bytes[il] = (int64_t) std::llround(trunk_linear / (double) n_full_trunk);
                    }
                } else {
                    layer_kv_bytes[il] = (int64_t) std::llround((trunk_fixed + trunk_linear) / (double) std::max(1u, inv.n_layer));
                }
            }
            if (use_mtp && inv.n_layer_nextn > 0) {
                const double mtp_total = mem_prof->mtp_ctx_fixed_bytes * (double) std::max(1u, opts.n_slots)
                                       + mem_prof->mtp_ctx_bytes_per_tok * (double) opts.n_ctx;
                const int64_t per_mtp = (int64_t) std::llround(mtp_total / (double) inv.n_layer_nextn);
                for (uint32_t il = inv.n_layer; il < n_layers; ++il) {
                    layer_kv_bytes[il] = per_mtp;
                }
            }
        } else {
            for (uint32_t il = 0; il < n_layers; ++il) {
                if (has_ssm[il] && !has_full_kv[il]) {
                    layer_kv_bytes[il] = 16ll * MB * (int64_t) std::max(1u, opts.n_slots);
                }
            }
        }
    }

    // Precompute candidate options per group
    struct cand_opt {
        size_t             g_idx;
        size_t             d_idx;
        ggml_type          q;
        size_t             bytes;
        double             req_us;
        double             gen_step_us;
        group_quality_cost qual;
        bool               changed_from_prev = false;
    };

    bool has_gpu = false;
    for (size_t d = 0; d < n_dev; ++d) {
        if (!hw.devices[d].is_cpu) {
            has_gpu = true;
            break;
        }
    }
    const bool enforce_gpu_only = opts.gpu_only && has_gpu;

    std::vector<cand_opt> vars;
    std::vector<std::vector<int>> group_vars(n_groups);

    for (size_t gi = 0; gi < n_groups; ++gi) {
        const auto & g = inv.groups[gi];
        const bool is_mtp_group = (g.layer_begin >= (int32_t) inv.n_layer);
        // Skip draft layers if MTP disabled
        if (!use_mtp && is_mtp_group) {
            continue;
        }
        std::vector<ggml_type> q_choices;
        if (g.pinned) {
            q_choices.push_back(g.pinned_type);
        } else if (is_mtp_group && mtp_type_override != GGML_TYPE_COUNT) {
            // Pin MTP draft groups to the exact probed MTP quant type being evaluated in this outer key
            q_choices.push_back(mtp_type_override);
        } else {
            // If this group has probed KLD measurements in sensitivity.json, restrict to formats
            // actually present so older sensitivity files don't pick unmeasured ladder types via
            // the small heuristic fallback.
            if (anchor && !is_mtp_group) {
                for (const ggml_type q : ladder) {
                    if (const auto * pe = anchor->find(g.id, q); pe && (pe->kld_probed || pe->imatrix_mse > 0.0)) {
                        q_choices.push_back(q);
                    }
                }
            }
            if (q_choices.empty()) {
                q_choices = ladder;
            }
        }
        const auto prev_it = opts.prev_group_types.find(g.id);
        for (const ggml_type q : q_choices) {
            const size_t gb = inv.group_bytes(g, q);
            // MTP draft layer quality is captured via measured acceptance curve (not trunk KLD)
            const group_quality_cost qc = is_mtp_group
                ? group_quality_cost{}
                : lookup_group_quality(anchor, g, q, opts.corpus_weights);
            const bool changed = (prev_it != opts.prev_group_types.end() && prev_it->second != ggml_type_name(q));

            for (size_t d = 0; d < n_dev; ++d) {
                // In --gpu-only mode, disallow CPU placement for all compute layers (only token_embd/PLE GET_ROWS may stay on CPU)
                if (enforce_gpu_only && hw.devices[d].is_cpu && g.kind != FIT_ADVISOR_TENSOR_TOKEN_EMBD) {
                    continue;
                }
                const int vid = (int) vars.size();
                cand_opt co;
                co.g_idx             = gi;
                co.d_idx             = d;
                co.q                 = q;
                co.bytes             = gb;
                if (is_mtp_group) {
                    // Draft layer runs `mtp_depth` sequential single-token steps at batch = concurrency per verify step
                    const double single_draft_us = group_gen_step_us(inv, g, q, gb, dev_meas[d], wl.concurrency);
                    const double draft_step_us   = (double) mtp_depth * single_draft_us;
                    const uint32_t n_pp_ub = std::max(1u, (wl.prompt_tokens + wl.n_ubatch - 1) / std::max(1u, wl.n_ubatch));
                    const double spb_pp    = rate_s_per_byte(dev_meas[d], inv, g.kind, q, wl.n_ubatch);
                    const double pp_us     = (double) gb * spb_pp * (double) wl.n_ubatch * 1e6 * (double) n_pp_ub;
                    co.gen_step_us = draft_step_us;
                    co.req_us      = pp_us + draft_step_us * (double) n_gen_steps;
                } else {
                    co.req_us      = group_request_us(inv, g, q, gb, dev_meas[d], wl, gen_batch, n_gen_steps);
                    co.gen_step_us = group_gen_step_us(inv, g, q, gb, dev_meas[d], gen_batch);
                }
                co.qual              = qc;
                co.changed_from_prev = changed;
                vars.push_back(co);
                group_vars[gi].push_back(vid);
            }
        }
    }

    // Layer home variables: layer_var[il * n_dev + d] assigns layer il's KV cache & attention to device d
    const int layer_var_base = (int) vars.size();
    const int n_layer_vars   = (int) (n_layers * n_dev);
    const int slack_p95_var  = layer_var_base + n_layer_vars;
    const int slack_top1_var = slack_p95_var + 1;
    const int total_vars     = slack_top1_var + 1;

    // Attention KV-read time per layer on device d
    std::vector<double> layer_kv_req_us(n_layers * n_dev, 0.0);
    std::vector<double> layer_kv_step_us(n_layers * n_dev, 0.0);
    for (uint32_t il = 0; il < n_layers; ++il) {
        const double exec_mult = (il < inv.layer_exec_count.size()) ? (double) std::max(1u, inv.layer_exec_count[il]) : 1.0;
        const double mtp_step_mult = (il >= inv.n_layer && mtp_depth > 0) ? (double) mtp_depth : 1.0;
        for (size_t d = 0; d < n_dev; ++d) {
            const double attn_bw = dev_meas[d] ? fit_advisor_device_attn_rate(dev_meas[d], 1) : 0.0;
            const double bw = attn_bw > 0.0 ? attn_bw : (hw.devices[d].is_cpu ? 60e9 : 400e9);
            // Average KV read during generation is ~50% of n_ctx (or prompt + gen/2)
            const double avg_kv_frac = std::min(1.0, (double) (wl.prompt_tokens + wl.gen_tokens / 2) / (double) std::max(1u, opts.n_ctx));
            const double step_us = ((double) layer_kv_bytes[il] * avg_kv_frac / bw) * 1e6 * exec_mult * mtp_step_mult;
            layer_kv_step_us[il * n_dev + d] = step_us;
            layer_kv_req_us[il * n_dev + d]  = step_us * (double) n_gen_steps;
        }
    }

    // Build HiGHS MILP
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs.setOptionValue("time_limit", opts.time_limit_s);

    HighsModel model;
    model.lp_.num_col_ = total_vars;
    model.lp_.sense_   = ObjSense::kMinimize;
    model.lp_.col_cost_.assign(total_vars, 0.0);
    model.lp_.col_lower_.assign(total_vars, 0.0);
    model.lp_.col_upper_.assign(total_vars, 1.0);
    model.lp_.integrality_.assign(total_vars, HighsVarType::kInteger);

    // Continuous non-negative soft-gate slack variables
    model.lp_.integrality_[slack_p95_var]  = HighsVarType::kContinuous;
    model.lp_.integrality_[slack_top1_var] = HighsVarType::kContinuous;
    model.lp_.col_upper_[slack_p95_var]    = kHighsInf;
    model.lp_.col_upper_[slack_top1_var]   = kHighsInf;

    // Set objective coefficients by mode
    for (int v = 0; v < (int) vars.size(); ++v) {
        const auto & co = vars[v];
        // Tiny latency tie-breaker (1e-9) in quality-min mode so equal-KLD choices prefer faster device/type
        if (opts.mode == QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED) {
            model.lp_.col_cost_[v] = co.qual.mean_kld + 1e-9 * (co.req_us * 1e-6);
        } else if (opts.mode == QUANT_ADVISOR_MODE_MIN_TIME_FOR_KLD) {
            model.lp_.col_cost_[v] = co.req_us * 1e-6 + 1e-4 * co.qual.mean_kld;
        } else {
            model.lp_.col_cost_[v] = co.qual.mean_kld + opts.time_weight * (co.req_us * 1e-6);
        }
    }
    for (int lv = 0; lv < n_layer_vars; ++lv) {
        const int col = layer_var_base + lv;
        if (opts.mode == QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED) {
            model.lp_.col_cost_[col] = 1e-9 * (layer_kv_req_us[lv] * 1e-6);
        } else if (opts.mode == QUANT_ADVISOR_MODE_MIN_TIME_FOR_KLD) {
            model.lp_.col_cost_[col] = layer_kv_req_us[lv] * 1e-6;
        } else {
            model.lp_.col_cost_[col] = opts.time_weight * (layer_kv_req_us[lv] * 1e-6);
        }
    }
    // Soft-gate linear hinge penalties
    model.lp_.col_cost_[slack_p95_var]  = opts.p95_kld_penalty;
    model.lp_.col_cost_[slack_top1_var] = opts.top1_drop_penalty;

    // Row builder helper (CSR -> CSC conversion via Highs::addRow after loading columns)
    std::vector<double> row_lower;
    std::vector<double> row_upper;
    std::vector<std::vector<std::pair<int, double>>> rows;

    auto add_row = [&](double lo, double hi, std::vector<std::pair<int, double>> entries) {
        row_lower.push_back(lo);
        row_upper.push_back(hi);
        rows.push_back(std::move(entries));
    };

    // Constraint 1: Each active group chooses exactly one (device, quant_type)
    for (size_t gi = 0; gi < n_groups; ++gi) {
        if (group_vars[gi].empty()) {
            continue;
        }
        std::vector<std::pair<int, double>> r;
        r.reserve(group_vars[gi].size());
        for (const int vid : group_vars[gi]) {
            r.emplace_back(vid, 1.0);
        }
        add_row(1.0, 1.0, std::move(r));
    }

    // Constraint 2: Each layer chooses exactly one home device (for KV cache)
    for (uint32_t il = 0; il < n_layers; ++il) {
        std::vector<std::pair<int, double>> r;
        r.reserve(n_dev);
        for (size_t d = 0; d < n_dev; ++d) {
            const int col = layer_var_base + (int) (il * n_dev + d);
            if (enforce_gpu_only && hw.devices[d].is_cpu) {
                model.lp_.col_upper_[col] = 0.0;
            }
            r.emplace_back(col, 1.0);
        }
        add_row(1.0, 1.0, std::move(r));
    }

    // Constraint 3: Per-device memory budgets (weights + KV cache + dynamic compute headroom <= free - margin)
    size_t n_gpus_avail = 0;
    for (size_t d = 0; d < n_dev; ++d) {
        if (!hw.devices[d].is_cpu) {
            ++n_gpus_avail;
        }
    }
    int64_t dyn_compute_total = 0;
    if (mem_prof != nullptr) {
        const double ub_scale = (double) ubatch / (double) std::max(1u, mem_prof->ubatch_ref);
        const double comp_b   = mem_prof->compute_fixed_bytes * ub_scale
                              + mem_prof->compute_bytes_per_tok * (double) opts.n_ctx
                              + (use_mtp ? mem_prof->mtp_compute_extra_bytes : 0.0);
        dyn_compute_total = std::max<int64_t>(256ll * MB, (int64_t) std::llround(comp_b));
    }
    size_t gpu_ordinal = 0;
    for (size_t d = 0; d < n_dev; ++d) {
        int64_t compute_pad = hw.devices[d].is_cpu ? (2048ll * MB) : (512ll * MB);
        if (!hw.devices[d].is_cpu && dyn_compute_total > 0) {
            // Add 256 MiB CUDA driver/context overhead on top of llama.cpp's measured compute graph buffer
            const double share = (n_gpus_avail <= 1) ? 1.0 : (gpu_ordinal == 0 ? 0.75 : 0.45);
            compute_pad = std::max<int64_t>(512ll * MB, (int64_t) std::llround((double) dyn_compute_total * share)) + 256ll * MB;
            ++gpu_ordinal;
        } else if (!hw.devices[d].is_cpu) {
            ++gpu_ordinal;
        }
        const int64_t avail_bytes = std::max<int64_t>(0, hw.devices[d].free_memory - hw.devices[d].margin - compute_pad);
        std::vector<std::pair<int, double>> r;
        for (int v = 0; v < (int) vars.size(); ++v) {
            if (vars[v].d_idx == d) {
                r.emplace_back(v, (double) vars[v].bytes / (double) MB);
            }
        }
        for (uint32_t il = 0; il < n_layers; ++il) {
            // Dynamically measured mem_prof already accounts for Loop Transformer memory sharing
            const double exec_mult = (mem_prof != nullptr)
                ? 1.0
                : ((il < inv.layer_exec_count.size()) ? (double) std::max(1u, inv.layer_exec_count[il]) : 1.0);
            r.emplace_back(layer_var_base + (int) (il * n_dev + d), (double) layer_kv_bytes[il] * exec_mult / (double) MB);
        }
        add_row(-kHighsInf, (double) avail_bytes / (double) MB, std::move(r));
    }

    // Constraint 4: Soft-gate hinge constraints for p95_kld and top1_drop
    const double base_kld  = anchor ? anchor->base_metrics.weighted(opts.corpus_weights).mean_kld  : 0.0;
    const double base_p95  = anchor ? anchor->base_metrics.weighted(opts.corpus_weights).p95_kld   : 0.0;
    const double base_top1 = anchor ? anchor->base_metrics.weighted(opts.corpus_weights).top1_drop : 0.0;

    if (opts.p95_kld_threshold > 0.0) {
        std::vector<std::pair<int, double>> r;
        for (int v = 0; v < (int) vars.size(); ++v) {
            if (vars[v].qual.p95_kld != 0.0) {
                r.emplace_back(v, vars[v].qual.p95_kld);
            }
        }
        r.emplace_back(slack_p95_var, -1.0);
        add_row(-kHighsInf, opts.p95_kld_threshold - base_p95 - kv_q.p95_kld, std::move(r));
    }
    if (opts.top1_drop_threshold > 0.0) {
        std::vector<std::pair<int, double>> r;
        for (int v = 0; v < (int) vars.size(); ++v) {
            if (vars[v].qual.top1_drop != 0.0) {
                r.emplace_back(v, vars[v].qual.top1_drop);
            }
        }
        r.emplace_back(slack_top1_var, -1.0);
        add_row(-kHighsInf, opts.top1_drop_threshold - base_top1 - kv_q.top1_drop, std::move(r));
    }

    // Constraint 5: Mode-specific speed floor or quality ceiling
    if (opts.mode == QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED) {
        if (opts.min_gen_tps > 0.0) {
            const double max_step_us = (tok_step * (double) wl.concurrency / opts.min_gen_tps) * 1e6;
            std::vector<std::pair<int, double>> r;
            for (int v = 0; v < (int) vars.size(); ++v) {
                r.emplace_back(v, vars[v].gen_step_us);
            }
            for (int lv = 0; lv < n_layer_vars; ++lv) {
                r.emplace_back(layer_var_base + lv, layer_kv_step_us[lv]);
            }
            add_row(-kHighsInf, max_step_us, std::move(r));
        }
        if (opts.max_request_s > 0.0) {
            std::vector<std::pair<int, double>> r;
            for (int v = 0; v < (int) vars.size(); ++v) {
                r.emplace_back(v, vars[v].req_us * 1e-6);
            }
            for (int lv = 0; lv < n_layer_vars; ++lv) {
                r.emplace_back(layer_var_base + lv, layer_kv_req_us[lv] * 1e-6);
            }
            add_row(-kHighsInf, opts.max_request_s, std::move(r));
        }
    } else if (opts.mode == QUANT_ADVISOR_MODE_MIN_TIME_FOR_KLD) {
        std::vector<std::pair<int, double>> r;
        for (int v = 0; v < (int) vars.size(); ++v) {
            if (vars[v].qual.mean_kld != 0.0) {
                r.emplace_back(v, vars[v].qual.mean_kld);
            }
        }
        add_row(-kHighsInf, opts.max_kld - base_kld - kv_q.mean_kld, std::move(r));
    }

    // Constraint 6: Optional Trust-Region step-size cap (at most K groups may change from prev_group_types)
    if (opts.max_group_changes > 0 && !opts.prev_group_types.empty()) {
        std::vector<std::pair<int, double>> r;
        for (int v = 0; v < (int) vars.size(); ++v) {
            if (vars[v].changed_from_prev) {
                r.emplace_back(v, 1.0);
            }
        }
        if (!r.empty()) {
            add_row(-kHighsInf, (double) opts.max_group_changes, std::move(r));
        }
    }

    // Convert row-major constraints into HiGHS CSC matrix
    model.lp_.num_row_ = (int) rows.size();
    model.lp_.row_lower_ = row_lower;
    model.lp_.row_upper_ = row_upper;
    std::vector<std::vector<std::pair<int, double>>> cols(total_vars);
    for (int ri = 0; ri < (int) rows.size(); ++ri) {
        for (const auto & [ci, val] : rows[ri]) {
            cols[ci].emplace_back(ri, val);
        }
    }
    model.lp_.a_matrix_.format_  = MatrixFormat::kColwise;
    model.lp_.a_matrix_.num_row_ = model.lp_.num_row_;
    model.lp_.a_matrix_.num_col_ = model.lp_.num_col_;
    model.lp_.a_matrix_.start_.clear();
    model.lp_.a_matrix_.index_.clear();
    model.lp_.a_matrix_.value_.clear();
    model.lp_.a_matrix_.start_.reserve(total_vars + 1);
    for (int ci = 0; ci < total_vars; ++ci) {
        model.lp_.a_matrix_.start_.push_back((int) model.lp_.a_matrix_.index_.size());
        for (const auto & [ri, val] : cols[ci]) {
            model.lp_.a_matrix_.index_.push_back(ri);
            model.lp_.a_matrix_.value_.push_back(val);
        }
    }
    model.lp_.a_matrix_.start_.push_back((int) model.lp_.a_matrix_.index_.size());

    const int64_t t0 = ggml_time_us();
    const HighsStatus pass_status = highs.passModel(model);
    if (pass_status == HighsStatus::kError) {
        res.error = "HiGHS passModel failed";
        return res;
    }
    const HighsStatus status = highs.run();
    res.solve_time_s = (ggml_time_us() - t0) * 1e-6;

    const HighsModelStatus mstat = highs.getModelStatus();
    if (status == HighsStatus::kError ||
        (mstat != HighsModelStatus::kOptimal && mstat != HighsModelStatus::kTimeLimit)) {
        res.error = "HiGHS infeasible or failed (" + highs.modelStatusToString(mstat) + ")";
        return res;
    }

    const auto & sol = highs.getSolution().col_value;
    if ((int) sol.size() != total_vars) {
        res.error = "HiGHS returned no feasible primal solution";
        return res;
    }

    res.ok         = true;
    res.optimal    = (mstat == HighsModelStatus::kOptimal);
    res.slack_p95  = std::max(0.0, sol[slack_p95_var]);
    res.slack_top1 = std::max(0.0, sol[slack_top1_var]);

    auto & rec = res.recipe;
    rec.version            = 1;
    rec.model_name         = inv.model_name;
    rec.target_host        = hw.hostname;
    rec.anchor_used        = anchor ? anchor->name : "";
    rec.imatrix_blend_hash = sens.imatrix_blend_hash;
    rec.workload           = opts.workload;
    rec.kv_type_k          = kv_k;
    rec.kv_type_v          = kv_v;
    rec.n_ctx              = opts.n_ctx;
    rec.n_slots            = opts.n_slots;
    rec.n_ubatch           = ubatch;
    rec.flash_attn         = 1;
    rec.use_mtp            = use_mtp;
    rec.mtp_draft_n        = mtp_depth;
    rec.mtp_type           = (use_mtp && mtp_type_override != GGML_TYPE_COUNT) ? ggml_type_name(mtp_type_override) : "";
    rec.mtp_accept         = (use_mtp && mtp_stats && !mtp_stats->accept_by_depth.empty()) ? mtp_stats->accept_by_depth[0] : wl.mtp_accept;
    rec.mtp_decay          = wl.mtp_decay;
    if (use_mtp && mtp_stats) {
        rec.mtp_accept_by_depth = mtp_stats->accept_by_depth;
    }

    size_t total_bytes     = 0;
    double total_req_us    = 0.0;
    double total_step_us   = 0.0;
    double pred_kld        = base_kld + kv_q.mean_kld;
    double pred_p95        = base_p95 + kv_q.p95_kld;
    double pred_top1       = base_top1 + kv_q.top1_drop;

    for (size_t gi = 0; gi < n_groups; ++gi) {
        for (const int vid : group_vars[gi]) {
            if (sol[vid] > 0.5) {
                const auto & co = vars[vid];
                const auto & g  = inv.groups[gi];
                rec.group_types[g.id]   = ggml_type_name(co.q);
                rec.group_devices[g.id] = hw.devices[co.d_idx].buft;
                if (g.layer_begin >= (int32_t) inv.n_layer && !g.pinned && rec.mtp_type.empty()) {
                    rec.mtp_type = ggml_type_name(co.q);
                }
                total_bytes   += co.bytes;
                total_req_us  += co.req_us;
                total_step_us += co.gen_step_us;
                pred_kld      += co.qual.mean_kld;
                pred_p95      += co.qual.p95_kld;
                pred_top1     += co.qual.top1_drop;
                break;
            }
        }
    }

    for (uint32_t il = 0; il < n_layers; ++il) {
        for (size_t d = 0; d < n_dev; ++d) {
            const int col = layer_var_base + (int) (il * n_dev + d);
            if (sol[col] > 0.5) {
                rec.layer_homes[il] = hw.devices[d].buft;
                total_req_us  += layer_kv_req_us[il * n_dev + d];
                total_step_us += layer_kv_step_us[il * n_dev + d];
                break;
            }
        }
    }

    const int64_t active_elems = use_mtp ? inv.total_elements() : inv.trunk_elements();
    rec.predicted_bytes      = total_bytes;
    rec.predicted_bpw        = active_elems > 0 ? (8.0 * (double) total_bytes / (double) active_elems) : 0.0;
    rec.predicted_request_us = total_req_us;
    rec.predicted_gen_tps    = total_step_us > 0.0 ? (tok_step * (double) wl.concurrency) / (total_step_us * 1e-6) : 0.0;
    const double pp_us       = std::max(1.0, total_req_us - total_step_us * (double) n_gen_steps);
    rec.predicted_prompt_tps = (double) wl.prompt_tokens / (pp_us * 1e-6);

    rec.predicted_metrics.mean_kld  = std::max(0.0, pred_kld);
    rec.predicted_metrics.p95_kld   = std::max(0.0, pred_p95);
    rec.predicted_metrics.top1_drop = std::clamp(pred_top1, 0.0, 1.0);

    quant_advisor_format_recipe_outputs(inv, hw, opts, rec);
    return res;
}

} // namespace

void quant_advisor_format_recipe_outputs(const quant_advisor_inventory & inv,
                                         const quant_advisor_hardware & hw,
                                         const quant_advisor_solve_options & opts,
                                         quant_advisor_recipe & recipe) {
    (void) hw;
    recipe.tensor_types.clear();
    for (const auto & g : inv.groups) {
        const auto it = recipe.group_types.find(g.id);
        if (it == recipe.group_types.end()) {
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
            const ggml_type eff = quant_advisor_effective_type(td.ne, td.quantizable, td.fixed_type, req);
            recipe.tensor_types[td.name] = ggml_type_name(eff);
        }
    }
    recipe.quantize_cmd = build_quantize_cmd(recipe, opts);
    recipe.server_ini   = build_server_ini(inv, recipe, opts);
}

static quant_advisor_hardware apply_coexistence_constraints(const quant_advisor_hardware & hw,
                                                            const quant_advisor_solve_options & opts) {
    if (opts.allowed_gpus.empty() && opts.reserve_ram_gib <= 0.0 && opts.reserve_vram_gib <= 0.0) {
        return hw;
    }
    auto to_lower = [](std::string s) {
        for (char & c : s) {
            if (c >= 'A' && c <= 'Z') { c = (char) (c - 'A' + 'a'); }
        }
        return s;
    };

    quant_advisor_hardware out = hw;
    out.devices.clear();

    const int64_t res_ram_b  = (int64_t) std::max(0.0, opts.reserve_ram_gib)  * 1024ll * MB;
    const int64_t res_vram_b = (int64_t) std::max(0.0, opts.reserve_vram_gib) * 1024ll * MB;

    int gpu_idx = 0;
    for (auto d : hw.devices) {
        if (d.is_cpu) {
            if (res_ram_b > 0) {
                d.free_memory = std::max<int64_t>(0, d.free_memory - res_ram_b);
            }
            out.devices.push_back(std::move(d));
        } else {
            const int cur_gpu_idx = gpu_idx++;
            bool keep = opts.allowed_gpus.empty();
            if (!keep) {
                const std::string idx_str  = std::to_string(cur_gpu_idx);
                const std::string name_lo  = to_lower(d.name);
                const std::string buft_lo  = to_lower(d.buft);
                for (const auto & tok : opts.allowed_gpus) {
                    const std::string tlo = to_lower(tok);
                    if (tlo == "none") {
                        keep = false;
                        break;
                    }
                    if (tlo == idx_str || tlo == name_lo || tlo == buft_lo) {
                        keep = true;
                        break;
                    }
                }
            }
            if (keep) {
                if (res_vram_b > 0) {
                    d.free_memory = std::max<int64_t>(0, d.free_memory - res_vram_b);
                }
                out.devices.push_back(std::move(d));
            }
        }
    }
    return out;
}

quant_advisor_solve_result quant_advisor_solve(const quant_advisor_inventory & inv,
                                               const quant_advisor_sensitivity & sens,
                                               const quant_advisor_hardware & hw_in,
                                               const quant_advisor_solve_options & opts) {
    const quant_advisor_hardware hw = apply_coexistence_constraints(hw_in, opts);
    // Estimate target feasible bpw for anchor selection
    int64_t total_usable = 0;
    bool has_gpu_hw = false;
    for (const auto & d : hw.devices) {
        if (!d.is_cpu) { has_gpu_hw = true; }
    }
    for (const auto & d : hw.devices) {
        if (opts.gpu_only && has_gpu_hw && d.is_cpu) { continue; }
        const int64_t pad = d.is_cpu ? (2048ll * MB) : (512ll * MB);
        total_usable += std::max<int64_t>(0, d.free_memory - d.margin - pad);
    }
    const int64_t ne = std::max<int64_t>(1, (opts.allow_mtp && inv.n_layer_nextn > 0) ? inv.total_elements() : inv.trunk_elements());
    const double est_bpw = std::clamp(8.0 * (double) total_usable / (double) ne, 1.5, 8.5);

    const quant_advisor_anchor * anchor = nullptr;
    if (!opts.anchor_name.empty()) {
        for (const auto & a : sens.anchors) {
            if (a.name == opts.anchor_name) {
                anchor = &a;
                break;
            }
        }
    }
    if (!anchor) {
        anchor = sens.closest_anchor(est_bpw);
    }

    quant_advisor_solve_result best;
    double best_obj = std::numeric_limits<double>::infinity();

    struct mtp_plan {
        bool                             use_mtp    = false;
        ggml_type                        mtp_type   = GGML_TYPE_COUNT;
        uint32_t                         mtp_depth  = 0;
        bool                             has_stats  = false;
        quant_advisor_mtp_corpus_stats   stats;
        double                           mtp_accept = 0.75;
        double                           mtp_decay  = 0.85;
    };

    std::vector<mtp_plan> mtp_plans;
    mtp_plans.push_back(mtp_plan{}); // always consider MTP disabled (use_mtp = false)

    if (opts.allow_mtp && inv.n_layer_nextn > 0) {
        const uint32_t max_d = std::max<uint32_t>(1u, opts.max_mtp_depth);
        std::vector<const quant_advisor_mtp_entry *> matching_mtp;
        for (const auto & m : sens.mtp_entries) {
            if (!anchor || m.anchor_name == anchor->name || m.anchor_name.empty()) {
                matching_mtp.push_back(&m);
            }
        }
        if (matching_mtp.empty()) {
            for (const auto & m : sens.mtp_entries) {
                matching_mtp.push_back(&m);
            }
        }
        if (!matching_mtp.empty()) {
            for (const auto * m : matching_mtp) {
                const auto wstats = m->weighted(opts.corpus_weights);
                const uint32_t d_cap = !wstats.cum_by_depth.empty()
                    ? std::min<uint32_t>(max_d, (uint32_t) wstats.cum_by_depth.size())
                    : std::min<uint32_t>(max_d, 4u);
                for (uint32_t d = 1; d <= d_cap; ++d) {
                    mtp_plan p;
                    p.use_mtp    = true;
                    p.mtp_type   = m->mtp_type;
                    p.mtp_depth  = d;
                    p.has_stats  = !wstats.cum_by_depth.empty() || !wstats.accept_by_depth.empty();
                    p.stats      = wstats;
                    p.mtp_accept = m->mtp_accept;
                    p.mtp_decay  = m->mtp_decay;
                    mtp_plans.push_back(std::move(p));
                }
            }
        } else {
            // Fallback when sensitivity.json has no probed mtp_entries: sweep depths 1..min(max_d, 4)
            const uint32_t d_cap = std::min<uint32_t>(max_d, 4u);
            for (uint32_t d = 1; d <= d_cap; ++d) {
                mtp_plan p;
                p.use_mtp   = true;
                p.mtp_type  = GGML_TYPE_COUNT;
                p.mtp_depth = d;
                mtp_plans.push_back(std::move(p));
            }
        }
    }

    for (const auto & [tk, tv] : opts.kv_opts) {
        for (const uint32_t ub : opts.ubatch_opts) {
            for (const auto & mp : mtp_plans) {
                auto r = solve_single_key(
                    inv, sens, hw, opts, tk, tv, ub,
                    mp.use_mtp, mp.mtp_type, mp.mtp_depth,
                    mp.has_stats ? &mp.stats : nullptr,
                    mp.mtp_accept, mp.mtp_decay, anchor);
                if (!r.ok) {
                    if (best.error.empty()) {
                        best.error = r.error;
                    }
                    continue;
                }
                const double q_score = r.recipe.predicted_metrics.mean_kld
                    + opts.p95_kld_penalty * r.slack_p95
                    + opts.top1_drop_penalty * r.slack_top1;
                double obj = q_score + 1e-9 * (r.recipe.predicted_request_us * 1e-6);
                if (opts.mode == QUANT_ADVISOR_MODE_MIN_TIME_FOR_KLD) {
                    obj = r.recipe.predicted_request_us * 1e-6 + 1e-3 * q_score;
                } else if (opts.mode == QUANT_ADVISOR_MODE_WEIGHTED) {
                    obj = q_score + opts.time_weight * (r.recipe.predicted_request_us * 1e-6);
                }
                if (obj < best_obj) {
                    best_obj = obj;
                    best     = std::move(r);
                }
            }
        }
    }
    return best;
}

std::vector<quant_advisor_solve_result> quant_advisor_solve_pareto(const quant_advisor_inventory & inv,
                                                                   const quant_advisor_sensitivity & sens,
                                                                   const quant_advisor_hardware & hw,
                                                                   const quant_advisor_solve_options & opts,
                                                                   int n_points) {
    std::vector<quant_advisor_solve_result> out;
    const int n = std::max(2, n_points);

    // 1. Find max-quality endpoint (unconstrained speed)
    quant_advisor_solve_options o_qual = opts;
    o_qual.mode          = QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED;
    o_qual.min_gen_tps   = 0.0;
    o_qual.max_request_s = 0.0;
    auto r_qual = quant_advisor_solve(inv, sens, hw, o_qual);
    if (!r_qual.ok) {
        return out;
    }

    // 2. Find max-speed endpoint (generous KLD ceiling)
    quant_advisor_solve_options o_fast = opts;
    o_fast.mode    = QUANT_ADVISOR_MODE_MIN_TIME_FOR_KLD;
    o_fast.max_kld = 1e6;
    auto r_fast = quant_advisor_solve(inv, sens, hw, o_fast);

    out.push_back(r_qual);
    if (!r_fast.ok || r_fast.recipe.predicted_gen_tps <= r_qual.recipe.predicted_gen_tps * 1.01) {
        return out;
    }

    const double tps_lo = r_qual.recipe.predicted_gen_tps;
    const double tps_hi = r_fast.recipe.predicted_gen_tps;
    std::set<std::string> seen_hashes;
    seen_hashes.insert(r_qual.recipe.hash());

    for (int i = 1; i < n - 1; ++i) {
        const double frac = (double) i / (double) (n - 1);
        quant_advisor_solve_options oi = opts;
        oi.mode        = QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED;
        oi.min_gen_tps = tps_lo + frac * (tps_hi - tps_lo);
        auto ri = quant_advisor_solve(inv, sens, hw, oi);
        if (ri.ok && seen_hashes.insert(ri.recipe.hash()).second) {
            out.push_back(std::move(ri));
        }
    }

    if (seen_hashes.insert(r_fast.recipe.hash()).second) {
        out.push_back(std::move(r_fast));
    }
    return out;
}
