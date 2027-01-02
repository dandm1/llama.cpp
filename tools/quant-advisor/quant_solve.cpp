#include "quant_solve.h"

#include "allocation.h"
#include "cost.h"
#include "emit.h"
#include "inventory.h"
#include "log.h"
#include "measure.h"
#include "probe.h"
#include "solve.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <thread>

namespace {

int detect_solver_cpus() {
    int hw = std::max(1, (int) std::thread::hardware_concurrency());
#ifdef __linux__
    {
        std::ifstream f("/sys/fs/cgroup/cpu.max");
        std::string q_str;
        long long period = 0;
        if (f >> q_str >> period && q_str != "max" && period > 0) {
            try {
                const long long quota = std::stoll(q_str);
                if (quota > 0) {
                    hw = std::min(hw, std::max(1, (int) (quota / period)));
                }
            } catch (...) {}
        }
    }
#endif
    return std::max(1, hw);
}

constexpr int64_t MB = 1024ll * 1024ll;

// Analytical KV cache bytes per trunk layer for (n_ctx, type_k, type_v)
int64_t kv_bytes_per_layer(const quant_advisor_inventory & inv, uint32_t n_ctx, ggml_type tk, ggml_type tv) {
    const uint32_t hdk = inv.head_size > 0 ? inv.head_size : 128;
    const uint32_t hdv = inv.head_size_v > 0 ? inv.head_size_v : hdk;
    const uint32_t nkv = inv.is_mla ? 1u : std::max(1u, inv.n_head_kv);
    const size_t k_row = ggml_row_size(tk, (int64_t) hdk * nkv);
    // MLA stores only the compressed K/KV latent tensor (llama-kv-cache.cpp: has_v = !is_mla)
    const size_t v_row = inv.is_mla ? 0 : ggml_row_size(tv, (int64_t) hdv * nkv);
    return (int64_t) ((k_row + v_row) * (size_t) n_ctx);
}

struct group_quality_cost {
    double mean_kld  = 0.0;
    double p95_kld   = 0.0;
    double top1_drop = 0.0;
};

double type_bpw(ggml_type q) {
    return 8.0 * (double) ggml_type_size(q) / (double) std::max<int64_t>(1, ggml_blck_size(q));
}

bool is_high_prec_type(ggml_type q) {
    return q == GGML_TYPE_Q8_0 || q == GGML_TYPE_BF16 || q == GGML_TYPE_F16 || q == GGML_TYPE_F32;
}

// Pool Adjacent Violators Algorithm (PAVA) enforcing monotone non-increasing values
// as bitrate increases (lower bpw -> higher KLD, higher bpw -> lower KLD).
std::vector<double> pava_nonincreasing(const std::vector<double> & vals) {
    struct blk { double sum; int cnt; };
    std::vector<blk> st;
    st.reserve(vals.size());
    for (const double v : vals) {
        st.push_back({ v, 1 });
        while (st.size() >= 2) {
            const double prev_mean = st[st.size() - 2].sum / (double) st[st.size() - 2].cnt;
            const double cur_mean  = st.back().sum / (double) st.back().cnt;
            if (prev_mean < cur_mean) {
                const blk b = st.back();
                st.pop_back();
                st.back().sum += b.sum;
                st.back().cnt += b.cnt;
            } else {
                break;
            }
        }
    }
    std::vector<double> out;
    out.reserve(vals.size());
    for (const auto & b : st) {
        const double m = b.sum / (double) b.cnt;
        for (int i = 0; i < b.cnt; ++i) {
            out.push_back(m);
        }
    }
    return out;
}

// Clean one metric curve (sorted ascending by bytes/bpw) against single-token MoE router-flip
// baseline outliers: on a high-precision anchor (base_bpw >= 7.5 with lossless top format at 0.0),
// un-shift perturbed entries if any dip below 0, then enforce monotone non-increasing order via PAVA.
// On mid-bitrate anchors (base_bpw < 7.5), preserve legitimate negative deltas of q > anchor_q while
// smoothing non-monotone measurement noise.
std::vector<double> clean_monotone_metric_curve(const std::vector<ggml_type> & sorted_types,
                                                const std::vector<double> & raw_vals,
                                                bool high_prec_anchor,
                                                double tie_slope_per_bpw,
                                                ggml_type native_ceil = GGML_TYPE_COUNT) {
    if (raw_vals.size() <= 1) {
        return raw_vals;
    }
    const ggml_type top_q = sorted_types.back();
    const double    top_v = raw_vals.back();
    const bool top_is_ceiling = is_high_prec_type(top_q) || (native_ceil != GGML_TYPE_COUNT && top_q == native_ceil);
    if (high_prec_anchor && top_is_ceiling && std::abs(top_v) < 1e-12) {
        std::vector<double> pert(raw_vals.begin(), raw_vals.end() - 1);
        const double min_pert = *std::min_element(pert.begin(), pert.end());
        if (min_pert < 0.0) {
            for (double & v : pert) {
                v -= min_pert;
            }
        }
        std::vector<double> iso = pava_nonincreasing(pert);
        const double top_bpw = type_bpw(top_q);
        std::vector<double> out(raw_vals.size(), 0.0);
        for (size_t i = 0; i < iso.size(); ++i) {
            const double bpw_gap = std::max(0.0, top_bpw - type_bpw(sorted_types[i]));
            out[i] = std::max(0.0, iso[i]) + tie_slope_per_bpw * bpw_gap;
        }
        out.back() = 0.0;
        return out;
    }
    return pava_nonincreasing(raw_vals);
}

group_quality_cost lookup_group_quality(const quant_advisor_anchor * anchor,
                                        const quant_advisor_group_desc & g,
                                        ggml_type q,
                                        const std::map<std::string, double> & corpus_weights,
                                        ggml_type native_ceil = GGML_TYPE_COUNT) {
    group_quality_cost out;
    if (g.pinned) {
        return out;
    }
    if (anchor) {
        if (const auto * pe = anchor->find(g.id, q)) {
            if (pe->kld_probed) {
                const auto cm = pe->delta.weighted(corpus_weights);
                out.mean_kld  = cm.mean_kld;
                out.p95_kld   = cm.p95_kld;
                out.top1_drop = cm.top1_drop;
                return out;
            }
            out.mean_kld  = pe->imatrix_mse;
            out.p95_kld   = pe->imatrix_mse * 3.0;
            out.top1_drop = std::min(1.0, std::sqrt(std::max(0.0, pe->imatrix_mse)) * 0.2);
            return out;
        }
    }
    if (native_ceil != GGML_TYPE_COUNT && q == native_ceil) {
        return out; // lossless passthrough at native quantized precision (e.g. MXFP4)
    }
    // Conservative monotonic fallback based on effective bits per weight
    const double bpw = type_bpw(q);
    const double pen = std::max(0.0, std::pow(2.0, 5.0 - bpw) * 1e-4);
    out.mean_kld  = pen;
    out.p95_kld   = pen * 3.0;
    out.top1_drop = pen * 2.0;
    return out;
}

// Compute per-group monotone-cleaned quality costs across all candidate formats in `q_choices`.
// Cleans per-corpus curves before weighted aggregation so a single-corpus router-flip outlier
// never corrupts clean domains or causes the solver/Pareto pruner to prefer lower bitrates over Q8_0.
std::map<ggml_type, group_quality_cost> build_monotone_group_quality(
        const quant_advisor_anchor * anchor,
        const quant_advisor_inventory & inv,
        const quant_advisor_group_desc & g,
        const std::vector<ggml_type> & q_choices,
        const std::map<std::string, double> & corpus_weights,
        std::set<ggml_type> * dominated_out = nullptr) {
    std::map<ggml_type, group_quality_cost> out;
    if (dominated_out) {
        dominated_out->clear();
    }
    const ggml_type native_ceil = quant_advisor_group_native_ceiling(inv, g);
    if (g.pinned || !anchor) {
        for (const ggml_type q : q_choices) {
            out[q] = lookup_group_quality(anchor, g, q, corpus_weights, native_ceil);
        }
        return out;
    }

    // Collect all kld_probed entries for this group (using the full probed ladder gives PAVA
    // complete context even if q_choices was compacted for dense bands!)
    struct entry_ref {
        ggml_type                          type  = GGML_TYPE_COUNT;
        size_t                             bytes = 0;
        const quant_advisor_probe_entry *  pe    = nullptr;
    };
    std::vector<entry_ref> probed;
    for (const auto & pe : anchor->entries) {
        if (pe.group_id == g.id && pe.kld_probed) {
            if (native_ceil != GGML_TYPE_COUNT && type_bpw(pe.type) > type_bpw(native_ceil) + 1e-6) {
                continue;
            }
            const size_t b = pe.bytes > 0 ? pe.bytes : inv.group_bytes(g, pe.type);
            probed.push_back({ pe.type, b, &pe });
        }
    }
    if (probed.size() <= 1) {
        for (const ggml_type q : q_choices) {
            out[q] = lookup_group_quality(anchor, g, q, corpus_weights, native_ceil);
        }
        return out;
    }
    std::sort(probed.begin(), probed.end(), [&](const entry_ref & a, const entry_ref & b) {
        if (a.bytes != b.bytes) { return a.bytes < b.bytes; }
        const double ba = type_bpw(a.type);
        const double bb = type_bpw(b.type);
        if (std::abs(ba - bb) > 1e-6) { return ba < bb; }
        // Equal-byte/equal-bpw tie-breaker (e.g. iq4_xs vs native mxfp4, both 4.25 bpw):
        // native ceiling must sort LAST (highest quality), and otherwise lower KLD sorts later.
        const bool a_ceil = (native_ceil != GGML_TYPE_COUNT && a.type == native_ceil) || is_high_prec_type(a.type);
        const bool b_ceil = (native_ceil != GGML_TYPE_COUNT && b.type == native_ceil) || is_high_prec_type(b.type);
        if (a_ceil != b_ceil) { return !a_ceil; }
        const double ka = a.pe->delta.weighted(corpus_weights).mean_kld;
        const double kb = b.pe->delta.weighted(corpus_weights).mean_kld;
        if (std::abs(ka - kb) > 1e-12) { return ka > kb; }
        return (int) a.type < (int) b.type;
    });

    const bool high_prec_anchor = (anchor->base_bpw >= 7.5 || anchor->base_metrics.overall.mean_kld < 1e-3 || native_ceil != GGML_TYPE_COUNT);

    // Exclude strictly Pareto-dominated non-monotone spikes (larger/slower quant with clearly
    // worse KLD than an already-available smaller quant, e.g. IQ2_S blowing up on MXFP4 experts)
    // BEFORE PAVA so bad higher-bpw formats are dropped instead of dragging lower-bpw KLD upward!
    {
        const ggml_type top_q = probed.back().type;
        const double    top_k = probed.back().pe->delta.weighted(corpus_weights).mean_kld;
        const bool keep_top_ceiling = high_prec_anchor &&
            (is_high_prec_type(top_q) || (native_ceil != GGML_TYPE_COUNT && top_q == native_ceil)) &&
            std::abs(top_k) < 1e-12;
        const size_t limit = keep_top_ceiling ? (probed.size() - 1) : probed.size();

        std::vector<entry_ref> kept;
        kept.reserve(probed.size());
        double best_smaller_kld = 1e30;
        size_t best_smaller_bytes = 0;
        for (size_t i = 0; i < limit; ++i) {
            double k = probed[i].pe->delta.weighted(corpus_weights).mean_kld;
            if (high_prec_anchor) {
                k = std::max(0.0, k);
            }
            const bool strictly_larger = (!kept.empty() && probed[i].bytes > best_smaller_bytes);
            const double dom_thresh = std::max(best_smaller_kld * 1.10, best_smaller_kld + 2e-3);
            if (strictly_larger && k > dom_thresh) {
                if (dominated_out) {
                    dominated_out->insert(probed[i].type);
                }
                continue;
            }
            kept.push_back(probed[i]);
            if (k < best_smaller_kld) {
                best_smaller_kld   = k;
                best_smaller_bytes = probed[i].bytes;
            }
        }
        if (keep_top_ceiling) {
            kept.push_back(probed.back());
        }
        if (!kept.empty()) {
            probed = std::move(kept);
        }
    }
    std::vector<ggml_type> sorted_types;
    sorted_types.reserve(probed.size());
    for (const auto & e : probed) {
        sorted_types.push_back(e.type);
    }

    // Collect union of domain names present in by_corpus
    std::set<std::string> domains;
    for (const auto & e : probed) {
        for (const auto & [dom, _] : e.pe->delta.by_corpus) {
            domains.insert(dom);
        }
    }

    std::vector<group_quality_cost> cleaned(probed.size());
    const bool use_by_corpus = !domains.empty();
    if (use_by_corpus) {
        // Compute effective weights matching quant_advisor_metrics::weighted()
        std::map<std::string, double> eff_w;
        double sum_w = 0.0;
        for (const auto & dom : domains) {
            double w = 1.0;
            if (!corpus_weights.empty()) {
                const auto it = corpus_weights.find(dom);
                w = (it != corpus_weights.end()) ? std::max(0.0, it->second) : 0.0;
            }
            if (w > 0.0) {
                eff_w[dom] = w;
                sum_w += w;
            }
        }
        if (sum_w <= 0.0) {
            for (const auto & dom : domains) {
                eff_w[dom] = 1.0;
                sum_w += 1.0;
            }
        }

        for (const auto & [dom, w] : eff_w) {
            const double nw = w / sum_w;
            std::vector<double> r_mean(probed.size(), 0.0);
            std::vector<double> r_p95(probed.size(), 0.0);
            std::vector<double> r_top1(probed.size(), 0.0);
            for (size_t i = 0; i < probed.size(); ++i) {
                const auto it = probed[i].pe->delta.by_corpus.find(dom);
                const auto & cm = (it != probed[i].pe->delta.by_corpus.end()) ? it->second : probed[i].pe->delta.overall;
                r_mean[i] = cm.mean_kld;
                r_p95[i]  = cm.p95_kld;
                r_top1[i] = cm.top1_drop;
            }
            const auto c_mean = clean_monotone_metric_curve(sorted_types, r_mean, high_prec_anchor, 5e-5, native_ceil);
            const auto c_p95  = clean_monotone_metric_curve(sorted_types, r_p95,  high_prec_anchor, 0.0,  native_ceil);
            const auto c_top1 = clean_monotone_metric_curve(sorted_types, r_top1, high_prec_anchor, 0.0,  native_ceil);
            for (size_t i = 0; i < probed.size(); ++i) {
                cleaned[i].mean_kld  += nw * c_mean[i];
                cleaned[i].p95_kld   += nw * c_p95[i];
                cleaned[i].top1_drop += nw * c_top1[i];
            }
        }
    } else {
        std::vector<double> r_mean(probed.size(), 0.0);
        std::vector<double> r_p95(probed.size(), 0.0);
        std::vector<double> r_top1(probed.size(), 0.0);
        for (size_t i = 0; i < probed.size(); ++i) {
            r_mean[i] = probed[i].pe->delta.overall.mean_kld;
            r_p95[i]  = probed[i].pe->delta.overall.p95_kld;
            r_top1[i] = probed[i].pe->delta.overall.top1_drop;
        }
        const auto c_mean = clean_monotone_metric_curve(sorted_types, r_mean, high_prec_anchor, 5e-5, native_ceil);
        const auto c_p95  = clean_monotone_metric_curve(sorted_types, r_p95,  high_prec_anchor, 0.0,  native_ceil);
        const auto c_top1 = clean_monotone_metric_curve(sorted_types, r_top1, high_prec_anchor, 0.0,  native_ceil);
        for (size_t i = 0; i < probed.size(); ++i) {
            cleaned[i].mean_kld  = c_mean[i];
            cleaned[i].p95_kld   = c_p95[i];
            cleaned[i].top1_drop = c_top1[i];
        }
    }

    std::map<ggml_type, group_quality_cost> by_type;
    for (size_t i = 0; i < probed.size(); ++i) {
        by_type[probed[i].type] = cleaned[i];
    }
    for (const ggml_type q : q_choices) {
        const auto it = by_type.find(q);
        if (it != by_type.end()) {
            out[q] = it->second;
        } else {
            out[q] = lookup_group_quality(anchor, g, q, corpus_weights, native_ceil);
        }
    }
    return out;
}

std::string build_quantize_cmd(const quant_advisor_recipe & r, const quant_advisor_solve_options & opts) {
    std::ostringstream ss;
    ss << "llama-quantize --allow-requantize";
    if (!opts.imatrix_hint.empty()) {
        ss << " --imatrix " << opts.imatrix_hint;
    }
    for (const auto & [tname, ttype] : r.tensor_types) {
        ss << " --tensor-type " << tname << "=" << ttype;
    }
    ss << " " << opts.source_gguf_hint << " " << opts.output_gguf_hint << " Q4_K_M";
    return ss.str();
}

// Convert portable quant_advisor_inventory into fit_advisor_inventory for the unified solver & emitter
fit_advisor_inventory to_fit_inventory(const quant_advisor_inventory & inv,
                                       const std::map<std::string, std::string> * chosen_tensor_types = nullptr) {
    fit_advisor_inventory fa;
    fa.path          = inv.model_name;
    fa.arch          = inv.arch;
    fa.n_layer       = inv.n_layer;
    fa.n_layer_nextn = inv.n_layer_nextn;
    fa.n_embd        = inv.n_embd;
    fa.n_head        = inv.n_head;
    fa.n_head_kv     = inv.n_head_kv;
    fa.n_expert      = inv.n_expert;
    fa.n_expert_used = inv.n_expert_used;
    fa.n_ff_exp      = inv.n_ff_exp;
    fa.head_size     = inv.head_size;
    fa.head_size_v   = inv.head_size_v;
    fa.is_mla        = inv.is_mla;

    const uint32_t n_layer_all = inv.n_layer + inv.n_layer_nextn;
    fa.layers.resize(n_layer_all + 1);
    for (uint32_t il = 0; il < n_layer_all; ++il) {
        const uint32_t ec = (il < inv.layer_exec_count.size())
            ? std::max<uint32_t>(1u, inv.layer_exec_count[il]) : 1u;
        fa.layers[il].exec_count = ec;
        if (ec > 1) {
            if (fa.loop_count <= 1) { fa.loop_start = il; }
            fa.loop_end   = il + 1;
            fa.loop_count = std::max(fa.loop_count, ec);
        }
    }

    fa.tensors.reserve(inv.tensors.size());
    for (const auto & td : inv.tensors) {
        fit_advisor_tensor t;
        t.name  = td.name;
        t.layer = td.layer;
        t.kind  = td.kind;
        ggml_type eff = td.fixed_type;
        if (chosen_tensor_types && td.quantizable) {
            const auto it = chosen_tensor_types->find(td.name);
            if (it != chosen_tensor_types->end()) {
                const ggml_type req = quant_advisor_parse_type(it->second);
                if (req != GGML_TYPE_COUNT) {
                    eff = quant_advisor_effective_type(td.ne, td.quantizable, td.fixed_type, req);
                }
            }
        }
        t.type   = eff;
        t.nbytes = quant_advisor_tensor_nbytes(td.ne, eff);
        fa.tensors.push_back(std::move(t));
    }
    return fa;
}

// Build an offline fit_advisor_graph_profile matching llama_graph_reserve() structure
fit_advisor_graph_profile build_offline_graph_profile(const quant_advisor_inventory & inv, uint32_t n_batch_pp) {
    fit_advisor_graph_profile gp;
    gp.ok         = true;
    gp.n_batch_pp = std::max<uint32_t>(1u, n_batch_pp);
    const uint32_t n_layer_all = inv.n_layer + inv.n_layer_nextn;
    const uint32_t base_ops    = inv.is_moe() ? 100u : 55u;

    gp.ops_per_layer_tg.assign(n_layer_all + 1, 0);
    gp.ops_per_layer_pp.assign(n_layer_all + 1, 0);
    for (uint32_t il = 0; il < n_layer_all; ++il) {
        const uint32_t ec = (il < inv.layer_exec_count.size()) ? std::max<uint32_t>(1u, inv.layer_exec_count[il]) : 1u;
        gp.ops_per_layer_tg[il] = base_ops * ec;
        gp.ops_per_layer_pp[il] = base_ops * ec;
    }
    gp.ops_global_tg = 4;
    gp.ops_global_pp = 4;

    gp.use_tg.resize(inv.tensors.size());
    gp.use_pp.resize(inv.tensors.size());
    const size_t act_b1 = (size_t) std::max<uint32_t>(1u, inv.n_embd) * sizeof(float);
    const size_t act_pp = act_b1 * gp.n_batch_pp;
    for (size_t i = 0; i < inv.tensors.size(); ++i) {
        const auto & td = inv.tensors[i];
        fit_advisor_tensor_use u1;
        u1.node_idx = (int) i;
        if (td.kind == FIT_ADVISOR_TENSOR_FFN_EXPS) {
            u1.op        = GGML_OP_MUL_MAT_ID;
            u1.is_matmul = true;
            u1.act_bytes = act_b1 * 2;
        } else if (td.kind == FIT_ADVISOR_TENSOR_TOKEN_EMBD) {
            u1.op        = GGML_OP_GET_ROWS;
            u1.is_matmul = false;
            u1.act_bytes = act_b1;
        } else if (td.kind == FIT_ADVISOR_TENSOR_ATTN || td.kind == FIT_ADVISOR_TENSOR_FFN || td.kind == FIT_ADVISOR_TENSOR_OUTPUT) {
            u1.op        = GGML_OP_MUL_MAT;
            u1.is_matmul = true;
            u1.act_bytes = act_b1 * 2;
        } else {
            u1.op        = GGML_OP_RMS_NORM;
            u1.is_matmul = false;
            u1.act_bytes = act_b1;
        }
        fit_advisor_tensor_use up = u1;
        up.act_bytes = (u1.act_bytes / std::max<size_t>(1, act_b1)) * act_pp;
        gp.use_tg[i] = u1;
        gp.use_pp[i] = up;
    }
    return gp;
}

// Emit server INI via fit-advisor's shared emit.cpp formatter so both tools produce identical validated presets
std::string format_unified_server_ini(const fit_advisor_inventory & inv_fa,
                                      const std::vector<std::string> & device_bufts,
                                      const fit_advisor_allocation & alloc,
                                      size_t host_model_bytes,
                                      int64_t host_ram_bytes,
                                      const quant_advisor_recipe & rec,
                                      const quant_advisor_solve_options & opts) {
    const std::string section = (rec.model_name.empty() ? "model" : rec.model_name) + "-" + rec.target_host;
    fit_advisor_candidate cand = alloc.to_candidate(inv_fa, device_bufts, section);
    cand.n_ctx            = rec.n_ctx;
    cand.n_slots          = rec.n_slots;
    cand.n_ubatch         = rec.n_ubatch;
    cand.flash_attn       = rec.flash_attn;
    cand.spec_mtp         = rec.use_mtp;
    cand.spec_draft_n     = rec.mtp_draft_n;
    cand.host_model_bytes = host_model_bytes;
    cand.host_ram_bytes   = host_ram_bytes;

    common_params p;
    p.cache_type_k = rec.kv_type_k;
    p.cache_type_v = rec.kv_type_v;
    bool has_ple = false;
    for (const auto & t : inv_fa.tensors) {
        if (t.name.find("per_layer_token_embd") != std::string::npos) {
            has_ple = true;
            break;
        }
    }
    if (opts.ple_mmap && has_ple) {
        p.load_mode = LLAMA_LOAD_MODE_MMAP;
    }
    fit_advisor_emit_compat compat;
    compat.mainline_compat          = opts.mainline_compat;
    compat.allow_old                = opts.allow_old;
    compat.allow_per_dev_op_offload = opts.allow_per_dev_op_offload;
    compat.allow_load_mode          = opts.allow_load_mode;
    auto pt = fit_advisor_passthrough(p, cand, compat);
    if (opts.ple_mmap && has_ple) {
        pt.erase(std::remove_if(pt.begin(), pt.end(), [](const fit_advisor_passthrough_option & o) {
            return o.env == "LLAMA_ARG_MMAP" && o.value == "false";
        }), pt.end());
    }

    // Append explicit allowed GPUs when coexistence subset was requested
    if (!opts.allowed_gpus.empty()) {
        std::vector<std::string> gpus;
        for (const auto & g : opts.allowed_gpus) {
            if (g != "none" && g != "NONE") {
                gpus.push_back(g);
            }
        }
        if (!gpus.empty()) {
            std::string v;
            for (size_t i = 0; i < gpus.size(); ++i) {
                v += (i ? "," : "") + gpus[i];
            }
            pt.push_back({ "LLAMA_ARG_DEVICE", v, "-dev " + v });
        }
    }

    common_params_model mdl;
    mdl.path = opts.output_gguf_hint;
    const auto em = fit_advisor_format_ini(section, mdl, cand, std::max<int32_t>(2048, (int32_t) rec.n_ubatch), pt, compat);
    if (em.ok) {
        return em.ini;
    }
    return "; fit_advisor_format_ini error: " + em.error + "\n";
}

// Inner solve for one fixed outer key (kv_type, ubatch, use_mtp, mtp_type, mtp_depth) via the unified fit-advisor MILP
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
                                            const quant_advisor_anchor * anchor,
                                            int highs_threads = 0,
                                            double shared_kld_scale = 0.0,
                                            double shared_ref_gen_us = 0.0,
                                            double shared_ref_pp_us = 0.0) {
    quant_advisor_solve_result res;
    if (hw.devices.empty()) {
        res.error = "hardware profile has no devices";
        return res;
    }

    // Separate GPUs (0..nd-1) from CPU (always placed at index nd in fit-advisor cost_devs)
    std::vector<const quant_advisor_hw_device *> gpu_devs;
    const quant_advisor_hw_device * cpu_dev = nullptr;
    for (const auto & d : hw.devices) {
        if (d.is_cpu) {
            cpu_dev = &d;
        } else {
            gpu_devs.push_back(&d);
        }
    }
    const size_t nd = gpu_devs.size();
    const size_t nk = nd + 1;
    const bool has_cpu = (cpu_dev != nullptr);
    if (nd == 0 && !has_cpu) {
        res.error = "hardware profile has no usable devices";
        return res;
    }

    std::vector<std::string> device_bufts;
    device_bufts.reserve(nd);
    std::vector<fit_advisor_cost_device> cost_devs(nk);
    std::vector<std::string> fp_keys(nk);

    auto find_meas = [&](const std::string & fp) -> const fit_advisor_device_measurements * {
        const auto it = hw.measurements.devices.find(fp);
        return it != hw.measurements.devices.end() ? &it->second : nullptr;
    };

    const int32_t default_offload = 32;
    for (size_t d = 0; d < nd; ++d) {
        device_bufts.push_back(gpu_devs[d]->buft);
        cost_devs[d].name              = gpu_devs[d]->name;
        cost_devs[d].meas              = find_meas(gpu_devs[d]->fingerprint_key);
        cost_devs[d].offload_min_batch = has_cpu ? default_offload : 0;
        cost_devs[d].is_cpu            = false;
        cost_devs[d].n_embd            = inv.n_embd;
        fp_keys[d]                     = gpu_devs[d]->fingerprint_key;
    }
    cost_devs[nd].name              = cpu_dev ? cpu_dev->name : "CPU";
    cost_devs[nd].meas              = cpu_dev ? find_meas(cpu_dev->fingerprint_key) : nullptr;
    cost_devs[nd].offload_min_batch = 0;
    cost_devs[nd].is_cpu            = true;
    cost_devs[nd].n_embd            = inv.n_embd;
    fp_keys[nd]                     = cpu_dev ? cpu_dev->fingerprint_key : "";

    // Build measured PCIe pair table from hw.measurements.pairs
    fit_advisor_pair_table pairs(nk, std::vector<fit_advisor_pair_rate>(nk));
    for (size_t a = 0; a < nk; ++a) {
        for (size_t b = 0; b < nk; ++b) {
            if (a == b || fp_keys[a].empty() || fp_keys[b].empty()) {
                continue;
            }
            const auto it = hw.measurements.pairs.find(fp_keys[a] + "->" + fp_keys[b]);
            if (it != hw.measurements.pairs.end()) {
                pairs[a][b] = it->second;
            }
        }
    }

    // Unified workload (with empirical multi-depth MTP acceptance curve!)
    fit_advisor_workload wl = fit_advisor_workload::preset(opts.workload);
    wl.n_ubatch    = ubatch;
    {
        const uint32_t slots = std::max<uint32_t>(1u, opts.n_slots);
        uint32_t eff_conc = slots;
        if (opts.concurrency > 0) {
            eff_conc = std::min(opts.concurrency, slots);
        } else if (opts.slot_duty_cycle > 0.0 && opts.slot_duty_cycle < 0.999) {
            eff_conc = std::max<uint32_t>(1u, std::min(slots, (uint32_t) std::llround((double) slots * opts.slot_duty_cycle)));
        }
        wl.concurrency = std::max<uint32_t>(1u, eff_conc);
    }
    wl.use_mtp     = use_mtp;
    wl.mtp_draft_n = use_mtp ? std::max<uint32_t>(1u, mtp_depth_in) : 0u;
    wl.mtp_accept  = mtp_accept_fallback;
    wl.mtp_decay   = mtp_decay_fallback;
    if (use_mtp && mtp_stats && !mtp_stats->accept_by_depth.empty()) {
        wl.mtp_accept_by_depth = mtp_stats->accept_by_depth;
    }
    if (has_cpu && nd > 0) {
        wl.op_offload_min_batch_dev.assign(nd, default_offload);
    }

    // KV quality delta from sensitivity.json
    quant_advisor_corpus_metrics kv_q;
    for (const auto & ke : sens.kv_entries) {
        if (ke.type_k == kv_k && ke.type_v == kv_v) {
            kv_q = ke.delta.weighted(opts.corpus_weights);
            break;
        }
    }

    // Build fit_advisor_inventory + offline graph profile
    const fit_advisor_inventory inv_fa = to_fit_inventory(inv);
    const fit_advisor_graph_profile gp = build_offline_graph_profile(inv, ubatch);
    const uint32_t n_layer_all         = inv.n_layer + inv.n_layer_nextn;
    const uint32_t active_layers       = inv.n_layer + (use_mtp ? inv.n_layer_nextn : 0u);

    // Largest reference MoE expert tensor (needed both to strip legacy op-offload copy pollution
    // from mem_profiles.compute_fixed_bytes and to size op-offload copy buffers separately).
    size_t max_exp_bytes_global = 0;
    for (size_t ti = 0; ti < inv.tensors.size(); ++ti) {
        if (inv.tensors[ti].kind == FIT_ADVISOR_TENSOR_FFN_EXPS) {
            max_exp_bytes_global = std::max(max_exp_bytes_global, inv_fa.tensors[ti].nbytes);
        }
    }

    // Compute per-layer KV bytes & compute buffers (preferring dynamically measured no_alloc mem_profiles)
    const quant_advisor_mem_profile_entry * mem_prof = inv.find_mem_profile(kv_k, kv_v);
    int64_t ctx_per_layer       = kv_bytes_per_layer(inv, opts.n_ctx, kv_k, kv_v);
    int64_t ctx_per_draft_layer = ctx_per_layer;
    int64_t ctx_fixed_bytes     = 0;
    int64_t dyn_compute_total   = 0;
    if (mem_prof != nullptr) {
        const double trunk_fixed  = mem_prof->ctx_fixed_bytes * (double) std::max<uint32_t>(1u, opts.n_slots);
        const double trunk_linear = mem_prof->ctx_bytes_per_tok * (double) opts.n_ctx;
        ctx_fixed_bytes           = (int64_t) std::llround(trunk_fixed);
        ctx_per_layer             = inv.n_layer > 0 ? (int64_t) std::llround(trunk_linear / (double) inv.n_layer) : 0;
        if (use_mtp && inv.n_layer_nextn > 0) {
            const double mtp_tot = mem_prof->mtp_ctx_fixed_bytes * (double) std::max<uint32_t>(1u, opts.n_slots)
                                 + mem_prof->mtp_ctx_bytes_per_tok * (double) opts.n_ctx;
            ctx_per_draft_layer = (int64_t) std::llround(mtp_tot / (double) inv.n_layer_nextn);
        }
        double pure_comp_fixed = mem_prof->compute_fixed_bytes;
        if (inv.is_moe() && max_exp_bytes_global > 0 &&
            pure_comp_fixed > 0.9 * (double) max_exp_bytes_global) {
            // Older inspect.cpp runs left op_offload enabled with n_gpu_layers=0, baking one
            // anchor-precision MoE weight copy buffer into compute_fixed_bytes. Strip it before
            // scaling linearly with ubatch; op-offload copies are modeled separately via compute_copies.
            pure_comp_fixed = std::max(256.0 * (double) MB, pure_comp_fixed - (double) max_exp_bytes_global);
        }
        const double ub_scale = (double) ubatch / (double) std::max<uint32_t>(1u, mem_prof->ubatch_ref);
        const double comp_b   = pure_comp_fixed * ub_scale
                              + mem_prof->compute_bytes_per_tok * (double) opts.n_ctx
                              + (use_mtp ? mem_prof->mtp_compute_extra_bytes : 0.0);
        dyn_compute_total = std::max<int64_t>(256ll * MB, (int64_t) std::llround(comp_b));
    } else {
        // Hybrid SSM/DeltaNet fallback when mem_profiles is absent
        uint32_t n_ssm = 0, n_full = 0;
        for (uint32_t il = 0; il < inv.n_layer; ++il) {
            bool has_ssm = false, has_kv = false;
            for (const auto & td : inv.tensors) {
                if (td.layer == (int32_t) il) {
                    if (td.name.find("ssm_") != std::string::npos) { has_ssm = true; }
                    if (td.name.find("attn_k.") != std::string::npos || td.name.find("attn_kv") != std::string::npos) { has_kv = true; }
                }
            }
            if (has_ssm && !has_kv) { ++n_ssm; } else { ++n_full; }
        }
        if (n_ssm > 0 && n_full > 0 && inv.n_layer > 0) {
            const int64_t total_kv = (int64_t) n_full * ctx_per_layer + (int64_t) n_ssm * 16ll * MB * (int64_t) std::max<uint32_t>(1u, opts.n_slots);
            ctx_per_layer = total_kv / (int64_t) inv.n_layer;
        }
    }

    // Disaggregate band-level quant_advisor_groups into per-layer fit_advisor_quant_units
    // while keeping all ffn_exps tensors of each layer atomic in one placement unit!
    const std::vector<ggml_type> ladder = opts.ladder.empty() ? quant_advisor_default_ladder() : opts.ladder;
    std::vector<fit_advisor_placement_unit> placement_units;
    std::vector<fit_advisor_quant_unit>     quant_units;
    std::map<uint32_t, int>                 exp_pu_by_layer;

    // Precompute one atomic placement unit per layer that has FFN_EXPS tensors
    for (uint32_t il = 0; il < active_layers; ++il) {
        bool has_exps = false;
        size_t max_t  = 0;
        for (size_t ti = 0; ti < inv.tensors.size(); ++ti) {
            const auto & td = inv.tensors[ti];
            if (td.layer == (int32_t) il && td.kind == FIT_ADVISOR_TENSOR_FFN_EXPS) {
                has_exps = true;
                max_t = std::max(max_t, inv_fa.tensors[ti].nbytes);
            }
        }
        if (has_exps) {
            fit_advisor_placement_unit pu;
            pu.layer          = il;
            pu.home_block     = (il < inv.n_layer) ? (int) il : (int) inv.n_layer;
            pu.allow_cpu_only = false;
            pu.max_bytes_ref  = max_t;
            pu.act_bytes_ver  = (size_t) std::max<uint32_t>(1u, inv.n_embd) * sizeof(float) * (wl.concurrency * (1u + wl.mtp_draft_n)) * 2;
            pu.act_bytes_pp   = (size_t) std::max<uint32_t>(1u, inv.n_embd) * sizeof(float) * ubatch * 2;
            exp_pu_by_layer[il] = (int) placement_units.size();
            placement_units.push_back(pu);
        }
    }

    for (const auto & pu : placement_units) {
        max_exp_bytes_global = std::max(max_exp_bytes_global, pu.max_bytes_ref);
    }

    // Track per-group sub-units to reconstruct backward-compatible group_types/group_devices
    std::vector<std::vector<size_t>> group_to_units(inv.groups.size());

    for (size_t gi = 0; gi < inv.groups.size(); ++gi) {
        const auto & g = inv.groups[gi];
        const bool is_mtp_group = (g.layer_begin >= (int32_t) inv.n_layer);
        if (!use_mtp && is_mtp_group) {
            continue;
        }

        // Determine candidate quant ladder for this group
        const ggml_type native_ceil = quant_advisor_group_native_ceiling(inv, g);
        std::vector<ggml_type> q_choices;
        if (g.pinned) {
            q_choices.push_back(g.pinned_type);
        } else if (is_mtp_group && mtp_type_override != GGML_TYPE_COUNT) {
            q_choices.push_back(mtp_type_override);
        } else {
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

        // Enforce native precision ceiling (e.g. MXFP4 routed experts in DeepSeek-V4.1):
        // never up-quantize above native source precision, and always include native_ceil as the lossless top rung.
        if (!g.pinned && !is_mtp_group && native_ceil != GGML_TYPE_COUNT) {
            const double ceil_bpw = type_bpw(native_ceil);
            std::vector<ggml_type> capped;
            bool has_ceil = false;
            for (const ggml_type q : q_choices) {
                if (type_bpw(q) <= ceil_bpw + 1e-6) {
                    capped.push_back(q);
                    if (q == native_ceil) {
                        has_ceil = true;
                    }
                }
            }
            if (!has_ceil) {
                capped.push_back(native_ceil);
            }
            std::stable_sort(capped.begin(), capped.end(), [&](ggml_type a, ggml_type b) {
                const double ba = type_bpw(a);
                const double bb = type_bpw(b);
                if (std::abs(ba - bb) > 1e-6) { return ba < bb; }
                const bool a_ceil = (a == native_ceil);
                const bool b_ceil = (b == native_ceil);
                return !a_ceil && b_ceil;
            });
            q_choices = std::move(capped);
        }

        // Optional per-role minimum quant floors (e.g. attn >= q6_K, output >= q6_K, ffn_exps_down >= q3_K)
        if (!g.pinned && !is_mtp_group && !opts.role_min_quant.empty() && q_choices.size() > 1) {
            double floor_bpw = 0.0;
            for (const auto & [rkey, qname] : opts.role_min_quant) {
                if (g.role == rkey || g.id.find(rkey) != std::string::npos) {
                    const ggml_type qt = quant_advisor_parse_type(qname);
                    if (qt != GGML_TYPE_COUNT) {
                        floor_bpw = std::max(floor_bpw, type_bpw(qt));
                    }
                }
            }
            if (floor_bpw > 0.0) {
                std::vector<ggml_type> filtered;
                for (const ggml_type q : q_choices) {
                    if (type_bpw(q) + 1e-6 >= floor_bpw) {
                        filtered.push_back(q);
                    }
                }
                if (!filtered.empty()) {
                    q_choices = std::move(filtered);
                }
            }
        }

        // On MoE models, small dense attn/ffn_shexp layers stay high-precision on GPU and represent <5% of total bytes:
        // keep top-2/3 highest-quality quant choices for dense layers when band > 1 layer so HiGHS focuses its branch-and-bound
        // budget on per-layer MoE expert placement + mixed quantization (95% of weights & latency!).
        if (inv.is_moe() && !g.pinned && !is_mtp_group && g.kind != FIT_ADVISOR_TENSOR_FFN_EXPS &&
            g.kind != FIT_ADVISOR_TENSOR_TOKEN_EMBD && q_choices.size() > 4) {
            std::vector<ggml_type> compact;
            compact.push_back(q_choices.front());
            compact.push_back(q_choices[q_choices.size() / 2]);
            compact.push_back(q_choices[q_choices.size() - 2]);
            compact.push_back(q_choices.back());
            q_choices = std::move(compact);
        }

        // Partition g's tensors by layer so multi-layer bands disaggregate cleanly into per-layer quant units!
        std::map<int32_t, std::vector<size_t>> by_layer;
        int64_t total_group_elems = 0;
        for (const size_t ti : g.tensor_indices) {
            if (ti < inv.tensors.size()) {
                by_layer[inv.tensors[ti].layer].push_back(ti);
                total_group_elems += inv.tensors[ti].n_elements();
            }
        }

        std::set<ggml_type> dominated_q;
        const auto cleaned_q = is_mtp_group
            ? std::map<ggml_type, group_quality_cost>{}
            : build_monotone_group_quality(anchor, inv, g, q_choices, opts.corpus_weights, &dominated_q);
        if (!dominated_q.empty() && q_choices.size() > 1) {
            std::vector<ggml_type> non_dom;
            non_dom.reserve(q_choices.size());
            for (const ggml_type q : q_choices) {
                if (dominated_q.count(q) == 0) {
                    non_dom.push_back(q);
                }
            }
            if (!non_dom.empty()) {
                q_choices = std::move(non_dom);
            }
        }

        const auto prev_it = opts.prev_group_types.find(g.id);
        for (const auto & [layer_id, t_indices] : by_layer) {
            int64_t sub_elems = 0;
            for (const size_t ti : t_indices) {
                sub_elems += inv.tensors[ti].n_elements();
            }
            const double elem_frac = total_group_elems > 0
                ? (double) sub_elems / (double) total_group_elems
                : 1.0 / (double) std::max<size_t>(1, by_layer.size());

            bool is_ple_unit = false;
            for (const size_t ti : t_indices) {
                if (ti < inv.tensors.size() && inv.tensors[ti].name.find("per_layer_token_embd") != std::string::npos) {
                    is_ple_unit = true;
                    break;
                }
            }

            fit_advisor_quant_unit qu;
            qu.id              = (by_layer.size() == 1) ? g.id : ("L" + std::to_string(layer_id) + "_" + g.role);
            qu.parent_group_id = g.id;
            qu.tensor_idx      = t_indices;
            qu.is_mtp          = is_mtp_group;
            qu.is_token_embd   = (g.kind == FIT_ADVISOR_TENSOR_TOKEN_EMBD);
            qu.allow_cpu_only  = qu.is_token_embd;
            qu.force_cpu_only  = is_ple_unit;

            if (g.kind == FIT_ADVISOR_TENSOR_FFN_EXPS && layer_id >= 0 && exp_pu_by_layer.count((uint32_t) layer_id)) {
                qu.placement_unit = exp_pu_by_layer[(uint32_t) layer_id];
                qu.block_idx      = (layer_id < (int32_t) inv.n_layer) ? layer_id : (int) inv.n_layer;
            } else if (qu.is_token_embd) {
                fit_advisor_placement_unit pu;
                pu.layer          = n_layer_all;
                pu.home_block     = -1;
                pu.allow_cpu_only = true;
                pu.force_cpu_only = is_ple_unit;
                qu.placement_unit = (int) placement_units.size();
                placement_units.push_back(pu);
            } else if (layer_id >= 0 && layer_id < (int32_t) inv.n_layer) {
                qu.placement_unit = -1;
                qu.block_idx      = layer_id;
            } else {
                // Global output/norm or draft tail block
                qu.placement_unit = -1;
                qu.block_idx      = (int) inv.n_layer;
            }

            for (const ggml_type q : q_choices) {
                size_t sub_bytes = 0;
                size_t milp_bytes = 0;
                for (const size_t ti : t_indices) {
                    const auto & td = inv.tensors[ti];
                    const ggml_type eff = quant_advisor_effective_type(td.ne, td.quantizable, td.fixed_type, q);
                    const size_t tb = quant_advisor_tensor_nbytes(td.ne, eff);
                    sub_bytes += tb;
                    if (opts.ple_mmap && td.name.find("per_layer_token_embd") != std::string::npos) {
                        milp_bytes += std::min<size_t>(tb, 128ull * MB);
                    } else {
                        milp_bytes += tb;
                    }
                }
                group_quality_cost qc;
                if (!is_mtp_group) {
                    const auto qit = cleaned_q.find(q);
                    qc = (qit != cleaned_q.end()) ? qit->second : lookup_group_quality(anchor, g, q, opts.corpus_weights, native_ceil);
                }
                fit_advisor_quant_option opt;
                opt.type         = q;
                opt.bytes        = milp_bytes;
                opt.mean_kld     = qc.mean_kld  * elem_frac;
                opt.p95_kld      = qc.p95_kld   * elem_frac;
                opt.top1_drop    = qc.top1_drop * elem_frac;
                if (opts.max_band_kld_thresh > 0.0 && qc.mean_kld > opts.max_band_kld_thresh) {
                    opt.extra_cost = opts.max_band_kld_penalty * (qc.mean_kld - opts.max_band_kld_thresh) * elem_frac;
                }
                opt.changed_prev = (prev_it != opts.prev_group_types.end() && prev_it->second != ggml_type_name(q));
                qu.options.push_back(opt);
            }
            // Exact lossless Pareto pruning: drop any quant option strictly dominated in bytes + all quality metrics
            // (preserving the previous option when a trust-region change budget is active).
            if (qu.options.size() > 2) {
                std::vector<fit_advisor_quant_option> pruned;
                pruned.reserve(qu.options.size());
                for (size_t i = 0; i < qu.options.size(); ++i) {
                    const auto & b = qu.options[i];
                    if (opts.max_group_changes > 0 && !b.changed_prev) {
                        pruned.push_back(b);
                        continue;
                    }
                    bool dominated = false;
                    for (size_t j = 0; j < qu.options.size(); ++j) {
                        if (i == j) { continue; }
                        const auto & a = qu.options[j];
                        const bool le_all = a.bytes <= b.bytes &&
                                            a.mean_kld <= b.mean_kld + 1e-12 &&
                                            a.p95_kld <= b.p95_kld + 1e-12 &&
                                            a.top1_drop <= b.top1_drop + 1e-12;
                        const bool lt_any = a.bytes < b.bytes ||
                                            a.mean_kld < b.mean_kld - 1e-12 ||
                                            a.p95_kld < b.p95_kld - 1e-12 ||
                                            a.top1_drop < b.top1_drop - 1e-12;
                        if (le_all && (lt_any || j < i)) {
                            dominated = true;
                            break;
                        }
                    }
                    if (!dominated) {
                        pruned.push_back(b);
                    }
                }
                if (!pruned.empty()) {
                    qu.options = std::move(pruned);
                }
            }
            group_to_units[gi].push_back(quant_units.size());
            quant_units.push_back(std::move(qu));
        }
    }

    // Populate unified fit_advisor_quant_solve_input
    fit_advisor_quant_solve_input qin;
    qin.inv             = &inv_fa;
    qin.gp              = &gp;
    qin.devices         = &cost_devs;
    qin.pairs           = &pairs;
    qin.wl              = &wl;
    qin.device_bufts    = &device_bufts;
    qin.placement_units = std::move(placement_units);
    qin.quant_units     = std::move(quant_units);

    qin.base.n_ctx         = opts.n_ctx;
    qin.base.n_slots       = opts.n_slots;
    qin.base.n_ubatch      = ubatch;
    qin.base.flash_attn    = 1;
    qin.base.draft_mtp     = use_mtp;
    qin.base.mtp_draft_n   = wl.mtp_draft_n;
    qin.base.tensor_device.assign(inv_fa.tensors.size(), nd > 0 ? 0 : fit_advisor_allocation::DEV_CPU);
    if (has_cpu && nd > 0) {
        qin.base.op_offload_min_batch_dev.assign(nd, default_offload);
    }

    qin.budget.resize(nd, 0);
    qin.compute_layers.resize(nd, 0);
    qin.compute_copies.resize(nd, 0);
    qin.compute_store.resize(nd, 0);
    qin.copies_ref_bytes.resize(nd, 0);
    for (size_t d = 0; d < nd; ++d) {
        const int64_t margin = gpu_devs[d]->margin;
        qin.budget[d] = std::max<int64_t>(0, gpu_devs[d]->free_memory - margin);

        // Physics-based store-only compute buffer for a GPU with tensor-split=0 that only executes
        // -ot routed MoE mul_mat_id ops: intermediate activations (gate, up, swiglu: 3*n_ff_exp +
        // down: n_embd) * n_expert_used * ubatch * 4B, plus ~35% gallocr/q8_1 scratch + 256 MiB driver pad.
        int64_t moe_store_est = 256ll * MB;
        if (inv.is_moe()) {
            const int64_t n_ff  = inv.n_ff_exp > 0 ? (int64_t) inv.n_ff_exp : (int64_t) inv.n_embd;
            const int64_t n_act = (int64_t) std::max<uint32_t>(1u, inv.n_expert_used);
            const int64_t moe_act_bytes = (3ll * n_ff + (int64_t) inv.n_embd) * n_act * (int64_t) ubatch * (int64_t) sizeof(float);
            moe_store_est = std::max<int64_t>(384ll * MB, (int64_t) std::llround(1.35 * (double) moe_act_bytes) + 384ll * MB);
        }

        if (dyn_compute_total > 0) {
            // Every layer-holding GPU executes full ubatch layer activations; add scratch + unaccounted
            // driver overhead pad (256 MiB on single-GPU, 512 MiB on multi-GPU where extra CUDA contexts/NCCL apply).
            const int64_t pad = (nd <= 1) ? 256ll * MB : 512ll * MB;
            qin.compute_layers[d] = std::max<int64_t>(512ll * MB, dyn_compute_total) + pad;
            qin.compute_store[d]  = inv.is_moe()
                ? std::min<int64_t>(qin.compute_layers[d], moe_store_est)
                : std::min<int64_t>(qin.compute_layers[d], 384ll * MB);
        } else {
            qin.compute_layers[d] = std::max<int64_t>(512ll * MB, moe_store_est + 256ll * MB);
            qin.compute_store[d]  = inv.is_moe() ? moe_store_est : 256ll * MB;
        }
        // Account for op-offload copy buffer on layer-holding GPUs when CPU experts may exist.
        // llama.cpp copies at most one quantized MoE tensor at a time (~0.55x of Q8_0 ref, capped at 1792 MiB).
        if (has_cpu && !opts.gpu_only && max_exp_bytes_global > 0 && inv.is_moe()) {
            const int64_t copy_est = std::min<int64_t>(1792ll * MB,
                std::max<int64_t>(512ll * MB, (int64_t) std::llround(0.55 * (double) max_exp_bytes_global)));
            qin.compute_copies[d]   = std::min<int64_t>(copy_est, (int64_t) max_exp_bytes_global);
            qin.copies_ref_bytes[d] = (int64_t) max_exp_bytes_global;
        }
    }

    qin.has_cpu             = has_cpu;
    qin.gpu_only            = opts.gpu_only;
    qin.host_budget         = has_cpu ? std::max<int64_t>(0, cpu_dev->free_memory - cpu_dev->margin - 2048ll * MB) : -1;
    qin.ctx_per_layer       = ctx_per_layer;
    qin.ctx_per_draft_layer = ctx_per_draft_layer;
    qin.ctx_fixed_bytes     = ctx_fixed_bytes;
    qin.n_ctx_train         = std::max<uint32_t>(opts.n_ctx, 8192u);
    qin.mem_profile_exact   = (mem_prof != nullptr);

    qin.mode = (opts.mode == QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED) ? FIT_ADVISOR_QMODE_MIN_KLD_FOR_SPEED
             : (opts.mode == QUANT_ADVISOR_MODE_MIN_TIME_FOR_KLD)  ? FIT_ADVISOR_QMODE_MIN_TIME_FOR_KLD
             : (opts.mode == QUANT_ADVISOR_MODE_ELASTIC)           ? FIT_ADVISOR_QMODE_ELASTIC
             : FIT_ADVISOR_QMODE_WEIGHTED;
    qin.min_gen_tps            = opts.min_gen_tps;
    qin.max_request_s          = opts.max_request_s;
    qin.max_kld                = opts.max_kld;
    qin.time_weight            = opts.time_weight;
    qin.e_gen                  = opts.e_gen;
    qin.e_pp                   = opts.e_pp;
    qin.kld_scale              = shared_kld_scale;
    qin.ref_gen_us_per_tok     = shared_ref_gen_us;
    qin.ref_pp_us_per_tok      = shared_ref_pp_us;
    qin.target_gen_tps         = opts.target_gen_tps;
    qin.target_pp_tps          = opts.target_pp_tps;
    qin.hard_speed_floor       = opts.hard_speed_floor;
    qin.soft_speed_knee        = opts.soft_speed_knee;
    qin.beta_slow_1            = opts.beta_slow_1;
    qin.beta_slow_2            = opts.beta_slow_2;
    qin.vram_headroom_frac     = opts.vram_headroom_frac;
    qin.vram_headroom_penalty  = (opts.mode == QUANT_ADVISOR_MODE_ELASTIC) ? opts.vram_headroom_penalty : 0.0;
    qin.free_gpu_bonus         = opts.free_gpu_bonus;
    qin.contiguous_layer_homes = opts.mainline_compat || !opts.allow_old;
    const double base_kld   = anchor ? anchor->base_metrics.weighted(opts.corpus_weights).mean_kld  : 0.0;
    const double base_p95   = anchor ? anchor->base_metrics.weighted(opts.corpus_weights).p95_kld   : 0.0;
    const double base_top1  = anchor ? anchor->base_metrics.weighted(opts.corpus_weights).top1_drop : 0.0;
    qin.base_kld            = base_kld  + kv_q.mean_kld;
    qin.base_p95            = base_p95  + kv_q.p95_kld;
    qin.base_top1           = base_top1 + kv_q.top1_drop;
    qin.p95_kld_threshold   = opts.p95_kld_threshold;
    qin.p95_kld_penalty     = opts.p95_kld_penalty;
    qin.top1_drop_threshold = opts.top1_drop_threshold;
    qin.top1_drop_penalty   = opts.top1_drop_penalty;
    qin.max_unit_changes    = opts.max_group_changes;
    qin.time_limit_s        = opts.time_limit_s;
    qin.mip_rel_gap         = opts.mip_rel_gap;
    qin.threads             = highs_threads;

    const fit_advisor_quant_solve_result sol = fit_advisor_solve_quant_placement(qin);
    res.solve_time_s = sol.t_solve_s;
    if (!sol.ok) {
        res.error = sol.error;
        return res;
    }

    res.ok         = true;
    res.optimal    = sol.optimal;
    res.slack_p95  = sol.slack_p95;
    res.slack_top1 = sol.slack_top1;
    res.pred_obj   = sol.pred_obj;
    res.gpus_used  = sol.gpus_used;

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
    rec.mtp_draft_n        = wl.mtp_draft_n;
    rec.mtp_type           = (use_mtp && mtp_type_override != GGML_TYPE_COUNT) ? ggml_type_name(mtp_type_override) : "";
    rec.mtp_accept         = (use_mtp && mtp_stats && !mtp_stats->accept_by_depth.empty()) ? mtp_stats->accept_by_depth[0] : wl.mtp_accept;
    rec.mtp_decay          = wl.mtp_decay;
    if (use_mtp && mtp_stats) {
        rec.mtp_accept_by_depth = mtp_stats->accept_by_depth;
    }

    auto buft_of = [&](int dev) -> std::string {
        return (dev >= 0 && (size_t) dev < device_bufts.size()) ? device_bufts[(size_t) dev] : "CPU";
    };

    // Populate exact per-tensor types and per-tensor devices from every quant unit
    rec.tensor_types.clear();
    rec.tensor_devices.clear();
    for (size_t u = 0; u < qin.quant_units.size(); ++u) {
        const auto & qu = qin.quant_units[u];
        const ggml_type chosen_q = sol.unit_types[u];
        const std::string chosen_dev = buft_of(sol.unit_devices[u]);
        for (const size_t ti : qu.tensor_idx) {
            if (ti < inv.tensors.size()) {
                const auto & td = inv.tensors[ti];
                rec.tensor_devices[td.name] = chosen_dev;
                if (td.quantizable) {
                    const ggml_type eff = quant_advisor_effective_type(td.ne, td.quantizable, td.fixed_type, chosen_q);
                    rec.tensor_types[td.name] = ggml_type_name(eff);
                }
            }
        }
        if (qu.is_mtp && rec.mtp_type.empty() && qu.options.size() > 1) {
            rec.mtp_type = ggml_type_name(chosen_q);
        }
    }
    rec.device_used_bytes.clear();
    for (size_t d = 0; d < device_bufts.size() && d < sol.gpu_used_bytes.size(); ++d) {
        rec.device_used_bytes[device_bufts[d]] = (uint64_t) sol.gpu_used_bytes[d];
    }
    if (has_cpu) {
        rec.device_used_bytes["CPU"] = (uint64_t) sol.host_bytes;
    }

    // Populate backward-compatible band-level group_types and group_devices (majority by bytes)
    for (size_t gi = 0; gi < inv.groups.size(); ++gi) {
        if (group_to_units[gi].empty()) {
            continue;
        }
        std::map<std::string, size_t> type_votes, dev_votes;
        for (const size_t u : group_to_units[gi]) {
            const size_t b = qin.quant_units[u].options[(size_t) sol.unit_option_idx[u]].bytes;
            type_votes[ggml_type_name(sol.unit_types[u])] += std::max<size_t>(1, b);
            dev_votes[buft_of(sol.unit_devices[u])]       += std::max<size_t>(1, b);
        }
        auto best_key = [](const std::map<std::string, size_t> & m) {
            std::string bk; size_t bv = 0;
            for (const auto & [k, v] : m) { if (v > bv) { bv = v; bk = k; } }
            return bk;
        };
        rec.group_types[inv.groups[gi].id]   = best_key(type_votes);
        rec.group_devices[inv.groups[gi].id] = best_key(dev_votes);
    }

    for (uint32_t il = 0; il < active_layers; ++il) {
        const size_t b = (il < inv.n_layer) ? (size_t) il : (size_t) inv.n_layer;
        if (b < sol.block_homes.size()) {
            rec.layer_homes[il] = buft_of(sol.block_homes[b]);
        }
    }

    // Compute true on-disk GGUF bytes across all active tensors (preserving full Engram/PLE size even when --ple-mmap caps MILP RAM!)
    const fit_advisor_inventory inv_chosen = to_fit_inventory(inv, &rec.tensor_types);
    size_t disk_total_bytes = 0;
    for (const auto & t : inv_chosen.tensors) {
        if (!use_mtp && t.layer >= (int32_t) inv.n_layer) {
            continue;
        }
        disk_total_bytes += t.nbytes;
    }
    const size_t reported_total_bytes = disk_total_bytes > 0 ? disk_total_bytes : sol.total_bytes;

    const int64_t active_elems = use_mtp ? inv.total_elements() : inv.trunk_elements();
    rec.predicted_bytes        = reported_total_bytes;
    rec.predicted_bpw          = active_elems > 0 ? (8.0 * (double) reported_total_bytes / (double) active_elems) : 0.0;
    rec.predicted_request_us   = sol.pred_req_us;
    rec.predicted_gen_tps      = sol.pred_gen_tps;
    rec.predicted_prompt_tps   = sol.pred_prompt_tps;
    rec.predicted_metrics.mean_kld  = sol.pred_kld;
    rec.predicted_metrics.p95_kld   = sol.pred_p95;
    rec.predicted_metrics.top1_drop = sol.pred_top1;

    // Emit unified server INI directly from sol.alloc via fit-advisor's emit.cpp!
    const int64_t host_ram_total = cpu_dev ? cpu_dev->total_memory : 0;
    rec.quantize_cmd = build_quantize_cmd(rec, opts);
    rec.server_ini   = format_unified_server_ini(inv_chosen, device_bufts, sol.alloc, sol.host_bytes, host_ram_total, rec, opts);
    return res;
}

} // namespace

void quant_advisor_format_recipe_outputs(const quant_advisor_inventory & inv,
                                         const quant_advisor_hardware & hw,
                                         const quant_advisor_solve_options & opts,
                                         quant_advisor_recipe & recipe) {
    // Preserve per-layer tensor_types if already populated; otherwise expand from group_types
    if (recipe.tensor_types.empty()) {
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
    }

    // Reconstruct fit_advisor_allocation from recipe.layer_homes + recipe.group_devices and emit via fit-advisor/emit.cpp
    std::vector<std::string> device_bufts;
    int64_t host_ram_total = 0;
    for (const auto & d : hw.devices) {
        if (d.is_cpu) {
            host_ram_total = d.total_memory;
        } else {
            device_bufts.push_back(d.buft);
        }
    }
    auto dev_idx_of = [&](const std::string & buft) -> int {
        for (size_t d = 0; d < device_bufts.size(); ++d) {
            if (device_bufts[d] == buft) {
                return (int) d;
            }
        }
        return fit_advisor_allocation::DEV_CPU;
    };

    const fit_advisor_inventory inv_fa = to_fit_inventory(inv, &recipe.tensor_types);
    const uint32_t n_layer_all = inv.n_layer + inv.n_layer_nextn;
    std::vector<int> layer_homes(n_layer_all + 1, fit_advisor_allocation::DEV_CPU);
    for (const auto & [il, dev] : recipe.layer_homes) {
        if (il < layer_homes.size()) {
            layer_homes[il] = dev_idx_of(dev);
        }
    }
    if (!recipe.layer_homes.empty() && inv.n_layer > 0) {
        layer_homes[n_layer_all] = layer_homes[inv.n_layer - 1];
    }

    fit_advisor_allocation base;
    base.n_ctx       = recipe.n_ctx;
    base.n_slots     = recipe.n_slots;
    base.n_ubatch    = recipe.n_ubatch;
    base.flash_attn  = recipe.flash_attn;
    base.draft_mtp   = recipe.use_mtp;
    base.mtp_draft_n = recipe.mtp_draft_n;
    base.tensor_device.assign(inv_fa.tensors.size(), fit_advisor_allocation::DEV_CPU);
    fit_advisor_allocation alloc = base.with_layer_homes(inv_fa, device_bufts.size(), layer_homes);

    size_t host_bytes = 0;
    for (const auto & g : inv.groups) {
        const auto it = recipe.group_devices.find(g.id);
        if (it == recipe.group_devices.end()) {
            continue;
        }
        const int dev = dev_idx_of(it->second);
        for (const size_t ti : g.tensor_indices) {
            if (ti < alloc.tensor_device.size()) {
                alloc.tensor_device[ti] = dev;
                if (dev == fit_advisor_allocation::DEV_CPU) {
                    host_bytes += inv_fa.tensors[ti].nbytes;
                }
            }
        }
    }

    recipe.quantize_cmd = build_quantize_cmd(recipe, opts);
    recipe.server_ini   = format_unified_server_ini(inv_fa, device_bufts, alloc, host_bytes, host_ram_total, recipe, opts);
}

static quant_advisor_hardware apply_coexistence_constraints(const quant_advisor_hardware & hw,
                                                            const quant_advisor_solve_options & opts) {
    if (opts.allowed_gpus.empty() && opts.reserve_ram_gib <= 0.0 && opts.reserve_vram_gib <= 0.0 && opts.per_gpu_reserve_gib.empty()) {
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
            const std::string idx_str  = std::to_string(cur_gpu_idx);
            const std::string name_lo  = to_lower(d.name);
            const std::string buft_lo  = to_lower(d.buft);
            bool keep = opts.allowed_gpus.empty();
            if (!keep) {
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
                int64_t extra_b = res_vram_b;
                for (const auto & [rk, rgib] : opts.per_gpu_reserve_gib) {
                    const std::string rlo = to_lower(rk);
                    if (rlo == idx_str || rlo == name_lo || rlo == buft_lo) {
                        extra_b = std::max<int64_t>(extra_b, (int64_t) std::llround(std::max(0.0, rgib) * 1024.0 * (double) MB));
                    }
                }
                if (extra_b > 0) {
                    d.free_memory = std::max<int64_t>(0, d.free_memory - extra_b);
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
        bool                           use_mtp    = false;
        ggml_type                      mtp_type   = GGML_TYPE_COUNT;
        uint32_t                       mtp_depth  = 0;
        bool                           has_stats  = false;
        quant_advisor_mtp_corpus_stats stats;
        double                         mtp_accept = 0.75;
        double                         mtp_decay  = 0.85;
    };

    std::vector<mtp_plan> mtp_plans;
    mtp_plans.push_back(mtp_plan{}); // always consider MTP disabled

    if (opts.allow_mtp && inv.n_layer_nextn > 0) {
        const uint32_t max_d = std::max<uint32_t>(1u, opts.max_mtp_depth);
        std::vector<const quant_advisor_mtp_entry *> matching_mtp;
        for (const auto & m : sens.mtp_entries) {
            if (!opts.pin_mtp_type.empty() && std::string(ggml_type_name(m.mtp_type)) != opts.pin_mtp_type) {
                continue;
            }
            if (!anchor || m.anchor_name == anchor->name || m.anchor_name.empty()) {
                matching_mtp.push_back(&m);
            }
        }
        if (matching_mtp.empty()) {
            for (const auto & m : sens.mtp_entries) {
                if (!opts.pin_mtp_type.empty() && std::string(ggml_type_name(m.mtp_type)) != opts.pin_mtp_type) {
                    continue;
                }
                matching_mtp.push_back(&m);
            }
        }
        auto select_mtp_depths = [&](const quant_advisor_mtp_corpus_stats & wstats, double acc, double dec, uint32_t d_cap) {
            std::vector<uint32_t> ds;
            if (opts.pin_mtp_depth > 0) {
                ds.push_back(std::min<uint32_t>(opts.pin_mtp_depth, d_cap));
                return ds;
            }
            uint32_t best_d = 1;
            double best_score = -1.0;
            for (uint32_t d = 1; d <= d_cap; ++d) {
                double tps_mul = 1.0;
                if (!wstats.cum_by_depth.empty()) {
                    for (uint32_t k = 0; k < d && k < wstats.cum_by_depth.size(); ++k) {
                        tps_mul += wstats.cum_by_depth[k];
                    }
                } else {
                    double p = 1.0;
                    for (uint32_t k = 0; k < d; ++k) {
                        p *= acc * std::pow(dec, (double) k);
                        tps_mul += p;
                    }
                }
                const double sc = tps_mul / (1.0 + 0.14 * (double) d);
                if (sc > best_score) {
                    best_score = sc;
                    best_d = d;
                }
            }
            ds.push_back(best_d);
            if (best_d > 1 && !opts.gpu_only) {
                ds.push_back(1);
            }
            return ds;
        };

        if (!matching_mtp.empty()) {
            // Pareto-prune dominated MTP quant types (when not explicitly pinned) so we don't solve redundant
            // MILPs for larger MTP quants that have equal or lower expected tokens/step than a smaller quant.
            struct mtp_cand_info {
                const quant_advisor_mtp_entry * entry = nullptr;
                quant_advisor_mtp_corpus_stats  wstats;
                double bpw = 0.0;
                double best_tps_mul = 1.0;
                std::vector<uint32_t> depths;
            };
            std::vector<mtp_cand_info> cands;
            for (const auto * m : matching_mtp) {
                mtp_cand_info ci;
                ci.entry  = m;
                ci.wstats = m->weighted(opts.corpus_weights);
                ci.bpw    = type_bpw(m->mtp_type);
                const uint32_t d_cap = !ci.wstats.cum_by_depth.empty()
                    ? std::min<uint32_t>(max_d, (uint32_t) ci.wstats.cum_by_depth.size())
                    : std::min<uint32_t>(max_d, 4u);
                ci.depths = select_mtp_depths(ci.wstats, m->mtp_accept, m->mtp_decay, d_cap);
                const uint32_t d0 = ci.depths.empty() ? 1u : ci.depths.front();
                ci.best_tps_mul = !ci.wstats.cum_by_depth.empty()
                    ? ci.wstats.tokens_per_step(d0)
                    : (1.0 + m->mtp_accept);
                cands.push_back(std::move(ci));
            }
            if (opts.pin_mtp_type.empty() && cands.size() > 3) {
                std::sort(cands.begin(), cands.end(), [](const mtp_cand_info & a, const mtp_cand_info & b) {
                    return a.bpw < b.bpw;
                });
                std::vector<mtp_cand_info> env;
                double max_mul = -1.0;
                for (auto & c : cands) {
                    if (c.best_tps_mul > max_mul + 0.008) {
                        max_mul = c.best_tps_mul;
                        env.push_back(std::move(c));
                    }
                }
                if (env.size() > 3) {
                    // Keep smallest, middle, and highest-acceptance Pareto MTP options
                    std::vector<mtp_cand_info> slim;
                    slim.push_back(std::move(env.front()));
                    slim.push_back(std::move(env[env.size() / 2]));
                    slim.push_back(std::move(env.back()));
                    env = std::move(slim);
                }
                if (!env.empty()) {
                    cands = std::move(env);
                }
            }
            for (const auto & ci : cands) {
                for (const uint32_t d : ci.depths) {
                    mtp_plan p;
                    p.use_mtp    = true;
                    p.mtp_type   = ci.entry->mtp_type;
                    p.mtp_depth  = d;
                    p.has_stats  = !ci.wstats.cum_by_depth.empty() || !ci.wstats.accept_by_depth.empty();
                    p.stats      = ci.wstats;
                    p.mtp_accept = ci.entry->mtp_accept;
                    p.mtp_decay  = ci.entry->mtp_decay;
                    mtp_plans.push_back(std::move(p));
                }
            }
        } else {
            const uint32_t d_cap = std::min<uint32_t>(max_d, 4u);
            const uint32_t d_sel = opts.pin_mtp_depth > 0 ? std::min<uint32_t>(opts.pin_mtp_depth, d_cap) : std::min<uint32_t>(2u, d_cap);
            mtp_plan p;
            p.use_mtp   = true;
            p.mtp_type  = opts.pin_mtp_type.empty() ? GGML_TYPE_COUNT : quant_advisor_parse_type(opts.pin_mtp_type);
            p.mtp_depth = d_sel;
            mtp_plans.push_back(std::move(p));
        }
    }

    // Precompute shared (kld_scale, ref_gen_us_per_tok, ref_pp_us_per_tok) ONCE across all outer jobs
    int64_t ple_elems = 0;
    for (const auto & t : inv.tensors) {
        if (t.layer < (int32_t) inv.n_layer && t.name.find("per_layer_token_embd") != std::string::npos) {
            ple_elems += t.n_elements();
        }
    }
    const int64_t active_trunk_ne = std::max<int64_t>(1, inv.trunk_elements() - ple_elems);
    int64_t vram_usable = 0;
    for (const auto & d : hw.devices) {
        if (!d.is_cpu) {
            vram_usable += std::max<int64_t>(0, d.free_memory - d.margin - 512ll * MB);
        }
    }
    const double est_bpw_vram = has_gpu_hw
        ? std::clamp(8.0 * (double) vram_usable / (double) active_trunk_ne, 2.0, 8.5)
        : est_bpw;

    double shared_kld_scale = opts.kld_scale_override;
    double shared_ref_gen   = 0.0;
    double shared_ref_pp    = 0.0;
    if (opts.mode == QUANT_ADVISOR_MODE_ELASTIC) {
        if (shared_kld_scale <= 0.0) {
            std::set<ggml_type> ladder_set(opts.ladder.begin(), opts.ladder.end());
            auto est_k_at = [&](double target_bpw, bool skip_ple) -> double {
                double est_k = anchor ? anchor->base_metrics.weighted(opts.corpus_weights).mean_kld : 0.025;
                if (!anchor) {
                    return est_k;
                }
                for (const auto & g : inv.groups) {
                    if (g.pinned || g.layer_begin >= (int32_t) inv.n_layer) { continue; }
                    if (skip_ple && g.id.find("per_layer_token_embd") != std::string::npos) { continue; }
                    // Gather probed entries in ladder, sort ascending by bpw, and skip strictly dominated spikes
                    std::vector<std::pair<double, double>> pts;
                    for (const auto & pe : anchor->entries) {
                        if (pe.group_id != g.id || !pe.kld_probed) { continue; }
                        if (!ladder_set.empty() && ladder_set.find(pe.type) == ladder_set.end()) { continue; }
                        pts.emplace_back(type_bpw(pe.type), std::max(0.0, pe.delta.weighted(opts.corpus_weights).mean_kld));
                    }
                    std::sort(pts.begin(), pts.end(), [](const auto & a, const auto & b) {
                        if (a.first != b.first) { return a.first < b.first; }
                        return a.second > b.second;
                    });
                    double best_smaller = std::numeric_limits<double>::infinity();
                    double best_bd = 1e9;
                    double best_dk = 0.0;
                    bool found = false;
                    for (const auto & [bpw_i, dk_i] : pts) {
                        if (std::isfinite(best_smaller) && dk_i > std::max(best_smaller * 1.10, best_smaller + 2e-3)) {
                            continue;
                        }
                        best_smaller = std::min(best_smaller, dk_i);
                        const double bd = std::abs(bpw_i - target_bpw);
                        if (bd < best_bd) {
                            best_bd = bd;
                            best_dk = dk_i;
                            found = true;
                        }
                    }
                    if (found) {
                        est_k += best_dk;
                    }
                }
                return est_k;
            };
            const double est_k_total = est_k_at(est_bpw, /*skip_ple=*/false);
            const double est_k_vram  = has_gpu_hw ? est_k_at(est_bpw_vram, /*skip_ple=*/true) : 0.0;
            // On large-RAM hybrid machines where lossless fits in host RAM, est_k_total collapses to ~0 while
            // speeding up via VRAM offloading crosses substantial KLD steps. Anchor the KLD scale using the
            // VRAM-fit operating point (capped at 0.25 so extreme sub-2bpw models don't over-compress).
            shared_kld_scale = std::max({ 0.025, est_k_total, std::min(0.25, 0.75 * est_k_vram) });
        }
        if (opts.target_gen_tps > 0.0) {
            shared_ref_gen = 1e6 / opts.target_gen_tps;
        } else {
            double ref_bw = 400e9;
            for (const auto & d : hw.devices) {
                if (!d.is_cpu) {
                    const auto it = hw.measurements.devices.find(d.fingerprint_key);
                    if (it != hw.measurements.devices.end()) {
                        const auto mit = it->second.matmul.find("q4_K");
                        if (mit != it->second.matmul.end() && mit->second.bytes_per_s > 1e9) {
                            ref_bw = mit->second.bytes_per_s;
                            break;
                        }
                    }
                }
            }
            const double active_frac = (inv.n_expert > 0 && inv.n_expert_used > 0)
                ? std::min(1.0, (double) inv.n_expert_used / (double) inv.n_expert + 0.04) : 1.0;
            const double active_bytes = (double) active_trunk_ne * active_frac * (4.5 / 8.0);
            shared_ref_gen = std::max(500.0, (active_bytes / ref_bw) * 1e6 + 2000.0);
        }
        if (opts.target_pp_tps > 0.0) {
            shared_ref_pp = 1e6 / opts.target_pp_tps;
        } else {
            shared_ref_pp = std::max(50.0, shared_ref_gen / 16.0);
        }
    }

    // Filter KV candidates: never silently select unmeasured quantized KV (which would assume 0 KLD loss!)
    // and never quantize MLA compressed-latent KV by default unless explicitly pinned as the sole kv_opts entry.
    std::vector<std::pair<ggml_type, ggml_type>> active_kv_opts;
    if (opts.kv_opts.size() == 1) {
        active_kv_opts = opts.kv_opts;
    } else {
        for (const auto & [tk, tv] : opts.kv_opts) {
            const bool is_unquant = (tk == GGML_TYPE_F16 || tk == GGML_TYPE_BF16) &&
                                    (tv == GGML_TYPE_F16 || tv == GGML_TYPE_BF16);
            if (is_unquant) {
                active_kv_opts.emplace_back(tk, tv);
                continue;
            }
            if (inv.is_mla) {
                continue;
            }
            bool measured = false;
            for (const auto & ke : sens.kv_entries) {
                if (ke.type_k == tk && ke.type_v == tv) {
                    measured = true;
                    break;
                }
            }
            if (measured) {
                active_kv_opts.emplace_back(tk, tv);
            }
        }
        if (active_kv_opts.empty()) {
            active_kv_opts.emplace_back(GGML_TYPE_F16, GGML_TYPE_F16);
        }
    }

    struct solve_job {
        ggml_type tk = GGML_TYPE_F16;
        ggml_type tv = GGML_TYPE_F16;
        uint32_t  ub = 512;
        size_t    mp_idx = 0;
    };

    auto score_result = [&](const quant_advisor_solve_result & r) -> double {
        if (!r.ok) {
            return std::numeric_limits<double>::infinity();
        }
        const double q_score = r.recipe.predicted_metrics.mean_kld
            + opts.p95_kld_penalty * r.slack_p95
            + opts.top1_drop_penalty * r.slack_top1;
        if (opts.mode == QUANT_ADVISOR_MODE_ELASTIC) {
            return r.pred_obj;
        }
        if (opts.mode == QUANT_ADVISOR_MODE_MIN_TIME_FOR_KLD) {
            return r.recipe.predicted_request_us * 1e-6 + 1e-3 * q_score;
        }
        if (opts.mode == QUANT_ADVISOR_MODE_WEIGHTED) {
            return q_score + opts.time_weight * (r.recipe.predicted_request_us * 1e-6);
        }
        return q_score + 1e-9 * (r.recipe.predicted_request_us * 1e-6);
    };

    auto run_job_wave = [&](const std::vector<solve_job> & wave) -> std::vector<quant_advisor_solve_result> {
        std::vector<quant_advisor_solve_result> out(wave.size());
        const size_t n_workers = (wave.size() > 1)
            ? std::min<size_t>(wave.size(), std::min<size_t>(12, (size_t) detect_solver_cpus()))
            : 1;
        if (n_workers <= 1) {
            for (size_t ji = 0; ji < wave.size(); ++ji) {
                const auto & j  = wave[ji];
                const auto & mp = mtp_plans[j.mp_idx];
                out[ji] = solve_single_key(
                    inv, sens, hw, opts, j.tk, j.tv, j.ub,
                    mp.use_mtp, mp.mtp_type, mp.mtp_depth,
                    mp.has_stats ? &mp.stats : nullptr,
                    mp.mtp_accept, mp.mtp_decay, anchor, /*highs_threads=*/0,
                    shared_kld_scale, shared_ref_gen, shared_ref_pp);
            }
        } else {
            // Run independent (kv, ubatch, mtp_plan) MILP candidates in parallel across dedicated workers.
            // Each fresh worker thread owns an isolated thread-local HiGHS executor pinned to threads=1
            // so there is zero thread oversubscription or scheduler contention, and reduction stays 100% deterministic.
            std::atomic<size_t> next_idx{ 0 };
            std::vector<std::thread> workers;
            workers.reserve(n_workers);
            for (size_t w = 0; w < n_workers; ++w) {
                workers.emplace_back([&]() {
                    while (true) {
                        const size_t ji = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (ji >= wave.size()) {
                            break;
                        }
                        const auto & j  = wave[ji];
                        const auto & mp = mtp_plans[j.mp_idx];
                        out[ji] = solve_single_key(
                            inv, sens, hw, opts, j.tk, j.tv, j.ub,
                            mp.use_mtp, mp.mtp_type, mp.mtp_depth,
                            mp.has_stats ? &mp.stats : nullptr,
                            mp.mtp_accept, mp.mtp_decay, anchor, /*highs_threads=*/1,
                            shared_kld_scale, shared_ref_gen, shared_ref_pp);
                    }
                });
            }
            for (auto & th : workers) {
                th.join();
            }
        }
        return out;
    };

    const auto t_wall0 = std::chrono::steady_clock::now();
    std::vector<quant_advisor_solve_result> results;
    size_t total_jobs_run = 0;

    // 2-stage outer search when both ubatch_opts and (kv x mtp) have multiple options:
    // Stage 1 evaluates all (kv, mtp_plan) candidates at an anchor ubatch (2048 if present, else median).
    // Stage 2 evaluates all remaining ubatch values (including 512..4096) on the top 2 winning plans.
    // This cuts 28-job 4-wave sweeps down to ~8-10 jobs in 2 parallel waves with full ubatch coverage.
    const bool use_two_stage = (opts.ubatch_opts.size() > 1 && (active_kv_opts.size() * mtp_plans.size()) > 2);
    if (use_two_stage) {
        uint32_t anchor_ub = opts.ubatch_opts[opts.ubatch_opts.size() / 2];
        for (const uint32_t ub : opts.ubatch_opts) {
            if (ub == 2048u) { anchor_ub = ub; break; }
        }
        std::vector<solve_job> wave1;
        for (const auto & [tk, tv] : active_kv_opts) {
            for (size_t mi = 0; mi < mtp_plans.size(); ++mi) {
                wave1.push_back({ tk, tv, anchor_ub, mi });
            }
        }
        auto res1 = run_job_wave(wave1);
        total_jobs_run += wave1.size();

        // Rank Stage 1 plans by objective and carry the top 2 into Stage 2 ubatch sweep
        std::vector<std::pair<double, size_t>> ranked;
        for (size_t i = 0; i < res1.size(); ++i) {
            if (res1[i].ok) {
                ranked.emplace_back(score_result(res1[i]), i);
            }
        }
        std::stable_sort(ranked.begin(), ranked.end(), [](const auto & a, const auto & b) {
            return a.first < b.first;
        });

        std::vector<size_t> carry;
        for (size_t k = 0; k < ranked.size() && carry.size() < 2; ++k) {
            carry.push_back(ranked[k].second);
        }
        // If Stage 1 failed at anchor_ub (e.g. tight VRAM needed smaller ubatch=512), fall back to all plans
        if (carry.empty()) {
            for (size_t i = 0; i < wave1.size(); ++i) {
                carry.push_back(i);
            }
        }

        std::vector<solve_job> wave2;
        for (const size_t idx : carry) {
            const auto & j0 = wave1[idx];
            for (const uint32_t ub : opts.ubatch_opts) {
                if (ub == anchor_ub) { continue; }
                wave2.push_back({ j0.tk, j0.tv, ub, j0.mp_idx });
            }
        }
        auto res2 = wave2.empty() ? std::vector<quant_advisor_solve_result>{} : run_job_wave(wave2);
        total_jobs_run += wave2.size();

        results.reserve(res1.size() + res2.size());
        for (auto & r : res1) { results.push_back(std::move(r)); }
        for (auto & r : res2) { results.push_back(std::move(r)); }
    } else {
        std::vector<solve_job> jobs;
        jobs.reserve(active_kv_opts.size() * opts.ubatch_opts.size() * mtp_plans.size());
        for (const auto & [tk, tv] : active_kv_opts) {
            for (const uint32_t ub : opts.ubatch_opts) {
                for (size_t mi = 0; mi < mtp_plans.size(); ++mi) {
                    jobs.push_back({ tk, tv, ub, mi });
                }
            }
        }
        total_jobs_run = jobs.size();
        results = run_job_wave(jobs);
    }

    // Deterministic reduction in canonical job order
    for (size_t ji = 0; ji < results.size(); ++ji) {
        auto & r = results[ji];
        if (!r.ok) {
            if (best.error.empty()) {
                best.error = r.error;
            }
            continue;
        }
        const double obj = score_result(r);
        if (obj < best_obj) {
            best_obj = obj;
            best     = std::move(r);
        }
    }
    if (best.ok && total_jobs_run > 1) {
        best.solve_time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
    }
    return best;
}

bool quant_advisor_apply_solve_preset(const std::string & preset, quant_advisor_solve_options & opts) {
    opts.mode = QUANT_ADVISOR_MODE_ELASTIC;
    if (preset == "absolute-max-quality" || preset == "max-quality" || preset == "max_quality") {
        opts.e_gen = 0.05; opts.e_pp = 0.01;
        return true;
    }
    if (preset == "quality") {
        opts.e_gen = 0.20; opts.e_pp = 0.05;
        return true;
    }
    if (preset == "balanced") {
        opts.e_gen = 0.50; opts.e_pp = 0.12;
        return true;
    }
    if (preset == "fast") {
        opts.e_gen = 1.20; opts.e_pp = 0.25;
        return true;
    }
    if (preset == "max-speed" || preset == "max_speed") {
        opts.e_gen = 3.00; opts.e_pp = 0.50;
        return true;
    }
    return false;
}

bool quant_advisor_load_solve_config(const std::string & path, quant_advisor_solve_options & opts, std::string & err) {
    std::ifstream f(path);
    if (!f.good()) {
        err = "cannot open solve config: " + path;
        return false;
    }
    try {
        const nlohmann::json j = nlohmann::json::parse(f);
        if (j.contains("preset") && !j["preset"].get<std::string>().empty()) {
            quant_advisor_apply_solve_preset(j["preset"].get<std::string>(), opts);
        }
        bool explicit_mode = false;
        if (j.contains("mode") && !j["mode"].get<std::string>().empty()) {
            const std::string m = j["mode"].get<std::string>();
            if (m == "elastic") {
                opts.mode = QUANT_ADVISOR_MODE_ELASTIC;
                explicit_mode = true;
            } else if (m == "min_kld" || m == "min_kld_for_speed" || m == "min-kld-for-speed") {
                opts.mode = QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED;
                explicit_mode = true;
            } else if (m == "min_time" || m == "min_time_for_kld" || m == "min-time-for-kld") {
                opts.mode = QUANT_ADVISOR_MODE_MIN_TIME_FOR_KLD;
                explicit_mode = true;
            } else if (m == "weighted") {
                opts.mode = QUANT_ADVISOR_MODE_WEIGHTED;
                explicit_mode = true;
            }
        }
        if (j.contains("workload"))              { opts.workload = j["workload"].get<std::string>(); }
        if (j.contains("n_ctx"))                 { opts.n_ctx = j["n_ctx"].get<uint32_t>(); }
        if (j.contains("n_slots"))               { opts.n_slots = j["n_slots"].get<uint32_t>(); }
        if (j.contains("concurrency"))           { opts.concurrency = j["concurrency"].get<uint32_t>(); }
        if (j.contains("slot_duty_cycle"))       { opts.slot_duty_cycle = j["slot_duty_cycle"].get<double>(); }
        if (j.contains("ubatch_opts"))           { opts.ubatch_opts = j["ubatch_opts"].get<std::vector<uint32_t>>(); }
        if (j.contains("allow_mtp"))             { opts.allow_mtp = j["allow_mtp"].get<bool>(); }
        if (j.contains("max_mtp_depth"))         { opts.max_mtp_depth = j["max_mtp_depth"].get<uint32_t>(); }
        if (j.contains("pin_mtp_depth"))         { opts.pin_mtp_depth = j["pin_mtp_depth"].get<uint32_t>(); }
        if (j.contains("pin_mtp_type"))          { opts.pin_mtp_type = j["pin_mtp_type"].get<std::string>(); }
        if (j.contains("ladder")) {
            opts.ladder.clear();
            for (const auto & s : j["ladder"].get<std::vector<std::string>>()) {
                const ggml_type t = quant_advisor_parse_type(s);
                if (t != GGML_TYPE_COUNT) { opts.ladder.push_back(t); }
            }
        }
        if (j.contains("kv_opts")) {
            opts.kv_opts.clear();
            for (const auto & kv : j["kv_opts"]) {
                ggml_type tk = GGML_TYPE_COUNT, tv = GGML_TYPE_COUNT;
                if (kv.is_string()) {
                    const std::string s = kv.get<std::string>();
                    const size_t colon = s.find(':');
                    if (colon == std::string::npos) {
                        tk = tv = quant_advisor_parse_type(s);
                    } else {
                        tk = quant_advisor_parse_type(s.substr(0, colon));
                        tv = quant_advisor_parse_type(s.substr(colon + 1));
                    }
                } else if (kv.is_array() && kv.size() >= 2) {
                    tk = quant_advisor_parse_type(kv.at(0).get<std::string>());
                    tv = quant_advisor_parse_type(kv.at(1).get<std::string>());
                }
                if (tk != GGML_TYPE_COUNT && tv != GGML_TYPE_COUNT) { opts.kv_opts.emplace_back(tk, tv); }
            }
        }
        if (j.contains("e_gen"))                 { if (!explicit_mode) { opts.mode = QUANT_ADVISOR_MODE_ELASTIC; } opts.e_gen = j["e_gen"].get<double>(); }
        if (j.contains("e_pp"))                  { opts.e_pp = j["e_pp"].get<double>(); }
        if (j.contains("target_gen_tps"))        { opts.target_gen_tps = j["target_gen_tps"].get<double>(); }
        if (j.contains("target_pp_tps"))         { opts.target_pp_tps = j["target_pp_tps"].get<double>(); }
        if (j.contains("hard_speed_floor"))      { opts.hard_speed_floor = j["hard_speed_floor"].get<bool>(); }
        if (j.contains("soft_speed_knee"))       { opts.soft_speed_knee = j["soft_speed_knee"].get<double>(); }
        if (j.contains("beta_slow_1"))           { opts.beta_slow_1 = j["beta_slow_1"].get<double>(); }
        if (j.contains("beta_slow_2"))           { opts.beta_slow_2 = j["beta_slow_2"].get<double>(); }
        if (j.contains("vram_headroom_frac"))    { opts.vram_headroom_frac = j["vram_headroom_frac"].get<double>(); }
        if (j.contains("vram_headroom_penalty")) { opts.vram_headroom_penalty = j["vram_headroom_penalty"].get<double>(); }
        if (j.contains("free_gpu_bonus"))        { opts.free_gpu_bonus = j["free_gpu_bonus"].get<double>(); }
        if (j.contains("max_band_kld_thresh"))   { opts.max_band_kld_thresh = j["max_band_kld_thresh"].get<double>(); }
        if (j.contains("max_band_kld_penalty"))  { opts.max_band_kld_penalty = j["max_band_kld_penalty"].get<double>(); }
        if (j.contains("kld_scale_override"))    { opts.kld_scale_override = j["kld_scale_override"].get<double>(); }
        if (j.contains("p95_kld_threshold"))     { opts.p95_kld_threshold = j["p95_kld_threshold"].get<double>(); }
        if (j.contains("p95_kld_penalty"))       { opts.p95_kld_penalty = j["p95_kld_penalty"].get<double>(); }
        if (j.contains("top1_drop_threshold"))   { opts.top1_drop_threshold = j["top1_drop_threshold"].get<double>(); }
        if (j.contains("top1_drop_penalty"))     { opts.top1_drop_penalty = j["top1_drop_penalty"].get<double>(); }
        if (j.contains("corpus_weights"))        { opts.corpus_weights = j["corpus_weights"].get<std::map<std::string, double>>(); }
        if (j.contains("role_min_quant"))        { opts.role_min_quant = j["role_min_quant"].get<std::map<std::string, std::string>>(); }
        if (j.contains("mainline_compat"))       { opts.mainline_compat = j["mainline_compat"].get<bool>(); }
        if (j.contains("allow_old"))             { opts.allow_old = j["allow_old"].get<bool>(); }
        if (j.contains("allow_per_dev_op_offload")) { opts.allow_per_dev_op_offload = j["allow_per_dev_op_offload"].get<bool>(); }
        if (j.contains("allow_load_mode"))       { opts.allow_load_mode = j["allow_load_mode"].get<bool>(); }
        if (j.contains("allowed_gpus"))          { opts.allowed_gpus = j["allowed_gpus"].get<std::vector<std::string>>(); }
        if (j.contains("gpu_only"))              { opts.gpu_only = j["gpu_only"].get<bool>(); }
        if (j.contains("ple_mmap"))              { opts.ple_mmap = j["ple_mmap"].get<bool>(); }
        if (j.contains("reserve_ram_gib"))       { opts.reserve_ram_gib = j["reserve_ram_gib"].get<double>(); }
        if (j.contains("reserve_vram_gib"))      { opts.reserve_vram_gib = j["reserve_vram_gib"].get<double>(); }
        if (j.contains("per_gpu_reserve_gib"))   { opts.per_gpu_reserve_gib = j["per_gpu_reserve_gib"].get<std::map<std::string, double>>(); }
        if (j.contains("time_limit_s"))          { opts.time_limit_s = j["time_limit_s"].get<double>(); }
        if (j.contains("mip_rel_gap"))           { opts.mip_rel_gap = j["mip_rel_gap"].get<double>(); }
        if (j.contains("min_gen_tps"))           { opts.min_gen_tps = j["min_gen_tps"].get<double>(); }
        if (j.contains("max_kld"))               { opts.max_kld = j["max_kld"].get<double>(); }
        if (opts.mode == QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED && opts.min_gen_tps <= 0.0 && opts.target_gen_tps > 0.0) {
            opts.min_gen_tps = opts.target_gen_tps;
        }
        if (j.contains("output_gguf_hint"))      { opts.output_gguf_hint = j["output_gguf_hint"].get<std::string>(); }
        return true;
    } catch (const std::exception & e) {
        err = std::string("failed to parse solve config ") + path + ": " + e.what();
        return false;
    }
}

std::vector<quant_advisor_solve_result> quant_advisor_solve_pareto(const quant_advisor_inventory & inv,
                                                                   const quant_advisor_sensitivity & sens,
                                                                   const quant_advisor_hardware & hw,
                                                                   const quant_advisor_solve_options & opts,
                                                                   int n_points) {
    std::vector<quant_advisor_solve_result> out;
    const int n = std::max(2, n_points);

    if (opts.mode == QUANT_ADVISOR_MODE_ELASTIC) {
        const double log_lo = std::log(0.03);
        const double log_hi = std::log(3.00);
        const double pp_ratio = opts.e_gen > 1e-6 ? std::clamp(opts.e_pp / opts.e_gen, 0.0, 1.0) : 0.25;
        std::set<std::string> seen;
        auto push_unique = [&](quant_advisor_solve_result && ri) {
            if (ri.ok && seen.insert(ri.recipe.hash() + "|" + std::to_string((int) std::llround(ri.recipe.predicted_gen_tps))).second) {
                out.push_back(std::move(ri));
            }
        };
        for (int i = 0; i < n; ++i) {
            const double frac = (n == 1) ? 0.0 : (double) i / (double) (n - 1);
            quant_advisor_solve_options oi = opts;
            oi.e_gen = std::exp(log_lo + frac * (log_hi - log_lo));
            oi.e_pp  = oi.e_gen * pp_ratio;
            oi.target_gen_tps = 0.0;
            oi.target_pp_tps  = 0.0;
            push_unique(quant_advisor_solve(inv, sens, hw, oi));
        }
        // Always anchor both ends of the achievable speed-quality frontier and fill any collapsed/wide gaps
        // using epsilon-constraint (min_kld_for_speed) solves so non-convex cliffs are never missed.
        quant_advisor_solve_options o_qual = opts;
        o_qual.mode = QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED;
        o_qual.min_gen_tps = 0.0;
        o_qual.max_request_s = 0.0;
        auto r_qual = quant_advisor_solve(inv, sens, hw, o_qual);
        const double tps_lo = r_qual.ok ? r_qual.recipe.predicted_gen_tps : 0.0;
        push_unique(std::move(r_qual));

        quant_advisor_solve_options o_fast = opts;
        o_fast.mode = QUANT_ADVISOR_MODE_MIN_TIME_FOR_KLD;
        o_fast.max_kld = 1e6;
        auto r_fast = quant_advisor_solve(inv, sens, hw, o_fast);
        const double tps_hi = r_fast.ok ? r_fast.recipe.predicted_gen_tps : 0.0;
        push_unique(std::move(r_fast));

        if (tps_lo > 0.0 && tps_hi > tps_lo * 1.12 && (int) out.size() < std::min(n, 5)) {
            const int fill_n = std::max(2, std::min(n - 2, 4));
            for (int i = 1; i <= fill_n; ++i) {
                const double frac = (double) i / (double) (fill_n + 1);
                quant_advisor_solve_options oi = opts;
                oi.mode = QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED;
                oi.min_gen_tps = tps_lo + frac * (tps_hi - tps_lo);
                oi.target_gen_tps = 0.0;
                push_unique(quant_advisor_solve(inv, sens, hw, oi));
            }
        }
        std::sort(out.begin(), out.end(), [](const auto & a, const auto & b) {
            return a.recipe.predicted_gen_tps < b.recipe.predicted_gen_tps;
        });
        return out;
    }

    quant_advisor_solve_options o_qual = opts;
    o_qual.mode          = QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED;
    o_qual.min_gen_tps   = 0.0;
    o_qual.max_request_s = 0.0;
    auto r_qual = quant_advisor_solve(inv, sens, hw, o_qual);
    if (!r_qual.ok) {
        return out;
    }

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
