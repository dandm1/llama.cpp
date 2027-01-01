#include "schema.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

using json = nlohmann::ordered_json;

namespace {

std::string to_upper(std::string s) {
    for (char & c : s) {
        c = (char) std::toupper((unsigned char) c);
    }
    return s;
}

uint64_t fnv1a64(const std::string & s) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 0x100000001b3ull;
    }
    return h;
}

std::string hex64(uint64_t v) {
    char buf[20];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) v);
    return buf;
}

json corpus_metrics_to_json(const quant_advisor_corpus_metrics & m) {
    return {
        { "mean_kld",  m.mean_kld  },
        { "p95_kld",   m.p95_kld   },
        { "max_kld",   m.max_kld   },
        { "top1_drop", m.top1_drop },
        { "top5_drop", m.top5_drop },
        { "kld_se",    m.kld_se    },
        { "ref_ppl",   m.ref_ppl   },
        { "cand_ppl",  m.cand_ppl  },
        { "delta_ppl", m.delta_ppl },
        { "n_tokens",  m.n_tokens  },
    };
}

quant_advisor_corpus_metrics corpus_metrics_from_json(const json & j) {
    quant_advisor_corpus_metrics m;
    m.mean_kld  = j.value("mean_kld",  0.0);
    m.p95_kld   = j.value("p95_kld",   0.0);
    m.max_kld   = j.value("max_kld",   0.0);
    m.top1_drop = j.value("top1_drop", 0.0);
    m.top5_drop = j.value("top5_drop", 0.0);
    m.kld_se    = j.value("kld_se",    0.0);
    m.ref_ppl   = j.value("ref_ppl",   0.0);
    m.cand_ppl  = j.value("cand_ppl",  0.0);
    m.delta_ppl = j.value("delta_ppl", 0.0);
    m.n_tokens  = j.value("n_tokens",  (uint32_t) 0);
    return m;
}

json metrics_to_json(const quant_advisor_metrics & m) {
    json j;
    j["overall"] = corpus_metrics_to_json(m.overall);
    json bc = json::object();
    for (const auto & [k, v] : m.by_corpus) {
        bc[k] = corpus_metrics_to_json(v);
    }
    j["by_corpus"] = bc;
    return j;
}

quant_advisor_metrics metrics_from_json(const json & j) {
    quant_advisor_metrics m;
    if (j.contains("overall")) {
        m.overall = corpus_metrics_from_json(j.at("overall"));
    }
    if (j.contains("by_corpus")) {
        for (const auto & [k, v] : j.at("by_corpus").items()) {
            m.by_corpus[k] = corpus_metrics_from_json(v);
        }
    }
    return m;
}

fit_advisor_tensor_kind kind_from_name(const std::string & s) {
    if (s == "attn")        { return FIT_ADVISOR_TENSOR_ATTN; }
    if (s == "ffn")         { return FIT_ADVISOR_TENSOR_FFN; }
    if (s == "ffn_exps")    { return FIT_ADVISOR_TENSOR_FFN_EXPS; }
    if (s == "layer_other") { return FIT_ADVISOR_TENSOR_LAYER_OTHER; }
    if (s == "token_embd")  { return FIT_ADVISOR_TENSOR_TOKEN_EMBD; }
    if (s == "output")      { return FIT_ADVISOR_TENSOR_OUTPUT; }
    return FIT_ADVISOR_TENSOR_GLOBAL;
}

std::string kind_to_key(fit_advisor_tensor_kind kind) {
    switch (kind) {
        case FIT_ADVISOR_TENSOR_ATTN:        return "attn";
        case FIT_ADVISOR_TENSOR_FFN:         return "ffn";
        case FIT_ADVISOR_TENSOR_FFN_EXPS:    return "ffn_exps";
        case FIT_ADVISOR_TENSOR_LAYER_OTHER: return "layer_other";
        case FIT_ADVISOR_TENSOR_TOKEN_EMBD:  return "token_embd";
        case FIT_ADVISOR_TENSOR_OUTPUT:      return "output";
        case FIT_ADVISOR_TENSOR_GLOBAL:      return "global";
    }
    return "global";
}

} // namespace

std::vector<ggml_type> quant_advisor_default_ladder() {
    return {
        GGML_TYPE_IQ1_S,
        GGML_TYPE_IQ1_M,
        GGML_TYPE_IQ2_XS,
        GGML_TYPE_IQ2_S,
        GGML_TYPE_IQ3_XXS,
        GGML_TYPE_IQ3_S,
        GGML_TYPE_Q2_K,
        GGML_TYPE_Q3_K,
        GGML_TYPE_IQ4_XS,
        GGML_TYPE_IQ4_NL,
        GGML_TYPE_Q4_K,
        GGML_TYPE_Q5_K,
        GGML_TYPE_Q6_K,
        GGML_TYPE_Q8_0,
    };
}

ggml_type quant_advisor_parse_type(const std::string & name) {
    const std::string u = to_upper(name);
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * tn = ggml_type_name((ggml_type) t);
        if (tn && to_upper(tn) == u) {
            return (ggml_type) t;
        }
    }
    return GGML_TYPE_COUNT;
}

std::vector<ggml_type> quant_advisor_parse_ladder(const std::string & csv) {
    if (csv.empty()) {
        return quant_advisor_default_ladder();
    }
    std::vector<ggml_type> out;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        // trim whitespace
        while (!tok.empty() && std::isspace((unsigned char) tok.front())) { tok.erase(tok.begin()); }
        while (!tok.empty() && std::isspace((unsigned char) tok.back()))  { tok.pop_back(); }
        if (tok.empty()) {
            continue;
        }
        const ggml_type t = quant_advisor_parse_type(tok);
        if (t == GGML_TYPE_COUNT) {
            throw std::runtime_error("unknown ggml_type in ladder: '" + tok + "'");
        }
        if (std::find(out.begin(), out.end(), t) == out.end()) {
            out.push_back(t);
        }
    }
    if (out.empty()) {
        throw std::runtime_error("empty quant ladder");
    }
    return out;
}

ggml_type quant_advisor_effective_type(const int64_t ne[4], bool quantizable, ggml_type fixed_type, ggml_type requested) {
    if (!quantizable) {
        return fixed_type;
    }
    const int64_t blck = ggml_blck_size(requested);
    if (blck > 0 && (ne[0] % blck) == 0) {
        return requested;
    }
    // block-256 K/IQ types fall back to block-32 equivalents when ne[0] is only divisible by 32
    if ((ne[0] % 32) == 0) {
        switch (requested) {
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ3_S:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q4_K:
                return GGML_TYPE_IQ4_NL;
            case GGML_TYPE_Q5_K:
                return GGML_TYPE_Q5_0;
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_Q8_0:
                return GGML_TYPE_Q8_0;
            default:
                return GGML_TYPE_Q8_0;
        }
    }
    return GGML_TYPE_F16;
}

size_t quant_advisor_tensor_nbytes(const int64_t ne[4], ggml_type type) {
    const int64_t nrows = ne[1] * ne[2] * ne[3];
    return ggml_row_size(type, ne[0]) * (size_t) nrows;
}

ggml_type quant_advisor_group_native_ceiling(const quant_advisor_inventory & inv,
                                             const quant_advisor_group_desc & g) {
    ggml_type common = GGML_TYPE_COUNT;
    for (const size_t ti : g.tensor_indices) {
        if (ti >= inv.tensors.size()) {
            continue;
        }
        const auto & td = inv.tensors[ti];
        if (!td.quantizable) {
            continue;
        }
        // Treat native sub-8-bit quantized source weights (e.g. MXFP4 routed experts in DeepSeek-V4.1)
        // as a hard lossless ceiling so neither probe nor solve wastes bits/time up-quantizing them.
        if (td.fixed_type != GGML_TYPE_MXFP4) {
            return GGML_TYPE_COUNT;
        }
        if (common == GGML_TYPE_COUNT) {
            common = td.fixed_type;
        } else if (common != td.fixed_type) {
            return GGML_TYPE_COUNT;
        }
    }
    return common;
}

std::string quant_advisor_classify_role(const std::string & name, fit_advisor_tensor_kind kind) {
    if (name.find("per_layer_token_embd") != std::string::npos) { return "per_layer_token_embd"; }
    if (kind == FIT_ADVISOR_TENSOR_TOKEN_EMBD) { return "token_embd"; }
    if (kind == FIT_ADVISOR_TENSOR_OUTPUT)     { return "output"; }
    if (kind == FIT_ADVISOR_TENSOR_GLOBAL)     { return "global"; }
    if (name.find("ffn_gate_inp") != std::string::npos || name.find("exp_probs_b") != std::string::npos) {
        return "router";
    }
    if (name.find("_norm") != std::string::npos || name.find(".bias") != std::string::npos ||
        name.find("ssm_a") != std::string::npos || name.find("ssm_dt") != std::string::npos ||
        name.find("ssm_conv1d") != std::string::npos || name.find("enorm") != std::string::npos ||
        name.find("hnorm") != std::string::npos || name.rfind("loop_gate_", 0) == 0 ||
        name.find(".loop_") != std::string::npos || name.find("indexer.k_proj") != std::string::npos ||
        name.find("indexer.q_proj") != std::string::npos) {
        return "norm";
    }
    if (name.find("ssm_out") != std::string::npos) {
        return "attn_o";
    }
    if (name.find("eh_proj") != std::string::npos) {
        return "ffn_gu";
    }
    if (kind == FIT_ADVISOR_TENSOR_ATTN) {
        if (name.find("attn_output") != std::string::npos || name.find("attn_o") != std::string::npos) {
            return "attn_o";
        }
        return "attn_qkv";
    }
    if (kind == FIT_ADVISOR_TENSOR_FFN_EXPS) {
        if (name.find("ffn_down") != std::string::npos) {
            return "ffn_exps_down";
        }
        return "ffn_exps_gu";
    }
    if (kind == FIT_ADVISOR_TENSOR_FFN) {
        if (name.find("ffn_down") != std::string::npos) {
            return "ffn_down";
        }
        return "ffn_gu";
    }
    return "layer_other";
}

quant_advisor_corpus_metrics quant_advisor_metrics::weighted(const std::map<std::string, double> & corpus_weights) const {
    if (corpus_weights.empty() || by_corpus.empty()) {
        return overall;
    }
    quant_advisor_corpus_metrics out;
    double wsum = 0.0;
    double w_ref_nll = 0.0, w_cand_nll = 0.0, w_ppl = 0.0;
    for (const auto & [name, cm] : by_corpus) {
        auto it = corpus_weights.find(name);
        const double w = it != corpus_weights.end() ? it->second : 0.0;
        if (w <= 0.0) {
            continue;
        }
        out.mean_kld  += w * cm.mean_kld;
        out.p95_kld   += w * cm.p95_kld;
        out.max_kld    = std::max(out.max_kld, cm.max_kld);
        out.top1_drop += w * cm.top1_drop;
        out.top5_drop += w * cm.top5_drop;
        out.kld_se    += w * cm.kld_se;
        out.delta_ppl += w * cm.delta_ppl;
        if (cm.ref_ppl > 0.0 && cm.cand_ppl > 0.0) {
            w_ref_nll  += w * std::log(cm.ref_ppl);
            w_cand_nll += w * std::log(cm.cand_ppl);
            w_ppl      += w;
        }
        out.n_tokens  += cm.n_tokens;
        wsum          += w;
    }
    if (wsum <= 0.0) {
        return overall;
    }
    out.mean_kld  /= wsum;
    out.p95_kld   /= wsum;
    out.top1_drop /= wsum;
    out.top5_drop /= wsum;
    out.kld_se    /= wsum;
    if (w_ppl > 0.0) {
        out.ref_ppl   = std::exp(w_ref_nll / w_ppl);
        out.cand_ppl  = std::exp(w_cand_nll / w_ppl);
        out.delta_ppl = out.cand_ppl - out.ref_ppl;
    } else {
        out.delta_ppl /= wsum;
    }
    return out;
}

double quant_advisor_mtp_corpus_stats::tokens_per_step(uint32_t depth) const {
    if (depth == 0) {
        return 1.0;
    }
    std::vector<double> cum = cum_by_depth;
    if (cum.empty() && !accept_by_depth.empty()) {
        double prod = 1.0;
        for (double a : accept_by_depth) {
            prod *= std::clamp(a, 0.0, 1.0);
            cum.push_back(prod);
        }
    }
    if (cum.empty()) {
        return 1.0;
    }
    double expected = 1.0;
    double last_p   = cum.back();
    double tail_r   = !accept_by_depth.empty()
        ? std::clamp(accept_by_depth.back(), 0.0, 1.0)
        : (cum.size() >= 2 && cum[cum.size() - 2] > 1e-9 ? std::clamp(cum.back() / cum[cum.size() - 2], 0.0, 1.0) : last_p);
    for (uint32_t d = 0; d < depth; ++d) {
        double pk = 0.0;
        if (d < cum.size()) {
            pk = std::clamp(cum[d], 0.0, 1.0);
        } else {
            last_p *= tail_r;
            pk = std::clamp(last_p, 0.0, 1.0);
        }
        expected += pk;
    }
    return expected;
}

quant_advisor_mtp_corpus_stats quant_advisor_mtp_entry::weighted(const std::map<std::string, double> & corpus_weights) const {
    auto synthesize_fallback = [&]() {
        quant_advisor_mtp_corpus_stats fb;
        double a = std::clamp(mtp_accept, 0.0, 1.0);
        const double dec = std::clamp(mtp_decay, 0.0, 1.0);
        double prod = 1.0;
        for (int d = 0; d < 5; ++d) {
            const double ad = (d == 0) ? a : std::clamp(a * std::pow(dec, (double) d), 0.0, 1.0);
            prod *= ad;
            fb.accept_by_depth.push_back(ad);
            fb.cum_by_depth.push_back(prod);
        }
        return fb;
    };

    if (corpus_weights.empty() || by_corpus.empty()) {
        if (!overall.accept_by_depth.empty() || !overall.cum_by_depth.empty()) {
            return overall;
        }
        return synthesize_fallback();
    }

    size_t max_d = 0;
    for (const auto & [name, cs] : by_corpus) {
        const auto it = corpus_weights.find(name);
        if (it != corpus_weights.end() && it->second > 0.0) {
            max_d = std::max(max_d, std::max(cs.cum_by_depth.size(), cs.accept_by_depth.size()));
        }
    }
    if (max_d == 0) {
        if (!overall.accept_by_depth.empty() || !overall.cum_by_depth.empty()) {
            return overall;
        }
        return synthesize_fallback();
    }

    quant_advisor_mtp_corpus_stats out;
    out.cum_by_depth.assign(max_d, 0.0);
    out.accept_by_depth.assign(max_d, 0.0);
    std::vector<double> wsum(max_d, 0.0);

    for (const auto & [name, cs] : by_corpus) {
        const auto it = corpus_weights.find(name);
        const double w = it != corpus_weights.end() ? it->second : 0.0;
        if (w <= 0.0) {
            continue;
        }
        std::vector<double> cum = cs.cum_by_depth;
        if (cum.empty() && !cs.accept_by_depth.empty()) {
            double prod = 1.0;
            for (double a : cs.accept_by_depth) {
                prod *= std::clamp(a, 0.0, 1.0);
                cum.push_back(prod);
            }
        }
        out.n_positions += cs.n_positions;
        for (size_t d = 0; d < cum.size() && d < max_d; ++d) {
            out.cum_by_depth[d] += w * std::clamp(cum[d], 0.0, 1.0);
            wsum[d]             += w;
        }
    }

    double prev_cum = 1.0;
    for (size_t d = 0; d < max_d; ++d) {
        const double c = wsum[d] > 0.0 ? std::clamp(out.cum_by_depth[d] / wsum[d], 0.0, 1.0) : 0.0;
        out.cum_by_depth[d]    = std::min(c, prev_cum);
        out.accept_by_depth[d] = prev_cum > 1e-9 ? std::clamp(out.cum_by_depth[d] / prev_cum, 0.0, 1.0) : 0.0;
        prev_cum = out.cum_by_depth[d];
    }
    return out;
}

//
// quant_advisor_inventory
//

size_t quant_advisor_inventory::group_bytes(const quant_advisor_group_desc & g, ggml_type requested) const {
    size_t sum = 0;
    for (const size_t ti : g.tensor_indices) {
        if (ti >= tensors.size()) {
            continue;
        }
        const auto & t = tensors[ti];
        const ggml_type eff = quant_advisor_effective_type(t.ne, t.quantizable, t.fixed_type, requested);
        sum += quant_advisor_tensor_nbytes(t.ne, eff);
    }
    return sum;
}

int64_t quant_advisor_inventory::total_elements() const {
    int64_t sum = 0;
    for (const auto & t : tensors) {
        sum += t.n_elements();
    }
    return sum;
}

int64_t quant_advisor_inventory::trunk_elements() const {
    int64_t sum = 0;
    for (const auto & t : tensors) {
        if (t.layer < 0 || (uint32_t) t.layer < n_layer) {
            sum += t.n_elements();
        }
    }
    return sum;
}

const quant_advisor_mem_profile_entry * quant_advisor_inventory::find_mem_profile(ggml_type tk, ggml_type tv) const {
    for (const auto & mp : mem_profiles) {
        if (mp.type_k == tk && mp.type_v == tv) {
            return &mp;
        }
    }
    return nullptr;
}

void quant_advisor_inventory::build_default_groups(int layer_band_size) {
    groups.clear();

    // bucket tensors by (band_or_layer, coupled_role)
    // coupled roles keep intra-layer interacting projections together:
    //   - attn (q/k/v + o)
    //   - ffn_gu (gate + up), ffn_down
    //   - ffn_exps_gu (gate_exps + up_exps), ffn_exps_down
    //   - pinned: token_embd, output, router, norm, global, layer_other
    struct bucket_key {
        int32_t     layer_begin;
        int32_t     layer_end;
        std::string role;
        bool operator<(const bucket_key & o) const {
            if (layer_begin != o.layer_begin) { return layer_begin < o.layer_begin; }
            if (layer_end   != o.layer_end)   { return layer_end   < o.layer_end; }
            return role < o.role;
        }
    };

    const int band = layer_band_size > 0 ? layer_band_size : 1;
    std::map<bucket_key, std::vector<size_t>> buckets;

    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto & t = tensors[i];
        std::string coupled_role = t.role;
        if (coupled_role == "attn_qkv" || coupled_role == "attn_o") {
            coupled_role = "attn";
        }
        int32_t lb = -1;
        int32_t le = -1;
        if (t.layer >= 0) {
            if ((uint32_t) t.layer >= n_layer) {
                // keep MTP/NextN draft layers separate from trunk bands
                lb = t.layer;
                le = t.layer + 1;
            } else if (t.layer == 0 || t.layer == (int32_t) n_layer - 1) {
                // always keep first and last trunk layers unbanded (typically highest sensitivity)
                lb = t.layer;
                le = t.layer + 1;
            } else {
                const int32_t inner = t.layer - 1;
                lb = 1 + (inner / band) * band;
                le = std::min<int32_t>((int32_t) n_layer - 1, lb + band);
            }
        }
        buckets[{ lb, le, coupled_role }].push_back(i);
    }

    for (const auto & [bk, idxs] : buckets) {
        quant_advisor_group_desc g;
        g.layer_begin    = bk.layer_begin;
        g.layer_end      = bk.layer_end;
        g.role           = bk.role;
        g.tensor_indices = idxs;
        g.kind           = tensors[idxs.front()].kind;

        bool any_quantizable = false;
        for (const size_t ti : idxs) {
            any_quantizable = any_quantizable || tensors[ti].quantizable;
        }

        if (bk.layer_begin < 0) {
            g.id    = "G_" + bk.role;
            g.label = "global " + bk.role;
        } else if (bk.layer_end == bk.layer_begin + 1) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "L%02d_%s", bk.layer_begin, bk.role.c_str());
            g.id    = buf;
            g.label = "layer " + std::to_string(bk.layer_begin) + " " + bk.role;
        } else {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "L%02d_%02d_%s", bk.layer_begin, bk.layer_end - 1, bk.role.c_str());
            g.id    = buf;
            g.label = "layers " + std::to_string(bk.layer_begin) + "-" + std::to_string(bk.layer_end - 1) + " " + bk.role;
        }

        // Pin tiny/structural tensors by default so optimizer focuses on bulk parameters
        if (!any_quantizable || bk.role == "router" || bk.role == "norm" || bk.role == "global" || bk.role == "layer_other") {
            g.pinned      = true;
            g.pinned_type = any_quantizable ? GGML_TYPE_Q8_0 : tensors[idxs.front()].fixed_type;
        } else if (bk.role == "token_embd" || bk.role == "per_layer_token_embd" || bk.role == "output") {
            g.pinned      = false; // allow high-precision choices (e.g. Q6_K/Q8_0) or pinning via CLI
            g.pinned_type = GGML_TYPE_Q6_K;
        }

        groups.push_back(std::move(g));
    }
}

bool quant_advisor_inventory::save(const std::string & path, std::string & err) const {
    json j;
    j["version"]       = version;
    j["model_name"]    = model_name;
    j["arch"]          = arch;
    j["n_layer"]       = n_layer;
    j["n_layer_nextn"] = n_layer_nextn;
    j["n_expert"]      = n_expert;
    j["n_expert_used"] = n_expert_used;
    j["n_ff_exp"]      = n_ff_exp;
    j["n_ctx_train"]   = n_ctx_train;
    j["n_embd"]        = n_embd;
    j["n_embd_out"]    = n_embd_out;
    j["n_head"]        = n_head;
    j["n_head_kv"]     = n_head_kv;
    j["head_size"]     = head_size;
    j["head_size_v"]   = head_size_v;
    j["is_mla"]        = is_mla;
    j["tied_head"]     = tied_head;
    j["layer_exec_count"] = layer_exec_count;
    j["n_batch_pp"]       = n_batch_pp;
    j["ops_per_layer_tg"] = ops_per_layer_tg;
    j["ops_per_layer_pp"] = ops_per_layer_pp;
    j["ops_global_tg"]    = ops_global_tg;
    j["ops_global_pp"]    = ops_global_pp;

    json jt = json::array();
    for (const auto & t : tensors) {
        jt.push_back({
            { "name",         t.name },
            { "ne",           { t.ne[0], t.ne[1], t.ne[2], t.ne[3] } },
            { "layer",        t.layer },
            { "kind",         kind_to_key(t.kind) },
            { "role",         t.role },
            { "quantizable",  t.quantizable },
            { "fixed_type",   ggml_type_name(t.fixed_type) },
            { "op_tg",        t.op_tg },
            { "node_idx_tg",  t.node_idx_tg },
            { "act_bytes_tg", t.act_bytes_tg },
            { "is_matmul_tg", t.is_matmul_tg },
            { "op_pp",        t.op_pp },
            { "node_idx_pp",  t.node_idx_pp },
            { "act_bytes_pp", t.act_bytes_pp },
            { "is_matmul_pp", t.is_matmul_pp },
        });
    }
    j["tensors"] = std::move(jt);

    json jg = json::array();
    for (const auto & g : groups) {
        jg.push_back({
            { "id",             g.id },
            { "label",          g.label },
            { "layer_begin",    g.layer_begin },
            { "layer_end",      g.layer_end },
            { "role",           g.role },
            { "kind",           kind_to_key(g.kind) },
            { "pinned",         g.pinned },
            { "pinned_type",    ggml_type_name(g.pinned_type) },
            { "tensor_indices", g.tensor_indices },
        });
    }
    j["groups"] = std::move(jg);

    if (!mem_profiles.empty()) {
        json jmp = json::array();
        for (const auto & mp : mem_profiles) {
            jmp.push_back({
                { "type_k",                  ggml_type_name(mp.type_k) },
                { "type_v",                  ggml_type_name(mp.type_v) },
                { "ubatch_ref",              mp.ubatch_ref },
                { "ctx_fixed_bytes",         mp.ctx_fixed_bytes },
                { "ctx_bytes_per_tok",       mp.ctx_bytes_per_tok },
                { "compute_fixed_bytes",     mp.compute_fixed_bytes },
                { "compute_bytes_per_tok",   mp.compute_bytes_per_tok },
                { "mtp_ctx_fixed_bytes",     mp.mtp_ctx_fixed_bytes },
                { "mtp_ctx_bytes_per_tok",   mp.mtp_ctx_bytes_per_tok },
                { "mtp_compute_extra_bytes", mp.mtp_compute_extra_bytes },
            });
        }
        j["mem_profiles"] = std::move(jmp);
    }

    std::ofstream f(path);
    if (!f.good()) {
        err = "cannot write " + path;
        return false;
    }
    f << j.dump(2) << "\n";
    return true;
}

bool quant_advisor_inventory::load(const std::string & path, std::string & err) {
    std::ifstream f(path);
    if (!f.good()) {
        err = "cannot open " + path;
        return false;
    }
    try {
        const json j = json::parse(f);
        version          = j.value("version", 1);
        model_name       = j.value("model_name", "");
        arch             = j.value("arch", "");
        n_layer          = j.value("n_layer", (uint32_t) 0);
        n_layer_nextn    = j.value("n_layer_nextn", (uint32_t) 0);
        n_expert         = j.value("n_expert", (uint32_t) 0);
        n_expert_used    = j.value("n_expert_used", (uint32_t) 0);
        n_ff_exp         = j.value("n_ff_exp", (uint32_t) 0);
        n_ctx_train      = j.value("n_ctx_train", (uint32_t) 0);
        n_embd           = j.value("n_embd", (uint32_t) 0);
        n_embd_out       = j.value("n_embd_out", (uint32_t) 0);
        n_head           = j.value("n_head", (uint32_t) 0);
        n_head_kv        = j.value("n_head_kv", (uint32_t) 0);
        head_size        = j.value("head_size", (uint32_t) 0);
        head_size_v      = j.value("head_size_v", (uint32_t) 0);
        is_mla           = j.value("is_mla", false);
        tied_head        = j.value("tied_head", false);
        layer_exec_count = j.value("layer_exec_count", std::vector<uint32_t>{});
        n_batch_pp       = j.value("n_batch_pp", (uint32_t) 512);
        ops_per_layer_tg = j.value("ops_per_layer_tg", std::vector<uint32_t>{});
        ops_per_layer_pp = j.value("ops_per_layer_pp", std::vector<uint32_t>{});
        ops_global_tg    = j.value("ops_global_tg", (uint32_t) 0);
        ops_global_pp    = j.value("ops_global_pp", (uint32_t) 0);

        tensors.clear();
        if (j.contains("tensors")) {
            for (const auto & jt : j.at("tensors")) {
                quant_advisor_tensor_desc t;
                t.name = jt.value("name", "");
                if (jt.contains("ne") && jt.at("ne").size() == 4) {
                    for (int d = 0; d < 4; ++d) {
                        t.ne[d] = jt.at("ne")[d].get<int64_t>();
                    }
                }
                t.layer        = jt.value("layer", -1);
                t.kind         = kind_from_name(jt.value("kind", "global"));
                t.role         = jt.value("role", "");
                t.quantizable  = jt.value("quantizable", false);
                const ggml_type ft = quant_advisor_parse_type(jt.value("fixed_type", "f32"));
                t.fixed_type   = ft != GGML_TYPE_COUNT ? ft : GGML_TYPE_F32;
                t.op_tg        = jt.value("op_tg", 0);
                t.node_idx_tg  = jt.value("node_idx_tg", -1);
                t.act_bytes_tg = jt.value("act_bytes_tg", (size_t) 0);
                t.is_matmul_tg = jt.value("is_matmul_tg", false);
                t.op_pp        = jt.value("op_pp", 0);
                t.node_idx_pp  = jt.value("node_idx_pp", -1);
                t.act_bytes_pp = jt.value("act_bytes_pp", (size_t) 0);
                t.is_matmul_pp = jt.value("is_matmul_pp", false);
                tensors.push_back(std::move(t));
            }
        }

        groups.clear();
        if (j.contains("groups")) {
            for (const auto & jg : j.at("groups")) {
                quant_advisor_group_desc g;
                g.id             = jg.value("id", "");
                g.label          = jg.value("label", "");
                g.layer_begin    = jg.value("layer_begin", -1);
                g.layer_end      = jg.value("layer_end", -1);
                g.role           = jg.value("role", "");
                g.kind           = kind_from_name(jg.value("kind", "global"));
                g.pinned         = jg.value("pinned", false);
                const ggml_type pt = quant_advisor_parse_type(jg.value("pinned_type", "q8_0"));
                g.pinned_type    = pt != GGML_TYPE_COUNT ? pt : GGML_TYPE_Q8_0;
                g.tensor_indices = jg.value("tensor_indices", std::vector<size_t>{});
                groups.push_back(std::move(g));
            }
        }

        mem_profiles.clear();
        if (j.contains("mem_profiles") && j.at("mem_profiles").is_array()) {
            for (const auto & jm : j.at("mem_profiles")) {
                quant_advisor_mem_profile_entry mp;
                const ggml_type tk = quant_advisor_parse_type(jm.value("type_k", "f16"));
                const ggml_type tv = quant_advisor_parse_type(jm.value("type_v", "f16"));
                mp.type_k                  = tk != GGML_TYPE_COUNT ? tk : GGML_TYPE_F16;
                mp.type_v                  = tv != GGML_TYPE_COUNT ? tv : GGML_TYPE_F16;
                mp.ubatch_ref              = jm.value("ubatch_ref", (uint32_t) 512);
                mp.ctx_fixed_bytes         = jm.value("ctx_fixed_bytes", 0.0);
                mp.ctx_bytes_per_tok       = jm.value("ctx_bytes_per_tok", 0.0);
                mp.compute_fixed_bytes     = jm.value("compute_fixed_bytes", 0.0);
                mp.compute_bytes_per_tok   = jm.value("compute_bytes_per_tok", 0.0);
                mp.mtp_ctx_fixed_bytes     = jm.value("mtp_ctx_fixed_bytes", 0.0);
                mp.mtp_ctx_bytes_per_tok   = jm.value("mtp_ctx_bytes_per_tok", 0.0);
                mp.mtp_compute_extra_bytes = jm.value("mtp_compute_extra_bytes", 0.0);
                mem_profiles.push_back(mp);
            }
        }
        return true;
    } catch (const std::exception & e) {
        err = std::string("failed to parse ") + path + ": " + e.what();
        return false;
    }
}

//
// quant_advisor_sensitivity
//

const quant_advisor_probe_entry * quant_advisor_anchor::find(const std::string & group_id, ggml_type type) const {
    for (const auto & e : entries) {
        if (e.group_id == group_id && e.type == type) {
            return &e;
        }
    }
    return nullptr;
}

void quant_advisor_anchor::upsert(const quant_advisor_probe_entry & e) {
    for (auto & cur : entries) {
        if (cur.group_id == e.group_id && cur.type == e.type) {
            cur = e;
            return;
        }
    }
    entries.push_back(e);
}

void quant_advisor_anchor::upsert_window(const quant_advisor_window_record & w) {
    for (auto & cur : windows) {
        if (cur.window_id == w.window_id) {
            cur = w;
            return;
        }
    }
    windows.push_back(w);
}

const quant_advisor_anchor * quant_advisor_sensitivity::closest_anchor(double target_bpw) const {
    if (anchors.empty()) {
        return nullptr;
    }
    const quant_advisor_anchor * best = &anchors.front();
    double best_dist = std::abs(best->base_bpw - target_bpw);
    for (const auto & a : anchors) {
        const double d = std::abs(a.base_bpw - target_bpw);
        if (d < best_dist) {
            best_dist = d;
            best      = &a;
        }
    }
    return best;
}

quant_advisor_anchor * quant_advisor_sensitivity::find_anchor(const std::string & name) {
    for (auto & a : anchors) {
        if (a.name == name) {
            return &a;
        }
    }
    return nullptr;
}

bool quant_advisor_sensitivity::save(const std::string & path, std::string & err) const {
    json j;
    j["version"]            = version;
    j["model_name"]         = model_name;
    j["imatrix_blend_hash"] = imatrix_blend_hash;
    j["imatrix_blend"]      = imatrix_blend;
    j["corpora"]            = corpora;

    json ja = json::array();
    for (const auto & a : anchors) {
        json je = json::array();
        for (const auto & e : a.entries) {
            json e_obj = {
                { "group_id",    e.group_id },
                { "type",        ggml_type_name(e.type) },
                { "bytes",       e.bytes },
                { "imatrix_mse", e.imatrix_mse },
                { "kld_probed",  e.kld_probed },
                { "delta",       metrics_to_json(e.delta) },
            };
            if (e.interpolated) {
                e_obj["interpolated"] = true;
            }
            je.push_back(std::move(e_obj));
        }
        json jw = json::array();
        for (const auto & w : a.windows) {
            jw.push_back({
                { "window_id",         w.window_id },
                { "bg_type",           w.bg_type },
                { "group_ids",         w.group_ids },
                { "actual_gain_kld",   w.actual_gain_kld },
                { "sum_single_kld",    w.sum_single_kld },
                { "interaction_ratio", w.interaction_ratio },
            });
        }
        json a_obj = {
            { "name",             a.name },
            { "base_bpw",         a.base_bpw },
            { "base_group_types", a.base_group_types },
            { "base_metrics",     metrics_to_json(a.base_metrics) },
            { "entries",          std::move(je) },
        };
        if (!jw.empty()) {
            a_obj["windows"] = std::move(jw);
        }
        ja.push_back(std::move(a_obj));
    }
    j["anchors"] = std::move(ja);

    json jkv = json::array();
    for (const auto & kv : kv_entries) {
        jkv.push_back({
            { "type_k",   ggml_type_name(kv.type_k) },
            { "type_v",   ggml_type_name(kv.type_v) },
            { "eval_ctx", kv.eval_ctx },
            { "delta",    metrics_to_json(kv.delta) },
        });
    }
    j["kv_entries"] = std::move(jkv);

    json jmtp = json::array();
    auto mtp_stats_to_json = [](const quant_advisor_mtp_corpus_stats & s) {
        return json{
            { "accept_by_depth", s.accept_by_depth },
            { "cum_by_depth",    s.cum_by_depth },
            { "n_positions",     s.n_positions },
        };
    };
    for (const auto & m : mtp_entries) {
        json jm = {
            { "anchor_name", m.anchor_name },
            { "mtp_type",    ggml_type_name(m.mtp_type) },
            { "mtp_accept",  m.mtp_accept },
            { "mtp_decay",   m.mtp_decay },
        };
        if (!m.overall.accept_by_depth.empty() || !m.overall.cum_by_depth.empty()) {
            jm["overall"] = mtp_stats_to_json(m.overall);
        }
        if (!m.by_corpus.empty()) {
            json jbc = json::object();
            for (const auto & [cname, cs] : m.by_corpus) {
                jbc[cname] = mtp_stats_to_json(cs);
            }
            jm["by_corpus"] = std::move(jbc);
        }
        jmtp.push_back(std::move(jm));
    }
    j["mtp_entries"] = std::move(jmtp);

    json jv = json::array();
    for (const auto & vr : verified_recipes) {
        jv.push_back({
            { "recipe_hash",       vr.recipe_hash },
            { "target_host",       vr.target_host },
            { "bpw",               vr.bpw },
            { "predicted_kld",     vr.predicted_kld },
            { "interaction_ratio", vr.interaction_ratio },
            { "actual_metrics",    metrics_to_json(vr.actual_metrics) },
            { "group_types",       vr.group_types },
        });
    }
    j["verified_recipes"] = std::move(jv);

    std::ofstream f(path);
    if (!f.good()) {
        err = "cannot write " + path;
        return false;
    }
    f << j.dump(2) << "\n";
    return true;
}

bool quant_advisor_sensitivity::load(const std::string & path, std::string & err) {
    std::ifstream f(path);
    if (!f.good()) {
        err = "cannot open " + path;
        return false;
    }
    try {
        const json j = json::parse(f);
        version            = j.value("version", 1);
        model_name         = j.value("model_name", "");
        imatrix_blend_hash = j.value("imatrix_blend_hash", "");
        imatrix_blend      = j.value("imatrix_blend", std::map<std::string, double>{});
        corpora            = j.value("corpora", std::vector<std::string>{});

        anchors.clear();
        if (j.contains("anchors")) {
            for (const auto & ja : j.at("anchors")) {
                quant_advisor_anchor a;
                a.name             = ja.value("name", "");
                a.base_bpw         = ja.value("base_bpw", 0.0);
                a.base_group_types = ja.value("base_group_types", std::map<std::string, std::string>{});
                if (ja.contains("base_metrics")) {
                    a.base_metrics = metrics_from_json(ja.at("base_metrics"));
                }
                if (ja.contains("entries")) {
                    for (const auto & je : ja.at("entries")) {
                        quant_advisor_probe_entry e;
                        e.group_id    = je.value("group_id", "");
                        const ggml_type t = quant_advisor_parse_type(je.value("type", "q4_K"));
                        e.type        = t != GGML_TYPE_COUNT ? t : GGML_TYPE_Q4_K;
                        e.bytes       = je.value("bytes", (size_t) 0);
                        e.imatrix_mse  = je.value("imatrix_mse", 0.0);
                        e.kld_probed   = je.value("kld_probed", false);
                        e.interpolated = je.value("interpolated", false);
                        if (je.contains("delta")) {
                            e.delta = metrics_from_json(je.at("delta"));
                        }
                        a.entries.push_back(std::move(e));
                    }
                }
                if (ja.contains("windows")) {
                    for (const auto & jw : ja.at("windows")) {
                        quant_advisor_window_record w;
                        w.window_id         = jw.value("window_id", "");
                        w.bg_type           = jw.value("bg_type", "");
                        w.group_ids         = jw.value("group_ids", std::vector<std::string>{});
                        w.actual_gain_kld   = jw.value("actual_gain_kld", 0.0);
                        w.sum_single_kld    = jw.value("sum_single_kld", 0.0);
                        w.interaction_ratio = jw.value("interaction_ratio", 1.0);
                        a.windows.push_back(std::move(w));
                    }
                }
                anchors.push_back(std::move(a));
            }
        }

        kv_entries.clear();
        if (j.contains("kv_entries")) {
            for (const auto & jkv : j.at("kv_entries")) {
                quant_advisor_kv_entry kv;
                const ggml_type tk = quant_advisor_parse_type(jkv.value("type_k", "f16"));
                const ggml_type tv = quant_advisor_parse_type(jkv.value("type_v", "f16"));
                kv.type_k   = tk != GGML_TYPE_COUNT ? tk : GGML_TYPE_F16;
                kv.type_v   = tv != GGML_TYPE_COUNT ? tv : GGML_TYPE_F16;
                kv.eval_ctx = jkv.value("eval_ctx", (uint32_t) 0);
                if (jkv.contains("delta")) {
                    kv.delta = metrics_from_json(jkv.at("delta"));
                }
                kv_entries.push_back(std::move(kv));
            }
        }

        mtp_entries.clear();
        auto mtp_stats_from_json = [](const json & js) {
            quant_advisor_mtp_corpus_stats s;
            s.accept_by_depth = js.value("accept_by_depth", std::vector<double>{});
            s.cum_by_depth    = js.value("cum_by_depth",    std::vector<double>{});
            s.n_positions     = js.value("n_positions",     (uint32_t) 0);
            if (s.cum_by_depth.empty() && !s.accept_by_depth.empty()) {
                double prod = 1.0;
                for (double a : s.accept_by_depth) {
                    prod *= std::clamp(a, 0.0, 1.0);
                    s.cum_by_depth.push_back(prod);
                }
            }
            return s;
        };
        if (j.contains("mtp_entries")) {
            for (const auto & jm : j.at("mtp_entries")) {
                quant_advisor_mtp_entry m;
                m.anchor_name = jm.value("anchor_name", "");
                const ggml_type mt = quant_advisor_parse_type(jm.value("mtp_type", "q8_0"));
                m.mtp_type   = mt != GGML_TYPE_COUNT ? mt : GGML_TYPE_Q8_0;
                m.mtp_accept = jm.value("mtp_accept", 0.75);
                m.mtp_decay  = jm.value("mtp_decay", 0.85);
                if (jm.contains("overall")) {
                    m.overall = mtp_stats_from_json(jm.at("overall"));
                }
                if (jm.contains("by_corpus") && jm.at("by_corpus").is_object()) {
                    for (const auto & [cname, jcs] : jm.at("by_corpus").items()) {
                        m.by_corpus[cname] = mtp_stats_from_json(jcs);
                    }
                }
                mtp_entries.push_back(std::move(m));
            }
        }

        verified_recipes.clear();
        if (j.contains("verified_recipes")) {
            for (const auto & jv : j.at("verified_recipes")) {
                quant_advisor_verified_record vr;
                vr.recipe_hash       = jv.value("recipe_hash", "");
                vr.target_host       = jv.value("target_host", "");
                vr.bpw               = jv.value("bpw", 0.0);
                vr.predicted_kld     = jv.value("predicted_kld", 0.0);
                vr.interaction_ratio = jv.value("interaction_ratio", 1.0);
                if (jv.contains("actual_metrics")) {
                    vr.actual_metrics = metrics_from_json(jv.at("actual_metrics"));
                }
                vr.group_types = jv.value("group_types", std::map<std::string, std::string>{});
                verified_recipes.push_back(std::move(vr));
            }
        }
        return true;
    } catch (const std::exception & e) {
        err = std::string("failed to parse ") + path + ": " + e.what();
        return false;
    }
}

//
// quant_advisor_hardware
//

bool quant_advisor_hardware::save(const std::string & path, std::string & err) const {
    json j;
    j["version"]     = version;
    j["hostname"]    = hostname;
    j["measured_at"] = measured_at;

    json jd = json::array();
    for (const auto & d : devices) {
        jd.push_back({
            { "name",              d.name },
            { "buft",              d.buft },
            { "fingerprint_key",   d.fingerprint_key },
            { "total_memory",      d.total_memory },
            { "free_memory",       d.free_memory },
            { "margin",            d.margin },
            { "is_cpu",            d.is_cpu },
            { "offload_min_batch", d.offload_min_batch },
        });
    }
    j["devices"]      = std::move(jd);
    j["measurements"] = json::parse(measurements.to_json());

    std::ofstream f(path);
    if (!f.good()) {
        err = "cannot write " + path;
        return false;
    }
    f << j.dump(2) << "\n";
    return true;
}

bool quant_advisor_hardware::load(const std::string & path, std::string & err) {
    std::ifstream f(path);
    if (!f.good()) {
        err = "cannot open " + path;
        return false;
    }
    try {
        const json j = json::parse(f);
        version     = j.value("version", 1);
        hostname    = j.value("hostname", "");
        measured_at = j.value("measured_at", "");

        devices.clear();
        if (j.contains("devices")) {
            for (const auto & jd : j.at("devices")) {
                quant_advisor_hw_device d;
                d.name              = jd.value("name", "");
                d.buft              = jd.value("buft", "");
                d.fingerprint_key   = jd.value("fingerprint_key", "");
                d.total_memory      = jd.value("total_memory", (int64_t) 0);
                d.free_memory       = jd.value("free_memory", (int64_t) 0);
                d.margin            = jd.value("margin", (int64_t) 0);
                d.is_cpu            = jd.value("is_cpu", false);
                d.offload_min_batch = jd.value("offload_min_batch", 0);
                devices.push_back(std::move(d));
            }
        }

        if (j.contains("measurements")) {
            // reuse fit_advisor_measurements::load via temporary in-memory stream workaround:
            // write measurements JSON to a temp file path or parse directly
            const std::string tmp = path + ".meas.tmp";
            {
                std::ofstream tf(tmp);
                tf << j.at("measurements").dump();
            }
            measurements = fit_advisor_measurements{};
            const bool ok = measurements.load(tmp);
            std::remove(tmp.c_str());
            if (!ok) {
                err = "failed to parse embedded measurements in " + path;
                return false;
            }
        }
        return true;
    } catch (const std::exception & e) {
        err = std::string("failed to parse ") + path + ": " + e.what();
        return false;
    }
}

//
// quant_advisor_recipe
//

std::string quant_advisor_recipe::hash() const {
    std::ostringstream ss;
    ss << model_name << "|" << ggml_type_name(kv_type_k) << "|" << ggml_type_name(kv_type_v) << "|";
    for (const auto & [g, t] : group_types) {
        ss << g << "=" << t << ";";
    }
    return hex64(fnv1a64(ss.str()));
}

bool quant_advisor_recipe::save(const std::string & path, std::string & err) const {
    json j;
    j["version"]            = version;
    j["model_name"]         = model_name;
    j["target_host"]        = target_host;
    j["anchor_used"]        = anchor_used;
    j["imatrix_blend_hash"] = imatrix_blend_hash;
    j["workload"]           = workload;
    j["recipe_hash"]        = hash();
    j["group_types"]        = group_types;
    j["tensor_types"]       = tensor_types;
    if (!tensor_devices.empty()) {
        j["tensor_devices"] = tensor_devices;
    }

    json jlh = json::object();
    for (const auto & [il, dev] : layer_homes) {
        jlh[std::to_string(il)] = dev;
    }
    j["layer_homes"]          = std::move(jlh);
    j["group_devices"]        = group_devices;
    if (!device_used_bytes.empty()) {
        j["device_used_bytes"] = device_used_bytes;
    }
    j["kv_type_k"]            = ggml_type_name(kv_type_k);
    j["kv_type_v"]            = ggml_type_name(kv_type_v);
    j["n_ctx"]                = n_ctx;
    j["n_slots"]              = n_slots;
    j["n_ubatch"]             = n_ubatch;
    j["flash_attn"]           = flash_attn;
    j["use_mtp"]              = use_mtp;
    j["mtp_draft_n"]          = mtp_draft_n;
    j["mtp_type"]             = mtp_type;
    j["mtp_accept"]           = mtp_accept;
    j["mtp_decay"]            = mtp_decay;
    j["mtp_accept_by_depth"]  = mtp_accept_by_depth;
    j["predicted_bytes"]      = predicted_bytes;
    j["predicted_bpw"]        = predicted_bpw;
    j["predicted_gen_tps"]    = predicted_gen_tps;
    j["predicted_prompt_tps"] = predicted_prompt_tps;
    j["predicted_request_us"] = predicted_request_us;
    j["predicted_metrics"]    = corpus_metrics_to_json(predicted_metrics);
    j["verified"]             = verified;
    j["verified_metrics"]     = metrics_to_json(verified_metrics);
    j["quantize_cmd"]         = quantize_cmd;
    j["server_ini"]           = server_ini;

    std::ofstream f(path);
    if (!f.good()) {
        err = "cannot write " + path;
        return false;
    }
    f << j.dump(2) << "\n";
    return true;
}

bool quant_advisor_recipe::load(const std::string & path, std::string & err) {
    std::ifstream f(path);
    if (!f.good()) {
        err = "cannot open " + path;
        return false;
    }
    try {
        const json j = json::parse(f);
        version            = j.value("version", 1);
        model_name         = j.value("model_name", "");
        target_host        = j.value("target_host", "");
        anchor_used        = j.value("anchor_used", "");
        imatrix_blend_hash = j.value("imatrix_blend_hash", "");
        workload           = j.value("workload", "chat");
        group_types        = j.value("group_types", std::map<std::string, std::string>{});
        tensor_types       = j.value("tensor_types", std::map<std::string, std::string>{});
        tensor_devices     = j.value("tensor_devices", std::map<std::string, std::string>{});

        layer_homes.clear();
        if (j.contains("layer_homes")) {
            for (const auto & [k, v] : j.at("layer_homes").items()) {
                layer_homes[(uint32_t) std::stoul(k)] = v.get<std::string>();
            }
        }
        group_devices     = j.value("group_devices", std::map<std::string, std::string>{});
        device_used_bytes = j.value("device_used_bytes", std::map<std::string, uint64_t>{});

        const ggml_type tk = quant_advisor_parse_type(j.value("kv_type_k", "f16"));
        const ggml_type tv = quant_advisor_parse_type(j.value("kv_type_v", "f16"));
        kv_type_k   = tk != GGML_TYPE_COUNT ? tk : GGML_TYPE_F16;
        kv_type_v   = tv != GGML_TYPE_COUNT ? tv : GGML_TYPE_F16;
        n_ctx       = j.value("n_ctx", (uint32_t) 8192);
        n_slots     = j.value("n_slots", (uint32_t) 1);
        n_ubatch    = j.value("n_ubatch", (uint32_t) 512);
        flash_attn  = (int8_t) j.value("flash_attn", 1);
        use_mtp             = j.value("use_mtp", false);
        mtp_draft_n         = j.value("mtp_draft_n", (uint32_t) 0);
        mtp_type            = j.value("mtp_type", std::string{});
        mtp_accept          = j.value("mtp_accept", 0.75);
        mtp_decay           = j.value("mtp_decay", 0.85);
        mtp_accept_by_depth = j.value("mtp_accept_by_depth", std::vector<double>{});

        predicted_bytes      = j.value("predicted_bytes", (size_t) 0);
        predicted_bpw        = j.value("predicted_bpw", 0.0);
        predicted_gen_tps    = j.value("predicted_gen_tps", 0.0);
        predicted_prompt_tps = j.value("predicted_prompt_tps", 0.0);
        predicted_request_us = j.value("predicted_request_us", 0.0);
        if (j.contains("predicted_metrics")) {
            predicted_metrics = corpus_metrics_from_json(j.at("predicted_metrics"));
        }
        verified = j.value("verified", false);
        if (j.contains("verified_metrics")) {
            verified_metrics = metrics_from_json(j.at("verified_metrics"));
        }
        quantize_cmd = j.value("quantize_cmd", "");
        server_ini   = j.value("server_ini", "");
        return true;
    } catch (const std::exception & e) {
        err = std::string("failed to parse ") + path + ": " + e.what();
        return false;
    }
}
