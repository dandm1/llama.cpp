#include "quant_probe.h"

#include "common.h"
#include "cuda_quantize.h"
#include "imatrix_collect.h"
#include "inspect.h"
#include "llama-ext.h"
#include "log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <numeric>
#include <set>
#include <sstream>
#include <thread>

namespace {

// Detect container-aware effective vCPU count (respects Docker/RunPod cgroup v1 & v2 CPU quotas)
// so ggml-cpu never spawns 192 threads inside a 61-vCPU container (which causes severe CFS barrier convoying).
int detect_effective_cpus() {
    int hw = std::max(1, (int) std::thread::hardware_concurrency());
#ifdef __linux__
    // cgroup v2: /sys/fs/cgroup/cpu.max -> "<quota> <period>" or "max <period>"
    {
        std::ifstream f("/sys/fs/cgroup/cpu.max");
        std::string q_str;
        long long period = 0;
        if (f >> q_str >> period && q_str != "max" && period > 0) {
            try {
                const long long quota = std::stoll(q_str);
                if (quota > 0) {
                    const int cg = std::max(1, (int) (quota / period));
                    hw = std::min(hw, cg);
                }
            } catch (...) {}
        }
    }
    // cgroup v1: cpu.cfs_quota_us / cpu.cfs_period_us
    {
        std::ifstream fq("/sys/fs/cgroup/cpu/cpu.cfs_quota_us");
        std::ifstream fp("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
        long long quota = -1, period = 0;
        if ((fq >> quota) && (fp >> period) && quota > 0 && period > 0) {
            const int cg = std::max(1, (int) (quota / period));
            hw = std::min(hw, cg);
        }
    }
#endif
    return std::max(1, hw);
}

// Format seconds compactly as "14m22s" or "48s"
std::string fmt_dur_s(double sec) {
    const int s = std::max(0, (int) std::llround(sec));
    const int m = s / 60;
    const int r = s % 60;
    char buf[32];
    if (m >= 60) {
        std::snprintf(buf, sizeof(buf), "%dh%02dm", m / 60, m % 60);
    } else if (m > 0) {
        std::snprintf(buf, sizeof(buf), "%dm%02ds", m, r);
    } else {
        std::snprintf(buf, sizeof(buf), "%ds", r);
    }
    return std::string(buf);
}

// RAII log filter that silences high-volume core llama_context / KV / scheduler debug & info spam
// (such as llama_graph_n_input_tensors DEBUG lines and per-probe sched_reserve/KV rebuild chatter)
// while preserving all WARN/ERROR messages and all quant-advisor LOG_INF progress lines.
struct scoped_quiet_llama_log {
    ggml_log_callback prev_cb   = nullptr;
    void *            prev_data = nullptr;

    static void filter_cb(ggml_log_level level, const char * text, void * user_data) {
        auto * self = static_cast<scoped_quiet_llama_log *>(user_data);
        if (!text) { return; }
        if (level == GGML_LOG_LEVEL_DEBUG) {
            return;
        }
        if (level == GGML_LOG_LEVEL_WARN) {
            if (std::strstr(text, "llama_kv_cache_dsa_iswa: using full-size SWA cache") != nullptr ||
                std::strstr(text, "resolve_fused_ops:") != nullptr) {
                return;
            }
        }
        if (level == GGML_LOG_LEVEL_INFO || level == GGML_LOG_LEVEL_CONT) {
            if (std::strstr(text, "llama_kv_cache") != nullptr ||
                std::strstr(text, "sched_reserve:") != nullptr ||
                std::strstr(text, "sched_new:") != nullptr ||
                std::strstr(text, "graph_reserve:") != nullptr ||
                std::strstr(text, "resolve_fused_ops:") != nullptr ||
                std::strstr(text, "init_rotation:") != nullptr ||
                std::strstr(text, "llama_context:") != nullptr ||
                std::strstr(text, "~llama_context:") != nullptr ||
                std::strstr(text, "set_embeddings_nextn:") != nullptr) {
                return;
            }
        }
        if (self && self->prev_cb) {
            self->prev_cb(level, text, self->prev_data);
        } else {
            std::fputs(text, stderr);
        }
    }

    scoped_quiet_llama_log() {
        llama_log_get(&prev_cb, &prev_data);
        llama_log_set(&scoped_quiet_llama_log::filter_cb, this);
    }

    ~scoped_quiet_llama_log() {
        llama_log_set(prev_cb, prev_data);
    }

    scoped_quiet_llama_log(const scoped_quiet_llama_log &) = delete;
    scoped_quiet_llama_log & operator=(const scoped_quiet_llama_log &) = delete;
};

// Compute maximum safe pack_chunks up to min(total_chunks, 24) based on actual post-load free GPU VRAM.
// Never packs >=4096-token sequences (prevents quadratic kq_mask OOM); reserves >=4 GiB on tightest GPU
// (context init automatically halves pack_chunks down to 1 on any OOM).
int compute_auto_pack_chunks(int32_t seq_ctx, int32_t n_vocab, int total_chunks, bool need_all_logits) {
    if (total_chunks <= 1 || seq_ctx >= 4096) {
        return 1;
    }
    size_t min_free_gpu = SIZE_MAX;
    int n_gpu = 0;
    for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(di);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        size_t fb = 0, tb = 0;
        ggml_backend_dev_memory(dev, &fb, &tb);
        min_free_gpu = std::min(min_free_gpu, fb);
        ++n_gpu;
    }
    if (n_gpu == 0 || min_free_gpu == SIZE_MAX) {
        return std::min(total_chunks, 4);
    }
    const size_t reserve = 4ull * 1024 * 1024 * 1024;
    if (min_free_gpu <= reserve) {
        return 1;
    }
    const size_t usable = min_free_gpu - reserve;
    // Only the scored half of each sequence (seq_ctx / 2) requests logits, and activations/KV per 512-tok chunk are modest.
    const size_t scored_toks = (size_t) std::max(1, seq_ctx / 2);
    const size_t logits_b = need_all_logits ? (scored_toks * (size_t) std::max(1, n_vocab) * sizeof(float)) : 0u;
    const size_t act_kv_b = (need_all_logits ? 256ull : 192ull) * 1024 * 1024;
    const size_t per_chunk = std::max<size_t>(64ull * 1024 * 1024, logits_b + act_kv_b);
    const int max_safe = std::max(1, (int) (usable / per_chunk));
    return std::clamp(max_safe, 1, std::min(total_chunks, 24));
}

template <typename Fn>
void parallel_for_n(int n, int n_threads, Fn && fn) {
    if (n <= 1 || n_threads <= 1) {
        for (int i = 0; i < n; ++i) {
            fn(i);
        }
        return;
    }
    const int nt = std::min(n, n_threads);
    std::vector<std::thread> workers;
    workers.reserve(nt - 1);
    for (int t = 1; t < nt; ++t) {
        workers.emplace_back([&, t]() {
            for (int i = t; i < n; i += nt) {
                fn(i);
            }
        });
    }
    for (int i = 0; i < n; i += nt) {
        fn(i);
    }
    for (auto & w : workers) {
        w.join();
    }
}

std::string read_text_file(const std::string & path, std::string & err) {
    std::ifstream f(path);
    if (!f.good()) {
        err = "cannot open corpus file: " + path;
        return {};
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Compute log-softmax in FP32, store in FP16, and return argmax token id
int32_t compute_log_softmax_fp16(int n_vocab, const float * logits, uint16_t * out_fp16) {
    float max_v = logits[0];
    int32_t argmax = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_v) {
            max_v  = logits[i];
            argmax = i;
        }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp((double) logits[i] - (double) max_v);
    }
    const float log_z = (float) (max_v + std::log(sum_exp));
    for (int i = 0; i < n_vocab; ++i) {
        const float lp = logits[i] - log_z;
        out_fp16[i] = ggml_fp32_to_fp16(lp);
    }
    return argmax;
}

struct token_score {
    double kld       = 0.0;
    double ref_nll   = 0.0;
    double cand_nll  = 0.0;
    bool   has_nll   = false;
    bool   top1_miss = false;
    bool   top5_miss = false;
};

// Compare candidate logits against reference FP16 log-probabilities, ref_top1, and ground-truth next token
token_score score_token_logits(int n_vocab, const float * logits, const uint16_t * ref_logp_fp16, int32_t ref_top1, int32_t target_tok) {
    float max_v = logits[0];
    int32_t cand_top1 = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_v) {
            max_v     = logits[i];
            cand_top1 = i;
        }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp((double) logits[i] - (double) max_v);
    }
    const double log_z = (double) max_v + std::log(sum_exp);

    double kld = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        const double lp_ref = (double) ggml_fp16_to_fp32(ref_logp_fp16[i]);
        const double p_ref  = std::exp(lp_ref);
        if (p_ref > 1e-12) {
            const double lp_cand = (double) logits[i] - log_z;
            kld += p_ref * (lp_ref - lp_cand);
        }
    }

    // Check top-5 membership for ref_top1: count how many tokens strictly beat logits[ref_top1]
    const float ref_val = logits[ref_top1];
    int better = 0;
    for (int i = 0; i < n_vocab; ++i) {
        if (logits[i] > ref_val) {
            if (++better >= 5) {
                break;
            }
        }
    }

    token_score ts;
    ts.kld       = std::max(0.0, kld);
    ts.top1_miss = (cand_top1 != ref_top1);
    ts.top5_miss = (better >= 5);
    if (target_tok >= 0 && target_tok < n_vocab) {
        ts.ref_nll  = -(double) ggml_fp16_to_fp32(ref_logp_fp16[target_tok]);
        ts.cand_nll = -((double) logits[target_tok] - log_z);
        ts.has_nll  = true;
    }
    return ts;
}

bool decode_corpus_chunks(llama_context * ctx,
                          const std::vector<llama_token> & tokens,
                          int32_t n_ctx,
                          int32_t n_chunks,
                          int32_t first_tok,
                          const std::function<void(int32_t chunk, const float * logits)> & on_chunk,
                          std::string & err) {
    const int32_t n_batch  = (int32_t) llama_n_batch(ctx);
    const int32_t n_scored = n_ctx - 1 - first_tok;
    const int32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));

    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<float> chunk_logits((size_t) n_scored * (size_t) n_vocab);

    for (int32_t c = 0; c < n_chunks; ++c) {
        llama_memory_clear(llama_get_memory(ctx), true);
        const int32_t chunk_off = c * n_ctx;
        int32_t scored_pos = 0;

        for (int32_t pos = 0; pos < n_ctx - 1; pos += n_batch) {
            const int32_t cur = std::min(n_batch, (n_ctx - 1) - pos);
            batch.n_tokens = 0;
            for (int32_t i = 0; i < cur; ++i) {
                const bool want_logit = (pos + i) >= first_tok;
                const int32_t bi      = batch.n_tokens++;
                batch.token[bi]       = tokens[(size_t) (chunk_off + pos + i)];
                batch.pos[bi]         = pos + i;
                batch.n_seq_id[bi]    = 1;
                batch.seq_id[bi][0]   = 0;
                batch.logits[bi]      = want_logit ? 1 : 0;
            }
            if (llama_decode(ctx, batch) != 0) {
                llama_batch_free(batch);
                err = "llama_decode failed during probe evaluation";
                return false;
            }
            for (int32_t i = 0; i < cur; ++i) {
                if ((pos + i) >= first_tok) {
                    const float * lg = llama_get_logits_ith(ctx, i);
                    if (!lg) {
                        llama_batch_free(batch);
                        err = "null logits from llama_get_logits_ith";
                        return false;
                    }
                    std::memcpy(chunk_logits.data() + (size_t) scored_pos * (size_t) n_vocab, lg, (size_t) n_vocab * sizeof(float));
                    ++scored_pos;
                }
            }
        }
        on_chunk(c, chunk_logits.data());
    }

    llama_batch_free(batch);
    return true;
}

quant_advisor_corpus_metrics aggregate_scores(const std::vector<token_score> & scores) {
    quant_advisor_corpus_metrics m;
    if (scores.empty()) {
        return m;
    }
    std::vector<double> klds;
    klds.reserve(scores.size());
    double sum = 0.0, sum2 = 0.0;
    double sum_ref_nll = 0.0, sum_cand_nll = 0.0;
    size_t n_nll = 0;
    size_t t1 = 0, t5 = 0;
    for (const auto & s : scores) {
        klds.push_back(s.kld);
        sum  += s.kld;
        sum2 += s.kld * s.kld;
        if (s.has_nll) {
            sum_ref_nll  += s.ref_nll;
            sum_cand_nll += s.cand_nll;
            ++n_nll;
        }
        t1   += s.top1_miss ? 1 : 0;
        t5   += s.top5_miss ? 1 : 0;
    }
    std::sort(klds.begin(), klds.end());
    const size_t n = klds.size();
    m.n_tokens  = (uint32_t) n;
    m.mean_kld  = sum / (double) n;
    const double var = (sum2 / (double) n) - m.mean_kld * m.mean_kld;
    m.kld_se    = (var > 0.0 && n > 10) ? std::sqrt(var / (double) (n - 1)) : 0.0;
    m.p95_kld   = klds[std::min(n - 1, (size_t) std::floor(0.95 * (double) (n - 1)))];
    m.max_kld   = klds.back();
    m.top1_drop = (double) t1 / (double) n;
    m.top5_drop = (double) t5 / (double) n;
    if (n_nll > 0) {
        m.ref_ppl   = std::exp(sum_ref_nll  / (double) n_nll);
        m.cand_ppl  = std::exp(sum_cand_nll / (double) n_nll);
        m.delta_ppl = m.cand_ppl - m.ref_ppl;
    }
    return m;
}

quant_advisor_metrics subtract_metrics(const quant_advisor_metrics & a, const quant_advisor_metrics & base) {
    quant_advisor_metrics d;
    auto sub = [](const quant_advisor_corpus_metrics & x, const quant_advisor_corpus_metrics & y) {
        quant_advisor_corpus_metrics r;
        r.mean_kld  = x.mean_kld  - y.mean_kld;
        r.p95_kld   = x.p95_kld   - y.p95_kld;
        r.max_kld   = x.max_kld   - y.max_kld;
        r.top1_drop = x.top1_drop - y.top1_drop;
        r.top5_drop = x.top5_drop - y.top5_drop;
        r.kld_se    = std::sqrt(x.kld_se * x.kld_se + y.kld_se * y.kld_se);
        r.ref_ppl   = x.ref_ppl;
        r.cand_ppl  = x.cand_ppl;
        r.delta_ppl = x.cand_ppl - y.cand_ppl;
        r.n_tokens  = x.n_tokens;
        return r;
    };
    d.overall = sub(a.overall, base.overall);
    for (const auto & [k, v] : a.by_corpus) {
        const auto it = base.by_corpus.find(k);
        d.by_corpus[k] = it != base.by_corpus.end() ? sub(v, it->second) : v;
    }
    return d;
}

} // namespace

double quant_advisor_type_bpw(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:     return 32.0;
        case GGML_TYPE_F16:     return 16.0;
        case GGML_TYPE_BF16:    return 16.0;
        case GGML_TYPE_Q8_0:    return 8.50;
        case GGML_TYPE_Q6_K:    return 6.56;
        case GGML_TYPE_Q5_K:    return 5.54;
        case GGML_TYPE_Q5_0:    return 5.50;
        case GGML_TYPE_Q5_1:    return 6.00;
        case GGML_TYPE_Q4_K:    return 4.58;
        case GGML_TYPE_Q4_0:    return 4.50;
        case GGML_TYPE_Q4_1:    return 5.00;
        case GGML_TYPE_IQ4_NL:  return 4.50;
        case GGML_TYPE_IQ4_XS:  return 4.25;
        case GGML_TYPE_Q3_K:    return 3.44;
        case GGML_TYPE_IQ3_S:   return 3.44;
        case GGML_TYPE_IQ3_XXS: return 3.06;
        case GGML_TYPE_Q2_K:    return 2.63;
        case GGML_TYPE_IQ2_S:   return 2.50;
        case GGML_TYPE_IQ2_XS:  return 2.31;
        case GGML_TYPE_IQ2_XXS: return 2.06;
        case GGML_TYPE_IQ1_M:   return 1.75;
        case GGML_TYPE_IQ1_S:   return 1.56;
        default: {
            const int64_t bs = ggml_blck_size(t);
            const size_t  ts = ggml_type_size(t);
            return (bs > 0 && ts > 0) ? (8.0 * (double) ts / (double) bs) : 4.5;
        }
    }
}

double quant_advisor_rd_weight(double b, double b_hi, double b_lo, double alpha) {
    const double x_hi = std::pow(2.0, -alpha * b_hi);
    const double x_lo = std::pow(2.0, -alpha * b_lo);
    const double x    = std::pow(2.0, -alpha * b);
    if (std::abs(x_lo - x_hi) < 1e-15) {
        return 1.0;
    }
    return (x - x_hi) / (x_lo - x_hi);
}

quant_advisor_metrics quant_advisor_subtract_metrics(const quant_advisor_metrics & a,
                                                     const quant_advisor_metrics & b) {
    return subtract_metrics(a, b);
}

quant_advisor_metrics quant_advisor_interp_metrics(const quant_advisor_metrics & m_hi,
                                                   const quant_advisor_metrics & m_lo,
                                                   double w) {
    auto lerp_cm = [w](const quant_advisor_corpus_metrics & a, const quant_advisor_corpus_metrics & b) {
        quant_advisor_corpus_metrics r = a;
        r.mean_kld  = a.mean_kld  + w * (b.mean_kld  - a.mean_kld);
        r.p95_kld   = a.p95_kld   + w * (b.p95_kld   - a.p95_kld);
        r.max_kld   = a.max_kld   + w * (b.max_kld   - a.max_kld);
        r.top1_drop = a.top1_drop + w * (b.top1_drop - a.top1_drop);
        r.top5_drop = a.top5_drop + w * (b.top5_drop - a.top5_drop);
        r.kld_se    = a.kld_se    + w * (b.kld_se    - a.kld_se);
        r.delta_ppl = a.delta_ppl + w * (b.delta_ppl - a.delta_ppl);
        r.cand_ppl  = r.ref_ppl + r.delta_ppl;
        return r;
    };
    quant_advisor_metrics out;
    out.overall = lerp_cm(m_hi.overall, m_lo.overall);
    for (const auto & [c, ma] : m_hi.by_corpus) {
        const auto it = m_lo.by_corpus.find(c);
        if (it != m_lo.by_corpus.end()) {
            out.by_corpus[c] = lerp_cm(ma, it->second);
        } else {
            out.by_corpus[c] = ma;
        }
    }
    return out;
}

quant_advisor_metrics quant_advisor_scale_metrics(const quant_advisor_metrics & m_joint,
                                                  double s_overall,
                                                  const std::map<std::string, double> & s_by_corpus) {
    auto scale_cm = [](const quant_advisor_corpus_metrics & m, double s) {
        quant_advisor_corpus_metrics r = m;
        r.mean_kld  = m.mean_kld  * s;
        r.p95_kld   = m.p95_kld   * s;
        r.max_kld   = m.max_kld   * s;
        r.top1_drop = m.top1_drop * s;
        r.top5_drop = m.top5_drop * s;
        r.kld_se    = m.kld_se    * std::abs(s);
        r.delta_ppl = m.delta_ppl * s;
        r.cand_ppl  = r.ref_ppl + r.delta_ppl;
        return r;
    };
    quant_advisor_metrics out;
    out.overall = scale_cm(m_joint.overall, s_overall);
    for (const auto & [c, mc] : m_joint.by_corpus) {
        const auto it = s_by_corpus.find(c);
        const double sc = it != s_by_corpus.end() ? it->second : s_overall;
        out.by_corpus[c] = scale_cm(mc, sc);
    }
    return out;
}

bool quant_advisor_run_adaptive_ladder(
        const std::vector<ggml_type> & ladder_non_anchor,
        double group_ref_bytes,
        double total_model_bytes,
        double anchor_bpw,
        const quant_advisor_adaptive_config & cfg,
        const std::function<bool(ggml_type q, quant_advisor_metrics & out_delta, std::string & err)> & probe_fn,
        quant_advisor_adaptive_result & out,
        std::string & err) {
    out = quant_advisor_adaptive_result{};
    if (ladder_non_anchor.empty()) {
        return true;
    }

    // Deduplicate and sort descending by effective bpw (highest precision -> lowest precision)
    std::vector<ggml_type> ordered;
    for (const ggml_type q : ladder_non_anchor) {
        if (std::find(ordered.begin(), ordered.end(), q) == ordered.end()) {
            ordered.push_back(q);
        }
    }
    std::stable_sort(ordered.begin(), ordered.end(), [](ggml_type a, ggml_type b) {
        return quant_advisor_type_bpw(a) > quant_advisor_type_bpw(b);
    });

    if (!cfg.enabled || ordered.size() <= 2) {
        for (const ggml_type q : ordered) {
            quant_advisor_metrics m;
            if (!probe_fn(q, m, err)) {
                return false;
            }
            out.measured.insert(q);
            out.deltas[q] = std::move(m);
        }
        return true;
    }

    // Separate Q2_K from smooth ladder: Q2_K is a non-importance K-quant with worse KLD at higher bpw
    // than IQ2_S, so it must never be interpolated from IQ2_S or trigger early-stop before IQ2_S.
    std::vector<ggml_type> smooth;
    bool has_q2k = false;
    for (const ggml_type q : ordered) {
        if (q == GGML_TYPE_Q2_K) {
            has_q2k = true;
        } else {
            smooth.push_back(q);
        }
    }
    if (smooth.empty()) {
        quant_advisor_metrics m;
        if (!probe_fn(GGML_TYPE_Q2_K, m, err)) {
            return false;
        }
        out.measured.insert(GGML_TYPE_Q2_K);
        out.deltas[GGML_TYPE_Q2_K] = std::move(m);
        return true;
    }

    // Build sparse skeleton over smooth ladder: always include front & back, plus closest smooth rungs
    // near 3.44 bpw (Q3_K/IQ3_S) and 2.50 bpw (IQ2_S). Works cleanly on any custom ladder.
    std::vector<size_t> skel_idxs;
    skel_idxs.push_back(0);
    const double target_bpws[2] = { 3.44, 2.50 };
    for (double tb : target_bpws) {
        size_t best_i = smooth.size();
        double best_d = 0.45;
        for (size_t i = 1; i + 1 < smooth.size(); ++i) {
            const double d = std::abs(quant_advisor_type_bpw(smooth[i]) - tb);
            if (d < best_d) {
                best_d = d;
                best_i = i;
            }
        }
        if (best_i < smooth.size() && std::find(skel_idxs.begin(), skel_idxs.end(), best_i) == skel_idxs.end()) {
            skel_idxs.push_back(best_i);
        }
    }
    if (smooth.size() > 1) {
        skel_idxs.push_back(smooth.size() - 1);
    }
    std::sort(skel_idxs.begin(), skel_idxs.end());
    skel_idxs.erase(std::unique(skel_idxs.begin(), skel_idxs.end()), skel_idxs.end());

    std::map<ggml_type, quant_advisor_metrics> measured_map;
    auto probe_one = [&](ggml_type q) -> bool {
        if (measured_map.find(q) != measured_map.end()) {
            return true;
        }
        quant_advisor_metrics m;
        if (!probe_fn(q, m, err)) {
            return false;
        }
        measured_map[q] = std::move(m);
        out.measured.insert(q);
        return true;
    };

    // Shift raw negative noise floor (e.g. single bistable router-flip token in anchor) to >= 0
    // purely for online curvature & slope decisions (emitted deltas remain raw for per-corpus PAVA).
    auto clean_y = [&](ggml_type q) -> double {
        double min_v = 0.0;
        for (const auto & [_, mm] : measured_map) {
            min_v = std::min(min_v, mm.overall.mean_kld);
        }
        const double sh = -min_v;
        const auto it = measured_map.find(q);
        return it != measured_map.end() ? std::max(0.0, it->second.overall.mean_kld + sh) : 0.0;
    };

    std::function<bool(size_t, size_t)> bisect_interval = [&](size_t i0, size_t i1) -> bool {
        if (i1 <= i0 + 1) {
            return true;
        }
        const ggml_type t0 = smooth[i0];
        const ggml_type t1 = smooth[i1];
        const double b0 = quant_advisor_type_bpw(t0);
        const double b1 = quant_advisor_type_bpw(t1);
        const double y0 = clean_y(t0);
        const double y1 = clean_y(t1);
        double max_gap = 0.0;
        for (size_t k = i0 + 1; k < i1; ++k) {
            const double bk   = quant_advisor_type_bpw(smooth[k]);
            const double wlin = std::abs(b0 - b1) < 1e-12 ? 1.0 : (b0 - bk) / (b0 - b1);
            const double wrd  = quant_advisor_rd_weight(bk, b0, b1, cfg.rd_alpha);
            const double ylin = y0 + wlin * (y1 - y0);
            const double yrd  = y0 + wrd  * (y1 - y0);
            max_gap = std::max(max_gap, std::abs(ylin - yrd));
        }
        if (max_gap > cfg.bisect_tol) {
            const size_t mid = (i0 + i1) / 2;
            if (!probe_one(smooth[mid])) {
                return false;
            }
            if (!bisect_interval(i0, mid)) {
                return false;
            }
            if (!bisect_interval(mid, i1)) {
                return false;
            }
        }
        return true;
    };

    auto clean_y_for = [&](ggml_type q, const std::string & corpus) -> double {
        auto raw_v = [&](const quant_advisor_metrics & mm) -> double {
            if (corpus.empty()) {
                return mm.overall.mean_kld;
            }
            const auto cit = mm.by_corpus.find(corpus);
            return cit != mm.by_corpus.end() ? cit->second.mean_kld : mm.overall.mean_kld;
        };
        double min_v = 0.0;
        for (const auto & [_, mm] : measured_map) {
            min_v = std::min(min_v, raw_v(mm));
        }
        const double sh = -min_v;
        const auto it = measured_map.find(q);
        return it != measured_map.end() ? std::max(0.0, raw_v(it->second) + sh) : 0.0;
    };

    auto eval_clean_curve_for = [&](size_t idx_end, const std::string & corpus) -> std::vector<double> {
        std::vector<size_t> m_idxs;
        for (size_t i = 0; i <= idx_end; ++i) {
            if (measured_map.find(smooth[i]) != measured_map.end()) {
                m_idxs.push_back(i);
            }
        }
        std::vector<double> est(idx_end + 1, 0.0);
        for (size_t i = 0; i <= idx_end; ++i) {
            if (measured_map.find(smooth[i]) != measured_map.end()) {
                est[i] = clean_y_for(smooth[i], corpus);
            } else {
                size_t lo_i = m_idxs.front();
                size_t hi_i = m_idxs.back();
                for (size_t mi : m_idxs) {
                    if (mi < i) { lo_i = mi; }
                    if (mi > i) { hi_i = mi; break; }
                }
                const double w = quant_advisor_rd_weight(
                    quant_advisor_type_bpw(smooth[i]),
                    quant_advisor_type_bpw(smooth[lo_i]),
                    quant_advisor_type_bpw(smooth[hi_i]),
                    cfg.rd_alpha);
                est[i] = clean_y_for(smooth[lo_i], corpus) + w * (clean_y_for(smooth[hi_i], corpus) - clean_y_for(smooth[lo_i], corpus));
            }
        }
        return est;
    };

    const double eff_total = std::max(total_model_bytes, 1.0);
    const double eff_abpw  = std::max(anchor_bpw, 1.0);

    // Step 0: probe top smooth rung (e.g. Q6_K).
    // Never early-stop on the anchor -> Q6_K step alone: on deep MoE/DSA/looped models,
    // any perturbation off the bit-exact anchor trajectory can flip discrete router/top-k
    // choices and add a constant butterfly floor at Q6_K even with zero perplexity loss.
    // Consecutive-rung slope checks starting at skel_idxs[1] (Q6_K -> Q3_K) cancel that
    // floor and measure genuine quantization degradation.
    if (!probe_one(smooth[skel_idxs[0]])) {
        return false;
    }
    size_t reached_idx = skel_idxs[0];
    bool stopped = false;

    std::vector<std::string> domain_keys;
    for (const auto & [clab, _] : measured_map[smooth[skel_idxs[0]]].by_corpus) {
        domain_keys.push_back(clab);
    }

    // Walk remaining skeleton rungs: bisect [prev, curr] FIRST, then check local consecutive-rung slopes.
    // Multi-domain early-stop rule: require EVERY domain's slope to exceed max_slope (min across domains)
    // so a single high-entropy/noisy domain (e.g. poetry) never starves resilient domains (e.g. code/reasoning).
    for (size_t si = 1; si < skel_idxs.size() && !stopped; ++si) {
        const size_t prev_idx = skel_idxs[si - 1];
        const size_t curr_idx = skel_idxs[si];
        if (!probe_one(smooth[curr_idx])) {
            return false;
        }
        if (!bisect_interval(prev_idx, curr_idx)) {
            return false;
        }
        reached_idx = curr_idx;
        std::vector<std::vector<double>> domain_curves;
        if (!domain_keys.empty()) {
            domain_curves.reserve(domain_keys.size());
            for (const auto & clab : domain_keys) {
                domain_curves.push_back(eval_clean_curve_for(curr_idx, clab));
            }
        } else {
            domain_curves.push_back(eval_clean_curve_for(curr_idx, ""));
        }
        for (size_t j = prev_idx + 1; j <= curr_idx; ++j) {
            const double b_cur = quant_advisor_type_bpw(smooth[j]);
            // Use a minimum 0.30 bpw finite-difference baseline so near-identical bpw pairs
            // (e.g. q4_K=4.58 vs iq4_nl=4.50, or iq2_s=2.50 vs iq2_xs=2.31) don't amplify tiny KLD noise.
            size_t p = j - 1;
            while (p > prev_idx && (quant_advisor_type_bpw(smooth[p]) - b_cur) < 0.30) {
                --p;
            }
            const double b_prev = quant_advisor_type_bpw(smooth[p]);
            const double dbf    = (group_ref_bytes * std::max(0.0, b_prev - b_cur) / eff_abpw) / eff_total;
            if (dbf > 0.0) {
                double min_dk    = std::numeric_limits<double>::infinity();
                double min_slope = std::numeric_limits<double>::infinity();
                for (const auto & est : domain_curves) {
                    const double dk = est[j] - est[p];
                    min_dk    = std::min(min_dk, dk);
                    min_slope = std::min(min_slope, dk / dbf);
                }
                if (min_dk >= cfg.min_dkld && min_slope > cfg.max_slope) {
                    stopped = true;
                    out.stop_type = smooth[j];
                    break;
                }
            }
        }
    }

    // Floor anchor: if early-stop halted before the lowest rung, probe ONLY smooth.back() (no bisection below stop)
    // so every skipped low-bpw rung stays strictly bracket-interpolated (zero unbounded extrapolation).
    size_t fill_end = reached_idx;
    if (reached_idx + 1 < smooth.size() && cfg.floor_anchor) {
        if (!probe_one(smooth.back())) {
            return false;
        }
        fill_end = smooth.size() - 1;
    }

    // Populate out.deltas for all smooth rungs [0 .. fill_end]
    std::vector<size_t> final_m_idxs;
    for (size_t i = 0; i <= fill_end; ++i) {
        if (measured_map.find(smooth[i]) != measured_map.end()) {
            final_m_idxs.push_back(i);
        }
    }
    for (size_t i = 0; i <= fill_end; ++i) {
        const ggml_type q = smooth[i];
        const auto it = measured_map.find(q);
        if (it != measured_map.end()) {
            out.deltas[q] = it->second;
        } else {
            size_t lo_i = final_m_idxs.front();
            size_t hi_i = final_m_idxs.back();
            for (size_t mi : final_m_idxs) {
                if (mi < i) { lo_i = mi; }
                if (mi > i) { hi_i = mi; break; }
            }
            const ggml_type t0 = smooth[lo_i];
            const ggml_type t1 = smooth[hi_i];
            const double w = quant_advisor_rd_weight(
                quant_advisor_type_bpw(q),
                quant_advisor_type_bpw(t0),
                quant_advisor_type_bpw(t1),
                cfg.rd_alpha);
            out.deltas[q] = quant_advisor_interp_metrics(measured_map[t0], measured_map[t1], w);
        }
    }

    // Direct Q2_K measurement whenever the filled range extends to/below Q2_K bpw
    if (has_q2k && quant_advisor_type_bpw(smooth[fill_end]) <= quant_advisor_type_bpw(GGML_TYPE_Q2_K) + 0.05) {
        if (!probe_one(GGML_TYPE_Q2_K)) {
            return false;
        }
        out.deltas[GGML_TYPE_Q2_K] = measured_map[GGML_TYPE_Q2_K];
    }

    return true;
}

void quant_advisor_split_joint_ffn(
        const std::map<ggml_type, quant_advisor_metrics> & joint_deltas,
        ggml_type split_hi,
        const quant_advisor_metrics & gu_delta_hi,
        ggml_type split_lo,
        const quant_advisor_metrics & gu_delta_lo,
        std::map<ggml_type, quant_advisor_metrics> & out_gu_deltas,
        std::map<ggml_type, quant_advisor_metrics> & out_dn_deltas) {
    out_gu_deltas.clear();
    out_dn_deltas.clear();

    auto sub_delta = [](const quant_advisor_metrics & j, const quant_advisor_metrics & gu) {
        auto sub_cm = [](const quant_advisor_corpus_metrics & x, const quant_advisor_corpus_metrics & y) {
            quant_advisor_corpus_metrics r = x;
            r.mean_kld  = x.mean_kld  - y.mean_kld;
            r.p95_kld   = x.p95_kld   - y.p95_kld;
            r.max_kld   = x.max_kld   - y.max_kld;
            r.top1_drop = x.top1_drop - y.top1_drop;
            r.top5_drop = x.top5_drop - y.top5_drop;
            r.kld_se    = x.kld_se;
            r.delta_ppl = x.delta_ppl - y.delta_ppl;
            r.cand_ppl  = r.ref_ppl + r.delta_ppl;
            return r;
        };
        quant_advisor_metrics d;
        d.overall = sub_cm(j.overall, gu.overall);
        for (const auto & [c, x] : j.by_corpus) {
            const auto it = gu.by_corpus.find(c);
            d.by_corpus[c] = it != gu.by_corpus.end() ? sub_cm(x, it->second) : x;
        }
        return d;
    };

    auto compute_share = [](const quant_advisor_metrics & j,
                            const quant_advisor_metrics & gu,
                            double & ov_share,
                            std::map<std::string, double> & corp_share) {
        auto ratio = [](double k_gu, double k_joint, double fallback) {
            const double g = std::max(0.0, k_gu);
            const double d = std::max(0.0, k_joint - k_gu);
            if (g + d <= 1e-5) {
                return fallback;
            }
            return std::clamp(g / (g + d), 0.25, 0.85);
        };
        ov_share = ratio(gu.overall.mean_kld, j.overall.mean_kld, 0.65);
        corp_share.clear();
        for (const auto & [c, mj] : j.by_corpus) {
            const auto it = gu.by_corpus.find(c);
            const double k_gu = it != gu.by_corpus.end() ? it->second.mean_kld : 0.0;
            corp_share[c] = ratio(k_gu, mj.mean_kld, ov_share);
        }
    };

    double ov1 = 0.65, ov2 = 0.65;
    std::map<std::string, double> cp1, cp2;
    const auto it_hi = joint_deltas.find(split_hi);
    const auto it_lo = joint_deltas.find(split_lo);
    if (it_hi != joint_deltas.end()) {
        compute_share(it_hi->second, gu_delta_hi, ov1, cp1);
    }
    if (it_lo != joint_deltas.end()) {
        compute_share(it_lo->second, gu_delta_lo, ov2, cp2);
    } else {
        ov2 = ov1;
        cp2 = cp1;
    }
    const double b1 = quant_advisor_type_bpw(split_hi);
    const double b2 = quant_advisor_type_bpw(split_lo);

    for (const auto & [q, jd] : joint_deltas) {
        if (q == split_hi) {
            out_gu_deltas[q] = gu_delta_hi;
            out_dn_deltas[q] = sub_delta(jd, gu_delta_hi);
        } else if (q == split_lo) {
            out_gu_deltas[q] = gu_delta_lo;
            out_dn_deltas[q] = sub_delta(jd, gu_delta_lo);
        } else {
            const double bq   = quant_advisor_type_bpw(q);
            const double frac = (std::abs(b1 - b2) < 1e-12) ? 0.0 : std::clamp((b1 - bq) / (b1 - b2), 0.0, 1.0);
            const double sov  = ov1 + frac * (ov2 - ov1);
            std::map<std::string, double> scp_gu, scp_dn;
            for (const auto & [c, _] : jd.by_corpus) {
                const double s1 = cp1.count(c) ? cp1[c] : ov1;
                const double s2 = cp2.count(c) ? cp2[c] : ov2;
                const double sc = s1 + frac * (s2 - s1);
                scp_gu[c] = sc;
                scp_dn[c] = 1.0 - sc;
            }
            out_gu_deltas[q] = quant_advisor_scale_metrics(jd, sov, scp_gu);
            out_dn_deltas[q] = quant_advisor_scale_metrics(jd, 1.0 - sov, scp_dn);
        }
    }
}

std::vector<quant_advisor_corpus_file> quant_advisor_parse_corpora(const std::string & spec, int default_chunks) {
    std::vector<quant_advisor_corpus_file> out;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        while (!item.empty() && std::isspace((unsigned char) item.front())) { item.erase(item.begin()); }
        while (!item.empty() && std::isspace((unsigned char) item.back()))  { item.pop_back(); }
        if (item.empty()) {
            continue;
        }
        quant_advisor_corpus_file cf;
        cf.n_chunks = default_chunks;
        std::string rest = item;
        const size_t eq = item.find('=');
        if (eq != std::string::npos) {
            cf.label = item.substr(0, eq);
            rest     = item.substr(eq + 1);
        }
        const size_t colon = rest.rfind(':');
        if (colon != std::string::npos && colon > 1) {
            const std::string cs = rest.substr(colon + 1);
            try {
                size_t idx = 0;
                const int nc = std::stoi(cs, &idx);
                if (idx == cs.size() && nc > 0) {
                    cf.n_chunks = nc;
                    rest        = rest.substr(0, colon);
                }
            } catch (...) {}
        }
        cf.path = rest;
        if (cf.label.empty()) {
            cf.label = std::filesystem::path(cf.path).stem().string();
        }
        out.push_back(std::move(cf));
    }
    return out;
}

bool quant_advisor_save_ref_logits(const std::vector<quant_advisor_ref_corpus> & ref_corpora,
                                   const std::string & path,
                                   std::string & err) {
    const std::string tmp = path + ".tmp";
    std::ofstream fout(tmp, std::ios::binary | std::ios::trunc);
    if (!fout) {
        err = "cannot open ref logits file for write: " + tmp;
        return false;
    }
    const char magic[8] = { 'Q', 'A', 'R', 'F', 'L', 'O', 'G', '1' };
    const uint32_t version = 1;
    const uint32_t n_corp  = (uint32_t) ref_corpora.size();
    fout.write(magic, 8);
    fout.write(reinterpret_cast<const char *>(&version), sizeof(version));
    fout.write(reinterpret_cast<const char *>(&n_corp), sizeof(n_corp));

    for (const auto & rc : ref_corpora) {
        const uint32_t lbl_len = (uint32_t) rc.label.size();
        fout.write(reinterpret_cast<const char *>(&lbl_len), sizeof(lbl_len));
        if (lbl_len > 0) {
            fout.write(rc.label.data(), lbl_len);
        }
        fout.write(reinterpret_cast<const char *>(&rc.n_ctx), sizeof(rc.n_ctx));
        fout.write(reinterpret_cast<const char *>(&rc.n_chunks), sizeof(rc.n_chunks));
        fout.write(reinterpret_cast<const char *>(&rc.first_tok), sizeof(rc.first_tok));
        fout.write(reinterpret_cast<const char *>(&rc.n_scored), sizeof(rc.n_scored));
        fout.write(reinterpret_cast<const char *>(&rc.n_vocab), sizeof(rc.n_vocab));

        const uint64_t n_tok  = rc.tokens.size();
        const uint64_t n_logp = rc.base_logp.size();
        const uint64_t n_top1 = rc.ref_top1.size();
        fout.write(reinterpret_cast<const char *>(&n_tok), sizeof(n_tok));
        if (n_tok > 0) {
            fout.write(reinterpret_cast<const char *>(rc.tokens.data()), (std::streamsize) (n_tok * sizeof(llama_token)));
        }
        fout.write(reinterpret_cast<const char *>(&n_logp), sizeof(n_logp));
        if (n_logp > 0) {
            fout.write(reinterpret_cast<const char *>(rc.base_logp.data()), (std::streamsize) (n_logp * sizeof(uint16_t)));
        }
        fout.write(reinterpret_cast<const char *>(&n_top1), sizeof(n_top1));
        if (n_top1 > 0) {
            fout.write(reinterpret_cast<const char *>(rc.ref_top1.data()), (std::streamsize) (n_top1 * sizeof(int32_t)));
        }
    }
    fout.flush();
    if (!fout.good()) {
        err = "write error saving ref logits to " + tmp;
        return false;
    }
    fout.close();
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        err = "failed renaming ref logits file to " + path + ": " + ec.message();
        return false;
    }
    LOG_INF("%s: saved %zu reference corpora to %s\n", __func__, ref_corpora.size(), path.c_str());
    return true;
}

bool quant_advisor_load_ref_logits(const std::string & path,
                                   std::vector<quant_advisor_ref_corpus> & ref_corpora,
                                   std::string & err) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        err = "cannot open ref logits file: " + path;
        return false;
    }
    char magic[8] = {};
    uint32_t version = 0, n_corp = 0;
    fin.read(magic, 8);
    fin.read(reinterpret_cast<char *>(&version), sizeof(version));
    fin.read(reinterpret_cast<char *>(&n_corp), sizeof(n_corp));
    if (!fin.good() || std::memcmp(magic, "QARFLOG1", 8) != 0 || version != 1) {
        err = "invalid or unsupported ref logits file: " + path;
        return false;
    }

    ref_corpora.clear();
    ref_corpora.reserve(n_corp);
    for (uint32_t i = 0; i < n_corp; ++i) {
        quant_advisor_ref_corpus rc;
        uint32_t lbl_len = 0;
        fin.read(reinterpret_cast<char *>(&lbl_len), sizeof(lbl_len));
        if (!fin.good() || lbl_len > 4096) {
            err = "corrupt label length in ref logits file: " + path;
            return false;
        }
        rc.label.resize(lbl_len);
        if (lbl_len > 0) {
            fin.read(rc.label.data(), lbl_len);
        }
        fin.read(reinterpret_cast<char *>(&rc.n_ctx), sizeof(rc.n_ctx));
        fin.read(reinterpret_cast<char *>(&rc.n_chunks), sizeof(rc.n_chunks));
        fin.read(reinterpret_cast<char *>(&rc.first_tok), sizeof(rc.first_tok));
        fin.read(reinterpret_cast<char *>(&rc.n_scored), sizeof(rc.n_scored));
        fin.read(reinterpret_cast<char *>(&rc.n_vocab), sizeof(rc.n_vocab));

        uint64_t n_tok = 0, n_logp = 0, n_top1 = 0;
        fin.read(reinterpret_cast<char *>(&n_tok), sizeof(n_tok));
        rc.tokens.resize((size_t) n_tok);
        if (n_tok > 0) {
            fin.read(reinterpret_cast<char *>(rc.tokens.data()), (std::streamsize) (n_tok * sizeof(llama_token)));
        }
        fin.read(reinterpret_cast<char *>(&n_logp), sizeof(n_logp));
        rc.base_logp.resize((size_t) n_logp);
        if (n_logp > 0) {
            fin.read(reinterpret_cast<char *>(rc.base_logp.data()), (std::streamsize) (n_logp * sizeof(uint16_t)));
        }
        fin.read(reinterpret_cast<char *>(&n_top1), sizeof(n_top1));
        rc.ref_top1.resize((size_t) n_top1);
        if (n_top1 > 0) {
            fin.read(reinterpret_cast<char *>(rc.ref_top1.data()), (std::streamsize) (n_top1 * sizeof(int32_t)));
        }
        if (!fin.good()) {
            err = "truncated ref logits file: " + path;
            return false;
        }
        ref_corpora.push_back(std::move(rc));
    }
    LOG_INF("%s: loaded %zu reference corpora from %s\n", __func__, ref_corpora.size(), path.c_str());
    return true;
}

quant_advisor_eval_session::~quant_advisor_eval_session() {
    if (ctx) {
        llama_free(ctx);
        ctx = nullptr;
    }
    active_guard.discard_for_teardown();
    if (stream_model) {
        stream_model->close();
        stream_model.reset();
        model = nullptr;
    } else if (model) {
        llama_model_free(model);
        model = nullptr;
    }
}

bool quant_advisor_eval_session::rebuild_context(ggml_type type_k, ggml_type type_v, std::string & err) {
    if (ctx) {
        llama_free(ctx);
        ctx = nullptr;
    }
    cparams.type_k = type_k;
    cparams.type_v = type_v;
    if (stream_model) {
        stream_model->attach_eval_callback(cparams);
    }
    ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        err = "failed to create llama_context";
        return false;
    }
    return true;
}

namespace {

bool build_tensor_buft_overrides(const std::vector<std::string> & specs,
                                 std::vector<std::string> & owned_patterns,
                                 std::vector<llama_model_tensor_buft_override> & out,
                                 std::string & err) {
    owned_patterns.clear();
    out.clear();
    if (specs.empty()) {
        return true;
    }

    std::map<std::string, ggml_backend_buffer_type_t> bufts;
    bufts["CPU"] = ggml_backend_cpu_buffer_type();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_buffer_type_t bt = ggml_backend_dev_buffer_type(dev);
        if (bt) {
            bufts[ggml_backend_buft_name(bt)] = bt;
        }
    }

    std::vector<std::pair<std::string, ggml_backend_buffer_type_t>> parsed;
    for (const auto & spec : specs) {
        std::stringstream ss(spec);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (item.empty()) { continue; }
            const size_t eq = item.rfind('=');
            if (eq == std::string::npos || eq == 0 || eq + 1 >= item.size()) {
                err = "invalid -ot/--override-tensor entry (expected pattern=BUFT): " + item;
                return false;
            }
            const std::string pat   = item.substr(0, eq);
            const std::string bname = item.substr(eq + 1);
            const auto it = bufts.find(bname);
            if (it == bufts.end()) {
                err = "unknown buffer type in -ot/--override-tensor: " + bname;
                return false;
            }
            parsed.emplace_back(pat, it->second);
        }
    }

    owned_patterns.reserve(parsed.size());
    out.reserve(parsed.size() + 1);
    for (const auto & [pat, bt] : parsed) {
        owned_patterns.push_back(pat);
        out.push_back({ owned_patterns.back().c_str(), bt });
    }
    out.push_back({ nullptr, nullptr });
    return true;
}

} // namespace

bool quant_advisor_eval_session::init(const std::string & work_model_path,
                                      const std::string & source_gguf_path,
                                      const std::string & ref_model_path,
                                      const std::vector<quant_advisor_imatrix_source> & imatrix_sources,
                                      const std::vector<quant_advisor_corpus_file> & corpora,
                                      int32_t n_ctx,
                                      int32_t n_batch,
                                      int32_t n_gpu_layers,
                                      int     n_threads_in,
                                      std::string & err,
                                      const quant_advisor_source_options & source_opts,
                                      bool parse_special,
                                      const std::string & save_ref_logits_path,
                                      const std::string & load_ref_logits_path,
                                      const std::vector<std::string> & tensor_buft_overrides,
                                      bool skip_determinism_check,
                                      int  pack_chunks,
                                      bool op_offload,
                                      int  n_quant_threads_in,
                                      const std::string & work_model_type,
                                      bool load_mtp,
                                      llama_split_mode split_mode) {
    // Disable CUDA graphs during hot-swap probing so backend_sched re-selects kernels cleanly
#ifndef _WIN32
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    // Avoid wasted multi-copy pipeline-parallel sched_reserve failures during packed multi-GPU probing
    if (pack_chunks != 1) {
        setenv("LLAMA_NO_PIPELINE_PARALLEL", "1", 0);
    }
#endif
    ggml_backend_load_all();

    const int eff_cpus = detect_effective_cpus();
    // On GPU-offloaded runs, cap default eval CPU threads to <=8 to prevent massive OpenMP/ggml-cpu
    // barrier convoying across tiny fallback ops inside CFS-throttled containers (e.g. 192 host cores -> 61 quota).
    const int default_eval_t  = (n_gpu_layers != 0) ? std::min(eff_cpus, 8) : std::max(1, eff_cpus - 1);
    const int default_quant_t = std::min(eff_cpus, 32);
    n_threads         = n_threads_in > 0 ? n_threads_in : default_eval_t;
    n_quant_threads   = n_quant_threads_in > 0 ? n_quant_threads_in : default_quant_t;
    active_pack       = 1;
    seq_batch         = std::max(n_batch, 64);

    if (!source_gguf_path.empty()) {
        if (!source.open(source_gguf_path, err, source_opts)) {
            return false;
        }
    }

    if (!imatrix_sources.empty()) {
        if (!quant_advisor_blend_imatrix(imatrix_sources, imatrix, err)) {
            return false;
        }
        has_imatrix = true;
    }

    std::vector<std::string> owned_ot_patterns;
    std::vector<llama_model_tensor_buft_override> ot_entries;
    if (!build_tensor_buft_overrides(tensor_buft_overrides, owned_ot_patterns, ot_entries, err)) {
        return false;
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers       = n_gpu_layers;
    mparams.split_mode         = split_mode;
    mparams.load_mtp           = load_mtp;
    if (!ot_entries.empty()) {
        mparams.tensor_buft_overrides = ot_entries.data();
    }

    int32_t eff_ctx = std::max(n_ctx, 64);

    if (!load_ref_logits_path.empty()) {
        // Fast path: load pre-computed reference logits from disk (never loads ref_model!)
        if (!quant_advisor_load_ref_logits(load_ref_logits_path, ref_corpora, err)) {
            return false;
        }
        bool uniform_ctx = !ref_corpora.empty();
        int  total_chunks = 0;
        for (const auto & rc : ref_corpora) {
            eff_ctx = std::max(eff_ctx, rc.n_ctx);
            total_chunks += rc.n_chunks;
            if (rc.n_ctx != ref_corpora.front().n_ctx) {
                uniform_ctx = false;
            }
        }
        seq_batch = std::min(n_batch, eff_ctx);
        if (std::filesystem::is_directory(work_model_path)) {
            if (!source.is_safetensors && source.tensors.empty()) {
                if (!source.open(work_model_path, err, source_opts)) {
                    return false;
                }
            }
            stream_model = std::make_unique<quant_advisor_stream_model>();
            quant_advisor_stream_options sopts;
            sopts.source_path           = work_model_path;
            sopts.baseline_type         = work_model_type.empty() ? "auto" : work_model_type;
            sopts.n_gpu_layers          = n_gpu_layers;
            sopts.split_mode            = split_mode;
            sopts.n_quant_threads       = n_quant_threads;
            sopts.load_mtp              = load_mtp;
            sopts.tensor_buft_overrides = tensor_buft_overrides;
            sopts.source_opts           = source_opts;
            sopts.imatrix               = has_imatrix ? &imatrix : nullptr;
            if (!stream_model->load(sopts, source, err)) {
                stream_model.reset();
                return false;
            }
            model = stream_model->model;
            active_guard.replace_owned_buffer = [sm = stream_model.get()](ggml_backend_buffer_t old_b, ggml_backend_buffer_t new_b) {
                return sm->replace_standalone_buffer(old_b, new_b);
            };
        } else {
            model = llama_model_load_from_file(work_model_path.c_str(), mparams);
            if (!model) {
                err = "failed to load working model: " + work_model_path;
                return false;
            }
        }
        const int32_t model_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        for (const auto & rc : ref_corpora) {
            if (rc.n_vocab != model_vocab) {
                err = "ref logits vocab mismatch for corpus '" + rc.label + "' (" +
                      std::to_string(rc.n_vocab) + " vs model " + std::to_string(model_vocab) + ")";
                return false;
            }
        }

        // Size pack_chunks AFTER model load so auto mode uses true post-load free VRAM across GPUs
        if (uniform_ctx && total_chunks > 1) {
            if (pack_chunks <= 0) {
                active_pack = compute_auto_pack_chunks(eff_ctx, model_vocab, total_chunks, /*need_all_logits=*/true);
            } else if (pack_chunks > 1) {
                active_pack = std::min(pack_chunks, total_chunks);
            }
        }

        // Build context with automatic pack halving on OOM so aggressive/auto pack_chunks never crashes
        bool ctx_ok = false;
        while (active_pack >= 1) {
            cparams                       = llama_context_default_params();
            cparams.n_ctx                 = (uint32_t) (eff_ctx * active_pack);
            cparams.n_batch               = (uint32_t) (seq_batch * active_pack);
            cparams.n_ubatch              = cparams.n_batch;
            cparams.n_seq_max             = (uint32_t) active_pack;
            cparams.n_outputs_max         = 0;
            cparams.n_outputs_max_per_seq = 0;
            cparams.n_threads             = n_threads;
            cparams.n_threads_batch       = n_threads;
            cparams.op_offload            = op_offload;
            cparams.flash_attn_type       = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cparams.type_k                = GGML_TYPE_F16;
            cparams.type_v                = GGML_TYPE_F16;
            if (rebuild_context(GGML_TYPE_F16, GGML_TYPE_F16, err)) {
                ctx_ok = true;
                break;
            }
            if (active_pack == 1) {
                break;
            }
            LOG_WRN("%s: eval context init failed at pack_chunks=%d (n_batch=%u); retrying with pack_chunks=%d\n",
                __func__, active_pack, cparams.n_batch, active_pack / 2);
            active_pack /= 2;
        }
        if (!ctx_ok) {
            return false;
        }
        LOG_INF("%s: eval session configured (pack_chunks=%d/%d, n_ctx=%u, n_batch=%u, op_offload=%d, split=%s, t_eval=%d, t_quant=%d, eff_cpus=%d)\n",
            __func__, active_pack, total_chunks, cparams.n_ctx, cparams.n_batch, op_offload ? 1 : 0,
            split_mode == LLAMA_SPLIT_MODE_ROW ? "row" : "layer", n_threads, n_quant_threads, eff_cpus);
    } else {
        const std::string actual_ref = ref_model_path.empty() ? work_model_path : ref_model_path;
        const bool same_model = (actual_ref == work_model_path);

        cparams                 = llama_context_default_params();
        cparams.n_ctx           = (uint32_t) eff_ctx;
        cparams.n_batch         = (uint32_t) std::min(n_batch, eff_ctx);
        cparams.n_ubatch        = cparams.n_batch;
        cparams.n_threads       = n_threads;
        cparams.n_threads_batch = n_threads;
        cparams.op_offload      = op_offload;
        cparams.type_k          = GGML_TYPE_F16;
        cparams.type_v          = GGML_TYPE_F16;

        // 1. Load reference model & capture baseline log-probabilities for every corpus
        llama_model * ref_model = llama_model_load_from_file(actual_ref.c_str(), mparams);
        if (!ref_model) {
            err = "failed to load reference model: " + actual_ref;
            return false;
        }
        llama_context * ref_ctx = llama_init_from_model(ref_model, cparams);
        if (!ref_ctx) {
            llama_model_free(ref_model);
            err = "failed to create reference context";
            return false;
        }

        const llama_vocab * vocab = llama_model_get_vocab(ref_model);
        const int32_t n_vocab     = llama_vocab_n_tokens(vocab);

        ref_corpora.clear();
        for (const auto & cf : corpora) {
            const std::string text = read_text_file(cf.path, err);
            if (!err.empty()) {
                llama_free(ref_ctx);
                llama_model_free(ref_model);
                return false;
            }
            std::vector<llama_token> toks = common_tokenize(ref_ctx, text, true, parse_special);
            const int32_t avail_chunks = (int32_t) (toks.size() / (size_t) eff_ctx);
            const int32_t use_chunks   = std::min(cf.n_chunks, avail_chunks);
            if (use_chunks < 1) {
                llama_free(ref_ctx);
                llama_model_free(ref_model);
                err = "corpus '" + cf.label + "' has too few tokens (" + std::to_string(toks.size()) + ") for n_ctx=" + std::to_string(eff_ctx);
                return false;
            }
            toks.resize((size_t) use_chunks * (size_t) eff_ctx);

            quant_advisor_ref_corpus rc;
            rc.label     = cf.label;
            rc.n_ctx     = eff_ctx;
            rc.n_chunks  = use_chunks;
            rc.first_tok = eff_ctx / 2;
            rc.n_scored  = eff_ctx - 1 - rc.first_tok;
            rc.n_vocab   = n_vocab;
            rc.tokens    = std::move(toks);
            rc.base_logp.resize((size_t) rc.n_chunks * (size_t) rc.n_scored * (size_t) n_vocab);
            rc.ref_top1.resize((size_t) rc.n_chunks * (size_t) rc.n_scored);

            LOG_INF("%s: capturing reference logits for corpus '%s' (%d chunks x %d tokens, parse_special=%d)\n",
                __func__, rc.label.c_str(), rc.n_chunks, rc.n_ctx, parse_special ? 1 : 0);

            const bool ok = decode_corpus_chunks(ref_ctx, rc.tokens, rc.n_ctx, rc.n_chunks, rc.first_tok,
                [&](int32_t c, const float * logits) {
                    parallel_for_n(rc.n_scored, n_threads, [&](int i) {
                        const size_t idx = (size_t) c * (size_t) rc.n_scored + (size_t) i;
                        rc.ref_top1[idx] = compute_log_softmax_fp16(
                            n_vocab,
                            logits + (size_t) i * (size_t) n_vocab,
                            rc.base_logp.data() + idx * (size_t) n_vocab);
                    });
                }, err);
            if (!ok) {
                llama_free(ref_ctx);
                llama_model_free(ref_model);
                return false;
            }
            ref_corpora.push_back(std::move(rc));
        }

        if (!save_ref_logits_path.empty()) {
            if (!quant_advisor_save_ref_logits(ref_corpora, save_ref_logits_path, err)) {
                llama_free(ref_ctx);
                llama_model_free(ref_model);
                return false;
            }
        }

        if (same_model) {
            model = ref_model;
            ctx   = ref_ctx;
        } else {
            llama_free(ref_ctx);
            llama_model_free(ref_model);
            model = llama_model_load_from_file(work_model_path.c_str(), mparams);
            if (!model) {
                err = "failed to load working model: " + work_model_path;
                return false;
            }
            if (!rebuild_context(GGML_TYPE_F16, GGML_TYPE_F16, err)) {
                return false;
            }
        }
    }

    // Determinism sanity check (two unmodified passes must match within tiny tolerance)
    if (!skip_determinism_check) {
        quant_advisor_metrics m1, m2;
        if (!evaluate_current(m1, err) || !evaluate_current(m2, err)) {
            return false;
        }
        if (std::abs(m1.overall.mean_kld - m2.overall.mean_kld) > 1e-6) {
            LOG_WRN("%s: non-deterministic backend floor (%.6e vs %.6e)\n", __func__, m1.overall.mean_kld, m2.overall.mean_kld);
        } else {
            LOG_INF("%s: verified deterministic eval floor (mean_kld=%.6e, top1_drop=%.4f)\n",
                __func__, m1.overall.mean_kld, m1.overall.top1_drop);
        }
    }
    return true;
}

bool quant_advisor_eval_session::init_from_loaded(std::unique_ptr<quant_advisor_stream_model> loaded_stream,
                                                  const std::string & source_path,
                                                  const quant_advisor_source_options & source_opts,
                                                  quant_advisor_blended_imatrix && blended_imat,
                                                  bool has_imat,
                                                  std::vector<quant_advisor_ref_corpus> && captured_refs,
                                                  int32_t n_ctx,
                                                  int32_t n_batch,
                                                  int     n_threads_in,
                                                  int     n_quant_threads_in,
                                                  int     pack_chunks,
                                                  bool    op_offload,
                                                  llama_split_mode split_mode,
                                                  std::string & err) {
#ifndef _WIN32
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    if (pack_chunks != 1) {
        setenv("LLAMA_NO_PIPELINE_PARALLEL", "1", 0);
    }
#endif
    if (!loaded_stream || !loaded_stream->model) {
        err = "init_from_loaded: loaded_stream has no model";
        return false;
    }
    const int eff_cpus = detect_effective_cpus();
    n_threads       = n_threads_in > 0 ? n_threads_in : std::min(eff_cpus, 8);
    n_quant_threads = n_quant_threads_in > 0 ? n_quant_threads_in : std::min(eff_cpus, 32);

    if (!source_path.empty()) {
        if (!source.open(source_path, err, source_opts)) {
            return false;
        }
    }
    imatrix     = std::move(blended_imat);
    has_imatrix = has_imat;
    ref_corpora = std::move(captured_refs);
    stream_model = std::move(loaded_stream);
    if (!source_path.empty()) {
        stream_model->src_ref = &source;
    }
    model        = stream_model->model;
    active_guard.replace_owned_buffer = [sm = stream_model.get()](ggml_backend_buffer_t old_buf, ggml_backend_buffer_t new_buf) {
        return sm->replace_standalone_buffer(old_buf, new_buf);
    };

    const int32_t eff_ctx = !ref_corpora.empty() ? ref_corpora.front().n_ctx : n_ctx;
    int total_chunks = 0;
    for (const auto & rc : ref_corpora) {
        total_chunks += rc.n_chunks;
    }
    const int32_t model_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    active_pack = (pack_chunks <= 0)
        ? compute_auto_pack_chunks(eff_ctx, model_vocab, std::max(1, total_chunks), /*need_all_logits=*/true)
        : std::max(1, std::min(pack_chunks, std::max(1, total_chunks)));
    seq_batch = std::max(1, std::min(n_batch, eff_ctx));

    bool ctx_ok = false;
    while (active_pack >= 1) {
        cparams                       = llama_context_default_params();
        cparams.n_ctx                 = (uint32_t) (eff_ctx * active_pack);
        cparams.n_batch               = (uint32_t) (seq_batch * active_pack);
        cparams.n_ubatch              = cparams.n_batch;
        cparams.n_seq_max             = (uint32_t) active_pack;
        cparams.n_outputs_max         = 0;
        cparams.n_outputs_max_per_seq = 0;
        cparams.n_threads             = n_threads;
        cparams.n_threads_batch       = n_threads;
        cparams.op_offload            = op_offload;
        cparams.flash_attn_type       = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cparams.type_k                = GGML_TYPE_F16;
        cparams.type_v                = GGML_TYPE_F16;
        if (rebuild_context(GGML_TYPE_F16, GGML_TYPE_F16, err)) {
            ctx_ok = true;
            break;
        }
        if (active_pack == 1) {
            break;
        }
        LOG_WRN("%s: eval context init failed at pack_chunks=%d (n_batch=%u); retrying with pack_chunks=%d\n",
            __func__, active_pack, cparams.n_batch, active_pack / 2);
        active_pack /= 2;
    }
    if (!ctx_ok) {
        return false;
    }
    LOG_INF("%s: single-load eval session ready (pack_chunks=%d/%d, n_ctx=%u, n_batch=%u, op_offload=%d, split=%s, t_eval=%d, t_quant=%d)\n",
        __func__, active_pack, total_chunks, cparams.n_ctx, cparams.n_batch, op_offload ? 1 : 0,
        split_mode == LLAMA_SPLIT_MODE_ROW ? "row" : "layer", n_threads, n_quant_threads);
    return true;
}

std::string quant_advisor_byte_cap_pool_name(const quant_advisor_group_desc & g) {
    if (g.id == "G_output" || g.id == "G_token_embd" ||
        g.id.find("token_embd") != std::string::npos ||
        g.id.find("output") != std::string::npos) {
        return "embd_out";
    }
    if (g.id.find("attn") != std::string::npos) {
        return "attn";
    }
    return "shared_ffn";
}

std::vector<quant_advisor_metrics> quant_advisor_distribute_pooled_delta(
    const quant_advisor_metrics & pooled_delta,
    const std::vector<size_t> & group_bytes) {
    std::vector<quant_advisor_metrics> res(group_bytes.size());
    double sum_b = 0.0;
    for (const size_t b : group_bytes) {
        sum_b += (double) b;
    }
    for (size_t i = 0; i < group_bytes.size(); ++i) {
        const double frac = sum_b > 0.0
            ? ((double) group_bytes[i] / sum_b)
            : (group_bytes.empty() ? 0.0 : (1.0 / (double) group_bytes.size()));
        std::map<std::string, double> bc_scale;
        for (const auto & [clab, _] : pooled_delta.by_corpus) {
            bc_scale[clab] = frac;
        }
        res[i] = quant_advisor_scale_metrics(pooled_delta, frac, bc_scale);
    }
    return res;
}

bool quant_advisor_eval_session::evaluate_current(quant_advisor_metrics & out, std::string & err) {
    out = quant_advisor_metrics{};
    std::vector<token_score> all_scores;

    if (active_pack > 1 && !ref_corpora.empty()) {
        struct chunk_job {
            size_t  ci;
            int32_t chunk;
        };
        std::vector<chunk_job> jobs;
        std::vector<std::vector<token_score>> per_corpus(ref_corpora.size());
        for (size_t ci = 0; ci < ref_corpora.size(); ++ci) {
            const auto & rc = ref_corpora[ci];
            per_corpus[ci].resize((size_t) rc.n_chunks * (size_t) rc.n_scored);
            for (int32_t c = 0; c < rc.n_chunks; ++c) {
                jobs.push_back({ ci, c });
            }
        }

        const int32_t n_ctx_seq = ref_corpora.front().n_ctx;
        const int32_t step      = std::min(seq_batch, n_ctx_seq - 1);
        llama_batch batch       = llama_batch_init(step * active_pack, 0, 1);

        for (size_t j0 = 0; j0 < jobs.size(); j0 += (size_t) active_pack) {
            const int B = (int) std::min<size_t>((size_t) active_pack, jobs.size() - j0);
            llama_memory_clear(llama_get_memory(ctx), true);

            for (int32_t pos = 0; pos < n_ctx_seq - 1; pos += step) {
                const int32_t cur = std::min(step, (n_ctx_seq - 1) - pos);
                batch.n_tokens = 0;

                struct score_item {
                    int32_t bi;
                    size_t  ci;
                    size_t  idx;
                    int32_t target_tok;
                };
                std::vector<score_item> to_score;
                to_score.reserve((size_t) B * (size_t) cur);

                for (int s = 0; s < B; ++s) {
                    const auto & job = jobs[j0 + (size_t) s];
                    const auto & rc  = ref_corpora[job.ci];
                    const int32_t chunk_off = job.chunk * rc.n_ctx;
                    for (int32_t i = 0; i < cur; ++i) {
                        const int32_t p          = pos + i;
                        const bool    want_logit = p >= rc.first_tok;
                        const int32_t bi         = batch.n_tokens++;
                        batch.token[bi]          = rc.tokens[(size_t) (chunk_off + p)];
                        batch.pos[bi]            = p;
                        batch.n_seq_id[bi]       = 1;
                        batch.seq_id[bi][0]      = s;
                        batch.logits[bi]         = want_logit ? 1 : 0;
                        if (want_logit) {
                            const size_t idx = (size_t) job.chunk * (size_t) rc.n_scored + (size_t) (p - rc.first_tok);
                            const size_t next_pos = (size_t) (chunk_off + p + 1);
                            const int32_t target_tok = next_pos < rc.tokens.size() ? (int32_t) rc.tokens[next_pos] : -1;
                            to_score.push_back({ bi, job.ci, idx, target_tok });
                        }
                    }
                }

                if (stream_model && !stream_model->prepare_decode_pass(err)) {
                    llama_batch_free(batch);
                    return false;
                }
                if (llama_decode(ctx, batch) != 0) {
                    llama_batch_free(batch);
                    err = stream_model && !stream_model->stream_error.empty()
                        ? stream_model->stream_error
                        : "llama_decode failed during packed multi-sequence evaluation";
                    return false;
                }

                if (!to_score.empty()) {
                    const int n_sc = (int) to_score.size();
                    const int32_t v0 = ref_corpora[to_score[0].ci].n_vocab;
                    bool uniform_vocab = true;
                    bool null_logit = false;
                    std::vector<const float *>    lg_ptrs((size_t) n_sc);
                    std::vector<const uint16_t *> rp_ptrs((size_t) n_sc);
                    std::vector<int32_t>          r_top1((size_t) n_sc);
                    std::vector<int32_t>          t_tok((size_t) n_sc);
                    for (int k = 0; k < n_sc; ++k) {
                        const auto & it = to_score[(size_t) k];
                        const float * lg = llama_get_logits_ith(ctx, it.bi);
                        if (!lg) {
                            null_logit = true;
                            break;
                        }
                        const auto & rc = ref_corpora[it.ci];
                        if (rc.n_vocab != v0) {
                            uniform_vocab = false;
                        }
                        lg_ptrs[(size_t) k] = lg;
                        rp_ptrs[(size_t) k] = rc.base_logp.data() + it.idx * (size_t) rc.n_vocab;
                        r_top1[(size_t) k]  = rc.ref_top1[it.idx];
                        t_tok[(size_t) k]   = it.target_tok;
                    }
                    if (null_logit) {
                        llama_batch_free(batch);
                        err = "null logits from llama_get_logits_ith during packed evaluation";
                        return false;
                    }

                    bool scored_on_gpu = false;
                    if (uniform_vocab && qa_cuda_quant_available() > 0) {
                        std::vector<qa_cuda_token_score> gpu_sc((size_t) n_sc);
                        if (qa_cuda_score_logits_batch(n_sc, v0, lg_ptrs.data(), rp_ptrs.data(),
                                                       r_top1.data(), t_tok.data(), gpu_sc.data()) == 0) {
                            for (int k = 0; k < n_sc; ++k) {
                                const auto & it = to_score[(size_t) k];
                                token_score ts;
                                ts.kld       = gpu_sc[(size_t) k].kld;
                                ts.ref_nll   = gpu_sc[(size_t) k].ref_nll;
                                ts.cand_nll  = gpu_sc[(size_t) k].cand_nll;
                                ts.has_nll   = gpu_sc[(size_t) k].has_nll != 0;
                                ts.top1_miss = gpu_sc[(size_t) k].top1_miss != 0;
                                ts.top5_miss = gpu_sc[(size_t) k].top5_miss != 0;
                                per_corpus[it.ci][it.idx] = ts;
                            }
                            scored_on_gpu = true;
                        }
                    }
                    if (!scored_on_gpu) {
                        parallel_for_n(n_sc, n_threads, [&](int k) {
                            const auto & it = to_score[(size_t) k];
                            const auto & rc = ref_corpora[it.ci];
                            per_corpus[it.ci][it.idx] = score_token_logits(
                                rc.n_vocab,
                                lg_ptrs[(size_t) k],
                                rp_ptrs[(size_t) k],
                                r_top1[(size_t) k],
                                t_tok[(size_t) k]);
                        });
                    }
                }
            }
        }

        llama_batch_free(batch);
        for (size_t ci = 0; ci < ref_corpora.size(); ++ci) {
            out.by_corpus[ref_corpora[ci].label] = aggregate_scores(per_corpus[ci]);
            all_scores.insert(all_scores.end(), per_corpus[ci].begin(), per_corpus[ci].end());
        }
        out.overall = aggregate_scores(all_scores);
        return true;
    }

    for (const auto & rc : ref_corpora) {
        std::vector<token_score> c_scores((size_t) rc.n_chunks * (size_t) rc.n_scored);
        const bool ok = decode_corpus_chunks(ctx, rc.tokens, rc.n_ctx, rc.n_chunks, rc.first_tok,
            [&](int32_t c, const float * logits) {
                bool scored_gpu = false;
                if (qa_cuda_quant_available() > 0 && rc.n_scored > 0) {
                    std::vector<const float *>    lg_ptrs((size_t) rc.n_scored);
                    std::vector<const uint16_t *> rp_ptrs((size_t) rc.n_scored);
                    std::vector<int32_t>          r_top1((size_t) rc.n_scored);
                    std::vector<int32_t>          t_tok((size_t) rc.n_scored);
                    for (int i = 0; i < rc.n_scored; ++i) {
                        const size_t idx = (size_t) c * (size_t) rc.n_scored + (size_t) i;
                        const size_t next_pos = (size_t) (c * rc.n_ctx + rc.first_tok + i + 1);
                        lg_ptrs[(size_t) i] = logits + (size_t) i * (size_t) rc.n_vocab;
                        rp_ptrs[(size_t) i] = rc.base_logp.data() + idx * (size_t) rc.n_vocab;
                        r_top1[(size_t) i]  = rc.ref_top1[idx];
                        t_tok[(size_t) i]   = next_pos < rc.tokens.size() ? (int32_t) rc.tokens[next_pos] : -1;
                    }
                    std::vector<qa_cuda_token_score> gpu_sc((size_t) rc.n_scored);
                    if (qa_cuda_score_logits_batch(rc.n_scored, rc.n_vocab, lg_ptrs.data(), rp_ptrs.data(),
                                                   r_top1.data(), t_tok.data(), gpu_sc.data()) == 0) {
                        for (int i = 0; i < rc.n_scored; ++i) {
                            const size_t idx = (size_t) c * (size_t) rc.n_scored + (size_t) i;
                            token_score ts;
                            ts.kld       = gpu_sc[(size_t) i].kld;
                            ts.ref_nll   = gpu_sc[(size_t) i].ref_nll;
                            ts.cand_nll  = gpu_sc[(size_t) i].cand_nll;
                            ts.has_nll   = gpu_sc[(size_t) i].has_nll != 0;
                            ts.top1_miss = gpu_sc[(size_t) i].top1_miss != 0;
                            ts.top5_miss = gpu_sc[(size_t) i].top5_miss != 0;
                            c_scores[idx] = ts;
                        }
                        scored_gpu = true;
                    }
                }
                if (!scored_gpu) {
                    parallel_for_n(rc.n_scored, n_threads, [&](int i) {
                        const size_t idx = (size_t) c * (size_t) rc.n_scored + (size_t) i;
                        const size_t next_pos = (size_t) (c * rc.n_ctx + rc.first_tok + i + 1);
                        const int32_t target_tok = next_pos < rc.tokens.size() ? (int32_t) rc.tokens[next_pos] : -1;
                        c_scores[idx] = score_token_logits(
                            rc.n_vocab,
                            logits + (size_t) i * (size_t) rc.n_vocab,
                            rc.base_logp.data() + idx * (size_t) rc.n_vocab,
                            rc.ref_top1[idx],
                            target_tok);
                    });
                }
            }, err);
        if (!ok) {
            return false;
        }
        out.by_corpus[rc.label] = aggregate_scores(c_scores);
        all_scores.insert(all_scores.end(), c_scores.begin(), c_scores.end());
    }
    out.overall = aggregate_scores(all_scores);
    return true;
}

bool quant_advisor_eval_session::evaluate_overrides(const std::map<std::string, ggml_type> & overrides,
                                                    quant_advisor_metrics & out,
                                                    std::string & err) {
    quant_advisor_swap_guard guard;
    guard.replace_owned_buffer = active_guard.replace_owned_buffer;
    if (!guard.apply(model, source, has_imatrix ? &imatrix : nullptr, overrides, err, n_quant_threads)) {
        return false;
    }
    const bool need_rebuild = guard.types_changed;
    if (need_rebuild) {
        if (!rebuild_context(cparams.type_k, cparams.type_v, err)) {
            return false;
        }
    }
    const bool eval_ok = evaluate_current(out, err);
    std::string restore_err;
    const bool rest_ok = guard.restore(restore_err);
    if (need_rebuild) {
        std::string rb_err;
        rebuild_context(cparams.type_k, cparams.type_v, rb_err);
    }
    if (!eval_ok) {
        return false;
    }
    if (!rest_ok) {
        err = restore_err;
        return false;
    }
    return true;
}

bool quant_advisor_eval_session::evaluate_overrides_incremental(const std::map<std::string, ggml_type> & overrides,
                                                                quant_advisor_metrics & out,
                                                                size_t & n_swapped,
                                                                std::string & err) {
    bool type_changed = false;
    if (!active_guard.apply_delta(model, source, has_imatrix ? &imatrix : nullptr,
                                  overrides, type_changed, n_swapped, err, n_quant_threads)) {
        return false;
    }
    if (type_changed) {
        if (!rebuild_context(cparams.type_k, cparams.type_v, err)) {
            return false;
        }
    }
    return evaluate_current(out, err);
}

bool quant_advisor_eval_session::reset_incremental_swaps(std::string & err) {
    const bool had_swaps = !active_guard.saved.empty();
    const bool ok = active_guard.restore(err);
    if (had_swaps && model) {
        std::string rb_err;
        rebuild_context(cparams.type_k, cparams.type_v, rb_err);
    }
    return ok;
}

static bool quant_advisor_profile_with_session(const quant_advisor_profile_options & opts,
                                               const quant_advisor_inventory & inv,
                                               quant_advisor_eval_session & sess,
                                               quant_advisor_sensitivity & out,
                                               quant_advisor_anchor * anchor,
                                               const std::vector<ggml_type> & ladder,
                                               std::string & err) {
    // Silence high-volume per-probe KV / sched_reserve / graph_reserve / DEBUG spam during probing
    scoped_quiet_llama_log quiet_log;

    out.corpora.clear();
    for (const auto & rc : sess.ref_corpora) {
        out.corpora.push_back(rc.label);
    }

    // Record anchor baseline bpw and actual whole-model metrics.
    // If the model has a per_layer_token_embd table (e.g. DeepSeek-V4.1 195 GiB Engram),
    // capture the exact GET_ROWS row indices touched by the probe tokens on this pass so
    // swap_single_tensor can fake-quantize ONLY those active rows (~12 MiB vs 300 GiB!).
    std::set<int64_t> ple_rows;
    bool tracking_ple = false;
    std::string ple_tensor_name;
    if (sess.stream_model) {
        for (const auto & td : inv.tensors) {
            if (td.quantizable && td.name.find("per_layer_token_embd") != std::string::npos) {
                ple_tensor_name = td.name;
                break;
            }
        }
        if (!ple_tensor_name.empty()) {
            sess.stream_model->ple_row_tracker = &ple_rows;
            tracking_ple = true;
            if (!sess.cparams.cb_eval) {
                if (!sess.rebuild_context(sess.cparams.type_k, sess.cparams.type_v, err)) {
                    sess.stream_model->ple_row_tracker = nullptr;
                    return false;
                }
            }
        }
    }
    if (!sess.evaluate_current(anchor->base_metrics, err)) {
        if (tracking_ple) {
            sess.stream_model->ple_row_tracker = nullptr;
        }
        return false;
    }
    if (tracking_ple) {
        sess.stream_model->ple_row_tracker = nullptr;
        if (!ple_rows.empty()) {
            sess.active_guard.sparse_active_rows[ple_tensor_name].assign(ple_rows.begin(), ple_rows.end());
            LOG_INF("%s: captured %zu unique active GET_ROWS indices for %s\n",
                    __func__, ple_rows.size(), ple_tensor_name.c_str());
        }
    }
    size_t anchor_bytes = 0;
    for (const auto & g : inv.groups) {
        ggml_type gtype = g.pinned ? g.pinned_type : GGML_TYPE_F16;
        if (!g.tensor_indices.empty()) {
            size_t rep_ti = g.tensor_indices.front();
            for (const size_t ti : g.tensor_indices) {
                if (inv.tensors[ti].quantizable) {
                    rep_ti = ti;
                    break;
                }
            }
            const auto & rep_name = inv.tensors[rep_ti].name;
            const auto copies = llama_quant_get_tensors(sess.model, rep_name.c_str());
            if (!copies.empty()) {
                gtype = copies.front()->type;
            }
        }
        anchor->base_group_types[g.id] = ggml_type_name(gtype);
        anchor_bytes += inv.group_bytes(g, gtype);
    }
    const int64_t total_elems = inv.total_elements();
    anchor->base_bpw = total_elems > 0 ? (8.0 * (double) anchor_bytes / (double) total_elems) : 0.0;

    LOG_INF("%s: anchor '%s' base_bpw=%.3f, base_mean_kld=%.6e, top1_drop=%.4f\n",
        __func__, anchor->name.c_str(), anchor->base_bpw,
        anchor->base_metrics.overall.mean_kld, anchor->base_metrics.overall.top1_drop);

    // Measure file-backed mmap/host-RAM model footprint so RAM headroom checks never evict
    // the loaded working model from the OS page cache (preventing severe SSD page-fault thrashing).
    size_t model_mmap_host_bytes = 0;
    if (!sess.stream_model) {
        std::set<const ggml_tensor *> seen_host_t;
        for (const auto & td : inv.tensors) {
            const auto copies = llama_quant_get_tensors(sess.model, td.name.c_str());
            for (const ggml_tensor * ct : copies) {
                if (ct && ct->buffer && ggml_backend_buffer_is_host(ct->buffer) && seen_host_t.insert(ct).second) {
                    model_mmap_host_bytes += ggml_nbytes(ct);
                }
            }
        }
        if (model_mmap_host_bytes > 0) {
            LOG_INF("%s: working model host/mmap footprint = %.2f GiB (excluded from spare RAM headroom)\n",
                __func__, (double) model_mmap_host_bytes / (1024.0 * 1024.0 * 1024.0));
        }
    }

    auto spare_host_ram_bytes = [&]() -> size_t {
        const size_t raw_avail = llama_get_memory_available();
        return raw_avail > model_mmap_host_bytes ? (raw_avail - model_mmap_host_bytes) : 0;
    };

    // Helper: optionally cache one band's raw native bytes in host RAM when spare RAM can hold
    // BOTH the raw source tensors AND the largest swapped candidate without evicting mmap'd weights.
    auto try_cache_group_raw = [&](const quant_advisor_group_desc & g) {
        std::vector<std::string> tnames;
        size_t est_raw_bytes = 0;
        for (const size_t ti : g.tensor_indices) {
            const auto & td = inv.tensors[ti];
            if (!td.quantizable) { continue; }
            // Never bulk-cache giant Engram / per_layer_token_embd tables in host RAM
            if (td.name.find("per_layer_token_embd") != std::string::npos) {
                return;
            }
            tnames.push_back(td.name);
            est_raw_bytes += (td.fixed_type == GGML_TYPE_MXFP4)
                ? quant_advisor_tensor_nbytes(td.ne, td.fixed_type)
                : (size_t) td.n_elements() * 2u;
        }
        constexpr size_t max_raw_cache = 32ull * 1024 * 1024 * 1024;
        if (est_raw_bytes > max_raw_cache) {
            return;
        }
        size_t max_swap_bytes = 0;
        for (const ggml_type q : ladder) {
            max_swap_bytes = std::max(max_swap_bytes, inv.group_bytes(g, q));
        }
        const size_t spare_ram = spare_host_ram_bytes();
        constexpr size_t reserve = 12ull * 1024 * 1024 * 1024;
        if (!tnames.empty() && spare_ram > est_raw_bytes + max_swap_bytes + reserve) {
            std::string cache_err;
            const size_t budget = spare_ram - max_swap_bytes - reserve;
            if (sess.source.cache_native_tensors(tnames, budget, cache_err)) {
                LOG_INF("%s: cached raw native tensors for %s in host RAM (%.2f GiB, spare=%.2f GiB)\n",
                    __func__, g.id.c_str(),
                    (double) sess.source.native_cache_bytes / (1024.0 * 1024.0 * 1024.0),
                    (double) spare_ram / (1024.0 * 1024.0 * 1024.0));
            }
        }
    };

    // Determine whether sliding high-precision background window (--window-bg) is active
    bool use_window_bg = false;
    ggml_type window_bg_type = GGML_TYPE_COUNT;
    if (!opts.window_bg.empty() && opts.window_bg != "none" && opts.window_bg != "off") {
        const bool is_auto_bg = (opts.window_bg == "auto" || opts.window_bg == "AUTO");
        if (is_auto_bg && (anchor->base_metrics.overall.mean_kld < 1e-3 || anchor->base_bpw >= 7.9)) {
            LOG_INF("%s: --window-bg=%s auto-collapsed to no-op (working anchor already high-precision: bpw=%.3f, mean_kld=%.6e)\n",
                __func__, opts.window_bg.c_str(), anchor->base_bpw, anchor->base_metrics.overall.mean_kld);
        } else {
            window_bg_type = quant_advisor_resolve_baseline_type(opts.window_bg, sess.source);
            // Auto-collapse: if every movable group is ALREADY at window_bg_type (e.g. Q8_0/BF16 on 8xH200), skip windowing!
            bool any_below_bg = false;
            for (const auto & g : inv.groups) {
                if (g.pinned || g.layer_begin >= (int32_t) inv.n_layer) { continue; }
                const auto it_bt = anchor->base_group_types.find(g.id);
                const ggml_type cur_t = it_bt != anchor->base_group_types.end() ? quant_advisor_parse_type(it_bt->second) : GGML_TYPE_Q4_K;
                if (cur_t != window_bg_type) {
                    any_below_bg = true;
                    break;
                }
            }
            if (any_below_bg) {
                use_window_bg = true;
            } else {
                LOG_INF("%s: --window-bg=%s auto-collapsed to no-op (working anchor is already at %s)\n",
                    __func__, opts.window_bg.c_str(), ggml_type_name(window_bg_type));
            }
        }
    }

    size_t window_budget = 0;
    // Count total pending trunk probes for live ETA reporting (MTP layers are probed via acceptance below)
    size_t total_pending_probes = 0;
    for (const auto & g : inv.groups) {
        if (g.pinned || g.layer_begin >= (int32_t) inv.n_layer) { continue; }
        for (const ggml_type q : ladder) {
            if (const auto * ex = anchor->find(g.id, q); !ex || !ex->kld_probed) {
                ++total_pending_probes;
            }
        }
    }
    size_t probes_done = 0;
    const auto t_prof_start = std::chrono::steady_clock::now();

    if (use_window_bg) {
        // Compute window memory budget (auto-collapses 100% into VRAM when working anchor is on GPU and VRAM has room!)
        if (opts.window_mem_gib > 0.0) {
            window_budget = (size_t) (opts.window_mem_gib * 1024.0 * 1024.0 * 1024.0);
        } else {
            bool all_weights_on_gpu = true;
            for (const auto & g : inv.groups) {
                if (g.pinned || g.tensor_indices.empty()) { continue; }
                const auto copies = llama_quant_get_tensors(sess.model, inv.tensors[g.tensor_indices.front()].name.c_str());
                for (const ggml_tensor * ct : copies) {
                    if (ct->buffer && ggml_backend_buffer_is_host(ct->buffer)) {
                        all_weights_on_gpu = false;
                        break;
                    }
                }
                if (!all_weights_on_gpu) { break; }
            }

            size_t avail_vram = 0;
            bool first_gpu = true;
            for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(di);
                if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
                size_t fb = 0, tb = 0;
                ggml_backend_dev_memory(dev, &fb, &tb);
                const size_t res = first_gpu ? (12ull * 1024 * 1024 * 1024) : (4ull * 1024 * 1024 * 1024);
                if (fb > res) { avail_vram += (fb - res); }
                first_gpu = false;
            }
            const size_t spare_ram = spare_host_ram_bytes();
            const size_t ram_res   = 16ull * 1024 * 1024 * 1024;
            const size_t avail_ram = spare_ram > ram_res ? (spare_ram - ram_res) : 0;

            // Find smallest single group delta to check if VRAM alone can host sliding windows (e.g. 4xH200!)
            size_t min_group_delta = SIZE_MAX;
            for (const auto & g : inv.groups) {
                if (g.pinned) { continue; }
                const auto it_bt = anchor->base_group_types.find(g.id);
                const ggml_type cur_t = it_bt != anchor->base_group_types.end() ? quant_advisor_parse_type(it_bt->second) : GGML_TYPE_Q2_K;
                const size_t b_bg  = inv.group_bytes(g, window_bg_type);
                const size_t b_cur = inv.group_bytes(g, cur_t);
                const size_t d_b   = b_bg > b_cur ? (b_bg - b_cur) : 0;
                if (d_b > 0) { min_group_delta = std::min(min_group_delta, d_b); }
            }
            if (min_group_delta == SIZE_MAX) { min_group_delta = 0; }

            if (all_weights_on_gpu && avail_vram >= min_group_delta) {
                window_budget = avail_vram;
                LOG_INF("%s: --window-bg=%s collapsed 100%% into VRAM (free_vram=%.2f GiB, zero CPU spillage)\n",
                    __func__, ggml_type_name(window_bg_type), (double) window_budget / (1024.0 * 1024.0 * 1024.0));
            } else if (avail_vram + avail_ram < min_group_delta) {
                LOG_WRN("%s: --window-bg=%s disabled (spare_vram=%.2f GiB + spare_ram=%.2f GiB < min_window=%.2f GiB; avoiding mmap page-cache thrashing)\n",
                    __func__, ggml_type_name(window_bg_type),
                    (double) avail_vram / (1024.0 * 1024.0 * 1024.0),
                    (double) avail_ram / (1024.0 * 1024.0 * 1024.0),
                    (double) min_group_delta / (1024.0 * 1024.0 * 1024.0));
                use_window_bg = false;
            } else {
                window_budget = avail_vram + avail_ram;
                LOG_INF("%s: --window-bg=%s auto-sized to %.2f GiB (avail_vram=%.2f GiB + avail_ram=%.2f GiB)\n",
                    __func__, ggml_type_name(window_bg_type),
                    (double) window_budget / (1024.0 * 1024.0 * 1024.0),
                    (double) avail_vram / (1024.0 * 1024.0 * 1024.0),
                    (double) avail_ram / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    if (use_window_bg) {
        const auto windows = quant_advisor_partition_windows(inv, anchor->base_group_types, window_bg_type, window_budget);
        LOG_INF("%s: partitioned movable groups into %zu high-precision (%s) window(s)\n",
            __func__, windows.size(), ggml_type_name(window_bg_type));

        for (size_t wi = 0; wi < windows.size(); ++wi) {
            const auto & win_groups = windows[wi];
            // Skip window completely if all (group, type) points in this window are already probed
            bool any_pending = false;
            for (const size_t gi : win_groups) {
                const auto & g = inv.groups[gi];
                for (const ggml_type q : ladder) {
                    if (const auto * ex = anchor->find(g.id, q); !ex || !ex->kld_probed) {
                        any_pending = true;
                        break;
                    }
                }
                if (any_pending) { break; }
            }
            if (!any_pending) {
                continue;
            }

            std::map<std::string, ggml_type> win_ov;
            std::vector<std::string> win_gids;
            for (const size_t gi : win_groups) {
                const auto & g = inv.groups[gi];
                win_gids.push_back(g.id);
                const ggml_type nceil = quant_advisor_group_native_ceiling(inv, g);
                const ggml_type eff_bg = (nceil != GGML_TYPE_COUNT && quant_advisor_type_bpw(window_bg_type) > quant_advisor_type_bpw(nceil) + 1e-6)
                    ? nceil : window_bg_type;
                for (const size_t ti : g.tensor_indices) {
                    if (inv.tensors[ti].quantizable) {
                        win_ov[inv.tensors[ti].name] = eff_bg;
                    }
                }
            }

            quant_advisor_metrics win_base_m;
            size_t n_win_swapped = 0;
            LOG_INF("%s: [Window %zu/%zu] promoting %zu group(s) to %s...\n",
                __func__, wi + 1, windows.size(), win_groups.size(), ggml_type_name(window_bg_type));
            if (!sess.evaluate_overrides_incremental(win_ov, win_base_m, n_win_swapped, err)) {
                return false;
            }
            LOG_INF("%s: [Window %zu/%zu] promoted (%zu tensors): mean_kld=%.6e (anchor=%.6e, gain=%+.6e)\n",
                __func__, wi + 1, windows.size(), n_win_swapped,
                win_base_m.overall.mean_kld, anchor->base_metrics.overall.mean_kld,
                anchor->base_metrics.overall.mean_kld - win_base_m.overall.mean_kld);

            double sum_single_kld = 0.0;
            for (const size_t gi : win_groups) {
                const auto & g = inv.groups[gi];
                bool group_pending = false;
                for (const ggml_type q : ladder) {
                    if (const auto * existing = anchor->find(g.id, q); !existing || !existing->kld_probed) {
                        group_pending = true;
                        break;
                    }
                }
                if (!group_pending) {
                    if (const auto * e_ref = anchor->find(g.id, window_bg_type)) {
                        sum_single_kld += std::max(0.0, -e_ref->delta.overall.mean_kld);
                    } else if (const auto * e_q8 = anchor->find(g.id, GGML_TYPE_Q8_0)) {
                        sum_single_kld += std::max(0.0, -e_q8->delta.overall.mean_kld);
                    }
                    continue;
                }
                const auto it_bt = anchor->base_group_types.find(g.id);
                const ggml_type g_anchor_type = it_bt != anchor->base_group_types.end()
                    ? quant_advisor_parse_type(it_bt->second)
                    : GGML_TYPE_Q2_K;

                try_cache_group_raw(g);

                // First obtain the anchor-level reference inside this window so deltas align cleanly to 0 at g_anchor_type
                quant_advisor_metrics m_anchor_in_win = win_base_m;
                bool has_anchor_in_win = (g_anchor_type == window_bg_type);
                if (!has_anchor_in_win) {
                    std::map<std::string, ggml_type> ref_ov = win_ov;
                    for (const size_t ti : g.tensor_indices) {
                        if (inv.tensors[ti].quantizable) {
                            ref_ov[inv.tensors[ti].name] = g_anchor_type;
                        }
                    }
                    size_t n_sw = 0;
                    if (!sess.evaluate_overrides_incremental(ref_ov, m_anchor_in_win, n_sw, err)) {
                        sess.source.clear_native_cache();
                        return false;
                    }
                    has_anchor_in_win = true;
                }
                sum_single_kld += std::max(0.0, m_anchor_in_win.overall.mean_kld - win_base_m.overall.mean_kld);

                const ggml_type g_native_ceil = quant_advisor_group_native_ceiling(inv, g);
                for (const ggml_type q : ladder) {
                    if (g_native_ceil != GGML_TYPE_COUNT && quant_advisor_type_bpw(q) > quant_advisor_type_bpw(g_native_ceil) + 1e-6) {
                        continue;
                    }
                    if (const auto * existing = anchor->find(g.id, q); existing && existing->kld_probed) {
                        continue;
                    }
                    const auto t_p0 = std::chrono::steady_clock::now();
                    quant_advisor_metrics cand_m;
                    if (q == window_bg_type) {
                        cand_m = win_base_m;
                    } else if (q == g_anchor_type) {
                        cand_m = m_anchor_in_win;
                    } else {
                        std::map<std::string, ggml_type> cand_ov = win_ov;
                        for (const size_t ti : g.tensor_indices) {
                            if (inv.tensors[ti].quantizable) {
                                cand_ov[inv.tensors[ti].name] = q;
                            }
                        }
                        size_t n_sw = 0;
                        if (!sess.evaluate_overrides_incremental(cand_ov, cand_m, n_sw, err)) {
                            sess.source.clear_native_cache();
                            return false;
                        }
                    }
                    const double p_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_p0).count();
                    ++probes_done;
                    const double el_p = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prof_start).count();
                    const double eta_m = probes_done > 0
                        ? (el_p * (double) (total_pending_probes > probes_done ? total_pending_probes - probes_done : 0) / (double) probes_done) / 60.0
                        : 0.0;

                    quant_advisor_probe_entry pe;
                    if (const auto * existing = anchor->find(g.id, q)) {
                        pe = *existing;
                    } else {
                        pe.group_id = g.id;
                        pe.type     = q;
                        pe.bytes    = inv.group_bytes(g, q);
                    }
                    pe.kld_probed = true;
                    pe.delta      = subtract_metrics(cand_m, m_anchor_in_win);
                    anchor->upsert(pe);

                    LOG_INF("%s: [W%zu %s] %-6s dKLD=%+.6e p95=%+.6e top1=%+.4f dPPL=%+.4f (%zu MiB | %.1fs | %zu/%zu ETA %.1fm)\n",
                        __func__, wi + 1, g.id.c_str(), ggml_type_name(q),
                        pe.delta.overall.mean_kld, pe.delta.overall.p95_kld,
                        pe.delta.overall.top1_drop, pe.delta.overall.delta_ppl,
                        pe.bytes / (1024 * 1024), p_sec, probes_done, total_pending_probes, eta_m);
                    if (!opts.sensitivity_path.empty()) {
                        std::string save_err;
                        out.save(opts.sensitivity_path, save_err);
                    }
                }
                sess.source.clear_native_cache();
            }

            // Record per-window interaction ratio (actual combined gain vs sum of single-band gains)
            quant_advisor_window_record wr;
            wr.window_id       = "W" + std::to_string(wi + 1) + "_" + win_gids.front();
            wr.bg_type         = ggml_type_name(window_bg_type);
            wr.group_ids       = std::move(win_gids);
            wr.actual_gain_kld = anchor->base_metrics.overall.mean_kld - win_base_m.overall.mean_kld;
            wr.sum_single_kld  = sum_single_kld;
            wr.interaction_ratio = sum_single_kld > 1e-9 ? (wr.actual_gain_kld / sum_single_kld) : 1.0;
            anchor->upsert_window(wr);
            LOG_INF("%s: [Window %zu/%zu] interaction_ratio=%.2fx (actual_gain=%.6e vs sum_single=%.6e)\n",
                __func__, wi + 1, windows.size(), wr.interaction_ratio, wr.actual_gain_kld, wr.sum_single_kld);
            if (!opts.sensitivity_path.empty()) {
                std::string save_err;
                out.save(opts.sensitivity_path, save_err);
            }
        }

        std::string reset_err;
        sess.reset_incremental_swaps(reset_err);
    } else {
        auto ends_with = [](const std::string & s, const std::string & suf) {
            return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
        };

        // Compute total trunk reference bytes for byte-share cap & marginal-slope denominators
        std::vector<ggml_type> group_anchor_type(inv.groups.size(), GGML_TYPE_COUNT);
        std::vector<ggml_type> group_native_ceil(inv.groups.size(), GGML_TYPE_COUNT);
        std::vector<size_t>    group_ref_bytes(inv.groups.size(), 0);
        double total_trunk_bytes = 0.0;
        for (size_t gi = 0; gi < inv.groups.size(); ++gi) {
            const auto & g = inv.groups[gi];
            if (g.layer_begin >= (int32_t) inv.n_layer) {
                continue;
            }
            const ggml_type nceil = quant_advisor_group_native_ceiling(inv, g);
            group_native_ceil[gi] = nceil;
            const auto it_bt = anchor->base_group_types.find(g.id);
            ggml_type at = it_bt != anchor->base_group_types.end()
                ? quant_advisor_parse_type(it_bt->second)
                : (g.pinned ? g.pinned_type : (nceil != GGML_TYPE_COUNT ? nceil : GGML_TYPE_Q8_0));
            if (nceil != GGML_TYPE_COUNT && quant_advisor_type_bpw(at) > quant_advisor_type_bpw(nceil) + 1e-6) {
                at = nceil;
            }
            group_anchor_type[gi] = at;
            group_ref_bytes[gi]   = inv.group_bytes(g, at);
            total_trunk_bytes    += (double) group_ref_bytes[gi];
        }
        if (total_trunk_bytes <= 0.0) {
            total_trunk_bytes = 1.0;
        }

        // Discover joint FFN (gate+up, down) pairs eligible for combined probing + 2-point gu_share split
        std::map<std::string, size_t> gid_to_idx;
        for (size_t gi = 0; gi < inv.groups.size(); ++gi) {
            const auto & g = inv.groups[gi];
            if (!g.pinned && g.layer_begin < (int32_t) inv.n_layer) {
                gid_to_idx[g.id] = gi;
            }
        }
        std::vector<std::pair<size_t, size_t>> joint_pairs;
        std::set<size_t> in_joint_pair;
        if (opts.joint_ffn_probe) {
            for (size_t gi = 0; gi < inv.groups.size(); ++gi) {
                const auto & g = inv.groups[gi];
                if (g.pinned || g.layer_begin >= (int32_t) inv.n_layer) {
                    continue;
                }
                std::string dn_id;
                if (ends_with(g.id, "_ffn_exps_gu")) {
                    dn_id = g.id.substr(0, g.id.size() - 3) + "_down";
                } else if (ends_with(g.id, "_ffn_gu")) {
                    dn_id = g.id.substr(0, g.id.size() - 3) + "_down";
                } else {
                    continue;
                }
                const auto it_dn = gid_to_idx.find(dn_id);
                if (it_dn == gid_to_idx.end()) {
                    continue;
                }
                const size_t gi_dn = it_dn->second;
                const auto & g_dn  = inv.groups[gi_dn];
                if (g.layer_begin != g_dn.layer_begin || g.layer_end != g_dn.layer_end) {
                    continue;
                }
                if (group_anchor_type[gi] != group_anchor_type[gi_dn]) {
                    continue;
                }
                const double pair_share = (double) (group_ref_bytes[gi] + group_ref_bytes[gi_dn]) / total_trunk_bytes;
                if (opts.min_full_probe_share > 0.0 && pair_share < opts.min_full_probe_share) {
                    continue;
                }
                joint_pairs.emplace_back(gi, gi_dn);
                in_joint_pair.insert(gi);
                in_joint_pair.insert(gi_dn);
            }
        }

        size_t n_capped_groups = 0;
        size_t n_full_single   = 0;
        std::set<std::string> byte_cap_pool_names;
        for (size_t gi = 0; gi < inv.groups.size(); ++gi) {
            const auto & g = inv.groups[gi];
            if (g.pinned || g.layer_begin >= (int32_t) inv.n_layer || in_joint_pair.count(gi)) {
                continue;
            }
            const double share = (double) group_ref_bytes[gi] / total_trunk_bytes;
            if (opts.min_full_probe_share > 0.0 && share < opts.min_full_probe_share) {
                ++n_capped_groups;
                byte_cap_pool_names.insert(quant_advisor_byte_cap_pool_name(g));
            } else {
                ++n_full_single;
            }
        }
        const size_t est_byte_cap_probes = (opts.pool_byte_cap && n_capped_groups > 0)
            ? byte_cap_pool_names.size()
            : n_capped_groups;
        const size_t est_total_probes = std::max<size_t>(1,
            est_byte_cap_probes +
            n_full_single * (opts.adaptive_bisection ? 6u : std::max<size_t>(1, ladder.size() - 1)) +
            joint_pairs.size() * (opts.adaptive_bisection ? 8u : std::max<size_t>(1, ladder.size() + 1)));

        LOG_INF("%s: smart profiling plan: byte_cap=%.2f%% (%zu capped groups -> %zu %s), adaptive_bisection=%s (tol=%.4f, max_slope=%.2f, rd_alpha=%.2f, floor=%s), joint_ffn=%s (%zu pairs, %zu full single groups, est ~%zu trunk probes)\n",
            __func__, opts.min_full_probe_share * 100.0, n_capped_groups, est_byte_cap_probes,
            opts.pool_byte_cap ? "pooled role probes" : "individual probes",
            opts.adaptive_bisection ? "on" : "off", opts.bisect_tol, opts.max_probe_slope, opts.rd_alpha,
            opts.floor_anchor ? "on" : "off",
            opts.joint_ffn_probe ? "on" : "off", joint_pairs.size(), n_full_single, est_total_probes);

        quant_advisor_adaptive_config adaptive_cfg;
        adaptive_cfg.enabled      = opts.adaptive_bisection;
        adaptive_cfg.bisect_tol   = opts.bisect_tol;
        adaptive_cfg.max_slope    = opts.max_probe_slope;
        adaptive_cfg.min_dkld     = opts.min_slope_dkld;
        adaptive_cfg.rd_alpha     = opts.rd_alpha;
        adaptive_cfg.floor_anchor = opts.floor_anchor;

        auto collect_band_cache_spec = [&](const std::vector<size_t> & gis,
                                           std::vector<std::string> & tnames,
                                           size_t & est_raw_bytes,
                                           size_t & max_swap_bytes) {
            tnames.clear();
            est_raw_bytes = 0;
            max_swap_bytes = 0;
            for (const size_t gi : gis) {
                const auto & g = inv.groups[gi];
                for (const size_t ti : g.tensor_indices) {
                    const auto & td = inv.tensors[ti];
                    if (!td.quantizable) { continue; }
                    if (td.name.find("per_layer_token_embd") != std::string::npos) {
                        tnames.clear();
                        est_raw_bytes = 0;
                        max_swap_bytes = 0;
                        return;
                    }
                    tnames.push_back(td.name);
                    est_raw_bytes += (td.fixed_type == GGML_TYPE_MXFP4)
                        ? quant_advisor_tensor_nbytes(td.ne, td.fixed_type)
                        : (size_t) td.n_elements() * 2u;
                }
                size_t gmax = 0;
                const ggml_type nceil = group_native_ceil[gi];
                for (const ggml_type q : ladder) {
                    if (nceil != GGML_TYPE_COUNT && quant_advisor_type_bpw(q) > quant_advisor_type_bpw(nceil) + 1e-6) {
                        continue;
                    }
                    gmax = std::max(gmax, inv.group_bytes(g, q));
                }
                max_swap_bytes += gmax;
            }
        };

        auto try_cache_groups_raw = [&](const std::vector<size_t> & gis, const std::string & label) {
            std::vector<std::string> tnames;
            size_t est_raw_bytes = 0;
            size_t max_swap_bytes = 0;
            collect_band_cache_spec(gis, tnames, est_raw_bytes, max_swap_bytes);
            const size_t spare_ram = spare_host_ram_bytes();
            constexpr size_t reserve = 12ull * 1024 * 1024 * 1024;
            if (!tnames.empty() && spare_ram > est_raw_bytes + max_swap_bytes + reserve) {
                std::string cache_err;
                const size_t budget = spare_ram - max_swap_bytes - reserve;
                if (sess.source.cache_native_tensors(tnames, budget, cache_err)) {
                    LOG_INF("%s: cached raw native tensors for %s in host RAM (%.2f GiB, spare=%.2f GiB)\n",
                        __func__, label.c_str(),
                        (double) sess.source.native_cache_bytes / (1024.0 * 1024.0 * 1024.0),
                        (double) spare_ram / (1024.0 * 1024.0 * 1024.0));
                }
            }
        };

        auto upsert_probe = [&](const quant_advisor_group_desc & g,
                                ggml_type q,
                                const quant_advisor_metrics & delta,
                                bool interpolated) {
            quant_advisor_probe_entry pe;
            if (const auto * existing = anchor->find(g.id, q)) {
                pe = *existing;
            } else {
                pe.group_id = g.id;
                pe.type     = q;
                pe.bytes    = inv.group_bytes(g, q);
            }
            pe.kld_probed   = true;
            pe.interpolated = interpolated;
            pe.delta        = delta;
            anchor->upsert(pe);
        };

        auto eval_groups_at = [&](const std::vector<size_t> & gis,
                                  ggml_type q,
                                  const std::string & tag,
                                  quant_advisor_metrics & out_delta,
                                  std::string & eval_err) -> bool {
            std::map<std::string, ggml_type> ov;
            bool any_loaded = false;
            bool all_match_cur = !sess.source.has_lora;
            size_t total_q_bytes = 0;
            for (const size_t gi : gis) {
                const auto & g = inv.groups[gi];
                total_q_bytes += inv.group_bytes(g, q);
                if (group_anchor_type[gi] != q) {
                    all_match_cur = false;
                }
                for (const size_t ti : g.tensor_indices) {
                    if (inv.tensors[ti].quantizable) {
                        const std::string & tname = inv.tensors[ti].name;
                        ov[tname] = q;
                        if (!llama_quant_get_tensors(sess.model, tname.c_str()).empty()) {
                            any_loaded = true;
                        }
                    }
                }
            }
            const auto t_p0 = std::chrono::steady_clock::now();
            quant_advisor_metrics cand_m;
            if (ov.empty() || !any_loaded || all_match_cur) {
                cand_m = anchor->base_metrics;
            } else {
                size_t n_sw = 0;
                if (!sess.evaluate_overrides_incremental(ov, cand_m, n_sw, eval_err)) {
                    return false;
                }
            }
            const double p_sec  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_p0).count();
            const double el_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prof_start).count();
            ++probes_done;
            const size_t denom  = std::max(est_total_probes, probes_done);
            const int    pct    = std::min(99, (int) (100.0 * (double) probes_done / (double) denom));
            const double eta_s  = probes_done > 0 ? (el_sec * (double) (denom - probes_done) / (double) probes_done) : 0.0;
            out_delta = subtract_metrics(cand_m, anchor->base_metrics);
            LOG_INF("[probe %3zu/~%-3zu (%2d%%) | %-26s] %-7s dKLD=%+.5e p95=%+.4e top1=%+.4f dPPL=%+.4f (%zu MiB | %.1fs | elapsed %s | ETA ~%s)%s\n",
                probes_done, denom, pct, tag.c_str(), ggml_type_name(q),
                out_delta.overall.mean_kld, out_delta.overall.p95_kld,
                out_delta.overall.top1_drop, out_delta.overall.delta_ppl,
                total_q_bytes / (1024 * 1024), p_sec, fmt_dur_s(el_sec).c_str(), fmt_dur_s(eta_s).c_str(),
                (!any_loaded ? " [unused-in-decode]" : (all_match_cur ? " [matches-anchor]" : "")));
            return true;
        };

        auto non_anchor_ladder_desc = [&](ggml_type g_anchor_t, ggml_type native_ceil = GGML_TYPE_COUNT) {
            std::vector<ggml_type> out_l;
            const double ceil_bpw = native_ceil != GGML_TYPE_COUNT ? quant_advisor_type_bpw(native_ceil) : 1e9;
            for (const ggml_type q : ladder) {
                if (q != g_anchor_t &&
                    quant_advisor_type_bpw(q) <= ceil_bpw + 1e-6 &&
                    std::find(out_l.begin(), out_l.end(), q) == out_l.end()) {
                    out_l.push_back(q);
                }
            }
            std::stable_sort(out_l.begin(), out_l.end(), [](ggml_type a, ggml_type b) {
                return quant_advisor_type_bpw(a) > quant_advisor_type_bpw(b);
            });
            return out_l;
        };

        const quant_advisor_metrics zero_delta = subtract_metrics(anchor->base_metrics, anchor->base_metrics);

        // 1a. Pooled byte-cap probing: collapse dozens of tiny <0.5% groups into ~3 role pools
        //     (embd_out / attn / shared_ffn) and distribute measured delta proportionally by group bytes.
        std::set<size_t> handled_by_pool;
        if (opts.pool_byte_cap && opts.min_full_probe_share > 0.0) {
            struct bc_pool_key {
                std::string pool_name;
                ggml_type   top_q = GGML_TYPE_COUNT;
                bool operator<(const bc_pool_key & o) const {
                    if (pool_name != o.pool_name) { return pool_name < o.pool_name; }
                    return (int) top_q < (int) o.top_q;
                }
            };
            std::map<bc_pool_key, std::vector<size_t>> pending_pools;
            for (size_t gi = 0; gi < inv.groups.size(); ++gi) {
                const auto & g = inv.groups[gi];
                if (g.pinned || g.layer_begin >= (int32_t) inv.n_layer || in_joint_pair.count(gi)) {
                    continue;
                }
                const double share = (double) group_ref_bytes[gi] / total_trunk_bytes;
                if (share >= opts.min_full_probe_share) {
                    continue;
                }
                const ggml_type g_anchor_t = group_anchor_type[gi];
                const ggml_type g_nceil    = group_native_ceil[gi];
                const auto non_anchor = non_anchor_ladder_desc(g_anchor_t, g_nceil);
                if (std::find(ladder.begin(), ladder.end(), g_anchor_t) != ladder.end() || g_anchor_t == g_nceil) {
                    if (const auto * ex = anchor->find(g.id, g_anchor_t); !ex || !ex->kld_probed) {
                        upsert_probe(g, g_anchor_t, zero_delta, false);
                    }
                }
                handled_by_pool.insert(gi);
                if (non_anchor.empty()) {
                    continue;
                }
                const ggml_type top_q = non_anchor.front();
                if (const auto * ex = anchor->find(g.id, top_q); ex && ex->kld_probed) {
                    continue;
                }
                pending_pools[{ quant_advisor_byte_cap_pool_name(g), top_q }].push_back(gi);
            }

            for (const auto & [pkey, gis] : pending_pools) {
                if (gis.empty()) { continue; }
                const std::string ptag = "POOL-" + pkey.pool_name + " (" + std::to_string(gis.size()) + "g)";
                quant_advisor_metrics pooled_delta;
                if (!eval_groups_at(gis, pkey.top_q, ptag, pooled_delta, err)) {
                    sess.source.clear_native_cache();
                    return false;
                }
                std::vector<size_t> gbytes;
                gbytes.reserve(gis.size());
                for (const size_t gi : gis) {
                    gbytes.push_back(group_ref_bytes[gi]);
                }
                const auto shares = quant_advisor_distribute_pooled_delta(pooled_delta, gbytes);
                for (size_t k = 0; k < gis.size(); ++k) {
                    upsert_probe(inv.groups[gis[k]], pkey.top_q, shares[k], /*interpolated=*/gis.size() > 1);
                }
                if (!opts.sensitivity_path.empty()) {
                    std::string save_err;
                    out.save(opts.sensitivity_path, save_err);
                }
                std::string reset_err;
                sess.reset_incremental_swaps(reset_err);
            }
        }

        // 1b. Standalone trunk groups (not part of a joint FFN pair or pooled byte-cap bucket)
        for (size_t gi = 0; gi < inv.groups.size(); ++gi) {
            const auto & g = inv.groups[gi];
            if (g.pinned || g.layer_begin >= (int32_t) inv.n_layer || in_joint_pair.count(gi) || handled_by_pool.count(gi)) {
                continue;
            }
            const ggml_type g_anchor_t = group_anchor_type[gi];
            const ggml_type g_nceil    = group_native_ceil[gi];
            const auto non_anchor = non_anchor_ladder_desc(g_anchor_t, g_nceil);

            // Always ensure anchor rung entry (delta=0) is recorded if anchor type is in ladder or native ceiling
            if (std::find(ladder.begin(), ladder.end(), g_anchor_t) != ladder.end() || g_anchor_t == g_nceil) {
                if (const auto * ex = anchor->find(g.id, g_anchor_t); !ex || !ex->kld_probed) {
                    upsert_probe(g, g_anchor_t, zero_delta, false);
                }
            }
            if (non_anchor.empty()) {
                continue;
            }

            const double share = (double) group_ref_bytes[gi] / total_trunk_bytes;
            if (opts.min_full_probe_share > 0.0 && share < opts.min_full_probe_share) {
                // Byte-share cap: probe ONLY the highest non-anchor rung (typically q6_K)
                const ggml_type top_q = non_anchor.front();
                if (const auto * ex = anchor->find(g.id, top_q); !ex || !ex->kld_probed) {
                    quant_advisor_metrics delta_m;
                    if (!eval_groups_at({ gi }, top_q, g.id + " byte-cap", delta_m, err)) {
                        sess.source.clear_native_cache();
                        return false;
                    }
                    upsert_probe(g, top_q, delta_m, false);
                    if (!opts.sensitivity_path.empty()) {
                        std::string save_err;
                        out.save(opts.sensitivity_path, save_err);
                    }
                    std::string reset_err;
                    sess.reset_incremental_swaps(reset_err);
                }
                continue;
            }

            // Resume check: skip group if all non-anchor rungs are already populated
            bool all_done = true;
            for (const ggml_type q : non_anchor) {
                if (const auto * ex = anchor->find(g.id, q); !ex || !ex->kld_probed) {
                    all_done = false;
                    break;
                }
            }
            if (all_done) {
                continue;
            }

            try_cache_groups_raw({ gi }, g.id);
            quant_advisor_adaptive_result ares;
            auto probe_cb = [&](ggml_type q, quant_advisor_metrics & out_d, std::string & cb_err) -> bool {
                if (const auto * ex = anchor->find(g.id, q); ex && ex->kld_probed && !ex->interpolated) {
                    out_d = ex->delta;
                    return true;
                }
                if (!eval_groups_at({ gi }, q, g.id, out_d, cb_err)) {
                    return false;
                }
                upsert_probe(g, q, out_d, false);
                if (!opts.sensitivity_path.empty()) {
                    std::string save_err;
                    out.save(opts.sensitivity_path, save_err);
                }
                return true;
            };
            if (!quant_advisor_run_adaptive_ladder(
                    non_anchor, (double) group_ref_bytes[gi], total_trunk_bytes,
                    quant_advisor_type_bpw(g_anchor_t), adaptive_cfg, probe_cb, ares, err)) {
                sess.source.clear_native_cache();
                return false;
            }
            size_t n_interp = 0;
            for (const auto & [q, dm] : ares.deltas) {
                const bool is_interp = (ares.measured.count(q) == 0);
                if (is_interp) {
                    ++n_interp;
                    upsert_probe(g, q, dm, true);
                }
            }
            if (n_interp > 0) {
                LOG_INF("%s: [%s] adaptive summary: %zu measured + %zu rd-interpolated rungs%s\n",
                    __func__, g.id.c_str(), ares.measured.size(), n_interp,
                    ares.stop_type != GGML_TYPE_COUNT
                        ? (std::string(" (slope stop @ ") + ggml_type_name(ares.stop_type) + ")").c_str()
                        : "");
            }
            if (!opts.sensitivity_path.empty()) {
                std::string save_err;
                out.save(opts.sensitivity_path, save_err);
            }
            {
                std::string reset_err;
                sess.reset_incremental_swaps(reset_err);
            }
            sess.source.clear_native_cache();
        }

        // 2. Joint FFN pairs (gate+up+down probed together + 2 gu-only split probes)
        //    Uses async background host-RAM prefetch of band (idx+1) while band (idx) probes on GPUs.
        struct band_prefetch_state {
            size_t pair_idx = SIZE_MAX;
            std::string label;
            std::map<std::string, quant_advisor_source_index::native_cache_entry> map;
            size_t bytes = 0;
            bool ok = false;
        };
        std::future<band_prefetch_state> next_band_fut;
        size_t prefetched_pair_idx = SIZE_MAX;

        auto pair_needs_work = [&](size_t pidx) -> bool {
            const auto & [pg_gu, pg_dn] = joint_pairs[pidx];
            const auto & gg = inv.groups[pg_gu];
            const auto & gd = inv.groups[pg_dn];
            const auto na = non_anchor_ladder_desc(group_anchor_type[pg_gu], group_native_ceil[pg_gu]);
            if (na.empty()) { return false; }
            for (const ggml_type q : na) {
                const auto * eg = anchor->find(gg.id, q);
                const auto * ed = anchor->find(gd.id, q);
                if (!eg || !eg->kld_probed || !ed || !ed->kld_probed) {
                    return true;
                }
            }
            return false;
        };

        auto launch_next_band_prefetch = [&](size_t cur_idx) {
            for (size_t ni = cur_idx + 1; ni < joint_pairs.size(); ++ni) {
                if (!pair_needs_work(ni)) { continue; }
                const auto & [ng_gu, ng_dn] = joint_pairs[ni];
                std::vector<std::string> nnames;
                size_t nest_raw = 0, nmax_sw = 0;
                collect_band_cache_spec({ ng_gu, ng_dn }, nnames, nest_raw, nmax_sw);
                const size_t spare = spare_host_ram_bytes();
                constexpr size_t reserve = 16ull * 1024 * 1024 * 1024;
                if (!nnames.empty() && spare > nest_raw + nmax_sw + reserve) {
                    const size_t budget = spare - nmax_sw - reserve;
                    const std::string nlbl = inv.groups[ng_gu].id.substr(0, inv.groups[ng_gu].id.size() - 3);
                    prefetched_pair_idx = ni;
                    next_band_fut = std::async(std::launch::async,
                        [&src = sess.source, ni, nlbl, nnames = std::move(nnames), budget]() mutable {
                            band_prefetch_state st;
                            st.pair_idx = ni;
                            st.label    = nlbl;
                            std::string perr;
                            st.ok = src.read_native_tensors_into(nnames, budget, st.map, st.bytes, perr);
                            return st;
                        });
                }
                break;
            }
        };

        auto drain_prefetch_on_error = [&]() {
            if (next_band_fut.valid()) {
                try { next_band_fut.get(); } catch (...) {}
            }
            prefetched_pair_idx = SIZE_MAX;
            sess.source.clear_native_cache();
        };

        for (size_t pidx = 0; pidx < joint_pairs.size(); ++pidx) {
            const auto & [gi_gu, gi_dn] = joint_pairs[pidx];
            const auto & g_gu = inv.groups[gi_gu];
            const auto & g_dn = inv.groups[gi_dn];
            const ggml_type g_anchor_t = group_anchor_type[gi_gu];
            const ggml_type g_nceil    = group_native_ceil[gi_gu];
            const auto non_anchor = non_anchor_ladder_desc(g_anchor_t, g_nceil);

            if (std::find(ladder.begin(), ladder.end(), g_anchor_t) != ladder.end() || g_anchor_t == g_nceil) {
                if (const auto * ex = anchor->find(g_gu.id, g_anchor_t); !ex || !ex->kld_probed) {
                    upsert_probe(g_gu, g_anchor_t, zero_delta, false);
                }
                if (const auto * ex = anchor->find(g_dn.id, g_anchor_t); !ex || !ex->kld_probed) {
                    upsert_probe(g_dn, g_anchor_t, zero_delta, false);
                }
            }
            if (non_anchor.empty() || !pair_needs_work(pidx)) {
                continue;
            }

            const std::string band_label = g_gu.id.substr(0, g_gu.id.size() - 3); // strip "_gu"
            if (next_band_fut.valid() && prefetched_pair_idx == pidx) {
                auto st = next_band_fut.get();
                prefetched_pair_idx = SIZE_MAX;
                if (st.ok && !st.map.empty()) {
                    sess.source.install_native_cache(std::move(st.map), st.bytes);
                    LOG_INF("%s: installed async-prefetched raw tensors for JOINT %s (%.2f GiB, 0.0s stall)\n",
                        __func__, band_label.c_str(), (double) st.bytes / (1024.0 * 1024.0 * 1024.0));
                } else {
                    try_cache_groups_raw({ gi_gu, gi_dn }, "JOINT " + band_label);
                }
            } else {
                try_cache_groups_raw({ gi_gu, gi_dn }, "JOINT " + band_label);
            }

            // Overlap NVMe read of band (pidx + 1) with GPU probing of band (pidx)
            if (!next_band_fut.valid()) {
                launch_next_band_prefetch(pidx);
            }

            quant_advisor_adaptive_result jres;
            auto joint_cb = [&](ggml_type q, quant_advisor_metrics & out_d, std::string & cb_err) -> bool {
                return eval_groups_at({ gi_gu, gi_dn }, q, "JOINT " + band_label, out_d, cb_err);
            };
            const double pair_bytes = (double) (group_ref_bytes[gi_gu] + group_ref_bytes[gi_dn]);
            if (!quant_advisor_run_adaptive_ladder(
                    non_anchor, pair_bytes, total_trunk_bytes,
                    quant_advisor_type_bpw(g_anchor_t), adaptive_cfg, joint_cb, jres, err)) {
                drain_prefetch_on_error();
                return false;
            }

            // Pick 2 split rungs from measured smooth rungs: split_hi (near q3_K) and split_lo (lowest measured, e.g. iq1_m)
            std::vector<ggml_type> meas_smooth;
            for (const ggml_type q : jres.measured) {
                if (q != GGML_TYPE_Q2_K) {
                    meas_smooth.push_back(q);
                }
            }
            if (meas_smooth.empty()) {
                meas_smooth.assign(jres.measured.begin(), jres.measured.end());
            }
            std::sort(meas_smooth.begin(), meas_smooth.end(), [](ggml_type a, ggml_type b) {
                return quant_advisor_type_bpw(a) > quant_advisor_type_bpw(b);
            });
            const ggml_type split_lo = meas_smooth.back();
            ggml_type split_hi = split_lo;
            if (meas_smooth.size() >= 2) {
                if (std::find(meas_smooth.begin(), meas_smooth.end(), GGML_TYPE_Q3_K) != meas_smooth.end() &&
                    split_lo != GGML_TYPE_Q3_K) {
                    split_hi = GGML_TYPE_Q3_K;
                } else {
                    double best_d = 1e9;
                    for (const ggml_type q : meas_smooth) {
                        if (q == split_lo) { continue; }
                        const double d = std::abs(quant_advisor_type_bpw(q) - 3.44);
                        if (d < best_d) {
                            best_d   = d;
                            split_hi = q;
                        }
                    }
                }
            }

            auto eval_gu_split = [&](ggml_type st, quant_advisor_metrics & out_d) -> bool {
                if (const auto * ex = anchor->find(g_gu.id, st); ex && ex->kld_probed && !ex->interpolated) {
                    out_d = ex->delta;
                    return true;
                }
                return eval_groups_at({ gi_gu }, st, "SPLIT-GU " + g_gu.id, out_d, err);
            };

            quant_advisor_metrics gu_hi, gu_lo;
            if (!eval_gu_split(split_hi, gu_hi)) {
                drain_prefetch_on_error();
                return false;
            }
            if (split_lo != split_hi) {
                if (!eval_gu_split(split_lo, gu_lo)) {
                    drain_prefetch_on_error();
                    return false;
                }
            } else {
                gu_lo = gu_hi;
            }

            std::map<ggml_type, quant_advisor_metrics> gu_deltas, dn_deltas;
            quant_advisor_split_joint_ffn(jres.deltas, split_hi, gu_hi, split_lo, gu_lo, gu_deltas, dn_deltas);
            for (const auto & [q, gm] : gu_deltas) {
                const bool is_direct = (q == split_hi || q == split_lo);
                upsert_probe(g_gu, q, gm, !is_direct);
            }
            for (const auto & [q, dm] : dn_deltas) {
                upsert_probe(g_dn, q, dm, true);
            }

            LOG_INF("%s: [JOINT %s] done: %zu joint + %d split probes (@ %s/%s) -> populated %zu rungs for %s & %s%s\n",
                __func__, band_label.c_str(), jres.measured.size(), (split_lo != split_hi ? 2 : 1),
                ggml_type_name(split_hi), ggml_type_name(split_lo), jres.deltas.size(),
                g_gu.id.c_str(), g_dn.id.c_str(),
                jres.stop_type != GGML_TYPE_COUNT
                    ? (std::string(" (slope stop @ ") + ggml_type_name(jres.stop_type) + ")").c_str()
                    : "");

            if (!opts.sensitivity_path.empty()) {
                std::string save_err;
                out.save(opts.sensitivity_path, save_err);
            }
            {
                std::string reset_err;
                sess.reset_incremental_swaps(reset_err);
            }
            sess.source.clear_native_cache();
        }
        if (next_band_fut.valid()) {
            try { next_band_fut.get(); } catch (...) {}
        }
    }

    // Optional KV cache precision sweep on the current session
    if (opts.probe_kv) {
        const std::vector<std::pair<ggml_type, ggml_type>> kv_pairs = {
            { GGML_TYPE_F16,  GGML_TYPE_F16  },
            { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 },
            { GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 },
        };
        out.kv_entries.clear();
        for (const auto & [tk, tv] : kv_pairs) {
            if (!sess.rebuild_context(tk, tv, err)) {
                LOG_WRN("%s: skipping KV %s/%s: %s\n", __func__, ggml_type_name(tk), ggml_type_name(tv), err.c_str());
                err.clear();
                continue;
            }
            quant_advisor_metrics kvm;
            if (!sess.evaluate_current(kvm, err)) {
                LOG_WRN("%s: KV eval failed for %s/%s: %s\n", __func__, ggml_type_name(tk), ggml_type_name(tv), err.c_str());
                err.clear();
                continue;
            }
            quant_advisor_kv_entry ke;
            ke.type_k   = tk;
            ke.type_v   = tv;
            ke.eval_ctx = (uint32_t) opts.n_ctx;
            ke.delta    = subtract_metrics(kvm, anchor->base_metrics);
            out.kv_entries.push_back(std::move(ke));
        }
        sess.rebuild_context(GGML_TYPE_F16, GGML_TYPE_F16, err);
    }

    // Optional multi-depth, per-domain, per-quant MTP acceptance sweep (runs only the 1-layer draft head)
    if (opts.probe_mtp && inv.n_layer_nextn > 0 && llama_model_n_layer_nextn(sess.model) > 0 && !sess.ref_corpora.empty()) {
        const int32_t n_mtp_layers = llama_model_n_layer_nextn(sess.model);
        const int32_t n_embd_nextn = llama_model_n_embd_nextn(sess.model);
        const int32_t n_vocab      = llama_vocab_n_tokens(llama_model_get_vocab(sess.model));
        const int32_t max_depth    = std::clamp(opts.mtp_max_depth, 1, 8);
        const int32_t rollout_toks = std::clamp(opts.mtp_rollout_toks, 8, 64);

        // Collect all quantizable MTP tensors and determine MTP quant ladder
        std::vector<std::string> mtp_tensors;
        ggml_type native_mtp_type = GGML_TYPE_COUNT;
        for (const auto & td : inv.tensors) {
            if (td.layer >= (int32_t) inv.n_layer && td.quantizable) {
                const auto copies = llama_quant_get_tensors(sess.model, td.name.c_str());
                if (!copies.empty()) {
                    mtp_tensors.push_back(td.name);
                    if (native_mtp_type == GGML_TYPE_COUNT) {
                        native_mtp_type = copies.front()->type;
                    }
                }
            }
        }

        if (!mtp_tensors.empty() && n_embd_nextn > 0) {
            // Select a concise, informative MTP quant ladder (subset of ladder + native type)
            std::vector<ggml_type> mtp_ladder;
            auto add_mtp_q = [&](ggml_type qt) {
                if (qt != GGML_TYPE_COUNT && std::find(mtp_ladder.begin(), mtp_ladder.end(), qt) == mtp_ladder.end()) {
                    mtp_ladder.push_back(qt);
                }
            };
            const std::vector<ggml_type> preferred_mtp = {
                GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K,
                GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_S, GGML_TYPE_Q3_K, GGML_TYPE_Q2_K,
            };
            for (const ggml_type pq : preferred_mtp) {
                if (std::find(ladder.begin(), ladder.end(), pq) != ladder.end()) {
                    add_mtp_q(pq);
                }
            }
            add_mtp_q(native_mtp_type);
            if (mtp_ladder.empty()) {
                mtp_ladder = ladder;
            }

            // Check if any MTP quant is pending (resumable across interrupted runs)
            bool any_mtp_pending = false;
            for (const ggml_type mq : mtp_ladder) {
                bool found = false;
                for (const auto & ex : out.mtp_entries) {
                    if (ex.anchor_name == anchor->name && ex.mtp_type == mq && !ex.overall.accept_by_depth.empty()) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    any_mtp_pending = true;
                    break;
                }
            }

            if (any_mtp_pending) {
                const auto t_mtp0 = std::chrono::steady_clock::now();
                struct mtp_traj {
                    std::string              corpus_label;
                    std::vector<llama_token> prompt_toks;
                    std::vector<float>       prompt_h;    // [P * n_embd_nextn]
                    std::vector<llama_token> gen_toks;    // [T + D + 1] target greedy tokens
                    std::vector<float>       gen_h;       // [(T + D) * n_embd_nextn]
                };

                auto argmax_tok = [&](const float * logits) -> llama_token {
                    int32_t best = 0;
                    float best_v = logits[0];
                    for (int32_t v = 1; v < n_vocab; ++v) {
                        if (logits[v] > best_v) {
                            best_v = logits[v];
                            best   = v;
                        }
                    }
                    return (llama_token) best;
                };

                // 1. Capture exact target greedy trajectories + h_nextn once across all domains
                std::vector<mtp_traj> trajs;
                const int32_t max_prompts_per_corpus = 2;
                int32_t prompt_len = 256;
                for (const auto & rc : sess.ref_corpora) {
                    prompt_len = std::min(prompt_len, std::max(32, rc.n_ctx / 2));
                }
                const int32_t total_steps = rollout_toks + max_depth;
                const int32_t max_seq_len = prompt_len + total_steps + 2;

                // Ensure target context can hold (prompt_len + total_steps) per sequence
                for (const auto & rc : sess.ref_corpora) {
                    const int32_t np = std::min(rc.n_chunks, max_prompts_per_corpus);
                    for (int32_t c = 0; c < np; ++c) {
                        mtp_traj tr;
                        tr.corpus_label = rc.label;
                        const size_t off = (size_t) c * (size_t) rc.n_ctx;
                        tr.prompt_toks.assign(rc.tokens.begin() + off, rc.tokens.begin() + off + prompt_len);
                        tr.prompt_h.resize((size_t) prompt_len * (size_t) n_embd_nextn);
                        tr.gen_toks.resize((size_t) total_steps + 1);
                        tr.gen_h.resize((size_t) total_steps * (size_t) n_embd_nextn);
                        trajs.push_back(std::move(tr));
                    }
                }

                // Batch capture up to active_pack trajectories at once
                const int32_t cap_pack = std::max(1, std::min<int32_t>(sess.active_pack, (int32_t) trajs.size()));
                const uint32_t need_ctx = (uint32_t) (max_seq_len * cap_pack);
                if (llama_n_ctx(sess.ctx) < need_ctx) {
                    sess.cparams.n_ctx     = need_ctx;
                    sess.cparams.n_batch   = std::max(sess.cparams.n_batch, (uint32_t) (prompt_len * cap_pack));
                    sess.cparams.n_ubatch  = std::min(sess.cparams.n_batch, 4096u);
                    sess.cparams.n_seq_max = std::max(sess.cparams.n_seq_max, (uint32_t) cap_pack);
                    std::string rerr;
                    sess.rebuild_context(GGML_TYPE_F16, GGML_TYPE_F16, rerr);
                }

                llama_set_embeddings_nextn(sess.ctx, true, /*masked*/ false);
                bool traj_ok = true;
                for (size_t t0 = 0; t0 < trajs.size() && traj_ok; t0 += (size_t) cap_pack) {
                    const int32_t bs = (int32_t) std::min<size_t>((size_t) cap_pack, trajs.size() - t0);
                    llama_memory_clear(llama_get_memory(sess.ctx), true);

                    // Prefill all `bs` prompts in one batched decode
                    llama_batch pbatch = llama_batch_init(bs * prompt_len, 0, 1);
                    pbatch.n_tokens = 0;
                    for (int32_t b = 0; b < bs; ++b) {
                        const auto & tr = trajs[t0 + b];
                        for (int32_t p = 0; p < prompt_len; ++p) {
                            const int32_t idx = pbatch.n_tokens++;
                            pbatch.token[idx]     = tr.prompt_toks[p];
                            pbatch.pos[idx]       = p;
                            pbatch.n_seq_id[idx]  = 1;
                            pbatch.seq_id[idx][0] = b;
                            pbatch.logits[idx]    = (p == prompt_len - 1) ? 1 : 0;
                        }
                    }
                    if (llama_decode(sess.ctx, pbatch) != 0) {
                        traj_ok = false;
                        llama_batch_free(pbatch);
                        break;
                    }
                    for (int32_t b = 0; b < bs; ++b) {
                        auto & tr = trajs[t0 + b];
                        const int32_t base_idx = b * prompt_len;
                        for (int32_t p = 0; p < prompt_len; ++p) {
                            const float * hr = llama_get_embeddings_nextn_ith(sess.ctx, base_idx + p);
                            if (!hr) { traj_ok = false; break; }
                            std::memcpy(tr.prompt_h.data() + (size_t) p * (size_t) n_embd_nextn, hr, (size_t) n_embd_nextn * sizeof(float));
                        }
                        const float * lg = llama_get_logits_ith(sess.ctx, base_idx + prompt_len - 1);
                        if (!lg) { traj_ok = false; break; }
                        tr.gen_toks[0] = argmax_tok(lg);
                    }
                    llama_batch_free(pbatch);

                    // Roll out `total_steps` greedy target tokens batched across `bs` sequences
                    llama_batch gbatch = llama_batch_init(bs, 0, 1);
                    for (int32_t s = 0; s < total_steps && traj_ok; ++s) {
                        gbatch.n_tokens = bs;
                        for (int32_t b = 0; b < bs; ++b) {
                            gbatch.token[b]     = trajs[t0 + b].gen_toks[s];
                            gbatch.pos[b]       = prompt_len + s;
                            gbatch.n_seq_id[b]  = 1;
                            gbatch.seq_id[b][0] = b;
                            gbatch.logits[b]    = 1;
                        }
                        if (llama_decode(sess.ctx, gbatch) != 0) {
                            traj_ok = false;
                            break;
                        }
                        for (int32_t b = 0; b < bs; ++b) {
                            const float * hr = llama_get_embeddings_nextn_ith(sess.ctx, b);
                            const float * lg = llama_get_logits_ith(sess.ctx, b);
                            if (!hr || !lg) { traj_ok = false; break; }
                            std::memcpy(trajs[t0 + b].gen_h.data() + (size_t) s * (size_t) n_embd_nextn, hr, (size_t) n_embd_nextn * sizeof(float));
                            trajs[t0 + b].gen_toks[s + 1] = argmax_tok(lg);
                        }
                    }
                    llama_batch_free(gbatch);
                }
                llama_set_embeddings_nextn(sess.ctx, false, false);

                if (traj_ok && !trajs.empty()) {
                    const double t_traj_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_mtp0).count();
                    LOG_INF("%s: captured %zu target MTP trajectories (%d prompts x %d rollout steps, max_depth=%d) in %.1fs\n",
                        __func__, trajs.size(), (int) trajs.size(), rollout_toks, max_depth, t_traj_s);

                    // Cache raw native source tensors for MTP layers so quant swaps are instant
                    {
                        std::string cache_err;
                        const size_t spare = spare_host_ram_bytes();
                        if (spare > 8ull * 1024 * 1024 * 1024) {
                            sess.source.cache_native_tensors(mtp_tensors, spare - 8ull * 1024 * 1024 * 1024, cache_err);
                        }
                    }

                    const std::vector<float> zero_h((size_t) n_embd_nextn, 0.0f);

                    for (const ggml_type mq : mtp_ladder) {
                        bool already_done = false;
                        for (const auto & ex : out.mtp_entries) {
                            if (ex.anchor_name == anchor->name && ex.mtp_type == mq && !ex.overall.accept_by_depth.empty()) {
                                already_done = true;
                                break;
                            }
                        }
                        if (already_done) {
                            continue;
                        }

                        const auto t_mq0 = std::chrono::steady_clock::now();
                        std::map<std::string, ggml_type> mtp_ov;
                        if (mq != native_mtp_type || sess.source.has_lora) {
                            for (const auto & tname : mtp_tensors) {
                                mtp_ov[tname] = mq;
                            }
                        }
                        size_t n_sw = 0;
                        bool need_rebuild = false;
                        std::string sw_err;
                        if (!mtp_ov.empty()) {
                            if (!sess.active_guard.apply_delta(
                                    sess.model, sess.source, sess.has_imatrix ? &sess.imatrix : nullptr,
                                    mtp_ov, need_rebuild, n_sw, sw_err, sess.n_quant_threads)) {
                                LOG_WRN("%s: skipping MTP quant %s (swap failed: %s)\n", __func__, ggml_type_name(mq), sw_err.c_str());
                                continue;
                            }
                        } else {
                            sess.active_guard.restore(sw_err);
                        }

                        // Create 1-layer LLAMA_CONTEXT_TYPE_MTP draft context
                        const int32_t d_pack = std::max(1, std::min<int32_t>(cap_pack, (int32_t) trajs.size()));
                        llama_context_params dparams = llama_context_default_params();
                        dparams.ctx_type        = LLAMA_CONTEXT_TYPE_MTP;
                        dparams.n_ctx           = (uint32_t) ((max_seq_len + 8) * d_pack);
                        dparams.n_batch         = (uint32_t) ((max_seq_len + 8) * d_pack);
                        dparams.n_ubatch        = std::min(dparams.n_batch, 4096u);
                        dparams.n_seq_max       = (uint32_t) d_pack;
                        dparams.n_threads       = sess.n_threads;
                        dparams.n_threads_batch = sess.n_threads;
                        dparams.op_offload      = sess.cparams.op_offload;
                        dparams.ctx_other       = sess.ctx;

                        llama_context * ctx_dft = llama_init_from_model(sess.model, dparams);
                        if (!ctx_dft) {
                            LOG_WRN("%s: failed to initialize LLAMA_CONTEXT_TYPE_MTP for %s; skipping MTP probe\n",
                                __func__, ggml_type_name(mq));
                            break;
                        }
                        const bool is_mem_shared = (llama_get_ctx_other(ctx_dft) == sess.ctx);
                        if (is_mem_shared) {
                            LOG_WRN("%s: shared-KV MTP architecture detected; skipping standalone cached-trajectory MTP probe\n", __func__);
                            llama_free(ctx_dft);
                            break;
                        }
                        const bool chain_heads = (n_mtp_layers > 1);
                        const int32_t eff_depth = chain_heads ? std::min(max_depth, n_mtp_layers) : max_depth;
                        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

                        struct mtp_accum {
                            std::vector<uint64_t> cum_hits;
                            uint64_t              n_pos = 0;
                        };
                        mtp_accum tot_acc;
                        tot_acc.cum_hits.assign((size_t) eff_depth, 0);
                        std::map<std::string, mtp_accum> by_corp_acc;

                        common_batch dbatch(ctx_dft);
                        bool dft_ok = true;

                        for (size_t t0 = 0; t0 < trajs.size() && dft_ok; t0 += (size_t) d_pack) {
                            const int32_t bs = (int32_t) std::min<size_t>((size_t) d_pack, trajs.size() - t0);
                            auto * mem_dft = llama_get_memory(ctx_dft);
                            llama_memory_clear(mem_dft, true);

                            // Prefill ctx_dft KV with prompt tokens [0..prompt_len-1] paired with shifted h_nextn
                            dbatch.clear();
                            for (int32_t b = 0; b < bs; ++b) {
                                const auto & tr = trajs[t0 + b];
                                for (int32_t p = 0; p < prompt_len; ++p) {
                                    const int32_t idx = dbatch.add(tr.prompt_toks[p], p, b, false);
                                    const float * h_row = (p == 0) ? zero_h.data() : (tr.prompt_h.data() + (size_t) (p - 1) * (size_t) n_embd_nextn);
                                    dbatch.set_embd_state(idx, { h_row, 1, (size_t) n_embd_nextn });
                                }
                            }
                            for (int32_t head = 0; head < (chain_heads ? n_mtp_layers : 1) && dft_ok; ++head) {
                                if (chain_heads) {
                                    llama_memory_clear(mem_dft, true);
                                    llama_set_nextn_layer_offset(ctx_dft, head);
                                }
                                if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, dbatch.get()) != 0) {
                                    dft_ok = false;
                                }
                            }
                            if (chain_heads) {
                                llama_set_nextn_layer_offset(ctx_dft, 0);
                            }

                            // Roll out eff_depth speculative steps from every target position s = 0..rollout_toks-1
                            std::vector<std::vector<float>> chain_h_buf(bs);
                            std::vector<std::vector<llama_token>> chain_tok_buf(bs);
                            std::vector<float> cur_h((size_t) bs * (size_t) n_embd_nextn);
                            std::vector<llama_token> cur_tok(bs);
                            std::vector<int32_t> out_idx(bs, -1);

                            for (int32_t s = 0; s < rollout_toks && dft_ok; ++s) {
                                const int32_t pos0 = prompt_len + s;
                                std::vector<bool> still_match(bs, true);

                                for (int32_t b = 0; b < bs; ++b) {
                                    const auto & tr = trajs[t0 + b];
                                    const float * h0 = (s == 0)
                                        ? (tr.prompt_h.data() + (size_t) (prompt_len - 1) * (size_t) n_embd_nextn)
                                        : (tr.gen_h.data()    + (size_t) (s - 1) * (size_t) n_embd_nextn);
                                    std::memcpy(cur_h.data() + (size_t) b * (size_t) n_embd_nextn, h0, (size_t) n_embd_nextn * sizeof(float));
                                    cur_tok[b] = tr.gen_toks[s];
                                    if (chain_heads) {
                                        chain_h_buf[b].assign(h0, h0 + n_embd_nextn);
                                        chain_tok_buf[b].assign(1, cur_tok[b]);
                                    }
                                }

                                for (int32_t d = 0; d < eff_depth && dft_ok; ++d) {
                                    dbatch.clear();
                                    if (chain_heads) {
                                        for (int32_t b = 0; b < bs; ++b) {
                                            llama_memory_seq_rm(mem_dft, b, pos0, -1);
                                        }
                                        llama_set_nextn_layer_offset(ctx_dft, d);
                                        for (int32_t b = 0; b < bs; ++b) {
                                            const int32_t n_rows = (int32_t) chain_tok_buf[b].size();
                                            for (int32_t r = 0; r < n_rows; ++r) {
                                                const int32_t idx = dbatch.add(chain_tok_buf[b][r], pos0 + r, b, r == n_rows - 1);
                                                dbatch.set_embd_state(idx, { chain_h_buf[b].data() + (size_t) r * (size_t) n_embd_nextn, 1, (size_t) n_embd_nextn });
                                                out_idx[b] = idx;
                                            }
                                        }
                                    } else {
                                        for (int32_t b = 0; b < bs; ++b) {
                                            const int32_t idx = dbatch.add(cur_tok[b], pos0 + d, b, true);
                                            dbatch.set_embd_state(idx, { cur_h.data() + (size_t) b * (size_t) n_embd_nextn, 1, (size_t) n_embd_nextn });
                                            out_idx[b] = idx;
                                        }
                                    }

                                    if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, dbatch.get()) != 0) {
                                        dft_ok = false;
                                        break;
                                    }

                                    for (int32_t b = 0; b < bs; ++b) {
                                        const auto & tr = trajs[t0 + b];
                                        const float * lg = llama_get_logits_ith(ctx_dft, out_idx[b]);
                                        const float * hr = llama_get_embeddings_nextn_ith(ctx_dft, out_idx[b]);
                                        if (!lg || !hr) { dft_ok = false; break; }
                                        const llama_token pred = argmax_tok(lg);
                                        if (still_match[b] && pred == tr.gen_toks[s + 1 + d]) {
                                            tot_acc.cum_hits[d]++;
                                            auto & ca = by_corp_acc[tr.corpus_label];
                                            if (ca.cum_hits.empty()) { ca.cum_hits.assign((size_t) eff_depth, 0); }
                                            ca.cum_hits[d]++;
                                        } else {
                                            still_match[b] = false;
                                        }
                                        cur_tok[b] = pred;
                                        std::memcpy(cur_h.data() + (size_t) b * (size_t) n_embd_nextn, hr, (size_t) n_embd_nextn * sizeof(float));
                                        if (chain_heads) {
                                            chain_tok_buf[b].push_back(pred);
                                            chain_h_buf[b].insert(chain_h_buf[b].end(), hr, hr + n_embd_nextn);
                                        }
                                    }
                                }

                                for (int32_t b = 0; b < bs; ++b) {
                                    tot_acc.n_pos++;
                                    auto & ca = by_corp_acc[trajs[t0 + b].corpus_label];
                                    if (ca.cum_hits.empty()) { ca.cum_hits.assign((size_t) eff_depth, 0); }
                                    ca.n_pos++;
                                }

                                // Trim speculative draft KV entries [pos0+1, -1) while keeping true pos0 KV intact!
                                if (chain_heads) {
                                    llama_set_nextn_layer_offset(ctx_dft, 0);
                                    for (int32_t b = 0; b < bs; ++b) {
                                        llama_memory_seq_rm(mem_dft, b, pos0, -1);
                                    }
                                    // Re-insert true step s across all heads
                                    dbatch.clear();
                                    for (int32_t b = 0; b < bs; ++b) {
                                        const auto & tr = trajs[t0 + b];
                                        const float * h0 = (s == 0)
                                            ? (tr.prompt_h.data() + (size_t) (prompt_len - 1) * (size_t) n_embd_nextn)
                                            : (tr.gen_h.data()    + (size_t) (s - 1) * (size_t) n_embd_nextn);
                                        const int32_t idx = dbatch.add(tr.gen_toks[s], pos0, b, false);
                                        dbatch.set_embd_state(idx, { h0, 1, (size_t) n_embd_nextn });
                                    }
                                    for (int32_t head = 0; head < n_mtp_layers && dft_ok; ++head) {
                                        llama_set_nextn_layer_offset(ctx_dft, head);
                                        if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, dbatch.get()) != 0) {
                                            dft_ok = false;
                                        }
                                    }
                                    llama_set_nextn_layer_offset(ctx_dft, 0);
                                } else {
                                    for (int32_t b = 0; b < bs; ++b) {
                                        if (!llama_memory_seq_rm(mem_dft, b, pos0 + 1, -1)) {
                                            dft_ok = false;
                                            break;
                                        }
                                    }
                                }
                            }
                        }

                        llama_free(ctx_dft);

                        if (dft_ok && tot_acc.n_pos > 0) {
                            auto finalize_acc = [&](const mtp_accum & a) {
                                quant_advisor_mtp_corpus_stats st;
                                st.n_positions = (uint32_t) a.n_pos;
                                double prev_c = 1.0;
                                for (int32_t d = 0; d < eff_depth; ++d) {
                                    const double c = (double) a.cum_hits[d] / (double) a.n_pos;
                                    const double cond = prev_c > 1e-9 ? std::clamp(c / prev_c, 0.0, 1.0) : 0.0;
                                    st.cum_by_depth.push_back(c);
                                    st.accept_by_depth.push_back(cond);
                                    prev_c = c;
                                }
                                return st;
                            };

                            quant_advisor_mtp_entry me;
                            me.anchor_name = anchor->name;
                            me.mtp_type    = mq;
                            me.overall     = finalize_acc(tot_acc);
                            for (const auto & [clab, ca] : by_corp_acc) {
                                if (ca.n_pos > 0) {
                                    me.by_corpus[clab] = finalize_acc(ca);
                                }
                            }
                            me.mtp_accept = !me.overall.accept_by_depth.empty() ? me.overall.accept_by_depth[0] : 0.75;
                            // Fit geometric summary decay from accept_by_depth[1..] relative to depth 1
                            if (me.overall.accept_by_depth.size() >= 2 && me.mtp_accept > 1e-6) {
                                double rsum = 0.0;
                                int rcnt = 0;
                                for (size_t d = 1; d < me.overall.accept_by_depth.size(); ++d) {
                                    if (me.overall.accept_by_depth[d - 1] > 1e-6) {
                                        rsum += std::clamp(me.overall.accept_by_depth[d] / me.overall.accept_by_depth[d - 1], 0.0, 1.0);
                                        ++rcnt;
                                    }
                                }
                                me.mtp_decay = rcnt > 0 ? (rsum / (double) rcnt) : 0.85;
                            }

                            // Upsert into out.mtp_entries
                            bool replaced = false;
                            for (auto & ex : out.mtp_entries) {
                                if (ex.anchor_name == me.anchor_name && ex.mtp_type == me.mtp_type) {
                                    ex = me;
                                    replaced = true;
                                    break;
                                }
                            }
                            if (!replaced) {
                                out.mtp_entries.push_back(me);
                            }

                            const double mq_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_mq0).count();
                            std::ostringstream ds;
                            for (size_t d = 0; d < me.overall.cum_by_depth.size(); ++d) {
                                if (d > 0) { ds << " "; }
                                char b[48];
                                std::snprintf(b, sizeof(b), "d%zu=%.0f%%(%.0f%%)",
                                    d + 1, me.overall.accept_by_depth[d] * 100.0, me.overall.cum_by_depth[d] * 100.0);
                                ds << b;
                            }
                            LOG_INF("%s: [MTP %-6s] %s | E[tok/step]@d3=%.2f @d%d=%.2f (%.1fs)\n",
                                __func__, ggml_type_name(mq), ds.str().c_str(),
                                me.overall.tokens_per_step(std::min<uint32_t>(3u, (uint32_t) eff_depth)),
                                eff_depth, me.overall.tokens_per_step((uint32_t) eff_depth), mq_sec);

                            if (!opts.sensitivity_path.empty()) {
                                std::string save_err;
                                out.save(opts.sensitivity_path, save_err);
                            }
                        }
                    }

                    std::string rerr;
                    sess.reset_incremental_swaps(rerr);
                    sess.source.clear_native_cache();
                } else {
                    LOG_WRN("%s: target trajectory capture for MTP probe failed; skipping MTP sweep\n", __func__);
                }
            }
        }
    }

    if (!opts.sensitivity_path.empty()) {
        if (!out.save(opts.sensitivity_path, err)) {
            return false;
        }
    }
    return true;
}

bool quant_advisor_profile(const quant_advisor_profile_options & opts,
                           quant_advisor_sensitivity & out,
                           std::string & err) {
    quant_advisor_inventory inv;
    if (!inv.load(opts.inventory_path, err)) {
        return false;
    }

    // Load existing sensitivity.json if present so new anchors/probes append cleanly
    out = quant_advisor_sensitivity{};
    if (!opts.sensitivity_path.empty() && std::filesystem::exists(opts.sensitivity_path)) {
        std::string ignore;
        out.load(opts.sensitivity_path, ignore);
    }
    out.version    = 1;
    out.model_name = inv.model_name;

    const std::vector<ggml_type> ladder = opts.ladder.empty() ? quant_advisor_default_ladder() : opts.ladder;

    quant_advisor_blended_imatrix blended;
    bool has_imat = false;
    if (!opts.imatrix_sources.empty()) {
        if (!quant_advisor_blend_imatrix(opts.imatrix_sources, blended, err)) {
            return false;
        }
        has_imat               = true;
        out.imatrix_blend_hash = blended.blend_hash;
        out.imatrix_blend      = blended.weights;
    }

    const std::string anchor_name = opts.anchor_name.empty() ? "anchor_default" : opts.anchor_name;
    quant_advisor_anchor * anchor = out.find_anchor(anchor_name);
    if (!anchor) {
        quant_advisor_anchor a;
        a.name = anchor_name;
        out.anchors.push_back(std::move(a));
        anchor = &out.anchors.back();
    }

    if (!opts.skip_mse) {
        quant_advisor_source_index src_idx;
        if (!src_idx.open(opts.source_gguf_path, err, opts.source_opts)) {
            return false;
        }
        LOG_INF("%s: computing Tier-0 CPU imatrix-MSE across %zu groups x %zu quant types\n",
            __func__, inv.groups.size(), ladder.size());
        size_t g_done = 0;
        for (const auto & g : inv.groups) {
            if (g.pinned) {
                continue;
            }
            std::vector<double> total_mse(ladder.size(), 0.0);
            std::vector<size_t> total_bytes(ladder.size(), 0);
            size_t total_elems = 0;
            for (const size_t ti : g.tensor_indices) {
                const auto & td = inv.tensors[ti];
                if (!td.quantizable) {
                    const size_t fb = quant_advisor_tensor_nbytes(td.ne, td.fixed_type);
                    for (size_t k = 0; k < ladder.size(); ++k) {
                        total_bytes[k] += fb;
                    }
                    continue;
                }
                std::vector<double> mses;
                std::vector<size_t> qbs;
                std::vector<float> imp = has_imat ? blended.importance_for(td.name) : std::vector<float>{};
                if (!src_idx.compute_imatrix_mse_multi(td.name, ladder, imp, mses, qbs, err, opts.n_threads)) {
                    return false;
                }
                const size_t ne = (size_t) td.n_elements();
                total_elems += ne;
                for (size_t k = 0; k < ladder.size(); ++k) {
                    total_mse[k]   += mses[k] * (double) ne;
                    total_bytes[k] += qbs[k];
                }
            }
            for (size_t k = 0; k < ladder.size(); ++k) {
                quant_advisor_probe_entry pe;
                pe.group_id    = g.id;
                pe.type        = ladder[k];
                pe.bytes       = total_bytes[k];
                pe.imatrix_mse = total_elems > 0 ? total_mse[k] / (double) total_elems : 0.0;
                pe.kld_probed  = false;
                anchor->upsert(pe);
            }
            LOG_INF("%s:   [MSE %2zu/%zu] %-18s done\n", __func__, ++g_done, inv.groups.size(), g.id.c_str());
        }
        src_idx.close();
    }

    if (opts.mse_only) {
        if (!opts.sensitivity_path.empty()) {
            return out.save(opts.sensitivity_path, err);
        }
        return true;
    }

    const bool want_load_mtp = opts.probe_mtp && inv.n_layer_nextn > 0;
    quant_advisor_eval_session sess;
    if (!sess.init(opts.work_model_path, opts.source_gguf_path, opts.ref_model_path,
                   opts.imatrix_sources, opts.corpora, opts.n_ctx, opts.n_batch,
                   opts.n_gpu_layers, opts.n_threads, err, opts.source_opts,
                   opts.parse_special, opts.save_ref_logits_path, opts.load_ref_logits_path,
                   opts.tensor_buft_overrides, /*skip_determinism_check=*/false,
                   opts.pack_chunks, opts.op_offload, opts.n_quant_threads, opts.work_model_type,
                   want_load_mtp, opts.split_mode)) {
        return false;
    }
    return quant_advisor_profile_with_session(opts, inv, sess, out, anchor, ladder, err);
}

bool quant_advisor_eval_gguf(const quant_advisor_eval_gguf_options & opts,
                             quant_advisor_metrics & out,
                             std::string & err) {
    if (opts.model_path.empty()) {
        err = "model_path is required for eval-gguf";
        return false;
    }
    if (opts.load_ref_logits_path.empty() && opts.corpora.empty()) {
        err = "eval-gguf requires either --load-ref-logits or --corpora";
        return false;
    }
    const bool capture_only = !opts.save_ref_logits_path.empty() && opts.ref_model_path.empty() && opts.load_ref_logits_path.empty();
    quant_advisor_eval_session sess;
    if (!sess.init(opts.model_path, /*source_gguf_path=*/"", opts.ref_model_path,
                   /*imatrix_sources=*/{}, opts.corpora, opts.n_ctx, opts.n_batch,
                   opts.n_gpu_layers, opts.n_threads, err, {},
                   opts.parse_special, opts.save_ref_logits_path, opts.load_ref_logits_path,
                   opts.tensor_buft_overrides, /*skip_determinism_check=*/true,
                   opts.pack_chunks, opts.op_offload, /*n_quant_threads_in=*/0, /*work_model_type=*/"",
                   /*load_mtp=*/false, opts.split_mode)) {
        return false;
    }
    if (capture_only) {
        out = quant_advisor_metrics{};
        return true;
    }
    if (opts.type_k != GGML_TYPE_F16 || opts.type_v != GGML_TYPE_F16) {
        if (!sess.rebuild_context(opts.type_k, opts.type_v, err)) {
            return false;
        }
    }
    return sess.evaluate_current(out, err);
}

std::vector<std::vector<size_t>> quant_advisor_partition_windows(
        const quant_advisor_inventory & inv,
        const std::map<std::string, std::string> & base_group_types,
        ggml_type bg_type,
        size_t budget_bytes) {
    auto group_delta = [&](size_t gi) -> size_t {
        const auto & g = inv.groups[gi];
        const auto it = base_group_types.find(g.id);
        const ggml_type bt = it != base_group_types.end() ? quant_advisor_parse_type(it->second) : GGML_TYPE_Q2_K;
        const size_t b_bg  = inv.group_bytes(g, bg_type);
        const size_t b_cur = inv.group_bytes(g, bt != GGML_TYPE_COUNT ? bt : GGML_TYPE_Q2_K);
        return b_bg > b_cur ? (b_bg - b_cur) : 0;
    };

    auto group_exec_regime = [&](size_t gi) -> uint32_t {
        const auto & g = inv.groups[gi];
        if (g.layer_begin >= 0 && (size_t) g.layer_begin < inv.layer_exec_count.size()) {
            return std::max(1u, inv.layer_exec_count[(size_t) g.layer_begin]);
        }
        return 1u;
    };

    // Group movable bands sharing the exact same [layer_begin, layer_end) so gate_up + down stay paired
    struct atomic_span {
        int32_t             layer_begin = -1;
        int32_t             layer_end   = -1;
        uint32_t            exec_regime = 1;
        std::vector<size_t> group_indices;
        size_t              delta_bytes = 0;
    };
    std::map<std::pair<int32_t, int32_t>, atomic_span> by_span;
    for (size_t gi = 0; gi < inv.groups.size(); ++gi) {
        const auto & g = inv.groups[gi];
        if (g.pinned || g.layer_begin >= (int32_t) inv.n_layer) {
            continue;
        }
        auto & sp = by_span[{ g.layer_begin, g.layer_end }];
        sp.layer_begin = g.layer_begin;
        sp.layer_end   = g.layer_end;
        sp.exec_regime = group_exec_regime(gi);
        sp.group_indices.push_back(gi);
        sp.delta_bytes += group_delta(gi);
    }

    // Flatten spans; if a paired span alone exceeds budget_bytes, split it into single groups so we never OOM
    std::vector<atomic_span> blocks;
    for (auto & [_, sp] : by_span) {
        if (budget_bytes > 0 && sp.delta_bytes > budget_bytes && sp.group_indices.size() > 1) {
            for (const size_t gi : sp.group_indices) {
                atomic_span single;
                single.layer_begin   = sp.layer_begin;
                single.layer_end     = sp.layer_end;
                single.exec_regime   = sp.exec_regime;
                single.group_indices = { gi };
                single.delta_bytes   = group_delta(gi);
                blocks.push_back(std::move(single));
            }
        } else {
            blocks.push_back(std::move(sp));
        }
    }

    std::vector<std::vector<size_t>> windows;
    std::vector<size_t> cur_win;
    size_t   cur_bytes  = 0;
    uint32_t cur_regime = 0;

    for (const auto & blk : blocks) {
        const bool regime_switch = !cur_win.empty() && (blk.exec_regime != cur_regime);
        const bool over_budget   = !cur_win.empty() && budget_bytes > 0 && (cur_bytes + blk.delta_bytes > budget_bytes);
        if (regime_switch || over_budget) {
            windows.push_back(std::move(cur_win));
            cur_win.clear();
            cur_bytes = 0;
        }
        if (cur_win.empty()) {
            cur_regime = blk.exec_regime;
        }
        cur_win.insert(cur_win.end(), blk.group_indices.begin(), blk.group_indices.end());
        cur_bytes += blk.delta_bytes;
    }
    if (!cur_win.empty()) {
        windows.push_back(std::move(cur_win));
    }
    return windows;
}

bool quant_advisor_run_baseline(const quant_advisor_baseline_options & opts, std::string & err) {
    if (opts.source_path.empty() || opts.out_dir.empty()) {
        err = "baseline requires --source and --out-dir";
        return false;
    }
#ifndef _WIN32
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
#endif
    ggml_backend_load_all();

    std::error_code ec;
    std::filesystem::create_directories(opts.out_dir, ec);
    const std::filesystem::path out_dir(opts.out_dir);

    quant_advisor_source_index src;
    if (!src.open(opts.source_path, err, opts.source_opts)) {
        return false;
    }

    // Silence high-volume DEBUG/KV/sched_reserve chatter during baseline imatrix & ref capture
    scoped_quiet_llama_log quiet_log;

    const ggml_type resolved_type = quant_advisor_resolve_baseline_type(opts.baseline_type, src);
    const std::string type_name   = ggml_type_name(resolved_type);
    LOG_INF("%s: baseline resolved dtype=%s from source %s\n", __func__, type_name.c_str(), opts.source_path.c_str());

    // 1. Metadata-only skeleton GGUF (~5 MB) + quant-invariant inventory.json
    std::string skel_path;
    if (std::filesystem::is_directory(opts.source_path)) {
        skel_path = (out_dir / ("skeleton-" + type_name + ".gguf")).string();
        if (!std::filesystem::is_regular_file(skel_path) || opts.force_rerun) {
            if (!quant_advisor_generate_skeleton_gguf(opts.source_path, skel_path, type_name, type_name, opts.source_opts, err)) {
                return false;
            }
        }
    } else {
        skel_path = opts.source_path;
    }

    quant_advisor_inventory inv;
    const std::string inv_path = (out_dir / "inventory.json").string();
    {
        quant_advisor_inspect_options iopts;
        iopts.model_path      = skel_path;
        iopts.layer_band_size = opts.layer_band_size;
        iopts.with_graph      = true;
        if (!quant_advisor_inspect(iopts, inv, err)) {
            return false;
        }
        if (!inv.save(inv_path, err)) {
            return false;
        }
    }

    // Build exact layer execution sequence from inv.layer_exec_count (handles looped blocks like blk.26..53)
    std::vector<int32_t> exec_order;
    if (!inv.layer_exec_count.empty()) {
        size_t i = 0;
        while (i < inv.layer_exec_count.size()) {
            const uint32_t mult = std::max(1u, inv.layer_exec_count[i]);
            if (mult == 1u) {
                exec_order.push_back((int32_t) i);
                ++i;
            } else {
                size_t j = i;
                while (j < inv.layer_exec_count.size() && inv.layer_exec_count[j] == mult) {
                    ++j;
                }
                for (uint32_t rep = 0; rep < mult; ++rep) {
                    for (size_t k = i; k < j; ++k) {
                        exec_order.push_back((int32_t) k);
                    }
                }
                i = j;
            }
        }
    }

    // 2. Load zero-disk baseline model (auto Tier A VRAM / Tier B VRAM+RAM / Tier C 2-slot Ring Stream)
    quant_advisor_stream_model stream;
    {
        quant_advisor_stream_options sopts;
        sopts.source_path        = opts.source_path;
        sopts.skeleton_gguf_path = skel_path;
        sopts.baseline_type      = type_name;
        sopts.n_gpu_layers       = opts.n_gpu_layers;
        sopts.split_mode         = opts.split_mode;
        sopts.n_quant_threads    = opts.n_quant_threads;
        sopts.ram_reserve_gib    = opts.ram_reserve_gib;
        sopts.vram_reserve_gib   = opts.vram_reserve_gib;
        sopts.source_opts        = opts.source_opts;
        sopts.layer_exec_order   = exec_order;
        if (!stream.load(sopts, src, err)) {
            return false;
        }
    }

    const int eff_cpus = detect_effective_cpus();
    const int nt       = opts.n_threads > 0 ? opts.n_threads : ((opts.n_gpu_layers != 0) ? std::min(eff_cpus, 8) : std::max(1, eff_cpus - 1));
    const llama_vocab * vocab = llama_model_get_vocab(stream.model);
    const int32_t n_vocab     = llama_vocab_n_tokens(vocab);

    // Helper: create context with packed chunks + flash attention + stream/imatrix callback.
    // Keeps n_batch == seq_ctx * p (so llama_decode accepts packed batches), caps n_ubatch <= 4096
    // for long-context imatrix to bound compute buffer VRAM, and auto-halves pack down to 1 on OOM.
    auto make_ctx = [&](int32_t seq_ctx, int requested_pack, quant_advisor_imatrix_collector * col, int & actual_pack_out, int max_chunks_hint = 24) -> llama_context * {
        stream.imatrix_collector = col;
        int p = (requested_pack <= 0)
            ? compute_auto_pack_chunks(seq_ctx, n_vocab, std::max(1, max_chunks_hint), /*need_all_logits=*/(col == nullptr))
            : std::max(1, requested_pack);
        while (p >= 1) {
            llama_context_params cp  = llama_context_default_params();
            cp.n_ctx                 = (uint32_t) (seq_ctx * p);
            cp.n_batch               = (uint32_t) (seq_ctx * p);
            cp.n_ubatch              = (col != nullptr && seq_ctx >= 4096)
                ? std::min<uint32_t>(cp.n_batch, 4096u)
                : cp.n_batch;
            cp.n_seq_max             = (uint32_t) p;
            cp.n_outputs_max         = 0;
            cp.n_outputs_max_per_seq = 0;
            cp.n_threads             = nt;
            cp.n_threads_batch       = nt;
            cp.op_offload            = opts.op_offload;
            cp.flash_attn_type       = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.type_k                = GGML_TYPE_F16;
            cp.type_v                = GGML_TYPE_F16;
            stream.attach_eval_callback(cp);
            llama_context * lctx = llama_init_from_model(stream.model, cp);
            if (lctx) {
                actual_pack_out = p;
                return lctx;
            }
            if (p == 1) {
                break;
            }
            LOG_WRN("%s: context init failed at seq_ctx=%d pack=%d; retrying with pack=%d\n",
                __func__, seq_ctx, p, p / 2);
            p /= 2;
        }
        actual_pack_out = 0;
        return nullptr;
    };

    // Helper: run packed imatrix collection on one text file (with per-batch progress & timing)
    auto collect_one_imatrix = [&](const std::string & label,
                                   const std::string & text_path,
                                   const std::string & out_imat_path,
                                   int32_t seq_ctx,
                                   int max_chunks,
                                   int pack) -> bool {
        if (!opts.force_rerun && std::filesystem::is_regular_file(out_imat_path)) {
            LOG_INF("%s: reusing existing imatrix %s\n", __func__, out_imat_path.c_str());
            return true;
        }
        const std::string text = read_text_file(text_path, err);
        if (!err.empty()) {
            return false;
        }
        quant_advisor_imatrix_collector collector;
        collector.chunk_size    = seq_ctx;
        collector.n_layer_nextn = (int32_t) inv.n_layer_nextn;

        int eff_pack = 1;
        llama_context * lctx = make_ctx(seq_ctx, pack, &collector, eff_pack, max_chunks);
        if (!lctx) {
            err = "baseline: failed creating context for imatrix '" + label + "'";
            return false;
        }
        std::vector<llama_token> toks = common_tokenize(lctx, text, true, opts.parse_special);
        const int32_t avail_chunks = (int32_t) (toks.size() / (size_t) seq_ctx);
        const int32_t use_chunks   = std::min(max_chunks, avail_chunks);
        if (use_chunks < 1) {
            llama_free(lctx);
            err = "baseline: imatrix corpus '" + label + "' has too few tokens (" + std::to_string(toks.size()) + ") for ctx=" + std::to_string(seq_ctx);
            return false;
        }
        const int active_p = std::min(std::max(1, eff_pack), (int) use_chunks);
        const int n_batches = (use_chunks + active_p - 1) / active_p;
        LOG_INF("%s: collecting %s imatrix '%s' (%d chunks x %d tokens, pack=%d, %d batch(es))\n",
            __func__, type_name.c_str(), label.c_str(), use_chunks, seq_ctx, active_p, n_batches);

        const auto t_im0 = std::chrono::steady_clock::now();
        llama_batch batch = llama_batch_init(seq_ctx * active_p, 0, 1);
        int b_idx = 0;
        for (int32_t c0 = 0; c0 < use_chunks; c0 += active_p) {
            const auto t_b0 = std::chrono::steady_clock::now();
            const int B = std::min(active_p, (int) (use_chunks - c0));
            llama_memory_clear(llama_get_memory(lctx), true);
            batch.n_tokens = 0;
            for (int s = 0; s < B; ++s) {
                const int32_t off = (c0 + s) * seq_ctx;
                for (int32_t i = 0; i < seq_ctx; ++i) {
                    const int32_t bi = batch.n_tokens++;
                    batch.token[bi]     = toks[(size_t) (off + i)];
                    batch.pos[bi]       = i;
                    batch.n_seq_id[bi]  = 1;
                    batch.seq_id[bi][0] = s;
                    batch.logits[bi]    = (i == seq_ctx - 1) ? 1 : 0;
                }
            }
            if (!stream.prepare_decode_pass(err)) {
                llama_batch_free(batch);
                llama_free(lctx);
                return false;
            }
            if (llama_decode(lctx, batch) != 0) {
                llama_batch_free(batch);
                llama_free(lctx);
                err = !stream.stream_error.empty() ? stream.stream_error : ("llama_decode failed during imatrix '" + label + "'");
                return false;
            }
            ++b_idx;
            const double b_sec  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_b0).count();
            const double el_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_im0).count();
            const double eta_s  = el_sec * (double) (n_batches - b_idx) / (double) std::max(1, b_idx);
            LOG_INF("%s: [imatrix %-10s] batch %d/%d (%d/%d chunks) done in %.1fs (elapsed=%.1fs, ETA=%.0fs | gpu_ops=%zu cpu_ops=%zu accum=%.1fs)\n",
                __func__, label.c_str(), b_idx, n_batches, std::min(use_chunks, c0 + B), use_chunks,
                b_sec, el_sec, eta_s,
                collector.n_gpu_ops, collector.n_cpu_ops, collector.accum_sec);
        }
        llama_batch_free(batch);
        llama_free(lctx);
        stream.imatrix_collector = nullptr;

        return collector.save_gguf(out_imat_path, text_path, use_chunks, err);
    };

    // 3. Collect per-domain + long_ctx imatrices
    if (!opts.imatrix_corpora.empty() || !opts.long_imatrix_path.empty()) {
        const std::filesystem::path im_dir = out_dir / "imatrices_base";
        std::filesystem::create_directories(im_dir, ec);
        for (const auto & cf : opts.imatrix_corpora) {
            const std::string dst = (im_dir / (cf.label + ".imatrix")).string();
            if (!collect_one_imatrix(cf.label, cf.path, dst, opts.imatrix_ctx, cf.n_chunks, opts.pack_chunks)) {
                return false;
            }
        }
        if (!opts.long_imatrix_path.empty()) {
            // At 4096+ tokens/chunk, pack=1 already saturates GPU Tensor Cores while keeping
            // KV cache and compute buffer VRAM 4x smaller than pack=4.
            const int long_pack = (opts.long_ctx >= 4096) ? 1 : (opts.pack_chunks <= 0 ? 0 : std::max(1, std::min(opts.pack_chunks, 2)));
            const std::string dst = (im_dir / "long_ctx.imatrix").string();
            if (!collect_one_imatrix("long_ctx", opts.long_imatrix_path, dst, opts.long_ctx, opts.long_imatrix_chunks, long_pack)) {
                return false;
            }
        }
    }

    // Helper: capture packed reference logits for a set of corpora into ref_*.bin
    auto capture_ref_set = [&](const std::vector<quant_advisor_corpus_file> & corpora,
                               int32_t seq_ctx,
                               int pack,
                               const std::string & out_bin_path) -> bool {
        if (corpora.empty()) {
            return true;
        }
        if (!opts.force_rerun && std::filesystem::is_regular_file(out_bin_path)) {
            LOG_INF("%s: reusing existing ref logits %s\n", __func__, out_bin_path.c_str());
            return true;
        }
        int eff_pack = 1;
        llama_context * lctx = make_ctx(seq_ctx, pack, nullptr, eff_pack);
        if (!lctx) {
            err = "baseline: failed creating context for ref logits " + out_bin_path;
            return false;
        }
        std::vector<quant_advisor_ref_corpus> ref_list;
        struct job { size_t ci; int32_t chunk; };
        std::vector<job> jobs;
        for (const auto & cf : corpora) {
            const std::string text = read_text_file(cf.path, err);
            if (!err.empty()) {
                llama_free(lctx);
                return false;
            }
            std::vector<llama_token> toks = common_tokenize(lctx, text, true, opts.parse_special);
            const int32_t avail_chunks = (int32_t) (toks.size() / (size_t) seq_ctx);
            const int32_t use_chunks   = std::min(cf.n_chunks, avail_chunks);
            if (use_chunks < 1) {
                llama_free(lctx);
                err = "baseline: ref corpus '" + cf.label + "' has too few tokens for ctx=" + std::to_string(seq_ctx);
                return false;
            }
            toks.resize((size_t) use_chunks * (size_t) seq_ctx);
            quant_advisor_ref_corpus rc;
            rc.label     = cf.label;
            rc.n_ctx     = seq_ctx;
            rc.n_chunks  = use_chunks;
            rc.first_tok = seq_ctx / 2;
            rc.n_scored  = seq_ctx - 1 - rc.first_tok;
            rc.n_vocab   = n_vocab;
            rc.tokens    = std::move(toks);
            rc.base_logp.resize((size_t) rc.n_chunks * (size_t) rc.n_scored * (size_t) n_vocab);
            rc.ref_top1.resize((size_t) rc.n_chunks * (size_t) rc.n_scored);
            const size_t ci = ref_list.size();
            for (int32_t c = 0; c < rc.n_chunks; ++c) {
                jobs.push_back({ ci, c });
            }
            ref_list.push_back(std::move(rc));
        }

        const int active_p = std::min(std::max(1, eff_pack), (int) jobs.size());
        const auto t_ref0 = std::chrono::steady_clock::now();
        LOG_INF("%s: capturing %s ref logits -> %s (%zu total chunks x %d tokens, pack=%d)\n",
            __func__, type_name.c_str(), out_bin_path.c_str(), jobs.size(), seq_ctx, active_p);

        llama_batch batch = llama_batch_init((seq_ctx - 1) * active_p, 0, 1);
        for (size_t j0 = 0; j0 < jobs.size(); j0 += (size_t) active_p) {
            const int B = (int) std::min<size_t>((size_t) active_p, jobs.size() - j0);
            llama_memory_clear(llama_get_memory(lctx), true);
            batch.n_tokens = 0;
            struct cap_item { int32_t bi; size_t ci; size_t idx; };
            std::vector<cap_item> items;
            for (int s = 0; s < B; ++s) {
                const auto & jb = jobs[j0 + (size_t) s];
                const auto & rc = ref_list[jb.ci];
                const int32_t off = jb.chunk * rc.n_ctx;
                for (int32_t p = 0; p < rc.n_ctx - 1; ++p) {
                    const bool want = p >= rc.first_tok;
                    const int32_t bi = batch.n_tokens++;
                    batch.token[bi]     = rc.tokens[(size_t) (off + p)];
                    batch.pos[bi]       = p;
                    batch.n_seq_id[bi]  = 1;
                    batch.seq_id[bi][0] = s;
                    batch.logits[bi]    = want ? 1 : 0;
                    if (want) {
                        items.push_back({ bi, jb.ci, (size_t) jb.chunk * (size_t) rc.n_scored + (size_t) (p - rc.first_tok) });
                    }
                }
            }
            if (!stream.prepare_decode_pass(err)) {
                llama_batch_free(batch);
                llama_free(lctx);
                return false;
            }
            if (llama_decode(lctx, batch) != 0) {
                llama_batch_free(batch);
                llama_free(lctx);
                err = !stream.stream_error.empty() ? stream.stream_error : "llama_decode failed during ref logit capture";
                return false;
            }
            bool null_lg = false;
            parallel_for_n((int) items.size(), nt, [&](int k) {
                const auto & it = items[(size_t) k];
                const float * lg = llama_get_logits_ith(lctx, it.bi);
                if (!lg) { null_lg = true; return; }
                auto & rc = ref_list[it.ci];
                rc.ref_top1[it.idx] = compute_log_softmax_fp16(
                    n_vocab, lg, rc.base_logp.data() + it.idx * (size_t) n_vocab);
            });
            if (null_lg) {
                llama_batch_free(batch);
                llama_free(lctx);
                err = "null logits during baseline ref capture";
                return false;
            }
        }
        llama_batch_free(batch);
        llama_free(lctx);
        const double ref_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ref0).count();
        LOG_INF("%s: captured ref logits %s in %.1fs\n", __func__, out_bin_path.c_str(), ref_sec);
        return quant_advisor_save_ref_logits(ref_list, out_bin_path, err);
    };

    // 4. Capture ref_probe.bin, ref_val.bin, and ref_val_long.bin
    if (!capture_ref_set(opts.probe_corpora, opts.probe_ctx, opts.pack_chunks, (out_dir / "ref_probe.bin").string())) {
        return false;
    }
    if (!capture_ref_set(opts.val_corpora, opts.val_ctx, opts.pack_chunks, (out_dir / "ref_val.bin").string())) {
        return false;
    }
    const int val_long_pack = (opts.val_long_ctx >= 4096) ? 1 : (opts.pack_chunks <= 0 ? 0 : std::max(1, std::min(opts.pack_chunks, 2)));
    if (!capture_ref_set(opts.val_long_corpora, opts.val_long_ctx, val_long_pack, (out_dir / "ref_val_long.bin").string())) {
        return false;
    }

    LOG_INF("%s: zero-disk %s baseline complete in %s\n", __func__, type_name.c_str(), opts.out_dir.c_str());
    return true;
}

bool quant_advisor_calibrate(const quant_advisor_calibrate_options & opts,
                             quant_advisor_sensitivity & out,
                             std::string & err) {
    const auto & bopts = opts.baseline;
    if (bopts.source_path.empty() || bopts.out_dir.empty()) {
        err = "calibrate requires --source and --out-dir";
        return false;
    }
    std::error_code ec;
    const std::filesystem::path out_dir(bopts.out_dir);
    std::filesystem::create_directories(out_dir, ec);

    scoped_quiet_llama_log quiet_log;

#ifndef _WIN32
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    if (bopts.pack_chunks != 1) {
        setenv("LLAMA_NO_PIPELINE_PARALLEL", "1", 0);
    }
#endif
    ggml_backend_load_all();

    quant_advisor_source_index src;
    if (!src.open(bopts.source_path, err, bopts.source_opts)) {
        return false;
    }
    const ggml_type resolved_type = quant_advisor_resolve_baseline_type(bopts.baseline_type, src);
    const std::string type_name   = ggml_type_name(resolved_type);
    LOG_INF("%s: single-load calibrate resolved dtype=%s from source %s\n",
        __func__, type_name.c_str(), bopts.source_path.c_str());

    // 1. Metadata-only skeleton GGUF + inventory.json
    std::string skel_path;
    if (std::filesystem::is_directory(bopts.source_path)) {
        skel_path = (out_dir / ("skeleton-" + type_name + ".gguf")).string();
        if (!std::filesystem::is_regular_file(skel_path) || bopts.force_rerun) {
            if (!quant_advisor_generate_skeleton_gguf(bopts.source_path, skel_path, type_name, type_name, bopts.source_opts, err)) {
                return false;
            }
        }
    } else {
        skel_path = bopts.source_path;
    }

    quant_advisor_inventory inv;
    const std::string inv_path = (out_dir / "inventory.json").string();
    {
        quant_advisor_inspect_options iopts;
        iopts.model_path      = skel_path;
        iopts.layer_band_size = bopts.layer_band_size;
        iopts.with_graph      = true;
        if (!quant_advisor_inspect(iopts, inv, err)) {
            return false;
        }
        if (!inv.save(inv_path, err)) {
            return false;
        }
    }

    // Build layer execution sequence (handles looped blocks)
    std::vector<int32_t> exec_order;
    if (!inv.layer_exec_count.empty()) {
        size_t i = 0;
        while (i < inv.layer_exec_count.size()) {
            const uint32_t mult = std::max(1u, inv.layer_exec_count[i]);
            if (mult == 1u) {
                exec_order.push_back((int32_t) i);
                ++i;
            } else {
                size_t j = i;
                while (j < inv.layer_exec_count.size() && inv.layer_exec_count[j] == mult) { ++j; }
                for (uint32_t rep = 0; rep < mult; ++rep) {
                    for (size_t k = i; k < j; ++k) { exec_order.push_back((int32_t) k); }
                }
                i = j;
            }
        }
    }

    // 2. Load the model ONCE (including MTP layer when probe_mtp is enabled!)
    auto stream = std::make_unique<quant_advisor_stream_model>();
    {
        quant_advisor_stream_options sopts;
        sopts.source_path        = bopts.source_path;
        sopts.skeleton_gguf_path = skel_path;
        sopts.baseline_type      = type_name;
        sopts.n_gpu_layers       = bopts.n_gpu_layers;
        sopts.split_mode         = bopts.split_mode;
        sopts.n_quant_threads    = bopts.n_quant_threads;
        sopts.ram_reserve_gib    = bopts.ram_reserve_gib;
        sopts.vram_reserve_gib   = bopts.vram_reserve_gib;
        sopts.load_mtp           = opts.profile.probe_mtp && inv.n_layer_nextn > 0;
        sopts.source_opts        = bopts.source_opts;
        sopts.layer_exec_order   = exec_order;
        if (!stream->load(sopts, src, err)) {
            return false;
        }
    }

    const int eff_cpus = detect_effective_cpus();
    const int nt = bopts.n_threads > 0 ? bopts.n_threads : ((bopts.n_gpu_layers != 0) ? std::min(eff_cpus, 8) : std::max(1, eff_cpus - 1));
    const llama_vocab * vocab = llama_model_get_vocab(stream->model);
    const int32_t n_vocab     = llama_vocab_n_tokens(vocab);

    auto make_ctx = [&](int32_t seq_ctx, int requested_pack, quant_advisor_imatrix_collector * col, int & actual_pack_out, int max_chunks_hint = 24) -> llama_context * {
        stream->imatrix_collector = col;
        int p = (requested_pack <= 0)
            ? compute_auto_pack_chunks(seq_ctx, n_vocab, std::max(1, max_chunks_hint), /*need_all_logits=*/(col == nullptr))
            : std::max(1, requested_pack);
        while (p >= 1) {
            llama_context_params cp  = llama_context_default_params();
            cp.n_ctx                 = (uint32_t) (seq_ctx * p);
            cp.n_batch               = (uint32_t) (seq_ctx * p);
            cp.n_ubatch              = (col != nullptr && seq_ctx >= 4096) ? std::min<uint32_t>(cp.n_batch, 4096u) : cp.n_batch;
            cp.n_seq_max             = (uint32_t) p;
            cp.n_outputs_max         = 0;
            cp.n_outputs_max_per_seq = 0;
            cp.n_threads             = nt;
            cp.n_threads_batch       = nt;
            cp.op_offload            = bopts.op_offload;
            cp.flash_attn_type       = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.type_k                = GGML_TYPE_F16;
            cp.type_v                = GGML_TYPE_F16;
            stream->attach_eval_callback(cp);
            llama_context * lctx = llama_init_from_model(stream->model, cp);
            if (lctx) {
                actual_pack_out = p;
                return lctx;
            }
            if (p == 1) { break; }
            p /= 2;
        }
        actual_pack_out = 0;
        return nullptr;
    };

    // 3. Collect all domain + long_ctx imatrices (resumable if already present on disk)
    std::vector<quant_advisor_imatrix_source> blend_sources;
    if (!bopts.imatrix_corpora.empty() || !bopts.long_imatrix_path.empty()) {
        const std::filesystem::path im_dir = out_dir / "imatrices_base";
        std::filesystem::create_directories(im_dir, ec);

        auto collect_one = [&](const std::string & label, const std::string & text_path, const std::string & out_imat_path,
                               int32_t seq_ctx, int max_chunks, int pack) -> bool {
            if (!bopts.force_rerun && std::filesystem::is_regular_file(out_imat_path)) {
                LOG_INF("%s: reusing existing imatrix %s\n", __func__, out_imat_path.c_str());
                return true;
            }
            const std::string text = read_text_file(text_path, err);
            if (!err.empty()) { return false; }
            quant_advisor_imatrix_collector collector;
            collector.chunk_size    = seq_ctx;
            collector.n_layer_nextn = (int32_t) inv.n_layer_nextn;
            int eff_pack = 1;
            llama_context * lctx = make_ctx(seq_ctx, pack, &collector, eff_pack, max_chunks);
            if (!lctx) {
                err = "calibrate: failed creating context for imatrix '" + label + "'";
                return false;
            }
            std::vector<llama_token> toks = common_tokenize(lctx, text, true, bopts.parse_special);
            const int32_t use_chunks = std::min(max_chunks, (int32_t) (toks.size() / (size_t) seq_ctx));
            if (use_chunks < 1) {
                llama_free(lctx);
                err = "calibrate: imatrix corpus '" + label + "' too short for ctx=" + std::to_string(seq_ctx);
                return false;
            }
            const int active_p = std::min(std::max(1, eff_pack), (int) use_chunks);
            const int n_batches = (use_chunks + active_p - 1) / active_p;
            LOG_INF("%s: collecting %s imatrix '%s' (%d chunks x %d tokens, pack=%d, %d batch(es))\n",
                __func__, type_name.c_str(), label.c_str(), use_chunks, seq_ctx, active_p, n_batches);

            const auto t_im0 = std::chrono::steady_clock::now();
            llama_batch batch = llama_batch_init(seq_ctx * active_p, 0, 1);
            int b_idx = 0;
            for (int32_t c0 = 0; c0 < use_chunks; c0 += active_p) {
                const auto t_b0 = std::chrono::steady_clock::now();
                const int B = std::min(active_p, (int) (use_chunks - c0));
                llama_memory_clear(llama_get_memory(lctx), true);
                batch.n_tokens = 0;
                for (int s = 0; s < B; ++s) {
                    const int32_t off = (c0 + s) * seq_ctx;
                    for (int32_t i = 0; i < seq_ctx; ++i) {
                        const int32_t bi = batch.n_tokens++;
                        batch.token[bi]     = toks[(size_t) (off + i)];
                        batch.pos[bi]       = i;
                        batch.n_seq_id[bi]  = 1;
                        batch.seq_id[bi][0] = s;
                        batch.logits[bi]    = (i == seq_ctx - 1) ? 1 : 0;
                    }
                }
                if (!stream->prepare_decode_pass(err) || llama_decode(lctx, batch) != 0) {
                    llama_batch_free(batch);
                    llama_free(lctx);
                    if (err.empty()) { err = !stream->stream_error.empty() ? stream->stream_error : ("llama_decode failed during imatrix '" + label + "'"); }
                    return false;
                }
                ++b_idx;
                const double b_sec  = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_b0).count();
                const double el_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_im0).count();
                const double eta_s  = el_sec * (double) (n_batches - b_idx) / (double) std::max(1, b_idx);
                LOG_INF("%s: [imatrix %-10s] batch %d/%d (%d/%d chunks) done in %.1fs (elapsed=%s, ETA=%s)\n",
                    __func__, label.c_str(), b_idx, n_batches, std::min(use_chunks, c0 + B), use_chunks,
                    b_sec, fmt_dur_s(el_sec).c_str(), fmt_dur_s(eta_s).c_str());
            }
            llama_batch_free(batch);
            llama_free(lctx);
            stream->imatrix_collector = nullptr;
            return collector.save_gguf(out_imat_path, text_path, use_chunks, err);
        };

        for (const auto & cf : bopts.imatrix_corpora) {
            const std::string dst = (im_dir / (cf.label + ".imatrix")).string();
            if (!collect_one(cf.label, cf.path, dst, bopts.imatrix_ctx, cf.n_chunks, bopts.pack_chunks)) {
                return false;
            }
            blend_sources.push_back({ cf.label, dst, 1.0 });
        }
        if (!bopts.long_imatrix_path.empty()) {
            const int long_pack = (bopts.long_ctx >= 4096) ? 1 : (bopts.pack_chunks <= 0 ? 0 : std::max(1, std::min(bopts.pack_chunks, 2)));
            const std::string dst = (im_dir / "long_ctx.imatrix").string();
            if (!collect_one("long_ctx", bopts.long_imatrix_path, dst, bopts.long_ctx, bopts.long_imatrix_chunks, long_pack)) {
                return false;
            }
            if (opts.long_imatrix_weight > 0.0) {
                blend_sources.push_back({ "long_ctx", dst, opts.long_imatrix_weight });
            }
        }
    }

    // 4. Blend imatrices in memory and write balanced imatrix GGUF
    quant_advisor_blended_imatrix blended;
    bool has_imat = false;
    const auto & im_srcs = !opts.profile.imatrix_sources.empty() ? opts.profile.imatrix_sources : blend_sources;
    if (!im_srcs.empty()) {
        if (!quant_advisor_blend_imatrix(im_srcs, blended, err)) {
            return false;
        }
        has_imat = true;
        const std::string blended_path = (out_dir / opts.blended_imatrix_name).string();
        if (!quant_advisor_save_imatrix_gguf(blended, blended_path, err)) {
            return false;
        }
        LOG_INF("%s: blended %zu imatrices -> %s (hash=%s, %zu tensors)\n",
            __func__, im_srcs.size(), blended_path.c_str(), blended.blend_hash.c_str(), blended.imatrix.entries.size());
    }

    // 5. Capture ref_probe in-process with the EXACT same loaded model (including MTP) & pack_chunks
    //    so Stage C sees a clean 0.000000 base_mean_kld floor!
    const auto & probe_corpora = !bopts.probe_corpora.empty() ? bopts.probe_corpora : opts.profile.corpora;
    if (probe_corpora.empty()) {
        err = "calibrate requires --probe-corpora (or --corpora)";
        return false;
    }
    const std::string ref_probe_path = (out_dir / "ref_probe.bin").string();
    std::vector<quant_advisor_ref_corpus> ref_list;
    int captured_pack = 1;
    {
        int total_probe_chunks = 0;
        for (const auto & cf : probe_corpora) { total_probe_chunks += cf.n_chunks; }
        const int req_pack = opts.profile.pack_chunks != 1 ? opts.profile.pack_chunks : bopts.pack_chunks;
        llama_context * lctx = make_ctx(bopts.probe_ctx, req_pack, nullptr, captured_pack, std::max(1, total_probe_chunks));
        if (!lctx) {
            err = "calibrate: failed creating context for ref_probe capture";
            return false;
        }
        struct job { size_t ci; int32_t chunk; };
        std::vector<job> jobs;
        for (const auto & cf : probe_corpora) {
            const std::string text = read_text_file(cf.path, err);
            if (!err.empty()) { llama_free(lctx); return false; }
            std::vector<llama_token> toks = common_tokenize(lctx, text, true, bopts.parse_special);
            const int32_t use_chunks = std::min(cf.n_chunks, (int32_t) (toks.size() / (size_t) bopts.probe_ctx));
            if (use_chunks < 1) {
                llama_free(lctx);
                err = "calibrate: probe corpus '" + cf.label + "' too short for ctx=" + std::to_string(bopts.probe_ctx);
                return false;
            }
            toks.resize((size_t) use_chunks * (size_t) bopts.probe_ctx);
            quant_advisor_ref_corpus rc;
            rc.label     = cf.label;
            rc.n_ctx     = bopts.probe_ctx;
            rc.n_chunks  = use_chunks;
            rc.first_tok = bopts.probe_ctx / 2;
            rc.n_scored  = bopts.probe_ctx - 1 - rc.first_tok;
            rc.n_vocab   = n_vocab;
            rc.tokens    = std::move(toks);
            rc.base_logp.resize((size_t) rc.n_chunks * (size_t) rc.n_scored * (size_t) n_vocab);
            rc.ref_top1.resize((size_t) rc.n_chunks * (size_t) rc.n_scored);
            const size_t ci = ref_list.size();
            for (int32_t c = 0; c < rc.n_chunks; ++c) { jobs.push_back({ ci, c }); }
            ref_list.push_back(std::move(rc));
        }

        const int active_p = std::min(std::max(1, captured_pack), (int) jobs.size());
        captured_pack = active_p;
        const auto t_ref0 = std::chrono::steady_clock::now();
        LOG_INF("%s: capturing %s ref_probe in-memory (%zu chunks x %d tokens, pack=%d)\n",
            __func__, type_name.c_str(), jobs.size(), bopts.probe_ctx, active_p);
        llama_batch batch = llama_batch_init((bopts.probe_ctx - 1) * active_p, 0, 1);
        for (size_t j0 = 0; j0 < jobs.size(); j0 += (size_t) active_p) {
            const int B = (int) std::min<size_t>((size_t) active_p, jobs.size() - j0);
            llama_memory_clear(llama_get_memory(lctx), true);
            batch.n_tokens = 0;
            struct cap_item { int32_t bi; size_t ci; size_t idx; };
            std::vector<cap_item> items;
            for (int s = 0; s < B; ++s) {
                const auto & jb = jobs[j0 + (size_t) s];
                const auto & rc = ref_list[jb.ci];
                const int32_t off = jb.chunk * rc.n_ctx;
                for (int32_t p = 0; p < rc.n_ctx - 1; ++p) {
                    const bool want = p >= rc.first_tok;
                    const int32_t bi = batch.n_tokens++;
                    batch.token[bi]     = rc.tokens[(size_t) (off + p)];
                    batch.pos[bi]       = p;
                    batch.n_seq_id[bi]  = 1;
                    batch.seq_id[bi][0] = s;
                    batch.logits[bi]    = want ? 1 : 0;
                    if (want) {
                        items.push_back({ bi, jb.ci, (size_t) jb.chunk * (size_t) rc.n_scored + (size_t) (p - rc.first_tok) });
                    }
                }
            }
            if (!stream->prepare_decode_pass(err) || llama_decode(lctx, batch) != 0) {
                llama_batch_free(batch);
                llama_free(lctx);
                if (err.empty()) { err = !stream->stream_error.empty() ? stream->stream_error : "llama_decode failed during ref_probe capture"; }
                return false;
            }
            bool null_lg = false;
            parallel_for_n((int) items.size(), nt, [&](int k) {
                const auto & it = items[(size_t) k];
                const float * lg = llama_get_logits_ith(lctx, it.bi);
                if (!lg) { null_lg = true; return; }
                auto & rc = ref_list[it.ci];
                rc.ref_top1[it.idx] = compute_log_softmax_fp16(
                    n_vocab, lg, rc.base_logp.data() + it.idx * (size_t) n_vocab);
            });
            if (null_lg) {
                llama_batch_free(batch);
                llama_free(lctx);
                err = "null logits during calibrate ref capture";
                return false;
            }
        }
        llama_batch_free(batch);
        llama_free(lctx);
        const double ref_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ref0).count();
        LOG_INF("%s: captured ref_probe in %.1fs -> saving %s\n", __func__, ref_sec, ref_probe_path.c_str());
        if (!quant_advisor_save_ref_logits(ref_list, ref_probe_path, err)) {
            return false;
        }
    }

    // 6. Hand the already-loaded VRAM model + blended imatrix + ref_corpora directly into Sim D profile (ZERO RELOAD!)
    quant_advisor_profile_options popts = opts.profile;
    popts.inventory_path   = inv_path;
    popts.source_gguf_path = bopts.source_path;
    popts.work_model_path  = bopts.source_path;
    popts.skip_mse         = true;
    if (popts.sensitivity_path.empty()) {
        popts.sensitivity_path = (out_dir / "sensitivity_base.json").string();
    }
    if (popts.anchor_name.empty()) {
        popts.anchor_name = "anchor_" + type_name;
    }

    out = quant_advisor_sensitivity{};
    if (std::filesystem::exists(popts.sensitivity_path)) {
        std::string ignore;
        out.load(popts.sensitivity_path, ignore);
    }
    out.version    = 1;
    out.model_name = inv.model_name;
    if (has_imat) {
        out.imatrix_blend_hash = blended.blend_hash;
        out.imatrix_blend      = blended.weights;
    }
    const std::vector<ggml_type> ladder = popts.ladder.empty() ? quant_advisor_default_ladder() : popts.ladder;
    quant_advisor_anchor * anchor = out.find_anchor(popts.anchor_name);
    if (!anchor) {
        quant_advisor_anchor a;
        a.name = popts.anchor_name;
        out.anchors.push_back(std::move(a));
        anchor = &out.anchors.back();
    }

    // Release initial source bridge now that all stream passes using `src` are done,
    // before eval_session opens its own source index (and re-binds stream_model->src_ref).
    src.close();

    quant_advisor_eval_session sess;
    if (!sess.init_from_loaded(std::move(stream), bopts.source_path, bopts.source_opts,
                               std::move(blended), has_imat, std::move(ref_list),
                               bopts.probe_ctx, bopts.probe_ctx,
                               bopts.n_threads, bopts.n_quant_threads,
                               captured_pack, bopts.op_offload, bopts.split_mode, err)) {
        return false;
    }
    return quant_advisor_profile_with_session(popts, inv, sess, out, anchor, ladder, err);
}
