#include "quant_probe.h"

#include "common.h"
#include "llama-ext.h"
#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numeric>
#include <sstream>
#include <thread>

namespace {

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
    std::string ignore_err;
    active_guard.restore(ignore_err);
    if (ctx) {
        llama_free(ctx);
        ctx = nullptr;
    }
    if (model) {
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
                                      int  n_quant_threads_in) {
    // Disable CUDA graphs during hot-swap probing so backend_sched re-selects kernels cleanly
#ifndef _WIN32
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
#endif
    ggml_backend_load_all();

    const int hw_conc = std::max(1, (int) std::thread::hardware_concurrency());
    n_threads         = n_threads_in > 0 ? n_threads_in : std::max(1, hw_conc - 1);
    n_quant_threads   = n_quant_threads_in > 0 ? n_quant_threads_in : hw_conc;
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
        if (pack_chunks > 1 && uniform_ctx && total_chunks > 1) {
            active_pack = std::min(pack_chunks, total_chunks);
        }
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
        cparams.type_k                = GGML_TYPE_F16;
        cparams.type_v                = GGML_TYPE_F16;

        LOG_INF("%s: eval session configured (pack_chunks=%d, n_ctx=%u, n_batch=%u, op_offload=%d, t_eval=%d, t_quant=%d)\n",
            __func__, active_pack, cparams.n_ctx, cparams.n_batch, op_offload ? 1 : 0, n_threads, n_quant_threads);

        model = llama_model_load_from_file(work_model_path.c_str(), mparams);
        if (!model) {
            err = "failed to load working model: " + work_model_path;
            return false;
        }
        const int32_t model_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        for (const auto & rc : ref_corpora) {
            if (rc.n_vocab != model_vocab) {
                err = "ref logits vocab mismatch for corpus '" + rc.label + "' (" +
                      std::to_string(rc.n_vocab) + " vs model " + std::to_string(model_vocab) + ")";
                return false;
            }
        }
        if (!rebuild_context(GGML_TYPE_F16, GGML_TYPE_F16, err)) {
            return false;
        }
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

                if (llama_decode(ctx, batch) != 0) {
                    llama_batch_free(batch);
                    err = "llama_decode failed during packed multi-sequence evaluation";
                    return false;
                }

                if (!to_score.empty()) {
                    bool null_logit = false;
                    parallel_for_n((int) to_score.size(), n_threads, [&](int k) {
                        const auto & it = to_score[(size_t) k];
                        const float * lg = llama_get_logits_ith(ctx, it.bi);
                        if (!lg) {
                            null_logit = true;
                            return;
                        }
                        const auto & rc = ref_corpora[it.ci];
                        per_corpus[it.ci][it.idx] = score_token_logits(
                            rc.n_vocab,
                            lg,
                            rc.base_logp.data() + it.idx * (size_t) rc.n_vocab,
                            rc.ref_top1[it.idx],
                            it.target_tok);
                    });
                    if (null_logit) {
                        llama_batch_free(batch);
                        err = "null logits from llama_get_logits_ith during packed evaluation";
                        return false;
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

    quant_advisor_source_index src_idx;
    if (!src_idx.open(opts.source_gguf_path, err, opts.source_opts)) {
        return false;
    }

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

    // Create or find anchor entry
    const std::string anchor_name = opts.anchor_name.empty() ? "anchor_default" : opts.anchor_name;
    quant_advisor_anchor * anchor = out.find_anchor(anchor_name);
    if (!anchor) {
        quant_advisor_anchor a;
        a.name = anchor_name;
        out.anchors.push_back(std::move(a));
        anchor = &out.anchors.back();
    }

    // Tier-0: CPU imatrix-weighted MSE for every non-pinned group x ladder type (single read per tensor!)
    if (!opts.skip_mse) {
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
    }

    if (opts.mse_only) {
        if (!opts.sensitivity_path.empty()) {
            return out.save(opts.sensitivity_path, err);
        }
        return true;
    }

    // Tier-1: Real multi-corpus KLD probing via in-memory hot-swap around the loaded anchor model
    src_idx.close(); // release bridge before opening eval_session's own bridge
    quant_advisor_eval_session sess;
    if (!sess.init(opts.work_model_path, opts.source_gguf_path, opts.ref_model_path,
                   opts.imatrix_sources, opts.corpora, opts.n_ctx, opts.n_batch,
                   opts.n_gpu_layers, opts.n_threads, err, opts.source_opts,
                   opts.parse_special, opts.save_ref_logits_path, opts.load_ref_logits_path,
                   opts.tensor_buft_overrides, /*skip_determinism_check=*/false,
                   opts.pack_chunks, opts.op_offload, opts.n_quant_threads)) {
        return false;
    }

    out.corpora.clear();
    for (const auto & rc : sess.ref_corpora) {
        out.corpora.push_back(rc.label);
    }

    // Record anchor baseline bpw and actual whole-model metrics
    if (!sess.evaluate_current(anchor->base_metrics, err)) {
        return false;
    }
    size_t anchor_bytes = 0;
    for (const auto & g : inv.groups) {
        ggml_type gtype = g.pinned ? g.pinned_type : GGML_TYPE_F16;
        if (!g.tensor_indices.empty()) {
            const auto & first_name = inv.tensors[g.tensor_indices.front()].name;
            const auto copies = llama_quant_get_tensors(sess.model, first_name.c_str());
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

    for (const auto & g : inv.groups) {
        if (g.pinned) {
            continue;
        }
        bool group_updated = false;
        for (const ggml_type q : ladder) {
            if (const auto * existing = anchor->find(g.id, q); existing && existing->kld_probed) {
                continue;
            }
            std::map<std::string, ggml_type> ov;
            bool any_loaded = false;
            bool all_noop_q8 = true;
            for (const size_t ti : g.tensor_indices) {
                if (inv.tensors[ti].quantizable) {
                    const std::string & tname = inv.tensors[ti].name;
                    ov[tname] = q;
                    const auto copies = llama_quant_get_tensors(sess.model, tname.c_str());
                    if (!copies.empty()) {
                        any_loaded = true;
                        const ggml_type eff = quant_advisor_effective_type(inv.tensors[ti].ne, true, inv.tensors[ti].fixed_type, q);
                        for (const ggml_tensor * ct : copies) {
                            if (!(eff == GGML_TYPE_Q8_0 && ct->type == GGML_TYPE_Q8_0)) {
                                all_noop_q8 = false;
                            }
                        }
                    }
                }
            }
            if (ov.empty()) {
                continue;
            }
            quant_advisor_metrics cand_m;
            if (!any_loaded || all_noop_q8) {
                cand_m = anchor->base_metrics;
            } else {
                if (!sess.evaluate_overrides(ov, cand_m, err)) {
                    return false;
                }
            }
            quant_advisor_probe_entry pe;
            if (const auto * existing = anchor->find(g.id, q)) {
                pe = *existing;
            } else {
                pe.group_id = g.id;
                pe.type     = q;
                pe.bytes    = inv.group_bytes(g, q);
            }
            pe.kld_probed = true;
            pe.delta      = subtract_metrics(cand_m, anchor->base_metrics);
            anchor->upsert(pe);
            group_updated = true;

            LOG_INF("%s: [%s] %-6s dKLD=%+.6e p95=%+.6e top1=%+.4f (%zu MiB)%s\n",
                __func__, g.id.c_str(), ggml_type_name(q),
                pe.delta.overall.mean_kld, pe.delta.overall.p95_kld,
                pe.delta.overall.top1_drop, pe.bytes / (1024 * 1024),
                (!any_loaded ? " [unused-in-decode]" : (all_noop_q8 ? " [already-q8_0]" : "")));
            if (!opts.sensitivity_path.empty()) {
                std::string save_err;
                out.save(opts.sensitivity_path, save_err);
            }
        }
        (void) group_updated;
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

    if (!opts.sensitivity_path.empty()) {
        if (!out.save(opts.sensitivity_path, err)) {
            return false;
        }
    }
    return true;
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
                   opts.pack_chunks, opts.op_offload)) {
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
