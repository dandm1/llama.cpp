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
#include <numeric>
#include <set>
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
                                      const std::string & work_model_type) {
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
            sopts.n_quant_threads       = n_quant_threads;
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
        src_idx.close(); // release bridge before opening eval_session's own bridge
    }

    if (opts.mse_only) {
        if (!opts.sensitivity_path.empty()) {
            return out.save(opts.sensitivity_path, err);
        }
        return true;
    }

    // Tier-1: Real multi-corpus KLD probing via in-memory hot-swap around the loaded anchor model
    quant_advisor_eval_session sess;
    if (!sess.init(opts.work_model_path, opts.source_gguf_path, opts.ref_model_path,
                   opts.imatrix_sources, opts.corpora, opts.n_ctx, opts.n_batch,
                   opts.n_gpu_layers, opts.n_threads, err, opts.source_opts,
                   opts.parse_special, opts.save_ref_logits_path, opts.load_ref_logits_path,
                   opts.tensor_buft_overrides, /*skip_determinism_check=*/false,
                   opts.pack_chunks, opts.op_offload, opts.n_quant_threads, opts.work_model_type)) {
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
            tnames.push_back(td.name);
            // Conservative upper bound (~2 B/elem for BF16/F16; ~1.03 B/elem for MXFP8)
            est_raw_bytes += (size_t) td.n_elements() * 2u;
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
        if (is_auto_bg && anchor->base_metrics.overall.mean_kld < 1e-3) {
            LOG_INF("%s: --window-bg=%s auto-collapsed to no-op (working anchor already matches reference logits, mean_kld=%.6e)\n",
                __func__, opts.window_bg.c_str(), anchor->base_metrics.overall.mean_kld);
        } else {
            window_bg_type = quant_advisor_resolve_baseline_type(opts.window_bg, sess.source);
            // Auto-collapse: if every movable group is ALREADY at window_bg_type (e.g. Q8_0/BF16 on 8xH200), skip windowing!
            bool any_below_bg = false;
            for (const auto & g : inv.groups) {
                if (g.pinned) { continue; }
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
    // Count total pending probes for live ETA reporting
    size_t total_pending_probes = 0;
    for (const auto & g : inv.groups) {
        if (g.pinned) { continue; }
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
                for (const size_t ti : g.tensor_indices) {
                    if (inv.tensors[ti].quantizable) {
                        win_ov[inv.tensors[ti].name] = window_bg_type;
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

                for (const ggml_type q : ladder) {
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
        for (const auto & g : inv.groups) {
            if (g.pinned) {
                continue;
            }
            bool any_pending = false;
            for (const ggml_type q : ladder) {
                if (const auto * ex = anchor->find(g.id, q); !ex || !ex->kld_probed) {
                    any_pending = true;
                    break;
                }
            }
            if (!any_pending) {
                continue;
            }
            try_cache_group_raw(g);
            const auto it_bt = anchor->base_group_types.find(g.id);
            const ggml_type g_anchor_type = it_bt != anchor->base_group_types.end()
                ? quant_advisor_parse_type(it_bt->second)
                : GGML_TYPE_COUNT;
            for (const ggml_type q : ladder) {
                if (const auto * existing = anchor->find(g.id, q); existing && existing->kld_probed) {
                    continue;
                }
                std::map<std::string, ggml_type> ov;
                bool any_loaded = false;
                bool all_match_cur = (!sess.source.has_lora && g_anchor_type == q);
                for (const size_t ti : g.tensor_indices) {
                    if (inv.tensors[ti].quantizable) {
                        const std::string & tname = inv.tensors[ti].name;
                        ov[tname] = q;
                        const auto copies = llama_quant_get_tensors(sess.model, tname.c_str());
                        if (!copies.empty()) {
                            any_loaded = true;
                        }
                    }
                }
                if (ov.empty()) {
                    continue;
                }
                const auto t_p0 = std::chrono::steady_clock::now();
                quant_advisor_metrics cand_m;
                if (!any_loaded || all_match_cur) {
                    cand_m = anchor->base_metrics;
                } else {
                    size_t n_sw = 0;
                    if (!sess.evaluate_overrides_incremental(ov, cand_m, n_sw, err)) {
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
                pe.delta      = subtract_metrics(cand_m, anchor->base_metrics);
                anchor->upsert(pe);

                LOG_INF("%s: [%s] %-6s dKLD=%+.6e p95=%+.6e top1=%+.4f dPPL=%+.4f (%zu MiB | %.1fs | %zu/%zu ETA %.1fm)%s\n",
                    __func__, g.id.c_str(), ggml_type_name(q),
                    pe.delta.overall.mean_kld, pe.delta.overall.p95_kld,
                    pe.delta.overall.top1_drop, pe.delta.overall.delta_ppl,
                    pe.bytes / (1024 * 1024), p_sec, probes_done, total_pending_probes, eta_m,
                    (!any_loaded ? " [unused-in-decode]" : (all_match_cur ? " [matches-anchor]" : "")));
                if (!opts.sensitivity_path.empty()) {
                    std::string save_err;
                    out.save(opts.sensitivity_path, save_err);
                }
            }
            {
                std::string reset_err;
                sess.reset_incremental_swaps(reset_err);
            }
            sess.source.clear_native_cache();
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
        if (g.pinned) {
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
        sopts.n_quant_threads    = opts.n_quant_threads;
        sopts.ram_reserve_gib    = opts.ram_reserve_gib;
        sopts.vram_reserve_gib   = opts.vram_reserve_gib;
        sopts.source_opts        = opts.source_opts;
        sopts.layer_exec_order   = exec_order;
        if (!stream.load(sopts, src, err)) {
            return false;
        }
    }

    const int hw_conc = std::max(1, (int) std::thread::hardware_concurrency());
    const int nt      = opts.n_threads > 0 ? opts.n_threads : std::max(1, hw_conc - 1);
    const llama_vocab * vocab = llama_model_get_vocab(stream.model);
    const int32_t n_vocab     = llama_vocab_n_tokens(vocab);

    // Helper: create context with packed chunks + flash attention + stream/imatrix callback.
    // Keeps n_batch == seq_ctx * p (so llama_decode accepts packed batches), caps n_ubatch <= 4096
    // for long-context imatrix to bound compute buffer VRAM, and auto-halves pack down to 1 on OOM.
    auto make_ctx = [&](int32_t seq_ctx, int requested_pack, quant_advisor_imatrix_collector * col, int & actual_pack_out) -> llama_context * {
        stream.imatrix_collector = col;
        int p = std::max(1, requested_pack);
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
        llama_context * lctx = make_ctx(seq_ctx, pack, &collector, eff_pack);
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
            const int long_pack = (opts.long_ctx >= 4096) ? 1 : std::max(1, std::min(opts.pack_chunks, 2));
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
    const int val_long_pack = (opts.val_long_ctx >= 4096) ? 1 : std::max(1, std::min(opts.pack_chunks, 2));
    if (!capture_ref_set(opts.val_long_corpora, opts.val_long_ctx, val_long_pack, (out_dir / "ref_val_long.bin").string())) {
        return false;
    }

    LOG_INF("%s: zero-disk %s baseline complete in %s\n", __func__, type_name.c_str(), opts.out_dir.c_str());
    return true;
}
