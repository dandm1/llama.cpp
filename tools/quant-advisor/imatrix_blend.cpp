#include "imatrix_blend.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <sstream>
#include <stdexcept>

namespace {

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

} // namespace

std::vector<quant_advisor_imatrix_source> quant_advisor_parse_imatrix_spec(const std::string & spec) {
    std::vector<quant_advisor_imatrix_source> out;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        while (!item.empty() && std::isspace((unsigned char) item.front())) { item.erase(item.begin()); }
        while (!item.empty() && std::isspace((unsigned char) item.back()))  { item.pop_back(); }
        if (item.empty()) {
            continue;
        }
        quant_advisor_imatrix_source src;
        std::string rest = item;
        const size_t eq = item.find('=');
        if (eq != std::string::npos) {
            src.label = item.substr(0, eq);
            rest      = item.substr(eq + 1);
        }
        // check trailing :weight (avoid breaking Windows drive letters like C:\...)
        const size_t colon = rest.rfind(':');
        if (colon != std::string::npos && colon > 1) {
            const std::string w_str = rest.substr(colon + 1);
            try {
                size_t idx = 0;
                const double w = std::stod(w_str, &idx);
                if (idx == w_str.size()) {
                    src.weight = w;
                    rest       = rest.substr(0, colon);
                }
            } catch (...) {
                // part of filename, keep rest intact
            }
        }
        src.path = rest;
        if (src.label.empty()) {
            src.label = std::filesystem::path(src.path).stem().string();
        }
        if (src.weight <= 0.0) {
            throw std::runtime_error("imatrix weight must be > 0 for " + src.label);
        }
        out.push_back(std::move(src));
    }
    return out;
}

std::vector<float> quant_advisor_blended_imatrix::importance_for(const std::string & name) const {
    const auto it = imatrix.entries.find(name);
    if (it == imatrix.entries.end() || it->second.sums.empty() || it->second.counts.empty()) {
        return {};
    }
    const auto & e = it->second;
    const size_t ncounts = e.counts.size();
    const size_t ne0     = e.sums.size() / ncounts;
    std::vector<float> w(e.sums.size(), 1.0f);
    for (size_t j = 0; j < ncounts; ++j) {
        const float c = (float) e.counts[j];
        for (size_t i = 0; i < ne0; ++i) {
            w[j * ne0 + i] = c > 0.0f ? e.sums[j * ne0 + i] / c : 1.0f;
        }
    }
    return w;
}

bool quant_advisor_blend_imatrix(const std::vector<quant_advisor_imatrix_source> & sources,
                                 quant_advisor_blended_imatrix & out,
                                 std::string & err) {
    if (sources.empty()) {
        err = "no imatrix sources specified";
        return false;
    }

    double w_total = 0.0;
    for (const auto & s : sources) {
        if (s.weight <= 0.0) {
            err = "non-positive weight for imatrix source: " + s.label;
            return false;
        }
        w_total += s.weight;
    }

    std::vector<common_imatrix> loaded(sources.size());
    for (size_t i = 0; i < sources.size(); ++i) {
        if (!common_imatrix_load(sources[i].path, loaded[i])) {
            err = "failed to load imatrix file: " + sources[i].path;
            return false;
        }
    }

    out = quant_advisor_blended_imatrix{};
    // scale factor for stored synthetic counts so llama-quantize / integer counts stay well-conditioned
    constexpr double SYNTH_COUNT_SCALE = 10000.0;

    int32_t max_chunk_size   = 0;
    int32_t total_chunks     = 0;
    int32_t max_nextn        = 0;

    for (size_t si = 0; si < sources.size(); ++si) {
        const double w_norm = sources[si].weight / w_total;
        out.weights[sources[si].label] += w_norm;
        const auto & im = loaded[si];
        max_chunk_size = std::max(max_chunk_size, im.chunk_size);
        total_chunks  += im.chunk_count;
        max_nextn      = std::max(max_nextn, im.n_layer_nextn);
        out.imatrix.datasets.push_back(sources[si].label + ":" + sources[si].path);

        for (const auto & [name, src_e] : im.entries) {
            if (src_e.sums.empty() || src_e.counts.empty()) {
                continue;
            }
            const size_t ncounts = src_e.counts.size();
            const size_t ne0     = src_e.sums.size() / ncounts;
            auto & dst_e = out.imatrix.entries[name];

            if (dst_e.sums.empty()) {
                dst_e.sums.assign(src_e.sums.size(), 0.0f);
                dst_e.counts.assign(ncounts, 0);
                if (!src_e.activations.empty()) {
                    dst_e.activations.assign(src_e.activations.size(), 0.0f);
                }
            } else if (dst_e.sums.size() != src_e.sums.size() || dst_e.counts.size() != ncounts) {
                err = "incompatible imatrix shape for tensor '" + name + "' in " + sources[si].path;
                return false;
            }

            // Normalize each expert/matrix slice by its own sample count first so corpus length doesn't skew weights,
            // while preserving relative expert firing frequencies across experts within a 3D MoE tensor.
            double mean_count = 0.0;
            for (const int64_t c : src_e.counts) {
                mean_count += (double) std::max<int64_t>(0, c);
            }
            mean_count = ncounts > 0 ? mean_count / (double) ncounts : 0.0;
            if (mean_count <= 0.0) {
                continue;
            }

            const double scale = w_norm * SYNTH_COUNT_SCALE / mean_count;
            for (size_t j = 0; j < ncounts; ++j) {
                const int64_t c_src = std::max<int64_t>(0, src_e.counts[j]);
                const int64_t c_add = (int64_t) std::llround((double) c_src * scale);
                if (c_src == 0 || c_add == 0) {
                    continue;
                }
                const double val_scale = (double) c_add / (double) c_src;
                dst_e.counts[j] += c_add;
                for (size_t i = 0; i < ne0; ++i) {
                    dst_e.sums[j * ne0 + i] += (float) ((double) src_e.sums[j * ne0 + i] * val_scale);
                }
                if (!dst_e.activations.empty() && src_e.activations.size() == dst_e.activations.size()) {
                    for (size_t i = 0; i < ne0; ++i) {
                        dst_e.activations[j * ne0 + i] += (float) ((double) src_e.activations[j * ne0 + i] * val_scale);
                    }
                }
            }
        }
    }

    out.imatrix.chunk_size    = max_chunk_size > 0 ? max_chunk_size : 512;
    out.imatrix.chunk_count   = total_chunks;
    out.imatrix.n_layer_nextn = max_nextn;
    out.imatrix.has_metadata  = true;

    std::ostringstream hss;
    for (const auto & [label, w] : out.weights) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.6f", w);
        hss << label << "=" << buf << ";";
    }
    out.blend_hash = hex64(fnv1a64(hss.str()));
    return true;
}

bool quant_advisor_save_imatrix_gguf(const quant_advisor_blended_imatrix & blended,
                                     const std::string & out_path,
                                     std::string & err) {
    const auto & im = blended.imatrix;
    if (im.entries.empty()) {
        err = "cannot save empty imatrix";
        return false;
    }

    size_t data_size = 0;
    size_t n_tensors = 0;
    for (const auto & [name, e] : im.entries) {
        if (e.sums.empty() || e.counts.empty()) {
            continue;
        }
        data_size += e.sums.size() * sizeof(float) + e.counts.size() * sizeof(float) + 2 * ggml_tensor_overhead() + 256;
        n_tensors += 2;
        if (!e.activations.empty()) {
            data_size += e.activations.size() * sizeof(float) + ggml_tensor_overhead() + 128;
            n_tensors += 1;
        }
    }
    data_size += 1024 * 1024 + n_tensors * 128;

    ggml_init_params params = {
        /*.mem_size   =*/ data_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        err = "ggml_init failed for imatrix save";
        return false;
    }
    gguf_context * ctx_gguf = gguf_init_empty();

    gguf_set_val_str(ctx_gguf, "general.type", "imatrix");
    std::vector<const char *> ds_ptrs;
    ds_ptrs.reserve(im.datasets.size());
    for (const auto & d : im.datasets) {
        ds_ptrs.push_back(d.c_str());
    }
    if (!ds_ptrs.empty()) {
        gguf_set_arr_str(ctx_gguf, LLM_KV_IMATRIX_DATASETS, ds_ptrs.data(), ds_ptrs.size());
    }
    gguf_set_val_u32(ctx_gguf, LLM_KV_IMATRIX_CHUNK_COUNT, (uint32_t) std::max(1, im.chunk_count));
    gguf_set_val_u32(ctx_gguf, LLM_KV_IMATRIX_CHUNK_SIZE,  (uint32_t) std::max(1, im.chunk_size));
    if (im.n_layer_nextn > 0) {
        gguf_set_val_u32(ctx_gguf, LLM_KV_IMATRIX_N_LAYER_NEXTN, (uint32_t) im.n_layer_nextn);
    }

    for (const auto & [name, e] : im.entries) {
        if (e.sums.empty() || e.counts.empty()) {
            continue;
        }
        const int64_t nmat = (int64_t) e.counts.size();
        const int64_t ne0  = (int64_t) (e.sums.size() / e.counts.size());

        ggml_tensor * in_sum2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, nmat);
        ggml_tensor * counts  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, nmat);
        ggml_format_name(in_sum2, "%s.in_sum2", name.c_str());
        ggml_format_name(counts,  "%s.counts",  name.c_str());

        for (size_t i = 0; i < e.sums.size(); ++i) {
            ((float *) in_sum2->data)[i] = e.sums[i];
        }
        for (size_t j = 0; j < e.counts.size(); ++j) {
            ((float *) counts->data)[j] = (float) e.counts[j];
        }
        gguf_add_tensor(ctx_gguf, in_sum2);
        gguf_add_tensor(ctx_gguf, counts);

        if (!e.activations.empty() && e.activations.size() == e.sums.size()) {
            ggml_tensor * in_sum = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, nmat);
            ggml_format_name(in_sum, "%s.in_sum", name.c_str());
            for (size_t i = 0; i < e.activations.size(); ++i) {
                ((float *) in_sum->data)[i] = e.activations[i];
            }
            gguf_add_tensor(ctx_gguf, in_sum);
        }
    }

    const bool ok = gguf_write_to_file(ctx_gguf, out_path.c_str(), false);
    gguf_free(ctx_gguf);
    ggml_free(ctx);
    if (!ok) {
        err = "gguf_write_to_file failed for " + out_path;
        return false;
    }
    return true;
}
