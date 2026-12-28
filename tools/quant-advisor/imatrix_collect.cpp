#include "imatrix_collect.h"
#include "cuda_quantize.h"

#include "gguf.h"
#include "llama-arch.h"
#include "log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace {

std::string strip_tensor_name(const char * name) {
    if (!name) {
        return {};
    }
    const char * p = std::strchr(name, '#');
    if (p != nullptr) {
        ++p;
        const char * q = std::strchr(p, '#');
        return q != nullptr ? std::string(p, (size_t) (q - p)) : std::string(p);
    }
    return std::string(name);
}

bool vec_all_finite(const float * v, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) {
            return false;
        }
    }
    return true;
}

int parse_cuda_dev_id(const struct ggml_tensor * t) {
    if (!t || !t->buffer || ggml_backend_buffer_is_host(t->buffer)) {
        return -1;
    }
    ggml_backend_buffer_type_t bt = ggml_backend_buffer_get_type(t->buffer);
    if (!bt) {
        return -1;
    }
    const char * bname = ggml_backend_buft_name(bt);
    if (!bname || std::strncmp(bname, "CUDA", 4) != 0 || bname[4] < '0' || bname[4] > '9') {
        return -1;
    }
    return std::atoi(bname + 4);
}

} // namespace

void quant_advisor_imatrix_collector::reset() {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_stats.clear();
    n_gpu_ops = 0;
    n_cpu_ops = 0;
    accum_sec = 0.0;
}

bool quant_advisor_imatrix_collector::on_eval(struct ggml_tensor * t, bool ask) {
    if (t == nullptr || (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID)) {
        return false;
    }
    const struct ggml_tensor * src0 = t->src[0];
    const struct ggml_tensor * src1 = t->src[1];
    if (src0 == nullptr || src1 == nullptr) {
        return false;
    }

    const std::string wname = strip_tensor_name(src0->name);
    if (ask) {
        if (t->op == GGML_OP_MUL_MAT_ID) {
            return true;
        }
        if (src1->ne[1] < 16 || src1->type != GGML_TYPE_F32) {
            return false;
        }
        const bool is_output = (wname == "output.weight" || wname == "token_embd.weight" || wname == "nextn.post_projection.weight");
        const bool is_nextn  = (wname == "nextn.pre_projection.weight");
        return wname.rfind("blk.", 0) == 0 || (process_output && is_output) || is_nextn;
    }

    std::lock_guard<std::mutex> lock(m_mutex);
    const auto t_cb0 = std::chrono::steady_clock::now();

    const int64_t ne0 = src1->ne[0];
    const int src1_cuda_dev = (src1->type == GGML_TYPE_F32 && src1->nb[0] == sizeof(float) && (src1->nb[1] % sizeof(float)) == 0)
        ? parse_cuda_dev_id(src1)
        : -1;

    // Fast path: GPU-side CUDA reduction directly on src1->data (avoids copying 150 MiB/op activations over PCIe!)
    if (src1_cuda_dev >= 0 && qa_cuda_quant_available() > 0) {
        if (t->op == GGML_OP_MUL_MAT_ID) {
            const ggml_tensor * ids = t->src[2];
            if (ids && ids->ne[1] == src1->ne[2] && ids->type == GGML_TYPE_I32 &&
                ids->nb[0] == sizeof(int32_t) && (ids->nb[1] % sizeof(int32_t)) == 0 &&
                (src1->nb[2] % sizeof(float)) == 0) {
                const int64_t n_as     = src0->ne[2];
                const int64_t n_ids    = ids->ne[0];
                const int64_t n_tokens = src1->ne[2];
                const int ids_dev = parse_cuda_dev_id(ids);
                const bool ids_same_gpu = (ids_dev == src1_cuda_dev);
                const int32_t * ids_ptr = nullptr;
                if (ids_same_gpu) {
                    ids_ptr = (const int32_t *) ids->data;
                } else {
                    m_ids_buf.resize(ggml_nbytes(ids));
                    ggml_backend_tensor_get(ids, m_ids_buf.data(), 0, ggml_nbytes(ids));
                    ids_ptr = (const int32_t *) m_ids_buf.data();
                }

                auto & e = m_stats[wname];
                if (e.values.empty()) {
                    e.activations.assign((size_t) (ne0 * n_as), 0.0f);
                    e.values.assign((size_t) (ne0 * n_as), 0.0f);
                    e.counts.assign((size_t) n_as, 0);
                } else if (e.values.size() != (size_t) (ne0 * n_as) || e.counts.size() != (size_t) n_as) {
                    LOG_ERR("%s: inconsistent imatrix shape for %s\n", __func__, wname.c_str());
                    return false;
                }

                std::vector<float>   tmp_sq((size_t) (ne0 * n_as));
                std::vector<float>   tmp_act((size_t) (ne0 * n_as));
                std::vector<int64_t> tmp_cnt((size_t) n_as, 0);
                const int rc = qa_cuda_imatrix_reduce_moe(
                    src1_cuda_dev,
                    (const float *) src1->data,
                    ne0, src1->ne[1], n_tokens,
                    (int64_t) (src1->nb[1] / sizeof(float)),
                    (int64_t) (src1->nb[2] / sizeof(float)),
                    ids_ptr, ids_same_gpu ? 1 : 0,
                    n_ids, (int64_t) (ids->nb[1] / sizeof(int32_t)),
                    n_as,
                    tmp_sq.data(), tmp_act.data(), tmp_cnt.data());
                if (rc == 0) {
                    for (int64_t ex = 0; ex < n_as; ++ex) {
                        if (tmp_cnt[(size_t) ex] > 0) {
                            e.counts[(size_t) ex] += tmp_cnt[(size_t) ex];
                            float * dst_v = e.values.data() + ex * ne0;
                            float * dst_a = e.activations.data() + ex * ne0;
                            const float * src_v = tmp_sq.data() + ex * ne0;
                            const float * src_a = tmp_act.data() + ex * ne0;
                            for (int64_t j = 0; j < ne0; ++j) {
                                dst_v[j] += src_v[j];
                                dst_a[j] += src_a[j];
                            }
                            if (!vec_all_finite(dst_v, (size_t) ne0)) {
                                LOG_ERR("%s: non-finite GPU imatrix values in %s\n", __func__, wname.c_str());
                                return false;
                            }
                        }
                    }
                    ++n_gpu_ops;
                    accum_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cb0).count();
                    return true;
                }
            }
        } else if (src1->ne[2] == 1 && src1->ne[3] == 1 && src0->ne[2] == 1 && src0->ne[3] == 1) {
            auto & e = m_stats[wname];
            if (e.values.empty()) {
                e.activations.assign((size_t) ne0, 0.0f);
                e.values.assign((size_t) ne0, 0.0f);
                e.counts.assign(1, 0);
            } else if (e.values.size() != (size_t) ne0) {
                LOG_ERR("%s: inconsistent dense imatrix shape for %s\n", __func__, wname.c_str());
                return false;
            }
            std::vector<float> tmp_sq((size_t) ne0);
            std::vector<float> tmp_act((size_t) ne0);
            const int rc = qa_cuda_imatrix_reduce_dense(
                src1_cuda_dev,
                (const float *) src1->data,
                ne0, src1->ne[1],
                (int64_t) (src1->nb[1] / sizeof(float)),
                tmp_sq.data(), tmp_act.data());
            if (rc == 0) {
                for (int64_t j = 0; j < ne0; ++j) {
                    e.values[(size_t) j]      += tmp_sq[(size_t) j];
                    e.activations[(size_t) j] += tmp_act[(size_t) j];
                }
                if (!vec_all_finite(e.values.data(), e.values.size())) {
                    LOG_ERR("%s: non-finite dense GPU imatrix values in %s\n", __func__, wname.c_str());
                    return false;
                }
                e.counts[0] += ggml_nrows(src1);
                ++n_gpu_ops;
                accum_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cb0).count();
                return true;
            }
        }
    }

    const bool is_host = ggml_backend_buffer_is_host(src1->buffer);
    if (!is_host) {
        const size_t nbytes = ggml_nbytes(src1);
        m_src1_buf.resize(nbytes);
        ggml_backend_tensor_get(src1, m_src1_buf.data(), 0, nbytes);
    }
    const char * data = is_host ? (const char *) src1->data : m_src1_buf.data();

    if (t->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = t->src[2];
        if (!ids || ids->ne[1] != src1->ne[2]) {
            return true;
        }
        const int64_t n_as     = src0->ne[2];
        const int64_t n_ids    = ids->ne[0];
        const int64_t n_tokens = src1->ne[2];

        m_ids_buf.resize(ggml_nbytes(ids));
        ggml_backend_tensor_get(ids, m_ids_buf.data(), 0, ggml_nbytes(ids));

        auto & e = m_stats[wname];
        if (e.values.empty()) {
            e.activations.assign((size_t) (ne0 * n_as), 0.0f);
            e.values.assign((size_t) (ne0 * n_as), 0.0f);
            e.counts.assign((size_t) n_as, 0);
        } else if (e.values.size() != (size_t) (ne0 * n_as) || e.counts.size() != (size_t) n_as) {
            LOG_ERR("%s: inconsistent imatrix shape for %s\n", __func__, wname.c_str());
            return false;
        }

        std::vector<uint8_t> touched((size_t) n_as, 0);
        std::vector<std::vector<std::pair<int64_t, int64_t>>> by_expert((size_t) n_as);
        for (int64_t idx = 0; idx < n_ids; ++idx) {
            const int64_t i11 = idx % src1->ne[1];
            for (int64_t row = 0; row < n_tokens; ++row) {
                const int32_t ex = *(const int32_t *) (m_ids_buf.data() + row * ids->nb[1] + idx * ids->nb[0]);
                if (ex >= 0 && ex < n_as) {
                    by_expert[(size_t) ex].emplace_back(i11, row);
                    e.counts[(size_t) ex]++;
                    touched[(size_t) ex] = 1;
                }
            }
        }

        const int n_acc = std::min<int>((int) n_as, std::max(1, std::min(16, (int) std::thread::hardware_concurrency())));
        auto worker = [&](int t_idx) {
            for (int64_t ex = t_idx; ex < n_as; ex += n_acc) {
                const auto & items = by_expert[(size_t) ex];
                if (items.empty()) {
                    continue;
                }
                float * acc = e.values.data() + ex * ne0;
                float * act = e.activations.data() + ex * ne0;
                for (const auto & [i11, row] : items) {
                    const float * x = (const float *) (data + i11 * src1->nb[1] + row * src1->nb[2]);
                    for (int64_t j = 0; j < ne0; ++j) {
                        acc[j] += x[j] * x[j];
                        act[j] += x[j];
                    }
                }
            }
        };

        if (n_acc > 1 && n_tokens * n_ids >= 64) {
            std::vector<std::thread> threads;
            threads.reserve((size_t) n_acc);
            for (int ti = 0; ti < n_acc; ++ti) {
                threads.emplace_back(worker, ti);
            }
            for (auto & th : threads) {
                th.join();
            }
        } else {
            worker(0);
        }

        for (int64_t ex = 0; ex < n_as; ++ex) {
            if (touched[(size_t) ex] && !vec_all_finite(e.values.data() + ex * ne0, (size_t) ne0)) {
                LOG_ERR("%s: non-finite imatrix values in %s\n", __func__, wname.c_str());
                return false;
            }
        }
    } else {
        auto & e = m_stats[wname];
        const int64_t n_mat = src0->ne[2] * src0->ne[3];
        if (e.values.empty()) {
            e.activations.assign((size_t) (ne0 * n_mat), 0.0f);
            e.values.assign((size_t) (ne0 * n_mat), 0.0f);
            e.counts.assign(1, 0);
        } else if (e.values.size() != (size_t) (ne0 * n_mat)) {
            LOG_ERR("%s: inconsistent dense imatrix shape for %s\n", __func__, wname.c_str());
            return false;
        }

        const int64_t n_rows_s1 = src1->ne[1];
        const int64_t total_work = src1->ne[3] * src1->ne[2] * n_rows_s1 * ne0;
        const int n_acc = (total_work >= 1 << 18 && n_rows_s1 >= 64)
            ? std::min<int>((int) n_rows_s1, std::max(1, std::min(16, (int) std::thread::hardware_concurrency())))
            : 1;

        if (n_acc > 1 && src1->ne[2] == 1 && src1->ne[3] == 1) {
            std::vector<std::vector<float>> t_val((size_t) n_acc, std::vector<float>((size_t) ne0, 0.0f));
            std::vector<std::vector<float>> t_act((size_t) n_acc, std::vector<float>((size_t) ne0, 0.0f));
            std::vector<std::thread> threads;
            threads.reserve((size_t) n_acc);
            const int64_t rows_per = (n_rows_s1 + n_acc - 1) / n_acc;
            for (int ti = 0; ti < n_acc; ++ti) {
                const int64_t r0 = (int64_t) ti * rows_per;
                const int64_t r1 = std::min(n_rows_s1, r0 + rows_per);
                threads.emplace_back([&, ti, r0, r1]() {
                    float * acc = t_val[(size_t) ti].data();
                    float * act = t_act[(size_t) ti].data();
                    for (int64_t row = r0; row < r1; ++row) {
                        const float * x = (const float *) (data + row * src1->nb[1]);
                        for (int64_t j = 0; j < ne0; ++j) {
                            const float v = x[j];
                            acc[j] += v * v;
                            act[j] += v;
                        }
                    }
                });
            }
            for (auto & th : threads) {
                th.join();
            }
            float * acc = e.values.data();
            float * act = e.activations.data();
            for (int ti = 0; ti < n_acc; ++ti) {
                const float * sv = t_val[(size_t) ti].data();
                const float * sa = t_act[(size_t) ti].data();
                for (int64_t j = 0; j < ne0; ++j) {
                    acc[j] += sv[j];
                    act[j] += sa[j];
                }
            }
        } else {
            for (int64_t i3 = 0; i3 < src1->ne[3]; ++i3) {
                for (int64_t i2 = 0; i2 < src1->ne[2]; ++i2) {
                    const int64_t mat_id = (i3 % src0->ne[3]) * src0->ne[2] + (i2 % src0->ne[2]);
                    float * acc = e.values.data() + mat_id * ne0;
                    float * act = e.activations.data() + mat_id * ne0;
                    for (int64_t row = 0; row < n_rows_s1; ++row) {
                        const float * x = (const float *) (data + row * src1->nb[1] + i2 * src1->nb[2] + i3 * src1->nb[3]);
                        for (int64_t j = 0; j < ne0; ++j) {
                            const float v = x[j];
                            acc[j] += v * v;
                            act[j] += v;
                        }
                    }
                }
            }
        }

        if (!vec_all_finite(e.values.data(), e.values.size())) {
            LOG_ERR("%s: non-finite dense imatrix values in %s\n", __func__, wname.c_str());
            return false;
        }
        for (auto & c : e.counts) {
            c += ggml_nrows(src1) / std::max<int64_t>(1, n_mat);
        }
    }

    ++n_cpu_ops;
    accum_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cb0).count();
    return true;
}

bool quant_advisor_imatrix_collector::save_gguf(const std::string & path,
                                                const std::string & dataset_label,
                                                int32_t n_chunks,
                                                std::string & err) const {
    if (m_stats.empty()) {
        err = "imatrix collector has no recorded statistics";
        return false;
    }

    std::vector<std::string> names;
    names.reserve(m_stats.size());
    size_t data_size = 0;
    for (const auto & [k, st] : m_stats) {
        if (st.values.empty() || st.counts.empty()) {
            continue;
        }
        names.push_back(k);
        data_size += GGML_PAD(ggml_tensor_overhead() + sizeof(float) * st.values.size(),      GGML_MEM_ALIGN);
        data_size += GGML_PAD(ggml_tensor_overhead() + sizeof(float) * st.counts.size(),      GGML_MEM_ALIGN);
        data_size += GGML_PAD(ggml_tensor_overhead() + sizeof(float) * st.activations.size(), GGML_MEM_ALIGN);
    }
    if (names.empty()) {
        err = "imatrix collector has no non-empty tensor entries";
        return false;
    }
    std::sort(names.begin(), names.end());

    struct ggml_init_params gparams = {
        /*.mem_size   =*/ data_size + 4096,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    struct ggml_context * ctx = ggml_init(gparams);
    if (!ctx) {
        err = "ggml_init failed while saving imatrix GGUF";
        return false;
    }
    struct gguf_context * ctx_gguf = gguf_init_empty();

    gguf_set_val_str(ctx_gguf, "general.type", "imatrix");
    const char * ds_arr[1] = { dataset_label.c_str() };
    gguf_set_arr_str(ctx_gguf, "imatrix.datasets", ds_arr, 1);
    gguf_set_val_u32(ctx_gguf, "imatrix.chunk_count", (uint32_t) std::max(0, n_chunks));
    gguf_set_val_u32(ctx_gguf, "imatrix.chunk_size",  (uint32_t) std::max(1, chunk_size));
    if (n_layer_nextn > 0) {
        gguf_set_val_u32(ctx_gguf, "imatrix.n_layer_nextn", (uint32_t) n_layer_nextn);
    }

    for (const auto & name : names) {
        const auto & st   = m_stats.at(name);
        const int64_t nval = (int64_t) st.values.size();
        const int64_t nmat = (int64_t) st.counts.size();
        const int64_t ne0  = nval / nmat;

        struct ggml_tensor * in_sum2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, nmat);
        struct ggml_tensor * counts  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1,   nmat);
        ggml_format_name(in_sum2, "%s.in_sum2", name.c_str());
        ggml_format_name(counts,  "%s.counts",  name.c_str());

        std::memcpy(in_sum2->data, st.values.data(), (size_t) nval * sizeof(float));
        float * c_dst = (float *) counts->data;
        for (int64_t j = 0; j < nmat; ++j) {
            c_dst[j] = (float) st.counts[(size_t) j];
        }
        gguf_add_tensor(ctx_gguf, in_sum2);
        gguf_add_tensor(ctx_gguf, counts);

        if (st.activations.size() == st.values.size()) {
            struct ggml_tensor * in_sum = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, nmat);
            ggml_format_name(in_sum, "%s.in_sum", name.c_str());
            std::memcpy(in_sum->data, st.activations.data(), (size_t) nval * sizeof(float));
            gguf_add_tensor(ctx_gguf, in_sum);
        }
    }

    const bool ok = gguf_write_to_file(ctx_gguf, path.c_str(), /*only_meta=*/false);
    gguf_free(ctx_gguf);
    ggml_free(ctx);
    if (!ok) {
        err = "failed writing imatrix GGUF: " + path;
        return false;
    }
    LOG_INF("%s: saved imatrix GGUF %s (%zu tensors, %d chunks)\n",
        __func__, path.c_str(), names.size(), n_chunks);
    return true;
}
