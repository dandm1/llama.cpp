#include "swapper.h"

#include "gguf.h"
#include "llama-ext.h"
#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <thread>

namespace {

template <typename Fn>
void parallel_for_range(int n, int n_threads, Fn && fn) {
    if (n <= 1 || n_threads <= 1) {
        for (int i = 0; i < n; ++i) {
            fn(i);
        }
        return;
    }
    const int nt = std::min(n, n_threads);
    std::vector<std::thread> threads;
    threads.reserve(nt - 1);
    for (int t = 1; t < nt; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = t; i < n; i += nt) {
                fn(i);
            }
        });
    }
    for (int i = 0; i < n; i += nt) {
        fn(i);
    }
    for (auto & th : threads) {
        th.join();
    }
}

void dequantize_to_f32(ggml_type src_type, const uint8_t * src, float * dst, int64_t ne) {
    if (src_type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) ne * sizeof(float));
    } else if (src_type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) src, dst, ne);
    } else if (src_type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, dst, ne);
    } else {
        const auto * traits = ggml_get_type_traits(src_type);
        if (traits && traits->to_float) {
            traits->to_float(src, dst, ne);
        } else {
            std::memset(dst, 0, (size_t) ne * sizeof(float));
        }
    }
}

void convert_from_f32(ggml_type dst_type, const float * src, uint8_t * dst, int64_t ne) {
    if (dst_type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) ne * sizeof(float));
    } else if (dst_type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(src, (ggml_fp16_t *) dst, ne);
    } else if (dst_type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(src, (ggml_bf16_t *) dst, ne);
    } else {
        GGML_ABORT("convert_from_f32 only supports F32/F16/BF16");
    }
}

bool read_tensor_rows(std::ifstream & fin, const quant_advisor_source_tensor & st, int64_t row0, int64_t nr, std::vector<uint8_t> & buf) {
    const size_t row_bytes = ggml_row_size(st.type, st.ne[0]);
    buf.resize((size_t) nr * row_bytes);
    fin.seekg((std::streamoff) (st.data_offset + (size_t) row0 * row_bytes));
    return (bool) fin.read((char *) buf.data(), (std::streamsize) buf.size());
}

void recompute_strides(ggml_tensor * t, ggml_type new_type) {
    t->type  = new_type;
    t->nb[0] = ggml_type_size(new_type);
    t->nb[1] = t->nb[0] * ((size_t) t->ne[0] / (size_t) ggml_blck_size(new_type));
    t->nb[2] = t->nb[1] * (size_t) t->ne[1];
    t->nb[3] = t->nb[2] * (size_t) t->ne[2];
}

} // namespace

bool quant_advisor_source_index::open(const std::string & first_gguf_path, std::string & err) {
    tensors.clear();

    std::vector<std::string> paths;
    {
        const gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        gguf_context * ctx = gguf_init_from_file(first_gguf_path.c_str(), gp);
        if (!ctx) {
            err = "failed to open source GGUF: " + first_gguf_path;
            return false;
        }
        const int64_t split_key = gguf_find_key(ctx, "split.count");
        const int n_split = (split_key >= 0 && gguf_get_kv_type(ctx, split_key) == GGUF_TYPE_UINT16)
            ? (int) gguf_get_val_u16(ctx, split_key)
            : 1;
        gguf_free(ctx);

        if (n_split <= 1) {
            paths.push_back(first_gguf_path);
        } else {
            std::vector<char> prefix(first_gguf_path.size() + 1);
            if (!llama_split_prefix(prefix.data(), prefix.size(), first_gguf_path.c_str(), 0, n_split)) {
                err = first_gguf_path + " is not shard 0 of " + std::to_string(n_split);
                return false;
            }
            for (int i = 0; i < n_split; ++i) {
                std::vector<char> p(first_gguf_path.size() + 64);
                llama_split_path(p.data(), p.size(), prefix.data(), i, n_split);
                paths.emplace_back(p.data());
            }
        }
    }

    for (const auto & p : paths) {
        ggml_context * ctx_meta = nullptr;
        const gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ &ctx_meta };
        gguf_context * gctx = gguf_init_from_file(p.c_str(), gp);
        if (!gctx) {
            err = "failed to read source GGUF shard: " + p;
            if (ctx_meta) { ggml_free(ctx_meta); }
            return false;
        }
        const size_t base_off = gguf_get_data_offset(gctx);
        const int64_t nt      = gguf_get_n_tensors(gctx);
        for (int64_t ti = 0; ti < nt; ++ti) {
            const char * name = gguf_get_tensor_name(gctx, ti);
            const ggml_tensor * mt = ggml_get_tensor(ctx_meta, name);
            if (!mt) {
                continue;
            }
            quant_advisor_source_tensor st;
            st.path        = p;
            st.data_offset = base_off + gguf_get_tensor_offset(gctx, ti);
            st.nbytes      = ggml_nbytes(mt);
            st.type        = mt->type;
            for (int d = 0; d < 4; ++d) {
                st.ne[d] = mt->ne[d];
            }
            tensors[name] = std::move(st);
        }
        gguf_free(gctx);
        if (ctx_meta) {
            ggml_free(ctx_meta);
        }
    }
    return true;
}

const quant_advisor_source_tensor * quant_advisor_source_index::find(const std::string & name) const {
    const auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}

bool quant_advisor_source_index::compute_imatrix_mse(const std::string & name,
                                                     ggml_type target_type,
                                                     const std::vector<float> & importance,
                                                     double & mse_out,
                                                     size_t & qbytes_out,
                                                     std::string & err,
                                                     int n_threads) const {
    const auto * st = find(name);
    if (!st) {
        err = "source tensor not found: " + name;
        return false;
    }

    const ggml_type eff = quant_advisor_effective_type(st->ne, true, st->type, target_type);
    const int64_t n_per_row       = st->ne[0];
    const int64_t rows_per_expert = st->ne[1];
    const int64_t n_rows          = st->ne[1] * st->ne[2] * st->ne[3];
    const size_t  q_row_bytes     = ggml_row_size(eff, n_per_row);
    qbytes_out                    = q_row_bytes * (size_t) n_rows;

    const float * imat_ptr = nullptr;
    if (!importance.empty() && importance.size() == (size_t) (st->ne[0] * st->ne[2] * st->ne[3])) {
        imat_ptr = importance.data();
    }

    std::ifstream fin(st->path, std::ios::binary);
    if (!fin) {
        err = "failed to open source shard: " + st->path;
        return false;
    }

    const int nt = n_threads > 0 ? n_threads : std::max(1, (int) std::thread::hardware_concurrency() - 1);
    constexpr size_t slice_bytes = 32ull * 1024 * 1024;
    constexpr int64_t rows_per_job = 64;
    const int64_t rows_per_slice = std::max<int64_t>(1, (int64_t) (slice_bytes / (sizeof(float) * (size_t) n_per_row)) / rows_per_job) * rows_per_job;

    std::vector<uint8_t> src_buf;
    std::vector<float>   f32_orig;
    std::vector<float>   f32_deq;
    std::vector<uint8_t> q_buf;

    double weighted_err = 0.0;
    double weight_sum   = 0.0;

    for (int64_t row0 = 0; row0 < n_rows; row0 += rows_per_slice) {
        const int64_t nr = std::min(rows_per_slice, n_rows - row0);
        const int64_t ne = nr * n_per_row;
        if (!read_tensor_rows(fin, *st, row0, nr, src_buf)) {
            err = "failed to read rows of " + name;
            return false;
        }
        f32_orig.resize((size_t) ne);
        dequantize_to_f32(st->type, src_buf.data(), f32_orig.data(), ne);

        q_buf.resize(q_row_bytes * (size_t) nr);
        std::vector<std::pair<int64_t, int64_t>> jobs;
        for (int64_t r = row0; r < row0 + nr; r = jobs.back().second) {
            jobs.emplace_back(r, std::min({ row0 + nr, r + rows_per_job, (r / rows_per_expert + 1) * rows_per_expert }));
        }

        parallel_for_range((int) jobs.size(), nt, [&](int j) {
            const int64_t r0 = jobs[j].first;
            const int64_t r1 = jobs[j].second;
            const float * im = imat_ptr ? imat_ptr + (r0 / rows_per_expert) * n_per_row : nullptr;
            ggml_quantize_chunk(eff, f32_orig.data(), q_buf.data(), (r0 - row0) * n_per_row, r1 - r0, n_per_row, im);
        });

        f32_deq.resize((size_t) ne);
        dequantize_to_f32(eff, q_buf.data(), f32_deq.data(), ne);

        for (int64_t r = 0; r < nr; ++r) {
            const int64_t global_r = row0 + r;
            const float * im = imat_ptr ? imat_ptr + (global_r / rows_per_expert) * n_per_row : nullptr;
            const float * a  = f32_orig.data() + r * n_per_row;
            const float * b  = f32_deq.data()  + r * n_per_row;
            for (int64_t c = 0; c < n_per_row; ++c) {
                const double d = (double) a[c] - (double) b[c];
                const double w = im ? (double) std::max(0.0f, im[c]) : 1.0;
                weighted_err += w * d * d;
                weight_sum   += w;
            }
        }
    }

    mse_out = weight_sum > 0.0 ? weighted_err / weight_sum : 0.0;
    return true;
}

quant_advisor_swap_guard::~quant_advisor_swap_guard() {
    std::string ignore_err;
    restore(ignore_err);
}

bool quant_advisor_swap_guard::apply(const llama_model * model,
                                     const quant_advisor_source_index & src,
                                     const quant_advisor_blended_imatrix * imat,
                                     const std::map<std::string, ggml_type> & overrides,
                                     std::string & err,
                                     int n_threads) {
    if (!saved.empty()) {
        if (!restore(err)) {
            return false;
        }
    }
    source        = &src;
    types_changed = false;

    const int nt = n_threads > 0 ? n_threads : std::max(1, (int) std::thread::hardware_concurrency() - 1);

    for (const auto & [name, req_type] : overrides) {
        const auto * st = src.find(name);
        if (!st) {
            err = "swapper: source tensor missing in index: " + name;
            restore(err);
            return false;
        }
        const std::vector<ggml_tensor *> copies = llama_quant_get_tensors(model, name.c_str());
        if (copies.empty()) {
            continue;
        }

        const ggml_type eff_type = quant_advisor_effective_type(st->ne, true, st->type, req_type);
        const int64_t n_per_row       = st->ne[0];
        const int64_t rows_per_expert = st->ne[1];
        const int64_t n_rows          = st->ne[1] * st->ne[2] * st->ne[3];
        const size_t  q_row_bytes     = ggml_row_size(eff_type, n_per_row);
        const size_t  q_total_bytes   = q_row_bytes * (size_t) n_rows;

        std::vector<float> imp = imat ? imat->importance_for(name) : std::vector<float>{};
        const float * imat_ptr = (!imp.empty() && imp.size() == (size_t) (st->ne[0] * st->ne[2] * st->ne[3])) ? imp.data() : nullptr;

        std::ifstream fin(st->path, std::ios::binary);
        if (!fin) {
            err = "swapper: cannot open source shard: " + st->path;
            restore(err);
            return false;
        }

        // Quantize from source into quantized_all one row-slice at a time
        std::vector<uint8_t> quantized_all(q_total_bytes);
        constexpr size_t slice_bytes   = 64ull * 1024 * 1024;
        constexpr int64_t rows_per_job = 64;
        const int64_t rows_per_slice   = std::max<int64_t>(1, (int64_t) (slice_bytes / (sizeof(float) * (size_t) n_per_row)) / rows_per_job) * rows_per_job;

        std::vector<uint8_t> src_buf;
        std::vector<float>   f32_buf;

        for (int64_t row0 = 0; row0 < n_rows; row0 += rows_per_slice) {
            const int64_t nr = std::min(rows_per_slice, n_rows - row0);
            const int64_t ne = nr * n_per_row;
            if (!read_tensor_rows(fin, *st, row0, nr, src_buf)) {
                err = "swapper: failed reading rows of " + name;
                restore(err);
                return false;
            }
            f32_buf.resize((size_t) ne);
            dequantize_to_f32(st->type, src_buf.data(), f32_buf.data(), ne);

            std::vector<std::pair<int64_t, int64_t>> jobs;
            for (int64_t r = row0; r < row0 + nr; r = jobs.back().second) {
                jobs.emplace_back(r, std::min({ row0 + nr, r + rows_per_job, (r / rows_per_expert + 1) * rows_per_expert }));
            }

            uint8_t * dst_slice = quantized_all.data() + (size_t) row0 * q_row_bytes;
            parallel_for_range((int) jobs.size(), nt, [&](int j) {
                const int64_t r0 = jobs[j].first;
                const int64_t r1 = jobs[j].second;
                const float * im = imat_ptr ? imat_ptr + (r0 / rows_per_expert) * n_per_row : nullptr;
                ggml_quantize_chunk(eff_type, f32_buf.data(), dst_slice, (r0 - row0) * n_per_row, r1 - r0, n_per_row, im);
            });
        }

        // Apply to every loaded copy of this tensor (handles tied embeddings / multi-copy tensors)
        for (ggml_tensor * t : copies) {
            const bool loaded_is_float = (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16);
            if (loaded_is_float && st->type == t->type) {
                // Path A: fake-quantize in-place (zero type change, zero buffer realloc, zero ctx rebuild!)
                const size_t dst_row_bytes = ggml_row_size(t->type, n_per_row);
                std::vector<uint8_t> staged;
                const bool use_staged = !ggml_backend_buffer_is_host(t->buffer);
                if (use_staged) {
                    staged.resize(ggml_nbytes(t));
                }
                std::vector<uint8_t> deq_slice;
                for (int64_t row0 = 0; row0 < n_rows; row0 += rows_per_slice) {
                    const int64_t nr = std::min(rows_per_slice, n_rows - row0);
                    const int64_t ne = nr * n_per_row;
                    f32_buf.resize((size_t) ne);
                    dequantize_to_f32(eff_type, quantized_all.data() + (size_t) row0 * q_row_bytes, f32_buf.data(), ne);
                    deq_slice.resize((size_t) nr * dst_row_bytes);
                    convert_from_f32(t->type, f32_buf.data(), deq_slice.data(), ne);
                    if (use_staged) {
                        std::memcpy(staged.data() + (size_t) row0 * dst_row_bytes, deq_slice.data(), deq_slice.size());
                    } else {
                        ggml_backend_tensor_set(t, deq_slice.data(), (size_t) row0 * dst_row_bytes, deq_slice.size());
                    }
                }
                if (use_staged) {
                    ggml_backend_tensor_set(t, staged.data(), 0, staged.size());
                }

                quant_advisor_saved_tensor sv;
                sv.tensor   = t;
                sv.in_place = true;
                sv.src_name = name;
                saved.push_back(std::move(sv));
            } else {
                // Path B: standalone backend buffer swap (handles quantized working models like 290 GB GLM-5.2)
                quant_advisor_saved_tensor sv;
                sv.tensor      = t;
                sv.in_place    = false;
                sv.src_name    = name;
                sv.orig_type   = t->type;
                for (int d = 0; d < 4; ++d) {
                    sv.orig_nb[d] = t->nb[d];
                }
                sv.orig_data   = t->data;
                sv.orig_buffer = t->buffer;

                recompute_strides(t, eff_type);
                ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(sv.orig_buffer);
                const size_t alloc_size = ggml_backend_buft_get_alloc_size(buft, t);
                const size_t need_size  = std::max(alloc_size, q_total_bytes + 256);
                ggml_backend_buffer_t tmp_buf = ggml_backend_buft_alloc_buffer(buft, need_size);
                if (!tmp_buf) {
                    t->type = sv.orig_type;
                    for (int d = 0; d < 4; ++d) {
                        t->nb[d] = sv.orig_nb[d];
                    }
                    err = "swapper: failed to allocate standalone buffer (" + std::to_string(need_size) + " bytes) on " + ggml_backend_buft_name(buft);
                    restore(err);
                    return false;
                }
                sv.temp_buffer = tmp_buf;

                if (sv.orig_type != eff_type) {
                    types_changed = true;
                }
                t->buffer = tmp_buf;
                t->data   = ggml_backend_buffer_get_base(tmp_buf);
                ggml_backend_buffer_init_tensor(tmp_buf, t);
                ggml_backend_tensor_set(t, quantized_all.data(), 0, q_total_bytes);

                saved.push_back(std::move(sv));
            }
        }
    }
    return true;
}

bool quant_advisor_swap_guard::restore(std::string & err) {
    bool all_ok = true;
    for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
        auto & sv = *it;
        if (!sv.tensor) {
            continue;
        }
        if (sv.in_place) {
            if (source) {
                const auto * st = source->find(sv.src_name);
                if (st) {
                    std::ifstream fin(st->path, std::ios::binary);
                    if (fin) {
                        const int64_t n_rows     = st->ne[1] * st->ne[2] * st->ne[3];
                        const size_t  row_bytes  = ggml_row_size(st->type, st->ne[0]);
                        const int64_t slice_rows = std::max<int64_t>(1, (int64_t) ((64ull * 1024 * 1024) / std::max<size_t>(1, row_bytes)));
                        std::vector<uint8_t> buf;
                        for (int64_t r0 = 0; r0 < n_rows; r0 += slice_rows) {
                            const int64_t nr = std::min(slice_rows, n_rows - r0);
                            if (read_tensor_rows(fin, *st, r0, nr, buf)) {
                                ggml_backend_tensor_set(sv.tensor, buf.data(), (size_t) r0 * row_bytes, buf.size());
                            } else {
                                err    = "swapper: failed restoring " + sv.src_name;
                                all_ok = false;
                            }
                        }
                    }
                }
            }
        } else {
            sv.tensor->type   = sv.orig_type;
            for (int d = 0; d < 4; ++d) {
                sv.tensor->nb[d] = sv.orig_nb[d];
            }
            sv.tensor->data   = sv.orig_data;
            sv.tensor->buffer = sv.orig_buffer;
            if (sv.temp_buffer) {
                ggml_backend_buffer_free(sv.temp_buffer);
                sv.temp_buffer = nullptr;
            }
        }
    }
    saved.clear();
    types_changed = false;
    return all_ok;
}
