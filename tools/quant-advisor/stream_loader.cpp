#include "stream_loader.h"
#include "cuda_quantize.h"

#include "llama-ext.h"
#include "log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <sstream>
#include <thread>

namespace {

std::string shell_quote_sl(const std::string & s) {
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

std::string strip_tensor_prefix_sl(const char * name) {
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

int32_t parse_blk_layer(const std::string & name) {
    if (name.rfind("blk.", 0) != 0) {
        return -1;
    }
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) {
        return -1;
    }
    try {
        return std::stoi(name.substr(4, dot - 4));
    } catch (...) {
        return -1;
    }
}

bool is_routed_moe_weight(const std::string & name) {
    return name.find("_exps.weight") != std::string::npos;
}

void set_tensor_strides(ggml_tensor * t, ggml_type new_type) {
    t->type  = new_type;
    t->nb[0] = ggml_type_size(new_type);
    t->nb[1] = t->nb[0] * ((size_t) t->ne[0] / (size_t) ggml_blck_size(new_type));
    t->nb[2] = t->nb[1] * (size_t) t->ne[1];
    t->nb[3] = t->nb[2] * (size_t) t->ne[2];
}

template <typename Fn>
void parallel_for_sl(int n, int n_threads, Fn && fn) {
    if (n <= 1 || n_threads <= 1) {
        for (int i = 0; i < n; ++i) {
            fn(i);
        }
        return;
    }
    const int nt = std::min(n, n_threads);
    std::vector<std::thread> workers;
    workers.reserve((size_t) (nt - 1));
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

bool is_unquantized_float(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
}

} // namespace

bool quant_advisor_generate_skeleton_gguf(const std::string & safetensors_dir,
                                          const std::string & out_skeleton_path,
                                          const std::string & default_type,
                                          const std::string & backbone_type,
                                          const quant_advisor_source_options & source_opts,
                                          std::string & err) {
    if (!std::filesystem::is_directory(safetensors_dir)) {
        err = "skeleton generation requires a safetensors directory: " + safetensors_dir;
        return false;
    }
    const std::string repo   = quant_advisor_detect_repo_root(source_opts.repo_root);
    const std::string script = (std::filesystem::path(repo) / "tools" / "quant-advisor" / "build_from_safetensors.py").string();
    if (!std::filesystem::is_regular_file(script)) {
        err = "cannot locate build_from_safetensors.py at " + script;
        return false;
    }
    const std::string py = quant_advisor_detect_python(source_opts.python_bin);

    std::ostringstream cmd;
    cmd << shell_quote_sl(py) << " " << shell_quote_sl(script)
        << " --model-dir " << shell_quote_sl(safetensors_dir)
        << " --repo-root " << shell_quote_sl(repo)
        << " --skeleton-only"
        << " --default-type " << shell_quote_sl(default_type.empty() ? "auto" : default_type)
        << " --backbone-type " << shell_quote_sl(backbone_type.empty() ? (default_type.empty() ? "auto" : default_type) : backbone_type)
        << " --out " << shell_quote_sl(out_skeleton_path);
    if (source_opts.no_merge_shared) {
        cmd << " --no-merge-shared";
    }
    if (!source_opts.lora_path.empty()) {
        cmd << " --lora " << shell_quote_sl(source_opts.lora_path)
            << " --lora-scale " << source_opts.lora_scale;
    }

    LOG_INF("%s: generating metadata-only skeleton GGUF %s (type=%s)\n",
        __func__, out_skeleton_path.c_str(), default_type.empty() ? "auto" : default_type.c_str());
    const int rc = std::system(cmd.str().c_str());
    if (rc != 0 || !std::filesystem::is_regular_file(out_skeleton_path)) {
        err = "failed generating skeleton GGUF (exit=" + std::to_string(rc) + ")";
        return false;
    }
    return true;
}

ggml_type quant_advisor_resolve_baseline_type(const std::string & requested,
                                              const quant_advisor_source_index & src) {
    if (!requested.empty() && requested != "auto" && requested != "AUTO") {
        const ggml_type parsed = quant_advisor_parse_type(requested);
        if (parsed != GGML_TYPE_COUNT) {
            return parsed;
        }
    }
    // Auto-detect from source tensors: probe canonical large linear/FFN/MoE weights
    // (avoiding small 2D conv/SSM weights or merged lazy views that promote to F32).
    auto is_preferred_weight = [](const std::string & name) {
        return name.find("ffn_down") != std::string::npos ||
               name.find("ffn_up") != std::string::npos ||
               name.find("ffn_gate") != std::string::npos ||
               name.find("attn_output") != std::string::npos;
    };
    auto is_skip_weight = [](const std::string & name) {
        return name.find("_norm") != std::string::npos ||
               name.find("embd") != std::string::npos ||
               name.find("ssm_conv") != std::string::npos ||
               name.find("ssm_beta") != std::string::npos ||
               name.find("ssm_alpha") != std::string::npos ||
               name == "output.weight";
    };
    std::vector<std::string> candidates;
    for (int pass = 0; pass < 2 && candidates.size() < 4; ++pass) {
        for (const auto & [name, st] : src.tensors) {
            if (st.ne[0] < 512 || st.ne[1] < 512 || is_skip_weight(name)) {
                continue;
            }
            if (pass == 0 && !is_preferred_weight(name)) {
                continue;
            }
            if (pass == 1 && is_preferred_weight(name)) {
                continue;
            }
            candidates.push_back(name);
            if (candidates.size() >= 4) {
                break;
            }
        }
    }
    bool saw_f32 = false;
    for (const auto & name : candidates) {
        const auto & st = src.tensors.at(name);
        if (src.is_safetensors) {
            int fmt = QA_CUDA_SRC_F32;
            std::vector<uint8_t> d, s;
            std::string ignore;
            if (src.read_rows_native(name, 0, 1, fmt, d, s, ignore)) {
                if (fmt == QA_CUDA_SRC_MXFP8 || fmt == QA_CUDA_SRC_FP8_BLOCK128 || fmt == QA_CUDA_SRC_MXFP4) { return GGML_TYPE_Q8_0; }
                if (fmt == QA_CUDA_SRC_BF16)  { return GGML_TYPE_BF16; }
                if (fmt == QA_CUDA_SRC_F16)   { return GGML_TYPE_F16;  }
                if (fmt == QA_CUDA_SRC_F32)   { saw_f32 = true; }
            }
        } else {
            if (st.type == GGML_TYPE_BF16 || st.type == GGML_TYPE_F16) {
                return st.type;
            }
            if (st.type == GGML_TYPE_F32) {
                saw_f32 = true;
            } else {
                return GGML_TYPE_Q8_0;
            }
        }
    }
    if (saw_f32) {
        return GGML_TYPE_F32;
    }
    return GGML_TYPE_Q8_0;
}

bool quant_advisor_materialize_tensor(const quant_advisor_source_index & src,
                                      const quant_advisor_blended_imatrix * imat,
                                      const std::string & name,
                                      const int64_t ne[4],
                                      ggml_type target_type,
                                      std::vector<uint8_t> & out_bytes,
                                      std::string & err,
                                      int n_threads,
                                      const std::string & prefetch_next,
                                      std::vector<uint8_t> * scratch_data,
                                      std::vector<uint8_t> * scratch_scales,
                                      quant_advisor_materialize_stats * stats) {
    const int64_t n_per_row       = ne[0];
    const int64_t rows_per_expert = std::max<int64_t>(1, ne[1]);
    const int64_t n_experts       = std::max<int64_t>(1, ne[2] * ne[3]);
    const int64_t n_rows          = rows_per_expert * n_experts;
    const size_t  row_bytes       = ggml_row_size(target_type, n_per_row);
    const size_t  total_bytes     = (size_t) n_rows * row_bytes;
    const int     nt              = n_threads > 0 ? n_threads : std::max(1, (int) std::thread::hardware_concurrency());

    out_bytes.resize(total_bytes);

    // Fast path 0: unquantized target (F32 / BF16 / F16)
    // Slice at <= 1 GiB (keeps every payload inside /dev/shm IPC), reuse scratch buffers,
    // and convert returned F32 directly without ever re-reading fallback tensors a second time!
    if (is_unquantized_float(target_type)) {
        std::vector<uint8_t> local_nat_data;
        std::vector<uint8_t> local_nat_scales;
        std::vector<uint8_t> & nat_data   = scratch_data   ? *scratch_data   : local_nat_data;
        std::vector<uint8_t> & nat_scales = scratch_scales ? *scratch_scales : local_nat_scales;
        const size_t max_in_row_b = std::max<size_t>(1, (size_t) n_per_row * 4);
        const int64_t slice_rows  = std::max<int64_t>(1, (int64_t) ((1024ull * 1024 * 1024) / max_in_row_b));
        bool saw_exact_native = false;
        bool saw_fallback     = false;

        for (int64_t r0 = 0; r0 < n_rows; r0 += slice_rows) {
            const int64_t nr = std::min(slice_rows, n_rows - r0);
            int fmt = QA_CUDA_SRC_F32;
            std::string nat_err;
            const auto t_r0 = std::chrono::steady_clock::now();
            const bool nat_ok = src.read_rows_native(name, r0, nr, fmt, nat_data, nat_scales, nat_err);
            const auto t_r1 = std::chrono::steady_clock::now();
            if (stats) {
                stats->read_ipc_sec += std::chrono::duration<double>(t_r1 - t_r0).count();
            }
            if (r0 == 0 && !prefetch_next.empty()) {
                src.prefetch(prefetch_next);
            }

            uint8_t * dst = out_bytes.data() + (size_t) r0 * row_bytes;
            const size_t dst_bytes = (size_t) nr * row_bytes;
            const bool exact_match = nat_ok && (
                (target_type == GGML_TYPE_F32  && fmt == QA_CUDA_SRC_F32)  ||
                (target_type == GGML_TYPE_BF16 && fmt == QA_CUDA_SRC_BF16) ||
                (target_type == GGML_TYPE_F16  && fmt == QA_CUDA_SRC_F16));
            if (exact_match && nat_data.size() >= dst_bytes) {
                saw_exact_native = true;
                std::memcpy(dst, nat_data.data(), dst_bytes);
                continue;
            }
            // Non-exact native response carrying F32 (e.g. RoPE-permuted attn_q/k or 1D norms):
            // convert directly in parallel without issuing a second read_rows_f32 IPC!
            if (nat_ok && fmt == QA_CUDA_SRC_F32 && nat_data.size() >= (size_t) nr * (size_t) n_per_row * sizeof(float)) {
                saw_fallback = true;
                const auto t_c0 = std::chrono::steady_clock::now();
                const float * sp_all = reinterpret_cast<const float *>(nat_data.data());
                const int64_t chunk  = std::max<int64_t>(1, nr / nt);
                const int n_jobs     = (int) ((nr + chunk - 1) / chunk);
                parallel_for_sl(n_jobs, nt, [&](int j) {
                    const int64_t s0 = (int64_t) j * chunk;
                    const int64_t sn = std::min(chunk, nr - s0);
                    if (sn <= 0) { return; }
                    const float * sp = sp_all + (size_t) s0 * (size_t) n_per_row;
                    uint8_t * dp = dst + (size_t) s0 * row_bytes;
                    if (target_type == GGML_TYPE_F16) {
                        ggml_fp32_to_fp16_row(sp, (ggml_fp16_t *) dp, sn * n_per_row);
                    } else {
                        ggml_fp32_to_bf16_row(sp, (ggml_bf16_t *) dp, sn * n_per_row);
                    }
                });
                if (stats) {
                    stats->quant_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_c0).count();
                }
                continue;
            }
            // Last-resort fallback (e.g. MXFP8/FP8/BF16 source -> different unquantized float target)
            saw_fallback = true;
            std::vector<float> f32_buf;
            const auto t_f0 = std::chrono::steady_clock::now();
            if (!src.read_rows_f32(name, r0, nr, f32_buf, err)) {
                return false;
            }
            if (stats) {
                stats->read_ipc_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_f0).count();
            }
            if (target_type == GGML_TYPE_F32) {
                std::memcpy(dst, f32_buf.data(), dst_bytes);
            } else {
                const auto t_c0 = std::chrono::steady_clock::now();
                const int64_t chunk = std::max<int64_t>(1, nr / nt);
                const int n_jobs = (int) ((nr + chunk - 1) / chunk);
                parallel_for_sl(n_jobs, nt, [&](int j) {
                    const int64_t s0 = (int64_t) j * chunk;
                    const int64_t sn = std::min(chunk, nr - s0);
                    if (sn <= 0) { return; }
                    const float * sp = f32_buf.data() + (size_t) s0 * (size_t) n_per_row;
                    uint8_t * dp = dst + (size_t) s0 * row_bytes;
                    if (target_type == GGML_TYPE_F16) {
                        ggml_fp32_to_fp16_row(sp, (ggml_fp16_t *) dp, sn * n_per_row);
                    } else {
                        ggml_fp32_to_bf16_row(sp, (ggml_bf16_t *) dp, sn * n_per_row);
                    }
                });
                if (stats) {
                    stats->quant_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_c0).count();
                }
            }
        }
        if (stats) {
            if (saw_exact_native && !saw_fallback) { stats->n_native_fast++; } else { stats->n_f32_fallback++; }
        }
        return true;
    }

    // Fast path 0b: Bit-exact native MXFP4 passthrough (e.g. DeepSeek-V4.1 269 GiB routed experts:
    // zero FP32 decode, zero CPU re-quantization!)
    if (target_type == GGML_TYPE_MXFP4) {
        std::vector<uint8_t> local_nat_data;
        std::vector<uint8_t> local_nat_scales;
        std::vector<uint8_t> & nat_data   = scratch_data   ? *scratch_data   : local_nat_data;
        std::vector<uint8_t> & nat_scales = scratch_scales ? *scratch_scales : local_nat_scales;
        const int64_t slice_rows = std::max<int64_t>(1, (int64_t) ((512ull * 1024 * 1024) / std::max<size_t>(1, row_bytes)));
        bool all_native = true;
        for (int64_t r0 = 0; r0 < n_rows; r0 += slice_rows) {
            const int64_t nr = std::min(slice_rows, n_rows - r0);
            int fmt = QA_CUDA_SRC_F32;
            std::string nat_err;
            const auto t_r0 = std::chrono::steady_clock::now();
            const bool ok = src.read_rows_native(name, r0, nr, fmt, nat_data, nat_scales, nat_err);
            const auto t_r1 = std::chrono::steady_clock::now();
            if (stats) {
                stats->read_ipc_sec += std::chrono::duration<double>(t_r1 - t_r0).count();
            }
            if (r0 == 0 && !prefetch_next.empty()) {
                src.prefetch(prefetch_next);
            }
            const size_t dst_bytes = (size_t) nr * row_bytes;
            if (!ok || fmt != QA_CUDA_SRC_MXFP4 || nat_data.size() < dst_bytes) {
                all_native = false;
                break;
            }
            std::memcpy(out_bytes.data() + (size_t) r0 * row_bytes, nat_data.data(), dst_bytes);
        }
        if (all_native) {
            if (stats) {
                stats->n_native_fast++;
            }
            return true;
        }
    }

    // Fast path 1: Native CUDA quantization (supports MXFP8/BF16/F16/F32 directly -> Q8_0/Q2_K..Q6_K/IQ4_*)
    std::vector<float> imat_vec;
    const float * imat_ptr = nullptr;
    if (imat) {
        imat_vec = imat->importance_for(name);
        if ((int64_t) imat_vec.size() == n_per_row * n_experts) {
            imat_ptr = imat_vec.data();
        }
    }

    if (qa_cuda_quant_available() && qa_cuda_quant_supports_type((int) target_type)) {
        // Keep IPC slice <= 1 GiB (always well below Linux's 2 GiB write() cap) while still
        // aligning slices to whole experts so imatrix indexing per slice is exact.
        const size_t approx_row_b = std::max<size_t>(1, (size_t) n_per_row);
        int64_t cuda_slice = std::max<int64_t>(1, (int64_t) ((1024ull * 1024 * 1024) / approx_row_b));
        if (n_experts > 1) {
            const int64_t exp_per = std::max<int64_t>(1, cuda_slice / rows_per_expert);
            cuda_slice = exp_per * rows_per_expert;
        }

        std::vector<uint8_t> local_nat_data;
        std::vector<uint8_t> local_nat_scales;
        std::vector<uint8_t> & nat_data   = scratch_data   ? *scratch_data   : local_nat_data;
        std::vector<uint8_t> & nat_scales = scratch_scales ? *scratch_scales : local_nat_scales;
        bool used_cuda = true;
        bool saw_native_fast = false;
        for (int64_t r0 = 0; r0 < n_rows; r0 += cuda_slice) {
            const int64_t nr = std::min(cuda_slice, n_rows - r0);
            int src_fmt = QA_CUDA_SRC_F32;
            const auto t_r0 = std::chrono::steady_clock::now();
            if (!src.read_rows_native(name, r0, nr, src_fmt, nat_data, nat_scales, err)) {
                return false;
            }
            const auto t_r1 = std::chrono::steady_clock::now();
            if (stats) {
                stats->read_ipc_sec += std::chrono::duration<double>(t_r1 - t_r0).count();
            }
            if (src_fmt != QA_CUDA_SRC_F32) {
                saw_native_fast = true;
            }
            if (r0 == 0 && !prefetch_next.empty()) {
                src.prefetch(prefetch_next);
            }
            const int64_t exp0   = (n_experts > 1) ? (r0 / rows_per_expert) : 0;
            const float * im_sub = imat_ptr ? (imat_ptr + exp0 * n_per_row) : nullptr;
            const int64_t im_exp = imat_ptr ? std::max<int64_t>(1, n_experts - exp0) : 0;
            uint8_t * dst_slice  = out_bytes.data() + (size_t) r0 * row_bytes;
            const auto t_q0 = std::chrono::steady_clock::now();
            std::vector<float> mxfp4_f32;
            const void * q_in_ptr = nat_data.data();
            const uint8_t * q_sc_ptr = nat_scales.empty() ? nullptr : nat_scales.data();
            int q_in_fmt = src_fmt;
            if (src_fmt == QA_CUDA_SRC_MXFP4) {
                const auto * mx_traits = ggml_get_type_traits(GGML_TYPE_MXFP4);
                const size_t mx_rb = ggml_row_size(GGML_TYPE_MXFP4, n_per_row);
                mxfp4_f32.resize((size_t) nr * (size_t) n_per_row);
                const int64_t chunk = std::max<int64_t>(1, nr / nt);
                const int n_jobs = (int) ((nr + chunk - 1) / chunk);
                parallel_for_sl(n_jobs, nt, [&](int j) {
                    const int64_t s0 = (int64_t) j * chunk;
                    const int64_t sn = std::min(chunk, nr - s0);
                    if (sn > 0 && mx_traits && mx_traits->to_float) {
                        mx_traits->to_float(nat_data.data() + (size_t) s0 * mx_rb, mxfp4_f32.data() + (size_t) s0 * (size_t) n_per_row, sn * n_per_row);
                    }
                });
                q_in_ptr = mxfp4_f32.data();
                q_sc_ptr = nullptr;
                q_in_fmt = QA_CUDA_SRC_F32;
            }
            const int rc = qa_cuda_quantize_rows(
                (int) target_type,
                q_in_fmt,
                q_in_ptr,
                q_sc_ptr,
                dst_slice,
                nr,
                n_per_row,
                rows_per_expert,
                im_sub,
                im_exp,
                256);
            const auto t_q1 = std::chrono::steady_clock::now();
            if (stats) {
                stats->quant_sec += std::chrono::duration<double>(t_q1 - t_q0).count();
            }
            if (rc != 0) {
                used_cuda = false;
                break;
            }
        }
        if (used_cuda) {
            if (stats) {
                if (saw_native_fast) { stats->n_native_fast++; } else { stats->n_f32_fallback++; }
                stats->n_cuda_quant++;
            }
            return true;
        }
    }

    if (stats) {
        stats->n_f32_fallback++;
        stats->n_cpu_fallback++;
    }

    // Fallback: multi-threaded CPU ggml_quantize_chunk
    ggml_quantize_init(target_type);
    const std::vector<float> fallback_ones = imat_ptr ? std::vector<float>{} : std::vector<float>((size_t) n_per_row, 1.0f);
    const int64_t slice_rows = std::max<int64_t>(1, (int64_t) ((512ull * 1024 * 1024) / std::max<size_t>(1, (size_t) n_per_row * 4)));
    const int64_t rows_per_job = std::max<int64_t>(1, std::min<int64_t>(128, rows_per_expert));
    std::vector<float> f32_buf;
    for (int64_t r0 = 0; r0 < n_rows; r0 += slice_rows) {
        const int64_t nr = std::min(slice_rows, n_rows - r0);
        if (!src.read_rows_f32(name, r0, nr, f32_buf, err)) {
            return false;
        }
        std::vector<std::pair<int64_t, int64_t>> jobs;
        for (int64_t r = r0; r < r0 + nr; r = jobs.back().second) {
            jobs.emplace_back(r, std::min({ r0 + nr, r + rows_per_job, (r / rows_per_expert + 1) * rows_per_expert }));
        }
        uint8_t * dst_slice = out_bytes.data() + (size_t) r0 * row_bytes;
        parallel_for_sl((int) jobs.size(), nt, [&](int j) {
            const int64_t j0 = jobs[(size_t) j].first;
            const int64_t j1 = jobs[(size_t) j].second;
            const float * im = imat_ptr ? imat_ptr + (j0 / rows_per_expert) * n_per_row : fallback_ones.data();
            ggml_quantize_chunk(target_type, f32_buf.data(), dst_slice, (j0 - r0) * n_per_row, j1 - j0, n_per_row, im);
        });
    }
    return true;
}

quant_advisor_stream_model::~quant_advisor_stream_model() {
    close();
}

void quant_advisor_stream_model::close() {
    if (pending_prefetch.valid()) {
        try {
            (void) pending_prefetch.get();
        } catch (...) {
        }
    }
    pending_layer = -1;
    pending_slot  = -1;

    if (model) {
        llama_model_free(model);
        model = nullptr;
    }
    for (int s = 0; s < 2; ++s) {
        if (ring_slot_bufs[s]) {
            ggml_backend_buffer_free(ring_slot_bufs[s]);
            ring_slot_bufs[s] = nullptr;
        }
        slot_loaded_layer[s] = -1;
    }
    for (ggml_backend_buffer_t b : owned_buffers) {
        if (b) {
            ggml_backend_buffer_free(b);
        }
    }
    owned_buffers.clear();
    standalone_buf_idx.clear();
    moe_layers.clear();
    layer_to_idx.clear();
    trigger_to_layer.clear();
    moe_visit_order.clear();
    ram_cache.clear();
    lru_order.clear();
    ram_cache_used_bytes = 0;

    if (!generated_skeleton_path.empty()) {
        std::error_code ec;
        std::filesystem::remove(generated_skeleton_path, ec);
        generated_skeleton_path.clear();
    }
}

bool quant_advisor_stream_model::replace_standalone_buffer(ggml_backend_buffer_t old_buf,
                                                           ggml_backend_buffer_t new_buf) {
    if (old_buf != nullptr && new_buf == nullptr) {
        const auto it = standalone_buf_idx.find(old_buf);
        if (it == standalone_buf_idx.end()) {
            return false;
        }
        const size_t idx = it->second;
        standalone_buf_idx.erase(it);
        if (idx < owned_buffers.size() && owned_buffers[idx] == old_buf) {
            owned_buffers[idx] = nullptr;
        }
        ggml_backend_buffer_free(old_buf);
        return true;
    }
    if (old_buf == nullptr && new_buf != nullptr) {
        const size_t idx = owned_buffers.size();
        owned_buffers.push_back(new_buf);
        standalone_buf_idx[new_buf] = idx;
        return true;
    }
    return false;
}

bool quant_advisor_stream_model::materialize_tensor_bytes(const std::string & name,
                                                          const int64_t ne[4],
                                                          ggml_type target_type,
                                                          std::vector<uint8_t> & out_bytes,
                                                          std::string & err,
                                                          const std::string & prefetch_next) const {
    return quant_advisor_materialize_tensor(*src_ref, imat_ref, name, ne, target_type, out_bytes, err, n_threads, prefetch_next);
}

bool quant_advisor_stream_model::load(const quant_advisor_stream_options & opts,
                                      const quant_advisor_source_index & src,
                                      std::string & err) {
    close();
    src_ref   = &src;
    imat_ref  = opts.imatrix;
    n_threads = opts.n_quant_threads > 0 ? opts.n_quant_threads : std::min(32, std::max(1, (int) std::thread::hardware_concurrency()));

    resolved_type = quant_advisor_resolve_baseline_type(opts.baseline_type, src);
    const std::string resolved_name = ggml_type_name(resolved_type);

    // 1. Obtain ~5 MB metadata-only skeleton GGUF (cached in /tmp across profile/verify runs!)
    std::string skel_path = opts.skeleton_gguf_path;
    if (skel_path.empty()) {
        if (std::filesystem::is_directory(opts.source_path)) {
            const std::string key = opts.source_path + "|" + opts.source_opts.lora_path + "|" +
                                    (opts.source_opts.no_merge_shared ? "1" : "0");
            skel_path = (std::filesystem::temp_directory_path() /
                ("qa_skeleton_cache_" + std::to_string((unsigned long long) std::hash<std::string>{}(key)) + "_" + resolved_name + ".gguf")).string();
            bool reuse_cached = std::filesystem::is_regular_file(skel_path);
            if (reuse_cached) {
                std::error_code tec;
                const auto cfg_p = std::filesystem::path(opts.source_path) / "config.json";
                if (std::filesystem::is_regular_file(cfg_p, tec)) {
                    const auto t_skel = std::filesystem::last_write_time(skel_path, tec);
                    const auto t_cfg  = std::filesystem::last_write_time(cfg_p, tec);
                    if (!tec && t_skel < t_cfg) {
                        reuse_cached = false;
                    }
                }
            }
            if (!reuse_cached) {
                if (!quant_advisor_generate_skeleton_gguf(opts.source_path, skel_path, resolved_name, resolved_name, opts.source_opts, err)) {
                    return false;
                }
            }
        } else {
            skel_path = opts.source_path;
        }
    } else if (!std::filesystem::is_regular_file(skel_path) && std::filesystem::is_directory(opts.source_path)) {
        if (!quant_advisor_generate_skeleton_gguf(opts.source_path, skel_path, resolved_name, resolved_name, opts.source_opts, err)) {
            return false;
        }
    }

    // 2. Load model header & tensor descriptors with no_alloc=true (0 weight bytes allocated!)
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers       = opts.n_gpu_layers;
    mparams.split_mode         = opts.split_mode;
    mparams.load_mode          = LLAMA_LOAD_MODE_NONE;
    mparams.no_alloc           = true;
    mparams.load_mtp           = opts.load_mtp;

    model = llama_model_load_from_file(skel_path.c_str(), mparams);
    if (!model) {
        err = "stream_loader: failed to load skeleton GGUF: " + skel_path;
        return false;
    }

    // 3. Collect all model tensors and classify fixed vs routed MoE layers
    struct t_info {
        ggml_tensor * t = nullptr;
        std::string   name;
        int32_t       layer = -1;
        bool          is_moe = false;
        size_t        nbytes = 0;
    };
    std::vector<t_info> all_tensors;
    llama_model_for_each_tensor(model, [](const ggml_tensor * ct, void * ud) -> bool {
        auto * vec = (std::vector<t_info> *) ud;
        ggml_tensor * t = const_cast<ggml_tensor *>(ct);
        t_info ti;
        ti.t      = t;
        ti.name   = strip_tensor_prefix_sl(t->name);
        ti.layer  = parse_blk_layer(ti.name);
        ti.is_moe = is_routed_moe_weight(ti.name) && ti.layer >= 0;
        ti.nbytes = ggml_nbytes(t);
        vec->push_back(std::move(ti));
        return true;
    }, &all_tensors);

    size_t total_bytes = 0;
    size_t fixed_bytes = 0;
    std::map<int32_t, std::vector<t_info>> moe_by_layer;
    for (const auto & ti : all_tensors) {
        total_bytes += ti.nbytes;
        if (ti.is_moe) {
            moe_by_layer[ti.layer].push_back(ti);
        } else {
            fixed_bytes += ti.nbytes;
        }
    }

    // 4. Query available GPU VRAM and host RAM
    const size_t gpu_reserve = (size_t) std::max(0.0, opts.vram_reserve_gib) * (1024ull * 1024 * 1024);
    const size_t ram_reserve = (size_t) std::max(0.0, opts.ram_reserve_gib) * (1024ull * 1024 * 1024);

    struct gpu_slot {
        ggml_backend_dev_t         dev  = nullptr;
        ggml_backend_buffer_type_t buft = nullptr;
        size_t                     avail = 0;
    };
    std::vector<gpu_slot> gpus;
    size_t total_avail_vram = 0;
    for (size_t di = 0; di < ggml_backend_dev_count(); ++di) {
        ggml_backend_dev_t d = ggml_backend_dev_get(di);
        if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(d, &free_b, &total_b);
        const size_t res = (gpus.empty() ? std::max<size_t>(gpu_reserve, 6ull * 1024 * 1024 * 1024) : gpu_reserve);
        const size_t av  = free_b > res ? (free_b - res) : 0;
        gpus.push_back({ d, ggml_backend_dev_buffer_type(d), av });
        total_avail_vram += av;
    }

    const size_t raw_ram   = llama_get_memory_available();
    const size_t avail_ram = raw_ram > ram_reserve ? (raw_ram - ram_reserve) : 0;

    if (total_bytes <= total_avail_vram) {
        tier = QUANT_ADVISOR_TIER_FULL_VRAM;
    } else if (total_bytes <= total_avail_vram + avail_ram || moe_by_layer.empty()) {
        tier = QUANT_ADVISOR_TIER_VRAM_RAM;
    } else {
        tier = QUANT_ADVISOR_TIER_RING_STREAM;
    }

    const char * tier_names[] = { "FULL_VRAM", "VRAM+RAM", "RING_STREAM" };
    LOG_INF("%s: zero-disk %s load -> tier=%s (model=%.2f GiB, fixed=%.2f GiB, avail_vram=%.2f GiB across %zu GPU(s), avail_ram=%.2f GiB)\n",
        __func__, resolved_name.c_str(), tier_names[(int) tier],
        (double) total_bytes / (1024.0 * 1024.0 * 1024.0),
        (double) fixed_bytes / (1024.0 * 1024.0 * 1024.0),
        (double) total_avail_vram / (1024.0 * 1024.0 * 1024.0),
        gpus.size(),
        (double) avail_ram / (1024.0 * 1024.0 * 1024.0));

    // Reserve extra compute-buffer headroom on GPU 0 (CUDA0 hosts packed prompt/long_ctx compute buffers)
    // whenever total VRAM has spare room above total_bytes.
    if (tier == QUANT_ADVISOR_TIER_FULL_VRAM && gpus.size() > 1 && total_avail_vram > total_bytes) {
        const size_t spare = total_avail_vram - total_bytes;
        const size_t extra_gpu0 = std::min<size_t>(spare / 2, 18ull * 1024 * 1024 * 1024);
        if (gpus[0].avail > extra_gpu0) {
            gpus[0].avail -= extra_gpu0;
        }
    }

    // Helper: pick GPU with the MOST remaining VRAM (balanced placement across GPUs so GPU 0 never
    // gets packed to 96% while the last GPU sits half-empty), overflowing to CPU RAM if full.
    auto pick_buft = [&](size_t need_bytes, bool prefer_gpu) -> ggml_backend_buffer_type_t {
        if (prefer_gpu) {
            int best = -1;
            for (int gi = 0; gi < (int) gpus.size(); ++gi) {
                if (gpus[(size_t) gi].avail >= need_bytes &&
                    (best < 0 || gpus[(size_t) gi].avail > gpus[(size_t) best].avail)) {
                    best = gi;
                }
            }
            if (best >= 0) {
                gpus[(size_t) best].avail -= need_bytes;
                return gpus[(size_t) best].buft;
            }
        }
        return ggml_backend_cpu_buffer_type();
    };

    // Reusable scratch buffers across persistent tensor loads (avoids per-tensor 3+ GiB mmap/munmap TLB shootdowns)
    std::vector<uint8_t> load_out_scratch;
    std::vector<uint8_t> load_nat_data_scratch;
    std::vector<uint8_t> load_nat_scales_scratch;
    quant_advisor_materialize_stats load_stats;
    double load_h2d_sec = 0.0;
    const auto t_load_start = std::chrono::steady_clock::now();

    // Helper: allocate standalone buffer for a single persistent tensor and populate it from source
    auto alloc_and_fill_tensor = [&](const t_info & ti, ggml_backend_buffer_type_t buft, const std::string & prefetch_next = "") -> bool {
        const size_t alloc_sz = std::max(ggml_backend_buft_get_alloc_size(buft, ti.t), ti.nbytes + 256);
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, alloc_sz);
        if (!buf) {
            // Fallback to CPU if GPU allocation failed unexpectedly
            buft = ggml_backend_cpu_buffer_type();
            buf  = ggml_backend_buft_alloc_buffer(buft, std::max(ggml_backend_buft_get_alloc_size(buft, ti.t), ti.nbytes + 256));
            if (!buf) {
                err = "stream_loader: failed allocating buffer for " + ti.name;
                return false;
            }
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        standalone_buf_idx[buf] = owned_buffers.size();
        owned_buffers.push_back(buf);

        ti.t->buffer = buf;
        ti.t->data   = ggml_backend_buffer_get_base(buf);
        ggml_backend_buffer_init_tensor(buf, ti.t);

        // Stream giant CPU-resident tables (e.g. DeepSeek-V4.1 195 GiB Q8_0 per_layer_token_embd)
        // directly into ti.t->data in <=512 MiB row slices so load_out_scratch never doubles RAM usage!
        const bool is_ple = (ti.name.find("per_layer_token_embd") != std::string::npos);
        if (is_ple && ggml_backend_buffer_is_host(buf) && ti.nbytes > (256ull * 1024 * 1024)) {
            const int64_t n_per_row = ti.t->ne[0];
            const int64_t n_rows    = ti.t->ne[1] * ti.t->ne[2] * ti.t->ne[3];
            const size_t  row_b     = ggml_row_size(ti.t->type, n_per_row);
            const int64_t slice_r   = std::max<int64_t>(1, (int64_t) ((512ull * 1024 * 1024) / std::max<size_t>(1, (size_t) n_per_row * 4)));
            uint8_t * base_dst      = static_cast<uint8_t *>(ti.t->data);
            const bool can_cuda     = qa_cuda_quant_available() && qa_cuda_quant_supports_type((int) ti.t->type);
            if (!can_cuda && ggml_is_quantized(ti.t->type)) {
                ggml_quantize_init(ti.t->type);
            }
            const std::vector<float> ones((size_t) n_per_row, 1.0f);
            std::vector<float> f32_tmp;
            const auto t_ple0 = std::chrono::steady_clock::now();
            for (int64_t r0 = 0; r0 < n_rows; r0 += slice_r) {
                const int64_t nr = std::min(slice_r, n_rows - r0);
                uint8_t * dst_p  = base_dst + (size_t) r0 * row_b;
                int src_fmt      = QA_CUDA_SRC_F32;
                const auto tr0   = std::chrono::steady_clock::now();
                if (!src_ref->read_rows_native(ti.name, r0, nr, src_fmt, load_nat_data_scratch, load_nat_scales_scratch, err)) {
                    return false;
                }
                load_stats.read_ipc_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
                const auto tq0 = std::chrono::steady_clock::now();
                bool done = false;
                if (is_unquantized_float(ti.t->type)) {
                    const size_t nb = (size_t) nr * row_b;
                    if (((ti.t->type == GGML_TYPE_BF16 && src_fmt == QA_CUDA_SRC_BF16) ||
                         (ti.t->type == GGML_TYPE_F16  && src_fmt == QA_CUDA_SRC_F16)  ||
                         (ti.t->type == GGML_TYPE_F32  && src_fmt == QA_CUDA_SRC_F32)) && load_nat_data_scratch.size() >= nb) {
                        std::memcpy(dst_p, load_nat_data_scratch.data(), nb);
                        done = true;
                    }
                } else if (can_cuda && src_fmt != QA_CUDA_SRC_MXFP4) {
                    const int rc = qa_cuda_quantize_rows(
                        (int) ti.t->type, src_fmt, load_nat_data_scratch.data(),
                        load_nat_scales_scratch.empty() ? nullptr : load_nat_scales_scratch.data(),
                        dst_p, nr, n_per_row, nr, nullptr, 0, 256);
                    if (rc == 0) {
                        done = true;
                    }
                }
                if (!done) {
                    if (!src_ref->read_rows_f32(ti.name, r0, nr, f32_tmp, err)) {
                        return false;
                    }
                    if (ti.t->type == GGML_TYPE_F32) {
                        std::memcpy(dst_p, f32_tmp.data(), (size_t) nr * row_b);
                    } else if (ti.t->type == GGML_TYPE_BF16) {
                        ggml_fp32_to_bf16_row(f32_tmp.data(), (ggml_bf16_t *) dst_p, nr * n_per_row);
                    } else if (ti.t->type == GGML_TYPE_F16) {
                        ggml_fp32_to_fp16_row(f32_tmp.data(), (ggml_fp16_t *) dst_p, nr * n_per_row);
                    } else {
                        const int64_t chunk = std::max<int64_t>(1, nr / n_threads);
                        const int n_jobs = (int) ((nr + chunk - 1) / chunk);
                        parallel_for_sl(n_jobs, n_threads, [&](int j) {
                            const int64_t s0 = (int64_t) j * chunk;
                            const int64_t sn = std::min(chunk, nr - s0);
                            if (sn > 0) {
                                ggml_quantize_chunk(ti.t->type, f32_tmp.data(), dst_p, s0 * n_per_row, sn, n_per_row, ones.data());
                            }
                        });
                    }
                }
                load_stats.quant_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tq0).count();
                if (((r0 / slice_r) % 32) == 0 || r0 + nr >= n_rows) {
                    const double el = std::max(1e-3, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ple0).count());
                    const double gb = (double) ((size_t) (r0 + nr) * row_b) / (1024.0 * 1024.0 * 1024.0);
                    LOG_INF("%s: streamed %s %.1f / %.1f GiB directly to CPU RAM (%.2f GiB/s)\n",
                        __func__, ti.name.c_str(), gb, (double) ti.nbytes / (1024.0 * 1024.0 * 1024.0), gb / el);
                }
            }
            load_stats.n_native_fast++;
            return true;
        }

        if (!quant_advisor_materialize_tensor(*src_ref, imat_ref, ti.name, ti.t->ne, ti.t->type,
                                              load_out_scratch, err, n_threads, prefetch_next,
                                              &load_nat_data_scratch, &load_nat_scales_scratch, &load_stats)) {
            return false;
        }
        const auto t_h0 = std::chrono::steady_clock::now();
        ggml_backend_tensor_set(ti.t, load_out_scratch.data(), 0, load_out_scratch.size());
        load_h2d_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_h0).count();
        return true;
    };

    // 5. In Tier C, pre-compute MoE layer table and reserve the 2 ring slots on GPUs FIRST
    // so small persistent backbone tensors never fragment VRAM and force ring slots onto CPU!
    if (tier == QUANT_ADVISOR_TIER_RING_STREAM) {
        size_t max_layer_bytes = 0;
        for (auto & [layer, tlist] : moe_by_layer) {
            std::sort(tlist.begin(), tlist.end(), [](const t_info & a, const t_info & b) {
                auto rank = [](const std::string & s) -> int {
                    if (s.find("gate_up") != std::string::npos) { return 0; }
                    if (s.find("gate")    != std::string::npos) { return 0; }
                    if (s.find("up")      != std::string::npos) { return 1; }
                    if (s.find("down")    != std::string::npos) { return 2; }
                    return 3;
                };
                return rank(a.name) < rank(b.name);
            });
            moe_layer_tensors ml;
            ml.layer = layer;
            size_t lbytes = 0;
            for (const auto & ti : tlist) {
                ml.tensors.push_back(ti.t);
                ml.names.push_back(ti.name);
                ml.byte_sizes.push_back(ti.nbytes);
                lbytes += GGML_PAD(ti.nbytes, 256);
            }
            ml.trigger_name = ml.names.back();
            max_layer_bytes = std::max(max_layer_bytes, lbytes);
            layer_to_idx[layer] = moe_layers.size();
            trigger_to_layer[ml.trigger_name] = layer;
            moe_layers.push_back(std::move(ml));
        }

        moe_visit_order.clear();
        layer_visit_counts.clear();
        has_looped_layers = false;
        if (!opts.layer_exec_order.empty()) {
            for (int32_t l : opts.layer_exec_order) {
                if (layer_to_idx.count(l)) {
                    moe_visit_order.push_back(l);
                }
            }
        }
        if (moe_visit_order.empty()) {
            for (const auto & ml : moe_layers) {
                moe_visit_order.push_back(ml.layer);
            }
        }
        for (int32_t l : moe_visit_order) {
            if (++layer_visit_counts[l] > 1) {
                has_looped_layers = true;
            }
        }

        // Assign alternating ring slots (0, 1, 0, 1, ...) along the primary visit order
        for (size_t vi = 0; vi < moe_visit_order.size(); ++vi) {
            auto & ml = moe_layers[layer_to_idx[moe_visit_order[vi]]];
            bool first_seen = true;
            for (size_t prev = 0; prev < vi; ++prev) {
                if (moe_visit_order[prev] == ml.layer) {
                    first_seen = false;
                    break;
                }
            }
            if (first_seen) {
                ml.ring_slot = (int) (vi & 1u);
            }
        }

        // Allocate the 2 ring slots FIRST on GPUs with the most free VRAM (falls back to CPU)
        const size_t slot_alloc = max_layer_bytes + 4096;
        for (int s = 0; s < 2; ++s) {
            ggml_backend_buffer_type_t sbuft = ggml_backend_cpu_buffer_type();
            int best_gpu = -1;
            for (int gi = 0; gi < (int) gpus.size(); ++gi) {
                if (gpus[gi].avail >= slot_alloc &&
                    (best_gpu < 0 || gpus[gi].avail > gpus[best_gpu].avail)) {
                    best_gpu = gi;
                }
            }
            if (best_gpu >= 0) {
                gpus[best_gpu].avail -= slot_alloc;
                sbuft = gpus[best_gpu].buft;
            }
            ring_slot_bufs[s] = ggml_backend_buft_alloc_buffer(sbuft, slot_alloc);
            if (!ring_slot_bufs[s]) {
                sbuft = ggml_backend_cpu_buffer_type();
                ring_slot_bufs[s] = ggml_backend_buft_alloc_buffer(sbuft, slot_alloc);
                if (!ring_slot_bufs[s]) {
                    err = "stream_loader: failed allocating ring slot buffer (" + std::to_string(slot_alloc) + " bytes)";
                    return false;
                }
            }
            ggml_backend_buffer_set_usage(ring_slot_bufs[s], GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            LOG_INF("%s: allocated ring slot %d on %s (%.2f GiB)\n",
                __func__, s, ggml_backend_buffer_name(ring_slot_bufs[s]),
                (double) slot_alloc / (1024.0 * 1024.0 * 1024.0));
        }

        // Alias every MoE layer's tensors into its assigned ring slot
        for (auto & ml : moe_layers) {
            ggml_backend_buffer_t sbuf = ring_slot_bufs[ml.ring_slot];
            uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(sbuf);
            size_t off = 0;
            for (size_t i = 0; i < ml.tensors.size(); ++i) {
                ggml_tensor * t = ml.tensors[i];
                t->buffer = sbuf;
                t->data   = base + off;
                ggml_backend_buffer_init_tensor(sbuf, t);
                off += GGML_PAD(ml.byte_sizes[i], 256);
            }
        }
    }

    // 6. Populate all persistent tensors (all tensors in Tier A/B; fixed non-MoE tensors in Tier C)
    std::vector<const t_info *> fixed_order;
    std::vector<const t_info *> moe_order;
    for (const auto & ti : all_tensors) {
        if (ti.is_moe) {
            moe_order.push_back(&ti);
        } else {
            fixed_order.push_back(&ti);
        }
    }
    const size_t n_to_fill = (tier == QUANT_ADVISOR_TIER_RING_STREAM) ? fixed_order.size() : all_tensors.size();
    size_t n_filled = 0;
    size_t bytes_filled = 0;

    // Fill non-MoE tensors first so they land in VRAM before MoE layers (with async prefetch)
    for (size_t i = 0; i < fixed_order.size(); ++i) {
        const auto & ti = *fixed_order[i];
        const std::string next_name = (i + 1 < fixed_order.size())
            ? fixed_order[i + 1]->name
            : ((tier != QUANT_ADVISOR_TIER_RING_STREAM && !moe_order.empty()) ? moe_order.front()->name : std::string{});
        const bool is_ple = (ti.name.find("per_layer_token_embd") != std::string::npos);
        ggml_backend_buffer_type_t buft = pick_buft(ti.nbytes + 256, /*prefer_gpu=*/!is_ple);
        if (!alloc_and_fill_tensor(ti, buft, next_name)) {
            return false;
        }
        ++n_filled;
        bytes_filled += ti.nbytes;
        if ((n_filled % 200) == 0 || i + 1 == fixed_order.size()) {
            const double fx_el = std::max(1e-3, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load_start).count());
            const double fx_gb = (double) bytes_filled / (1024.0 * 1024.0 * 1024.0);
            LOG_INF("%s: populated %zu/%zu tensors (%.2f / %.2f GiB, fixed backbone | %.2f GiB/s | read=%.1fs quant=%.1fs h2d=%.1fs | native=%zu f32=%zu)\n",
                __func__, n_filled, n_to_fill, fx_gb,
                (double) fixed_bytes / (1024.0 * 1024.0 * 1024.0),
                fx_gb / fx_el, load_stats.read_ipc_sec, load_stats.quant_sec, load_h2d_sec,
                load_stats.n_native_fast, load_stats.n_f32_fallback);
        }
    }

    if (tier != QUANT_ADVISOR_TIER_RING_STREAM) {
        const auto t_moe_start = std::chrono::steady_clock::now();
        size_t moe_bytes_filled = 0;
        const size_t moe_total_bytes = total_bytes > fixed_bytes ? (total_bytes - fixed_bytes) : 0;
        for (size_t i = 0; i < moe_order.size(); ++i) {
            const auto & ti = *moe_order[i];
            const std::string next_name = (i + 1 < moe_order.size()) ? moe_order[i + 1]->name : std::string{};
            ggml_backend_buffer_type_t buft = pick_buft(ti.nbytes + 256, /*prefer_gpu=*/true);
            if (!alloc_and_fill_tensor(ti, buft, next_name)) {
                return false;
            }
            ++n_filled;
            bytes_filled += ti.nbytes;
            moe_bytes_filled += ti.nbytes;
            if (((i + 1) % 15) == 0 || n_filled == n_to_fill) {
                const double moe_el = std::max(1e-3, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_moe_start).count());
                const double gib_s  = ((double) moe_bytes_filled / (1024.0 * 1024.0 * 1024.0)) / moe_el;
                const double rem_s  = moe_bytes_filled > 0 ? moe_el * (double) (moe_total_bytes - std::min(moe_bytes_filled, moe_total_bytes)) / (double) moe_bytes_filled : 0.0;
                LOG_INF("%s: populated %zu/%zu tensors (%.2f / %.2f GiB | %.2f GiB/s | ETA %.0fs | read=%.1fs quant=%.1fs h2d=%.1fs | native=%zu f32=%zu cuda=%zu cpu=%zu)\n",
                    __func__, n_filled, n_to_fill,
                    (double) bytes_filled / (1024.0 * 1024.0 * 1024.0),
                    (double) total_bytes / (1024.0 * 1024.0 * 1024.0),
                    gib_s, rem_s,
                    load_stats.read_ipc_sec, load_stats.quant_sec, load_h2d_sec,
                    load_stats.n_native_fast, load_stats.n_f32_fallback,
                    load_stats.n_cuda_quant, load_stats.n_cpu_fallback);
            }
        }
        const double total_el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load_start).count();
        LOG_INF("%s: full load complete in %.1fs (%.2f GiB/s overall | read=%.1fs quant=%.1fs h2d=%.1fs | native=%zu f32=%zu cuda=%zu cpu=%zu)\n",
            __func__, total_el,
            ((double) bytes_filled / (1024.0 * 1024.0 * 1024.0)) / std::max(1e-3, total_el),
            load_stats.read_ipc_sec, load_stats.quant_sec, load_h2d_sec,
            load_stats.n_native_fast, load_stats.n_f32_fallback,
            load_stats.n_cuda_quant, load_stats.n_cpu_fallback);
    } else {
        // Size host-RAM pin cache using remaining free host RAM (leaving extra 8 GiB breathing room)
        const size_t cur_free_ram = llama_get_memory_available();
        const size_t lru_reserve  = ram_reserve + (8ull * 1024 * 1024 * 1024);
        ram_cache_budget_bytes    = cur_free_ram > lru_reserve ? (cur_free_ram - lru_reserve) : 0;
        LOG_INF("%s: Tier C ring stream ready (%zu MoE layers, %zu visits/pass, host RAM pin cache=%.2f GiB%s)\n",
            __func__, moe_layers.size(), moe_visit_order.size(),
            (double) ram_cache_budget_bytes / (1024.0 * 1024.0 * 1024.0),
            has_looped_layers ? ", prioritizing looped layers" : "");
    }

    // 7. Flip no_alloc -> false so llama_init_from_model() builds a full executable context!
    llama_model_set_no_alloc(model, false);
    return true;
}

void quant_advisor_stream_model::upload_layer_blobs_to_slot(size_t m_idx,
                                                            int slot,
                                                            const std::vector<std::vector<uint8_t>> & blobs) {
    const auto & ml = moe_layers[m_idx];
    for (size_t i = 0; i < ml.tensors.size() && i < blobs.size(); ++i) {
        ggml_backend_tensor_set(ml.tensors[i], blobs[i].data(), 0, blobs[i].size());
    }
    slot_loaded_layer[slot] = ml.layer;
}

bool quant_advisor_stream_model::load_layer_into_slot_sync(int32_t layer, int slot, std::string & err) {
    const auto it_idx = layer_to_idx.find(layer);
    if (it_idx == layer_to_idx.end()) {
        err = "stream_loader: unknown MoE layer " + std::to_string(layer);
        return false;
    }
    if (slot_loaded_layer[slot] == layer) {
        return true;
    }
    const size_t m_idx = it_idx->second;

    // Check host-RAM LRU cache first
    {
        std::lock_guard<std::mutex> lk(cache_mu);
        auto cit = ram_cache.find(layer);
        if (cit != ram_cache.end()) {
            lru_order.splice(lru_order.begin(), lru_order, cit->second.lru_it);
            ++pass_lru_hits;
            upload_layer_blobs_to_slot(m_idx, slot, cit->second.blobs);
            return true;
        }
    }

    const auto & ml = moe_layers[m_idx];
    std::vector<std::vector<uint8_t>> blobs(ml.tensors.size());
    size_t lbytes = 0;
    for (size_t i = 0; i < ml.tensors.size(); ++i) {
        const std::string next_t = (i + 1 < ml.names.size()) ? ml.names[i + 1] : "";
        if (!materialize_tensor_bytes(ml.names[i], ml.tensors[i]->ne, ml.tensors[i]->type, blobs[i], err, next_t)) {
            return false;
        }
        lbytes += blobs[i].size();
    }
    upload_layer_blobs_to_slot(m_idx, slot, blobs);

    // Pin into host-RAM cache without cyclic LRU thrashing:
    // - On looped models (e.g. GLM-5.4), only pin looped layers (visit_count > 1) so the 2nd loop
    //   gets max hits instead of Belady's cyclic scan evicting every layer right before reuse!
    // - Once the pin budget is full, keep pinned layers resident (MRU/freeze-pin) across passes.
    const bool eligible_to_pin = !has_looped_layers ||
        (layer_visit_counts.count(layer) && layer_visit_counts[layer] > 1);
    if (eligible_to_pin && ram_cache_budget_bytes >= lbytes) {
        std::lock_guard<std::mutex> lk(cache_mu);
        if (!ram_cache.count(layer) && ram_cache_used_bytes + lbytes <= ram_cache_budget_bytes) {
            lru_order.push_front(layer);
            cached_layer_entry ce;
            ce.blobs       = std::move(blobs);
            ce.total_bytes = lbytes;
            ce.lru_it      = lru_order.begin();
            ram_cache_used_bytes += lbytes;
            ram_cache[layer] = std::move(ce);
        }
    }
    return true;
}

void quant_advisor_stream_model::start_prefetch_async(int32_t layer, int slot) {
    if (pending_prefetch.valid()) {
        return;
    }
    if (slot_loaded_layer[slot] == layer) {
        return;
    }
    pending_layer = layer;
    pending_slot  = slot;
    pending_prefetch = std::async(std::launch::async, [this, layer, slot]() -> prefetch_result {
        prefetch_result pr;
        pr.layer = layer;
        pr.slot  = slot;
        const auto it_idx = layer_to_idx.find(layer);
        if (it_idx == layer_to_idx.end()) {
            pr.error = "unknown layer";
            return pr;
        }
        {
            std::lock_guard<std::mutex> lk(cache_mu);
            auto cit = ram_cache.find(layer);
            if (cit != ram_cache.end()) {
                lru_order.splice(lru_order.begin(), lru_order, cit->second.lru_it);
                ++pass_lru_hits;
                pr.blobs = cit->second.blobs;
                pr.ok    = true;
                return pr;
            }
        }
        const auto & ml = moe_layers[it_idx->second];
        pr.blobs.resize(ml.tensors.size());
        for (size_t i = 0; i < ml.tensors.size(); ++i) {
            const std::string next_t = (i + 1 < ml.names.size()) ? ml.names[i + 1] : "";
            if (!materialize_tensor_bytes(ml.names[i], ml.tensors[i]->ne, ml.tensors[i]->type, pr.blobs[i], pr.error, next_t)) {
                return pr;
            }
        }
        pr.ok = true;
        return pr;
    });
}

bool quant_advisor_stream_model::finish_prefetch_into_slot(int32_t expected_layer, int expected_slot, std::string & err) {
    if (pending_prefetch.valid() && pending_layer == expected_layer && pending_slot == expected_slot) {
        prefetch_result pr = pending_prefetch.get();
        pending_layer = -1;
        pending_slot  = -1;
        if (!pr.ok) {
            err = pr.error;
            return false;
        }
        const size_t m_idx = layer_to_idx[expected_layer];
        upload_layer_blobs_to_slot(m_idx, expected_slot, pr.blobs);

        // Pin into host-RAM cache (same non-thrashing looped-priority policy as sync load)
        size_t lbytes = 0;
        for (const auto & b : pr.blobs) { lbytes += b.size(); }
        const bool eligible_to_pin = !has_looped_layers ||
            (layer_visit_counts.count(expected_layer) && layer_visit_counts[expected_layer] > 1);
        if (eligible_to_pin && ram_cache_budget_bytes >= lbytes) {
            std::lock_guard<std::mutex> lk(cache_mu);
            if (!ram_cache.count(expected_layer) && ram_cache_used_bytes + lbytes <= ram_cache_budget_bytes) {
                lru_order.push_front(expected_layer);
                cached_layer_entry ce;
                ce.blobs       = std::move(pr.blobs);
                ce.total_bytes = lbytes;
                ce.lru_it      = lru_order.begin();
                ram_cache_used_bytes += lbytes;
                ram_cache[expected_layer] = std::move(ce);
            }
        }
        return true;
    }
    return load_layer_into_slot_sync(expected_layer, expected_slot, err);
}

bool quant_advisor_stream_model::prepare_decode_pass(std::string & err) {
    stream_error.clear();
    if (tier != QUANT_ADVISOR_TIER_RING_STREAM || moe_visit_order.empty()) {
        return true;
    }
    if (pending_prefetch.valid()) {
        (void) pending_prefetch.get();
        pending_layer = -1;
        pending_slot  = -1;
    }
    visit_cursor  = 0;
    pass_start_us = ggml_time_us();
    pass_lru_hits = 0;
    const int32_t l0 = moe_visit_order[0];
    const int     s0 = moe_layers[layer_to_idx[l0]].ring_slot;
    if (!load_layer_into_slot_sync(l0, s0, err)) {
        return false;
    }
    if (moe_visit_order.size() > 1) {
        const int32_t l1 = moe_visit_order[1];
        const int     s1 = moe_layers[layer_to_idx[l1]].ring_slot;
        if (s1 != s0) {
            start_prefetch_async(l1, s1);
        }
    }
    return true;
}

void quant_advisor_stream_model::attach_eval_callback(llama_context_params & cparams) {
    if (tier == QUANT_ADVISOR_TIER_RING_STREAM || imatrix_collector != nullptr || ple_row_tracker != nullptr) {
        cparams.cb_eval           = &quant_advisor_stream_model::eval_callback;
        cparams.cb_eval_user_data = this;
    }
}

bool quant_advisor_stream_model::eval_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * self = (quant_advisor_stream_model *) user_data;
    return self ? self->on_eval_node(t, ask) : true;
}

bool quant_advisor_stream_model::on_eval_node(struct ggml_tensor * t, bool ask) {
    bool want_imat = false;
    if (imatrix_collector != nullptr) {
        want_imat = imatrix_collector->on_eval(t, ask);
        if (!ask && !want_imat) {
            return false;
        }
    }

    bool is_ple_rows = false;
    if (ple_row_tracker != nullptr && t != nullptr && t->op == GGML_OP_GET_ROWS &&
        t->src[0] != nullptr && t->src[1] != nullptr) {
        const std::string wname = strip_tensor_prefix_sl(t->src[0]->name);
        if (wname.find("per_layer_token_embd") != std::string::npos) {
            is_ple_rows = true;
            if (!ask && t->src[1]->type == GGML_TYPE_I32) {
                const int64_t n_idx = ggml_nelements(t->src[1]);
                const int64_t n_rows_max = t->src[0]->ne[1] * t->src[0]->ne[2] * t->src[0]->ne[3];
                if (n_idx > 0 && n_rows_max > 0) {
                    std::vector<int32_t> idx_buf((size_t) n_idx);
                    ggml_backend_tensor_get(t->src[1], idx_buf.data(), 0, idx_buf.size() * sizeof(int32_t));
                    for (int32_t r : idx_buf) {
                        if (r >= 0 && (int64_t) r < n_rows_max) {
                            ple_row_tracker->insert((int64_t) r);
                        }
                    }
                }
            }
        }
    }

    if (tier != QUANT_ADVISOR_TIER_RING_STREAM || moe_visit_order.empty()) {
        return ask ? (want_imat || is_ple_rows) : true;
    }

    // Detect completion of a streamed MoE layer's final op (ffn_down_exps.weight)
    bool is_layer_end = false;
    if (t != nullptr && t->op == GGML_OP_MUL_MAT_ID && t->src[0] != nullptr) {
        const std::string wname = strip_tensor_prefix_sl(t->src[0]->name);
        if (trigger_to_layer.count(wname)) {
            is_layer_end = true;
        }
    }

    if (ask) {
        return want_imat || is_layer_end || is_ple_rows;
    }

    if (is_layer_end) {
        // Advance ring stream: layer at visit_cursor has finished GPU execution (ggml synced before ask=false!)
        const size_t done_visits = visit_cursor + 1;
        const size_t total_visits = moe_visit_order.size();
        if (done_visits == 1 || done_visits % 10 == 0 || done_visits == total_visits) {
            const double elapsed_s = (double) (ggml_time_us() - pass_start_us) * 1e-6;
            const double avg_s = done_visits > 0 ? (elapsed_s / (double) done_visits) : 0.0;
            const double eta_s = avg_s * (double) (total_visits - done_visits);
            LOG_INF("%s: Tier C visit %zu/%zu (layer %d, elapsed=%.1fs, avg=%.1fs/visit, eta=%.1fs, LRU=%.1f/%.1f GiB, hits=%zu)\n",
                __func__, done_visits, total_visits, moe_visit_order[visit_cursor],
                elapsed_s, avg_s, eta_s,
                (double) ram_cache_used_bytes / (1024.0 * 1024.0 * 1024.0),
                (double) ram_cache_budget_bytes / (1024.0 * 1024.0 * 1024.0),
                pass_lru_hits);
        }
        const size_t next_idx = visit_cursor + 1;
        visit_cursor = next_idx;
        if (next_idx < moe_visit_order.size()) {
            const int32_t next_l = moe_visit_order[next_idx];
            const int     next_s = moe_layers[layer_to_idx[next_l]].ring_slot;
            if (!finish_prefetch_into_slot(next_l, next_s, stream_error)) {
                LOG_ERR("%s: failed loading streamed layer %d: %s\n", __func__, next_l, stream_error.c_str());
                return false;
            }
            if (next_idx + 1 < moe_visit_order.size()) {
                const int32_t lookahead_l = moe_visit_order[next_idx + 1];
                const int     lookahead_s = moe_layers[layer_to_idx[lookahead_l]].ring_slot;
                if (lookahead_s != next_s) {
                    start_prefetch_async(lookahead_l, lookahead_s);
                }
            }
        }
    }
    return true;
}
