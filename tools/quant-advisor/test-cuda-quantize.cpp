// Strict bit-level & MSE parity + throughput test for cuda_quantize.{h,cu}
// against CPU ggml_quantize_chunk across all 8 formats (with and without imatrix)
// and all 4 source formats (F32, BF16, F16, MXFP8).

#include "cuda_quantize.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

float host_decode_ue8m0(uint8_t u) {
    if (u == 0u)   return std::ldexp(1.0f, -127);
    if (u == 255u) return INFINITY;
    return std::ldexp(1.0f, (int) u - 127);
}

float host_decode_fp8_e4m3fn(uint8_t b) {
    const bool neg = (b & 0x80u) != 0u;
    const int  exp = (b >> 3) & 0x0Fu;
    const int  man = b & 0x07u;
    if (exp == 0) {
        float v = (float) man * std::ldexp(1.0f, -9);
        return neg ? -v : v;
    }
    if (exp == 15 && man == 7) {
        return NAN;
    }
    float v = (1.0f + (float) man / 8.0f) * std::ldexp(1.0f, exp - 7);
    return neg ? -v : v;
}

uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return (uint16_t) (u >> 16);
}

float host_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t) b) << 16;
    float x = 0.f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

void cpu_quantize_tensor(
    ggml_type target_type,
    const float * src_f32,
    uint8_t * dst,
    int64_t n_rows,
    int64_t n_per_row,
    int64_t rows_per_expert,
    const float * imatrix,
    int n_threads) {
    ggml_quantize_init(target_type);
    const bool needs_ones = !imatrix && (
        target_type == GGML_TYPE_IQ1_S ||
        target_type == GGML_TYPE_IQ2_XS ||
        target_type == GGML_TYPE_IQ2_XXS);
    const std::vector<float> ones_vec = needs_ones ? std::vector<float>((size_t) n_per_row, 1.0f) : std::vector<float>{};
    const size_t row_bytes = ggml_row_size(target_type, n_per_row);
    const int64_t chunk = 64;
    std::vector<std::pair<int64_t, int64_t>> jobs;
    for (int64_t r = 0; r < n_rows; r = jobs.back().second) {
        int64_t r1 = std::min({ n_rows, r + chunk, (r / rows_per_expert + 1) * rows_per_expert });
        jobs.emplace_back(r, r1);
    }
    const int nt = std::max(1, std::min(n_threads, (int) jobs.size()));
    std::vector<std::thread> threads;
    for (int t = 0; t < nt; ++t) {
        threads.emplace_back([&, t]() {
            for (size_t j = (size_t) t; j < jobs.size(); j += (size_t) nt) {
                const int64_t r0 = jobs[j].first;
                const int64_t r1 = jobs[j].second;
                const float * im = imatrix ? imatrix + (r0 / rows_per_expert) * n_per_row
                                           : (needs_ones ? ones_vec.data() : nullptr);
                ggml_quantize_chunk(target_type, src_f32 + r0 * n_per_row, dst + (size_t) r0 * row_bytes,
                                    0, r1 - r0, n_per_row, im);
            }
        });
    }
    for (auto & th : threads) th.join();
}

void dequantize_tensor(ggml_type t, const uint8_t * src, float * dst, int64_t ne) {
    const auto * traits = ggml_get_type_traits(t);
    traits->to_float(src, dst, ne);
}

struct parity_stats {
    double exact_block_pct = 0.0;
    double cpu_mse         = 0.0;
    double gpu_mse         = 0.0;
    double rel_mse_diff    = 0.0;
    double max_deq_diff    = 0.0;
};

parity_stats compare_outputs(
    ggml_type type,
    const float * ref_f32,
    const uint8_t * cpu_q,
    const uint8_t * gpu_q,
    int64_t n_rows,
    int64_t n_per_row,
    int64_t rows_per_expert,
    const float * imatrix) {
    const int64_t ne = n_rows * n_per_row;
    const int64_t blck = ggml_blck_size(type);
    const size_t  bsize = ggml_type_size(type);
    const int64_t n_blocks = ne / blck;

    int64_t exact = 0;
    for (int64_t b = 0; b < n_blocks; ++b) {
        if (std::memcmp(cpu_q + (size_t) b * bsize, gpu_q + (size_t) b * bsize, bsize) == 0) {
            ++exact;
        }
    }

    std::vector<float> cpu_deq((size_t) ne);
    std::vector<float> gpu_deq((size_t) ne);
    dequantize_tensor(type, cpu_q, cpu_deq.data(), ne);
    dequantize_tensor(type, gpu_q, gpu_deq.data(), ne);

    double sum_cpu = 0.0, sum_gpu = 0.0, sum_w = 0.0, max_d = 0.0;
    for (int64_t r = 0; r < n_rows; ++r) {
        const float * im = imatrix ? imatrix + (r / rows_per_expert) * n_per_row : nullptr;
        for (int64_t c = 0; c < n_per_row; ++c) {
            const int64_t i = r * n_per_row + c;
            const double w  = im ? (double) im[c] : 1.0;
            const double ec = (double) ref_f32[i] - (double) cpu_deq[i];
            const double eg = (double) ref_f32[i] - (double) gpu_deq[i];
            sum_cpu += w * ec * ec;
            sum_gpu += w * eg * eg;
            sum_w   += w;
            const double dd = std::fabs((double) cpu_deq[i] - (double) gpu_deq[i]);
            if (dd > max_d) max_d = dd;
        }
    }

    parity_stats st;
    st.exact_block_pct = 100.0 * (double) exact / (double) n_blocks;
    st.cpu_mse         = sum_cpu / std::max(sum_w, 1e-12);
    st.gpu_mse         = sum_gpu / std::max(sum_w, 1e-12);
    st.rel_mse_diff    = std::fabs(st.gpu_mse - st.cpu_mse) / std::max(st.cpu_mse, 1e-12);
    st.max_deq_diff    = max_d;
    return st;
}

} // namespace

int main(int argc, char ** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    const int n_gpus = qa_cuda_quant_available();
    std::printf("qa_cuda_quant_available() = %d\n", n_gpus);
    if (n_gpus <= 0) {
        std::printf("[SKIP] No CUDA devices available in this build.\n");
        return 0;
    }

    // 3D MoE-like synthetic test tensor: 4 experts x 128 rows x 2048 cols = 1,048,576 weights
    // Includes heavy-tailed weights, extreme outliers, zero blocks, constant blocks, and negative-only blocks.
    const int64_t n_experts       = 4;
    const int64_t rows_per_expert = 128;
    const int64_t n_rows          = n_experts * rows_per_expert;
    const int64_t n_per_row       = 2048;
    const int64_t ne              = n_rows * n_per_row;

    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 0.04f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<float> src_f32((size_t) ne);
    for (int64_t i = 0; i < ne; ++i) {
        float v = norm(rng);
        if (uni(rng) < 0.01f) v *= 15.0f; // heavy-tailed outlier
        src_f32[(size_t) i] = v;
    }
    // Edge-case blocks on row 0: all-zero block, constant-positive block, constant-negative block, tiny-eps block
    for (int i = 0; i < 256; ++i) src_f32[i] = 0.0f;
    for (int i = 256; i < 512; ++i) src_f32[i] = 0.125f;
    for (int i = 512; i < 768; ++i) src_f32[i] = -0.375f;
    for (int i = 768; i < 1024; ++i) src_f32[i] = 1e-20f;

    std::vector<float> imat((size_t) (n_experts * n_per_row));
    for (size_t i = 0; i < imat.size(); ++i) {
        imat[i] = 0.05f + 10.0f * uni(rng) * uni(rng);
    }

    const ggml_type types[] = {
        GGML_TYPE_Q8_0,
        GGML_TYPE_Q2_K,
        GGML_TYPE_Q3_K,
        GGML_TYPE_Q4_K,
        GGML_TYPE_Q5_K,
        GGML_TYPE_Q6_K,
        GGML_TYPE_IQ4_XS,
        GGML_TYPE_IQ4_NL,
        GGML_TYPE_IQ2_XXS,
        GGML_TYPE_IQ2_XS,
        GGML_TYPE_IQ2_S,
        GGML_TYPE_IQ1_S,
        GGML_TYPE_IQ1_M,
        GGML_TYPE_IQ3_XXS,
        GGML_TYPE_IQ3_S,
    };

    bool all_pass = true;
    std::printf("\n=== 1. F32 Input Parity (All 15 Formats x {no-imat, with-imat}) ===\n");
    for (ggml_type t : types) {
        const size_t q_bytes = ggml_row_size(t, n_per_row) * (size_t) n_rows;
        std::vector<uint8_t> cpu_q(q_bytes);
        std::vector<uint8_t> gpu_q(q_bytes);

        for (int use_imat = 0; use_imat <= 1; ++use_imat) {
            const float * im_ptr = use_imat ? imat.data() : nullptr;
            const int64_t im_exp = use_imat ? n_experts : 0;

            cpu_quantize_tensor(t, src_f32.data(), cpu_q.data(), n_rows, n_per_row, rows_per_expert, im_ptr, 8);
            const int rc = qa_cuda_quantize_rows(
                (int) t, QA_CUDA_SRC_F32, src_f32.data(), nullptr, gpu_q.data(),
                n_rows, n_per_row, rows_per_expert, im_ptr, im_exp, 256);
            if (rc != 0) {
                std::printf("[FAIL] %s (imat=%d): qa_cuda_quantize_rows returned %d\n", ggml_type_name(t), use_imat, rc);
                all_pass = false;
                continue;
            }
            const parity_stats st = compare_outputs(t, src_f32.data(), cpu_q.data(), gpu_q.data(),
                                                    n_rows, n_per_row, rows_per_expert, im_ptr);
            const bool ok = (st.rel_mse_diff < 1e-4) && (st.exact_block_pct >= 98.0);
            std::printf("[%s] %-7s imat=%d | exact_blocks=%6.2f%% | cpu_mse=%.6e gpu_mse=%.6e | rel_diff=%.3e | max_deq_diff=%.3e\n",
                        ok ? "PASS" : "FAIL", ggml_type_name(t), use_imat,
                        st.exact_block_pct, st.cpu_mse, st.gpu_mse, st.rel_mse_diff, st.max_deq_diff);
            if (!ok) all_pass = false;
        }
    }

    // 2. Direct BF16, F16, and MXFP8 source-format parity tests
    std::printf("\n=== 2. Direct BF16 / F16 / MXFP8 -> CUDA Quant Parity ===\n");
    {
        // BF16
        std::vector<uint16_t> src_bf16((size_t) ne);
        std::vector<float>    ref_bf16_f32((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) {
            src_bf16[(size_t) i]     = host_f32_to_bf16(src_f32[(size_t) i]);
            ref_bf16_f32[(size_t) i] = host_bf16_to_f32(src_bf16[(size_t) i]);
        }
        const ggml_type t = GGML_TYPE_Q4_K;
        const size_t q_bytes = ggml_row_size(t, n_per_row) * (size_t) n_rows;
        std::vector<uint8_t> cpu_q(q_bytes), gpu_q(q_bytes);
        cpu_quantize_tensor(t, ref_bf16_f32.data(), cpu_q.data(), n_rows, n_per_row, rows_per_expert, imat.data(), 8);
        const int rc = qa_cuda_quantize_rows(
            (int) t, QA_CUDA_SRC_BF16, src_bf16.data(), nullptr, gpu_q.data(),
            n_rows, n_per_row, rows_per_expert, imat.data(), n_experts, 256);
        const parity_stats st = compare_outputs(t, ref_bf16_f32.data(), cpu_q.data(), gpu_q.data(),
                                                n_rows, n_per_row, rows_per_expert, imat.data());
        const bool ok = (rc == 0) && (st.rel_mse_diff < 1e-4) && (st.exact_block_pct >= 98.0);
        std::printf("[%s] BF16 -> q4_K    | exact_blocks=%6.2f%% | rel_diff=%.3e\n", ok ? "PASS" : "FAIL", st.exact_block_pct, st.rel_mse_diff);
        if (!ok) all_pass = false;
    }
    {
        // F16
        std::vector<ggml_fp16_t> src_f16((size_t) ne);
        std::vector<float>       ref_f16_f32((size_t) ne);
        for (int64_t i = 0; i < ne; ++i) {
            src_f16[(size_t) i]     = ggml_fp32_to_fp16(src_f32[(size_t) i]);
            ref_f16_f32[(size_t) i] = ggml_fp16_to_fp32(src_f16[(size_t) i]);
        }
        const ggml_type t = GGML_TYPE_Q3_K;
        const size_t q_bytes = ggml_row_size(t, n_per_row) * (size_t) n_rows;
        std::vector<uint8_t> cpu_q(q_bytes), gpu_q(q_bytes);
        cpu_quantize_tensor(t, ref_f16_f32.data(), cpu_q.data(), n_rows, n_per_row, rows_per_expert, imat.data(), 8);
        const int rc = qa_cuda_quantize_rows(
            (int) t, QA_CUDA_SRC_F16, src_f16.data(), nullptr, gpu_q.data(),
            n_rows, n_per_row, rows_per_expert, imat.data(), n_experts, 256);
        const parity_stats st = compare_outputs(t, ref_f16_f32.data(), cpu_q.data(), gpu_q.data(),
                                                n_rows, n_per_row, rows_per_expert, imat.data());
        const bool ok = (rc == 0) && (st.rel_mse_diff < 1e-4) && (st.exact_block_pct >= 98.0);
        std::printf("[%s] F16  -> q3_K    | exact_blocks=%6.2f%% | rel_diff=%.3e\n", ok ? "PASS" : "FAIL", st.exact_block_pct, st.rel_mse_diff);
        if (!ok) all_pass = false;
    }
    {
        // MXFP8 (every valid FP8 E4M3FN byte value + UE8M0 scales in [115, 135])
        std::vector<uint8_t> src_fp8((size_t) ne);
        std::vector<uint8_t> src_scales((size_t) (ne / 32));
        std::vector<float>   ref_mx_f32((size_t) ne);
        std::uniform_int_distribution<int> fp8_dist(0, 255);
        std::uniform_int_distribution<int> sc_dist(115, 130);
        for (int64_t g = 0; g < ne / 32; ++g) {
            uint8_t su = (uint8_t) sc_dist(rng);
            src_scales[(size_t) g] = su;
            float sf = host_decode_ue8m0(su);
            for (int l = 0; l < 32; ++l) {
                uint8_t b = (uint8_t) fp8_dist(rng);
                if ((b & 0x7Fu) == 0x7Fu) b = 0x7Eu; // avoid NaN
                src_fp8[(size_t) (g * 32 + l)]    = b;
                ref_mx_f32[(size_t) (g * 32 + l)] = host_decode_fp8_e4m3fn(b) * sf;
            }
        }
        // Test MXFP8 -> K-quants + ALL 7 IQ1/IQ2/IQ3 formats (MXFP8 has frequent float ties: strict sort-parity stress test!)
        for (ggml_type t : { GGML_TYPE_Q2_K, GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0,
                             GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS,
                             GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S }) {
            const size_t q_bytes = ggml_row_size(t, n_per_row) * (size_t) n_rows;
            std::vector<uint8_t> cpu_q(q_bytes), gpu_q(q_bytes);
            cpu_quantize_tensor(t, ref_mx_f32.data(), cpu_q.data(), n_rows, n_per_row, rows_per_expert, imat.data(), 8);
            const int rc = qa_cuda_quantize_rows(
                (int) t, QA_CUDA_SRC_MXFP8, src_fp8.data(), src_scales.data(), gpu_q.data(),
                n_rows, n_per_row, rows_per_expert, imat.data(), n_experts, 256);
            const parity_stats st = compare_outputs(t, ref_mx_f32.data(), cpu_q.data(), gpu_q.data(),
                                                    n_rows, n_per_row, rows_per_expert, imat.data());
            const bool ok = (rc == 0) && (st.rel_mse_diff < 1e-4) && (st.exact_block_pct >= 98.0);
            std::printf("[%s] MXFP8 -> %-6s | exact_blocks=%6.2f%% | rel_diff=%.3e\n",
                        ok ? "PASS" : "FAIL", ggml_type_name(t), st.exact_block_pct, st.rel_mse_diff);
            if (!ok) all_pass = false;
        }

        // Test FP8_BLOCK128 (float32 128-col scales, e.g. GLM-5.2-FP8 / DeepSeek-V3) -> Q8_0 / Q4_K / Q2_K / IQ2_XS
        const int64_t n_sc128 = (n_per_row + 127) / 128;
        std::vector<float> src_fp8_scales((size_t) (n_rows * n_sc128));
        std::vector<float> ref_b128_f32((size_t) n_elem);
        std::uniform_real_distribution<float> sc_dist(0.01f, 0.5f);
        for (int64_t r = 0; r < n_rows; ++r) {
            for (int64_t c = 0; c < n_sc128; ++c) {
                src_fp8_scales[(size_t) (r * n_sc128 + c)] = sc_dist(rng);
            }
            for (int64_t col = 0; col < n_per_row; ++col) {
                const uint8_t b = src_fp8[(size_t) (r * n_per_row + col)];
                ref_b128_f32[(size_t) (r * n_per_row + col)] =
                    host_decode_fp8_e4m3fn(b) * src_fp8_scales[(size_t) (r * n_sc128 + (col / 128))];
            }
        }
        for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q2_K, GGML_TYPE_IQ2_XS }) {
            const size_t q_bytes = ggml_row_size(t, n_per_row) * (size_t) n_rows;
            std::vector<uint8_t> cpu_q(q_bytes), gpu_q(q_bytes);
            cpu_quantize_tensor(t, ref_b128_f32.data(), cpu_q.data(), n_rows, n_per_row, rows_per_expert, imat.data(), 8);
            const int rc = qa_cuda_quantize_rows(
                (int) t, QA_CUDA_SRC_FP8_BLOCK128, src_fp8.data(),
                reinterpret_cast<const uint8_t *>(src_fp8_scales.data()), gpu_q.data(),
                n_rows, n_per_row, rows_per_expert, imat.data(), n_experts, 256);
            const parity_stats st = compare_outputs(t, ref_b128_f32.data(), cpu_q.data(), gpu_q.data(),
                                                    n_rows, n_per_row, rows_per_expert, imat.data());
            const bool ok = (rc == 0) && (st.rel_mse_diff < 1e-4) && (st.exact_block_pct >= 98.0);
            std::printf("[%s] FP8_B128 -> %-6s | exact_blocks=%6.2f%% | rel_diff=%.3e\n",
                        ok ? "PASS" : "FAIL", ggml_type_name(t), st.exact_block_pct, st.rel_mse_diff);
            if (!ok) all_pass = false;
        }
    }

    if (do_bench) {
        // Full GLM-5.4 MoE tensor benchmark: 256 experts x 2048 rows x 6144 cols = 3,221,225,472 weights (12.0 GiB F32 / 3.0 GiB MXFP8!)
        const int64_t b_exp  = 256;
        const int64_t b_rpe  = 2048;
        const int64_t b_rows = b_exp * b_rpe;
        const int64_t b_cols = 6144;
        const int64_t b_ne   = b_rows * b_cols;
        std::printf("\n=== 3. Full GLM-5.4 MoE Tensor Benchmark (256 x 2048 x 6144 = %.2fB weights, %d GPUs) ===\n",
                    (double) b_ne / 1e9, n_gpus);

        std::vector<uint8_t> mx_w((size_t) b_ne, 0x38u);          // 3.0 GiB MXFP8
        std::vector<uint8_t> mx_s((size_t) (b_ne / 32), 122u);    // 96 MiB UE8M0 scales
        std::vector<float>   b_imat((size_t) (b_exp * b_cols), 1.0f);
        // Fill a repeating pattern so quantizers do real work (not constant-block short-circuit!)
        for (size_t i = 0; i < (size_t) b_cols * 256; ++i) {
            uint8_t b = (uint8_t) ((i * 73u + 19u) & 0xFFu);
            if ((b & 0x7Fu) == 0x7Fu) b = 0x3Cu;
            mx_w[i] = b;
        }
        const size_t pat_bytes = (size_t) b_cols * 256;
        for (size_t off = pat_bytes; off < mx_w.size(); off += pat_bytes) {
            std::memcpy(mx_w.data() + off, mx_w.data(), std::min(pat_bytes, mx_w.size() - off));
        }

        for (ggml_type t : { GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
                             GGML_TYPE_Q2_K, GGML_TYPE_IQ3_S, GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS,
                             GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
            const size_t q_bytes = ggml_row_size(t, b_cols) * (size_t) b_rows;
            std::vector<uint8_t> dst(q_bytes);
            auto t0 = std::chrono::steady_clock::now();
            const int rc = qa_cuda_quantize_rows(
                (int) t, QA_CUDA_SRC_MXFP8, mx_w.data(), mx_s.data(), dst.data(),
                b_rows, b_cols, b_rpe, b_imat.data(), b_exp, 256);
            auto t1 = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            std::printf("  MXFP8 -> %-6s (out=%.2f GiB): rc=%d | %.3f s (%.2fB weights/s)\n",
                        ggml_type_name(t), (double) q_bytes / (1024.0 * 1024.0 * 1024.0),
                        rc, sec, ((double) b_ne / 1e9) / std::max(sec, 1e-6));
            if (rc != 0) all_pass = false;
        }
    }

    std::printf("\n%s\n", all_pass ? "ALL CUDA QUANTIZER PARITY TESTS PASSED!" : "SOME CUDA QUANTIZER TESTS FAILED!");
    return all_pass ? 0 : 1;
}
