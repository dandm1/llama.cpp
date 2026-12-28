// Native CUDA quantization accelerator for llama-quant-advisor (Phase 2 & 2b).
//
// Compiled with --fmad=false so floating-point accumulation order matches CPU
// ggml-quants.c (compiled without -mfma / -ffast-math) for near bit-exact parity.

#include "cuda_quantize.h"

#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"
#include "ggml.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr float QA_GROUP_MAX_EPS = 1e-15f;

__device__ __constant__ int8_t qa_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// ---------------------------------------------------------------------------
// Exact IEEE FP16 / rounding / source-format decode helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ ggml_half qa_f32_to_f16(float x) {
    return __float2half_rn(x);
}

__device__ __forceinline__ float qa_f16_to_f32(ggml_half h) {
    return __half2float(h);
}

__device__ __forceinline__ int qa_nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i = __float_as_int(val);
    return (i & 0x007fffff) - 0x00400000;
}

__device__ __forceinline__ float qa_decode_ue8m0(uint8_t u) {
    if (u == 0u)   return __uint_as_float(0x00400000u); // 2^-127 (subnormal)
    if (u == 255u) return __uint_as_float(0x7f800000u); // +inf
    return __uint_as_float(((uint32_t) u) << 23);       // exact 2^(u - 127)
}

__device__ __forceinline__ float qa_decode_fp8_e4m3fn(uint8_t b) {
    const uint32_t sign = ((uint32_t) (b & 0x80u)) << 24;
    const uint32_t exp  = (b >> 3) & 0x0Fu;
    const uint32_t man  = b & 0x07u;
    if (exp == 0u) {
        const float mag = (float) man * 0.001953125f; // exact 2^-9
        return sign ? -mag : mag;
    }
    if (exp == 15u && man == 7u) {
        return __uint_as_float(sign | 0x7fc00000u); // NaN
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
}

template <int SrcFmt, int N>
__device__ __forceinline__ void qa_load_block_f32(
    const void    * __restrict__ src_data,
    const uint8_t * __restrict__ src_scales,
    int64_t                      row_local,
    int64_t                      col0,
    int64_t                      n_per_row,
    float         * __restrict__ out) {
    const int64_t base = row_local * n_per_row + col0;
    if constexpr (SrcFmt == QA_CUDA_SRC_F32) {
        const float * p = static_cast<const float *>(src_data) + base;
        for (int i = 0; i < N; ++i) {
            out[i] = p[i];
        }
    } else if constexpr (SrcFmt == QA_CUDA_SRC_BF16) {
        const uint16_t * p = static_cast<const uint16_t *>(src_data) + base;
        for (int i = 0; i < N; ++i) {
            out[i] = __uint_as_float(((uint32_t) p[i]) << 16);
        }
    } else if constexpr (SrcFmt == QA_CUDA_SRC_F16) {
        const uint16_t * p = static_cast<const uint16_t *>(src_data) + base;
        for (int i = 0; i < N; ++i) {
            out[i] = __half2float(__ushort_as_half(p[i]));
        }
    } else if constexpr (SrcFmt == QA_CUDA_SRC_MXFP8) {
        const uint8_t * p = static_cast<const uint8_t *>(src_data) + base;
        const uint8_t * s = src_scales + row_local * (n_per_row >> 5) + (col0 >> 5);
        for (int g = 0; g < N / 32; ++g) {
            const float sc = qa_decode_ue8m0(s[g]);
            const uint8_t * pg = p + g * 32;
            float * og = out + g * 32;
            for (int l = 0; l < 32; ++l) {
                og[l] = qa_decode_fp8_e4m3fn(pg[l]) * sc;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Exact device ports of ggml-quants.c helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ int qa_best_index_iq4nl(const float * __restrict__ mid, float x) {
    int l = 15;
    for (int k = 0; k < 15; ++k) {
        l -= (x < mid[k]);
    }
    return l;
}

__device__ __forceinline__ void qa_get_scale_min_k4(int j, const uint8_t * __restrict__ q, uint8_t * __restrict__ d, uint8_t * __restrict__ m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

__device__ float qa_make_qkx2_quants(
    int n, int nmax,
    const float * __restrict__ x,
    const float * __restrict__ weights,
    uint8_t * __restrict__ L,
    float * __restrict__ the_min,
    uint8_t * __restrict__ Laux,
    float rmin, float rdelta, int nstep, bool use_mad) {
    float min_v = x[0];
    float max_v = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min_v) min_v = x[i];
        if (x[i] > max_v) max_v = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min_v > 0.f) min_v = 0.f;
    if (max_v == min_v) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -min_v;
        return 0.f;
    }
    float iscale = nmax / (max_v - min_v);
    float scale  = 1.f / iscale;
    float best_error = 0.f;
    for (int i = 0; i < n; ++i) {
        int l = qa_nearest_int(iscale * (x[i] - min_v));
        L[i] = (uint8_t) max(0, min(nmax, l));
        float diff = scale * L[i] + min_v - x[i];
        diff = use_mad ? fabsf(diff) : diff * diff;
        float w = weights[i];
        best_error += w * diff;
    }
    if (nstep < 1) {
        *the_min = -min_v;
        return scale;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + nmax) / (max_v - min_v);
        float sum_l = 0.f, sum_l2 = 0.f, sum_xl = 0.f;
        for (int i = 0; i < n; ++i) {
            int l = qa_nearest_int(iscale * (x[i] - min_v));
            l = max(0, min(nmax, l));
            Laux[i] = (uint8_t) l;
            float w = weights[i];
            sum_l  += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.f) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min   = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0.f) {
                this_min   = 0.f;
                this_scale = sum_xl / sum_l2;
            }
            float cur_error = 0.f;
            for (int i = 0; i < n; ++i) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                diff = use_mad ? fabsf(diff) : diff * diff;
                float w = weights[i];
                cur_error += w * diff;
            }
            if (cur_error < best_error) {
                for (int i = 0; i < n; ++i) L[i] = Laux[i];
                best_error = cur_error;
                scale = this_scale;
                min_v = this_min;
            }
        }
    }
    *the_min = -min_v;
    return scale;
}

__device__ float qa_make_qkx3_quants(
    int n, int nmax,
    const float * __restrict__ x,
    const float * __restrict__ weights,
    uint8_t * __restrict__ L,
    float * __restrict__ the_min,
    uint8_t * __restrict__ Laux,
    float rmin, float rdelta, int nstep, bool use_mad) {
    float min_v = x[0];
    float max_v = x[0];
    float sum_w = weights ? weights[0] : x[0] * x[0];
    float sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min_v) min_v = x[i];
        if (x[i] > max_v) max_v = x[i];
        float w = weights ? weights[i] : x[i] * x[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min_v > 0.f) min_v = 0.f;
    if (max_v <= min_v) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -min_v;
        return 0.f;
    }
    float iscale = nmax / (max_v - min_v);
    float scale  = 1.f / iscale;
    float best_mad = 0.f;
    for (int i = 0; i < n; ++i) {
        int l = qa_nearest_int(iscale * (x[i] - min_v));
        L[i] = (uint8_t) max(0, min(nmax, l));
        float diff = scale * L[i] + min_v - x[i];
        diff = use_mad ? fabsf(diff) : diff * diff;
        float w = weights ? weights[i] : x[i] * x[i];
        best_mad += w * diff;
    }
    if (nstep < 1) {
        *the_min = -min_v;
        return scale;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + nmax) / (max_v - min_v);
        float sum_l = 0.f, sum_l2 = 0.f, sum_xl = 0.f;
        for (int i = 0; i < n; ++i) {
            const float v = iscale * (x[i] - min_v);
            const int l = v > 0.f ? qa_nearest_int(fminf(v, (float) nmax)) : 0;
            Laux[i] = (uint8_t) l;
            float w = weights ? weights[i] : x[i] * x[i];
            sum_l  += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.f) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min   = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0.f) {
                this_min   = 0.f;
                this_scale = sum_xl / sum_l2;
            }
            float mad = 0.f;
            for (int i = 0; i < n; ++i) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                diff = use_mad ? fabsf(diff) : diff * diff;
                float w = weights ? weights[i] : x[i] * x[i];
                mad += w * diff;
            }
            if (mad < best_mad) {
                for (int i = 0; i < n; ++i) L[i] = Laux[i];
                best_mad = mad;
                scale = this_scale;
                min_v = this_min;
            }
        }
    }
    *the_min = -min_v;
    return scale;
}

__device__ float qa_make_qp_quants(
    int n, int nmax,
    const float * __restrict__ x,
    uint8_t * __restrict__ L,
    const float * __restrict__ quant_weights) {
    float max_v = 0.f;
    for (int i = 0; i < n; ++i) {
        if (x[i] > max_v) max_v = x[i];
    }
    if (max_v < QA_GROUP_MAX_EPS) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.f;
    }
    float iscale = nmax / max_v;
    for (int i = 0; i < n; ++i) {
        L[i] = (uint8_t) qa_nearest_int(iscale * x[i]);
    }
    float scale = 1.f / iscale;
    float best_mse = 0.f;
    for (int i = 0; i < n; ++i) {
        float diff = x[i] - scale * L[i];
        float w = quant_weights[i];
        best_mse += w * diff * diff;
    }
    for (int is = -4; is <= 4; ++is) {
        if (is == 0) continue;
        float iscale_is = (0.1f * is + nmax) / max_v;
        float scale_is  = 1.f / iscale_is;
        float mse = 0.f;
        for (int i = 0; i < n; ++i) {
            int l = qa_nearest_int(iscale_is * x[i]);
            l = min(nmax, l);
            float diff = x[i] - scale_is * l;
            float w = quant_weights[i];
            mse += w * diff * diff;
        }
        if (mse < best_mse) {
            best_mse = mse;
            iscale   = iscale_is;
        }
    }
    float sumlx = 0.f;
    float suml2 = 0.f;
    for (int i = 0; i < n; ++i) {
        int l = qa_nearest_int(iscale * x[i]);
        l = min(nmax, l);
        L[i] = (uint8_t) l;
        float w = quant_weights[i];
        sumlx += w * x[i] * l;
        suml2 += w * l * l;
    }
    for (int itry = 0; itry < 5; ++itry) {
        int n_changed = 0;
        for (int i = 0; i < n; ++i) {
            float w = quant_weights[i];
            float slx = sumlx - w * x[i] * L[i];
            float sl2 = suml2 - w * L[i] * L[i];
            if (slx > 0.f && sl2 > 0.f) {
                int new_l = qa_nearest_int(x[i] * sl2 / slx);
                new_l = min(nmax, new_l);
                if (new_l != L[i]) {
                    slx += w * x[i] * new_l;
                    sl2 += w * new_l * new_l;
                    if (slx * slx * suml2 > sumlx * sumlx * sl2) {
                        L[i] = (uint8_t) new_l;
                        sumlx = slx;
                        suml2 = sl2;
                        ++n_changed;
                    }
                }
            }
        }
        if (!n_changed) break;
    }
    return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
}

__device__ float qa_make_qx_quants(
    int n, int nmax,
    const float * __restrict__ x,
    int8_t * __restrict__ L,
    int rmse_type,
    const float * __restrict__ qw) {
    float max_v = 0.f;
    float amax  = 0.f;
    for (int i = 0; i < n; ++i) {
        float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; max_v = x[i]; }
    }
    if (amax < QA_GROUP_MAX_EPS) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.f;
    }
    float iscale = -nmax / max_v;
    if (rmse_type == 0) {
        for (int i = 0; i < n; ++i) {
            int l = qa_nearest_int(iscale * x[i]);
            L[i] = (int8_t) (nmax + max(-nmax, min(nmax - 1, l)));
        }
        return 1.f / iscale;
    }
    bool return_early = false;
    if (rmse_type < 0) {
        rmse_type = -rmse_type;
        return_early = true;
    }
    float sumlx = 0.f;
    float suml2 = 0.f;
    for (int i = 0; i < n; ++i) {
        int l = qa_nearest_int(iscale * x[i]);
        l = max(-nmax, min(nmax - 1, l));
        L[i] = (int8_t) (l + nmax);
        float w = qw ? qw[i] : (rmse_type == 1 ? x[i] * x[i] : (rmse_type == 2 ? 1.f : (rmse_type == 3 ? fabsf(x[i]) : sqrtf(fabsf(x[i])))));
        sumlx += w * x[i] * l;
        suml2 += w * l * l;
    }
    float scale = suml2 ? sumlx / suml2 : 0.0f;
    if (return_early) return suml2 > 0.f ? 0.5f * (scale + 1.f / iscale) : 1.f / iscale;
    float best = scale * sumlx;
    for (int is = -9; is <= 9; ++is) {
        if (is == 0) continue;
        iscale = -(nmax + 0.1f * is) / max_v;
        sumlx = 0.f;
        suml2 = 0.f;
        for (int i = 0; i < n; ++i) {
            int l = qa_nearest_int(iscale * x[i]);
            l = max(-nmax, min(nmax - 1, l));
            float w = qw ? qw[i] : (rmse_type == 1 ? x[i] * x[i] : (rmse_type == 2 ? 1.f : (rmse_type == 3 ? fabsf(x[i]) : sqrtf(fabsf(x[i])))));
            sumlx += w * x[i] * l;
            suml2 += w * l * l;
        }
        if (suml2 > 0.f && sumlx * sumlx > best * suml2) {
            for (int i = 0; i < n; ++i) {
                int l = qa_nearest_int(iscale * x[i]);
                L[i] = (int8_t) (nmax + max(-nmax, min(nmax - 1, l)));
            }
            scale = sumlx / suml2;
            best  = scale * sumlx;
        }
    }
    return scale;
}

__device__ float qa_make_q3_quants(
    int n, int nmax,
    const float * __restrict__ x,
    int8_t * __restrict__ L,
    bool do_rmse) {
    float max_v = 0.f;
    float amax  = 0.f;
    for (int i = 0; i < n; ++i) {
        float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; max_v = x[i]; }
    }
    if (amax < QA_GROUP_MAX_EPS) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.f;
    }
    float iscale = -nmax / max_v;
    if (do_rmse) {
        float sumlx = 0.f;
        float suml2 = 0.f;
        for (int i = 0; i < n; ++i) {
            int l = qa_nearest_int(iscale * x[i]);
            l = max(-nmax, min(nmax - 1, l));
            L[i] = (int8_t) l;
            float w = x[i] * x[i];
            sumlx += w * x[i] * l;
            suml2 += w * l * l;
        }
        for (int itry = 0; itry < 5; ++itry) {
            int n_changed = 0;
            for (int i = 0; i < n; ++i) {
                float w = x[i] * x[i];
                float slx = sumlx - w * x[i] * L[i];
                if (slx > 0.f) {
                    float sl2 = suml2 - w * L[i] * L[i];
                    int new_l = qa_nearest_int(x[i] * sl2 / slx);
                    new_l = max(-nmax, min(nmax - 1, new_l));
                    if (new_l != L[i]) {
                        slx += w * x[i] * new_l;
                        sl2 += w * new_l * new_l;
                        if (sl2 > 0.f && slx * slx * suml2 > sumlx * sumlx * sl2) {
                            L[i] = (int8_t) new_l;
                            sumlx = slx;
                            suml2 = sl2;
                            ++n_changed;
                        }
                    }
                }
            }
            if (!n_changed) break;
        }
        for (int i = 0; i < n; ++i) L[i] += (int8_t) nmax;
        return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
    }
    for (int i = 0; i < n; ++i) {
        int l = qa_nearest_int(iscale * x[i]);
        l = max(-nmax, min(nmax - 1, l));
        L[i] = (int8_t) (l + nmax);
    }
    return 1.f / iscale;
}

// ---------------------------------------------------------------------------
// Per-format 1-thread-per-superblock CUDA kernels
// ---------------------------------------------------------------------------

template <int SrcFmt>
__global__ void qa_kernel_q8_0(
    const void    * __restrict__ src_data,
    const uint8_t * __restrict__ src_scales,
    block_q8_0    * __restrict__ dst,
    int64_t                      n_rows,
    int64_t                      n_per_row) {
    const int64_t nb_row = n_per_row / QK8_0;
    const int64_t idx    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total  = n_rows * nb_row;
    if (idx >= total) return;

    const int64_t row = idx / nb_row;
    const int64_t ib  = idx - row * nb_row;

    float x[QK8_0];
    qa_load_block_f32<SrcFmt, QK8_0>(src_data, src_scales, row, ib * QK8_0, n_per_row, x);

    float amax = 0.0f;
    for (int j = 0; j < QK8_0; ++j) {
        float ax = fabsf(x[j]);
        if (ax > amax) amax = ax;
    }
    const float d  = amax / 127.0f;
    const float id = d ? 1.0f / d : 0.0f;

    block_q8_0 y;
    y.d = qa_f32_to_f16(d);
    for (int j = 0; j < QK8_0; ++j) {
        y.qs[j] = (int8_t) roundf(x[j] * id);
    }
    dst[idx] = y;
}

template <int SrcFmt>
__global__ void qa_kernel_q2_K(
    const void    * __restrict__ src_data,
    const uint8_t * __restrict__ src_scales,
    block_q2_K    * __restrict__ dst,
    const float   * __restrict__ imatrix,
    int64_t                      n_rows,
    int64_t                      n_per_row,
    int64_t                      global_row0,
    int64_t                      rows_per_expert,
    int64_t                      imatrix_n_experts) {
    const int64_t nb_row = n_per_row / QK_K;
    const int64_t idx    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total  = n_rows * nb_row;
    if (idx >= total) return;

    const int64_t row  = idx / nb_row;
    const int64_t ib   = idx - row * nb_row;
    const int64_t col0 = ib * QK_K;

    float x[QK_K];
    qa_load_block_f32<SrcFmt, QK_K>(src_data, src_scales, row, col0, n_per_row, x);

    const float * qw_sb = nullptr;
    if (imatrix) {
        const int64_t exp_idx = min((global_row0 + row) / rows_per_expert, imatrix_n_experts - 1);
        qw_sb = imatrix + exp_idx * n_per_row + col0;
    }

    uint8_t L[QK_K];
    uint8_t Laux[16];
    float   mins[QK_K / 16];
    float   scales[QK_K / 16];
    float   weight[16];
    block_q2_K y;

    if (qw_sb) {
        float   sw[QK_K / 16];
        uint8_t Ls[QK_K / 16], Lm[QK_K / 16];
        float sumx2 = 0.f;
        for (int j = 0; j < QK_K; ++j) sumx2 += x[j] * x[j];
        float sigma2 = sumx2 / QK_K;

        for (int j = 0; j < QK_K / 16; ++j) {
            const float * qw = qw_sb + 16 * j;
            for (int l = 0; l < 16; ++l) weight[l] = qw[l] * sqrtf(sigma2 + x[16 * j + l] * x[16 * j + l]);
            float sumw = 0.f;
            for (int l = 0; l < 16; ++l) sumw += weight[l];
            sw[j] = sumw;
            scales[j] = qa_make_qkx3_quants(16, 3, x + 16 * j, weight, L + 16 * j, &mins[j], Laux, -0.9f, 0.05f, 36, false);
        }

        float dm = qa_make_qp_quants(QK_K / 16, 15, scales, Ls, sw);
        float mm = qa_make_qp_quants(QK_K / 16, 15, mins,   Lm, sw);

        y.data.d    = qa_f32_to_f16(dm);
        y.data.dmin = qa_f32_to_f16(mm);
        dm          = qa_f16_to_f32(y.data.d);
        mm          = qa_f16_to_f32(y.data.dmin);

        for (int j = 0; j < QK_K / 16; ++j) {
            y.scales[j] = Ls[j] | (Lm[j] << 4);
        }
        for (int j = 0; j < QK_K / 16; ++j) {
            const float d = dm * (y.scales[j] & 0xF);
            if (!d) continue;
            const float m = mm * (y.scales[j] >> 4);
            for (int ii = 0; ii < 16; ++ii) {
                int l = qa_nearest_int((x[16 * j + ii] + m) / d);
                L[16 * j + ii] = (uint8_t) max(0, min(3, l));
            }
        }
    } else {
        const float q4scale = 15.f;
        float max_scale = 0.f;
        float max_min   = 0.f;
        for (int j = 0; j < QK_K / 16; ++j) {
            for (int l = 0; l < 16; ++l) weight[l] = fabsf(x[16 * j + l]);
            scales[j] = qa_make_qkx2_quants(16, 3, x + 16 * j, weight, L + 16 * j, &mins[j], Laux, -0.5f, 0.1f, 15, true);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j]   > max_min)   max_min   = mins[j];
        }
        if (max_scale > 0.f) {
            float iscale = q4scale / max_scale;
            for (int j = 0; j < QK_K / 16; ++j) {
                y.scales[j] = (uint8_t) qa_nearest_int(iscale * scales[j]);
            }
            y.data.d = qa_f32_to_f16(max_scale / q4scale);
        } else {
            for (int j = 0; j < QK_K / 16; ++j) y.scales[j] = 0;
            y.data.d = qa_f32_to_f16(0.f);
        }
        if (max_min > 0.f) {
            float iscale = q4scale / max_min;
            for (int j = 0; j < QK_K / 16; ++j) {
                y.scales[j] |= (uint8_t) (qa_nearest_int(iscale * mins[j]) << 4);
            }
            y.data.dmin = qa_f32_to_f16(max_min / q4scale);
        } else {
            y.data.dmin = qa_f32_to_f16(0.f);
        }
        const float df  = qa_f16_to_f32(y.data.d);
        const float dmf = qa_f16_to_f32(y.data.dmin);
        for (int j = 0; j < QK_K / 16; ++j) {
            const float d = df * (y.scales[j] & 0xF);
            if (!d) continue;
            const float dm = dmf * (y.scales[j] >> 4);
            for (int ii = 0; ii < 16; ++ii) {
                int l = qa_nearest_int((x[16 * j + ii] + dm) / d);
                L[16 * j + ii] = (uint8_t) max(0, min(3, l));
            }
        }
    }

    for (int j = 0; j < QK_K; j += 128) {
        for (int l = 0; l < 32; ++l) {
            y.qs[j / 4 + l] = L[j + l] | (L[j + l + 32] << 2) | (L[j + l + 64] << 4) | (L[j + l + 96] << 6);
        }
    }
    memcpy(&dst[idx], &y, sizeof(block_q2_K));
}

template <int SrcFmt>
__global__ void qa_kernel_q3_K(
    const void    * __restrict__ src_data,
    const uint8_t * __restrict__ src_scales,
    block_q3_K    * __restrict__ dst,
    const float   * __restrict__ imatrix,
    int64_t                      n_rows,
    int64_t                      n_per_row,
    int64_t                      global_row0,
    int64_t                      rows_per_expert,
    int64_t                      imatrix_n_experts) {
    const int64_t nb_row = n_per_row / QK_K;
    const int64_t idx    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total  = n_rows * nb_row;
    if (idx >= total) return;

    const int64_t row  = idx / nb_row;
    const int64_t ib   = idx - row * nb_row;
    const int64_t col0 = ib * QK_K;

    float x[QK_K];
    qa_load_block_f32<SrcFmt, QK_K>(src_data, src_scales, row, col0, n_per_row, x);

    const float * qw_sb = nullptr;
    if (imatrix) {
        const int64_t exp_idx = min((global_row0 + row) / rows_per_expert, imatrix_n_experts - 1);
        qw_sb = imatrix + exp_idx * n_per_row + col0;
    }

    int8_t L[QK_K];
    float  scales[QK_K / 16];
    block_q3_K y;
    for (int j = 0; j < 12; ++j) y.scales[j] = 0;

    if (qw_sb) {
        float  weight[16];
        float  sw[QK_K / 16];
        int8_t Ls[QK_K / 16];

        float sumx2 = 0.f;
        for (int j = 0; j < QK_K; ++j) sumx2 += x[j] * x[j];
        float sigma2 = 2.f * sumx2 / QK_K;

        for (int j = 0; j < QK_K / 16; ++j) {
            const float * qw = qw_sb + 16 * j;
            for (int l = 0; l < 16; ++l) weight[l] = qw[l] * sqrtf(sigma2 + x[16 * j + l] * x[16 * j + l]);
            float sumw = 0.f;
            for (int l = 0; l < 16; ++l) sumw += weight[l];
            sw[j] = sumw;
            scales[j] = qa_make_qx_quants(16, 4, x + 16 * j, L + 16 * j, 1, weight);
        }

        float d_block = qa_make_qx_quants(QK_K / 16, 32, scales, Ls, 1, sw);
        for (int j = 0; j < QK_K / 16; ++j) {
            int l = Ls[j];
            if (j < 8) {
                y.scales[j] = (uint8_t) (l & 0xF);
            } else {
                y.scales[j - 8] |= (uint8_t) ((l & 0xF) << 4);
            }
            l >>= 4;
            y.scales[j % 4 + 8] |= (uint8_t) (l << (2 * (j / 4)));
        }
        y.d = qa_f32_to_f16(d_block);
    } else {
        float max_scale = 0.f;
        float amax      = 0.f;
        for (int j = 0; j < QK_K / 16; ++j) {
            scales[j] = qa_make_q3_quants(16, 4, x + 16 * j, L + 16 * j, true);
            float asc = fabsf(scales[j]);
            if (asc > amax) { amax = asc; max_scale = scales[j]; }
        }
        if (max_scale) {
            float iscale = -32.f / max_scale;
            for (int j = 0; j < QK_K / 16; ++j) {
                int8_t l = (int8_t) (max(-32, min(31, qa_nearest_int(iscale * scales[j]))) + 32);
                if (j < 8) {
                    y.scales[j] = (uint8_t) (l & 0xF);
                } else {
                    y.scales[j - 8] |= (uint8_t) ((l & 0xF) << 4);
                }
                l >>= 4;
                y.scales[j % 4 + 8] |= (uint8_t) (l << (2 * (j / 4)));
            }
            y.d = qa_f32_to_f16(1.f / iscale);
        } else {
            y.d = qa_f32_to_f16(0.f);
        }
    }

    const float df = qa_f16_to_f32(y.d);
    for (int j = 0; j < QK_K / 16; ++j) {
        int8_t sc = j < 8 ? (y.scales[j] & 0xF) : (y.scales[j - 8] >> 4);
        sc = (int8_t) ((sc | (((y.scales[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) - 32);
        float d = df * sc;
        if (!d) continue;
        for (int ii = 0; ii < 16; ++ii) {
            int l = qa_nearest_int(x[16 * j + ii] / d);
            L[16 * j + ii] = (int8_t) (max(-4, min(3, l)) + 4);
        }
    }

    for (int j = 0; j < QK_K / 8; ++j) y.hmask[j] = 0;
    int m = 0;
    uint8_t hm = 1;
    for (int j = 0; j < QK_K; ++j) {
        if (L[j] > 3) {
            y.hmask[m] |= hm;
            L[j] -= 4;
        }
        if (++m == QK_K / 8) {
            m = 0;
            hm <<= 1;
        }
    }
    for (int j = 0; j < QK_K; j += 128) {
        for (int l = 0; l < 32; ++l) {
            y.qs[j / 4 + l] = (uint8_t) (L[j + l] | (L[j + l + 32] << 2) | (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
        }
    }
    dst[idx] = y;
}

template <int SrcFmt>
__global__ void qa_kernel_q4_K(
    const void    * __restrict__ src_data,
    const uint8_t * __restrict__ src_scales,
    block_q4_K    * __restrict__ dst,
    const float   * __restrict__ imatrix,
    int64_t                      n_rows,
    int64_t                      n_per_row,
    int64_t                      global_row0,
    int64_t                      rows_per_expert,
    int64_t                      imatrix_n_experts) {
    const int64_t nb_row = n_per_row / QK_K;
    const int64_t idx    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total  = n_rows * nb_row;
    if (idx >= total) return;

    const int64_t row  = idx / nb_row;
    const int64_t ib   = idx - row * nb_row;
    const int64_t col0 = ib * QK_K;

    float x[QK_K];
    qa_load_block_f32<SrcFmt, QK_K>(src_data, src_scales, row, col0, n_per_row, x);

    const float * qw_sb = nullptr;
    if (imatrix) {
        const int64_t exp_idx = min((global_row0 + row) / rows_per_expert, imatrix_n_experts - 1);
        qw_sb = imatrix + exp_idx * n_per_row + col0;
    }

    uint8_t L[QK_K];
    uint8_t Laux[32];
    float   weights[32];
    float   mins[QK_K / 32];
    float   scales[QK_K / 32];
    block_q4_K y;

    if (qw_sb) {
        uint8_t Ls[QK_K / 32];
        uint8_t Lm[QK_K / 32];
        float   sw[QK_K / 32];

        float sum_x2 = 0.f;
        for (int l = 0; l < QK_K; ++l) sum_x2 += x[l] * x[l];
        float sigma2 = 2.f * sum_x2 / QK_K;

        for (int j = 0; j < QK_K / 32; ++j) {
            const float * qw = qw_sb + 32 * j;
            for (int l = 0; l < 32; ++l) weights[l] = qw[l] * sqrtf(sigma2 + x[32 * j + l] * x[32 * j + l]);
            float sumw = 0.f;
            for (int l = 0; l < 32; ++l) sumw += weights[l];
            sw[j] = sumw;
            scales[j] = qa_make_qkx3_quants(32, 15, x + 32 * j, weights, L + 32 * j, &mins[j], Laux, -0.9f, 0.05f, 36, false);
        }

        float d_block = qa_make_qp_quants(QK_K / 32, 63, scales, Ls, sw);
        float m_block = qa_make_qp_quants(QK_K / 32, 63, mins,   Lm, sw);
        for (int j = 0; j < QK_K / 32; ++j) {
            uint8_t ls = Ls[j];
            uint8_t lm = Lm[j];
            if (j < 4) {
                y.scales[j]     = ls;
                y.scales[j + 4] = lm;
            } else {
                y.scales[j + 4]  = (ls & 0xF) | ((lm & 0xF) << 4);
                y.scales[j - 4] |= ((ls >> 4) << 6);
                y.scales[j - 0] |= ((lm >> 4) << 6);
            }
        }
        y.data.d    = qa_f32_to_f16(d_block);
        y.data.dmin = qa_f32_to_f16(m_block);
    } else {
        float max_scale = 0.f;
        float max_min   = 0.f;
        for (int j = 0; j < QK_K / 32; ++j) {
            float sum_x2 = 0.f;
            for (int l = 0; l < 32; ++l) sum_x2 += x[32 * j + l] * x[32 * j + l];
            float av_x = sqrtf(sum_x2 / 32.f);
            for (int l = 0; l < 32; ++l) weights[l] = av_x + fabsf(x[32 * j + l]);
            scales[j] = qa_make_qkx2_quants(32, 15, x + 32 * j, weights, L + 32 * j, &mins[j], Laux, -1.f, 0.1f, 20, false);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j]   > max_min)   max_min   = mins[j];
        }
        float inv_scale = max_scale > 0.f ? 63.f / max_scale : 0.f;
        float inv_min   = max_min   > 0.f ? 63.f / max_min   : 0.f;
        for (int j = 0; j < QK_K / 32; ++j) {
            uint8_t ls = (uint8_t) min(63, qa_nearest_int(inv_scale * scales[j]));
            uint8_t lm = (uint8_t) min(63, qa_nearest_int(inv_min   * mins[j]));
            if (j < 4) {
                y.scales[j]     = ls;
                y.scales[j + 4] = lm;
            } else {
                y.scales[j + 4]  = (ls & 0xF) | ((lm & 0xF) << 4);
                y.scales[j - 4] |= ((ls >> 4) << 6);
                y.scales[j - 0] |= ((lm >> 4) << 6);
            }
        }
        y.data.d    = qa_f32_to_f16(max_scale / 63.f);
        y.data.dmin = qa_f32_to_f16(max_min   / 63.f);
    }

    const float df  = qa_f16_to_f32(y.data.d);
    const float dmf = qa_f16_to_f32(y.data.dmin);
    uint8_t sc, m;
    for (int j = 0; j < QK_K / 32; ++j) {
        qa_get_scale_min_k4(j, y.scales, &sc, &m);
        const float d = df * sc;
        if (!d) continue;
        const float dm = dmf * m;
        for (int ii = 0; ii < 32; ++ii) {
            int l = qa_nearest_int((x[32 * j + ii] + dm) / d);
            L[32 * j + ii] = (uint8_t) max(0, min(15, l));
        }
    }
    uint8_t * q = y.qs;
    for (int j = 0; j < QK_K; j += 64) {
        for (int l = 0; l < 32; ++l) q[l] = L[j + l] | (L[j + l + 32] << 4);
        q += 32;
    }
    memcpy(&dst[idx], &y, sizeof(block_q4_K));
}

template <int SrcFmt>
__global__ void qa_kernel_q5_K(
    const void    * __restrict__ src_data,
    const uint8_t * __restrict__ src_scales,
    block_q5_K    * __restrict__ dst,
    const float   * __restrict__ imatrix,
    int64_t                      n_rows,
    int64_t                      n_per_row,
    int64_t                      global_row0,
    int64_t                      rows_per_expert,
    int64_t                      imatrix_n_experts) {
    const int64_t nb_row = n_per_row / QK_K;
    const int64_t idx    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total  = n_rows * nb_row;
    if (idx >= total) return;

    const int64_t row  = idx / nb_row;
    const int64_t ib   = idx - row * nb_row;
    const int64_t col0 = ib * QK_K;

    float x[QK_K];
    qa_load_block_f32<SrcFmt, QK_K>(src_data, src_scales, row, col0, n_per_row, x);

    const float * qw_sb = nullptr;
    if (imatrix) {
        const int64_t exp_idx = min((global_row0 + row) / rows_per_expert, imatrix_n_experts - 1);
        qw_sb = imatrix + exp_idx * n_per_row + col0;
    }

    uint8_t L[QK_K];
    uint8_t Laux[32];
    float   weights[32];
    float   mins[QK_K / 32];
    float   scales[QK_K / 32];
    block_q5_K y;

    if (qw_sb) {
        uint8_t Ls[QK_K / 32];
        uint8_t Lm[QK_K / 32];
        float   sw[QK_K / 32];

        float sum_x2 = 0.f;
        for (int l = 0; l < QK_K; ++l) sum_x2 += x[l] * x[l];
        float sigma2 = 2.f * sum_x2 / QK_K;

        for (int j = 0; j < QK_K / 32; ++j) {
            const float * qw = qw_sb + 32 * j;
            for (int l = 0; l < 32; ++l) weights[l] = qw[l] * sqrtf(sigma2 + x[32 * j + l] * x[32 * j + l]);
            float sumw = 0.f;
            for (int l = 0; l < 32; ++l) sumw += weights[l];
            sw[j] = sumw;
            scales[j] = qa_make_qkx3_quants(32, 31, x + 32 * j, weights, L + 32 * j, &mins[j], Laux, -0.9f, 0.05f, 36, false);
        }

        float d_block = qa_make_qp_quants(QK_K / 32, 63, scales, Ls, sw);
        float m_block = qa_make_qp_quants(QK_K / 32, 63, mins,   Lm, sw);
        for (int j = 0; j < QK_K / 32; ++j) {
            uint8_t ls = min((uint8_t) 63, Ls[j]);
            uint8_t lm = min((uint8_t) 63, Lm[j]);
            if (j < 4) {
                y.scales[j]     = ls;
                y.scales[j + 4] = lm;
            } else {
                y.scales[j + 4]  = (ls & 0xF) | ((lm & 0xF) << 4);
                y.scales[j - 4] |= ((ls >> 4) << 6);
                y.scales[j - 0] |= ((lm >> 4) << 6);
            }
        }
        y.data.d    = qa_f32_to_f16(d_block);
        y.data.dmin = qa_f32_to_f16(m_block);
    } else {
        float max_scale = 0.f;
        float max_min   = 0.f;
        for (int j = 0; j < QK_K / 32; ++j) {
            float sum_x2 = 0.f;
            for (int l = 0; l < 32; ++l) sum_x2 += x[32 * j + l] * x[32 * j + l];
            float av_x = sqrtf(sum_x2 / 32.f);
            for (int l = 0; l < 32; ++l) weights[l] = av_x + fabsf(x[32 * j + l]);
            scales[j] = qa_make_qkx2_quants(32, 31, x + 32 * j, weights, L + 32 * j, &mins[j], Laux, -0.5f, 0.1f, 15, false);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j]   > max_min)   max_min   = mins[j];
        }
        float inv_scale = max_scale > 0.f ? 63.f / max_scale : 0.f;
        float inv_min   = max_min   > 0.f ? 63.f / max_min   : 0.f;
        for (int j = 0; j < QK_K / 32; ++j) {
            uint8_t ls = (uint8_t) min(63, qa_nearest_int(inv_scale * scales[j]));
            uint8_t lm = (uint8_t) min(63, qa_nearest_int(inv_min   * mins[j]));
            if (j < 4) {
                y.scales[j]     = ls;
                y.scales[j + 4] = lm;
            } else {
                y.scales[j + 4]  = (ls & 0xF) | ((lm & 0xF) << 4);
                y.scales[j - 4] |= ((ls >> 4) << 6);
                y.scales[j - 0] |= ((lm >> 4) << 6);
            }
        }
        y.data.d    = qa_f32_to_f16(max_scale / 63.f);
        y.data.dmin = qa_f32_to_f16(max_min   / 63.f);
    }

    const float df  = qa_f16_to_f32(y.data.d);
    const float dmf = qa_f16_to_f32(y.data.dmin);
    uint8_t sc, m;
    for (int j = 0; j < QK_K / 32; ++j) {
        qa_get_scale_min_k4(j, y.scales, &sc, &m);
        const float d = df * sc;
        if (!d) continue;
        const float dm = dmf * m;
        for (int ii = 0; ii < 32; ++ii) {
            int l = qa_nearest_int((x[32 * j + ii] + dm) / d);
            L[32 * j + ii] = (uint8_t) max(0, min(31, l));
        }
    }

    for (int j = 0; j < QK_K / 8; ++j) y.qh[j] = 0;
    uint8_t * ql = y.qs;
    uint8_t m1 = 1, m2 = 2;
    for (int n = 0; n < QK_K; n += 64) {
        for (int j = 0; j < 32; ++j) {
            int l1 = L[n + j];
            if (l1 > 15) { l1 -= 16; y.qh[j] |= m1; }
            int l2 = L[n + j + 32];
            if (l2 > 15) { l2 -= 16; y.qh[j] |= m2; }
            ql[j] = (uint8_t) (l1 | (l2 << 4));
        }
        m1 <<= 2;
        m2 <<= 2;
        ql += 32;
    }
    memcpy(&dst[idx], &y, sizeof(block_q5_K));
}

template <int SrcFmt>
__global__ void qa_kernel_q6_K(
    const void    * __restrict__ src_data,
    const uint8_t * __restrict__ src_scales,
    block_q6_K    * __restrict__ dst,
    const float   * __restrict__ imatrix,
    int64_t                      n_rows,
    int64_t                      n_per_row,
    int64_t                      global_row0,
    int64_t                      rows_per_expert,
    int64_t                      imatrix_n_experts) {
    const int64_t nb_row = n_per_row / QK_K;
    const int64_t idx    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total  = n_rows * nb_row;
    if (idx >= total) return;

    const int64_t row  = idx / nb_row;
    const int64_t ib0  = idx - row * nb_row;
    const int64_t col0 = ib0 * QK_K;

    float x[QK_K];
    qa_load_block_f32<SrcFmt, QK_K>(src_data, src_scales, row, col0, n_per_row, x);

    const float * qw_sb = nullptr;
    if (imatrix) {
        const int64_t exp_idx = min((global_row0 + row) / rows_per_expert, imatrix_n_experts - 1);
        qw_sb = imatrix + exp_idx * n_per_row + col0;
    }

    int8_t L[QK_K];
    float  scales[QK_K / 16];
    float  max_scale     = 0.f;
    float  max_abs_scale = 0.f;

    for (int ib = 0; ib < QK_K / 16; ++ib) {
        const float * qw = qw_sb ? (qw_sb + 16 * ib) : nullptr;
        const float scale = qa_make_qx_quants(16, 32, x + 16 * ib, L + 16 * ib, 1, qw);
        scales[ib] = scale;
        const float abs_scale = fabsf(scale);
        if (abs_scale > max_abs_scale) {
            max_abs_scale = abs_scale;
            max_scale     = scale;
        }
    }

    block_q6_K y;
    if (max_abs_scale < QA_GROUP_MAX_EPS) {
        memset(&y, 0, sizeof(block_q6_K));
        y.d = qa_f32_to_f16(0.f);
        dst[idx] = y;
        return;
    }

    float iscale = -128.f / max_scale;
    y.d = qa_f32_to_f16(1.f / iscale);
    for (int ib = 0; ib < QK_K / 16; ++ib) {
        y.scales[ib] = (int8_t) min(127, qa_nearest_int(iscale * scales[ib]));
    }

    const float df = qa_f16_to_f32(y.d);
    for (int j = 0; j < QK_K / 16; ++j) {
        float d = df * y.scales[j];
        if (!d) continue;
        for (int ii = 0; ii < 16; ++ii) {
            int l = qa_nearest_int(x[16 * j + ii] / d);
            L[16 * j + ii] = (int8_t) (max(-32, min(31, l)) + 32);
        }
    }

    uint8_t * ql = y.ql;
    uint8_t * qh = y.qh;
    for (int j = 0; j < QK_K; j += 128) {
        for (int l = 0; l < 32; ++l) {
            const uint8_t q1 = L[j + l +  0] & 0xF;
            const uint8_t q2 = L[j + l + 32] & 0xF;
            const uint8_t q3 = L[j + l + 64] & 0xF;
            const uint8_t q4 = L[j + l + 96] & 0xF;
            ql[l +  0] = q1 | (q3 << 4);
            ql[l + 32] = q2 | (q4 << 4);
            qh[l] = (uint8_t) ((L[j + l] >> 4) | ((L[j + l + 32] >> 4) << 2) | ((L[j + l + 64] >> 4) << 4) | ((L[j + l + 96] >> 4) << 6));
        }
        ql += 64;
        qh += 32;
    }
    dst[idx] = y;
}

template <int SuperBlockSize, int BlockSize>
__device__ __forceinline__ void qa_quantize_iq4_nl_core(
    const float * __restrict__ x,
    ggml_half   * __restrict__ dh,
    uint8_t     * __restrict__ q4,
    uint16_t    * __restrict__ scales_h,
    uint8_t     * __restrict__ scales_l,
    const float * __restrict__ qw_sb) {
    constexpr int ntry = 7;
    constexpr int nt   = 2 * ntry + 2; // 16
    constexpr int nb   = SuperBlockSize / BlockSize;

    float sigma2 = 0.f;
    for (int j = 0; j < SuperBlockSize; ++j) sigma2 += x[j] * x[j];
    sigma2 *= 2.f / SuperBlockSize;

    for (int j = 0; j < SuperBlockSize / 2; ++j) q4[j] = 0;
    dh[0] = qa_f32_to_f16(0.f);

    float mid[15];
    float fval[16];
    for (int k = 0; k < 15; ++k) mid[k]  = 0.5f * (qa_kvalues_iq4nl[k] + qa_kvalues_iq4nl[k + 1]);
    for (int k = 0; k < 16; ++k) fval[k] = (float) qa_kvalues_iq4nl[k];

    uint8_t L[SuperBlockSize];
    float   scales[nb];
    float   weight[BlockSize];

    float max_scale  = 0.f;
    float amax_scale = 0.f;

    for (int ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * BlockSize;
        uint8_t     * Lb = L + ib * BlockSize;
        if (qw_sb) {
            const float * qw = qw_sb + ib * BlockSize;
            for (int j = 0; j < BlockSize; ++j) weight[j] = qw[j] * sqrtf(sigma2 + xb[j] * xb[j]);
        } else {
            for (int j = 0; j < BlockSize; ++j) weight[j] = xb[j] * xb[j];
        }
        float amax = 0.f, max_v = 0.f;
        for (int j = 0; j < BlockSize; ++j) {
            float ax = fabsf(xb[j]);
            if (ax > amax) { amax = ax; max_v = xb[j]; }
        }
        if (amax < QA_GROUP_MAX_EPS) {
            scales[ib] = 0.f;
            for (int j = 0; j < BlockSize; ++j) Lb[j] = 0;
            continue;
        }
        float d = -max_v / qa_kvalues_iq4nl[0];
        float idt[nt], sqx[nt], sq2[nt];
        idt[0] = 1.f / d;
        for (int t = 1; t < nt; ++t) idt[t] = (t - 1 - ntry + qa_kvalues_iq4nl[0]) / max_v;
        for (int t = 0; t < nt; ++t) { sqx[t] = 0.f; sq2[t] = 0.f; }
        for (int j = 0; j < BlockSize; ++j) {
            Lb[j] = (uint8_t) qa_best_index_iq4nl(mid, idt[0] * xb[j]);
        }
        for (int j = 0; j < BlockSize; ++j) {
            float w = weight[j];
            for (int t = 0; t < nt; ++t) {
                float q = fval[qa_best_index_iq4nl(mid, idt[t] * xb[j])];
                sqx[t] += w * q * xb[j];
                sq2[t] += w * q * q;
            }
        }
        d = sq2[0] > 0.f ? sqx[0] / sq2[0] : 0.f;
        float best = d * sqx[0];
        for (int t = 1; t < nt; ++t) {
            if (sq2[t] > 0.f && sqx[t] * sqx[t] > best * sq2[t]) {
                d    = sqx[t] / sq2[t];
                best = d * sqx[t];
            }
        }
        scales[ib] = d;
        float abs_d = fabsf(d);
        if (abs_d > amax_scale) {
            amax_scale = abs_d;
            max_scale  = d;
        }
    }

    if constexpr (nb > 1) {
        scales_h[0] = 0;
        float d  = -max_scale / 32.f;
        dh[0]    = qa_f32_to_f16(d);
        float id = d ? 1.f / d : 0.f;
        for (int ib = 0; ib < nb; ++ib) {
            int l = qa_nearest_int(id * scales[ib]);
            l = max(-32, min(31, l));
            float dl  = d * l;
            float idl = dl ? 1.f / dl : 0.f;
            uint8_t     * Lb = L + ib * BlockSize;
            const float * xb = x + ib * BlockSize;
            for (int j = 0; j < BlockSize; ++j) {
                Lb[j] = (uint8_t) qa_best_index_iq4nl(mid, idl * xb[j]);
            }
            l += 32;
            uint8_t l_l = (uint8_t) (l & 0xf);
            uint8_t l_h = (uint8_t) (l >> 4);
            if ((ib & 1) == 0) scales_l[ib >> 1]  = l_l;
            else               scales_l[ib >> 1] |= (uint8_t) (l_l << 4);
            scales_h[ib >> 3] |= (uint16_t) (l_h << (2 * (ib & 7)));
        }
    } else {
        dh[0] = qa_f32_to_f16(scales[0]);
        float id = scales[0] ? 1.f / scales[0] : 0.f;
        for (int j = 0; j < SuperBlockSize; ++j) {
            L[j] = (uint8_t) qa_best_index_iq4nl(mid, id * x[j]);
        }
    }

    for (int i = 0; i < SuperBlockSize / 32; ++i) {
        for (int j = 0; j < 16; ++j) {
            q4[16 * i + j] = (uint8_t) (L[32 * i + j] | (L[32 * i + 16 + j] << 4));
        }
    }
}

template <int SrcFmt>
__global__ void qa_kernel_iq4_xs(
    const void    * __restrict__ src_data,
    const uint8_t * __restrict__ src_scales,
    block_iq4_xs  * __restrict__ dst,
    const float   * __restrict__ imatrix,
    int64_t                      n_rows,
    int64_t                      n_per_row,
    int64_t                      global_row0,
    int64_t                      rows_per_expert,
    int64_t                      imatrix_n_experts) {
    const int64_t nb_row = n_per_row / QK_K;
    const int64_t idx    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total  = n_rows * nb_row;
    if (idx >= total) return;

    const int64_t row  = idx / nb_row;
    const int64_t ib   = idx - row * nb_row;
    const int64_t col0 = ib * QK_K;

    float x[QK_K];
    qa_load_block_f32<SrcFmt, QK_K>(src_data, src_scales, row, col0, n_per_row, x);

    const float * qw_sb = nullptr;
    if (imatrix) {
        const int64_t exp_idx = min((global_row0 + row) / rows_per_expert, imatrix_n_experts - 1);
        qw_sb = imatrix + exp_idx * n_per_row + col0;
    }

    block_iq4_xs y;
    qa_quantize_iq4_nl_core<QK_K, 32>(x, &y.d, y.qs, &y.scales_h, y.scales_l, qw_sb);
    dst[idx] = y;
}

template <int SrcFmt>
__global__ void qa_kernel_iq4_nl(
    const void    * __restrict__ src_data,
    const uint8_t * __restrict__ src_scales,
    block_iq4_nl  * __restrict__ dst,
    const float   * __restrict__ imatrix,
    int64_t                      n_rows,
    int64_t                      n_per_row,
    int64_t                      global_row0,
    int64_t                      rows_per_expert,
    int64_t                      imatrix_n_experts) {
    const int64_t nb_row = n_per_row / QK4_NL;
    const int64_t idx    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total  = n_rows * nb_row;
    if (idx >= total) return;

    const int64_t row  = idx / nb_row;
    const int64_t ib   = idx - row * nb_row;
    const int64_t col0 = ib * QK4_NL;

    float x[QK4_NL];
    qa_load_block_f32<SrcFmt, QK4_NL>(src_data, src_scales, row, col0, n_per_row, x);

    const float * qw_sb = nullptr;
    if (imatrix) {
        const int64_t exp_idx = min((global_row0 + row) / rows_per_expert, imatrix_n_experts - 1);
        qw_sb = imatrix + exp_idx * n_per_row + col0;
    }

    block_iq4_nl y;
    uint16_t unused_h = 0;
    qa_quantize_iq4_nl_core<QK4_NL, 32>(x, &y.d, y.qs, &unused_h, nullptr, qw_sb);
    dst[idx] = y;
}

// ---------------------------------------------------------------------------
// Kernel dispatch helper
// ---------------------------------------------------------------------------

template <int SrcFmt>
cudaError_t qa_launch_quant_kernel_fmt(
    int             target_type,
    const void    * d_src,
    const uint8_t * d_scales,
    void          * d_dst,
    const float   * d_imat,
    int64_t         nr,
    int64_t         n_per_row,
    int64_t         global_row0,
    int64_t         rows_per_expert,
    int64_t         imatrix_n_experts,
    cudaStream_t    stream) {
    constexpr int kBlockSize = 64;
    auto launch_blocks = [&](int64_t total_blocks) -> dim3 {
        return dim3((unsigned int) ((total_blocks + kBlockSize - 1) / kBlockSize));
    };

    switch (target_type) {
        case GGML_TYPE_Q8_0: {
            const int64_t total = nr * (n_per_row / QK8_0);
            qa_kernel_q8_0<SrcFmt><<<launch_blocks(total), kBlockSize, 0, stream>>>(
                d_src, d_scales, static_cast<block_q8_0 *>(d_dst), nr, n_per_row);
            break;
        }
        case GGML_TYPE_Q2_K: {
            const int64_t total = nr * (n_per_row / QK_K);
            qa_kernel_q2_K<SrcFmt><<<launch_blocks(total), kBlockSize, 0, stream>>>(
                d_src, d_scales, static_cast<block_q2_K *>(d_dst), d_imat,
                nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts);
            break;
        }
        case GGML_TYPE_Q3_K: {
            const int64_t total = nr * (n_per_row / QK_K);
            qa_kernel_q3_K<SrcFmt><<<launch_blocks(total), kBlockSize, 0, stream>>>(
                d_src, d_scales, static_cast<block_q3_K *>(d_dst), d_imat,
                nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts);
            break;
        }
        case GGML_TYPE_Q4_K: {
            const int64_t total = nr * (n_per_row / QK_K);
            qa_kernel_q4_K<SrcFmt><<<launch_blocks(total), kBlockSize, 0, stream>>>(
                d_src, d_scales, static_cast<block_q4_K *>(d_dst), d_imat,
                nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts);
            break;
        }
        case GGML_TYPE_Q5_K: {
            const int64_t total = nr * (n_per_row / QK_K);
            qa_kernel_q5_K<SrcFmt><<<launch_blocks(total), kBlockSize, 0, stream>>>(
                d_src, d_scales, static_cast<block_q5_K *>(d_dst), d_imat,
                nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts);
            break;
        }
        case GGML_TYPE_Q6_K: {
            const int64_t total = nr * (n_per_row / QK_K);
            qa_kernel_q6_K<SrcFmt><<<launch_blocks(total), kBlockSize, 0, stream>>>(
                d_src, d_scales, static_cast<block_q6_K *>(d_dst), d_imat,
                nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts);
            break;
        }
        case GGML_TYPE_IQ4_XS: {
            const int64_t total = nr * (n_per_row / QK_K);
            qa_kernel_iq4_xs<SrcFmt><<<launch_blocks(total), kBlockSize, 0, stream>>>(
                d_src, d_scales, static_cast<block_iq4_xs *>(d_dst), d_imat,
                nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts);
            break;
        }
        case GGML_TYPE_IQ4_NL: {
            const int64_t total = nr * (n_per_row / QK4_NL);
            qa_kernel_iq4_nl<SrcFmt><<<launch_blocks(total), kBlockSize, 0, stream>>>(
                d_src, d_scales, static_cast<block_iq4_nl *>(d_dst), d_imat,
                nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts);
            break;
        }
        default:
            return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t qa_launch_quant_kernel(
    int             target_type,
    int             src_fmt,
    const void    * d_src,
    const uint8_t * d_scales,
    void          * d_dst,
    const float   * d_imat,
    int64_t         nr,
    int64_t         n_per_row,
    int64_t         global_row0,
    int64_t         rows_per_expert,
    int64_t         imatrix_n_experts,
    cudaStream_t    stream) {
    switch (src_fmt) {
        case QA_CUDA_SRC_F32:
            return qa_launch_quant_kernel_fmt<QA_CUDA_SRC_F32>(
                target_type, d_src, d_scales, d_dst, d_imat, nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts, stream);
        case QA_CUDA_SRC_BF16:
            return qa_launch_quant_kernel_fmt<QA_CUDA_SRC_BF16>(
                target_type, d_src, d_scales, d_dst, d_imat, nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts, stream);
        case QA_CUDA_SRC_F16:
            return qa_launch_quant_kernel_fmt<QA_CUDA_SRC_F16>(
                target_type, d_src, d_scales, d_dst, d_imat, nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts, stream);
        case QA_CUDA_SRC_MXFP8:
            return qa_launch_quant_kernel_fmt<QA_CUDA_SRC_MXFP8>(
                target_type, d_src, d_scales, d_dst, d_imat, nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts, stream);
        default:
            return cudaErrorInvalidValue;
    }
}

// ---------------------------------------------------------------------------
// Multi-GPU bounded-VRAM double-buffered streaming driver
// ---------------------------------------------------------------------------

struct qa_gpu_worker_info {
    int    dev_id      = 0;
    int    sm_count    = 1;
    size_t free_bytes  = 0;
    size_t budget_bytes = 0;
};

size_t qa_src_row_bytes(int src_fmt, int64_t n_per_row) {
    switch (src_fmt) {
        case QA_CUDA_SRC_F32:   return (size_t) n_per_row * 4u;
        case QA_CUDA_SRC_BF16:  return (size_t) n_per_row * 2u;
        case QA_CUDA_SRC_F16:   return (size_t) n_per_row * 2u;
        case QA_CUDA_SRC_MXFP8: return (size_t) n_per_row * 1u;
        default:                return 0;
    }
}

size_t qa_scale_row_bytes(int src_fmt, int64_t n_per_row) {
    return src_fmt == QA_CUDA_SRC_MXFP8 ? (size_t) (n_per_row >> 5) : 0u;
}

int qa_parse_env_int(const char * name, int fallback) {
    const char * v = std::getenv(name);
    if (!v || !v[0]) return fallback;
    int parsed = std::atoi(v);
    return parsed > 0 ? parsed : fallback;
}

std::vector<int> qa_parse_allowed_devices(int dev_count) {
    std::vector<int> out;
    const char * env = std::getenv("QA_CUDA_QUANT_DEVICES");
    if (!env || !env[0]) {
        for (int d = 0; d < dev_count; ++d) out.push_back(d);
        return out;
    }
    std::string s(env);
    size_t pos = 0;
    while (pos < s.size()) {
        size_t comma = s.find(',', pos);
        std::string tok = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!tok.empty()) {
            int id = std::atoi(tok.c_str());
            if (id >= 0 && id < dev_count) out.push_back(id);
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

bool qa_run_gpu_shard(
    const qa_gpu_worker_info & w,
    int                        target_type,
    int                        src_fmt,
    const uint8_t            * src_base,
    const uint8_t            * scale_base,
    uint8_t                  * dst_base,
    int64_t                    row_start,
    int64_t                    row_count,
    int64_t                    n_per_row,
    int64_t                    rows_per_expert,
    const float              * imatrix,
    int64_t                    imatrix_n_experts) {
    if (row_count <= 0) return true;
    if (cudaSetDevice(w.dev_id) != cudaSuccess) return false;
    (void) cudaDeviceSetCacheConfig(cudaFuncCachePreferL1);

    const size_t src_rb   = qa_src_row_bytes(src_fmt, n_per_row);
    const size_t scale_rb = qa_scale_row_bytes(src_fmt, n_per_row);
    const size_t dst_rb   = ggml_row_size((ggml_type) target_type, n_per_row);
    const size_t imat_bytes = (imatrix && imatrix_n_experts > 0)
        ? (size_t) imatrix_n_experts * (size_t) n_per_row * sizeof(float)
        : 0u;

    const size_t avail_for_streams = (w.budget_bytes > imat_bytes + 16ull * 1024 * 1024)
        ? (w.budget_bytes - imat_bytes)
        : 0u;
    const size_t per_row_vram = src_rb + scale_rb + dst_rb;
    if (avail_for_streams < 2u * per_row_vram || per_row_vram == 0) {
        return false;
    }

    // 2 double-buffered streams; cap each chunk so H2D/compute/D2H pipeline smoothly
    int64_t chunk_rows = (int64_t) (avail_for_streams / (2u * per_row_vram));
    chunk_rows = std::max<int64_t>(1, std::min<int64_t>(chunk_rows, row_count));
    // Align down to 32 rows when chunk_rows > 64 for cleaner memory coalescing
    if (chunk_rows > 64) {
        chunk_rows = (chunk_rows / 32) * 32;
    }

    const size_t chunk_src_bytes   = (size_t) chunk_rows * src_rb;
    const size_t chunk_scale_bytes = (size_t) chunk_rows * scale_rb;
    const size_t chunk_dst_bytes   = (size_t) chunk_rows * dst_rb;

    float        * d_imat      = nullptr;
    void         * d_src[2]    = { nullptr, nullptr };
    uint8_t      * d_scales[2] = { nullptr, nullptr };
    void         * d_dst[2]    = { nullptr, nullptr };
    cudaStream_t   streams[2]  = { nullptr, nullptr };

    auto cleanup = [&]() {
        for (int s = 0; s < 2; ++s) {
            if (streams[s])  cudaStreamDestroy(streams[s]);
            if (d_src[s])    cudaFree(d_src[s]);
            if (d_scales[s]) cudaFree(d_scales[s]);
            if (d_dst[s])    cudaFree(d_dst[s]);
        }
        if (d_imat) cudaFree(d_imat);
    };

    if (imat_bytes > 0) {
        if (cudaMalloc(&d_imat, imat_bytes) != cudaSuccess ||
            cudaMemcpy(d_imat, imatrix, imat_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cleanup();
            return false;
        }
    }

    for (int s = 0; s < 2; ++s) {
        if (cudaStreamCreateWithFlags(&streams[s], cudaStreamNonBlocking) != cudaSuccess ||
            cudaMalloc(&d_src[s], chunk_src_bytes) != cudaSuccess ||
            cudaMalloc(&d_dst[s], chunk_dst_bytes) != cudaSuccess ||
            (chunk_scale_bytes > 0 && cudaMalloc(&d_scales[s], chunk_scale_bytes) != cudaSuccess)) {
            cleanup();
            return false;
        }
    }

    int slot = 0;
    for (int64_t off = 0; off < row_count; off += chunk_rows) {
        const int64_t nr = std::min(chunk_rows, row_count - off);
        const int64_t g_row = row_start + off;
        cudaStream_t st = streams[slot];

        if (cudaMemcpyAsync(d_src[slot], src_base + (size_t) g_row * src_rb, (size_t) nr * src_rb, cudaMemcpyHostToDevice, st) != cudaSuccess) {
            cleanup();
            return false;
        }
        if (chunk_scale_bytes > 0) {
            if (cudaMemcpyAsync(d_scales[slot], scale_base + (size_t) g_row * scale_rb, (size_t) nr * scale_rb, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                cleanup();
                return false;
            }
        }
        if (qa_launch_quant_kernel(target_type, src_fmt, d_src[slot], d_scales[slot], d_dst[slot], d_imat,
                                   nr, n_per_row, g_row, rows_per_expert, imatrix_n_experts, st) != cudaSuccess) {
            cleanup();
            return false;
        }
        if (cudaMemcpyAsync(dst_base + (size_t) g_row * dst_rb, d_dst[slot], (size_t) nr * dst_rb, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            cleanup();
            return false;
        }
        slot ^= 1;
    }

    bool ok = true;
    for (int s = 0; s < 2; ++s) {
        if (cudaStreamSynchronize(streams[s]) != cudaSuccess) {
            ok = false;
        }
    }
    cleanup();
    return ok;
}

} // namespace

extern "C" {

int qa_cuda_quant_available(void) {
    const char * disabled = std::getenv("QA_NO_CUDA_QUANT");
    if (disabled && disabled[0] == '1') {
        return 0;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return 0;
    }
    return (int) qa_parse_allowed_devices(count).size();
}

int qa_cuda_quant_supports_type(int ggml_type_id) {
    switch (ggml_type_id) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
            return 1;
        default:
            return 0;
    }
}

int qa_cuda_quantize_rows(
    int             target_type,
    int             src_fmt,
    const void    * src_data,
    const uint8_t * src_scales,
    void          * dst_data,
    int64_t         n_rows,
    int64_t         n_per_row,
    int64_t         rows_per_expert,
    const float   * imatrix,
    int64_t         imatrix_n_experts,
    int             max_vram_mb) {
    if (!qa_cuda_quant_supports_type(target_type) || !src_data || !dst_data || n_rows <= 0 || n_per_row <= 0) {
        return -1;
    }
    if (src_fmt == QA_CUDA_SRC_MXFP8 && (!src_scales || (n_per_row % 32) != 0)) {
        return -1;
    }
    const int64_t blck = ggml_blck_size((ggml_type) target_type);
    if (blck <= 0 || (n_per_row % blck) != 0) {
        return -1;
    }
    if (qa_cuda_quant_available() <= 0) {
        return -1;
    }
    if (rows_per_expert <= 0) {
        rows_per_expert = n_rows;
    }
    if (imatrix && imatrix_n_experts <= 0) {
        imatrix_n_experts = 1;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return -1;
    }

    const int cap_mb = max_vram_mb > 0 ? max_vram_mb : qa_parse_env_int("QA_CUDA_QUANT_MEM_MB", 256);
    const size_t cap_bytes      = (size_t) std::max(64, cap_mb) * 1024ull * 1024ull;
    const size_t reserve_bytes  = (size_t) qa_parse_env_int("QA_CUDA_QUANT_RESERVE_MB", 384) * 1024ull * 1024ull;
    const size_t min_work_bytes = 64ull * 1024ull * 1024ull;

    const std::vector<int> allowed = qa_parse_allowed_devices(dev_count);
    std::vector<qa_gpu_worker_info> workers;
    workers.reserve(allowed.size());

    int saved_dev = 0;
    (void) cudaGetDevice(&saved_dev);

    for (int d : allowed) {
        if (cudaSetDevice(d) != cudaSuccess) continue;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) continue;
        if (free_b < reserve_bytes + min_work_bytes) continue;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
        qa_gpu_worker_info w;
        w.dev_id       = d;
        w.sm_count     = std::max(1, prop.multiProcessorCount);
        w.free_bytes   = free_b;
        w.budget_bytes = std::min(cap_bytes, free_b - reserve_bytes);
        workers.push_back(w);
    }

    if (workers.empty()) {
        (void) cudaSetDevice(saved_dev);
        return -2; // No GPU has sufficient free VRAM headroom; caller falls back to CPU
    }

    // Sort highest SM count first so small tensors run on the fastest GPU
    std::sort(workers.begin(), workers.end(), [](const qa_gpu_worker_info & a, const qa_gpu_worker_info & b) {
        return a.sm_count > b.sm_count;
    });

    // Cap simultaneous quantizer GPUs (default 1) to avoid tripping multi-GPU workstation PSU
    // transient limits when cards spike 0%->100% together; 1x3090 already outruns NVMe by 3-5x.
    // Set QA_CUDA_QUANT_MAX_GPUS=8 on datacenter H200 pods.
    const char * max_gpus_env = std::getenv("QA_CUDA_QUANT_MAX_GPUS");
    const int max_gpus = (max_gpus_env && max_gpus_env[0]) ? std::atoi(max_gpus_env) : 1;
    if (max_gpus > 0 && (int) workers.size() > max_gpus) {
        workers.resize((size_t) max_gpus);
    }

    const size_t total_src_bytes = (size_t) n_rows * qa_src_row_bytes(src_fmt, n_per_row);
    // For tiny tensors (< 16 MiB), use only the fastest single GPU to avoid thread overhead
    if (total_src_bytes < 16ull * 1024ull * 1024ull || n_rows < 256) {
        workers.resize(1);
    }

    int64_t total_sms = 0;
    for (const auto & w : workers) total_sms += w.sm_count;

    const uint8_t * src_u8 = static_cast<const uint8_t *>(src_data);
    uint8_t       * dst_u8 = static_cast<uint8_t *>(dst_data);

    std::atomic<bool> all_ok{ true };
    if (workers.size() == 1) {
        all_ok.store(qa_run_gpu_shard(
            workers[0], target_type, src_fmt, src_u8, src_scales, dst_u8,
            0, n_rows, n_per_row, rows_per_expert, imatrix, imatrix_n_experts));
    } else {
        std::vector<std::thread> threads;
        threads.reserve(workers.size());
        int64_t cur_row = 0;
        for (size_t i = 0; i < workers.size(); ++i) {
            int64_t share = (i + 1 == workers.size())
                ? (n_rows - cur_row)
                : (int64_t) ((n_rows * workers[i].sm_count) / total_sms);
            share = std::max<int64_t>(0, std::min(share, n_rows - cur_row));
            const int64_t r0 = cur_row;
            cur_row += share;
            threads.emplace_back([&, i, r0, share]() {
                if (!qa_run_gpu_shard(
                        workers[i], target_type, src_fmt, src_u8, src_scales, dst_u8,
                        r0, share, n_per_row, rows_per_expert, imatrix, imatrix_n_experts)) {
                    all_ok.store(false);
                }
            });
        }
        for (auto & t : threads) {
            t.join();
        }
    }

    (void) cudaSetDevice(saved_dev);
    return all_ok.load() ? 0 : -3;
}

} // extern "C"
