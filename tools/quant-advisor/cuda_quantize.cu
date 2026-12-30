// Native CUDA quantization accelerator for llama-quant-advisor (Phase 2 & 2b).
//
// Compiled with --fmad=false so floating-point accumulation order matches CPU
// ggml-quants.c (compiled without -mfma / -ffast-math) for near bit-exact parity.

#include "cuda_quantize.h"
#include "cuda_iq_tables.h"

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
    } else if constexpr (SrcFmt == QA_CUDA_SRC_FP8_BLOCK128) {
        const uint8_t * p = static_cast<const uint8_t *>(src_data) + base;
        const int64_t n_sc = (n_per_row + 127) >> 7;
        const float * s = reinterpret_cast<const float *>(src_scales) + row_local * n_sc;
        for (int i = 0; i < N; ++i) {
            out[i] = qa_decode_fp8_e4m3fn(p[i]) * s[(col0 + i) >> 7];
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
    memcpy(&dst[idx], &y, sizeof(y));
}

// ---------------------------------------------------------------------------
// Per-GPU cached IQ1 / IQ2 / IQ3 lookup tables + bit-exact CUDA kernels
// ---------------------------------------------------------------------------

struct qa_iq_dev_tables {
    const void     * d_grid       = nullptr; // uint64_t* (IQ1/IQ2) or uint32_t* (IQ3)
    const int32_t  * d_map        = nullptr;
    const uint16_t * d_neighbours = nullptr;
};

constexpr float QA_EPS_IQ3_XXS = 1e-8f;
constexpr float QA_EPS_IQ2_S   = 1e-8f;
constexpr float QA_EPS_IQ1_M   = 1e-7f;
constexpr float QA_EPS_IQ1_S   = 1e-12f;
constexpr float QA_IQ1S_DELTA  = 0.125f;
constexpr float QA_IQ1M_DELTA  = 0.125f;
constexpr int   QA_NGRID_IQ1S  = 2048;

__device__ int qa_iq2_find_best_neighbour(
    const uint16_t * __restrict__ neighbours,
    const uint64_t * __restrict__ grid,
    const float    * __restrict__ xval,
    const float    * __restrict__ weight,
    float                         scale,
    int8_t         * __restrict__ L) {
    const int num_neighbors = (int) neighbours[0];
    float best_d2 = 3.402823466e+38f;
    int grid_index = -1;
    for (int j = 1; j <= num_neighbors; ++j) {
        const uint16_t ni = neighbours[j];
        const uint64_t gval = grid[ni];
        const int8_t * pg = (const int8_t *) &gval;
        float d2 = 0.f;
        for (int i = 0; i < 8; ++i) {
            const float q = (float) pg[i];
            const float diff = scale * q - xval[i];
            d2 += weight[i] * diff * diff;
        }
        if (d2 < best_d2) {
            best_d2 = d2;
            grid_index = (int) ni;
        }
    }
    const uint64_t gwin = grid[grid_index];
    const int8_t * pg = (const int8_t *) &gwin;
    for (int i = 0; i < 8; ++i) {
        L[i] = (int8_t) ((pg[i] - 1) / 2);
    }
    return grid_index;
}

__device__ int qa_iq3_find_best_neighbour(
    const uint16_t * __restrict__ neighbours,
    const uint32_t * __restrict__ grid,
    const float    * __restrict__ xval,
    const float    * __restrict__ weight,
    float                         scale,
    int8_t         * __restrict__ L) {
    const int num_neighbors = (int) neighbours[0];
    float best_d2 = 3.402823466e+38f;
    int grid_index = -1;
    for (int j = 1; j <= num_neighbors; ++j) {
        const uint16_t ni = neighbours[j];
        const uint32_t gval = grid[ni];
        const int8_t * pg = (const int8_t *) &gval;
        float d2 = 0.f;
        for (int i = 0; i < 4; ++i) {
            const float q = (float) pg[i];
            const float diff = scale * q - xval[i];
            d2 += weight[i] * diff * diff;
        }
        if (d2 < best_d2) {
            best_d2 = d2;
            grid_index = (int) ni;
        }
    }
    const uint32_t gwin = grid[grid_index];
    const int8_t * pg = (const int8_t *) &gwin;
    for (int i = 0; i < 4; ++i) {
        L[i] = (int8_t) ((pg[i] - 1) / 2);
    }
    return grid_index;
}

__device__ int qa_iq1_find_best_neighbour2(
    const uint16_t * __restrict__ neighbours,
    const uint64_t * __restrict__ grid,
    const float    * __restrict__ xval,
    const float    * __restrict__ weight,
    float                         scale,
    const float    * __restrict__ xg,
    int8_t         * __restrict__ L,
    int                           ngrid) {
    const int num_neighbors = (int) neighbours[0];
    float best_score = 3.402823466e+38f;
    int grid_index = -1;
    for (int j = 1; j <= num_neighbors; ++j) {
        const uint16_t ni = neighbours[j];
        const uint64_t gval = grid[ni];
        const int8_t * pg = (const int8_t *) &gval;
        float d2 = 0.f;
        for (int i = 0; i < 8; ++i) {
            const float q = xg[(pg[i] - 1) / 2];
            const float w = weight[i];
            const float diff = scale * q - xval[i];
            d2 += w * diff * diff;
        }
        if (d2 < best_score) {
            best_score = d2;
            grid_index = (int) ni;
        }
    }
    if (grid_index < 0) {
        for (int i = 0; i < ngrid; ++i) {
            const uint64_t gval = grid[i];
            const int8_t * grid_i = (const int8_t *) &gval;
            float d2 = 0.f;
            for (int j = 0; j < 8; ++j) {
                const float w = weight[j];
                const float q = xg[(grid_i[j] - 1) / 2];
                const float diff = scale * q - xval[i];
                d2 += w * diff * diff;
            }
            if (d2 < best_score) {
                best_score = d2;
                grid_index = i;
            }
        }
    }
    const uint64_t gwin = grid[grid_index];
    const int8_t * pg = (const int8_t *) &gwin;
    for (int i = 0; i < 8; ++i) {
        L[i] = (int8_t) ((pg[i] - 1) / 2);
    }
    return grid_index;
}

template <int N>
__device__ __forceinline__ void qa_stable_sort_pairs(float * __restrict__ vals, int * __restrict__ idxs) {
    for (int i = 1; i < N; ++i) {
        const float kv = vals[i];
        const int   ki = idxs[i];
        int j = i - 1;
        while (j >= 0 && vals[j] > kv) {
            vals[j + 1] = vals[j];
            idxs[j + 1] = idxs[j];
            --j;
        }
        vals[j + 1] = kv;
        idxs[j + 1] = ki;
    }
}

template <int SrcFmt>
__global__ void qa_kernel_iq2_xxs(
    const void    * __restrict__ src_data,
    const uint8_t * __restrict__ src_scales,
    block_iq2_xxs * __restrict__ dst,
    const float   * __restrict__ imatrix,
    const uint64_t * __restrict__ kgrid,
    const int32_t  * __restrict__ kmap,
    const uint16_t * __restrict__ kneighbors,
    int64_t                      n_rows,
    int64_t                      n_per_row,
    int64_t                      global_row0,
    int64_t                      rows_per_expert,
    int64_t                      imatrix_n_experts) {
    const int64_t nb_row = n_per_row / QK_K;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * nb_row) return;

    const int64_t row  = idx / nb_row;
    const int64_t col0 = (idx % nb_row) * QK_K;

    float xbl[QK_K];
    qa_load_block_f32<SrcFmt, QK_K>(src_data, src_scales, row, col0, n_per_row, xbl);

    const float * qw_sb = nullptr;
    if (imatrix) {
        const int64_t exp_idx = min((global_row0 + row) / rows_per_expert, imatrix_n_experts - 1);
        qw_sb = imatrix + exp_idx * n_per_row + col0;
    }

    constexpr int kMaxQ = 3;
    block_iq2_xxs y;
    y.d = qa_f32_to_f16(0.f);
    uint32_t q2[2 * (QK_K / 32)];
    for (int i = 0; i < 2 * (QK_K / 32); ++i) q2[i] = 0;

    float sumx2 = 0.f;
    for (int i = 0; i < QK_K; ++i) sumx2 += xbl[i] * xbl[i];
    const float sigma2 = sumx2 / QK_K;

    float scales[QK_K / 32];
    float max_scale = 0.f;

    float weight[32], waux[32], xval[32];
    int8_t L[32], Laux[32];
    uint8_t block_signs[4];

    for (int ib = 0; ib < QK_K / 32; ++ib) {
        const float * xb = xbl + 32 * ib;
        for (int i = 0; i < 32; ++i) {
            const float qw = qw_sb ? qw_sb[32 * ib + i] : 1.f;
            weight[i] = qw * __fsqrt_rn(sigma2 + xb[i] * xb[i]);
            waux[i]   = __fsqrt_rn(weight[i]);
        }
        for (int k = 0; k < 4; ++k) {
            int nflip = 0;
            uint8_t s = 0;
            for (int i = 0; i < 8; ++i) {
                if (xb[8 * k + i] >= 0.f) {
                    xval[8 * k + i] = xb[8 * k + i];
                } else {
                    xval[8 * k + i] = -xb[8 * k + i];
                    ++nflip;
                    s |= (uint8_t) (1u << i);
                }
            }
            if (nflip & 1) {
                int imin = 0;
                float min_v = weight[8 * k + 0] * xb[8 * k + 0] * xb[8 * k + 0];
                for (int i = 1; i < 8; ++i) {
                    const float ax = weight[8 * k + i] * xb[8 * k + i] * xb[8 * k + i];
                    if (ax < min_v) { min_v = ax; imin = i; }
                }
                xval[8 * k + imin] = -xval[8 * k + imin];
                s ^= (uint8_t) (1u << imin);
            }
            block_signs[k] = s & 127u;
        }
        float max_v = xval[0];
        for (int i = 1; i < 32; ++i) max_v = fmaxf(max_v, xval[i]);
        if (max_v < QA_GROUP_MAX_EPS) {
            scales[ib] = 0.f;
            continue;
        }
        float scale = qa_make_qp_quants(32, kMaxQ + 1, xval, (uint8_t *) L, weight);
        const float eff_max = scale * kMaxQ;
        if (eff_max <= 0.f) {
            scales[ib] = 0.f;
            continue;
        }
        float best = 0.f;
        for (int is = -6; is <= 6; ++is) {
            const float id = (2 * kMaxQ - 1 + is * 0.1f) / eff_max;
            const float this_scale = 1.f / id;
            for (int k = 0; k < 4; ++k) {
                uint16_t u = 0;
                for (int i = 0; i < 8; ++i) {
                    int l = qa_nearest_int(0.5f * (id * xval[8 * k + i] - 1.f));
                    l = max(0, min(kMaxQ - 1, l));
                    Laux[8 * k + i] = (int8_t) l;
                    u |= (uint16_t) (l << (2 * i));
                }
                if (kmap[u] < 0) {
                    const uint16_t * nb = kneighbors - kmap[u] - 1;
                    (void) qa_iq2_find_best_neighbour(nb, kgrid, xval + 8 * k, waux + 8 * k, this_scale, Laux + 8 * k);
                }
            }
            float sumqx = 0.f, sumq2 = 0.f;
            for (int i = 0; i < 32; ++i) {
                const float w = weight[i];
                const float q = (float) (2 * Laux[i] + 1);
                sumqx += w * xval[i] * q;
                sumq2 += w * q * q;
            }
            if (sumq2 > 0.f && sumqx * sumqx > best * sumq2) {
                scale = sumqx / sumq2;
                best  = scale * sumqx;
                for (int i = 0; i < 32; ++i) L[i] = Laux[i];
            }
        }
        if (scale > 0.f) {
            const float id = 1.f / scale;
            for (int k = 0; k < 4; ++k) {
                uint16_t u = 0;
                for (int i = 0; i < 8; ++i) {
                    int l = qa_nearest_int(0.5f * (id * xval[8 * k + i] - 1.f));
                    l = max(0, min(kMaxQ - 1, l));
                    u |= (uint16_t) (l << (2 * i));
                }
                int gi = kmap[u];
                if (gi < 0) {
                    const uint16_t * nb = kneighbors - gi - 1;
                    gi = qa_iq2_find_best_neighbour(nb, kgrid, xval + 8 * k, waux + 8 * k, scale, L + 8 * k);
                }
                const uint64_t gval = kgrid[gi];
                const int8_t * pg = (const int8_t *) &gval;
                for (int i = 0; i < 8; ++i) L[8 * k + i] = (int8_t) ((pg[i] - 1) / 2);
            }
            float sumqx = 0.f, sumq2 = 0.f;
            for (int i = 0; i < 32; ++i) {
                const float w = weight[i];
                const float q = (float) (2 * L[i] + 1);
                sumqx += w * xval[i] * q;
                sumq2 += w * q * q;
            }
            if (sumq2 > 0.f) scale = sumqx / sumq2;
        }
        if (scale < 0.f) {
            scale = -scale;
            for (int k = 0; k < 4; ++k) block_signs[k] = (~block_signs[k]) & 127u;
        }
        for (int k = 0; k < 4; ++k) {
            uint16_t u = 0;
            for (int i = 0; i < 8; ++i) u |= (uint16_t) (((uint16_t) L[8 * k + i]) << (2 * i));
            const uint32_t gi = (uint32_t) kmap[u];
            q2[2 * ib + 0] |= (gi << (8 * k));
            q2[2 * ib + 1] |= (((uint32_t) block_signs[k]) << (7 * k));
        }
        scales[ib] = scale;
        if (scale > max_scale) max_scale = scale;
    }

    if (max_scale == 0.f) {
        memset(y.qs, 0, QK_K / 4);
        memcpy(&dst[idx], &y, sizeof(y));
        return;
    }

    const float d  = max_scale / 31.f;
    y.d = qa_f32_to_f16(d);
    const float id = 1.f / d;
    for (int ib = 0; ib < QK_K / 32; ++ib) {
        int l = qa_nearest_int(0.5f * (id * scales[ib] - 1.f));
        l = max(0, min(15, l));
        q2[2 * ib + 1] |= ((uint32_t) l << 28);
    }
    memcpy(y.qs, q2, QK_K / 4);
    memcpy(&dst[idx], &y, sizeof(y));
}

template <int SrcFmt>
__global__ void qa_kernel_iq2_xs(
    const void    * __restrict__ src_data,
    const uint8_t * __restrict__ src_scales,
    block_iq2_xs  * __restrict__ dst,
    const float   * __restrict__ imatrix,
    const uint64_t * __restrict__ kgrid,
    const int32_t  * __restrict__ kmap,
    const uint16_t * __restrict__ kneighbors,
    int64_t                      n_rows,
    int64_t                      n_per_row,
    int64_t                      global_row0,
    int64_t                      rows_per_expert,
    int64_t                      imatrix_n_experts) {
    const int64_t nb_row = n_per_row / QK_K;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * nb_row) return;

    const int64_t row  = idx / nb_row;
    const int64_t col0 = (idx % nb_row) * QK_K;

    float xbl[QK_K];
    qa_load_block_f32<SrcFmt, QK_K>(src_data, src_scales, row, col0, n_per_row, xbl);

    const float * qw_sb = nullptr;
    if (imatrix) {
        const int64_t exp_idx = min((global_row0 + row) / rows_per_expert, imatrix_n_experts - 1);
        qw_sb = imatrix + exp_idx * n_per_row + col0;
    }

    constexpr int kMaxQ = 3;
    block_iq2_xs y;
    y.d = qa_f32_to_f16(0.f);
    memset(y.scales, 0, QK_K / 32);
    uint16_t q2[2 * (QK_K / 16)];
    for (int i = 0; i < 2 * (QK_K / 16); ++i) q2[i] = 0;

    float sumx2 = 0.f;
    for (int i = 0; i < QK_K; ++i) sumx2 += xbl[i] * xbl[i];
    const float sigma2 = sumx2 / QK_K;

    float scales[QK_K / 16];
    float max_scale = 0.f;

    float weight[16], waux[16], xval[16];
    int8_t L[16], Laux[16];
    bool is_on_grid[2], is_on_grid_aux[2];
    uint8_t block_signs[2];

    for (int ib = 0; ib < QK_K / 16; ++ib) {
        const float * xb = xbl + 16 * ib;
        for (int i = 0; i < 16; ++i) {
            const float qw = qw_sb ? qw_sb[16 * ib + i] : 1.f;
            weight[i] = qw * __fsqrt_rn(sigma2 + xb[i] * xb[i]);
            waux[i]   = __fsqrt_rn(weight[i]);
        }
        for (int k = 0; k < 2; ++k) {
            int nflip = 0;
            uint8_t s = 0;
            for (int i = 0; i < 8; ++i) {
                if (xb[8 * k + i] >= 0.f) {
                    xval[8 * k + i] = xb[8 * k + i];
                } else {
                    xval[8 * k + i] = -xb[8 * k + i];
                    ++nflip;
                    s |= (uint8_t) (1u << i);
                }
            }
            if (nflip & 1) {
                int imin = 0;
                float min_v = weight[8 * k + 0] * xb[8 * k + 0] * xb[8 * k + 0];
                for (int i = 1; i < 8; ++i) {
                    const float ax = weight[8 * k + i] * xb[8 * k + i] * xb[8 * k + i];
                    if (ax < min_v) { min_v = ax; imin = i; }
                }
                xval[8 * k + imin] = -xval[8 * k + imin];
                s ^= (uint8_t) (1u << imin);
            }
            block_signs[k] = s & 127u;
        }
        float max_v = xval[0];
        for (int i = 1; i < 16; ++i) max_v = fmaxf(max_v, xval[i]);
        for (int i = 0; i < 16; ++i) L[i] = 0;
        if (max_v < QA_GROUP_MAX_EPS) {
            scales[ib] = 0.f;
            continue;
        }
        float best = 0.f;
        float scale = max_v / (2 * kMaxQ - 1);
        is_on_grid[0] = is_on_grid[1] = true;
        for (int is = -9; is <= 9; ++is) {
            const float id = (2 * kMaxQ - 1 + is * 0.1f) / max_v;
            const float this_scale = 1.f / id;
            for (int k = 0; k < 2; ++k) {
                uint16_t u = 0;
                for (int i = 0; i < 8; ++i) {
                    int l = qa_nearest_int(0.5f * (id * xval[8 * k + i] - 1.f));
                    l = max(0, min(kMaxQ - 1, l));
                    Laux[8 * k + i] = (int8_t) l;
                    u |= (uint16_t) (l << (2 * i));
                }
                const int gi = kmap[u];
                is_on_grid_aux[k] = (gi >= 0);
                if (gi < 0) {
                    const uint16_t * nb = kneighbors - gi - 1;
                    (void) qa_iq2_find_best_neighbour(nb, kgrid, xval + 8 * k, waux + 8 * k, this_scale, Laux + 8 * k);
                }
            }
            float sumqx = 0.f, sumq2 = 0.f;
            for (int i = 0; i < 16; ++i) {
                const float w = weight[i];
                const float q = (float) (2 * Laux[i] + 1);
                sumqx += w * xval[i] * q;
                sumq2 += w * q * q;
            }
            if (sumq2 > 0.f && sumqx * sumqx > best * sumq2) {
                scale = sumqx / sumq2;
                best  = scale * sumqx;
                for (int i = 0; i < 16; ++i) L[i] = Laux[i];
                is_on_grid[0] = is_on_grid_aux[0];
                is_on_grid[1] = is_on_grid_aux[1];
            }
        }
        const int n_not_ongrid = (!is_on_grid[0] ? 1 : 0) + (!is_on_grid[1] ? 1 : 0);
        if (n_not_ongrid > 0 && scale > 0.f) {
            const float id = 1.f / scale;
            for (int k = 0; k < 2; ++k) {
                if (is_on_grid[k]) continue;
                uint16_t u = 0;
                for (int i = 0; i < 8; ++i) {
                    int l = qa_nearest_int(0.5f * (id * xval[8 * k + i] - 1.f));
                    l = max(0, min(kMaxQ - 1, l));
                    u |= (uint16_t) (l << (2 * i));
                    L[8 * k + i] = (int8_t) l;
                }
                const int gi = kmap[u];
                if (gi < 0) {
                    const uint16_t * nb = kneighbors - gi - 1;
                    (void) qa_iq2_find_best_neighbour(nb, kgrid, xval + 8 * k, waux + 8 * k, scale, L + 8 * k);
                }
            }
            float sumqx = 0.f, sumq2 = 0.f;
            for (int i = 0; i < 16; ++i) {
                const float w = weight[i];
                const float q = (float) (2 * L[i] + 1);
                sumqx += w * xval[i] * q;
                sumq2 += w * q * q;
            }
            if (sumq2 > 0.f) scale = sumqx / sumq2;
        }
        if (scale < 0.f) {
            scale = -scale;
            block_signs[0] = (~block_signs[0]) & 127u;
            block_signs[1] = (~block_signs[1]) & 127u;
        }
        for (int k = 0; k < 2; ++k) {
            uint16_t u = 0;
            for (int i = 0; i < 8; ++i) u |= (uint16_t) (((uint16_t) L[8 * k + i]) << (2 * i));
            const uint16_t gi = (uint16_t) kmap[u];
            q2[2 * ib + k] = (uint16_t) (gi | ((uint16_t) block_signs[k] << 9));
        }
        scales[ib] = scale;
        if (scale > max_scale) max_scale = scale;
    }

    if (max_scale == 0.f) {
        memset(y.qs, 0, QK_K / 4);
        memcpy(&dst[idx], &y, sizeof(y));
        return;
    }

    const float d  = max_scale / 31.f;
    y.d = qa_f32_to_f16(d);
    const float id = 1.f / d;
    for (int ib = 0; ib < QK_K / 16; ++ib) {
        int l = qa_nearest_int(0.5f * (id * scales[ib] - 1.f));
        l = max(0, min(15, l));
        if ((ib & 1) == 0) y.scales[ib / 2]  = (uint8_t) l;
        else               y.scales[ib / 2] |= (uint8_t) (l << 4);
    }
    memcpy(y.qs, q2, QK_K / 4);
    memcpy(&dst[idx], &y, sizeof(y));
}

template <int SrcFmt>
__global__ void qa_kernel_iq2_s(
    const void    * __restrict__ src_data,
    const uint8_t * __restrict__ src_scales,
    block_iq2_s   * __restrict__ dst,
    const float   * __restrict__ imatrix,
    const uint64_t * __restrict__ kgrid,
    const int32_t  * __restrict__ kmap,
    const uint16_t * __restrict__ kneighbors,
    int64_t                      n_rows,
    int64_t                      n_per_row,
    int64_t                      global_row0,
    int64_t                      rows_per_expert,
    int64_t                      imatrix_n_experts) {
    const int64_t nb_row = n_per_row / QK_K;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * nb_row) return;

    const int64_t row  = idx / nb_row;
    const int64_t col0 = (idx % nb_row) * QK_K;

    float xbl[QK_K];
    qa_load_block_f32<SrcFmt, QK_K>(src_data, src_scales, row, col0, n_per_row, xbl);

    const float * qw_sb = nullptr;
    if (imatrix) {
        const int64_t exp_idx = min((global_row0 + row) / rows_per_expert, imatrix_n_experts - 1);
        qw_sb = imatrix + exp_idx * n_per_row + col0;
    }

    constexpr int kMaxQ = 3;
    block_iq2_s y;
    memset(&y, 0, sizeof(block_iq2_s));
    y.d = qa_f32_to_f16(0.f);

    float sumx2 = 0.f;
    for (int i = 0; i < QK_K; ++i) sumx2 += xbl[i] * xbl[i];
    const float sigma2 = 2.f * sumx2 / QK_K;

    float scales[QK_K / 16];
    float max_scale = 0.f;

    float weight[16], waux[16], xval[16];
    int8_t L[16], Laux[16];
    bool is_on_grid[2], is_on_grid_aux[2];
    uint8_t block_signs[2];

    for (int ib = 0; ib < QK_K / 16; ++ib) {
        const float * xb = xbl + 16 * ib;
        if (qw_sb) {
            for (int i = 0; i < 16; ++i) weight[i] = qw_sb[16 * ib + i] * __fsqrt_rn(sigma2 + xb[i] * xb[i]);
        } else {
            for (int i = 0; i < 16; ++i) weight[i] = 0.25f * sigma2 + xb[i] * xb[i];
        }
        for (int i = 0; i < 16; ++i) waux[i] = __fsqrt_rn(weight[i]);
        for (int k = 0; k < 2; ++k) {
            uint8_t s = 0;
            for (int i = 0; i < 8; ++i) {
                if (xb[8 * k + i] >= 0.f) {
                    xval[8 * k + i] = xb[8 * k + i];
                } else {
                    xval[8 * k + i] = -xb[8 * k + i];
                    s |= (uint8_t) (1u << i);
                }
            }
            block_signs[k] = s;
        }
        float max_v = xval[0];
        for (int i = 1; i < 16; ++i) max_v = fmaxf(max_v, xval[i]);
        for (int i = 0; i < 16; ++i) L[i] = 0;
        if (max_v < QA_EPS_IQ2_S) {
            scales[ib] = 0.f;
            continue;
        }
        float best = 0.f;
        float scale = max_v / (2 * kMaxQ - 1);
        is_on_grid[0] = is_on_grid[1] = true;
        for (int is = -9; is <= 9; ++is) {
            const float id = (2 * kMaxQ - 1 + is * 0.1f) / max_v;
            const float this_scale = 1.f / id;
            for (int k = 0; k < 2; ++k) {
                uint16_t u = 0;
                for (int i = 0; i < 8; ++i) {
                    int l = qa_nearest_int(0.5f * (id * xval[8 * k + i] - 1.f));
                    l = max(0, min(kMaxQ - 1, l));
                    Laux[8 * k + i] = (int8_t) l;
                    u |= (uint16_t) (l << (2 * i));
                }
                const int gi = kmap[u];
                is_on_grid_aux[k] = (gi >= 0);
                if (gi < 0) {
                    const uint16_t * nb = kneighbors - gi - 1;
                    (void) qa_iq2_find_best_neighbour(nb, kgrid, xval + 8 * k, waux + 8 * k, this_scale, Laux + 8 * k);
                }
            }
            float sumqx = 0.f, sumq2 = 0.f;
            for (int i = 0; i < 16; ++i) {
                const float w = weight[i];
                const float q = (float) (2 * Laux[i] + 1);
                sumqx += w * xval[i] * q;
                sumq2 += w * q * q;
            }
            if (sumq2 > 0.f && sumqx * sumqx > best * sumq2) {
                scale = sumqx / sumq2;
                best  = scale * sumqx;
                for (int i = 0; i < 16; ++i) L[i] = Laux[i];
                is_on_grid[0] = is_on_grid_aux[0];
                is_on_grid[1] = is_on_grid_aux[1];
            }
        }
        const int n_not_ongrid = (!is_on_grid[0] ? 1 : 0) + (!is_on_grid[1] ? 1 : 0);
        if (n_not_ongrid > 0 && scale > 0.f) {
            const float id = 1.f / scale;
            for (int k = 0; k < 2; ++k) {
                if (is_on_grid[k]) continue;
                uint16_t u = 0;
                for (int i = 0; i < 8; ++i) {
                    int l = qa_nearest_int(0.5f * (id * xval[8 * k + i] - 1.f));
                    l = max(0, min(kMaxQ - 1, l));
                    u |= (uint16_t) (l << (2 * i));
                    L[8 * k + i] = (int8_t) l;
                }
                const int gi = kmap[u];
                if (gi < 0) {
                    const uint16_t * nb = kneighbors - gi - 1;
                    (void) qa_iq2_find_best_neighbour(nb, kgrid, xval + 8 * k, waux + 8 * k, scale, L + 8 * k);
                }
            }
            float sumqx = 0.f, sumq2 = 0.f;
            for (int i = 0; i < 16; ++i) {
                const float w = weight[i];
                const float q = (float) (2 * L[i] + 1);
                sumqx += w * xval[i] * q;
                sumq2 += w * q * q;
            }
            if (sumq2 > 0.f) scale = sumqx / sumq2;
        }
        if (scale < 0.f) {
            scale = -scale;
            block_signs[0] = (uint8_t) ~block_signs[0];
            block_signs[1] = (uint8_t) ~block_signs[1];
        }
        for (int k = 0; k < 2; ++k) {
            uint16_t u = 0;
            for (int i = 0; i < 8; ++i) u |= (uint16_t) (((uint16_t) L[8 * k + i]) << (2 * i));
            const int gi = kmap[u];
            const int i8 = 2 * ib + k;
            y.qs[i8] = (uint8_t) (gi & 255);
            y.qh[i8 / 4] |= (uint8_t) ((gi >> 8) << (2 * (i8 % 4)));
            y.qs[QK_K / 8 + i8] = block_signs[k];
        }
        scales[ib] = scale;
        if (scale > max_scale) max_scale = scale;
    }

    if (max_scale == 0.f) {
        memcpy(&dst[idx], &y, sizeof(y));
        return;
    }

    const float d  = max_scale / 31.f;
    y.d = qa_f32_to_f16(d * 0.9875f);
    const float id = 1.f / d;
    for (int ib = 0; ib < QK_K / 16; ++ib) {
        int l = qa_nearest_int(0.5f * (id * scales[ib] - 1.f));
        l = max(0, min(15, l));
        if ((ib & 1) == 0) y.scales[ib / 2]  = (uint8_t) l;
        else               y.scales[ib / 2] |= (uint8_t) (l << 4);
    }
    memcpy(&dst[idx], &y, sizeof(y));
}

template <int SrcFmt>
__global__ void qa_kernel_iq1_s(
    const void    * __restrict__ src_data,
    const uint8_t * __restrict__ src_scales,
    block_iq1_s   * __restrict__ dst,
    const float   * __restrict__ imatrix,
    const uint64_t * __restrict__ kgrid,
    const int32_t  * __restrict__ kmap,
    const uint16_t * __restrict__ kneighbors,
    int64_t                      n_rows,
    int64_t                      n_per_row,
    int64_t                      global_row0,
    int64_t                      rows_per_expert,
    int64_t                      imatrix_n_experts) {
    const int64_t nb_row = n_per_row / QK_K;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * nb_row) return;

    const int64_t row  = idx / nb_row;
    const int64_t col0 = (idx % nb_row) * QK_K;

    float xbl[QK_K];
    qa_load_block_f32<SrcFmt, QK_K>(src_data, src_scales, row, col0, n_per_row, xbl);

    const float * qw_sb = nullptr;
    if (imatrix) {
        const int64_t exp_idx = min((global_row0 + row) / rows_per_expert, imatrix_n_experts - 1);
        qw_sb = imatrix + exp_idx * n_per_row + col0;
    }

    constexpr int BS = 32;
    const float x_p[3] = { -1.f + QA_IQ1S_DELTA,  QA_IQ1S_DELTA, 1.f + QA_IQ1S_DELTA };
    const float x_m[3] = { -1.f - QA_IQ1S_DELTA, -QA_IQ1S_DELTA, 1.f - QA_IQ1S_DELTA };

    block_iq1_s y;
    y.d = qa_f32_to_f16(0.f);
    memset(y.qs, 0, QK_K / 8);
    memset(y.qh, 0, QK_K / 16);

    float sumx2 = 0.f;
    for (int i = 0; i < QK_K; ++i) sumx2 += xbl[i] * xbl[i];
    const float sigma2 = 2.f * sumx2 / QK_K;

    float scales[QK_K / BS];
    int8_t shifts[QK_K / BS];
    float max_scale = 0.f;

    float weight[BS], svals[BS], sumx[BS + 1], sumw[BS + 1];
    int sidxs[BS];
    int8_t L[BS];
    uint16_t index[BS / 8];

    for (int ib = 0; ib < QK_K / BS; ++ib) {
        const float * xb = xbl + BS * ib;
        for (int i = 0; i < BS; ++i) {
            const float qw = qw_sb ? qw_sb[BS * ib + i] : 1.f;
            weight[i] = qw * __fsqrt_rn(sigma2 + xb[i] * xb[i]);
        }
        float max_v = fabsf(xb[0]);
        for (int i = 1; i < BS; ++i) max_v = fmaxf(max_v, fabsf(xb[i]));
        if (max_v < QA_EPS_IQ1_S) {
            scales[ib] = 0.f;
            shifts[ib] = 1;
            continue;
        }
        for (int j = 0; j < BS; ++j) {
            svals[j] = xb[j];
            sidxs[j] = j;
        }
        qa_stable_sort_pairs<BS>(svals, sidxs);

        sumx[0] = 0.f;
        sumw[0] = 0.f;
        for (int j = 0; j < BS; ++j) {
            const int i = sidxs[j];
            sumx[j + 1] = sumx[j] + weight[i] * xb[i];
            sumw[j + 1] = sumw[j] + weight[i];
        }

        float best_score = -3.402823466e+38f;
        float scale = max_v;
        int besti1 = -1, besti2 = -1, best_shift = 0;
        for (int i1 = 0; i1 <= BS; ++i1) {
            for (int i2 = i1; i2 <= BS; ++i2) {
                float sumqx = (sumx[i1] - sumx[0]) * x_p[0] + (sumx[i2] - sumx[i1]) * x_p[1] + (sumx[BS] - sumx[i2]) * x_p[2];
                float sumq2 = (sumw[i1] - sumw[0]) * x_p[0] * x_p[0] + (sumw[i2] - sumw[i1]) * x_p[1] * x_p[1] + (sumw[BS] - sumw[i2]) * x_p[2] * x_p[2];
                if (sumq2 > 0.f && sumqx * sumqx > best_score * sumq2) {
                    scale = sumqx / sumq2;
                    best_score = scale * sumqx;
                    besti1 = i1; besti2 = i2; best_shift = 1;
                }
                sumqx = (sumx[i1] - sumx[0]) * x_m[0] + (sumx[i2] - sumx[i1]) * x_m[1] + (sumx[BS] - sumx[i2]) * x_m[2];
                sumq2 = (sumw[i1] - sumw[0]) * x_m[0] * x_m[0] + (sumw[i2] - sumw[i1]) * x_m[1] * x_m[1] + (sumw[BS] - sumw[i2]) * x_m[2] * x_m[2];
                if (sumq2 > 0.f && sumqx * sumqx > best_score * sumq2) {
                    scale = sumqx / sumq2;
                    best_score = scale * sumqx;
                    besti1 = i1; besti2 = i2; best_shift = -1;
                }
            }
        }
        if (besti1 < 0 || besti2 < 0 || best_shift == 0) {
            scales[ib] = 0.f;
            shifts[ib] = 1;
            continue;
        }
        for (int j = 0;      j < besti1; ++j) L[sidxs[j]] = 0;
        for (int j = besti1; j < besti2; ++j) L[sidxs[j]] = 1;
        for (int j = besti2; j < BS;     ++j) L[sidxs[j]] = 2;
        if (scale < 0.f) {
            for (int j = 0; j < BS; ++j) L[j] = (int8_t) (2 - L[j]);
            scale = -scale;
            best_shift = -best_shift;
        }
        bool all_on_grid = true;
        const float * xx = (best_shift == 1) ? x_p : x_m;
        for (int k = 0; k < BS / 8; ++k) {
            uint16_t u = 0;
            for (int j = 0; j < 8; ++j) u |= (uint16_t) (((uint16_t) L[8 * k + j]) << (2 * j));
            int gi = kmap[u];
            if (gi < 0) {
                all_on_grid = false;
                const uint16_t * nb = kneighbors - gi - 1;
                gi = qa_iq1_find_best_neighbour2(nb, kgrid, xb + 8 * k, weight + 8 * k, scale, xx, L + 8 * k, QA_NGRID_IQ1S);
            }
            index[k] = (uint16_t) gi;
        }
        if (!all_on_grid) {
            float sumqx = 0.f, sumq2 = 0.f;
            for (int k = 0; k < BS / 8; ++k) {
                const uint64_t gval = kgrid[index[k]];
                const int8_t * pg = (const int8_t *) &gval;
                for (int j = 0; j < 8; ++j) {
                    const float w = weight[8 * k + j];
                    const float q = xx[(pg[j] - 1) / 2];
                    sumqx += w * q * xb[8 * k + j];
                    sumq2 += w * q * q;
                }
            }
            if (sumqx > 0.f && sumq2 > 0.f) scale = sumqx / sumq2;
        }
        uint16_t h = 0;
        for (int k = 0; k < BS / 8; ++k) {
            y.qs[(BS / 8) * ib + k] = (uint8_t) (index[k] & 255u);
            h |= (uint16_t) ((index[k] >> 8) << (3 * k));
        }
        y.qh[ib] = h;
        scales[ib] = scale;
        shifts[ib] = (int8_t) best_shift;
        if (scale > max_scale) max_scale = scale;
    }

    if (max_scale == 0.f) {
        memcpy(&dst[idx], &y, sizeof(y));
        return;
    }

    const float d  = max_scale / 15.f;
    y.d = qa_f32_to_f16(d * 1.125f);
    const float id = 1.f / d;
    for (int ib = 0; ib < QK_K / BS; ++ib) {
        int l = qa_nearest_int(0.5f * (id * scales[ib] - 1.f));
        l = max(0, min(7, l));
        if (shifts[ib] == -1) l |= 8;
        y.qh[ib] |= (uint16_t) (l << 12);
    }
    memcpy(&dst[idx], &y, sizeof(y));
}

template <int SrcFmt>
__global__ void qa_kernel_iq1_m(
    const void    * __restrict__ src_data,
    const uint8_t * __restrict__ src_scales,
    block_iq1_m   * __restrict__ dst,
    const float   * __restrict__ imatrix,
    const uint64_t * __restrict__ kgrid,
    const int32_t  * __restrict__ kmap,
    const uint16_t * __restrict__ kneighbors,
    int64_t                      n_rows,
    int64_t                      n_per_row,
    int64_t                      global_row0,
    int64_t                      rows_per_expert,
    int64_t                      imatrix_n_experts) {
    const int64_t nb_row = n_per_row / QK_K;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * nb_row) return;

    const int64_t row  = idx / nb_row;
    const int64_t col0 = (idx % nb_row) * QK_K;

    float xbl[QK_K];
    qa_load_block_f32<SrcFmt, QK_K>(src_data, src_scales, row, col0, n_per_row, xbl);

    const float * qw_sb = nullptr;
    if (imatrix) {
        const int64_t exp_idx = min((global_row0 + row) / rows_per_expert, imatrix_n_experts - 1);
        qw_sb = imatrix + exp_idx * n_per_row + col0;
    }

    constexpr int BS = 16;
    const float x_p[3] = { -1.f + QA_IQ1M_DELTA,  QA_IQ1M_DELTA, 1.f + QA_IQ1M_DELTA };
    const float x_m[3] = { -1.f - QA_IQ1M_DELTA, -QA_IQ1M_DELTA, 1.f - QA_IQ1M_DELTA };
    const uint8_t masks[4] = { 0x00u, 0x80u, 0x08u, 0x88u };

    block_iq1_m y;
    memset(&y, 0, sizeof(block_iq1_m));

    float sumx2 = 0.f;
    for (int i = 0; i < QK_K; ++i) sumx2 += xbl[i] * xbl[i];
    const float sigma2 = 2.f * sumx2 / QK_K;

    float scales[QK_K / BS];
    int8_t shifts[QK_K / BS];
    float max_scale = 0.f;

    float weight[BS], svals[BS];
    int sidxs[BS];
    int8_t L[BS];
    uint16_t index[BS / 8];

    const float p2  = x_p[2], m2 = x_m[2];
    const float cp1 = x_p[0] * x_p[0] - x_p[1] * x_p[1];
    const float cp2 = x_p[1] * x_p[1] - x_p[2] * x_p[2];
    const float cm1 = x_m[0] * x_m[0] - x_m[1] * x_m[1];
    const float cm2 = x_m[1] * x_m[1] - x_m[2] * x_m[2];

    for (int ib = 0; ib < QK_K / BS; ++ib) {
        const float * xb = xbl + BS * ib;
        if (qw_sb) {
            for (int i = 0; i < BS; ++i) weight[i] = qw_sb[BS * ib + i] * __fsqrt_rn(sigma2 + xb[i] * xb[i]);
        } else {
            for (int i = 0; i < BS; ++i) weight[i] = xb[i] * xb[i];
        }
        float max_v = fabsf(xb[0]);
        for (int i = 1; i < BS; ++i) max_v = fmaxf(max_v, fabsf(xb[i]));
        if (max_v < QA_EPS_IQ1_M) {
            scales[ib] = 0.f;
            shifts[ib] = 0;
            continue;
        }
        for (int j = 0; j < BS; ++j) {
            svals[j] = xb[j];
            sidxs[j] = j;
        }
        qa_stable_sort_pairs<BS>(svals, sidxs);

        float px[2][BS + 1];
        float pw[2][BS + 1];
        px[0][0] = px[1][0] = 0.f;
        pw[0][0] = pw[1][0] = 0.f;
        for (int j = 0; j < BS; ++j) {
            const int i = sidxs[j];
            const int h = (i < BS / 2) ? 0 : 1;
            px[h][j + 1]     = px[h][j] + weight[i] * xb[i];
            px[1 - h][j + 1] = px[1 - h][j];
            pw[h][j + 1]     = pw[h][j] + weight[i];
            pw[1 - h][j + 1] = pw[1 - h][j];
        }
        const float txs[2] = { px[0][BS], px[1][BS] };
        const float tws[2] = { pw[0][BS], pw[1][BS] };

        float best_score = -3.402823466e+38f;
        float scale = max_v;
        int besti1 = -1, besti2 = -1, best_k = -1;
        for (int i1 = 0; i1 <= BS; ++i1) {
            for (int i2 = i1; i2 <= BS; ++i2) {
                float qx_p[2], qx_m[2], q2_p[2], q2_m[2];
                for (int h = 0; h < 2; ++h) {
                    const float sx = px[h][i1] + px[h][i2];
                    qx_p[h] = txs[h] * p2 - sx;
                    qx_m[h] = txs[h] * m2 - sx;
                    q2_p[h] = tws[h] * p2 * p2 + pw[h][i1] * cp1 + pw[h][i2] * cp2;
                    q2_m[h] = tws[h] * m2 * m2 + pw[h][i1] * cm1 + pw[h][i2] * cm2;
                }
                const float sumqx[4] = { qx_p[0] + qx_p[1], qx_p[0] + qx_m[1], qx_m[0] + qx_p[1], qx_m[0] + qx_m[1] };
                const float sumq2[4] = { q2_p[0] + q2_p[1], q2_p[0] + q2_m[1], q2_m[0] + q2_p[1], q2_m[0] + q2_m[1] };
                for (int k = 0; k < 4; ++k) {
                    if (sumq2[k] > 0.f && sumqx[k] * sumqx[k] > best_score * sumq2[k]) {
                        scale = sumqx[k] / sumq2[k];
                        best_score = scale * sumqx[k];
                        besti1 = i1; besti2 = i2; best_k = k;
                    }
                }
            }
        }
        if (besti1 < 0 || besti2 < 0 || best_k < 0) {
            scales[ib] = 0.f;
            shifts[ib] = 0;
            continue;
        }
        for (int j = 0;      j < besti1; ++j) L[sidxs[j]] = 0;
        for (int j = besti1; j < besti2; ++j) L[sidxs[j]] = 1;
        for (int j = besti2; j < BS;     ++j) L[sidxs[j]] = 2;
        if (scale < 0.f) {
            for (int j = 0; j < BS; ++j) L[j] = (int8_t) (2 - L[j]);
            scale = -scale;
            best_k = 3 - best_k;
        }
        bool all_on_grid = true;
        for (int k = 0; k < BS / 8; ++k) {
            const float * xx = (k == 0) ? (best_k < 2 ? x_p : x_m) : ((best_k % 2 == 0) ? x_p : x_m);
            uint16_t u = 0;
            for (int j = 0; j < 8; ++j) u |= (uint16_t) (((uint16_t) L[8 * k + j]) << (2 * j));
            int gi = kmap[u];
            if (gi < 0) {
                all_on_grid = false;
                const uint16_t * nb = kneighbors - gi - 1;
                gi = qa_iq1_find_best_neighbour2(nb, kgrid, xb + 8 * k, weight + 8 * k, scale, xx, L + 8 * k, QA_NGRID_IQ1S);
            }
            index[k] = (uint16_t) gi;
        }
        if (!all_on_grid) {
            float sumqx_f = 0.f, sumq2_f = 0.f;
            for (int k = 0; k < BS / 8; ++k) {
                const float * xx = (k == 0) ? (best_k < 2 ? x_p : x_m) : ((best_k % 2 == 0) ? x_p : x_m);
                const uint64_t gval = kgrid[index[k]];
                const int8_t * pg = (const int8_t *) &gval;
                for (int j = 0; j < 8; ++j) {
                    const float w = weight[8 * k + j];
                    const float q = xx[(pg[j] - 1) / 2];
                    sumqx_f += w * q * xb[8 * k + j];
                    sumq2_f += w * q * q;
                }
            }
            if (sumqx_f > 0.f && sumq2_f > 0.f) scale = sumqx_f / sumq2_f;
        }
        y.qs[2 * ib + 0] = (uint8_t) (index[0] & 255u);
        y.qs[2 * ib + 1] = (uint8_t) (index[1] & 255u);
        y.qh[ib]         = (uint8_t) ((index[0] >> 8) | ((index[1] >> 8) << 4));
        scales[ib]       = scale;
        shifts[ib]       = (int8_t) best_k;
        if (scale > max_scale) max_scale = scale;
    }

    if (max_scale == 0.f) {
        memcpy(&dst[idx], &y, sizeof(y));
        return;
    }

    uint16_t sc[4] = { 0, 0, 0, 0 };
    float d  = max_scale / 15.f;
    const float id = 1.f / d;
    float sumqx_f = 0.f, sumq2_f = 0.f;
    for (int ib = 0; ib < QK_K / BS; ++ib) {
        int l = qa_nearest_int(0.5f * (id * scales[ib] - 1.f));
        l = max(0, min(7, l));
        sc[ib / 4] |= (uint16_t) (l << (3 * (ib % 4)));
        y.qh[ib]   |= masks[shifts[ib]];
        const float * xb = xbl + BS * ib;
        if (qw_sb) {
            for (int i = 0; i < BS; ++i) weight[i] = qw_sb[BS * ib + i] * __fsqrt_rn(sigma2 + xb[i] * xb[i]);
        } else {
            for (int i = 0; i < BS; ++i) weight[i] = xb[i] * xb[i];
        }
        for (int k = 0; k < BS / 8; ++k) {
            const float * xx = (k == 0) ? (shifts[ib] < 2 ? x_p : x_m) : ((shifts[ib] % 2 == 0) ? x_p : x_m);
            const int gidx = (int) y.qs[2 * ib + k] + (int) ((y.qh[ib] << (8 - 4 * k)) & 0x700);
            const uint64_t gval = kgrid[gidx];
            const int8_t * pg = (const int8_t *) &gval;
            for (int j = 0; j < 8; ++j) {
                const float w = weight[8 * k + j];
                const float q = xx[(pg[j] - 1) / 2] * (float) (2 * l + 1);
                sumqx_f += w * q * xb[8 * k + j];
                sumq2_f += w * q * q;
            }
        }
    }
    if (sumq2_f > 0.f) d = sumqx_f / sumq2_f;
    const uint16_t su16 = __half_as_ushort(qa_f32_to_f16(d * 1.1125f));
    sc[0] |= (uint16_t) ((su16 & 0x000fu) << 12);
    sc[1] |= (uint16_t) ((su16 & 0x00f0u) <<  8);
    sc[2] |= (uint16_t) ((su16 & 0x0f00u) <<  4);
    sc[3] |= (uint16_t) ((su16 & 0xf000u) <<  0);
    memcpy(y.scales, sc, sizeof(sc));
    memcpy(&dst[idx], &y, sizeof(y));
}

template <int SrcFmt>
__global__ void qa_kernel_iq3_xxs(
    const void    * __restrict__ src_data,
    const uint8_t * __restrict__ src_scales,
    block_iq3_xxs * __restrict__ dst,
    const float   * __restrict__ imatrix,
    const uint32_t * __restrict__ kgrid,
    const int32_t  * __restrict__ kmap,
    const uint16_t * __restrict__ kneighbors,
    int64_t                      n_rows,
    int64_t                      n_per_row,
    int64_t                      global_row0,
    int64_t                      rows_per_expert,
    int64_t                      imatrix_n_experts) {
    const int64_t nb_row = n_per_row / QK_K;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * nb_row) return;

    const int64_t row  = idx / nb_row;
    const int64_t col0 = (idx % nb_row) * QK_K;

    float xbl[QK_K];
    qa_load_block_f32<SrcFmt, QK_K>(src_data, src_scales, row, col0, n_per_row, xbl);

    const float * qw_sb = nullptr;
    if (imatrix) {
        const int64_t exp_idx = min((global_row0 + row) / rows_per_expert, imatrix_n_experts - 1);
        qw_sb = imatrix + exp_idx * n_per_row + col0;
    }

    constexpr int kMaxQ = 8;
    block_iq3_xxs y;
    memset(&y, 0, sizeof(block_iq3_xxs));
    y.d = qa_f32_to_f16(0.f);
    uint32_t scales_and_signs[QK_K / 32];
    for (int i = 0; i < QK_K / 32; ++i) scales_and_signs[i] = 0;

    float sumx2 = 0.f;
    for (int i = 0; i < QK_K; ++i) sumx2 += xbl[i] * xbl[i];
    const float sigma2 = 2.f * sumx2 / QK_K;

    float scales[QK_K / 32];
    float max_scale = 0.f;

    float weight[32], waux[32], xval[32];
    int8_t L[32], Laux[32];
    bool is_on_grid[8], is_on_grid_aux[8];
    uint8_t block_signs[4];

    for (int ib = 0; ib < QK_K / 32; ++ib) {
        const float * xb = xbl + 32 * ib;
        if (qw_sb) {
            for (int i = 0; i < 32; ++i) weight[i] = qw_sb[32 * ib + i] * __fsqrt_rn(sigma2 + xb[i] * xb[i]);
        } else {
            for (int i = 0; i < 32; ++i) weight[i] = xb[i] * xb[i];
        }
        for (int i = 0; i < 32; ++i) waux[i] = __fsqrt_rn(weight[i]);
        for (int k = 0; k < 4; ++k) {
            int nflip = 0;
            uint8_t s = 0;
            for (int i = 0; i < 8; ++i) {
                if (xb[8 * k + i] >= 0.f) {
                    xval[8 * k + i] = xb[8 * k + i];
                } else {
                    xval[8 * k + i] = -xb[8 * k + i];
                    ++nflip;
                    s |= (uint8_t) (1u << i);
                }
            }
            if (nflip & 1) {
                int imin = 0;
                float min_v = weight[8 * k + 0] * xb[8 * k + 0] * xb[8 * k + 0];
                for (int i = 1; i < 8; ++i) {
                    const float ax = weight[8 * k + i] * xb[8 * k + i] * xb[8 * k + i];
                    if (ax < min_v) { min_v = ax; imin = i; }
                }
                xval[8 * k + imin] = -xval[8 * k + imin];
                s ^= (uint8_t) (1u << imin);
            }
            block_signs[k] = s & 127u;
        }
        float max_v = xval[0];
        for (int i = 1; i < 32; ++i) max_v = fmaxf(max_v, xval[i]);
        for (int i = 0; i < 32; ++i) L[i] = 0;
        if (max_v < QA_EPS_IQ3_XXS) {
            scales[ib] = 0.f;
            continue;
        }
        float best = 0.f;
        float scale = max_v / (2 * kMaxQ - 1);
        for (int k = 0; k < 8; ++k) is_on_grid[k] = true;
        for (int is = -15; is <= 15; ++is) {
            const float id = (2 * kMaxQ - 1 + is * 0.2f) / max_v;
            const float this_scale = 1.f / id;
            for (int k = 0; k < 8; ++k) {
                uint16_t u = 0;
                for (int i = 0; i < 4; ++i) {
                    int l = qa_nearest_int(0.5f * (id * xval[4 * k + i] - 1.f));
                    l = max(0, min(kMaxQ - 1, l));
                    Laux[4 * k + i] = (int8_t) l;
                    u |= (uint16_t) (l << (3 * i));
                }
                const int gi = kmap[u];
                is_on_grid_aux[k] = (gi >= 0);
                if (gi < 0) {
                    const uint16_t * nb = kneighbors - gi - 1;
                    (void) qa_iq3_find_best_neighbour(nb, kgrid, xval + 4 * k, waux + 4 * k, this_scale, Laux + 4 * k);
                }
            }
            float sumqx = 0.f, sumq2 = 0.f;
            for (int i = 0; i < 32; ++i) {
                const float w = weight[i];
                const float q = (float) (2 * Laux[i] + 1);
                sumqx += w * xval[i] * q;
                sumq2 += w * q * q;
            }
            if (sumq2 > 0.f && sumqx * sumqx > best * sumq2) {
                scale = sumqx / sumq2;
                best  = scale * sumqx;
                for (int i = 0; i < 32; ++i) L[i] = Laux[i];
                for (int k = 0; k < 8;  ++k) is_on_grid[k] = is_on_grid_aux[k];
            }
        }
        int n_not_ongrid = 0;
        for (int k = 0; k < 8; ++k) if (!is_on_grid[k]) ++n_not_ongrid;
        if (n_not_ongrid > 0 && scale > 0.f) {
            const float id = 1.f / scale;
            for (int k = 0; k < 8; ++k) {
                if (is_on_grid[k]) continue;
                uint16_t u = 0;
                for (int i = 0; i < 4; ++i) {
                    int l = qa_nearest_int(0.5f * (id * xval[4 * k + i] - 1.f));
                    l = max(0, min(kMaxQ - 1, l));
                    u |= (uint16_t) (l << (3 * i));
                }
                int gi = kmap[u];
                if (gi < 0) {
                    const uint16_t * nb = kneighbors - gi - 1;
                    gi = qa_iq3_find_best_neighbour(nb, kgrid, xval + 4 * k, waux + 4 * k, scale, L + 4 * k);
                }
                const uint32_t gval = kgrid[gi];
                const int8_t * pg = (const int8_t *) &gval;
                for (int i = 0; i < 4; ++i) L[4 * k + i] = (int8_t) ((pg[i] - 1) / 2);
            }
            float sumqx = 0.f, sumq2 = 0.f;
            for (int i = 0; i < 32; ++i) {
                const float w = weight[i];
                const float q = (float) (2 * L[i] + 1);
                sumqx += w * xval[i] * q;
                sumq2 += w * q * q;
            }
            if (sumq2 > 0.f) scale = sumqx / sumq2;
        }
        if (scale < 0.f) {
            scale = -scale;
            for (int k = 0; k < 4; ++k) block_signs[k] = (~block_signs[k]) & 127u;
        }
        for (int k = 0; k < 8; ++k) {
            uint16_t u = 0;
            for (int i = 0; i < 4; ++i) u |= (uint16_t) (((uint16_t) L[4 * k + i]) << (3 * i));
            y.qs[8 * ib + k] = (uint8_t) kmap[u];
        }
        scales_and_signs[ib] = (uint32_t) block_signs[0]
                             | ((uint32_t) block_signs[1] << 7)
                             | ((uint32_t) block_signs[2] << 14)
                             | ((uint32_t) block_signs[3] << 21);
        scales[ib] = scale;
        if (scale > max_scale) max_scale = scale;
    }

    if (max_scale == 0.f) {
        memset(y.qs, 0, sizeof(y.qs));
        memcpy(&dst[idx], &y, sizeof(y));
        return;
    }

    const float d  = max_scale / 31.f;
    y.d = qa_f32_to_f16(d * 1.0125f);
    const float id = 1.f / d;
    for (int ib = 0; ib < QK_K / 32; ++ib) {
        int l = qa_nearest_int(0.5f * (id * scales[ib] - 1.f));
        l = max(0, min(15, l));
        scales_and_signs[ib] |= ((uint32_t) l << 28);
    }
    memcpy(y.qs + QK_K / 4, scales_and_signs, sizeof(scales_and_signs));
    memcpy(&dst[idx], &y, sizeof(y));
}

template <int SrcFmt>
__global__ void qa_kernel_iq3_s(
    const void    * __restrict__ src_data,
    const uint8_t * __restrict__ src_scales,
    block_iq3_s   * __restrict__ dst,
    const float   * __restrict__ imatrix,
    const uint32_t * __restrict__ kgrid,
    const int32_t  * __restrict__ kmap,
    const uint16_t * __restrict__ kneighbors,
    int64_t                      n_rows,
    int64_t                      n_per_row,
    int64_t                      global_row0,
    int64_t                      rows_per_expert,
    int64_t                      imatrix_n_experts) {
    const int64_t nb_row = n_per_row / QK_K;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * nb_row) return;

    const int64_t row  = idx / nb_row;
    const int64_t col0 = (idx % nb_row) * QK_K;

    float xbl[QK_K];
    qa_load_block_f32<SrcFmt, QK_K>(src_data, src_scales, row, col0, n_per_row, xbl);

    const float * qw_sb = nullptr;
    if (imatrix) {
        const int64_t exp_idx = min((global_row0 + row) / rows_per_expert, imatrix_n_experts - 1);
        qw_sb = imatrix + exp_idx * n_per_row + col0;
    }

    constexpr int kMaxQ = 8;
    constexpr int BS = 32;
    constexpr int BS4 = BS / 4;
    constexpr int BS8 = BS / 8;

    block_iq3_s y;
    memset(&y, 0, sizeof(block_iq3_s));
    y.d = qa_f32_to_f16(0.f);

    float sumx2 = 0.f;
    for (int i = 0; i < QK_K; ++i) sumx2 += xbl[i] * xbl[i];
    const float sigma2 = 2.f * sumx2 / QK_K;

    float scales[QK_K / BS];
    float max_scale = 0.f;

    float weight[BS], waux[BS], xval[BS];
    int8_t L[BS], Laux[BS];
    bool is_on_grid[BS4], is_on_grid_aux[BS4];
    uint8_t block_signs[BS8];

    for (int ib = 0; ib < QK_K / BS; ++ib) {
        const float * xb = xbl + BS * ib;
        if (qw_sb) {
            for (int i = 0; i < BS; ++i) weight[i] = qw_sb[BS * ib + i] * __fsqrt_rn(sigma2 + xb[i] * xb[i]);
        } else {
            for (int i = 0; i < BS; ++i) weight[i] = xb[i] * xb[i];
        }
        for (int i = 0; i < BS; ++i) waux[i] = __fsqrt_rn(weight[i]);
        for (int k = 0; k < BS8; ++k) {
            uint8_t s = 0;
            for (int i = 0; i < 8; ++i) {
                if (xb[8 * k + i] >= 0.f) {
                    xval[8 * k + i] = xb[8 * k + i];
                } else {
                    xval[8 * k + i] = -xb[8 * k + i];
                    s |= (uint8_t) (1u << i);
                }
            }
            block_signs[k] = s;
        }
        float max_v = xval[0];
        for (int i = 1; i < BS; ++i) max_v = fmaxf(max_v, xval[i]);
        for (int i = 0; i < BS; ++i) L[i] = 0;
        if (max_v == 0.f) {
            scales[ib] = 0.f;
            continue;
        }
        float best = 0.f;
        float scale = max_v / (2 * kMaxQ - 1);
        for (int k = 0; k < BS4; ++k) is_on_grid[k] = false;
        for (int is = -9; is <= 9; ++is) {
            const float id = (2 * kMaxQ - 1 + is * 0.2f) / max_v;
            const float this_scale = 1.f / id;
            for (int k = 0; k < BS4; ++k) {
                uint16_t u = 0;
                for (int i = 0; i < 4; ++i) {
                    int l = qa_nearest_int(0.5f * (id * xval[4 * k + i] - 1.f));
                    l = max(0, min(kMaxQ - 1, l));
                    Laux[4 * k + i] = (int8_t) l;
                    u |= (uint16_t) (l << (3 * i));
                }
                const int gi = kmap[u];
                is_on_grid_aux[k] = (gi >= 0);
                if (gi < 0) {
                    const uint16_t * nb = kneighbors - gi - 1;
                    (void) qa_iq3_find_best_neighbour(nb, kgrid, xval + 4 * k, waux + 4 * k, this_scale, Laux + 4 * k);
                }
            }
            float sumqx = 0.f, sumq2 = 0.f;
            for (int i = 0; i < BS; ++i) {
                const float w = weight[i];
                const float q = (float) (2 * Laux[i] + 1);
                sumqx += w * xval[i] * q;
                sumq2 += w * q * q;
            }
            if (sumq2 > 0.f && sumqx * sumqx > best * sumq2) {
                scale = sumqx / sumq2;
                best  = scale * sumqx;
                for (int i = 0; i < BS;  ++i) L[i] = Laux[i];
                for (int k = 0; k < BS4; ++k) is_on_grid[k] = is_on_grid_aux[k];
            }
        }
        int n_not_ongrid = 0;
        for (int k = 0; k < BS4; ++k) if (!is_on_grid[k]) ++n_not_ongrid;
        if (n_not_ongrid > 0 && scale > 0.f) {
            const float id = 1.f / scale;
            for (int k = 0; k < BS4; ++k) {
                uint16_t u = 0;
                for (int i = 0; i < 4; ++i) {
                    int l = qa_nearest_int(0.5f * (id * xval[4 * k + i] - 1.f));
                    l = max(0, min(kMaxQ - 1, l));
                    u |= (uint16_t) (l << (3 * i));
                }
                int gi = kmap[u];
                if (gi < 0) {
                    const uint16_t * nb = kneighbors - gi - 1;
                    gi = qa_iq3_find_best_neighbour(nb, kgrid, xval + 4 * k, waux + 4 * k, scale, L + 4 * k);
                }
                const uint32_t gval = kgrid[gi];
                const int8_t * pg = (const int8_t *) &gval;
                for (int i = 0; i < 4; ++i) L[4 * k + i] = (int8_t) ((pg[i] - 1) / 2);
            }
            float sumqx = 0.f, sumq2 = 0.f;
            for (int i = 0; i < BS; ++i) {
                const float w = weight[i];
                const float q = (float) (2 * L[i] + 1);
                sumqx += w * xval[i] * q;
                sumq2 += w * q * q;
            }
            if (sumq2 > 0.f) scale = sumqx / sumq2;
        }
        if (scale < 0.f) {
            scale = -scale;
            for (int k = 0; k < BS8; ++k) block_signs[k] = (uint8_t) ~block_signs[k];
        }
        for (int k = 0; k < BS4; ++k) {
            uint16_t u = 0;
            for (int i = 0; i < 4; ++i) u |= (uint16_t) (((uint16_t) L[4 * k + i]) << (3 * i));
            const int gi = kmap[u];
            y.qs[ib * BS4 + k] = (uint8_t) (gi & 255);
            y.qh[(ib * BS4 + k) / 8] |= (uint8_t) ((gi >> 8) << ((ib * BS4 + k) % 8));
        }
        for (int k = 0; k < BS8; ++k) y.signs[ib * BS8 + k] = block_signs[k];
        scales[ib] = scale;
        if (scale > max_scale) max_scale = scale;
    }

    if (max_scale == 0.f) {
        memcpy(&dst[idx], &y, sizeof(y));
        return;
    }

    const float d  = max_scale / 31.f;
    y.d = qa_f32_to_f16(d * 1.033f);
    const float id = 1.f / d;
    for (int ib = 0; ib < QK_K / BS; ib += 2) {
        int l1 = qa_nearest_int(0.5f * (id * scales[ib + 0] - 1.f));
        l1 = max(0, min(15, l1));
        int l2 = qa_nearest_int(0.5f * (id * scales[ib + 1] - 1.f));
        l2 = max(0, min(15, l2));
        y.scales[ib / 2] = (uint8_t) (l1 | (l2 << 4));
    }
    memcpy(&dst[idx], &y, sizeof(y));
}

// Per-GPU lazy device cache for IQ1/IQ2/IQ3 tables (6 slots x up to 16 GPUs, ~1-2 MiB per active slot)
std::mutex       g_dev_iq_mu;
qa_iq_dev_tables g_dev_iq_cache[16][6];

int qa_iq_table_slot(int target_type) {
    switch (target_type) {
        case GGML_TYPE_IQ2_XXS: return 0;
        case GGML_TYPE_IQ2_XS:  return 1;
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:   return 2;
        case GGML_TYPE_IQ2_S:   return 3;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 5;
        default:                return -1;
    }
}

bool qa_ensure_dev_iq_tables(int dev_id, int target_type, qa_iq_dev_tables & out) {
    const int slot = qa_iq_table_slot(target_type);
    if (slot < 0) {
        out = {};
        return true;
    }
    if (dev_id < 0 || dev_id >= 16) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g_dev_iq_mu);
    if (g_dev_iq_cache[dev_id][slot].d_grid != nullptr) {
        out = g_dev_iq_cache[dev_id][slot];
        return true;
    }
    if (cudaSetDevice(dev_id) != cudaSuccess) {
        return false;
    }

    void     * d_grid = nullptr;
    int32_t  * d_map  = nullptr;
    uint16_t * d_nb   = nullptr;

    if (slot <= 3) {
        const qa_iq2_host_tables * ht = qa_get_iq2_host_tables(target_type);
        if (!ht) return false;
        if (cudaMalloc(&d_grid, ht->grid.size() * sizeof(uint64_t)) != cudaSuccess ||
            cudaMalloc(&d_map,  ht->map.size()  * sizeof(int32_t))  != cudaSuccess ||
            cudaMalloc(&d_nb,   ht->neighbours.size() * sizeof(uint16_t)) != cudaSuccess ||
            cudaMemcpy(d_grid, ht->grid.data(), ht->grid.size() * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_map,  ht->map.data(),  ht->map.size()  * sizeof(int32_t),  cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_nb,   ht->neighbours.data(), ht->neighbours.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            if (d_grid) cudaFree(d_grid);
            if (d_map)  cudaFree(d_map);
            if (d_nb)   cudaFree(d_nb);
            return false;
        }
    } else {
        const qa_iq3_host_tables * ht = qa_get_iq3_host_tables(target_type);
        if (!ht) return false;
        if (cudaMalloc(&d_grid, ht->grid.size() * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_map,  ht->map.size()  * sizeof(int32_t))  != cudaSuccess ||
            cudaMalloc(&d_nb,   ht->neighbours.size() * sizeof(uint16_t)) != cudaSuccess ||
            cudaMemcpy(d_grid, ht->grid.data(), ht->grid.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_map,  ht->map.data(),  ht->map.size()  * sizeof(int32_t),  cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_nb,   ht->neighbours.data(), ht->neighbours.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            if (d_grid) cudaFree(d_grid);
            if (d_map)  cudaFree(d_map);
            if (d_nb)   cudaFree(d_nb);
            return false;
        }
    }

    g_dev_iq_cache[dev_id][slot] = { d_grid, d_map, d_nb };
    out = g_dev_iq_cache[dev_id][slot];
    return true;
}

// ---------------------------------------------------------------------------
// Kernel dispatch helper
// ---------------------------------------------------------------------------

template <int SrcFmt>
cudaError_t qa_launch_quant_kernel_fmt(
    int                     target_type,
    const void            * d_src,
    const uint8_t         * d_scales,
    void                  * d_dst,
    const float           * d_imat,
    const qa_iq_dev_tables & iq_tbl,
    int64_t                 nr,
    int64_t                 n_per_row,
    int64_t                 global_row0,
    int64_t                 rows_per_expert,
    int64_t                 imatrix_n_experts,
    cudaStream_t            stream) {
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
        case GGML_TYPE_IQ2_XXS: {
            const int64_t total = nr * (n_per_row / QK_K);
            qa_kernel_iq2_xxs<SrcFmt><<<launch_blocks(total), kBlockSize, 0, stream>>>(
                d_src, d_scales, static_cast<block_iq2_xxs *>(d_dst), d_imat,
                static_cast<const uint64_t *>(iq_tbl.d_grid), iq_tbl.d_map, iq_tbl.d_neighbours,
                nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts);
            break;
        }
        case GGML_TYPE_IQ2_XS: {
            const int64_t total = nr * (n_per_row / QK_K);
            qa_kernel_iq2_xs<SrcFmt><<<launch_blocks(total), kBlockSize, 0, stream>>>(
                d_src, d_scales, static_cast<block_iq2_xs *>(d_dst), d_imat,
                static_cast<const uint64_t *>(iq_tbl.d_grid), iq_tbl.d_map, iq_tbl.d_neighbours,
                nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts);
            break;
        }
        case GGML_TYPE_IQ2_S: {
            const int64_t total = nr * (n_per_row / QK_K);
            qa_kernel_iq2_s<SrcFmt><<<launch_blocks(total), kBlockSize, 0, stream>>>(
                d_src, d_scales, static_cast<block_iq2_s *>(d_dst), d_imat,
                static_cast<const uint64_t *>(iq_tbl.d_grid), iq_tbl.d_map, iq_tbl.d_neighbours,
                nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts);
            break;
        }
        case GGML_TYPE_IQ1_S: {
            const int64_t total = nr * (n_per_row / QK_K);
            qa_kernel_iq1_s<SrcFmt><<<launch_blocks(total), kBlockSize, 0, stream>>>(
                d_src, d_scales, static_cast<block_iq1_s *>(d_dst), d_imat,
                static_cast<const uint64_t *>(iq_tbl.d_grid), iq_tbl.d_map, iq_tbl.d_neighbours,
                nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts);
            break;
        }
        case GGML_TYPE_IQ1_M: {
            const int64_t total = nr * (n_per_row / QK_K);
            qa_kernel_iq1_m<SrcFmt><<<launch_blocks(total), kBlockSize, 0, stream>>>(
                d_src, d_scales, static_cast<block_iq1_m *>(d_dst), d_imat,
                static_cast<const uint64_t *>(iq_tbl.d_grid), iq_tbl.d_map, iq_tbl.d_neighbours,
                nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts);
            break;
        }
        case GGML_TYPE_IQ3_XXS: {
            const int64_t total = nr * (n_per_row / QK_K);
            qa_kernel_iq3_xxs<SrcFmt><<<launch_blocks(total), kBlockSize, 0, stream>>>(
                d_src, d_scales, static_cast<block_iq3_xxs *>(d_dst), d_imat,
                static_cast<const uint32_t *>(iq_tbl.d_grid), iq_tbl.d_map, iq_tbl.d_neighbours,
                nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts);
            break;
        }
        case GGML_TYPE_IQ3_S: {
            const int64_t total = nr * (n_per_row / QK_K);
            qa_kernel_iq3_s<SrcFmt><<<launch_blocks(total), kBlockSize, 0, stream>>>(
                d_src, d_scales, static_cast<block_iq3_s *>(d_dst), d_imat,
                static_cast<const uint32_t *>(iq_tbl.d_grid), iq_tbl.d_map, iq_tbl.d_neighbours,
                nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts);
            break;
        }
        default:
            return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t qa_launch_quant_kernel(
    int                     target_type,
    int                     src_fmt,
    const void            * d_src,
    const uint8_t         * d_scales,
    void                  * d_dst,
    const float           * d_imat,
    const qa_iq_dev_tables & iq_tbl,
    int64_t                 nr,
    int64_t                 n_per_row,
    int64_t                 global_row0,
    int64_t                 rows_per_expert,
    int64_t                 imatrix_n_experts,
    cudaStream_t            stream) {
    switch (src_fmt) {
        case QA_CUDA_SRC_F32:
            return qa_launch_quant_kernel_fmt<QA_CUDA_SRC_F32>(
                target_type, d_src, d_scales, d_dst, d_imat, iq_tbl, nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts, stream);
        case QA_CUDA_SRC_BF16:
            return qa_launch_quant_kernel_fmt<QA_CUDA_SRC_BF16>(
                target_type, d_src, d_scales, d_dst, d_imat, iq_tbl, nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts, stream);
        case QA_CUDA_SRC_F16:
            return qa_launch_quant_kernel_fmt<QA_CUDA_SRC_F16>(
                target_type, d_src, d_scales, d_dst, d_imat, iq_tbl, nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts, stream);
        case QA_CUDA_SRC_MXFP8:
            return qa_launch_quant_kernel_fmt<QA_CUDA_SRC_MXFP8>(
                target_type, d_src, d_scales, d_dst, d_imat, iq_tbl, nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts, stream);
        case QA_CUDA_SRC_FP8_BLOCK128:
            return qa_launch_quant_kernel_fmt<QA_CUDA_SRC_FP8_BLOCK128>(
                target_type, d_src, d_scales, d_dst, d_imat, iq_tbl, nr, n_per_row, global_row0, rows_per_expert, imatrix_n_experts, stream);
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
        case QA_CUDA_SRC_F32:          return (size_t) n_per_row * 4u;
        case QA_CUDA_SRC_BF16:         return (size_t) n_per_row * 2u;
        case QA_CUDA_SRC_F16:          return (size_t) n_per_row * 2u;
        case QA_CUDA_SRC_MXFP8:        return (size_t) n_per_row * 1u;
        case QA_CUDA_SRC_FP8_BLOCK128: return (size_t) n_per_row * 1u;
        default:                       return 0;
    }
}

size_t qa_scale_row_bytes(int src_fmt, int64_t n_per_row) {
    if (src_fmt == QA_CUDA_SRC_MXFP8) {
        return (size_t) (n_per_row >> 5);
    }
    if (src_fmt == QA_CUDA_SRC_FP8_BLOCK128) {
        return (size_t) ((n_per_row + 127) >> 7) * sizeof(float);
    }
    return 0u;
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

struct qa_gpu_scratch_pool {
    std::mutex   mu;
    cudaStream_t streams[2]  = { nullptr, nullptr };
    void       * d_src[2]    = { nullptr, nullptr };
    size_t       d_src_cap   = 0;
    uint8_t    * d_scales[2] = { nullptr, nullptr };
    size_t       d_scl_cap   = 0;
    void       * d_dst[2]    = { nullptr, nullptr };
    size_t       d_dst_cap   = 0;
    uint8_t    * h_src[2]    = { nullptr, nullptr };
    size_t       h_src_cap   = 0;
    uint8_t    * h_scales[2] = { nullptr, nullptr };
    size_t       h_scl_cap   = 0;
    uint8_t    * h_dst[2]    = { nullptr, nullptr };
    size_t       h_dst_cap   = 0;
    float      * d_imat      = nullptr;
    size_t       d_imat_cap  = 0;
    // Pooled scratch for GPU-side imatrix activation reductions
    float              * d_im_sq      = nullptr;
    float              * d_im_act     = nullptr;
    size_t               d_im_f32_cap = 0;
    unsigned long long * d_im_cnt     = nullptr;
    size_t               d_im_cnt_cap = 0;
    int32_t            * d_im_ids     = nullptr;
    size_t               d_im_ids_cap = 0;
    bool         pinned_ok   = true;
};

constexpr int QA_MAX_POOLED_GPUS = 16;
qa_gpu_scratch_pool g_qa_pools[QA_MAX_POOLED_GPUS];

bool qa_ensure_dev_buf(void * (&bufs)[2], size_t & cap, size_t need) {
    if (need == 0 || cap >= need) return true;
    for (int s = 0; s < 2; ++s) {
        if (bufs[s]) { cudaFree(bufs[s]); bufs[s] = nullptr; }
    }
    cap = 0;
    for (int s = 0; s < 2; ++s) {
        if (cudaMalloc(&bufs[s], need) != cudaSuccess) {
            for (int k = 0; k < 2; ++k) {
                if (bufs[k]) { cudaFree(bufs[k]); bufs[k] = nullptr; }
            }
            return false;
        }
    }
    cap = need;
    return true;
}

bool qa_ensure_dev_u8(uint8_t * (&bufs)[2], size_t & cap, size_t need) {
    if (need == 0 || cap >= need) return true;
    for (int s = 0; s < 2; ++s) {
        if (bufs[s]) { cudaFree(bufs[s]); bufs[s] = nullptr; }
    }
    cap = 0;
    for (int s = 0; s < 2; ++s) {
        if (cudaMalloc(&bufs[s], need) != cudaSuccess) {
            for (int k = 0; k < 2; ++k) {
                if (bufs[k]) { cudaFree(bufs[k]); bufs[k] = nullptr; }
            }
            return false;
        }
    }
    cap = need;
    return true;
}

bool qa_ensure_pinned_u8(uint8_t * (&bufs)[2], size_t & cap, size_t need) {
    if (need == 0 || cap >= need) return true;
    for (int s = 0; s < 2; ++s) {
        if (bufs[s]) { cudaFreeHost(bufs[s]); bufs[s] = nullptr; }
    }
    cap = 0;
    for (int s = 0; s < 2; ++s) {
        if (cudaHostAlloc(&bufs[s], need, cudaHostAllocDefault) != cudaSuccess) {
            for (int k = 0; k < 2; ++k) {
                if (bufs[k]) { cudaFreeHost(bufs[k]); bufs[k] = nullptr; }
            }
            return false;
        }
    }
    cap = need;
    return true;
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
    if (w.dev_id < 0 || w.dev_id >= QA_MAX_POOLED_GPUS) return false;
    if (cudaSetDevice(w.dev_id) != cudaSuccess) return false;
    (void) cudaDeviceSetCacheConfig(cudaFuncCachePreferL1);

    qa_iq_dev_tables iq_tbl{};
    if (!qa_ensure_dev_iq_tables(w.dev_id, target_type, iq_tbl)) {
        return false;
    }

    const size_t src_rb   = qa_src_row_bytes(src_fmt, n_per_row);
    const size_t scale_rb = qa_scale_row_bytes(src_fmt, n_per_row);
    const size_t dst_rb   = ggml_row_size((ggml_type) target_type, n_per_row);
    const size_t imat_bytes = (imatrix && imatrix_n_experts > 0)
        ? (size_t) imatrix_n_experts * (size_t) n_per_row * sizeof(float)
        : 0u;

    // Cap per-GPU pooled working set to <= 128 MiB (2 slots x <=64 MiB) so streams stay fast
    // and never bloat VRAM on smaller workstation GPUs.
    const size_t max_pool_bytes = std::min<size_t>(w.budget_bytes, 128ull * 1024 * 1024);
    const size_t avail_for_streams = (max_pool_bytes > imat_bytes + 8ull * 1024 * 1024)
        ? (max_pool_bytes - imat_bytes)
        : (w.budget_bytes > imat_bytes + 8ull * 1024 * 1024 ? (w.budget_bytes - imat_bytes) : 0u);
    const size_t per_row_vram = src_rb + scale_rb + dst_rb;
    if (avail_for_streams < 2u * per_row_vram || per_row_vram == 0) {
        return false;
    }

    // 2 double-buffered streams; ~16-32 MiB chunks pipeline H2D/compute/D2H smoothly
    int64_t chunk_rows = (int64_t) (avail_for_streams / (2u * per_row_vram));
    chunk_rows = std::max<int64_t>(1, std::min<int64_t>(chunk_rows, row_count));
    if (chunk_rows > 64) {
        chunk_rows = (chunk_rows / 32) * 32;
    }

    const size_t chunk_src_bytes   = (size_t) chunk_rows * src_rb;
    const size_t chunk_scale_bytes = (size_t) chunk_rows * scale_rb;
    const size_t chunk_dst_bytes   = (size_t) chunk_rows * dst_rb;

    qa_gpu_scratch_pool & pool = g_qa_pools[w.dev_id];
    std::lock_guard<std::mutex> lk(pool.mu);

    for (int s = 0; s < 2; ++s) {
        if (!pool.streams[s]) {
            if (cudaStreamCreateWithFlags(&pool.streams[s], cudaStreamNonBlocking) != cudaSuccess) {
                return false;
            }
        }
    }

    if (imat_bytes > 0) {
        if (pool.d_imat_cap < imat_bytes) {
            if (pool.d_imat) { cudaFree(pool.d_imat); pool.d_imat = nullptr; pool.d_imat_cap = 0; }
            if (cudaMalloc(&pool.d_imat, imat_bytes) != cudaSuccess) {
                return false;
            }
            pool.d_imat_cap = imat_bytes;
        }
        if (cudaMemcpyAsync(pool.d_imat, imatrix, imat_bytes, cudaMemcpyHostToDevice, pool.streams[0]) != cudaSuccess ||
            cudaStreamSynchronize(pool.streams[0]) != cudaSuccess) {
            return false;
        }
    }

    if (!qa_ensure_dev_buf(pool.d_src, pool.d_src_cap, chunk_src_bytes) ||
        !qa_ensure_dev_buf(pool.d_dst, pool.d_dst_cap, chunk_dst_bytes) ||
        (chunk_scale_bytes > 0 && !qa_ensure_dev_u8(pool.d_scales, pool.d_scl_cap, chunk_scale_bytes))) {
        return false;
    }

    bool use_pinned = pool.pinned_ok;
    if (use_pinned) {
        if (!qa_ensure_pinned_u8(pool.h_src, pool.h_src_cap, chunk_src_bytes) ||
            !qa_ensure_pinned_u8(pool.h_dst, pool.h_dst_cap, chunk_dst_bytes) ||
            (chunk_scale_bytes > 0 && !qa_ensure_pinned_u8(pool.h_scales, pool.h_scl_cap, chunk_scale_bytes))) {
            pool.pinned_ok = false;
            use_pinned = false;
        }
    }

    uint8_t * pending_dst[2]   = { nullptr, nullptr };
    size_t    pending_bytes[2] = { 0, 0 };

    auto drain_slot = [&](int s) -> bool {
        if (pending_bytes[s] == 0) return true;
        if (cudaStreamSynchronize(pool.streams[s]) != cudaSuccess) return false;
        if (use_pinned) {
            std::memcpy(pending_dst[s], pool.h_dst[s], pending_bytes[s]);
        }
        pending_dst[s]   = nullptr;
        pending_bytes[s] = 0;
        return true;
    };

    int slot = 0;
    for (int64_t off = 0; off < row_count; off += chunk_rows) {
        if (!drain_slot(slot)) {
            return false;
        }
        const int64_t nr = std::min(chunk_rows, row_count - off);
        const int64_t g_row = row_start + off;
        cudaStream_t st = pool.streams[slot];

        const size_t n_src_b = (size_t) nr * src_rb;
        const size_t n_scl_b = (size_t) nr * scale_rb;
        const size_t n_dst_b = (size_t) nr * dst_rb;

        const void * h_src_ptr = src_base + (size_t) g_row * src_rb;
        const void * h_scl_ptr = scale_base ? (scale_base + (size_t) g_row * scale_rb) : nullptr;
        void       * h_dst_ptr = dst_base + (size_t) g_row * dst_rb;

        if (use_pinned) {
            std::memcpy(pool.h_src[slot], h_src_ptr, n_src_b);
            h_src_ptr = pool.h_src[slot];
            if (n_scl_b > 0) {
                std::memcpy(pool.h_scales[slot], h_scl_ptr, n_scl_b);
                h_scl_ptr = pool.h_scales[slot];
            }
            h_dst_ptr = pool.h_dst[slot];
        }

        if (cudaMemcpyAsync(pool.d_src[slot], h_src_ptr, n_src_b, cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return false;
        }
        if (n_scl_b > 0) {
            if (cudaMemcpyAsync(pool.d_scales[slot], h_scl_ptr, n_scl_b, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                return false;
            }
        }
        if (qa_launch_quant_kernel(target_type, src_fmt, pool.d_src[slot], pool.d_scales[slot], pool.d_dst[slot],
                                   imat_bytes > 0 ? pool.d_imat : nullptr, iq_tbl,
                                   nr, n_per_row, g_row, rows_per_expert, imatrix_n_experts, st) != cudaSuccess) {
            return false;
        }
        if (cudaMemcpyAsync(h_dst_ptr, pool.d_dst[slot], n_dst_b, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            return false;
        }
        pending_dst[slot]   = dst_base + (size_t) g_row * dst_rb;
        pending_bytes[slot] = n_dst_b;
        slot ^= 1;
    }

    if (!drain_slot(0) || !drain_slot(1)) {
        return false;
    }
    return true;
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
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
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
    if (src_fmt == QA_CUDA_SRC_FP8_BLOCK128 && !src_scales) {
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

    const int env_cap_mb        = qa_parse_env_int("QA_CUDA_QUANT_MEM_MB", 0);
    const int explicit_cap_mb   = max_vram_mb > 0 ? max_vram_mb : env_cap_mb;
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
        // Auto-scale CUDA quant scratch cap with available VRAM (1024 MiB on spacious datacenter GPUs,
        // 512 MiB mid-range, 256 MiB tight cards) unless explicitly overridden by caller or QA_CUDA_QUANT_MEM_MB.
        int cap_mb = explicit_cap_mb;
        if (cap_mb <= 0) {
            if (free_b >= 16ull * 1024 * 1024 * 1024) {
                cap_mb = 1024;
            } else if (free_b >= 8ull * 1024 * 1024 * 1024) {
                cap_mb = 512;
            } else {
                cap_mb = 256;
            }
        }
        const size_t cap_bytes = (size_t) std::max(64, cap_mb) * 1024ull * 1024ull;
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

namespace {

__global__ void qa_imatrix_dense_kernel(
    const float * __restrict__ src1,
    int64_t                    ne0,
    int64_t                    n_rows,
    int64_t                    row_stride,
    float       * __restrict__ out_sq,
    float       * __restrict__ out_act) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ne0) return;
    const int64_t tiles = gridDim.y;
    const int64_t rows_per = (n_rows + tiles - 1) / tiles;
    const int64_t r0 = (int64_t) blockIdx.y * rows_per;
    const int64_t r1 = (r0 + rows_per < n_rows) ? (r0 + rows_per) : n_rows;
    float s_sq = 0.0f;
    float s_ac = 0.0f;
    for (int64_t r = r0; r < r1; ++r) {
        const float v = src1[r * row_stride + col];
        s_sq += v * v;
        s_ac += v;
    }
    atomicAdd(&out_sq[col], s_sq);
    atomicAdd(&out_act[col], s_ac);
}

__global__ void qa_imatrix_moe_kernel(
    const float   * __restrict__ src1,
    int64_t                      ne0,
    int64_t                      ne1,
    int64_t                      n_tokens,
    int64_t                      nb1_floats,
    int64_t                      nb2_floats,
    const int32_t * __restrict__ ids,
    int64_t                      n_ids,
    int64_t                      ids_nb1_i32,
    int64_t                      n_experts,
    float         * __restrict__ out_sq,
    float         * __restrict__ out_act,
    unsigned long long * __restrict__ out_cnt) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ne0) return;
    for (int64_t row = (int64_t) blockIdx.y; row < n_tokens; row += (int64_t) gridDim.y) {
        const int32_t * id_row = ids + row * ids_nb1_i32;
        const float   * tok_base = src1 + row * nb2_floats + col;
        for (int64_t idx = 0; idx < n_ids; ++idx) {
            const int32_t ex = id_row[idx];
            if (ex >= 0 && ex < n_experts) {
                if (col == 0) {
                    atomicAdd(&out_cnt[ex], 1ULL);
                }
                const int64_t i11 = (ne1 > 1) ? (idx % ne1) : 0;
                const float v = tok_base[i11 * nb1_floats];
                const int64_t out_off = (int64_t) ex * ne0 + col;
                atomicAdd(&out_sq[out_off], v * v);
                atomicAdd(&out_act[out_off], v);
            }
        }
    }
}

bool qa_ensure_im_f32(qa_gpu_scratch_pool & pool, size_t need_floats) {
    if (pool.d_im_f32_cap >= need_floats) return true;
    if (pool.d_im_sq)  { cudaFree(pool.d_im_sq);  pool.d_im_sq  = nullptr; }
    if (pool.d_im_act) { cudaFree(pool.d_im_act); pool.d_im_act = nullptr; }
    pool.d_im_f32_cap = 0;
    const size_t nbytes = need_floats * sizeof(float);
    if (cudaMalloc(&pool.d_im_sq, nbytes) != cudaSuccess ||
        cudaMalloc(&pool.d_im_act, nbytes) != cudaSuccess) {
        if (pool.d_im_sq)  { cudaFree(pool.d_im_sq);  pool.d_im_sq  = nullptr; }
        if (pool.d_im_act) { cudaFree(pool.d_im_act); pool.d_im_act = nullptr; }
        return false;
    }
    pool.d_im_f32_cap = need_floats;
    return true;
}

} // namespace

extern "C" {

int qa_cuda_imatrix_reduce_dense(
    int           dev_id,
    const float * d_src1,
    int64_t       ne0,
    int64_t       n_rows,
    int64_t       row_stride_floats,
    float       * h_sum_sq_out,
    float       * h_sum_out) {
    if (dev_id < 0 || dev_id >= QA_MAX_POOLED_GPUS || !d_src1 || !h_sum_sq_out || !h_sum_out || ne0 <= 0 || n_rows <= 0) {
        return -1;
    }
    int saved_dev = 0;
    (void) cudaGetDevice(&saved_dev);
    if (cudaSetDevice(dev_id) != cudaSuccess) {
        (void) cudaSetDevice(saved_dev);
        return -1;
    }
    // Ensure ggml backend stream writing d_src1 has completed before reading on our pool stream
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaSetDevice(saved_dev);
        return -1;
    }

    qa_gpu_scratch_pool & pool = g_qa_pools[dev_id];
    std::lock_guard<std::mutex> lk(pool.mu);
    if (!pool.streams[0]) {
        if (cudaStreamCreateWithFlags(&pool.streams[0], cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaSetDevice(saved_dev);
            return -1;
        }
    }
    if (!qa_ensure_im_f32(pool, (size_t) ne0)) {
        (void) cudaSetDevice(saved_dev);
        return -2;
    }

    cudaStream_t st = pool.streams[0];
    const size_t nbytes = (size_t) ne0 * sizeof(float);
    if (cudaMemsetAsync(pool.d_im_sq,  0, nbytes, st) != cudaSuccess ||
        cudaMemsetAsync(pool.d_im_act, 0, nbytes, st) != cudaSuccess) {
        (void) cudaSetDevice(saved_dev);
        return -3;
    }
    const unsigned int bx = 256u;
    const unsigned int gx = (unsigned int) ((ne0 + bx - 1) / bx);
    const unsigned int gy = (unsigned int) std::max<int64_t>(1, std::min<int64_t>(32, (n_rows + 127) / 128));
    qa_imatrix_dense_kernel<<<dim3(gx, gy), bx, 0, st>>>(d_src1, ne0, n_rows, row_stride_floats, pool.d_im_sq, pool.d_im_act);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(h_sum_sq_out, pool.d_im_sq,  nbytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(h_sum_out,    pool.d_im_act, nbytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        (void) cudaSetDevice(saved_dev);
        return -4;
    }
    (void) cudaSetDevice(saved_dev);
    return 0;
}

int qa_cuda_imatrix_reduce_moe(
    int             dev_id,
    const float   * d_src1,
    int64_t         ne0,
    int64_t         ne1,
    int64_t         n_tokens,
    int64_t         nb1_floats,
    int64_t         nb2_floats,
    const int32_t * ids_ptr,
    int             ids_on_device,
    int64_t         n_ids,
    int64_t         ids_nb1_i32,
    int64_t         n_experts,
    float         * h_sum_sq_out,
    float         * h_sum_out,
    int64_t       * h_counts_out) {
    if (dev_id < 0 || dev_id >= QA_MAX_POOLED_GPUS || !d_src1 || !ids_ptr || !h_sum_sq_out || !h_sum_out || !h_counts_out ||
        ne0 <= 0 || ne1 <= 0 || n_tokens <= 0 || n_ids <= 0 || n_experts <= 0) {
        return -1;
    }
    int saved_dev = 0;
    (void) cudaGetDevice(&saved_dev);
    if (cudaSetDevice(dev_id) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaSetDevice(saved_dev);
        return -1;
    }

    qa_gpu_scratch_pool & pool = g_qa_pools[dev_id];
    std::lock_guard<std::mutex> lk(pool.mu);
    if (!pool.streams[0]) {
        if (cudaStreamCreateWithFlags(&pool.streams[0], cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaSetDevice(saved_dev);
            return -1;
        }
    }
    const size_t total_f32 = (size_t) n_experts * (size_t) ne0;
    if (!qa_ensure_im_f32(pool, total_f32)) {
        (void) cudaSetDevice(saved_dev);
        return -2;
    }
    if (pool.d_im_cnt_cap < (size_t) n_experts) {
        if (pool.d_im_cnt) { cudaFree(pool.d_im_cnt); pool.d_im_cnt = nullptr; pool.d_im_cnt_cap = 0; }
        if (cudaMalloc(&pool.d_im_cnt, (size_t) n_experts * sizeof(unsigned long long)) != cudaSuccess) {
            (void) cudaSetDevice(saved_dev);
            return -2;
        }
        pool.d_im_cnt_cap = (size_t) n_experts;
    }

    cudaStream_t st = pool.streams[0];
    const int32_t * d_ids_use = ids_ptr;
    int64_t eff_ids_nb1 = ids_nb1_i32;
    if (!ids_on_device) {
        const size_t need_ids = (size_t) n_tokens * (size_t) ids_nb1_i32;
        if (pool.d_im_ids_cap < need_ids) {
            if (pool.d_im_ids) { cudaFree(pool.d_im_ids); pool.d_im_ids = nullptr; pool.d_im_ids_cap = 0; }
            if (cudaMalloc(&pool.d_im_ids, need_ids * sizeof(int32_t)) != cudaSuccess) {
                (void) cudaSetDevice(saved_dev);
                return -2;
            }
            pool.d_im_ids_cap = need_ids;
        }
        if (cudaMemcpyAsync(pool.d_im_ids, ids_ptr, need_ids * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            (void) cudaSetDevice(saved_dev);
            return -3;
        }
        d_ids_use = pool.d_im_ids;
    }

    const size_t f32_bytes = total_f32 * sizeof(float);
    const size_t cnt_bytes = (size_t) n_experts * sizeof(unsigned long long);
    if (cudaMemsetAsync(pool.d_im_sq,  0, f32_bytes, st) != cudaSuccess ||
        cudaMemsetAsync(pool.d_im_act, 0, f32_bytes, st) != cudaSuccess ||
        cudaMemsetAsync(pool.d_im_cnt, 0, cnt_bytes, st) != cudaSuccess) {
        (void) cudaSetDevice(saved_dev);
        return -3;
    }

    const unsigned int bx = 256u;
    const unsigned int gx = (unsigned int) ((ne0 + bx - 1) / bx);
    const unsigned int gy = (unsigned int) std::max<int64_t>(1, std::min<int64_t>(n_tokens, 512));
    qa_imatrix_moe_kernel<<<dim3(gx, gy), bx, 0, st>>>(
        d_src1, ne0, ne1, n_tokens, nb1_floats, nb2_floats,
        d_ids_use, n_ids, eff_ids_nb1, n_experts,
        pool.d_im_sq, pool.d_im_act, pool.d_im_cnt);

    std::vector<unsigned long long> h_cnt_ull((size_t) n_experts, 0ULL);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(h_sum_sq_out, pool.d_im_sq,  f32_bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(h_sum_out,    pool.d_im_act, f32_bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(h_cnt_ull.data(), pool.d_im_cnt, cnt_bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        (void) cudaSetDevice(saved_dev);
        return -4;
    }
    for (int64_t ex = 0; ex < n_experts; ++ex) {
        h_counts_out[ex] = (int64_t) h_cnt_ull[(size_t) ex];
    }
    (void) cudaSetDevice(saved_dev);
    return 0;
}

} // extern "C"

namespace {

// ---------------------------------------------------------------------------
// GPU-accelerated exact double-accumulated KLD / top1 / top5 / NLL scoring
// ---------------------------------------------------------------------------

__global__ void qa_score_logits_kernel(
    const float    * __restrict__ logits,       // [B, n_vocab]
    const uint16_t * __restrict__ ref_logp,     // [B, n_vocab] IEEE FP16
    const int32_t  * __restrict__ ref_top1_arr, // [B]
    const int32_t  * __restrict__ target_arr,   // [B]
    int                           n_vocab,
    qa_cuda_token_score * __restrict__ out_arr) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const float    * lg = logits   + (size_t) tok * (size_t) n_vocab;
    const uint16_t * rp = ref_logp + (size_t) tok * (size_t) n_vocab;
    const int32_t ref_top1   = ref_top1_arr[tok];
    const int32_t target_tok = target_arr[tok];
    const float   ref_val    = (ref_top1 >= 0 && ref_top1 < n_vocab) ? lg[ref_top1] : -INFINITY;

    __shared__ float   sh_max[256];
    __shared__ int32_t sh_idx[256];
    __shared__ int32_t sh_better[256];
    __shared__ double  sh_sum_exp[256];
    __shared__ double  sh_sum_p_lp[256];
    __shared__ double  sh_sum_p_logit[256];
    __shared__ double  sh_sum_p[256];

    // Pass 1: find max logit, argmax (smallest index on ties), and count strictly > ref_val
    float   local_max = -INFINITY;
    int32_t local_idx = 0;
    int32_t local_bet = 0;
    for (int i = tid; i < n_vocab; i += 256) {
        const float v = lg[i];
        if (v > local_max || (v == local_max && i < local_idx)) {
            local_max = v;
            local_idx = i;
        }
        if (v > ref_val) {
            ++local_bet;
        }
    }
    sh_max[tid]    = local_max;
    sh_idx[tid]    = local_idx;
    sh_better[tid] = local_bet;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float   om = sh_max[tid + s];
            const int32_t oi = sh_idx[tid + s];
            if (om > sh_max[tid] || (om == sh_max[tid] && oi < sh_idx[tid])) {
                sh_max[tid] = om;
                sh_idx[tid] = oi;
            }
            sh_better[tid] += sh_better[tid + s];
        }
        __syncthreads();
    }

    const float   max_v     = sh_max[0];
    const int32_t cand_top1 = sh_idx[0];
    const int32_t better    = sh_better[0];

    // Pass 2: exact double-precision log_z and KLD terms
    double sum_exp     = 0.0;
    double sum_p_lp    = 0.0;
    double sum_p_logit = 0.0;
    double sum_p       = 0.0;
    const double d_max = (double) max_v;
    for (int i = tid; i < n_vocab; i += 256) {
        const double v = (double) lg[i];
        sum_exp += exp(v - d_max);
        const double lp_ref = (double) __half2float(__ushort_as_half(rp[i]));
        const double p_ref  = exp(lp_ref);
        if (p_ref > 1e-12) {
            sum_p_lp    += p_ref * lp_ref;
            sum_p_logit += p_ref * v;
            sum_p       += p_ref;
        }
    }
    sh_sum_exp[tid]     = sum_exp;
    sh_sum_p_lp[tid]    = sum_p_lp;
    sh_sum_p_logit[tid] = sum_p_logit;
    sh_sum_p[tid]       = sum_p;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sh_sum_exp[tid]     += sh_sum_exp[tid + s];
            sh_sum_p_lp[tid]    += sh_sum_p_lp[tid + s];
            sh_sum_p_logit[tid] += sh_sum_p_logit[tid + s];
            sh_sum_p[tid]       += sh_sum_p[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const double log_z = d_max + log(sh_sum_exp[0]);
        const double kld   = sh_sum_p_lp[0] - sh_sum_p_logit[0] + sh_sum_p[0] * log_z;
        qa_cuda_token_score ts;
        ts.kld       = kld > 0.0 ? kld : 0.0;
        ts.top1_miss = (cand_top1 != ref_top1) ? 1 : 0;
        ts.top5_miss = (better >= 5) ? 1 : 0;
        if (target_tok >= 0 && target_tok < n_vocab) {
            ts.ref_nll  = -(double) __half2float(__ushort_as_half(rp[target_tok]));
            ts.cand_nll = -((double) lg[target_tok] - log_z);
            ts.has_nll  = 1;
        } else {
            ts.ref_nll  = 0.0;
            ts.cand_nll = 0.0;
            ts.has_nll  = 0;
        }
        out_arr[tok] = ts;
    }
}

struct qa_score_scratch {
    std::mutex mu;
    int        dev_id    = -1;
    int        cap_toks  = 0;
    int        cap_vocab = 0;
    cudaStream_t streams[2]   = { nullptr, nullptr };
    float    * h_logits[2]    = { nullptr, nullptr };
    uint16_t * h_ref_lp[2]    = { nullptr, nullptr };
    int32_t  * h_meta[2]      = { nullptr, nullptr }; // [2 * cap_toks]
    qa_cuda_token_score * h_out[2] = { nullptr, nullptr };
    float    * d_logits[2]    = { nullptr, nullptr };
    uint16_t * d_ref_lp[2]    = { nullptr, nullptr };
    int32_t  * d_meta[2]      = { nullptr, nullptr };
    qa_cuda_token_score * d_out[2] = { nullptr, nullptr };

    void free_all() {
        if (dev_id >= 0) {
            (void) cudaSetDevice(dev_id);
        }
        for (int s = 0; s < 2; ++s) {
            if (streams[s])  { cudaStreamDestroy(streams[s]); streams[s] = nullptr; }
            if (h_logits[s]) { cudaFreeHost(h_logits[s]);     h_logits[s] = nullptr; }
            if (h_ref_lp[s]) { cudaFreeHost(h_ref_lp[s]);     h_ref_lp[s] = nullptr; }
            if (h_meta[s])   { cudaFreeHost(h_meta[s]);       h_meta[s] = nullptr; }
            if (h_out[s])    { cudaFreeHost(h_out[s]);        h_out[s] = nullptr; }
            if (d_logits[s]) { cudaFree(d_logits[s]);         d_logits[s] = nullptr; }
            if (d_ref_lp[s]) { cudaFree(d_ref_lp[s]);         d_ref_lp[s] = nullptr; }
            if (d_meta[s])   { cudaFree(d_meta[s]);           d_meta[s] = nullptr; }
            if (d_out[s])    { cudaFree(d_out[s]);            d_out[s] = nullptr; }
        }
        cap_toks  = 0;
        cap_vocab = 0;
        dev_id    = -1;
    }

    ~qa_score_scratch() {
        free_all();
    }
};

qa_score_scratch g_qa_score_pool;

} // namespace

extern "C" {

int qa_cuda_score_logits_batch(
    int                      n_tokens,
    int                      n_vocab,
    const float * const    * logits_ptrs,
    const uint16_t * const * ref_logp_ptrs,
    const int32_t          * ref_top1,
    const int32_t          * target_tok,
    qa_cuda_token_score    * out_scores) {
    if (n_tokens <= 0 || n_vocab <= 0 || !logits_ptrs || !ref_logp_ptrs || !ref_top1 || !target_tok || !out_scores) {
        return -1;
    }
    if (qa_cuda_quant_available() <= 0) {
        return -1;
    }

    constexpr int CHUNK_TOKS = 32;
    const int need_toks = n_tokens < CHUNK_TOKS ? n_tokens : CHUNK_TOKS;

    int saved_dev = 0;
    (void) cudaGetDevice(&saved_dev);

    std::lock_guard<std::mutex> lk(g_qa_score_pool.mu);

    // Pick GPU with the most free VRAM when initializing or reallocating
    if (g_qa_score_pool.dev_id < 0 || g_qa_score_pool.cap_vocab < n_vocab || g_qa_score_pool.cap_toks < need_toks) {
        g_qa_score_pool.free_all();
        int n_dev = 0;
        if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
            (void) cudaSetDevice(saved_dev);
            return -1;
        }
        int best_dev = -1;
        size_t best_free = 0;
        for (int d = 0; d < n_dev; ++d) {
            if (cudaSetDevice(d) != cudaSuccess) { continue; }
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb > best_free) {
                best_free = fb;
                best_dev  = d;
            }
        }
        const size_t lg_bytes = (size_t) CHUNK_TOKS * (size_t) n_vocab * sizeof(float);
        const size_t rp_bytes = (size_t) CHUNK_TOKS * (size_t) n_vocab * sizeof(uint16_t);
        const size_t total_vram = 2u * (lg_bytes + rp_bytes + 4096u);
        if (best_dev < 0 || best_free < total_vram + (256ull * 1024 * 1024)) {
            (void) cudaSetDevice(saved_dev);
            return -2;
        }
        if (cudaSetDevice(best_dev) != cudaSuccess) {
            (void) cudaSetDevice(saved_dev);
            return -2;
        }
        g_qa_score_pool.dev_id = best_dev;
        bool ok = true;
        for (int s = 0; s < 2 && ok; ++s) {
            if (cudaStreamCreateWithFlags(&g_qa_score_pool.streams[s], cudaStreamNonBlocking) != cudaSuccess ||
                cudaHostAlloc(&g_qa_score_pool.h_logits[s], lg_bytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&g_qa_score_pool.h_ref_lp[s], rp_bytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&g_qa_score_pool.h_meta[s],   (size_t) (2 * CHUNK_TOKS) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&g_qa_score_pool.h_out[s],    (size_t) CHUNK_TOKS * sizeof(qa_cuda_token_score), cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&g_qa_score_pool.d_logits[s], lg_bytes) != cudaSuccess ||
                cudaMalloc(&g_qa_score_pool.d_ref_lp[s], rp_bytes) != cudaSuccess ||
                cudaMalloc(&g_qa_score_pool.d_meta[s],   (size_t) (2 * CHUNK_TOKS) * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&g_qa_score_pool.d_out[s],    (size_t) CHUNK_TOKS * sizeof(qa_cuda_token_score)) != cudaSuccess) {
                ok = false;
            }
        }
        if (!ok) {
            g_qa_score_pool.free_all();
            (void) cudaSetDevice(saved_dev);
            return -3;
        }
        g_qa_score_pool.cap_toks  = CHUNK_TOKS;
        g_qa_score_pool.cap_vocab = n_vocab;
    } else {
        if (cudaSetDevice(g_qa_score_pool.dev_id) != cudaSuccess) {
            (void) cudaSetDevice(saved_dev);
            return -2;
        }
    }

    int slot_start[2] = { -1, -1 };
    int slot_count[2] = { 0, 0 };
    int cur_slot = 0;

    auto drain_slot = [&](int s) -> bool {
        if (slot_count[s] <= 0) {
            return true;
        }
        if (cudaStreamSynchronize(g_qa_score_pool.streams[s]) != cudaSuccess) {
            return false;
        }
        std::memcpy(out_scores + slot_start[s], g_qa_score_pool.h_out[s],
                    (size_t) slot_count[s] * sizeof(qa_cuda_token_score));
        slot_count[s] = 0;
        slot_start[s] = -1;
        return true;
    };

    const size_t lg_row_b = (size_t) n_vocab * sizeof(float);
    const size_t rp_row_b = (size_t) n_vocab * sizeof(uint16_t);
    bool ok = true;
    for (int t0 = 0; t0 < n_tokens && ok; t0 += CHUNK_TOKS) {
        const int s = cur_slot;
        cur_slot ^= 1;
        if (!drain_slot(s)) {
            ok = false;
            break;
        }
        const int B = (n_tokens - t0) < CHUNK_TOKS ? (n_tokens - t0) : CHUNK_TOKS;
        for (int i = 0; i < B; ++i) {
            std::memcpy(g_qa_score_pool.h_logits[s] + (size_t) i * (size_t) n_vocab, logits_ptrs[t0 + i], lg_row_b);
            std::memcpy(g_qa_score_pool.h_ref_lp[s] + (size_t) i * (size_t) n_vocab, ref_logp_ptrs[t0 + i], rp_row_b);
            g_qa_score_pool.h_meta[s][i]              = ref_top1[t0 + i];
            g_qa_score_pool.h_meta[s][CHUNK_TOKS + i] = target_tok[t0 + i];
        }
        cudaStream_t st = g_qa_score_pool.streams[s];
        if (cudaMemcpyAsync(g_qa_score_pool.d_logits[s], g_qa_score_pool.h_logits[s], (size_t) B * lg_row_b, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(g_qa_score_pool.d_ref_lp[s], g_qa_score_pool.h_ref_lp[s], (size_t) B * rp_row_b, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(g_qa_score_pool.d_meta[s],   g_qa_score_pool.h_meta[s],   (size_t) (2 * CHUNK_TOKS) * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            ok = false;
            break;
        }
        qa_score_logits_kernel<<<(unsigned int) B, 256u, 0, st>>>(
            g_qa_score_pool.d_logits[s],
            g_qa_score_pool.d_ref_lp[s],
            g_qa_score_pool.d_meta[s],
            g_qa_score_pool.d_meta[s] + CHUNK_TOKS,
            n_vocab,
            g_qa_score_pool.d_out[s]);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(g_qa_score_pool.h_out[s], g_qa_score_pool.d_out[s], (size_t) B * sizeof(qa_cuda_token_score), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            ok = false;
            break;
        }
        slot_start[s] = t0;
        slot_count[s] = B;
    }
    if (!drain_slot(0) || !drain_slot(1)) {
        ok = false;
    }
    (void) cudaSetDevice(saved_dev);
    return ok ? 0 : -4;
}

} // extern "C"
