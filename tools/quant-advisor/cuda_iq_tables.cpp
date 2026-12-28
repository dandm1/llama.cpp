#include "cuda_iq_tables.h"

#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml.h"

#include <algorithm>
#include <cstdlib>
#include <mutex>

namespace {

int iq_pair_cmp(const void * left, const void * right) {
    const int * l = (const int *) left;
    const int * r = (const int *) right;
    return l[0] < r[0] ? -1 : l[0] > r[0] ? 1 : l[1] < r[1] ? -1 : l[1] > r[1] ? 1 : 0;
}

// Reconstruct exact packed 16-bit kgrid values from ggml-common.h's dequant tables.
std::vector<uint16_t> extract_iq2_kgrid(int ggml_type_id) {
    std::vector<uint16_t> out;
    if (ggml_type_id == GGML_TYPE_IQ1_S || ggml_type_id == GGML_TYPE_IQ1_M) {
        out.resize(NGRID_IQ1S);
        for (int k = 0; k < NGRID_IQ1S; ++k) {
            const uint64_t g = iq1s_grid[k];
            uint16_t u = 0;
            for (int i = 0; i < 8; ++i) {
                const int8_t b = (int8_t) ((g >> (8 * i)) & 0xFFu);
                const uint16_t l = (uint16_t) (b + 1); // -1 -> 0, 0 -> 1, +1 -> 2
                u |= (uint16_t) (l << (2 * i));
            }
            out[(size_t) k] = u;
        }
        return out;
    }

    const uint64_t * src = nullptr;
    int n = 0;
    if (ggml_type_id == GGML_TYPE_IQ2_XXS) { src = iq2xxs_grid; n = 256; }
    else if (ggml_type_id == GGML_TYPE_IQ2_XS) { src = iq2xs_grid; n = 512; }
    else if (ggml_type_id == GGML_TYPE_IQ2_S)  { src = iq2s_grid;  n = 1024; }
    else { return out; }

    out.resize((size_t) n);
    for (int k = 0; k < n; ++k) {
        const uint64_t g = src[k];
        uint16_t u = 0;
        for (int i = 0; i < 8; ++i) {
            const uint8_t b = (uint8_t) ((g >> (8 * i)) & 0xFFu);
            // 0x08 -> 0, 0x19 -> 1, 0x2b -> 2
            const uint16_t l = (b == 0x08u) ? 0u : (b == 0x19u ? 1u : 2u);
            u |= (uint16_t) (l << (2 * i));
        }
        out[(size_t) k] = u;
    }
    return out;
}

std::vector<uint16_t> extract_iq3_kgrid(int ggml_type_id) {
    const bool is_xxs    = (ggml_type_id == GGML_TYPE_IQ3_XXS);
    const uint32_t * src = is_xxs ? iq3xxs_grid : iq3s_grid;
    const int n          = is_xxs ? 256 : 512;
    std::vector<uint16_t> out((size_t) n);
    for (int k = 0; k < n; ++k) {
        const uint32_t g = src[k];
        uint16_t u = 0;
        for (int i = 0; i < 4; ++i) {
            const uint8_t b = (uint8_t) ((g >> (8 * i)) & 0xFFu);
            // iq3xxs_grid uses {0x04,0x0c,...,0x3e} -> (b >> 3) == 0..7
            // iq3s_grid   uses {0x01,0x03,...,0x0f} -> ((b - 1) >> 1) == 0..7
            const uint16_t l = is_xxs ? (uint16_t) (b >> 3) : (uint16_t) ((b - 1u) >> 1);
            u |= (uint16_t) (l << (3 * i));
        }
        out[(size_t) k] = u;
    }
    return out;
}

qa_iq2_host_tables build_iq2_tables(int ggml_type_id) {
    qa_iq2_host_tables t;
    const std::vector<uint16_t> kgrid = extract_iq2_kgrid(ggml_type_id);
    const int grid_size = (int) kgrid.size();
    if (grid_size == 0) {
        return t;
    }
    const int kmap_size = 43692;
    const int nwant = (ggml_type_id == GGML_TYPE_IQ1_S || ggml_type_id == GGML_TYPE_IQ1_M)
        ? 3
        : (ggml_type_id == GGML_TYPE_IQ2_S ? 1 : 2);

    t.grid.resize((size_t) grid_size, 0);
    for (int k = 0; k < grid_size; ++k) {
        int8_t * pos = (int8_t *) (&t.grid[(size_t) k]);
        for (int i = 0; i < 8; ++i) {
            const int l = (kgrid[(size_t) k] >> (2 * i)) & 0x3;
            pos[i] = (int8_t) (2 * l + 1);
        }
    }

    t.map.assign((size_t) kmap_size, -1);
    for (int i = 0; i < grid_size; ++i) {
        const uint64_t aux64 = t.grid[(size_t) i];
        const uint8_t * aux8 = (const uint8_t *) &aux64;
        uint16_t index = 0;
        for (int k = 0; k < 8; ++k) {
            const uint16_t q = (uint16_t) ((aux8[k] - 1) / 2);
            index |= (uint16_t) (q << (2 * k));
        }
        t.map[(size_t) index] = i;
    }

    std::vector<int> dist2((size_t) (2 * grid_size));
    t.neighbours.reserve((size_t) kmap_size * 8u);
    int8_t pos[8];
    for (int i = 0; i < kmap_size; ++i) {
        if (t.map[(size_t) i] >= 0) {
            continue;
        }
        for (int k = 0; k < 8; ++k) {
            const int l = (i >> (2 * k)) & 0x3;
            pos[k] = (int8_t) (2 * l + 1);
        }
        for (int j = 0; j < grid_size; ++j) {
            const int8_t * pg = (const int8_t *) (&t.grid[(size_t) j]);
            int d2 = 0;
            for (int k = 0; k < 8; ++k) {
                const int df = pg[k] - pos[k];
                d2 += df * df;
            }
            dist2[(size_t) (2 * j + 0)] = d2;
            dist2[(size_t) (2 * j + 1)] = j;
        }
        std::qsort(dist2.data(), (size_t) grid_size, 2 * sizeof(int), iq_pair_cmp);

        const int start_idx = (int) t.neighbours.size();
        t.map[(size_t) i] = -(start_idx + 1);
        t.neighbours.push_back(0); // placeholder for count

        int d2 = dist2[0];
        int n = 0;
        int nhave = 1;
        for (int j = 0; j < grid_size; ++j) {
            if (dist2[(size_t) (2 * j)] > d2) {
                if (nhave == nwant) {
                    break;
                }
                d2 = dist2[(size_t) (2 * j)];
                ++nhave;
            }
            t.neighbours.push_back((uint16_t) dist2[(size_t) (2 * j + 1)]);
            ++n;
        }
        t.neighbours[(size_t) start_idx] = (uint16_t) n;
    }
    return t;
}

qa_iq3_host_tables build_iq3_tables(int ggml_type_id) {
    qa_iq3_host_tables t;
    const std::vector<uint16_t> kgrid = extract_iq3_kgrid(ggml_type_id);
    const int grid_size = (int) kgrid.size();
    const int kmap_size = 4096;
    const int nwant     = (grid_size == 256) ? 2 : 3;

    t.grid.resize((size_t) grid_size, 0);
    for (int k = 0; k < grid_size; ++k) {
        int8_t * pos = (int8_t *) (&t.grid[(size_t) k]);
        for (int i = 0; i < 4; ++i) {
            const int l = (kgrid[(size_t) k] >> (3 * i)) & 0x7;
            pos[i] = (int8_t) (2 * l + 1);
        }
    }

    t.map.assign((size_t) kmap_size, -1);
    for (int i = 0; i < grid_size; ++i) {
        const uint32_t aux32 = t.grid[(size_t) i];
        const uint8_t * aux8 = (const uint8_t *) &aux32;
        uint16_t index = 0;
        for (int k = 0; k < 4; ++k) {
            const uint16_t q = (uint16_t) ((aux8[k] - 1) / 2);
            index |= (uint16_t) (q << (3 * k));
        }
        t.map[(size_t) index] = i;
    }

    std::vector<int> dist2((size_t) (2 * grid_size));
    t.neighbours.reserve((size_t) kmap_size * 12u);
    int8_t pos[4];
    for (int i = 0; i < kmap_size; ++i) {
        if (t.map[(size_t) i] >= 0) {
            continue;
        }
        for (int k = 0; k < 4; ++k) {
            const int l = (i >> (3 * k)) & 0x7;
            pos[k] = (int8_t) (2 * l + 1);
        }
        for (int j = 0; j < grid_size; ++j) {
            const int8_t * pg = (const int8_t *) (&t.grid[(size_t) j]);
            int d2 = 0;
            for (int k = 0; k < 4; ++k) {
                const int df = pg[k] - pos[k];
                d2 += df * df;
            }
            dist2[(size_t) (2 * j + 0)] = d2;
            dist2[(size_t) (2 * j + 1)] = j;
        }
        std::qsort(dist2.data(), (size_t) grid_size, 2 * sizeof(int), iq_pair_cmp);

        const int start_idx = (int) t.neighbours.size();
        t.map[(size_t) i] = -(start_idx + 1);
        t.neighbours.push_back(0);

        int d2 = dist2[0];
        int n = 0;
        int nhave = 1;
        for (int j = 0; j < grid_size; ++j) {
            if (dist2[(size_t) (2 * j)] > d2) {
                if (nhave == nwant) {
                    break;
                }
                d2 = dist2[(size_t) (2 * j)];
                ++nhave;
            }
            t.neighbours.push_back((uint16_t) dist2[(size_t) (2 * j + 1)]);
            ++n;
        }
        t.neighbours[(size_t) start_idx] = (uint16_t) n;
    }
    return t;
}

std::mutex         g_iq_mu;
qa_iq2_host_tables g_iq2_cache[4];
bool               g_iq2_ready[4] = { false, false, false, false };
qa_iq3_host_tables g_iq3_cache[2];
bool               g_iq3_ready[2] = { false, false };

} // namespace

const qa_iq2_host_tables * qa_get_iq2_host_tables(int ggml_type_id) {
    int idx = -1;
    if (ggml_type_id == GGML_TYPE_IQ2_XXS) { idx = 0; }
    else if (ggml_type_id == GGML_TYPE_IQ2_XS) { idx = 1; }
    else if (ggml_type_id == GGML_TYPE_IQ1_S || ggml_type_id == GGML_TYPE_IQ1_M) { idx = 2; }
    else if (ggml_type_id == GGML_TYPE_IQ2_S) { idx = 3; }
    else { return nullptr; }

    std::lock_guard<std::mutex> lk(g_iq_mu);
    if (!g_iq2_ready[idx]) {
        g_iq2_cache[idx] = build_iq2_tables(ggml_type_id);
        g_iq2_ready[idx] = !g_iq2_cache[idx].grid.empty();
    }
    return g_iq2_ready[idx] ? &g_iq2_cache[idx] : nullptr;
}

const qa_iq3_host_tables * qa_get_iq3_host_tables(int ggml_type_id) {
    int idx = -1;
    if (ggml_type_id == GGML_TYPE_IQ3_XXS) { idx = 0; }
    else if (ggml_type_id == GGML_TYPE_IQ3_S) { idx = 1; }
    else { return nullptr; }

    std::lock_guard<std::mutex> lk(g_iq_mu);
    if (!g_iq3_ready[idx]) {
        g_iq3_cache[idx] = build_iq3_tables(ggml_type_id);
        g_iq3_ready[idx] = !g_iq3_cache[idx].grid.empty();
    }
    return g_iq3_ready[idx] ? &g_iq3_cache[idx] : nullptr;
}
