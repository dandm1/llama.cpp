#pragma once

// Host-side builder for exact ggml-quants.c IQ1/IQ2/IQ3 grid, map, and neighbour tables,
// reconstructed directly from ggml-common.h's canonical grid arrays (zero core ggml/ edits).

#include <cstdint>
#include <vector>

struct qa_iq2_host_tables {
    std::vector<uint64_t> grid;
    std::vector<int32_t>  map;
    std::vector<uint16_t> neighbours;
};

struct qa_iq3_host_tables {
    std::vector<uint32_t> grid;
    std::vector<int32_t>  map;
    std::vector<uint16_t> neighbours;
};

// Returns cached host tables for GGML_TYPE_IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, or IQ1_M (nullptr on error).
const qa_iq2_host_tables * qa_get_iq2_host_tables(int ggml_type_id);

// Returns cached host tables for GGML_TYPE_IQ3_XXS (grid_size=256) or GGML_TYPE_IQ3_S (grid_size=512).
const qa_iq3_host_tables * qa_get_iq3_host_tables(int ggml_type_id);
