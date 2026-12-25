#pragma once

// Build a quant-invariant inventory.json from any GGUF of a model (BF16, Q8_0, or existing quant).
// Uses GGUF headers (zero weight loading) plus an optional no_alloc graph profile.

#include "schema.h"

#include <string>
#include <vector>

struct quant_advisor_inspect_options {
    std::string model_path;
    int         layer_band_size = 0;    // 0 = per-layer groups, >0 = band inner layers by N
    bool        with_graph      = true; // run no_alloc graph_profile for exact op/activation metadata
    uint32_t    n_batch_pp      = 512;
};

bool quant_advisor_inspect(const quant_advisor_inspect_options & opts,
                           quant_advisor_inventory & out,
                           std::string & err);
