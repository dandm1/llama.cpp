#pragma once

// Process 2: quant-advisor bench
// Microbenchmarks a target machine's GPUs + CPU across the full candidate quant ladder
// (including narrow verify batch widths 2, 4, 6, 8) and exports portable hardware_<host>.json.
// Requires ZERO model weights on the target machine — only optional 50 KB inventory.json for
// model-specific MoE / MLA geometries.

#include "schema.h"

#include <string>
#include <vector>

struct quant_advisor_bench_options {
    std::string            inventory_path; // optional: adds model-specific MoE/MLA geometry probes
    std::string            cache_path;     // existing hardware_<host>.json or measurements cache (incremental!)
    std::string            out_path;       // output hardware_<host>.json
    std::string            hostname;       // override detected hostname if non-empty
    std::vector<ggml_type> ladder;         // empty = default v1 11-type ladder
    std::vector<ggml_type> kv_types   = { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 };
    std::vector<int>       batches    = { 1, 2, 4, 6, 8, 16, 64 };
    int                    n_batch_pp = 512;
    int                    n_threads  = 0;
    bool                   force      = false;
    bool                   verbose    = false;
};

bool quant_advisor_bench(const quant_advisor_bench_options & opts,
                         quant_advisor_hardware & out,
                         std::string & err);
