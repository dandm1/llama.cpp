#pragma once

// Composable per-corpus imatrix loader and algebraic blender.
// Because llama-imatrix stores additive activation sums (in_sum2, in_sum, counts),
// separate single-domain .imatrix files can be blended with arbitrary weights in <1s
// with zero additional model forward passes.

#include "imatrix-loader.h"

#include <map>
#include <string>
#include <vector>

struct quant_advisor_imatrix_source {
    std::string label;  // e.g. "poetry", "literature", "code"
    std::string path;   // path to .imatrix GGUF
    double      weight = 1.0;
};

struct quant_advisor_blended_imatrix {
    common_imatrix                imatrix;
    std::map<std::string, double> weights;    // label -> normalized weight
    std::string                   blend_hash; // deterministic FNV-1a hex digest

    // Normalized per-channel importance vector for tensor `name` (empty if absent).
    // For 3D MoE tensors [ne0, ne1, n_expert], returns ne0 * n_expert floats
    // (one ne0-wide slice per expert).
    std::vector<float> importance_for(const std::string & name) const;
};

// parse "label=path[:weight],label2=path2[:weight]" or "path[:weight],..."
std::vector<quant_advisor_imatrix_source> quant_advisor_parse_imatrix_spec(const std::string & spec);

// load and algebraically blend one or more .imatrix GGUFs with per-corpus weights.
// Each source is normalized by its own counts before weighting so a small poetry corpus
// with weight=2.0 isn't drowned out by a huge code corpus with weight=0.5.
bool quant_advisor_blend_imatrix(const std::vector<quant_advisor_imatrix_source> & sources,
                                 quant_advisor_blended_imatrix & out,
                                 std::string & err);

// write a blended imatrix back to standard llama.cpp GGUF format (consumable by llama-quantize)
bool quant_advisor_save_imatrix_gguf(const quant_advisor_blended_imatrix & blended,
                                     const std::string & out_path,
                                     std::string & err);
