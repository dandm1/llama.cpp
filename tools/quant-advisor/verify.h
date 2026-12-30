#pragma once

// Process 4: quant-advisor verify & quant-advisor build
//   - verify: Trust-Region Sequential MILP optimizing on REAL whole-model KLD via in-memory hot-swap,
//             plus budget-neutral whole-model paired swap polish, appending verified records back to sensitivity.json.
//   - build:  Invokes CPU llama-quantize from a verified recipe_<host>.json to emit the final .gguf.

#include "quant_probe.h"
#include "quant_solve.h"
#include "schema.h"

#include <string>
#include <vector>

struct quant_advisor_verify_options {
    std::string inventory_path;
    std::string sensitivity_path;
    std::string hardware_path;
    std::string recipe_in_path;
    std::string recipe_out_path;
    std::string ini_out_path;      // optional: rewrite verified server INI preset alongside recipe_out_path
    std::string work_model_path;
    std::string source_gguf_path;
    std::string ref_model_path;

    std::vector<quant_advisor_imatrix_source> imatrix_sources;
    std::vector<quant_advisor_corpus_file>    corpora;

    quant_advisor_solve_options solve_opts;

    int32_t n_ctx                = 512;
    int32_t n_batch              = 512;
    int32_t n_gpu_layers         = -1;
    llama_split_mode split_mode  = LLAMA_SPLIT_MODE_LAYER;
    int     n_threads            = 0;
    int     n_quant_threads      = 0;
    int     pack_chunks          = 1;
    bool    op_offload           = true;

    int     max_trust_iters      = 3;   // Trust-Region Sequential MILP iterations
    int     initial_trust_radius = 8;   // max group changes K per step
    double  min_accept_rho       = 0.5; // minimum actual/predicted improvement ratio
    int     max_swap_polish      = 8;   // budget-neutral paired whole-model swaps to attempt
    bool    parse_special        = false;
    std::string save_ref_logits_path;
    std::string load_ref_logits_path;
    std::vector<std::string> tensor_buft_overrides;
    quant_advisor_source_options source_opts;
    std::string work_model_type;       // optional zero-disk working anchor type when work_model_path is a safetensors dir
    double      verify_mem_gib = 0.0;  // 0 = auto-detect host free memory; if candidate delta > budget, auto-fallback to section verify
};

struct quant_advisor_verify_result {
    bool                 ok = false;
    std::string          error;
    quant_advisor_recipe recipe;
    double               initial_real_kld = 0.0;
    double               final_real_kld   = 0.0;
    double               interaction_ratio = 1.0; // actual / predicted at start
    int                  trust_iters_accepted = 0;
    int                  swaps_accepted       = 0;
    bool                 used_section_fallback = false;
    int                  sections_verified     = 1;
};

// Partition movable groups into 1 global section when candidate delta fits in `budget_bytes`,
// or automatically into contiguous architectural sections (respecting layer_exec_count boundaries) when oversized.
std::vector<std::vector<size_t>> quant_advisor_partition_verify_sections(
    const quant_advisor_inventory & inv,
    const std::map<std::string, std::string> & work_group_types,
    const std::map<std::string, std::string> & cand_group_types,
    size_t budget_bytes);

quant_advisor_verify_result quant_advisor_verify(const quant_advisor_verify_options & opts);

struct quant_advisor_verify_batch_job {
    std::string label;
    std::string hardware_path;
    std::string recipe_in_path;
    std::string recipe_out_path;
    std::string ini_out_path;
    std::vector<quant_advisor_imatrix_source> imatrix_sources; // empty = inherit base opts
    quant_advisor_solve_options               solve_opts;
    int max_trust_iters      = -1; // <0 = inherit base opts
    int initial_trust_radius = -1; // <0 = inherit base opts
    int max_swap_polish      = -1; // <0 = inherit base opts
};

bool quant_advisor_load_verify_batch_spec(const std::string & json_path,
                                          const quant_advisor_verify_options & base_opts,
                                          std::vector<quant_advisor_verify_batch_job> & jobs_out,
                                          std::string & err);

// Load the working model ONCE and verify all batch jobs back-to-back via incremental hot-swaps,
// re-blending imatrix in RAM between jobs when weights differ.
bool quant_advisor_verify_batch(const quant_advisor_verify_options & base_opts,
                                const std::vector<quant_advisor_verify_batch_job> & jobs,
                                std::vector<quant_advisor_verify_result> & results_out,
                                std::string & err);

struct quant_advisor_build_options {
    std::string recipe_path;
    std::string source_gguf_path; // GGUF file OR Hugging Face safetensors directory!
    std::string imatrix_path;     // optional blended .imatrix GGUF
    std::string output_gguf_path;
    std::string quantize_bin = "llama-quantize";
    int         n_threads    = 0;
    bool        dry_run      = false;
    quant_advisor_source_options source_opts;
};

bool quant_advisor_build(const quant_advisor_build_options & opts, std::string & cmd_out, std::string & err);
