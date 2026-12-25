#pragma once

// Process 1: quant-advisor profile + reusable multi-corpus whole-model logit evaluator.
// Computes exact mean_kld, p95_kld, max_kld, top1_drop, top5_drop across separate named corpora
// (poetry, literature, dialogue, reasoning, code, long_ctx) against saved reference logits.

#include "imatrix_blend.h"
#include "llama.h"
#include "schema.h"
#include "swapper.h"

#include <map>
#include <string>
#include <vector>

struct quant_advisor_corpus_file {
    std::string label; // e.g. "poetry", "literature", "code"
    std::string path;  // text file path
    int         n_chunks = 4;
};

// parse "poetry=poetry.txt,literature=lit.txt,code=code.txt"
std::vector<quant_advisor_corpus_file> quant_advisor_parse_corpora(const std::string & spec, int default_chunks = 4);

// Reference log-probabilities for one named corpus (stored compactly in FP16 + reference top-1 IDs)
struct quant_advisor_ref_corpus {
    std::string              label;
    int32_t                  n_ctx     = 512;
    int32_t                  n_chunks  = 0;
    int32_t                  first_tok = 256;
    int32_t                  n_scored  = 0;
    int32_t                  n_vocab   = 0;
    std::vector<llama_token> tokens;
    std::vector<uint16_t>    base_logp; // [n_chunks * n_scored * n_vocab] FP16 log-softmax
    std::vector<int32_t>     ref_top1;  // [n_chunks * n_scored] argmax token id of reference model
};

// Reusable whole-model evaluator shared by `profile` and `verify` (Trust-Region + Swap Polish)
struct quant_advisor_eval_session {
    llama_model *                      model     = nullptr;
    llama_context *                    ctx       = nullptr;
    llama_context_params               cparams   = {};
    quant_advisor_source_index         source;
    quant_advisor_blended_imatrix      imatrix;
    bool                               has_imatrix = false;
    std::vector<quant_advisor_ref_corpus> ref_corpora;
    int                                n_threads = 0;

    ~quant_advisor_eval_session();

    // Load working model, index source GGUF, optionally blend imatrix, and compute/load reference logits.
    // If ref_model_path != work_model_path, reference logits are computed on ref_model_path first (then freed),
    // then work_model_path is loaded for fast in-RAM+VRAM probing.
    bool init(const std::string & work_model_path,
              const std::string & source_gguf_path,
              const std::string & ref_model_path,
              const std::vector<quant_advisor_imatrix_source> & imatrix_sources,
              const std::vector<quant_advisor_corpus_file> & corpora,
              int32_t n_ctx,
              int32_t n_batch,
              int32_t n_gpu_layers,
              int     n_threads_in,
              std::string & err,
              const quant_advisor_source_options & source_opts = {});

    // Evaluate the currently loaded model (no swaps) against the reference logits
    bool evaluate_current(quant_advisor_metrics & out, std::string & err);

    // Hot-swap a map of (tensor_name -> ggml_type), evaluate real whole-model metrics, then restore.
    bool evaluate_overrides(const std::map<std::string, ggml_type> & overrides,
                            quant_advisor_metrics & out,
                            std::string & err);

    // Re-create llama_context (fast, <1s) after a Path B tensor type change or KV type change
    bool rebuild_context(ggml_type type_k, ggml_type type_v, std::string & err);
};

struct quant_advisor_profile_options {
    std::string inventory_path;
    std::string work_model_path;   // loaded anchor model (BF16/F16 for Qwen 27B, or ~290 GB base for GLM-5.2)
    std::string source_gguf_path;  // high-precision source GGUF on disk (BF16 or Q8_0) for re-quantizing groups
    std::string ref_model_path;    // reference model for baseline logits (empty = same as source_gguf_path)
    std::string sensitivity_path;  // output sensitivity.json (appended if already exists!)
    std::string anchor_name;       // e.g. "anchor_3.1bpw"
    std::vector<quant_advisor_imatrix_source> imatrix_sources;
    std::vector<quant_advisor_corpus_file>    corpora;
    std::vector<ggml_type>                    ladder; // empty = v1 11-type ladder
    int32_t n_ctx         = 512;
    int32_t n_batch       = 512;
    int32_t n_gpu_layers  = -1;
    int     n_threads     = 0;
    bool    probe_kv      = true;
    int32_t kv_eval_ctx   = 4096;
    bool    mse_only      = false; // Tier-0 CPU imatrix-MSE only (fast dry run, zero inference)
    bool    skip_mse      = false; // skip Tier-0 MSE and run direct GPU KLD probing only
    quant_advisor_source_options source_opts;
};

bool quant_advisor_profile(const quant_advisor_profile_options & opts,
                           quant_advisor_sensitivity & out,
                           std::string & err);
