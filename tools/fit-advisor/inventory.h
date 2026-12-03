#pragma once

// model inventory: what tensors the loaded models contain and how they group into layers
// read from the GGUF metadata only, no llama_model is constructed
//
// a deployment can load more than one model on the same devices (the main model, a separate MTP draft model, ...):
// each is a component, and the inventory holds the tensors of all of them so that one placement covers them all.
// layer indices are shared: a separate MTP model's block sits at the index it has in the main model (blk.n_layer)

#include "ggml.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

enum fit_advisor_tensor_kind {
    FIT_ADVISOR_TENSOR_ATTN,        // attention weights of a layer
    FIT_ADVISOR_TENSOR_FFN,         // dense FFN weights of a layer (incl. shared experts)
    FIT_ADVISOR_TENSOR_FFN_EXPS,    // MoE expert weights of a layer
    FIT_ADVISOR_TENSOR_LAYER_OTHER, // norms, biases, recurrent state and anything else inside a layer
    FIT_ADVISOR_TENSOR_TOKEN_EMBD,  // token_embd.weight
    FIT_ADVISOR_TENSOR_OUTPUT,      // output.weight
    FIT_ADVISOR_TENSOR_GLOBAL,      // everything else outside the layers (output_norm, rope_freqs, ...)
};

const char * fit_advisor_tensor_kind_name(fit_advisor_tensor_kind kind);

enum fit_advisor_component_role {
    FIT_ADVISOR_COMPONENT_MODEL,     // the main model (always component 0)
    FIT_ADVISOR_COMPONENT_DRAFT_MTP, // an MTP-only GGUF loaded as the draft model (-md): its own weights, head included
};

struct fit_advisor_component {
    fit_advisor_component_role role = FIT_ADVISOR_COMPONENT_MODEL;
    std::vector<std::string>   paths; // the files it loads from
    std::string                arch;
};

struct fit_advisor_tensor {
    std::string             name;
    ggml_type               type;
    size_t                  nbytes;
    int32_t                 layer; // -1 when the tensor is not part of a layer
    fit_advisor_tensor_kind kind;
    uint32_t                component = 0; // index into fit_advisor_inventory::components
};

struct fit_advisor_layer {
    size_t attn     = 0;
    size_t ffn      = 0;
    size_t ffn_exps = 0;
    size_t other    = 0;

    size_t total() const { return attn + ffn + ffn_exps + other; }
    size_t dense() const { return attn + ffn + other; } // everything except MoE experts
};

struct fit_advisor_inventory {
    std::string path;
    std::string arch;

    uint32_t n_layer       = 0; // regular transformer layers
    uint32_t n_layer_nextn = 0; // MTP layers stored after the regular ones (blk.n_layer, ...)
    uint32_t n_expert      = 0;
    uint32_t n_expert_used = 0; // experts read per token, 0 for dense models
    uint32_t n_ff_exp      = 0; // feed-forward width of one expert, 0 for dense models
    uint32_t n_ctx_train   = 0;
    uint32_t n_split       = 1; // number of GGUF shards

    // attention geometry, for sizing the attention measurements
    uint32_t n_embd    = 0;
    uint32_t n_embd_out = 0; // width of the hidden state the head reads, the MTP state rows are this wide
    uint32_t n_head    = 0;
    uint32_t n_head_kv = 0;
    uint32_t head_size = 0;   // K width per head as attention sees it (MLA: kv_lora_rank + rope dims)
    uint32_t head_size_v = 0; // V width per head (MLA: kv_lora_rank), equal to head_size otherwise
    bool     is_mla = false;  // one latent KV head shared by all query heads

    std::map<ggml_type, size_t> bytes_by_type; // over all tensors

    std::vector<fit_advisor_component> components; // [0] is the main model
    std::vector<fit_advisor_tensor>    tensors;    // of every component
    std::vector<fit_advisor_layer>  layers; // n_layer + n_layer_nextn entries

    size_t token_embd = 0;
    size_t output     = 0;
    size_t global     = 0;
    size_t total      = 0;

    bool is_moe() const { return n_expert > 0; }

    // the component that holds the MTP draft weights when they ship in their own file, -1 when there is none
    int draft_component() const {
        for (size_t c = 0; c < components.size(); c++) {
            if (components[c].role == FIT_ADVISOR_COMPONENT_DRAFT_MTP) {
                return (int) c;
            }
        }
        return -1;
    }

    // the tensor runs in the MTP draft graph: an MTP layer of the main model, or any tensor of a separate draft model
    bool is_draft(size_t i) const {
        const auto & t = tensors[i];
        return t.layer >= (int32_t) n_layer || (t.component < components.size() && components[t.component].role == FIT_ADVISOR_COMPONENT_DRAFT_MTP);
    }

    // the layer whose device a tensor follows unless placed explicitly: its own layer; the output layer (n_layer_all)
    // for the main model's tensors outside the layers; the first MTP layer for a separate draft model's head and norm
    uint32_t home_layer(size_t i) const {
        const auto & t = tensors[i];
        if (t.layer >= 0) {
            return (uint32_t) t.layer;
        }
        return is_draft(i) ? n_layer : n_layer + n_layer_nextn;
    }

    // the metadata may declare MTP layers whose weights ship in a separate MTP-only GGUF (a trunk-only file)
    bool has_nextn_weights() const {
        for (uint32_t il = n_layer; il < layers.size(); il++) {
            if (layers[il].total() > 0) {
                return true;
            }
        }
        return false;
    }

    // bytes of a given kind across the layers [il_begin, il_end)
    size_t layer_bytes(uint32_t il_begin, uint32_t il_end, fit_advisor_tensor_kind kind) const;

    // tensor types that account for at least min_share of all bytes, largest first
    std::vector<ggml_type> weight_types(double min_share) const;

    // types used by any tensor of at least min_bytes, largest first: what has to be measured to price every layer
    // norms and biases fall under the threshold
    std::vector<ggml_type> matmul_types(size_t min_bytes) const;

    // fraction of the expert bytes read per token, 1 for dense models
    double expert_active_fraction() const { return n_expert > 0 && n_expert_used > 0 ? (double) n_expert_used / n_expert : 1.0; }
};

// the model's main file and its extra --shard files (e.g. an MTP-only GGUF); throws std::runtime_error on failure
fit_advisor_inventory fit_advisor_inventory_load(const std::vector<std::string> & paths);

// add a separate MTP draft model (an MTP-only GGUF of the same architecture, given with -md) as a component.
// false with reason set when the file is not one: another architecture, trunk weights, or no MTP layer
bool fit_advisor_inventory_add_draft(fit_advisor_inventory & inv, const std::vector<std::string> & paths, std::string & reason);

// log a summary at info level
void fit_advisor_inventory_print(const fit_advisor_inventory & inv);
