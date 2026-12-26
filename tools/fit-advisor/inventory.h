#pragma once

// model inventory: what tensors the loaded models contain and how they group into layers
// read from the GGUF metadata only, no llama_model is constructed
//
// a deployment can load more than one model on the same devices (the main model, a draft model, ...):
// each is a component, and the inventory holds the tensors of all of them so that one placement covers them all.
// a component keeps its own architecture and block numbering; a tensor's layer is an index into the inventory's
// layers: the main model's blocks, its output layer's slot, then the blocks of a draft model of another architecture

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

// the role says how the server runs the component, not how its file is laid out
enum fit_advisor_component_role {
    FIT_ADVISOR_COMPONENT_MODEL,           // the main model (always component 0)
    FIT_ADVISOR_COMPONENT_DRAFT_MTP_TAIL,  // an MTP-only GGUF of the main model's architecture (-md): the blocks after its trunk, own head and KV cache
    FIT_ADVISOR_COMPONENT_DRAFT_SHARED_KV, // a draft model of its own architecture that attends over the target's KV cache (gemma4-assistant)
    FIT_ADVISOR_COMPONENT_DRAFT_HIDDEN,    // a draft decoder fed the target's hidden rows, own KV cache, one decode per draft token (eagle3)
    FIT_ADVISOR_COMPONENT_DRAFT_BLOCK,     // like DRAFT_HIDDEN, but one decode drafts a whole block of tokens (the dflash family)
    FIT_ADVISOR_COMPONENT_DRAFT_STANDALONE, // a whole model with a compatible vocabulary: it decodes everything the target does (draft-simple)
};

struct fit_advisor_component {
    fit_advisor_component_role role = FIT_ADVISOR_COMPONENT_MODEL;
    std::vector<std::string>   paths; // the files it loads from
    std::string                arch;
    uint32_t                   n_layer      = 0; // blocks with weights in its files
    int32_t                    layer_offset = 0; // inventory layer index of a block minus its number in the tensor names
    // a draft model:
    std::string                spec_type;            // the --spec-type that runs it
    double                     kv_share     = 0;     // its share of the KV cache bytes of both contexts, 0 without a cache of its own
    uint32_t                   depth_max    = 0;     // longest draft it yields, 0 when there is no limit
    bool                       borrows_head = false; // no output.weight of its own: its graph multiplies by the target's
};

struct fit_advisor_tensor {
    std::string             name;
    ggml_type               type;
    size_t                  nbytes;
    int32_t                 layer; // index into fit_advisor_inventory::layers, -1 when the tensor is not part of a layer
    fit_advisor_tensor_kind kind;
    uint32_t                component = 0; // index into fit_advisor_inventory::components
};

struct fit_advisor_layer {
    size_t   attn       = 0;
    size_t   ffn        = 0;
    size_t   ffn_exps   = 0;
    size_t   other      = 0;
    uint32_t exec_count = 1; // forward-pass executions per token (>1 for shared Loop Transformer blocks)

    size_t total() const { return attn + ffn + ffn_exps + other; }
    size_t dense() const { return attn + ffn + other; } // everything except MoE experts
};

struct fit_advisor_inventory {
    std::string path;
    std::string arch;

    uint32_t n_layer       = 0; // regular transformer layers
    uint32_t n_layer_nextn = 0;
    uint32_t loop_start    = 0;
    uint32_t loop_end      = 0;
    uint32_t loop_count    = 1; // MTP layers stored after the regular ones (blk.n_layer, ...)
    uint32_t n_expert      = 0;
    uint32_t n_expert_used = 0; // experts read per token, 0 for dense models
    uint32_t n_ff_exp      = 0; // feed-forward width of one expert, 0 for dense models
    uint32_t n_ctx_train   = 0;
    uint32_t n_split       = 1; // number of GGUF shards

    // a draft model's description of the target it was made for, 0 when the metadata has none
    uint32_t n_embd_target    = 0; // width of the target's hidden state
    uint32_t target_layer_max = 0; // the last target layer whose input it reads
    uint32_t block_size       = 0; // tokens per draft block, anchor included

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
    // n_layer + n_layer_nextn entries; with a draft model of another architecture an empty entry for the output
    // layer's slot and that model's blocks follow
    std::vector<fit_advisor_layer>  layers;

    size_t token_embd = 0;
    size_t output     = 0;
    size_t global     = 0;
    size_t total      = 0;

    bool is_moe() const { return n_expert > 0; }

    // the component that holds the draft weights when they ship in their own file, -1 when there is none
    int draft_component() const {
        for (size_t c = 0; c < components.size(); c++) {
            if (components[c].role != FIT_ADVISOR_COMPONENT_MODEL) {
                return (int) c;
            }
        }
        return -1;
    }

    // the draft model attends over the target's KV cache: no cache of its own, and it does not decode the prompt
    bool draft_shares_kv() const {
        const int dc = draft_component();
        return dc >= 0 && components[dc].role == FIT_ADVISOR_COMPONENT_DRAFT_SHARED_KV;
    }

    // the draft layers: the MTP blocks after the trunk (in the main file or in an MTP-only GGUF), or the blocks of a
    // draft model of another architecture, which sit after the output layer's slot
    uint32_t draft_layer_begin() const {
        const int dc = draft_component();
        return dc >= 0 && components[dc].role != FIT_ADVISOR_COMPONENT_DRAFT_MTP_TAIL ? n_layer + n_layer_nextn + 1 : n_layer;
    }
    uint32_t n_layer_draft() const {
        const int dc = draft_component();
        return dc >= 0 && components[dc].role != FIT_ADVISOR_COMPONENT_DRAFT_MTP_TAIL ? components[dc].n_layer : n_layer_nextn;
    }
    bool is_draft_layer(uint32_t il) const {
        return il >= draft_layer_begin() && il < draft_layer_begin() + n_layer_draft();
    }

    // how the server runs the draft, by its role. the model's own MTP layers behave like an MTP-only GGUF's
    fit_advisor_component_role draft_role() const {
        const int dc = draft_component();
        return dc >= 0 ? components[dc].role : FIT_ADVISOR_COMPONENT_DRAFT_MTP_TAIL;
    }
    // "draft-mtp", "draft-simple", ...
    std::string draft_spec_type() const {
        const int dc = draft_component();
        return dc >= 0 ? components[dc].spec_type : "draft-mtp";
    }
    // the draft context decodes every batch the target does, the verification rows included, through its whole graph
    // (the MTP layers follow as well, but on the hidden rows alone: that is timed by a validation, not priced)
    bool draft_follows_target() const {
        const fit_advisor_component_role r = draft_role();
        return r == FIT_ADVISOR_COMPONENT_DRAFT_HIDDEN || r == FIT_ADVISOR_COMPONENT_DRAFT_BLOCK || r == FIT_ADVISOR_COMPONENT_DRAFT_STANDALONE;
    }
    // one decode of the draft context yields every draft token of a step, instead of one decode per token
    bool draft_is_block() const { return draft_role() == FIT_ADVISOR_COMPONENT_DRAFT_BLOCK; }
    // every draft position is as likely to be accepted as the first: a whole model continues its own output as it
    // was trained to. an eagle3 draft does not: on Qwen3-4B the acceptance fell from 0.54 at the first position to
    // about 0.35 at each later one
    bool draft_keeps_accuracy() const { return draft_role() == FIT_ADVISOR_COMPONENT_DRAFT_STANDALONE; }
    uint32_t draft_depth_max() const {
        const int dc = draft_component();
        return dc >= 0 ? components[dc].depth_max : 0;
    }
    bool draft_borrows_head() const {
        const int dc = draft_component();
        return dc >= 0 && components[dc].borrows_head;
    }
    // the draft context's share of the KV cache bytes
    double draft_kv_share() const {
        const int dc = draft_component();
        if (dc >= 0 && components[dc].role != FIT_ADVISOR_COMPONENT_DRAFT_MTP_TAIL) {
            return components[dc].kv_share;
        }
        const uint32_t n_layer_all = n_layer + n_layer_nextn;
        return n_layer_all > 0 ? (double) n_layer_nextn / n_layer_all : 0.0;
    }

    // a layer as its model numbers it: "12", or "draft 0" for a block of a draft model of another architecture
    std::string layer_label(uint32_t il) const {
        const int dc = draft_component();
        if (dc >= 0 && components[dc].layer_offset != 0 && is_draft_layer(il)) {
            return "draft " + std::to_string((int32_t) il - components[dc].layer_offset);
        }
        return std::to_string(il);
    }

    // the tensor runs in the draft graph: a draft layer's, or any tensor of a separate draft model
    bool is_draft(size_t i) const {
        const auto & t = tensors[i];
        return (t.layer >= 0 && is_draft_layer((uint32_t) t.layer)) || (t.component > 0 && t.component < components.size());
    }

    // the layer whose device a tensor follows unless placed explicitly: its own layer; the output layer (n_layer_all)
    // for the main model's tensors outside the layers; the first draft layer for a separate draft model's head and norm
    uint32_t home_layer(size_t i) const {
        const auto & t = tensors[i];
        if (t.layer >= 0) {
            return (uint32_t) t.layer;
        }
        return is_draft(i) ? draft_layer_begin() : n_layer + n_layer_nextn;
    }

    // the metadata may declare MTP layers whose weights ship in a separate MTP-only GGUF (a trunk-only file)
    bool has_nextn_weights() const {
        for (uint32_t il = n_layer; il < n_layer + n_layer_nextn && il < layers.size(); il++) {
            if (layers[il].total() > 0) {
                return true;
            }
        }
        return false;
    }

    // a model without output.weight uses its token embedding as the head, and the loader keeps a second copy of it
    // on the output layer's device (a draft model's own device): the bytes of that copy, 0 when the head is not tied
    size_t tied_head_bytes(uint32_t component) const;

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

// add a separate draft model (-md) as a component, with the role its architecture gives it: an MTP-only GGUF of the
// main model's architecture, a gemma4-assistant, an eagle3 or dflash draft, or a whole model for draft-simple. false
// with reason set when the file cannot draft for this model
bool fit_advisor_inventory_add_draft(fit_advisor_inventory & inv, const std::vector<std::string> & paths, std::string & reason);

// log a summary at info level
void fit_advisor_inventory_print(const fit_advisor_inventory & inv);
