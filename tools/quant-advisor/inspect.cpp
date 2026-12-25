#include "inspect.h"

#include "common.h"
#include "gguf.h"
#include "inventory.h"
#include "llama-ext.h"
#include "llama.h"
#include "probe.h"

#include <algorithm>
#include <filesystem>
#include <map>

namespace {

std::vector<std::string> expand_split_paths(const std::string & first_path, std::string & err) {
    const gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * ctx = gguf_init_from_file(first_path.c_str(), gp);
    if (!ctx) {
        err = "failed to open GGUF header: " + first_path;
        return {};
    }
    const int64_t split_key = gguf_find_key(ctx, "split.count");
    const int n_split = (split_key >= 0 && gguf_get_kv_type(ctx, split_key) == GGUF_TYPE_UINT16)
        ? (int) gguf_get_val_u16(ctx, split_key)
        : 1;
    gguf_free(ctx);

    if (n_split <= 1) {
        return { first_path };
    }
    std::vector<char> prefix(first_path.size() + 1);
    if (!llama_split_prefix(prefix.data(), prefix.size(), first_path.c_str(), 0, n_split)) {
        err = first_path + " is not the first of " + std::to_string(n_split) + " split shards";
        return {};
    }
    std::vector<std::string> paths;
    paths.reserve(n_split);
    for (int i = 0; i < n_split; ++i) {
        std::vector<char> buf(first_path.size() + 64);
        llama_split_path(buf.data(), buf.size(), prefix.data(), i, n_split);
        paths.emplace_back(buf.data());
    }
    return paths;
}

bool is_tensor_quantizable_by_shape_and_role(const int64_t ne[4], const std::string & role) {
    const int ndims = (ne[3] > 1) ? 4 : (ne[2] > 1) ? 3 : (ne[1] > 1) ? 2 : 1;
    if (ndims < 2 || ndims > 3) {
        return false;
    }
    if (role == "norm" || role == "router" || role == "global" || role == "layer_other") {
        return false;
    }
    // must be divisible by at least block size 32 for quantized types
    return (ne[0] % 32) == 0;
}

} // namespace

bool quant_advisor_inspect(const quant_advisor_inspect_options & opts,
                           quant_advisor_inventory & out,
                           std::string & err) {
    if (opts.model_path.empty()) {
        err = "model_path is required";
        return false;
    }

    fit_advisor_inventory finv;
    try {
        finv = fit_advisor_inventory_load({ opts.model_path });
    } catch (const std::exception & e) {
        err = e.what();
        return false;
    }

    // Collect exact ne[4] shapes for every tensor across all split shards (no_alloc metadata read)
    const std::vector<std::string> paths = expand_split_paths(opts.model_path, err);
    if (paths.empty()) {
        return false;
    }

    struct shape_info {
        int64_t   ne[4] = { 1, 1, 1, 1 };
        ggml_type type  = GGML_TYPE_F32;
    };
    std::map<std::string, shape_info> shapes;
    for (const auto & p : paths) {
        ggml_context * ctx_meta = nullptr;
        const gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ &ctx_meta };
        gguf_context * gctx = gguf_init_from_file(p.c_str(), gp);
        if (!gctx) {
            err = "failed to read GGUF metadata from " + p;
            if (ctx_meta) { ggml_free(ctx_meta); }
            return false;
        }
        const int64_t nt = gguf_get_n_tensors(gctx);
        for (int64_t i = 0; i < nt; ++i) {
            const char * name = gguf_get_tensor_name(gctx, i);
            const ggml_tensor * mt = ggml_get_tensor(ctx_meta, name);
            if (mt) {
                shape_info si;
                for (int d = 0; d < 4; ++d) {
                    si.ne[d] = mt->ne[d];
                }
                si.type = mt->type;
                shapes[name] = si;
            }
        }
        gguf_free(gctx);
        if (ctx_meta) {
            ggml_free(ctx_meta);
        }
    }

    // Optional no_alloc graph profile for exact per-tensor op/activation metadata
    fit_advisor_graph_profile gp;
    if (opts.with_graph) {
        common_params params;
        params.model.path = opts.model_path;
        params.n_batch    = opts.n_batch_pp;
        params.n_ubatch   = opts.n_batch_pp;
        params.n_ctx      = std::max<uint32_t>(opts.n_batch_pp * 2, 1024);
        params.n_gpu_layers = 0;
        fit_advisor_probe probe(params);
        gp = probe.graph_profile(finv);
    }

    out = quant_advisor_inventory{};
    out.version       = 1;
    out.model_name    = std::filesystem::path(opts.model_path).stem().string();
    out.arch          = finv.arch;
    out.n_layer       = finv.n_layer;
    out.n_layer_nextn = finv.n_layer_nextn;
    out.n_expert      = finv.n_expert;
    out.n_expert_used = finv.n_expert_used;
    out.n_ff_exp      = finv.n_ff_exp;
    out.n_ctx_train   = finv.n_ctx_train;
    out.n_embd        = finv.n_embd;
    out.n_embd_out    = finv.n_embd_out;
    out.n_head        = finv.n_head;
    out.n_head_kv     = finv.n_head_kv;
    out.head_size     = finv.head_size;
    out.head_size_v   = finv.head_size_v;
    out.is_mla        = finv.is_mla;
    out.tied_head     = finv.tied_head_bytes(0) > 0;

    out.layer_exec_count.assign(finv.n_layer + finv.n_layer_nextn, 1);
    for (size_t il = 0; il < finv.layers.size() && il < out.layer_exec_count.size(); ++il) {
        out.layer_exec_count[il] = std::max<uint32_t>(1, finv.layers[il].exec_count);
    }

    out.n_batch_pp = gp.ok && gp.n_batch_pp > 0 ? gp.n_batch_pp : opts.n_batch_pp;
    if (gp.ok) {
        out.ops_per_layer_tg = gp.ops_per_layer_tg;
        out.ops_per_layer_pp = gp.ops_per_layer_pp;
        out.ops_global_tg    = gp.ops_global_tg;
        out.ops_global_pp    = gp.ops_global_pp;
    } else {
        out.ops_per_layer_tg.assign(finv.n_layer + finv.n_layer_nextn, 20);
        out.ops_per_layer_pp.assign(finv.n_layer + finv.n_layer_nextn, 20);
        out.ops_global_tg = 4;
        out.ops_global_pp = 4;
    }

    out.tensors.reserve(finv.tensors.size());
    for (size_t i = 0; i < finv.tensors.size(); ++i) {
        const auto & ft = finv.tensors[i];
        quant_advisor_tensor_desc td;
        td.name  = ft.name;
        td.layer = ft.layer;
        td.kind  = ft.kind;
        td.role  = quant_advisor_classify_role(ft.name, ft.kind);

        const auto sit = shapes.find(ft.name);
        if (sit != shapes.end()) {
            for (int d = 0; d < 4; ++d) {
                td.ne[d] = sit->second.ne[d];
            }
            td.fixed_type = sit->second.type;
        } else {
            td.fixed_type = ft.type;
        }
        td.quantizable = is_tensor_quantizable_by_shape_and_role(td.ne, td.role);
        if (!td.quantizable && td.fixed_type != GGML_TYPE_F32 && td.fixed_type != GGML_TYPE_F16 && td.fixed_type != GGML_TYPE_BF16) {
            td.fixed_type = GGML_TYPE_F32;
        }

        if (gp.ok && i < gp.use_tg.size()) {
            td.op_tg        = gp.use_tg[i].op;
            td.node_idx_tg  = gp.use_tg[i].node_idx;
            td.act_bytes_tg = gp.use_tg[i].act_bytes;
            td.is_matmul_tg = gp.use_tg[i].is_matmul;
        } else {
            td.is_matmul_tg = td.quantizable;
        }
        if (gp.ok && i < gp.use_pp.size()) {
            td.op_pp        = gp.use_pp[i].op;
            td.node_idx_pp  = gp.use_pp[i].node_idx;
            td.act_bytes_pp = gp.use_pp[i].act_bytes;
            td.is_matmul_pp = gp.use_pp[i].is_matmul;
        } else {
            td.is_matmul_pp = td.quantizable;
        }
        out.tensors.push_back(std::move(td));
    }

    out.build_default_groups(opts.layer_band_size);
    return true;
}
