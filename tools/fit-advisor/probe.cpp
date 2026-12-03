#include "probe.h"

#include "ggml-backend.h"
#include "llama.h"
#include "../../src/llama-ext.h"
#include "log.h"
#include "speculative.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <stdexcept>

std::string fit_advisor_candidate::key() const {
    std::ostringstream ss;
    ss << "ngl=" << n_gpu_layers << " ctx=" << n_ctx << " np=" << n_slots << " ub=" << n_ubatch;
    if (!tensor_split.empty()) {
        ss << " ts=";
        for (size_t i = 0; i < tensor_split.size(); i++) {
            ss << (i > 0 ? "," : "") << tensor_split[i];
        }
    }
    const std::string ot = overrides_str();
    if (!ot.empty()) {
        ss << " ot=" << ot;
    }
    if (!layer_devices.empty()) {
        ss << " old=" << layer_devices;
    }
    if (spec_mtp) {
        ss << " mtp";
        if (!draft_device.empty()) {
            ss << " devd=" << draft_device;
        }
        if (!draft_overrides.empty()) {
            ss << " otd=" << draft_overrides_str();
        }
    }
    if (flash_attn >= 0) {
        ss << " fa=" << (flash_attn ? "on" : "off");
    }
    if (no_kv_offload) {
        ss << " nkvo";
    }
    const std::string off = op_offload_str();
    if (!off.empty()) {
        ss << " offload=" << off;
    }
    return ss.str();
}

std::string fit_advisor_candidate::op_offload_str() const {
    bool any = false;
    for (const int32_t v : op_offload_min_batch_dev) {
        any = any || v > 0;
    }
    return any ? common_op_offload_min_batch_to_str(0, op_offload_min_batch_dev) : "";
}

static int32_t g_default_op_offload = 0;
void fit_advisor_set_default_op_offload(int32_t min_batch) { g_default_op_offload = min_batch; }
int32_t fit_advisor_default_op_offload() { return g_default_op_offload; }

std::string fit_advisor_candidate::layer_devices_cli() const {
    std::string ret;
    for (const auto & item : string_split<std::string>(layer_devices, ',')) {
        const size_t eq = item.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        std::string dname = item.substr(eq + 1);
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
            if (buft && dname == ggml_backend_buft_name(buft)) {
                dname = ggml_backend_dev_name(dev);
                break;
            }
        }
        ret += (ret.empty() ? "" : ",") + item.substr(0, eq + 1) + dname;
    }
    return ret;
}

static std::string overrides_to_str(const std::vector<fit_advisor_override> & overrides) {
    std::string ret;
    for (const auto & o : overrides) {
        if (!ret.empty()) {
            ret += ",";
        }
        ret += o.pattern + "=" + o.buft;
    }
    return ret;
}

std::string fit_advisor_candidate::overrides_str() const {
    return overrides_to_str(overrides);
}

std::string fit_advisor_candidate::draft_overrides_str() const {
    return overrides_to_str(draft_overrides);
}

bool fit_advisor_projection::fits_all() const {
    if (!ok) {
        return false;
    }
    for (const auto & d : devices) {
        if (!d.fits()) {
            return false;
        }
    }
    return true;
}

// buffer types addressable by name, the same set -ot accepts
static std::map<std::string, ggml_backend_buffer_type_t> get_buft_by_name() {
    std::map<std::string, ggml_backend_buffer_type_t> ret;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
        if (buft) {
            ret[ggml_backend_buft_name(buft)] = buft;
        }
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (host_buft) {
            ret[ggml_backend_buft_name(host_buft)] = host_buft; // pinned host memory, e.g. CUDA_Host
        }
    }
    return ret;
}

fit_advisor_probe::fit_advisor_probe(const common_params & params) :
    base(params),
    log_level(params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR) {
}

// the device of the output layer as the loader picks it (an -old output= entry, else the last device the layer split
// gives layers to), -1 for the CPU
static int output_device(const fit_advisor_candidate & cand, const std::vector<ggml_backend_dev_t> & devs) {
    if (cand.n_gpu_layers == 0 || devs.empty()) {
        return -1;
    }
    for (const auto & item : string_split<std::string>(cand.layer_devices, ',')) {
        const size_t eq = item.find('=');
        if (eq == std::string::npos || item.substr(0, eq) != "output") {
            continue;
        }
        const std::string buft = item.substr(eq + 1);
        for (size_t id = 0; id < devs.size(); id++) {
            ggml_backend_buffer_type_t b = ggml_backend_dev_buffer_type(devs[id]);
            if (b && buft == ggml_backend_buft_name(b)) {
                return (int) id;
            }
        }
        return -1;
    }
    for (size_t id = std::min(cand.tensor_split.size(), devs.size()); id > 0; id--) {
        if (cand.tensor_split[id - 1] > 0.0f) {
            return (int) id - 1;
        }
    }
    return (int) devs.size() - 1;
}

const fit_advisor_projection & fit_advisor_probe::run(const fit_advisor_candidate & cand) {
    const std::string key = cand.key();
    auto it = memo.find(key);
    if (it != memo.end()) {
        return it->second;
    }

    fit_advisor_projection proj;
    const int64_t t0 = ggml_time_us();

    // build the parameters exactly as the server would from an equivalent command line
    common_params p = base;
    std::vector<std::string> patterns; // pattern strings must outlive the probe, the override array points into them
    try {
        std::string error;
        if (!fit_advisor_apply_candidate(p, cand, patterns, error)) {
            throw std::runtime_error(error);
        }

        llama_model_params   mparams = common_model_params_to_llama(p);
        llama_context_params cparams = common_context_params_to_llama(p);

        std::vector<ggml_backend_dev_t> devs;
        uint32_t hp_ngl = 0;
        uint32_t hp_nsk = 0;
        uint32_t hp_nct = 0;
        uint32_t hp_nex = 0;
        common_device_memory_data_vec dmds = common_get_device_memory_data(
            p.model.get_paths(), &mparams, &cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);

        // with MTP drafting the server creates a second context for the MTP layer(s), on the main model's weights or on
        // a separate MTP model given with -md; its KV cache and compute buffers (and a separate model's weights) compete
        // for the same devices, so they are measured and added as common_fit_apply does
        const bool spec_mtp = std::find(p.speculative.types.begin(), p.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != p.speculative.types.end();
        if (spec_mtp) {
            const bool has_dft = p.speculative.has_dft();
            common_params p_dft = common_base_params_to_speculative(p);
            llama_model_params   mparams_dft = common_model_params_to_llama(p_dft);
            llama_context_params cparams_dft = common_context_params_to_llama(p_dft);
            cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            cparams_dft.n_rs_seq = 0;
            cparams_dft.n_ctx    = cparams.n_ctx;
            std::vector<ggml_backend_dev_t> devs_dft;
            uint32_t ngl_dft = 0, nsk_dft = 0, nct_dft = 0, nex_dft = 0;
            try {
                const common_device_memory_data_vec dmds_dft = common_get_device_memory_data(
                    p_dft.model.get_paths(), &mparams_dft, &cparams_dft, devs_dft, ngl_dft, nsk_dft, nct_dft, nex_dft, log_level);
                for (size_t je = 0; je < devs_dft.size(); je++) {
                    for (size_t id = 0; id < devs.size(); id++) {
                        if (devs_dft[je] == devs[id]) {
                            if (has_dft) {
                                dmds[id].model += dmds_dft[je].model;
                            }
                            dmds[id].context += dmds_dft[je].context;
                            dmds[id].compute += dmds_dft[je].compute;
                            dmds[id].scratch  = std::max(dmds[id].scratch, dmds_dft[je].scratch);
                            break;
                        }
                    }
                }
                if (has_dft) {
                    dmds.back().model += dmds_dft.back().model;
                }
                dmds.back().context += dmds_dft.back().context;
                dmds.back().compute += dmds_dft.back().compute;
            } catch (const std::exception & e) {
                // e.g. a draft that needs the target context to exist (gemma4-assistant); the built-in fitter skips it too
                LOG_WRN("%s: could not measure the MTP draft context, projecting without it: %s\n", __func__, e.what());
            }

            // the target's hidden rows for the draft, see llama_set_embeddings_nextn_dev(); not in the breakdown above.
            // a separate draft model reads them in place only from its own device, else the server keeps them on the host
            if (mtp_state_n_embd > 0) {
                const int od = output_device(cand, devs);
                ggml_backend_buffer_type_t od_buft = od >= 0 ? ggml_backend_dev_buffer_type(devs[od]) : nullptr;
                const bool readable = !has_dft || (od_buft && cand.draft_device == ggml_backend_buft_name(od_buft));
                if (od >= 0 && readable) {
                    dmds[od].context += (size_t) mtp_state_n_embd * ((size_t) cparams.n_batch + cparams.n_seq_max) * sizeof(float);
                }
            }
        }

        // dmds has one entry per device followed by the host
        proj.n_ctx_train = hp_nct;
        for (size_t id = 0; id < devs.size(); id++) {
            fit_advisor_device_projection d;
            d.name    = std::string(ggml_backend_dev_name(devs[id])) + " (" + ggml_backend_dev_description(devs[id]) + ")";
            d.total   = dmds[id].total;
            d.free    = dmds[id].free;
            if (free_snapshot.size() <= id) {
                free_snapshot.resize(id + 1, -1);
            }
            if (free_snapshot[id] < 0) {
                free_snapshot[id] = d.free;
            }
            d.free = free_snapshot[id];
            d.model   = dmds[id].model;
            d.context = dmds[id].context;
            d.compute = dmds[id].compute;
            d.scratch = dmds[id].scratch;
            d.scratch_unknown = dmds[id].scratch_unknown;
            d.margin  = id < base.fit_params_target.size() ? (int64_t) base.fit_params_target[id] : 0;
            // with a scratch estimate the projection has been measured to cover everything but the CUDA context,
            // so the default margin can be half the fitter's; an explicit --fit-target is always respected
            if (!base.fit_params_target_set && !d.scratch_unknown) {
                d.margin = std::min<int64_t>(d.margin, 512ll * 1024 * 1024);
                if (id < margins.size() && margins[id] >= 0) {
                    d.margin = margins[id];
                }
            }
            proj.devices.push_back(d);
        }
        proj.host.total   = dmds.back().total;
        proj.host.model   = dmds.back().model;
        proj.host.context = dmds.back().context;
        proj.host.compute = dmds.back().compute;
        proj.host.scratch = dmds.back().scratch;
        proj.host.scratch_unknown = dmds.back().scratch_unknown;
        proj.ok = true;
    } catch (const std::exception & e) {
        proj.ok    = false;
        proj.error = e.what();
    }

    proj.t_s = (ggml_time_us() - t0) * 1e-6;
    n_probes++;

    return memo.emplace(key, std::move(proj)).first->second;
}

void fit_advisor_probe::set_margin(size_t device, int64_t margin) {
    if (base.fit_params_target_set) {
        return; // the user's choice stands
    }
    if (margins.size() <= device) {
        margins.resize(device + 1, -1);
    }
    margins[device] = margin;
    for (auto & [key, proj] : memo) {
        if (device < proj.devices.size() && !proj.devices[device].scratch_unknown) {
            proj.devices[device].margin = margin;
        }
    }
}

bool fit_advisor_apply_candidate(common_params & p, const fit_advisor_candidate & cand, std::vector<std::string> & patterns, std::string & error) {
    p.n_gpu_layers = cand.n_gpu_layers;
    p.n_ctx        = cand.n_ctx;
    p.n_parallel   = (int32_t) cand.n_slots;
    if (cand.n_ubatch > 0) {
        p.n_ubatch = (int32_t) cand.n_ubatch;
        p.n_batch  = std::max(p.n_batch, p.n_ubatch);
    }

    std::memset(p.tensor_split, 0, sizeof(p.tensor_split));
    for (size_t i = 0; i < cand.tensor_split.size() && i < llama_max_devices(); i++) {
        p.tensor_split[i] = cand.tensor_split[i];
    }

    // the override arrays point into patterns, which must not reallocate
    patterns.clear();
    patterns.reserve(cand.overrides.size() + cand.draft_overrides.size());
    const auto bufts = get_buft_by_name();
    auto set_overrides = [&](const std::vector<fit_advisor_override> & in, std::vector<llama_model_tensor_buft_override> & out) {
        out.clear();
        for (const auto & o : in) {
            auto b = bufts.find(o.buft);
            if (b == bufts.end()) {
                error = "unknown buffer type '" + o.buft + "' in override '" + o.pattern + "'";
                return false;
            }
            patterns.push_back(o.pattern);
            out.push_back({ patterns.back().c_str(), b->second });
        }
        out.push_back({ nullptr, nullptr });
        return true;
    };
    if (!set_overrides(cand.overrides, p.tensor_buft_overrides)) {
        return false;
    }

    // a separate draft model is pinned to one device so that the main model's -ts and -old, which it inherits, do not
    // spread it; "CPU" keeps it in host memory
    if (cand.spec_mtp && p.speculative.has_dft()) {
        if (!cand.draft_overrides.empty() && !set_overrides(cand.draft_overrides, p.speculative.draft.tensor_buft_overrides)) {
            return false;
        }
        if (cand.draft_device == "CPU") {
            p.speculative.draft.devices = { nullptr }; // -devd none, as emitted
        } else if (!cand.draft_device.empty()) {
            ggml_backend_dev_t dev = nullptr;
            for (size_t i = 0; i < ggml_backend_dev_count() && !dev; i++) {
                ggml_backend_buffer_type_t b = ggml_backend_dev_buffer_type(ggml_backend_dev_get(i));
                if (b && cand.draft_device == ggml_backend_buft_name(b)) {
                    dev = ggml_backend_dev_get(i);
                }
            }
            if (!dev) {
                error = "unknown draft device '" + cand.draft_device + "'";
                return false;
            }
            p.speculative.draft.devices = { dev, nullptr };
            p.speculative.draft.n_gpu_layers = -1;
        }
    }

    // the offload threshold is device-wide; always set every device explicitly so probes do not inherit each other's value
    p.op_offload_min_batch = g_default_op_offload;
    p.op_offload_min_batch_dev.assign(llama_max_devices(), 0);
    for (size_t d = 0; d < cand.op_offload_min_batch_dev.size() && d < p.op_offload_min_batch_dev.size(); d++) {
        p.op_offload_min_batch_dev[d] = cand.op_offload_min_batch_dev[d] > 0 ? cand.op_offload_min_batch_dev[d] : g_default_op_offload;
    }

    p.flash_attn_type = cand.flash_attn < 0 ? LLAMA_FLASH_ATTN_TYPE_AUTO
                      : cand.flash_attn == 0 ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.no_kv_offload   = cand.no_kv_offload;

    // drafting is the candidate's decision: with it the MTP layers are loaded and priced, without it neither
    p.speculative.types.erase(std::remove(p.speculative.types.begin(), p.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP),
                              p.speculative.types.end());
    if (cand.spec_mtp) {
        p.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
        if (cand.spec_draft_n > 0) {
            p.speculative.draft.n_max = (int32_t) cand.spec_draft_n;
        }
    }

    // whole-layer homes: the candidate names buffer types, the loader wants devices
    p.layer_dev_overrides.clear();
    if (!cand.layer_devices.empty()) {
        if (!common_parse_layer_dev_overrides(cand.layer_devices_cli(), p.layer_dev_overrides, error)) {
            return false;
        }
    }
    return true;
}

// attribute graph nodes to layers: named nodes carry a "-<il>" suffix, unnamed ones follow the last named layer
static void count_ops(ggml_cgraph * gf, uint32_t n_layer_all, std::vector<uint32_t> & per_layer, uint32_t & global, uint32_t & n_nodes) {
    per_layer.assign(n_layer_all, 0);
    global = 0;
    n_nodes = (uint32_t) ggml_graph_n_nodes(gf);
    int cur = -1;
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        const char * name = ggml_get_name(ggml_graph_node(gf, i));
        const char * dash = strrchr(name, '-');
        if (dash && dash[1] >= '0' && dash[1] <= '9') {
            const int il = atoi(dash + 1);
            if (il >= 0 && il < (int) n_layer_all) {
                cur = il;
            }
        }
        if (cur >= 0) {
            per_layer[cur]++;
        } else {
            global++;
        }
    }
}

// for every node, the model weights among its sources and the activation bytes the op touches
static void record_uses(ggml_cgraph * gf, const std::map<std::string, size_t> & index_by_name, std::vector<fit_advisor_tensor_use> & uses) {
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        // classify the sources: weights (in the inventory) vs activations
        size_t act_bytes = ggml_nbytes(node);
        std::vector<size_t> weights;
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                continue;
            }
            const auto it = index_by_name.find(ggml_get_name(src->view_src ? src->view_src : src));
            if (it != index_by_name.end()) {
                weights.push_back(it->second);
            } else {
                act_bytes += ggml_nbytes(src);
            }
        }
        for (const size_t w : weights) {
            fit_advisor_tensor_use & u = uses[w];
            const bool matmul = node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID;
            // a weight read by several ops keeps the heaviest use
            if (u.op == GGML_OP_NONE || (matmul && !u.is_matmul) || (matmul == u.is_matmul && act_bytes > u.act_bytes)) {
                u.op        = node->op;
                u.node_idx  = i;
                u.act_bytes = act_bytes;
                u.is_matmul = matmul;
            }
        }
    }
}

fit_advisor_graph_profile fit_advisor_probe::graph_profile(const fit_advisor_inventory & inv) {
    fit_advisor_graph_profile gp;
    gp.n_batch_pp = (uint32_t) base.n_ubatch;
    const uint32_t n_layer_all = inv.n_layer + inv.n_layer_nextn;
    // a graph reads the weights of the model it was built on: names are only unique within a component
    auto index_of = [&](uint32_t component) {
        std::map<std::string, size_t> ret;
        for (size_t i = 0; i < inv.tensors.size(); i++) {
            if (inv.tensors[i].component == component) {
                ret[inv.tensors[i].name] = i;
            }
        }
        return ret;
    };
    const std::map<std::string, size_t> index_by_name = index_of(0);
    gp.use_tg.assign(inv.tensors.size(), {});
    gp.use_pp.assign(inv.tensors.size(), {});

    common_params p = base;
    llama_model_params   mparams = common_model_params_to_llama(p);
    llama_context_params cparams = common_context_params_to_llama(p);
    mparams.no_alloc  = true;
    mparams.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model * model = common_model_load(p.model.get_paths(), mparams);
    if (!model) {
        gp.error = "no_alloc load failed";
        return gp;
    }
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        llama_model_free(model);
        gp.error = "context creation failed";
        return gp;
    }
    if (ggml_cgraph * gf = llama_graph_reserve(ctx, 1, 1, 1)) {
        count_ops(gf, n_layer_all, gp.ops_per_layer_tg, gp.ops_global_tg, gp.n_nodes_tg);
        record_uses(gf, index_by_name, gp.use_tg);
    }
    if (ggml_cgraph * gf = llama_graph_reserve(ctx, gp.n_batch_pp, 1, gp.n_batch_pp)) {
        count_ops(gf, n_layer_all, gp.ops_per_layer_pp, gp.ops_global_pp, gp.n_nodes_pp);
        record_uses(gf, index_by_name, gp.use_pp);
    }
    llama_free(ctx);

    // with MTP drafting the NextN layer(s) run in their own context and graph, on the main model's weights or on a
    // separate draft model's; profile that graph too, attributing every node to the MTP layers (its embedding and head
    // ops are part of the draft run), and record what it reads
    const uint32_t n_layer_nextn = inv.n_layer_nextn;
    const bool spec_mtp = std::find(p.speculative.types.begin(), p.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != p.speculative.types.end();
    const int dc = inv.draft_component();
    llama_model * model_dft = nullptr;
    if (spec_mtp && n_layer_nextn > 0 && dc >= 0) {
        common_params p_dft = common_base_params_to_speculative(p);
        llama_model_params mparams_dft = common_model_params_to_llama(p_dft);
        mparams_dft.no_alloc  = true;
        mparams_dft.load_mode = LLAMA_LOAD_MODE_NONE;
        model_dft = common_model_load(p_dft.model.get_paths(), mparams_dft);
        if (!model_dft) {
            LOG_WRN("%s: could not load the MTP draft model, the draft layers are priced as unused\n", __func__);
        }
    }
    llama_model * model_mtp = dc >= 0 ? model_dft : model;
    const std::map<std::string, size_t> index_mtp = dc >= 0 ? index_of((uint32_t) dc) : index_by_name;
    if (spec_mtp && model_mtp && n_layer_nextn > 0 && n_layer_all > n_layer_nextn) {
        const uint32_t n_layer = n_layer_all - n_layer_nextn;
        common_params p_dft = common_base_params_to_speculative(p);
        llama_context_params cparams_dft = common_context_params_to_llama(p_dft);
        cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cparams_dft.n_rs_seq = 0;
        cparams_dft.n_ctx    = cparams.n_ctx;
        if (llama_context * ctx_mtp = llama_init_from_model(model_mtp, cparams_dft)) {
            auto profile_mtp = [&](ggml_cgraph * gf, std::vector<uint32_t> & per_layer, std::vector<fit_advisor_tensor_use> & uses) {
                std::vector<uint32_t> ops;
                uint32_t global = 0, n_nodes = 0;
                count_ops(gf, n_layer_all, ops, global, n_nodes);
                per_layer.resize(n_layer_all, 0);
                for (uint32_t il = n_layer; il < n_layer_all && il < ops.size(); il++) {
                    per_layer[il] += ops[il];
                }
                per_layer[n_layer] += global; // the draft graph's own embedding, norm and head ops
                std::vector<fit_advisor_tensor_use> mtp_uses(uses.size());
                record_uses(gf, index_mtp, mtp_uses);
                for (size_t i = 0; i < uses.size(); i++) {
                    if (uses[i].op == 0 && mtp_uses[i].op != 0) {
                        uses[i] = mtp_uses[i]; // tensors only the draft graph reads: the MTP layers' own
                    }
                }
            };
            if (ggml_cgraph * gf = llama_graph_reserve(ctx_mtp, 1, 1, 1)) {
                profile_mtp(gf, gp.ops_per_layer_tg, gp.use_tg);
            }
            if (ggml_cgraph * gf = llama_graph_reserve(ctx_mtp, gp.n_batch_pp, 1, gp.n_batch_pp)) {
                profile_mtp(gf, gp.ops_per_layer_pp, gp.use_pp);
            }
            llama_free(ctx_mtp);
        } else {
            LOG_WRN("%s: could not create the MTP draft context, the MTP layers are priced as unused\n", __func__);
        }
    }
    if (model_dft) {
        llama_model_free(model_dft);
    }
    llama_model_free(model);
    gp.ok = gp.n_nodes_tg > 0;
    return gp;
}

common_params_fit_status fit_advisor_probe::fitter_choice(fit_advisor_candidate & out) {
    common_params p = base;

    llama_model_params   mparams = common_model_params_to_llama(p);
    llama_context_params cparams = common_context_params_to_llama(p);

    // the draft context is fitted alongside the main model, as common_fit_apply does for the server
    const bool has_draft = p.speculative.has_dft();
    const bool spec_mtp  = std::find(p.speculative.types.begin(), p.speculative.types.end(),
                                     COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != p.speculative.types.end();
    common_params p_dft = common_base_params_to_speculative(p);
    llama_model_params   mparams_dft = common_model_params_to_llama(p_dft);
    llama_context_params cparams_dft = common_context_params_to_llama(p_dft);
    if (spec_mtp) {
        cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }
    cparams_dft.n_rs_seq = 0;
    const common_fit_extra_model extra = {
        /*.paths_model  =*/ p_dft.model.get_paths(),
        /*.mparams      =*/ &mparams_dft,
        /*.cparams      =*/ &cparams_dft,
        /*.shares_model =*/ !has_draft,
    };

    const common_params_fit_status status = common_fit_params(p.model.get_paths(), &mparams, &cparams,
        p.tensor_split, p.tensor_buft_overrides.data(), p.fit_params_target.data(), p.fit_params_min_ctx,
        has_draft || spec_mtp ? &extra : nullptr, log_level);

    out = {};
    out.name         = "fit";
    out.n_gpu_layers = mparams.n_gpu_layers;
    out.n_ctx        = cparams.n_ctx;
    out.n_slots      = (uint32_t) p.n_parallel;

    if (mparams.tensor_split) {
        size_t nd = llama_max_devices();
        while (nd > 0 && mparams.tensor_split[nd - 1] == 0.0f) {
            nd--;
        }
        for (size_t i = 0; i < nd; i++) {
            out.tensor_split.push_back(mparams.tensor_split[i]);
        }
    }
    if (mparams.tensor_buft_overrides) {
        for (const auto * o = mparams.tensor_buft_overrides; o->pattern != nullptr; o++) {
            out.overrides.push_back({ o->pattern, ggml_backend_buft_name(o->buft) });
        }
    }
    return status;
}
