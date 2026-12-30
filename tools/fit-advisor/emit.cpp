#include "emit.h"

#include "common.h"
#include "log.h"
#include "speculative.h"

#include <algorithm>
#include "ggml-backend.h"
#include "preset.h"

#include <fstream>
#include <sstream>
#include <vector>

namespace {

// the INI grammar ends a value at the first '#' or ';', with no escape; refuse rather than write something that reloads wrong
bool ini_safe(const std::string & v) {
    return v.find('#') == std::string::npos && v.find(';') == std::string::npos;
}

// drop an existing [section] block (up to the next header) from the file text
std::string without_section(const std::string & text, const std::string & section) {
    std::istringstream in(text);
    std::string line;
    std::string out;
    bool skipping = false;
    while (std::getline(in, line)) {
        const size_t lb = line.find_first_not_of(" \t");
        if (lb != std::string::npos && line[lb] == '[') {
            const size_t rb = line.find(']', lb);
            std::string name = rb == std::string::npos ? "" : line.substr(lb + 1, rb - lb - 1);
            name.erase(0, name.find_first_not_of(" \t"));
            name.erase(name.find_last_not_of(" \t") + 1);
            skipping = name == section;
        }
        if (!skipping) {
            out += line + "\n";
        }
    }
    return out;
}

} // namespace

std::vector<fit_advisor_passthrough_option> fit_advisor_passthrough(const common_params & params, const fit_advisor_candidate & cand,
                                                                    const fit_advisor_emit_compat & compat) {
    const common_params defaults = {};
    std::vector<fit_advisor_passthrough_option> ret;
    const bool emit_per_dev_offload = !compat.mainline_compat && compat.allow_per_dev_op_offload;
    const bool emit_load_mode       = !compat.mainline_compat && compat.allow_load_mode;
    if (params.cache_type_k != defaults.cache_type_k) {
        ret.push_back({ "LLAMA_ARG_CACHE_TYPE_K", ggml_type_name(params.cache_type_k), std::string("-ctk ") + ggml_type_name(params.cache_type_k) });
    }
    if (params.cache_type_v != defaults.cache_type_v) {
        ret.push_back({ "LLAMA_ARG_CACHE_TYPE_V", ggml_type_name(params.cache_type_v), std::string("-ctv ") + ggml_type_name(params.cache_type_v) });
    }
    if (cand.flash_attn >= 0) {
        const char * v = cand.flash_attn ? "on" : "off";
        ret.push_back({ "LLAMA_ARG_FLASH_ATTN", v, std::string("-fa ") + v });
    }
    if (emit_per_dev_offload && cand.tensor_split.size() > 1) {
        // the per-device offload thresholds, always spelled out with several devices: the plan was priced with an
        // offloaded op running on its layer's own device, which the server only does when given per-device values
        std::string v;
        for (size_t d = 0; d < cand.tensor_split.size(); d++) {
            const int32_t t = d < cand.op_offload_min_batch_dev.size() && cand.op_offload_min_batch_dev[d] > 0
                ? cand.op_offload_min_batch_dev[d] : fit_advisor_default_op_offload();
            v += (d ? "," : "") + (t >= LLAMA_OP_OFFLOAD_NEVER ? std::string("never") : t <= 0 ? std::string("default") : std::to_string(t));
        }
        ret.push_back({ "LLAMA_ARG_OP_OFFLOAD_MIN_BATCH", v, "--op-offload-min-batch " + v });
    }
    if (!params.model.shards.empty()) {
        // e.g. an MTP-only GGUF: the plan placed its tensors, the server has to load the same files
        std::string v;
        for (const auto & s : params.model.shards) {
            v += (v.empty() ? "" : ",") + s;
        }
        ret.push_back({ "LLAMA_ARG_SHARD", v, "--shard " + v });
    }
    if (params.cpuparams.n_threads != defaults.cpuparams.n_threads && params.cpuparams.n_threads > 0) {
        const std::string v = std::to_string(params.cpuparams.n_threads);
        ret.push_back({ "LLAMA_ARG_THREADS", v, "-t " + v });
    }
    if (cand.no_kv_offload) {
        ret.push_back({ "LLAMA_ARG_KV_OFFLOAD", "false", "-nkvo" });
    }
    if (params.kv_unified) {
        ret.push_back({ "LLAMA_ARG_KV_UNIFIED", "true", "-kvu" });
    }
    if (emit_load_mode && params.load_mode != defaults.load_mode) {
        const char * v = params.load_mode == LLAMA_LOAD_MODE_NONE ? "none" : params.load_mode == LLAMA_LOAD_MODE_MMAP ? "mmap"
                       : params.load_mode == LLAMA_LOAD_MODE_MLOCK ? "mlock" : params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK ? "mmap+mlock" : "auto";
        ret.push_back({ "LLAMA_ARG_LOAD_MODE", v, std::string("--load-mode ") + v });
    } else {
        // weights kept on the CPU run from the loader's own memory rather than page-mapped file pages; the loader
        // itself warns that mmap hurts in that case
        bool cpu_weights = false;
        for (const auto & o : cand.overrides) {
            cpu_weights = cpu_weights || o.buft == "CPU";
        }
        if (cpu_weights || cand.n_gpu_layers == 0 || cand.host_model_bytes > 0) {
            // When CPU-resident weights consume >75% of physical RAM, --load-mode none double-buffers through
            // OS page cache and triggers severe swap/reclaim stalls during startup; prefer mmap in that regime.
            const bool tight_ram = cand.host_model_bytes > 0 && cand.host_ram_bytes > 0 &&
                (double) cand.host_model_bytes > 0.75 * (double) cand.host_ram_bytes;
            if (emit_load_mode) {
                const char * lm = tight_ram ? "mmap" : "none";
                ret.push_back({ "LLAMA_ARG_LOAD_MODE", lm, std::string("--load-mode ") + lm });
            } else if (!tight_ram) {
                // Mainline llama.cpp uses --no-mmap instead of --load-mode none
                ret.push_back({ "LLAMA_ARG_MMAP", "false", "--no-mmap" });
            }
        }
    }
    if (!params.devices.empty()) {
        std::string v;
        for (ggml_backend_dev_t dev : params.devices) {
            if (dev == nullptr) {
                continue; // the list is NULL-terminated for the C API
            }
            v += (v.empty() ? "" : ",") + std::string(ggml_backend_dev_name(dev));
        }
        ret.push_back({ "LLAMA_ARG_DEVICE", v, "-dev " + v });
    }
    // the user's other speculative types pass through; the draft model's type is the candidate's decision
    std::vector<common_speculative_type> types;
    for (const auto t : params.speculative.types) {
        if (!fit_advisor_is_draft_type(t) && t != COMMON_SPECULATIVE_TYPE_NONE) {
            types.push_back(t);
        }
    }
    if (cand.spec_mtp) {
        const common_speculative_type draft_type = fit_advisor_draft_type(params.speculative);
        types.push_back(draft_type != COMMON_SPECULATIVE_TYPE_NONE ? draft_type : COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
    }
    if (!types.empty()) {
        std::string v;
        for (const auto t : types) {
            v += (v.empty() ? "" : ",") + common_speculative_type_to_str(t);
        }
        ret.push_back({ "LLAMA_ARG_SPEC_TYPE", v, "--spec-type " + v });
        // the draft depth the cost model chose for this allocation, else whatever the user passed through
        const int32_t n_max = cand.spec_mtp && cand.spec_draft_n > 0 ? (int32_t) cand.spec_draft_n : params.speculative.draft.n_max;
        if (n_max != defaults.speculative.draft.n_max) {
            const std::string n = std::to_string(n_max);
            ret.push_back({ "LLAMA_ARG_SPEC_DRAFT_N_MAX", n, "--spec-draft-n-max " + n });
        }
    }
    if (cand.spec_mtp && (params.speculative.has_dft() || !cand.draft_device.empty())) {
        // a separate draft model, pinned where the plan put it so the main model's -ts and -old do not move it. a draft
        // sidecar of an -hf repo is not named: the server fetches it by itself for its --spec-type
        const common_params_model & md = params.speculative.draft.mparams;
        if (!md.path.empty()) {
            ret.push_back({ "LLAMA_ARG_SPEC_DRAFT_MODEL", md.path, "-md " + md.path });
        } else if (!md.hf_repo.empty()) {
            ret.push_back({ "LLAMA_ARG_SPEC_DRAFT_HF_REPO", md.hf_repo, "-hfd " + md.hf_repo });
        }
        if (!cand.draft_device.empty()) {
            std::string dev = "none";
            for (size_t i = 0; i < ggml_backend_dev_count() && cand.draft_device != "CPU"; i++) {
                ggml_backend_buffer_type_t b = ggml_backend_dev_buffer_type(ggml_backend_dev_get(i));
                if (b && cand.draft_device == ggml_backend_buft_name(b)) {
                    dev = ggml_backend_dev_name(ggml_backend_dev_get(i));
                    break;
                }
            }
            ret.push_back({ "LLAMA_ARG_SPEC_DRAFT_DEVICE", dev, "-devd " + dev });
        }
        if (!cand.draft_overrides.empty()) {
            const std::string otd = cand.draft_overrides_str();
            ret.push_back({ "LLAMA_ARG_SPEC_DRAFT_OVERRIDE_TENSOR", otd, "-otd " + otd });
        }
    }
    return ret;
}

std::string fit_advisor_passthrough_cli(const common_params & params, const fit_advisor_candidate & cand) {
    std::string ret;
    for (const auto & o : fit_advisor_passthrough(params, cand)) {
        ret += " " + o.cli;
    }
    return ret;
}

static fit_advisor_emit_result format_ini_impl(const std::string & section, const common_params_model & model,
                                               const fit_advisor_candidate & cand, int32_t n_batch_base,
                                               const std::vector<fit_advisor_passthrough_option> & passthrough,
                                               std::vector<std::pair<std::string, std::string>> & kv_out,
                                               const fit_advisor_emit_compat & compat = {}) {
    fit_advisor_emit_result r;
    r.section = section;

    common_preset_context ctx(LLAMA_EXAMPLE_SERVER);
    common_preset p;
    p.name = section;

    kv_out.clear();
    if (!model.hf_repo.empty()) {
        kv_out.push_back({ "LLAMA_ARG_HF_REPO", model.hf_repo });
    } else if (!model.url.empty()) {
        kv_out.push_back({ "LLAMA_ARG_MODEL_URL", model.url });
    } else {
        kv_out.push_back({ "LLAMA_ARG_MODEL", model.path });
    }
    kv_out.push_back({ "LLAMA_ARG_FIT", "off" }); // the placement is explicit, the built-in fitter must not second-guess it
    if (cand.n_ctx > 0) {
        kv_out.push_back({ "LLAMA_ARG_CTX_SIZE", std::to_string(cand.n_ctx) });
    }
    kv_out.push_back({ "LLAMA_ARG_N_PARALLEL", std::to_string(cand.n_slots) });
    kv_out.push_back({ "LLAMA_ARG_N_GPU_LAYERS", std::to_string(cand.n_gpu_layers) });
    if (!cand.tensor_split.empty()) {
        std::string ts;
        for (size_t i = 0; i < cand.tensor_split.size(); i++) {
            ts += (i ? "/" : "") + std::to_string((long long) (cand.tensor_split[i] + 0.5f));
        }
        kv_out.push_back({ "LLAMA_ARG_TENSOR_SPLIT", ts });
    }
    if (!cand.overrides.empty()) {
        kv_out.push_back({ "LLAMA_ARG_OVERRIDE_TENSOR", cand.overrides_str() });
    }
    if (!compat.mainline_compat && compat.allow_old && !cand.layer_devices.empty()) {
        kv_out.push_back({ "LLAMA_ARG_OVERRIDE_LAYER_DEVICE", cand.layer_devices_cli() });
    }
    if (cand.n_ubatch > 0) {
        kv_out.push_back({ "LLAMA_ARG_UBATCH", std::to_string(cand.n_ubatch) });
        kv_out.push_back({ "LLAMA_ARG_BATCH", std::to_string(std::max<int32_t>((int32_t) cand.n_ubatch, n_batch_base)) });
    }
    for (const auto & o : passthrough) {
        kv_out.push_back({ o.env, o.value });
    }

    try {
        for (const auto & [env, value] : kv_out) {
            if (!ini_safe(value)) {
                r.error = "value for " + env + " contains '#' or ';', which the INI reader treats as a comment";
                return r;
            }
            p.set_option(ctx, env, value);
        }
    } catch (const std::exception & e) {
        r.error = e.what();
        return r;
    }
    r.ini = p.to_ini();
    r.ok  = true;
    return r;
}

fit_advisor_emit_result fit_advisor_format_ini(const std::string & section, const common_params_model & model,
                                               const fit_advisor_candidate & cand, int32_t n_batch_base,
                                               const std::vector<fit_advisor_passthrough_option> & passthrough,
                                               const fit_advisor_emit_compat & compat) {
    std::vector<std::pair<std::string, std::string>> kv;
    return format_ini_impl(section, model, cand, n_batch_base, passthrough, kv, compat);
}

fit_advisor_emit_result fit_advisor_emit_ini(const std::string & path, const std::string & section, const common_params_model & model,
                                             const fit_advisor_candidate & cand, int32_t n_batch_base,
                                             const std::vector<fit_advisor_passthrough_option> & passthrough) {
    std::vector<std::pair<std::string, std::string>> kv;
    fit_advisor_emit_result r = format_ini_impl(section, model, cand, n_batch_base, passthrough, kv);
    r.path = path;
    if (!r.ok) {
        return r;
    }
    r.ok = false;

    common_preset_context ctx(LLAMA_EXAMPLE_SERVER);

    // merge into the file
    std::string existing;
    {
        std::ifstream f(path);
        if (f.good()) {
            existing.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        }
    }
    std::string text = without_section(existing, section);
    if (!text.empty() && text.back() != '\n') {
        text += "\n";
    }
    if (!text.empty() && text.substr(text.size() - 2) != "\n\n") {
        text += "\n";
    }
    text += r.ini;
    {
        std::ofstream f(path, std::ios::trunc);
        if (!f.good()) {
            r.error = "cannot write " + path;
            return r;
        }
        f << text;
    }

    // reload and compare: the reader must give back exactly what was written
    try {
        common_preset global;
        common_presets presets = ctx.load_from_ini(path, global);
        const auto it = presets.find(section);
        if (it == presets.end()) {
            r.error = "section [" + section + "] not found after writing";
            return r;
        }
        for (const auto & [env, value] : kv) {
            std::string got;
            if (!it->second.get_option(env, got)) {
                r.error = "option " + env + " missing after reload";
                return r;
            }
            if (got != value) {
                r.error = "option " + env + " reloads as '" + got + "' instead of '" + value + "'";
                return r;
            }
        }
    } catch (const std::exception & e) {
        r.error = std::string("reload failed: ") + e.what();
        return r;
    }

    r.ok = true;
    return r;
}
