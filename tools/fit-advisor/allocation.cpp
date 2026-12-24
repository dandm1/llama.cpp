#include "allocation.h"

#include "common.h"
#include "llama.h"
#include "../../src/llama-ext.h"
#include "log.h"
#include "speculative.h"

#include <algorithm>
#include <map>
#include <regex>
#include <set>

std::string fit_advisor_allocation::default_cpu_buft = "CPU";

int fit_advisor_allocation::layer_device(uint32_t il, uint32_t n_layer_all) const {
    const auto it = layer_home.find(il);
    if (it != layer_home.end()) {
        return it->second;
    }
    return layer_device_natural(il, n_layer_all);
}

fit_advisor_allocation fit_advisor_allocation::with_layer_home(const fit_advisor_inventory & inv, uint32_t il, int dev) const {
    fit_advisor_allocation a = *this;
    const uint32_t n_layer_all = inv.n_layer + inv.n_layer_nextn;
    const int old_home = layer_device(il, n_layer_all);
    if (dev == layer_device_natural(il, n_layer_all)) {
        a.layer_home.erase(il); // back to what -ngl / -ts give, keep the description canonical
    } else {
        a.layer_home[il] = dev;
    }
    for (size_t i = 0; i < inv.tensors.size() && i < a.tensor_device.size(); i++) {
        const bool of_layer = inv.tensors[i].kind != FIT_ADVISOR_TENSOR_TOKEN_EMBD && inv.home_layer(i) == il;
        if (of_layer && a.tensor_device[i] == old_home) {
            a.tensor_device[i] = dev;
        }
    }
    return a;
}

fit_advisor_allocation fit_advisor_allocation::with_layer_homes(const fit_advisor_inventory & inv, size_t n_devices, const std::vector<int> & homes) const {
    fit_advisor_allocation a = *this;
    const uint32_t n_layer_all = inv.n_layer + inv.n_layer_nextn;
    const uint32_t n_main      = n_layer_all + 1;
    if (homes.size() < n_main) {
        return a;
    }
    std::vector<int> old_homes(homes.size(), DEV_CPU);
    for (size_t il = 0; il < homes.size(); il++) {
        old_homes[il] = layer_device((uint32_t) il, n_layer_all);
    }

    if (n_devices == 0) {
        a.layers_per_device.clear();
    } else {
        // non-decreasing baseline over {-1, 0, ..., n_devices - 1} matching as many layers of 0..n_layer_all as possible
        const size_t n_states = n_devices + 1;
        std::vector<int>    dp(n_main * n_states, 0);
        std::vector<size_t> prev(n_main * n_states, 0);
        for (size_t si = 0; si < n_states; si++) {
            dp[si] = homes[0] == (int) si - 1 ? 1 : 0;
        }
        for (uint32_t il = 1; il < n_main; il++) {
            size_t best_prev = 0;
            for (size_t si = 0; si < n_states; si++) {
                if (dp[(il - 1) * n_states + si] > dp[(il - 1) * n_states + best_prev]) {
                    best_prev = si;
                }
                dp[il * n_states + si]   = dp[(il - 1) * n_states + best_prev] + (homes[il] == (int) si - 1 ? 1 : 0);
                prev[il * n_states + si] = best_prev;
            }
        }
        size_t cur = 0;
        for (size_t si = 1; si < n_states; si++) {
            if (dp[(n_main - 1) * n_states + si] > dp[(n_main - 1) * n_states + cur]) {
                cur = si;
            }
        }
        a.layers_per_device.assign(n_devices, 0);
        for (int64_t il = (int64_t) n_main - 1; il >= 0; il--) {
            if (cur > 0) {
                a.layers_per_device[cur - 1]++;
            }
            cur = prev[(size_t) il * n_states + cur];
        }
    }

    a.layer_home.clear();
    for (size_t il = 0; il < homes.size(); il++) {
        if (homes[il] != a.layer_device_natural((uint32_t) il, n_layer_all)) {
            a.layer_home[(uint32_t) il] = homes[il];
        }
    }
    for (size_t i = 0; i < inv.tensors.size() && i < a.tensor_device.size(); i++) {
        if (inv.tensors[i].kind == FIT_ADVISOR_TENSOR_TOKEN_EMBD) {
            continue;
        }
        const uint32_t hl = inv.home_layer(i);
        if (hl < homes.size() && a.tensor_device[i] == old_homes[hl]) {
            a.tensor_device[i] = homes[hl];
        }
    }
    return a;
}

int fit_advisor_allocation::layer_device_natural(uint32_t il, uint32_t n_layer_all) const {
    // the layers of a draft model of another architecture sit after the output layer's slot and start on its device
    il = std::min(il, n_layer_all);
    const int32_t ngl = n_gpu_layers();
    const int64_t i_gpu_start = (int64_t) n_layer_all + 1 - ngl;
    if ((int64_t) il < i_gpu_start) {
        return DEV_CPU;
    }
    // walk the per-device blocks
    int64_t off = (int64_t) il - i_gpu_start;
    for (size_t d = 0; d < layers_per_device.size(); d++) {
        if (off < (int64_t) layers_per_device[d]) {
            return (int) d;
        }
        off -= layers_per_device[d];
    }
    return DEV_CPU; // unreachable when il <= n_layer_all
}

int32_t fit_advisor_allocation::n_gpu_layers() const {
    int32_t ret = 0;
    for (const uint32_t n : layers_per_device) {
        ret += (int32_t) n;
    }
    return ret;
}

fit_advisor_allocation fit_advisor_allocation::from_layer_split(const fit_advisor_inventory & inv, const std::vector<std::string> & device_bufts,
                                                                const std::vector<uint32_t> & layers_per_device, uint32_t n_ctx, uint32_t n_slots,
                                                                const std::map<uint32_t, int> & layer_home) {
    fit_advisor_allocation a;
    a.n_ctx   = n_ctx;
    a.n_slots = n_slots;
    a.layers_per_device = layers_per_device;
    a.layers_per_device.resize(device_bufts.size(), 0);
    a.layer_home = layer_home;
    a.cpu_buft   = default_cpu_buft;

    a.tensor_device.resize(inv.tensors.size());
    for (size_t i = 0; i < inv.tensors.size(); i++) {
        a.tensor_device[i] = a.default_device(inv, i);
    }
    return a;
}

int fit_advisor_allocation::default_device(const fit_advisor_inventory & inv, size_t i) const {
    if (inv.tensors[i].kind == FIT_ADVISOR_TENSOR_TOKEN_EMBD) {
        return DEV_CPU; // the loader keeps every model's input layer on the CPU
    }
    return layer_device(inv.home_layer(i), inv.n_layer + inv.n_layer_nextn);
}

fit_advisor_candidate fit_advisor_allocation::to_candidate(const fit_advisor_inventory & inv, const std::vector<std::string> & device_bufts, const std::string & name) const {
    fit_advisor_candidate c;
    c.name         = name;
    c.n_ctx        = n_ctx;
    c.n_slots      = n_slots;
    c.n_ubatch     = n_ubatch;
    c.n_gpu_layers = n_gpu_layers();
    c.spec_mtp     = draft_mtp;
    c.spec_draft_n = draft_mtp ? mtp_draft_n : 0;
    c.flash_attn   = flash_attn;
    c.no_kv_offload = no_kv_offload;
    c.op_offload_min_batch_dev = op_offload_min_batch_dev;

    // -ts as integer layer counts reproduces the blocks exactly, see get_layer_buft_list in llama-model.cpp
    if (device_bufts.size() > 1) {
        for (size_t d = 0; d < device_bufts.size(); d++) {
            c.tensor_split.push_back(d < layers_per_device.size() ? (float) layers_per_device[d] : 0.0f);
        }
    }

    // -ot for every tensor that does not follow its layer, grouped by (device, name suffix) with a layer alternation
    const uint32_t n_layer_all = inv.n_layer + inv.n_layer_nextn;
    static const std::regex re_layer(R"(^blk\.(\d+)\.(.+)$)");

    // per component: each model takes its own overrides (-ot for the main model, -otd for a separate draft)
    struct component_overrides {
        std::map<std::pair<int, std::string>, std::set<uint32_t>> groups; // (device, suffix) -> layers
        std::map<int, std::vector<std::string>> singles;                  // device -> exact names outside the layers
    };
    std::vector<component_overrides> per_comp(std::max<size_t>(1, inv.components.size()));

    for (size_t i = 0; i < inv.tensors.size() && i < tensor_device.size(); i++) {
        const auto & t = inv.tensors[i];
        if (tensor_device[i] == default_device(inv, i)) {
            continue;
        }
        auto & co = per_comp[std::min<size_t>(t.component, per_comp.size() - 1)];
        std::smatch m;
        if (std::regex_match(t.name, m, re_layer)) {
            co.groups[{ tensor_device[i], m[2] }].insert((uint32_t) std::stoul(m[1]));
        } else {
            co.singles[tensor_device[i]].push_back(t.name);
        }
    }

    auto buft_name = [&](int dev) -> std::string {
        return dev == DEV_CPU ? cpu_buft : device_bufts.at(dev);
    };

    // a separate draft model: pinned to its first layer's device (-devd), its own overrides (-otd); the main model has no
    // weights in those layers, so its -old leaves them out
    const bool separate_draft = inv.draft_component() >= 0;
    if (separate_draft && draft_mtp) {
        const int d = layer_device(inv.draft_layer_begin(), n_layer_all);
        c.draft_device = d == DEV_CPU ? std::string("CPU") : device_bufts.at(d);
    }

    // -old for the layers with an explicit home, consecutive layers on the same device grouped into a range
    for (auto it = layer_home.begin(); it != layer_home.end(); ) {
        const uint32_t il  = it->first;
        const int      dev = it->second;
        if (separate_draft && inv.is_draft_layer(il)) {
            ++it;
            continue;
        }
        const std::string dname = dev == DEV_CPU ? std::string("CPU") : device_bufts.at(dev);
        if (il == n_layer_all) {
            c.layer_devices += (c.layer_devices.empty() ? "" : ",") + std::string("output=") + dname;
            ++it;
            continue;
        }
        uint32_t last = il;
        ++it;
        while (it != layer_home.end() && it->first == last + 1 && it->first < n_layer_all &&
               !(separate_draft && inv.is_draft_layer(it->first)) && it->second == dev) {
            last = it->first;
            ++it;
        }
        const std::string range = il == last ? std::to_string(il) : std::to_string(il) + "-" + std::to_string(last);
        c.layer_devices += (c.layer_devices.empty() ? "" : ",") + range + "=" + dname;
    }

    for (size_t ci = 0; ci < per_comp.size(); ci++) {
        std::vector<fit_advisor_override> & out = ci == 0 ? c.overrides : c.draft_overrides;
        for (const auto & [key, layers] : per_comp[ci].groups) {
            std::string alt;
            for (const uint32_t il : layers) {
                alt += (alt.empty() ? "" : "|") + std::to_string(il);
            }
            out.push_back({ R"(^blk\.()" + alt + R"()\.)" + regex_escape(key.second) + "$", buft_name(key.first) });
        }
        for (const auto & [dev, names] : per_comp[ci].singles) {
            for (const auto & n : names) {
                out.push_back({ "^" + regex_escape(n) + "$", buft_name(dev) });
            }
        }
    }
    if (!(separate_draft && draft_mtp)) {
        c.draft_overrides.clear(); // the draft model is not loaded
    }
    return c;
}

std::vector<size_t> fit_advisor_allocation::weight_bytes_per_device(const fit_advisor_inventory & inv, size_t n_devices) const {
    std::vector<size_t> ret(n_devices + 1, 0);
    for (size_t i = 0; i < inv.tensors.size() && i < tensor_device.size(); i++) {
        const int d = tensor_device[i];
        ret[d == DEV_CPU ? n_devices : (size_t) d] += inv.tensors[i].nbytes;
    }
    return ret;
}

std::vector<std::string> fit_advisor_device_names(const fit_advisor_projection & proj) {
    std::vector<std::string> ret;
    for (const auto & d : proj.devices) {
        // the projection names devices as "<name> (<description>)"
        ret.push_back(d.name.substr(0, d.name.find(" (")));
    }
    return ret;
}

std::vector<std::string> fit_advisor_device_bufts(const fit_advisor_projection & proj) {
    // the buffer type is what -ot names; it coincides with the device name on CUDA, Vulkan and SYCL but not on
    // every backend (Metal's device and buffer type are named differently), so look it up in the registry
    std::vector<std::string> ret;
    for (const std::string & name : fit_advisor_device_names(proj)) {
        std::string buft = name;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (name == ggml_backend_dev_name(dev)) {
                if (ggml_backend_buffer_type_t b = ggml_backend_dev_buffer_type(dev)) {
                    buft = ggml_backend_buft_name(b);
                }
                break;
            }
        }
        ret.push_back(buft);
    }
    return ret;
}

namespace {
struct verify_ud {
    const fit_advisor_inventory * inv;
    const fit_advisor_allocation * alloc;
    const std::vector<std::string> * device_bufts;
    std::map<std::string, size_t> index_by_name;
    int n_bad = 0;
    int n_checked = 0;
};
}

int fit_advisor_verify_allocation(const common_params & params, const fit_advisor_inventory & inv, const fit_advisor_allocation & alloc,
                                  const std::vector<std::string> & device_bufts, const fit_advisor_candidate & cand) {
    // same parameter construction as the probe
    common_params p = params;
    std::vector<std::string> patterns;
    std::string error;
    if (!fit_advisor_apply_candidate(p, cand, patterns, error)) {
        LOG_ERR("%s: %s\n", __func__, error.c_str());
        return -1;
    }

    verify_ud ud;
    ud.inv = &inv;
    ud.alloc = &alloc;
    ud.device_bufts = &device_bufts;

    // every loaded model against its own component's tensors: names repeat across components
    auto check = [&](common_params pm, uint32_t component) -> bool {
        llama_model_params mparams = common_model_params_to_llama(pm);
        mparams.no_alloc  = true;
        mparams.load_mode = LLAMA_LOAD_MODE_NONE;
        llama_model * model = common_model_load(pm.model.get_paths(), mparams);
        if (model == nullptr) {
            return false;
        }
        ud.index_by_name.clear();
        for (size_t i = 0; i < inv.tensors.size(); i++) {
            if (inv.tensors[i].component == component) {
                ud.index_by_name[inv.tensors[i].name] = i;
            }
        }
        llama_model_for_each_tensor(model, [](const ggml_tensor * t, void * vud) -> bool {
            verify_ud & u = *(verify_ud *) vud;
            const auto it = u.index_by_name.find(ggml_get_name(t));
            if (it == u.index_by_name.end() || it->second >= u.alloc->tensor_device.size()) {
                return true; // not in the inventory (e.g. a tensor the loader synthesized)
            }
            const int want = u.alloc->tensor_device[it->second];
            const std::string want_buft = want == fit_advisor_allocation::DEV_CPU ? "CPU" : u.device_bufts->at(want);
            std::string got = t->buffer ? ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer)) : "(none)";
            // the CPU may pick a specialised buffer type such as a repacking one; those are host buffers
            const bool got_is_host = t->buffer && ggml_backend_buft_is_host(ggml_backend_buffer_get_type(t->buffer));
            const bool ok = got == want_buft || (want == fit_advisor_allocation::DEV_CPU && got_is_host);
            u.n_checked++;
            if (!ok) {
                u.n_bad++;
                if (u.n_bad <= 20) {
                    LOG_WRN("%s: %s expected on %s, loader put it on %s\n", __func__, ggml_get_name(t), want_buft.c_str(), got.c_str());
                }
            }
            return true;
        }, &ud);
        llama_model_free(model);
        return true;
    };

    if (!check(p, 0)) {
        LOG_ERR("%s: no_alloc load failed for candidate %s\n", __func__, cand.name.c_str());
        return -1;
    }
    const int dc = inv.draft_component();
    if (dc >= 0 && cand.spec_mtp && p.speculative.has_dft() && !check(common_base_params_to_speculative(p), (uint32_t) dc)) {
        LOG_ERR("%s: no_alloc load of the draft model failed for candidate %s\n", __func__, cand.name.c_str());
        return -1;
    }

    LOG_INF("%s: %s: %d tensors checked, %d misplaced\n", __func__, cand.name.c_str(), ud.n_checked, ud.n_bad);
    return ud.n_bad;
}
