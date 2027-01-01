#include "search.h"
#include "solve.h"

#include "ggml.h"

#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <numeric>

namespace {

constexpr int64_t UNIT = 1024 * 1024; // memory granularity of the budgets

std::string cell_name(const std::vector<uint32_t> & part, uint32_t ub, uint32_t slots) {
    std::string n = "search";
    for (size_t d = 0; d < part.size(); d++) {
        n += (d ? "/" : "-") + std::to_string(part[d]);
    }
    return n + "-ub" + std::to_string(ub) + "-np" + std::to_string(slots);
}

std::string key_name(uint32_t ub, uint32_t slots, bool draft) {
    return "ub" + std::to_string(ub) + "-np" + std::to_string(slots) + (draft ? "-mtp" : "");
}

std::string alloc_name(const fit_advisor_allocation & a, uint32_t n_layer_all) {
    std::string ret = cell_name(a.layers_per_device, a.n_ubatch, a.n_slots);
    for (auto it = a.layer_home.begin(); it != a.layer_home.end(); ) {
        const uint32_t il  = it->first;
        const int      dev = it->second;
        if (il > n_layer_all && !a.draft_mtp) {
            ++it;
            continue;
        }
        const std::string dstr = dev < 0 ? "cpu" : std::to_string(dev);
        if (il == n_layer_all) {
            ret += "-Lout:" + dstr;
            ++it;
            continue;
        }
        if (il > n_layer_all) {
            uint32_t last = il;
            ++it;
            while (it != a.layer_home.end() && it->first == last + 1 && it->second == dev) {
                last = it->first;
                ++it;
            }
            ret += "-Ldft:" + dstr;
            continue;
        }
        uint32_t last = il;
        ++it;
        while (it != a.layer_home.end() && it->first == last + 1 && it->first < n_layer_all && it->second == dev) {
            last = it->first;
            ++it;
        }
        ret += "-L" + std::to_string(il) + (last > il ? "-" + std::to_string(last) : "") + ":" + dstr;
    }
    if (a.draft_mtp) {
        ret += "-mtp";
    }
    if (a.flash_attn >= 0) {
        ret += a.flash_attn ? "-fa" : "-nofa";
    }
    if (a.no_kv_offload) {
        ret += "-nkvo";
    }
    for (size_t d = 0; d < a.op_offload_min_batch_dev.size(); d++) {
        const int32_t v = a.op_offload_min_batch_dev[d];
        if (v > 0) {
            ret += "-off" + std::to_string(d) + (v >= FIT_ADVISOR_OFFLOAD_NEVER ? "never" : std::to_string(v));
        }
    }
    return ret;
}

struct searcher {
    const fit_advisor_inventory & inv;
    fit_advisor_probe & probe;
    const std::vector<std::string> & device_bufts;
    const fit_advisor_graph_profile & gp;
    const std::vector<fit_advisor_cost_device> & cost_devs;
    const fit_advisor_pair_table & pairs;
    const fit_advisor_workload & wl_base;
    const fit_advisor_search_options & opts;

    size_t   nd;
    uint32_t n_layer_all;
    uint32_t ngl_max;
    int      n_probes = 0;

    searcher(const fit_advisor_inventory & inv_, fit_advisor_probe & probe_, const std::vector<std::string> & bufts,
             const fit_advisor_graph_profile & gp_, const std::vector<fit_advisor_cost_device> & cd,
             const fit_advisor_pair_table & pr, const fit_advisor_workload & wl, const fit_advisor_search_options & o) :
        inv(inv_), probe(probe_), device_bufts(bufts), gp(gp_), cost_devs(cd), pairs(pr), wl_base(wl), opts(o) {
        nd = device_bufts.size();
        n_layer_all = inv.n_layer + inv.n_layer_nextn;
        ngl_max = n_layer_all + 1;
    }

    fit_advisor_workload workload(uint32_t ub, bool draft_mtp) const {
        fit_advisor_workload wl = wl_base;
        wl.n_ubatch = ub;
        wl.use_mtp  = draft_mtp;
        return wl;
    }
    fit_advisor_workload workload(const fit_advisor_allocation & a) const {
        fit_advisor_workload wl = workload(a.n_ubatch, a.draft_mtp);
        wl.op_offload_min_batch_dev = a.op_offload_min_batch_dev;
        return wl;
    }
    bool mtp_searchable() const {
        return wl_base.use_mtp && inv.n_layer_draft() > 0;
    }

    bool tensor_counts(size_t i, const fit_advisor_workload & wl) const {
        return !(inv.is_draft(i) && !wl.use_mtp);
    }

    const fit_advisor_projection & probe_alloc(const fit_advisor_allocation & a, const std::string & name) {
        const fit_advisor_projection & pj = probe.run(a.to_candidate(inv, device_bufts, name));
        n_probes++;
        if (pj.ok) {
            for (size_t d = 0; d < nd && d < pj.devices.size(); d++) {
                const auto & pd = pj.devices[d];
                LOG_DBG("%s: probe %s %s: model %.0f ctx %.0f cmp %.0f scratch %.0f margin %.0f -> left %.0f MiB%s\n", __func__,
                    name.c_str(), pd.name.c_str(), pd.model / (1024.0 * 1024), pd.context / (1024.0 * 1024), pd.compute / (1024.0 * 1024),
                    pd.scratch / (1024.0 * 1024), pd.margin / (1024.0 * 1024), pd.projected_free() / (1024.0 * 1024), pd.fits() ? "" : " OVER");
            }
        }
        return pj;
    }

    using group = fit_advisor_group;

    bool tensor_used(size_t i) const {
        return i < gp.use_tg.size() && gp.use_tg[i].op != 0;
    }

    // fallback rule: a tensor whose cost is not measured on every device and the CPU is never moved away from its layer
    bool tensor_decidable(size_t i) const {
        if (i >= gp.use_tg.size()) {
            return false;
        }
        const auto & t = inv.tensors[i];
        auto known_on = [&](int dev) {
            return fit_advisor_tensor_cost_known(inv, t, gp.use_tg[i], dev, cost_devs)
                && fit_advisor_tensor_cost_known(inv, t, gp.use_pp[i], dev, cost_devs);
        };
        if (!known_on(fit_advisor_allocation::DEV_CPU)) {
            return false;
        }
        for (size_t d = 0; d < nd; d++) {
            if (!known_on((int) d)) {
                return false;
            }
        }
        return true;
    }

    bool tensor_large(size_t i) const {
        return inv.tensors[i].nbytes >= (size_t) UNIT;
    }

    // movable groups across all layers: expert stacks of a layer move together; by default dense attention
    // and dense/shared FFN tensors of a layer also group cleanly per functional block (avoiding splintered
    // intra-block PCIe hops while keeping full per-layer flexibility). fine_tensor_placement splits every >=1 MiB tensor.
    std::vector<group> build_groups(const fit_advisor_workload & wl, bool include_fine = false) const {
        std::map<uint32_t, group> exps_by_layer;
        std::map<uint32_t, group> attn_by_layer;
        std::map<uint32_t, group> ffn_by_layer;
        std::vector<group> ret;
        const bool split_individual = include_fine || opts.fine_tensor_placement;
        for (size_t i = 0; i < inv.tensors.size(); i++) {
            const auto & t = inv.tensors[i];
            if (!tensor_counts(i, wl) || t.layer < 0 || !tensor_used(i) || !tensor_large(i)) {
                continue;
            }
            // a separate draft model is loaded on one device (-devd): its tensors stay with it
            if (inv.draft_component() >= 0 && inv.is_draft(i)) {
                continue;
            }
            if (!tensor_decidable(i)) {
                continue;
            }
            const uint32_t il = (uint32_t) t.layer;
            if (t.kind == FIT_ADVISOR_TENSOR_FFN_EXPS) {
                auto & g = exps_by_layer[il];
                g.idx.push_back(i);
                g.bytes += t.nbytes;
                g.max_tensor_bytes = std::max(g.max_tensor_bytes, t.nbytes);
                g.layer = il;
            } else if (!split_individual && t.kind == FIT_ADVISOR_TENSOR_ATTN) {
                auto & g = attn_by_layer[il];
                g.idx.push_back(i);
                g.bytes += t.nbytes;
                g.max_tensor_bytes = std::max(g.max_tensor_bytes, t.nbytes);
                g.layer = il;
            } else if (!split_individual && t.kind == FIT_ADVISOR_TENSOR_FFN) {
                auto & g = ffn_by_layer[il];
                g.idx.push_back(i);
                g.bytes += t.nbytes;
                g.max_tensor_bytes = std::max(g.max_tensor_bytes, t.nbytes);
                g.layer = il;
            } else {
                ret.push_back({ { i }, t.nbytes, t.nbytes, il });
            }
        }
        for (auto & [il, g] : attn_by_layer) {
            ret.push_back(g);
        }
        for (auto & [il, g] : ffn_by_layer) {
            ret.push_back(g);
        }
        for (auto & [il, g] : exps_by_layer) {
            ret.push_back(g);
        }
        return ret;
    }

    double score(const fit_advisor_cost & c, const fit_advisor_workload & wl) const {
        return wl.throughput ? -c.gen_tokens_per_s * 1e6 : c.score();
    }

    // contiguous re-homed layer ranges (-old entries) plus tensor groups placed away from their layer's home
    size_t complexity(const fit_advisor_allocation & a) const {
        size_t n = 0;
        const bool separate_draft = inv.draft_component() >= 0;
        for (auto it = a.layer_home.begin(); it != a.layer_home.end(); ) {
            const uint32_t il  = it->first;
            const int      dev = it->second;
            if (separate_draft && inv.is_draft_layer(il)) {
                ++it;
                continue;
            }
            n++;
            if (il >= n_layer_all) {
                ++it;
                continue;
            }
            uint32_t last = il;
            ++it;
            while (it != a.layer_home.end() && it->first == last + 1 && it->first < n_layer_all &&
                   !(separate_draft && inv.is_draft_layer(it->first)) && it->second == dev) {
                last = it->first;
                ++it;
            }
        }
        std::vector<bool> exps_away(inv.layers.size() + 1, false);
        for (size_t i = 0; i < inv.tensors.size(); i++) {
            const auto & t = inv.tensors[i];
            if (t.layer < 0 || (size_t) t.layer >= exps_away.size() || (inv.is_draft(i) && !a.draft_mtp)) {
                continue;
            }
            if (a.tensor_device[i] == a.layer_device(inv.home_layer(i), n_layer_all)) {
                continue;
            }
            if (t.kind == FIT_ADVISOR_TENSOR_FFN_EXPS) {
                if (!exps_away[t.layer]) {
                    exps_away[t.layer] = true;
                    n++;
                }
            } else {
                n++;
            }
        }
        return n;
    }

    double ranked(const fit_advisor_allocation & a, const fit_advisor_cost & c, const fit_advisor_workload & wl) const {
        const double s = score(c, wl);
        return s + opts.layout_bias * std::fabs(s) * (double) complexity(a);
    }

    fit_advisor_allocation canonicalize(const fit_advisor_allocation & a) const {
        const size_t n_total = a.draft_mtp ? std::max<size_t>((size_t) n_layer_all + 1, inv.layers.size()) : (size_t) n_layer_all + 1;
        std::vector<int> homes(n_total, fit_advisor_allocation::DEV_CPU);
        for (size_t il = 0; il < n_total; il++) {
            homes[il] = a.layer_device((uint32_t) il, n_layer_all);
        }
        fit_advisor_allocation out = a.with_layer_homes(inv, nd, homes);
        out.tensor_device = a.tensor_device;
        return out;
    }
};

} // namespace

static void finish_result(fit_advisor_search_result & best, const fit_advisor_allocation & alloc_in, const fit_advisor_workload & wl,
                          const fit_advisor_projection & proj, const fit_advisor_inventory & inv, const fit_advisor_graph_profile & gp,
                          const std::vector<fit_advisor_cost_device> & cost_devs, const fit_advisor_pair_table & pairs,
                          const std::vector<std::string> & device_bufts, const fit_advisor_workload & wl_base, int n_probes, int n_solves) {
    const uint32_t n_layer_all = inv.n_layer + inv.n_layer_nextn;
    const fit_advisor_allocation alloc = alloc_in;
    best.ok    = true;
    best.alloc = alloc;
    best.wl    = wl;
    best.proj  = proj;
    best.cost  = fit_advisor_cost_estimate(inv, best.alloc, best.proj, gp, cost_devs, pairs, best.wl);
    best.alloc.mtp_draft_n = best.cost.mtp_draft_n;
    best.wl.mtp_draft_n    = best.cost.mtp_draft_n;
    if (best.alloc.draft_mtp && best.cost.mtp_draft_n == 0) {
        const std::vector<double> by_depth = best.cost.mtp_depth_tok_s;
        best.alloc.draft_mtp = false;
        best.wl.use_mtp      = false;
        best.cost = fit_advisor_cost_estimate(inv, best.alloc, best.proj, gp, cost_devs, pairs, best.wl);
        best.cost.mtp_depth_tok_s = by_depth;
    }
    if (!best.alloc.draft_mtp && wl_base.use_mtp && inv.n_layer_draft() > 0 && best.cost.mtp_depth_tok_s.empty()) {
        fit_advisor_allocation a_mtp = best.alloc;
        a_mtp.draft_mtp = true;
        fit_advisor_workload wl_mtp = best.wl;
        wl_mtp.use_mtp = true;
        const fit_advisor_cost c_mtp = fit_advisor_cost_estimate(inv, a_mtp, best.proj, gp, cost_devs, pairs, wl_mtp);
        if (c_mtp.ok) {
            best.cost.mtp_depth_tok_s = c_mtp.mtp_depth_tok_s;
        }
    }
    best.name     = alloc_name(best.alloc, n_layer_all);
    best.cand     = best.alloc.to_candidate(inv, device_bufts, best.name);
    best.cand.host_model_bytes = best.proj.host.model;
    best.cand.host_ram_bytes   = best.proj.host.total;
    best.n_probes = n_probes;
    best.n_solves = n_solves;
}

fit_advisor_search_result fit_advisor_search(const fit_advisor_inventory & inv, fit_advisor_probe & probe,
                                             const std::vector<std::string> & device_bufts,
                                             const fit_advisor_graph_profile & gp,
                                             const std::vector<fit_advisor_cost_device> & cost_devs,
                                             const fit_advisor_pair_table & pairs,
                                             const fit_advisor_workload & wl_base,
                                             const fit_advisor_search_options & opts) {
    fit_advisor_search_result best;
    searcher S(inv, probe, device_bufts, gp, cost_devs, pairs, wl_base, opts);
    const size_t nd = S.nd;
    if (nd == 0) {
        LOG_WRN("%s: no devices, nothing to place\n", __func__);
        return best;
    }

    // reference splits for calibrating the memory model: free-memory proportional, and fastest-card-only (measuring store-only compute on the other cards)
    std::vector<uint32_t> part_ref(nd, 0);
    std::vector<uint32_t> part_store(nd, 0);
    {
        const fit_advisor_projection & p0 = probe.run(
            fit_advisor_allocation::from_layer_split(inv, device_bufts, std::vector<uint32_t>(nd, 0), opts.n_ctx, 1)
                .to_candidate(inv, device_bufts, "search-base"));
        S.n_probes++;
        std::vector<double> w_free(nd, 1.0);
        if (p0.ok) {
            for (size_t d = 0; d < nd; d++) {
                w_free[d] = std::max<double>(1.0, (double) p0.devices[d].free);
            }
        }
        const double sum = std::accumulate(w_free.begin(), w_free.end(), 0.0);
        uint32_t assigned = 0;
        size_t last = 0;
        for (size_t d = 0; d < nd; d++) {
            part_ref[d] = (uint32_t) std::floor(S.ngl_max * w_free[d] / sum);
            assigned += part_ref[d];
            if (w_free[d] > 0) {
                last = d;
            }
        }
        part_ref[last] += S.ngl_max - assigned;

        size_t fastest = 0;
        for (size_t d = 1; d < nd; d++) {
            if (fit_advisor_device_rate(cost_devs[d]) > fit_advisor_device_rate(cost_devs[fastest])) {
                fastest = d;
            }
        }
        part_store[fastest] = S.ngl_max;
    }

    std::vector<uint32_t> slot_options;
    for (uint32_t s = 1; s <= std::max<uint32_t>(1, opts.max_slots); s *= 2) {
        slot_options.push_back(s);
    }

    struct solved_key {
        bool ok = false;
        fit_advisor_allocation alloc;
        fit_advisor_projection proj;
        fit_advisor_workload   wl;
        fit_advisor_cost       cost;
        double score = 0;
        uint32_t ub = 0, slots = 1;
        bool draft = false;
        bool verified = false;
    };
    int n_solves = 0;
    const uint32_t n_layer_all = S.n_layer_all;

    struct seed_state {
        std::vector<int> block_homes;
        std::vector<int> group_devs;
    };
    std::map<bool, seed_state> last_seed;

    // three probes per (ubatch, drafting) measure context per layer, layer/store/copy compute buffers, and layer/store scratch
    struct overhead_model {
        bool ok = false;
        std::vector<std::string> names;
        std::vector<int64_t> free, margin, scratch_layers, scratch_store, compute_layers, compute_copies, compute_store;
        std::vector<int64_t> copies_ref_bytes;
        int64_t ctx_per_layer            = 0;
        int64_t ctx_per_draft_layer      = 0;
        int64_t host_ctx_per_layer       = 0;
        int64_t host_ctx_per_draft_layer = 0;
        uint32_t n_ctx_train = 0;
    };
    std::map<std::pair<uint32_t, bool>, overhead_model> models;

    auto base_alloc = [&](const std::vector<uint32_t> & part, uint32_t ub, uint32_t slots, bool draft) {
        fit_advisor_allocation base = fit_advisor_allocation::from_layer_split(inv, device_bufts, part, opts.n_ctx, slots);
        base.n_ubatch      = ub;
        base.draft_mtp     = draft;
        base.flash_attn    = opts.base_flash_attn;
        base.no_kv_offload = opts.base_no_kv_offload;
        base.op_offload_min_batch_dev = wl_base.op_offload_min_batch_dev;
        if (base.op_offload_min_batch_dev.empty() && wl_base.op_offload_min_batch > 0) {
            base.op_offload_min_batch_dev.assign(nd, wl_base.op_offload_min_batch);
        }
        return base;
    };
    auto layers_on = [&](const fit_advisor_allocation & a, std::vector<uint32_t> & per_trunk, std::vector<uint32_t> & per_draft,
                         uint32_t & cpu_trunk, uint32_t & cpu_draft) {
        per_trunk.assign(nd, 0);
        per_draft.assign(nd, 0);
        cpu_trunk = 0;
        cpu_draft = 0;
        for (uint32_t il = 0; il < inv.layers.size(); il++) {
            if (il == n_layer_all) {
                continue;
            }
            const bool is_dft = inv.is_draft_layer(il);
            if (is_dft && (!a.draft_mtp || inv.draft_shares_kv())) {
                continue;
            }
            const int d = a.layer_device(il, n_layer_all);
            if (d >= 0 && (size_t) d < nd) {
                if (is_dft) {
                    per_draft[d]++;
                } else {
                    per_trunk[d]++;
                }
            } else {
                if (is_dft) {
                    cpu_draft++;
                } else {
                    cpu_trunk++;
                }
            }
        }
    };

    auto build_model = [&](uint32_t ub, bool draft) -> overhead_model {
        overhead_model m;
        const uint32_t slots = 1;
        fit_advisor_allocation a1 = base_alloc(part_ref, ub, slots, draft);
        const fit_advisor_workload wl1 = S.workload(a1);
        const fit_advisor_projection & p1 = S.probe_alloc(a1, cell_name(part_ref, ub, slots) + (draft ? "-mtp" : "") + "-home");
        if (!p1.ok) {
            return m;
        }
        m.names.resize(nd);
        m.free.assign(nd, 0);
        m.margin.assign(nd, 0);
        m.scratch_layers.assign(nd, 0);
        m.scratch_store.assign(nd, -1);
        m.compute_layers.assign(nd, 0);
        m.compute_copies.assign(nd, 0);
        m.compute_store.assign(nd, -1);
        m.copies_ref_bytes.assign(nd, 0);
        m.n_ctx_train = p1.n_ctx_train;

        int64_t ctx_sum = 0;
        for (size_t d = 0; d < nd && d < p1.devices.size(); d++) {
            m.names[d]          = p1.devices[d].name;
            m.free[d]           = p1.devices[d].free;
            m.margin[d]         = p1.devices[d].margin;
            m.scratch_layers[d] = (int64_t) p1.devices[d].scratch;
            m.compute_layers[d] = (int64_t) p1.devices[d].compute;
            ctx_sum            += (int64_t) p1.devices[d].context;
        }
        const bool has_dft_kv = draft && inv.n_layer_draft() > 0 && !inv.draft_shares_kv();
        const double dft_share = has_dft_kv ? inv.draft_kv_share() : 0.0;
        if (a1.no_kv_offload) {
            const double h_ctx = (double) p1.host.context;
            m.host_ctx_per_layer       = inv.n_layer > 0 ? (int64_t) std::llround(h_ctx * (1.0 - dft_share) / inv.n_layer) : 0;
            m.host_ctx_per_draft_layer = has_dft_kv ? (int64_t) std::llround(h_ctx * dft_share / inv.n_layer_draft()) : 0;
        } else {
            m.ctx_per_layer            = inv.n_layer > 0 ? (int64_t) std::llround((double) ctx_sum * (1.0 - dft_share) / inv.n_layer) : 0;
            m.ctx_per_draft_layer      = has_dft_kv ? (int64_t) std::llround((double) ctx_sum * dft_share / inv.n_layer_draft()) : 0;
            m.host_ctx_per_layer       = m.ctx_per_layer;
            m.host_ctx_per_draft_layer = m.ctx_per_draft_layer;
        }

        // every movable group on the CPU: measure the copy slot each card adds to its compute buffer
        fit_advisor_allocation b1 = a1;
        int64_t global_max_ref = 0;
        for (const auto & g : S.build_groups(wl1)) {
            const int home = a1.layer_device(g.layer, n_layer_all);
            global_max_ref = std::max<int64_t>(global_max_ref, (int64_t) g.max_tensor_bytes);
            for (const size_t i : g.idx) {
                b1.tensor_device[i] = fit_advisor_allocation::DEV_CPU;
            }
            if (home >= 0 && (size_t) home < nd) {
                m.copies_ref_bytes[home] = std::max<int64_t>(m.copies_ref_bytes[home], (int64_t) g.max_tensor_bytes);
            }
        }
        const fit_advisor_projection & pb = S.probe_alloc(b1, cell_name(part_ref, ub, slots) + (draft ? "-mtp" : "") + "-cpu");
        if (pb.ok) {
            int64_t max_copies = 0;
            for (size_t d = 0; d < nd && d < pb.devices.size(); d++) {
                m.compute_copies[d] = std::max<int64_t>(0, (int64_t) pb.devices[d].compute - m.compute_layers[d]);
                m.scratch_layers[d] = std::max<int64_t>(m.scratch_layers[d], (int64_t) pb.devices[d].scratch);
                max_copies          = std::max(max_copies, m.compute_copies[d]);
            }
            for (size_t d = 0; d < nd; d++) {
                if (m.copies_ref_bytes[d] == 0 && global_max_ref > 0) {
                    m.copies_ref_bytes[d] = global_max_ref;
                    m.compute_copies[d]   = max_copies;
                }
            }
        }

        // cards without layers that hold offloaded weights only
        if (nd > 1 && part_store != part_ref) {
            fit_advisor_allocation a2 = base_alloc(part_store, ub, slots, draft);
            std::vector<uint32_t> pt2, pd2;
            uint32_t ct2, cd2;
            layers_on(a2, pt2, pd2, ct2, cd2);
            std::vector<int64_t> room(nd, 0);
            for (size_t d = 0; d < nd; d++) {
                room[d] = (pt2[d] + pd2[d] == 0) ? m.free[d] - m.margin[d] - (int64_t) (1024 * UNIT) : 0;
            }
            const std::vector<searcher::group> gs = S.build_groups(S.workload(a2));
            for (int pass = 0; pass < 2; pass++) {
                for (const auto & g : gs) {
                    const bool is_exp = inv.tensors[g.idx[0]].kind == FIT_ADVISOR_TENSOR_FFN_EXPS;
                    if ((pass == 0) != is_exp) {
                        continue;
                    }
                    for (size_t d = 0; d < nd; d++) {
                        if (pt2[d] + pd2[d] == 0 && room[d] >= (int64_t) g.bytes) {
                            for (const size_t i : g.idx) {
                                a2.tensor_device[i] = (int) d;
                            }
                            room[d] -= (int64_t) g.bytes;
                            break;
                        }
                    }
                }
            }
            const fit_advisor_projection & ps = S.probe_alloc(a2, cell_name(part_store, ub, slots) + (draft ? "-mtp" : "") + "-store");
            if (ps.ok) {
                int64_t measured_store_cmp = -1;
                int64_t measured_store_scr = -1;
                for (size_t d = 0; d < nd && d < ps.devices.size(); d++) {
                    if (pt2[d] + pd2[d] == 0 && ps.devices[d].model > 0) {
                        m.compute_store[d] = (int64_t) ps.devices[d].compute;
                        m.scratch_store[d] = (int64_t) ps.devices[d].scratch;
                        measured_store_cmp = std::max(measured_store_cmp, m.compute_store[d]);
                        measured_store_scr = std::max(measured_store_scr, m.scratch_store[d]);
                    }
                }
                if (measured_store_cmp >= 0) {
                    for (size_t d = 0; d < nd; d++) {
                        if (m.compute_store[d] < 0) {
                            m.compute_store[d] = measured_store_cmp;
                        }
                        if (m.scratch_store[d] < 0) {
                            m.scratch_store[d] = measured_store_scr;
                        }
                    }
                }
            }
        }
        for (size_t d = 0; d < nd; d++) {
            if (m.compute_store[d] < 0) {
                m.compute_store[d] = *std::max_element(m.compute_layers.begin(), m.compute_layers.end());
            }
            if (m.scratch_store[d] < 0) {
                m.scratch_store[d] = m.scratch_layers[d];
            }
        }
        m.ok = true;
        return m;
    };

    auto model_for = [&](uint32_t ub, bool draft) -> const overhead_model & {
        auto it = models.find({ ub, draft });
        if (it == models.end()) {
            it = models.emplace(std::make_pair(ub, draft), build_model(ub, draft)).first;
        }
        return it->second;
    };

    auto project = [&](const fit_advisor_allocation & a, const overhead_model & m) -> fit_advisor_projection {
        fit_advisor_projection pj;
        pj.ok = m.ok;
        pj.n_ctx_train = m.n_ctx_train;
        std::vector<uint32_t> pt, pd_dft;
        uint32_t ct, cd_dft;
        layers_on(a, pt, pd_dft, ct, cd_dft);
        std::vector<size_t>  weights(nd, 0);
        std::vector<int64_t> copied(nd, 0);
        for (size_t i = 0; i < inv.tensors.size() && i < a.tensor_device.size(); i++) {
            const auto & t = inv.tensors[i];
            if (inv.is_draft(i) && !a.draft_mtp) {
                continue;
            }
            const int d = a.tensor_device[i];
            if (d >= 0 && (size_t) d < nd) {
                weights[d] += t.nbytes;
            } else if (t.layer >= 0) {
                const int home = a.layer_device(inv.home_layer(i), n_layer_all);
                if (home >= 0 && (size_t) home < nd) {
                    copied[home] = std::max<int64_t>(copied[home], (int64_t) t.nbytes);
                }
            }
        }
        for (uint32_t c = 0; c < inv.components.size(); c++) {
            if (c > 0 && !a.draft_mtp) {
                continue;
            }
            const int d = a.layer_device(c > 0 ? inv.draft_layer_begin() : n_layer_all, n_layer_all);
            if (d >= 0 && (size_t) d < nd) {
                weights[d] += inv.tied_head_bytes(c);
            }
        }
        pj.devices.resize(nd);
        for (size_t d = 0; d < nd; d++) {
            auto & pd = pj.devices[d];
            pd.name    = m.names[d];
            pd.free    = m.free[d];
            pd.margin  = m.margin[d];
            pd.model   = weights[d];
            pd.context = a.no_kv_offload ? 0 : (size_t) (m.ctx_per_layer * pt[d] + m.ctx_per_draft_layer * pd_dft[d]);
            const uint32_t n_layers_d = pt[d] + pd_dft[d];
            const double copy_share = copied[d] > 0 && m.copies_ref_bytes[d] > 0
                ? std::min(1.0, (double) copied[d] / (double) m.copies_ref_bytes[d]) : 0.0;
            pd.compute = n_layers_d > 0 ? (size_t) (m.compute_layers[d] + copy_share * m.compute_copies[d])
                                        : (weights[d] > 0 ? (size_t) m.compute_store[d] : 0);
            pd.scratch = n_layers_d > 0 ? (size_t) m.scratch_layers[d]
                                        : (weights[d] > 0 ? (size_t) m.scratch_store[d] : 0);
        }
        if (a.no_kv_offload) {
            uint32_t tot_t = ct, tot_d = cd_dft;
            for (size_t d = 0; d < nd; d++) {
                tot_t += pt[d];
                tot_d += pd_dft[d];
            }
            pj.host.context = (size_t) (m.host_ctx_per_layer * tot_t + m.host_ctx_per_draft_layer * tot_d);
        } else {
            pj.host.context = (size_t) (m.host_ctx_per_layer * ct + m.host_ctx_per_draft_layer * cd_dft);
        }
        return pj;
    };

    auto budget_of = [&](const overhead_model & m) {
        std::vector<int64_t> b(nd, 0);
        for (size_t d = 0; d < nd; d++) {
            b[d] = m.free[d] - m.margin[d] - (int64_t) (64 * UNIT);
        }
        return b;
    };

    auto eval_key = [&](uint32_t ub, uint32_t slots, bool draft, const std::vector<int64_t> * budget_override) -> solved_key {
        solved_key out;
        const overhead_model & m = model_for(ub, draft);
        if (!m.ok) {
            return out;
        }
        fit_advisor_allocation base = base_alloc(part_ref, ub, slots, draft);
        const std::string name = key_name(ub, slots, draft);
        best.n_cells++;

        fit_advisor_solve_input in;
        in.inv = &inv;
        in.gp = &gp;
        in.devices = &cost_devs;
        in.pairs = &pairs;
        in.device_bufts = &device_bufts;
        const fit_advisor_workload wl = S.workload(base);
        in.wl   = &wl;
        in.base = base;
        in.groups               = S.build_groups(wl);
        std::vector<int64_t> total_layers(nd, 0);
        std::vector<int64_t> total_store(nd, 0);
        for (size_t d = 0; d < nd; d++) {
            total_layers[d] = m.compute_layers[d] + m.scratch_layers[d];
            total_store[d]  = m.compute_store[d]  + m.scratch_store[d];
        }
        in.budget               = budget_override ? *budget_override : budget_of(m);
        in.compute_layers       = std::move(total_layers);
        in.compute_copies       = m.compute_copies;
        in.compute_store        = std::move(total_store);
        in.copies_ref_bytes     = m.copies_ref_bytes;
        in.ctx_per_layer        = m.ctx_per_layer;
        in.ctx_per_draft_layer  = m.ctx_per_draft_layer;
        in.n_ctx_train          = m.n_ctx_train;
        in.move_penalty_frac    = opts.layout_bias;
        auto seed_it = last_seed.find(draft);
        if (seed_it != last_seed.end()) {
            in.seed_block_homes = &seed_it->second.block_homes;
            in.seed_group_devs  = &seed_it->second.group_devs;
        }

        fit_advisor_solve_result sol = fit_advisor_solve_placement(in);
        n_solves++;
        if (sol.ok) {
            last_seed[draft] = { sol.block_homes, sol.group_devs };
        }
        if (!sol.ok) {
            LOG_INF("%s: key %-28s %s\n", __func__, name.c_str(), sol.error.c_str());
            return out;
        }
        out.wl   = S.workload(sol.alloc);
        out.proj = project(sol.alloc, m);
        out.cost = fit_advisor_cost_estimate(inv, sol.alloc, out.proj, gp, cost_devs, pairs, out.wl);
        if (!out.cost.ok) {
            return out;
        }
        out.ok    = true;
        out.alloc = sol.alloc;
        out.score = S.ranked(out.alloc, out.cost, out.wl);
        out.ub    = ub;
        out.slots = slots;
        out.draft = draft;
        LOG_INF("%s: key %-28s gen %6.2f tok/s, pp %6.0f tok/s, request %7.2f s, %d blocks, %d groups, %s in %.1f s\n",
            __func__, alloc_name(out.alloc, n_layer_all).c_str(),
            out.cost.gen_tokens_per_s, out.cost.prompt_tokens_per_s, out.cost.t_request_us * 1e-6,
            sol.n_blocks, sol.n_groups, sol.optimal ? "optimal" : "feasible", sol.t_solve_s);
        return out;
    };

    std::vector<bool> draft_options = { false };
    if (S.mtp_searchable()) {
        draft_options = { true, false };
    }
    std::vector<solved_key> pool;
    solved_key best_key;
    for (const uint32_t ub : opts.ubatch_options) {
        for (const uint32_t slots : slot_options) {
            for (const bool draft : draft_options) {
                solved_key r = eval_key(ub, slots, draft, nullptr);
                if (r.ok) {
                    pool.push_back(r);
                    if (!best_key.ok || r.score < best_key.score) {
                        best_key = r;
                        LOG_INF("%s:   <- best so far\n", __func__);
                    }
                }
            }
        }
    }
    if (!best_key.ok) {
        LOG_WRN("%s: no key has a feasible placement\n", __func__);
        best.n_probes = S.n_probes;
        return best;
    }

    // polish under the full nonlinear cost model: single-layer re-homes, boundary/unequal layer swaps, and single-group tensor moves
    auto polish = [&](solved_key & key, const std::vector<int64_t> & budget) {
        const overhead_model & m = model_for(key.ub, key.draft);
        fit_advisor_allocation cur = key.alloc;
        const fit_advisor_workload & wl = key.wl;
        double cur_score = key.score;
        fit_advisor_cost cur_cost = key.cost;
        fit_advisor_projection cur_proj = key.proj;
        const std::vector<searcher::group> groups = S.build_groups(wl);
        const bool separate_draft = inv.draft_component() >= 0;
        const bool active_draft   = key.draft && inv.n_layer_draft() > 0;

        auto fits = [&](const fit_advisor_projection & pj) {
            for (size_t d = 0; d < nd && d < pj.devices.size(); d++) {
                const auto & pd = pj.devices[d];
                if ((int64_t) (pd.model + pd.context + pd.compute + pd.scratch) > budget[d]) {
                    return false;
                }
            }
            return true;
        };
        auto try_move = [&](const fit_advisor_allocation & cand_in) -> bool {
            const fit_advisor_allocation nxt = S.canonicalize(cand_in);
            const fit_advisor_projection pj = project(nxt, m);
            if (!fits(pj)) {
                return false;
            }
            const fit_advisor_cost c = fit_advisor_cost_estimate(inv, nxt, pj, gp, cost_devs, pairs, wl);
            if (!c.ok) {
                return false;
            }
            const double sc = S.ranked(nxt, c, wl);
            if (sc < cur_score - 1.0) {
                cur = nxt;
                cur_score = sc;
                cur_cost  = c;
                cur_proj  = pj;
                return true;
            }
            return false;
        };

        int n_moves = 0;
        for (int pass = 0; pass < 3; pass++) {
            bool any = false;
            for (uint32_t il = 0; il < inv.n_layer; il++) {
                const int from = cur.layer_device(il, n_layer_all);
                for (int to = -1; to < (int) nd; to++) {
                    if (to != from && try_move(cur.with_layer_home(inv, il, to))) {
                        any = true;
                        n_moves++;
                        break;
                    }
                }
            }
            {
                const int from = cur.layer_device(n_layer_all, n_layer_all);
                for (int to = -1; to < (int) nd; to++) {
                    if (to == from) {
                        continue;
                    }
                    fit_advisor_allocation nxt = cur.with_layer_home(inv, n_layer_all, to);
                    if (!separate_draft) {
                        for (uint32_t il = inv.n_layer; il < n_layer_all; il++) {
                            nxt = nxt.with_layer_home(inv, il, to);
                        }
                    }
                    if (try_move(nxt)) {
                        any = true;
                        n_moves++;
                        break;
                    }
                }
                if (separate_draft && active_draft) {
                    const uint32_t d0 = inv.draft_layer_begin();
                    const int dfrom = cur.layer_device(d0, n_layer_all);
                    for (int to = -1; to < (int) nd; to++) {
                        if (to == dfrom) {
                            continue;
                        }
                        fit_advisor_allocation nxt = cur;
                        for (uint32_t il = d0; il < d0 + inv.n_layer_draft(); il++) {
                            nxt = nxt.with_layer_home(inv, il, to);
                        }
                        if (try_move(nxt)) {
                            any = true;
                            n_moves++;
                            break;
                        }
                    }
                }
            }
            // swap two trunk layers on different devices when at least one sits on a boundary or their sizes differ
            auto on_boundary = [&](uint32_t il) {
                const int d = cur.layer_device(il, n_layer_all);
                return il == 0 || cur.layer_device(il - 1, n_layer_all) != d ||
                       il + 1 >= inv.n_layer || cur.layer_device(il + 1, n_layer_all) != d;
            };
            for (uint32_t a = 0; a < inv.n_layer; a++) {
                const int da = cur.layer_device(a, n_layer_all);
                const bool ba = on_boundary(a);
                for (uint32_t b = a + 1; b < inv.n_layer; b++) {
                    const int db = cur.layer_device(b, n_layer_all);
                    if (da == db) {
                        continue;
                    }
                    if (!ba && !on_boundary(b) && inv.layers[a].total() == inv.layers[b].total()) {
                        continue;
                    }
                    if (try_move(cur.with_layer_home(inv, a, db).with_layer_home(inv, b, da))) {
                        any = true;
                        n_moves++;
                        break;
                    }
                }
            }
            for (const auto & g : groups) {
                const int from = cur.tensor_device[g.idx[0]];
                for (int to = -1; to < (int) nd; to++) {
                    if (to == from) {
                        continue;
                    }
                    fit_advisor_allocation nxt = cur;
                    for (const size_t i : g.idx) {
                        nxt.tensor_device[i] = to;
                    }
                    if (try_move(nxt)) {
                        any = true;
                        n_moves++;
                        break;
                    }
                }
            }
            if (!any) {
                break;
            }
        }
        if (n_moves > 0) {
            LOG_INF("%s: polish made %d moves under the full cost model: request %.2f -> %.2f s\n", __func__,
                n_moves, key.cost.t_request_us * 1e-6, cur_cost.t_request_us * 1e-6);
            key.alloc = cur;
            key.proj  = cur_proj;
            key.cost  = cur_cost;
            key.score = cur_score;
        }
    };

    // probe through the real loader; if a card exceeds its margin, lower that card's budget by the shortfall and re-solve;
    // if all cards fit with significant unmodelled surplus (>= 512 MiB), try one upward-tightened solve to pack more onto VRAM
    auto verify = [&](solved_key key) -> solved_key {
        const overhead_model & m = model_for(key.ub, key.draft);
        std::vector<int64_t> budget = budget_of(m);
        polish(key, budget);
        solved_key best_verified;
        bool surplus_tried = false;
        for (int round = 0; round < 5; round++) {
            const fit_advisor_projection & pj = S.probe_alloc(key.alloc, alloc_name(key.alloc, n_layer_all));
            if (!pj.ok) {
                LOG_WRN("%s: the chosen allocation could not be probed\n", __func__);
                break;
            }
            bool over = false;
            const fit_advisor_projection mod_pj = project(key.alloc, m);
            for (size_t d = 0; d < nd && d < pj.devices.size(); d++) {
                const int64_t deficit = pj.devices[d].margin - pj.devices[d].projected_free();
                if (deficit > 0) {
                    const auto & md = mod_pj.devices[d];
                    const int64_t placed = (int64_t) (md.model + md.context + md.compute + md.scratch);
                    budget[d] = std::min(budget[d], placed) - deficit - (int64_t) (32 * UNIT);
                    over = true;
                    LOG_INF("%s: %s is %.0f MiB over on probe, re-solving with less room there\n",
                        __func__, pj.devices[d].name.c_str(), deficit / (1024.0 * 1024));
                }
            }
            if (!over) {
                key.proj     = pj;
                key.cost     = fit_advisor_cost_estimate(inv, key.alloc, pj, gp, cost_devs, pairs, key.wl);
                key.score    = S.ranked(key.alloc, key.cost, key.wl);
                key.verified = key.cost.ok;
                if (key.verified && (!best_verified.ok || key.score < best_verified.score)) {
                    best_verified = key;
                }
                if (!surplus_tried) {
                    bool any_surplus = false;
                    std::vector<int64_t> expanded = budget;
                    for (size_t d = 0; d < nd && d < pj.devices.size(); d++) {
                        const int64_t real_headroom = pj.devices[d].projected_free() - pj.devices[d].margin;
                        const int64_t mod_headroom  = mod_pj.devices[d].projected_free() - mod_pj.devices[d].margin;
                        const int64_t unmodelled_surplus = real_headroom - mod_headroom;
                        if (unmodelled_surplus >= (int64_t) (512 * UNIT) && real_headroom >= (int64_t) (1024 * UNIT)) {
                            // The solver's LHS still carries the conservative modeled compute+scratch, so the RHS
                            // budget must exceed (free - margin) by unmodelled_surplus to let real weights fill the gap;
                            // the very next probe round validates the tighter placement against real memory.
                            const int64_t max_b  = m.free[d] - m.margin[d] + unmodelled_surplus - (int64_t) (64 * UNIT);
                            const int64_t next_b = std::min(max_b, budget[d] + unmodelled_surplus - (int64_t) (64 * UNIT));
                            if (next_b > budget[d] + (int64_t) (256 * UNIT)) {
                                expanded[d] = next_b;
                                any_surplus = true;
                                LOG_INF("%s: %s has %.0f MiB unmodelled surplus on probe, trying tighter packing\n",
                                    __func__, pj.devices[d].name.c_str(), unmodelled_surplus / (1024.0 * 1024));
                            }
                        }
                    }
                    surplus_tried = true;
                    if (any_surplus) {
                        budget = expanded;
                        solved_key r = eval_key(key.ub, key.slots, key.draft, &budget);
                        if (r.ok) {
                            polish(r, budget);
                            key = r;
                            continue;
                        }
                    }
                }
                break;
            }
            solved_key r = eval_key(key.ub, key.slots, key.draft, &budget);
            if (!r.ok) {
                LOG_WRN("%s: no placement fits the probed capacities, keeping the last one\n", __func__);
                break;
            }
            polish(r, budget);
            key = r;
        }
        return best_verified.ok ? best_verified : key;
    };

    std::stable_sort(pool.begin(), pool.end(), [](const solved_key & a, const solved_key & b) { return a.score < b.score; });
    std::vector<solved_key> finalists;
    for (const auto & k : pool) {
        if (finalists.size() < std::max<uint32_t>(1, opts.n_finalists)) {
            finalists.push_back(k);
        }
    }
    solved_key chosen;
    for (auto & f : finalists) {
        solved_key done = verify(f);
        LOG_INF("%s: finalist %s: request %.2f s, gen %.2f tok/s, %s\n", __func__,
            alloc_name(done.alloc, n_layer_all).c_str(), done.cost.t_request_us * 1e-6, done.cost.gen_tokens_per_s,
            done.verified ? "fits on probe" : "does not fit on probe");
        if (!chosen.ok || (done.verified && !chosen.verified) || (done.verified == chosen.verified && done.score < chosen.score)) {
            chosen = done;
        }
    }
    best_key = chosen;

    best.seed_request_us = best_key.cost.t_request_us;
    finish_result(best, best_key.alloc, best_key.wl, best_key.proj, inv, gp, cost_devs, pairs, device_bufts, wl_base, S.n_probes, n_solves);
    return best;
}
