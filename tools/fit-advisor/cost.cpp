#include "cost.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <map>

fit_advisor_workload fit_advisor_workload::preset(const std::string & name) {
    fit_advisor_workload w;
    if (name == "chat" || name.empty()) {
        return w;
    }
    if (name == "rag") {
        w.prompt_tokens = 16384;
        w.gen_tokens    = 256;
        return w;
    }
    if (name == "batch") {
        w.prompt_tokens = 1024;
        w.gen_tokens    = 256;
        w.concurrency   = 8;
        w.throughput    = true;
        return w;
    }
    if (name == "agent") {
        w.prompt_tokens = 8192;
        w.gen_tokens    = 2048;
        return w;
    }
    if (name == "gen") {
        // generation speed above all: a short prompt and a long answer
        w.prompt_tokens = 256;
        w.gen_tokens    = 2048;
        return w;
    }
    return w;
}

// the matmul curve: batch 1, 4 and the measurement's intermediate batches (16, 64) on the large weight, batch n_pp on
// the small one. per-token seconds at a batch from measured (batch -> seconds for the whole batch) points: log-linear between
// bracketing points, the first point below its batch, flat per token beyond the last (compute bound)
static double interp_per_token(const std::map<int, double> & points, uint32_t batch) {
    if (points.empty()) {
        return 0;
    }
    auto per_token = [](const std::pair<const int, double> & p) { return p.second / p.first; };
    auto hi = points.lower_bound((int) batch);
    if (hi == points.end()) {
        return per_token(*std::prev(points.end()));
    }
    if (hi == points.begin() || hi->first == (int) batch) {
        return per_token(*hi);
    }
    auto lo = std::prev(hi);
    const double f = (std::log((double) batch) - std::log((double) lo->first)) / (std::log((double) hi->first) - std::log((double) lo->first));
    return std::exp(std::log(per_token(*lo)) + f * (std::log(per_token(*hi)) - std::log(per_token(*lo))));
}

double fit_advisor_device_rate(const fit_advisor_cost_device & d) {
    double best = 0;
    if (d.meas) {
        for (const auto & [type, r] : d.meas->matmul) {
            best = std::max(best, r.bytes_per_s);
        }
    }
    return best;
}

double fit_advisor_device_attn_rate(const fit_advisor_device_measurements * m, int8_t flash_attn) {
    if (!m) {
        return 0;
    }
    double fa = 0, nofa = 0;
    for (const auto & [key, r] : m->attn) {
        fa   = std::max(fa,   r.supported_fa   ? r.kv_bytes_per_s_fa   : 0.0);
        nofa = std::max(nofa, r.supported_nofa ? r.kv_bytes_per_s_nofa : 0.0);
    }
    if (flash_attn == 0) {
        return nofa > 0 ? nofa : fa;
    }
    return fa > 0 ? fa : nofa;
}

double fit_advisor_s_per_byte(const fit_advisor_matmul_rate & r, uint32_t batch) {
    if (!r.supported || r.s_per_byte_b1 <= 0) {
        return 0;
    }
    if (r.points.size() >= 2) {
        return interp_per_token(r.points, std::max<uint32_t>(1, batch));
    }
    // per-token cost at each point: when b4 was not measured, small-batch matmuls are memory-bandwidth-bound
    // (weights read once across the batch), so per-token cost scales as c1 / 4
    const double c1 = r.s_per_byte_b1;
    const double c4 = r.s_per_byte_b4 > 0 ? r.s_per_byte_b4 / 4 : c1 / 4.0;
    const double np = r.n_batch_pp > 0 ? r.n_batch_pp : 512;
    const double cp = r.s_per_byte_bpp > 0 ? r.s_per_byte_bpp / np : c4;

    if (batch <= 1) {
        return c1;
    }
    const double lb = std::log((double) batch);
    if (batch <= 4) {
        const double f = lb / std::log(4.0);
        return std::exp(std::log(c1) + f * (std::log(c4) - std::log(c1)));
    }
    if ((double) batch <= np) {
        const double f = (lb - std::log(4.0)) / (std::log(np) - std::log(4.0));
        return std::exp(std::log(c4) + f * (std::log(cp) - std::log(c4)));
    }
    // beyond the prompt batch the op is compute bound: per-token cost stays flat
    return cp;
}

double fit_advisor_workload::mtp_accept_at(uint32_t k) const {
    if (k == 0) {
        return 1.0;
    }
    if (!mtp_accept_by_depth.empty()) {
        if (k <= mtp_accept_by_depth.size()) {
            return std::min(1.0, std::max(0.0, mtp_accept_by_depth[k - 1]));
        }
        const double tail = std::min(1.0, std::max(0.0, mtp_accept_by_depth.back()));
        const double d    = std::min(1.0, std::max(0.0, mtp_decay));
        return tail * std::pow(d, (double) (k - mtp_accept_by_depth.size()));
    }
    double p = std::min(1.0, std::max(0.0, mtp_accept));
    if (k > mtp_trained_depth) {
        // the layer was trained to predict mtp_trained_depth positions from the trunk's state; beyond that it is fed
        // its own guesses. measured on Qwen3.5-27B the conditional acceptance steps down once at that point and then
        // stays flat (prose ~0.76 then ~0.65 at every further position), so the factor is applied once, not compounded
        p *= std::min(1.0, std::max(0.0, mtp_decay));
    }
    return p;
}

double fit_advisor_workload::tokens_per_step(uint32_t depth) const {
    if (!use_mtp || depth == 0) {
        return 1.0;
    }
    // the k-th draft token counts only if every earlier one was accepted
    double ret = 1.0, pk = 1.0;
    for (uint32_t k = 1; k <= depth; k++) {
        pk  *= mtp_accept_at(k);
        ret += pk;
    }
    return ret;
}

namespace {

// expert tensors: at batch b each token routes to n_used of n_expert experts, so an expert sees on average
// b * n_used / n_expert tokens. below one token per expert only that fraction of the experts is touched at all;
// above it every expert is touched and runs at that smaller effective batch
struct expert_view {
    double frac_touched = 1; // share of the tensor's bytes read
    double batch        = 1; // tokens each touched expert processes
};

expert_view expert_batch(const fit_advisor_inventory & inv, const fit_advisor_tensor & t, uint32_t batch) {
    expert_view v;
    v.batch = batch;
    if (t.kind != FIT_ADVISOR_TENSOR_FFN_EXPS || inv.n_expert == 0 || inv.n_expert_used == 0) {
        return v;
    }
    const double p          = std::clamp((double) inv.n_expert_used / (double) inv.n_expert, 1e-4, 1.0);
    const double per_expert = (double) batch * p;
    // Expected fraction of distinct experts touched across `batch` tokens (accounts for expert overlap in verification batches)
    v.frac_touched = batch <= 1 ? p : (1.0 - std::pow(1.0 - p, (double) batch));
    v.batch        = std::max(1.0, per_expert / std::max(1e-6, v.frac_touched));
    return v;
}

// memory rate of a device: the best measured weight-streaming rate stands in for its bandwidth
double device_bandwidth(const fit_advisor_cost_device & d) {
    double best = 0;
    if (d.meas) {
        for (const auto & [type, r] : d.meas->matmul) {
            best = std::max(best, r.bytes_per_s);
        }
    }
    return best;
}

// time for one op over a tensor: per-token cost times tokens; matmuls on the measured curve, other ops by the
// activation bytes they touch. weights on the CPU above a device's offload threshold are copied there and run there.
} // namespace

int fit_advisor_offload_taker(const std::vector<fit_advisor_cost_device> & devices, uint32_t batch, int home_idx, const fit_advisor_workload * wl) {
    auto takes = [&](size_t d) {
        const auto & dev = devices[d];
        const int32_t min_batch = wl ? wl->offload_min_for(d, dev.offload_min_batch) : dev.offload_min_batch;
        return !dev.is_cpu && dev.meas && min_batch > 0 && batch >= (uint32_t) min_batch;
    };
    if (home_idx >= 0 && (size_t) home_idx < devices.size() && takes((size_t) home_idx)) {
        return home_idx;
    }
    for (size_t d = 0; d < devices.size(); d++) {
        if (takes(d)) {
            return (int) d;
        }
    }
    return -1;
}

namespace {

double tensor_us(const fit_advisor_inventory & inv, const fit_advisor_tensor & t, const fit_advisor_tensor_use & use,
                 int dev_idx, const std::vector<fit_advisor_cost_device> & devices, uint32_t batch, std::string & error, int home_idx,
                 const fit_advisor_workload * wl) {
    if (use.op == 0) {
        return 0; // not read by the graph (e.g. an MTP tensor with MTP off)
    }
    const fit_advisor_cost_device * dev = &devices[dev_idx < 0 ? devices.size() - 1 : (size_t) dev_idx];

    double copy_us = 0;
    if (dev->is_cpu) {
        // op offload: the scheduler hands an op with a CPU-resident weight to a device that wants it at this batch
        // size, preferring the device that holds the op's activations, i.e. the layer's home, and otherwise the
        // first willing one; the weight is copied there for every ubatch
        const int taker = fit_advisor_offload_taker(devices, batch, home_idx, wl);
        if (taker >= 0) {
            const fit_advisor_cost_device * target = &devices[taker];
            const double rate = (wl && wl->pinned_cpu_weights && target->meas->copy.h2d_pinned_gb_s > 0)
                ? target->meas->copy.h2d_pinned_gb_s : target->meas->copy.h2d_gb_s;
            if (rate > 0) {
                // expert stacks: only the experts the batch routes to are copied
                double share = 1.0;
                if (t.kind == FIT_ADVISOR_TENSOR_FFN_EXPS && inv.n_expert > 0 && inv.n_expert_used > 0) {
                    const double uniform = 1.0 - std::pow(1.0 - (double) inv.n_expert_used / inv.n_expert, (double) batch);
                    share = wl && wl->expert_coverage > 0 ? wl->expert_coverage : std::min(uniform, batch >= 256 ? 0.6 : 1.0);
                }
                copy_us = t.nbytes * share / (rate * 1e9) * 1e6;
            }
            dev = target;
        }
    }
    if (!dev->meas) {
        return copy_us;
    }

    if (use.is_matmul && t.kind == FIT_ADVISOR_TENSOR_FFN_EXPS) {
        // measured through mul_mat_id with this model's routing: seconds per stack byte for the whole ubatch,
        // interpolated per token in the batch, so the routed fraction and the gather/sort work are inside the number
        const uint32_t b = std::max<uint32_t>(1, batch);
        const fit_advisor_moe_rate * mr = dev->meas->find_moe(t.type, (int) inv.n_expert, (int) inv.n_expert_used, (int64_t) inv.n_embd, (int64_t) inv.n_ff_exp);
        if (mr && mr->supported && !mr->points.empty()) {
            return copy_us + t.nbytes * interp_per_token(mr->points, b) * b * 1e6;
        }
        // Cross-geometry MoE fallback: normalize measured MoE entries for this quant type to seconds-per-active-byte
        // and log-linearly interpolate on expert matrix size log2(k * m)
        if (inv.n_expert > 0 && inv.n_expert_used > 0) {
            auto active_frac = [](int ne, int nu, uint32_t bb) {
                if (ne <= 0 || nu <= 0) {
                    return 1.0;
                }
                const double p = std::clamp((double) nu / (double) ne, 1e-4, 1.0);
                if (bb <= 1) {
                    return p;
                }
                return std::max(p, 1.0 - std::pow(1.0 - p, (double) bb));
            };
            const std::string texact  = ggml_type_name(t.type);
            const std::string tprefix = texact + "/";
            struct moe_sample { double log_elems; double spb_active; };
            std::vector<moe_sample> samples;
            for (const auto & [key, val] : dev->meas->moe) {
                if (!val.supported || val.points.empty() || val.n_expert <= 0 || val.n_expert_used <= 0) {
                    continue;
                }
                if (key != texact && key.rfind(tprefix, 0) != 0) {
                    continue;
                }
                const double elems = (val.k > 0 && val.m > 0) ? (double) val.k * (double) val.m : 4e6;
                const double af    = active_frac(val.n_expert, val.n_expert_used, b);
                const double spb_u = interp_per_token(val.points, b) * (double) b;
                if (af > 0.0 && spb_u > 0.0) {
                    samples.push_back({ std::log2(std::max(1.0, elems)), spb_u / af });
                }
            }
            if (!samples.empty()) {
                std::sort(samples.begin(), samples.end(),
                    [](const moe_sample & a, const moe_sample & b_s) { return a.log_elems < b_s.log_elems; });
                const double target_elems = (inv.n_embd > 0 && inv.n_ff_exp > 0)
                    ? (double) inv.n_embd * (double) inv.n_ff_exp : 4e6;
                const double target_log = std::log2(std::max(1.0, target_elems));
                double spb_active = samples.front().spb_active;
                if (target_log <= samples.front().log_elems || samples.size() == 1) {
                    spb_active = samples.front().spb_active;
                } else if (target_log >= samples.back().log_elems) {
                    spb_active = samples.back().spb_active;
                } else {
                    for (size_t i = 1; i < samples.size(); ++i) {
                        if (target_log <= samples[i].log_elems) {
                            const double denom = samples[i].log_elems - samples[i - 1].log_elems;
                            const double w = denom > 1e-6 ? (target_log - samples[i - 1].log_elems) / denom : 0.0;
                            spb_active = samples[i - 1].spb_active + w * (samples[i].spb_active - samples[i - 1].spb_active);
                            break;
                        }
                    }
                }
                const double target_af = active_frac((int) inv.n_expert, (int) inv.n_expert_used, b);
                return copy_us + (double) t.nbytes * (spb_active * target_af) * 1e6;
            }
        }
    }
    if (use.is_matmul) {
        const auto it = dev->meas->matmul.find(ggml_type_name(t.type));
        if (it == dev->meas->matmul.end() || !it->second.supported || it->second.bytes_per_s <= 0) {
            error = std::string("no measured rate for ") + ggml_type_name(t.type) + " on " + dev->name;
            // fall back to the device's best rate so the cost is at least not zero
            const double bw = device_bandwidth(*dev);
            const expert_view ev = expert_batch(inv, t, batch);
            return copy_us + (bw > 0 ? t.nbytes * ev.frac_touched / bw * 1e6 : 0) + dev->meas->op_overhead_us;
        }
        const expert_view ev = expert_batch(inv, t, batch);
        const uint32_t b_eff = std::max<uint32_t>(1u, (uint32_t) std::lround(ev.batch));
        return copy_us + t.nbytes * ev.frac_touched * fit_advisor_s_per_byte(it->second, b_eff) * 1e6 * (double) b_eff;
    }

    // a norm, scale, conv or recurrent-state op: streams its activations once per ubatch, plus the per-op cost
    const double bw = device_bandwidth(*dev);
    return copy_us + dev->meas->op_overhead_us + (bw > 0 ? (double) use.act_bytes / bw * 1e6 : 0);
}

} // namespace

double fit_advisor_hop_us(const fit_advisor_inventory & inv, const std::vector<fit_advisor_cost_device> & devices,
                          const fit_advisor_pair_table & pairs, int from, int to, uint32_t batch) {
    const size_t a = from < 0 ? devices.size() - 1 : (size_t) from;
    const size_t b = to   < 0 ? devices.size() - 1 : (size_t) to;
    if (a == b || a >= pairs.size() || b >= pairs[a].size()) {
        return 0;
    }
    const fit_advisor_pair_rate & r = pairs[a][b];
    const double bytes = (double) batch * inv.n_embd * sizeof(float);
    if (r.split_n_batch_pp > 0) {
        // measured through the scheduler: one crossing per hop, plus bandwidth for the larger activation
        const bool pp = batch > 4;
        const double split = pp ? r.split_us_bpp : r.split_us_b1;
        const double extra = pp ? std::max(0.0, bytes - (double) r.split_bytes_bpp) : 0;
        return split + (r.gb_s > 0 ? extra / (r.gb_s * 1e9) * 1e6 : 0);
    }
    // no measurement for the pair: the copy's latency and bandwidth. a launch term was tried here and overpriced
    // CPU excursions twentyfold against what the scheduler measured; the pipeline hides the launch
    return r.latency_us + (r.gb_s > 0 ? bytes / (r.gb_s * 1e9) * 1e6 : 0);
}

double fit_advisor_excursion_us(const fit_advisor_inventory & inv, const std::vector<fit_advisor_cost_device> & devices,
                                const fit_advisor_pair_table & pairs, int home, int dev, uint32_t batch) {
    const size_t a = home < 0 ? devices.size() - 1 : (size_t) home;
    const size_t b = dev  < 0 ? devices.size() - 1 : (size_t) dev;
    if (a == b) {
        return 0;
    }
    if (a < pairs.size() && b < pairs[a].size() && pairs[a][b].excursion_us_b1 > 0) {
        const fit_advisor_pair_rate & r = pairs[a][b];
        return batch > 4 && r.excursion_us_bpp > 0 ? r.excursion_us_bpp : r.excursion_us_b1;
    }
    return fit_advisor_hop_us(inv, devices, pairs, home, dev, batch) + fit_advisor_hop_us(inv, devices, pairs, dev, home, batch);
}

double fit_advisor_tensor_cost_us(const fit_advisor_inventory & inv, const fit_advisor_tensor & t, const fit_advisor_tensor_use & use,
                                  int dev_idx, const std::vector<fit_advisor_cost_device> & devices, uint32_t batch, int home_idx,
                                  const fit_advisor_workload * wl) {
    std::string err;
    return tensor_us(inv, t, use, dev_idx, devices, batch, err, home_idx, wl);
}

bool fit_advisor_tensor_cost_known(const fit_advisor_inventory & inv, const fit_advisor_tensor & t, const fit_advisor_tensor_use & use,
                                   int dev_idx, const std::vector<fit_advisor_cost_device> & devices) {
    GGML_UNUSED(inv);
    if (use.op == 0) {
        return true; // unused: a known zero
    }
    const fit_advisor_cost_device & dev = devices[dev_idx < 0 ? devices.size() - 1 : (size_t) dev_idx];
    if (!dev.meas) {
        return false;
    }
    if (use.is_matmul) {
        const auto it = dev.meas->matmul.find(ggml_type_name(t.type));
        return it != dev.meas->matmul.end() && it->second.supported && it->second.bytes_per_s > 0;
    }
    return dev.meas->op_overhead_us > 0 && device_bandwidth(dev) > 0;
}

// the op profile for a tensor at a batch: the generation graph up to 4 rows, the prompt graph above. the prompt graph was
// recorded at n_batch_pp tokens and its activation bytes are linear in tokens, so a smaller batch gets its share
static fit_advisor_tensor_use use_at(const fit_advisor_graph_profile & gp, size_t tensor_idx, uint32_t batch) {
    if (batch <= 4) {
        return tensor_idx < gp.use_tg.size() ? gp.use_tg[tensor_idx] : fit_advisor_tensor_use{};
    }
    fit_advisor_tensor_use u = tensor_idx < gp.use_pp.size() ? gp.use_pp[tensor_idx] : fit_advisor_tensor_use{};
    if (gp.n_batch_pp > 0 && batch < gp.n_batch_pp) {
        u.act_bytes = (size_t) ((double) u.act_bytes * batch / gp.n_batch_pp);
    }
    return u;
}

static double layer_exec_mul(const fit_advisor_inventory & inv, int32_t layer) {
    return (layer >= 0 && (size_t) layer < inv.layers.size())
        ? (double) std::max<uint32_t>(1u, inv.layers[(size_t) layer].exec_count)
        : 1.0;
}

double fit_advisor_tensor_request_us(const fit_advisor_inventory & inv, const fit_advisor_graph_profile & gp, size_t tensor_idx, int dev_idx,
                                     const std::vector<fit_advisor_cost_device> & devices, const fit_advisor_workload & wl, uint32_t n_slots, int home_idx) {
    const uint32_t batch_gen = std::max<uint32_t>(1, std::min(wl.concurrency, n_slots));
    const uint32_t n_ub      = std::max<uint32_t>(1, wl.n_ubatch);
    const double n_pp_steps  = std::ceil((double) wl.prompt_tokens / n_ub);
    const fit_advisor_tensor & t = inv.tensors[tensor_idx];
    const double exec_mul    = layer_exec_mul(inv, t.layer);
    const fit_advisor_tensor_use & u_pp = tensor_idx < gp.use_pp.size() ? gp.use_pp[tensor_idx] : fit_advisor_tensor_use{};
    const bool is_mtp = inv.is_draft(tensor_idx);
    // a draft that attends over the target's KV cache does not decode the prompt
    const double pp_us = is_mtp && inv.draft_shares_kv() ? 0.0
        : exec_mul * n_pp_steps * fit_advisor_tensor_cost_us(inv, t, u_pp, dev_idx, devices, n_ub, home_idx, &wl);

    if (is_mtp && !wl.use_mtp) {
        return pp_us;
    }
    // generation: without drafting one step per token; with drafting a step verifies 1 + draft tokens in one batch
    // through the trunk and runs the MTP layer once per draft token, yielding tokens_per_step() tokens. the depth is
    // the one the last cost estimate chose for this allocation, or a default near the trained depth
    uint32_t depth = wl.use_mtp ? wl.mtp_draft_n_default() : 0;
    if (inv.draft_depth_max() > 0) {
        depth = std::min(depth, inv.draft_depth_max());
    }
    const double n_steps = wl.gen_tokens / wl.tokens_per_step(depth);
    const uint32_t batch_rows = batch_gen * (1 + depth);
    auto run_us = [&](uint32_t batch) {
        return exec_mul * fit_advisor_tensor_cost_us(inv, t, use_at(gp, tensor_idx, batch), dev_idx, devices, batch, home_idx, &wl);
    };
    if (!is_mtp) {
        return n_steps * run_us(batch_rows) + pp_us;
    }
    // the draft's tensors: a run per draft token, or one over the block; and the verification rows when it follows
    double step_us = inv.draft_is_block() ? run_us(batch_rows) : depth * run_us(batch_gen);
    if (inv.draft_follows_target()) {
        step_us += run_us(batch_rows);
    }
    return n_steps * step_us + pp_us;
}

fit_advisor_cost fit_advisor_cost_estimate(const fit_advisor_inventory & inv, const fit_advisor_allocation & alloc,
                                           const fit_advisor_projection & proj, const fit_advisor_graph_profile & gp,
                                           const std::vector<fit_advisor_cost_device> & devices, const fit_advisor_pair_table & pairs,
                                           const fit_advisor_workload & wl) {
    fit_advisor_cost c;
    if (!proj.ok || devices.empty() || alloc.tensor_device.size() != inv.tensors.size()) {
        c.error = "missing projection, devices or allocation";
        return c;
    }
    const uint32_t n_layer_all = inv.n_layer + inv.n_layer_nextn;
    const uint32_t batch_gen   = std::max<uint32_t>(1, std::min(wl.concurrency, alloc.n_slots));

    // effective context: total across slots, each slot filled to prompt plus half the generation on average
    const uint32_t n_ctx_total = alloc.n_ctx > 0 ? alloc.n_ctx : proj.n_ctx_train;
    const uint32_t n_ctx_slot  = std::max<uint32_t>(1, n_ctx_total / std::max<uint32_t>(1, alloc.n_slots));
    const double   fill_frac   = std::min(1.0, (wl.prompt_tokens + wl.gen_tokens / 2.0) / n_ctx_slot);

    // one decode step: every weight once for the batch, attention over each active slot's KV, boundaries
    // sel: 0 = trunk layers only, 1 = MTP layers only (one draft run), 2 = everything loaded in one graph
    enum { SEL_TRUNK = 0, SEL_MTP = 1, SEL_ALL = 2 };
    auto layer_selected = [&](int32_t layer, int sel) {
        const bool is_mtp = layer >= 0 && inv.is_draft_layer((uint32_t) layer);
        if (is_mtp && !wl.use_mtp) {
            return false; // draft layer, not loaded and not executed
        }
        return sel == SEL_ALL || (sel == SEL_MTP) == is_mtp;
    };
    // the main model's tensors outside the layers belong to the trunk graph, a separate draft model's to the draft graph
    auto tensor_selected = [&](size_t i, int sel) {
        const auto & t = inv.tensors[i];
        if (t.layer >= 0 || inv.is_draft(i)) {
            const bool is_mtp = inv.is_draft(i);
            if (is_mtp && !wl.use_mtp) {
                return false;
            }
            return sel == SEL_ALL || (sel == SEL_MTP) == is_mtp;
        }
        // a draft without a head of its own multiplies by the main model's
        return sel != SEL_MTP || (t.kind == FIT_ADVISOR_TENSOR_OUTPUT && wl.use_mtp && inv.draft_borrows_head());
    };
    uint32_t n_splits_last = 0; // of the last step_us call
    auto step_us = [&](uint32_t batch, int sel, double & weights, double & attn, double & overhead, double & boundary) {
        weights = attn = overhead = boundary = 0;
        n_splits_last = 0;
        std::vector<fit_advisor_tensor_use> uses(inv.tensors.size());
        for (size_t i = 0; i < inv.tensors.size(); i++) {
            uses[i] = use_at(gp, i, batch);
        }
        for (size_t i = 0; i < inv.tensors.size(); i++) {
            const auto & t = inv.tensors[i];
            if (!tensor_selected(i, sel)) {
                continue;
            }
            if (t.kind == FIT_ADVISOR_TENSOR_TOKEN_EMBD) {
                continue; // a row lookup, not a matmul
            }
            const fit_advisor_tensor_use & use = uses[i];
            const int home = alloc.layer_device(inv.home_layer(i), n_layer_all);
            weights += layer_exec_mul(inv, t.layer) * tensor_us(inv, t, use, alloc.tensor_device[i], devices, batch, c.error, home, &wl);
        }

        // attention: the KV bytes each device holds for this candidate, scaled by fill and active slots; the MTP layers
        // hold their share of the cache, so a draft run attends over that share and the trunk over the rest. a draft
        // without a cache of its own attends over one trunk layer's cache per draft layer, on top of the trunk's run
        const double n_dft = wl.use_mtp ? (double) inv.n_layer_draft() : 0.0;
        const double dft_share = wl.use_mtp ? inv.draft_kv_share() : 0.0;
        const double attn_share = inv.draft_shares_kv()
            ? (sel == SEL_TRUNK ? 1.0 : (sel == SEL_ALL ? 1.0 : 0.0) + n_dft / std::max<uint32_t>(1, inv.n_layer))
            : sel == SEL_ALL ? 1.0
            : sel == SEL_MTP ? dft_share
            : 1.0 - dft_share;
        for (size_t d = 0; d < proj.devices.size() && d < devices.size(); d++) {
            const auto & pd = proj.devices[d];
            const auto * m  = devices[d].meas;
            if (!m || pd.context == 0) {
                continue;
            }
            const double rate = fit_advisor_device_attn_rate(m, alloc.flash_attn);
            if (rate > 0) {
                attn += attn_share * pd.context * fill_frac * ((double) batch_gen / alloc.n_slots) / rate * 1e6;
            }
        }
        {
            const auto * m = devices.back().meas;
            if (m && proj.host.context > 0) {
                const double rate = fit_advisor_device_attn_rate(m, alloc.flash_attn);
                if (rate > 0) {
                    attn += attn_share * proj.host.context * fill_frac * ((double) batch_gen / alloc.n_slots) / rate * 1e6;
                }
            }
        }

        // per-op overhead: every graph node of a layer costs the fixed per-op time of the layer's device
        const bool pp = batch > 4;
        const std::vector<uint32_t> & ops = pp ? gp.ops_per_layer_pp : gp.ops_per_layer_tg;
        for (uint32_t il = 0; il < ops.size(); il++) {
            if (il == n_layer_all || !layer_selected((int32_t) il, sel)) {
                continue; // the output layer's ops are the global ones below
            }
            const int d = alloc.layer_device(il, n_layer_all);
            const auto & cd = devices[d < 0 ? devices.size() - 1 : (size_t) d];
            if (cd.meas) {
                overhead += ops[il] * cd.meas->op_overhead_us;
            }
        }
        {
            const int d = alloc.layer_device(n_layer_all, n_layer_all);
            const auto & cd = devices[d < 0 ? devices.size() - 1 : (size_t) d];
            if (cd.meas) {
                overhead += (pp ? gp.ops_global_pp : gp.ops_global_tg) * cd.meas->op_overhead_us;
            }
        }

        // boundaries: each device change along the layer sequence moves the activation (batch x n_embd f32),
        // and each group of tensors away from their layer moves it there and back
        auto hop_us = [&](int from, int to) -> double {
            return fit_advisor_hop_us(inv, devices, pairs, from, to, batch);
        };
        const bool separate_draft = inv.draft_component() >= 0;
        int prev = -2;
        for (uint32_t il = 0; il <= n_layer_all; il++) {
            const bool runs = il < n_layer_all
                ? layer_selected((int32_t) il, sel)
                : (sel != SEL_MTP || !separate_draft || inv.draft_borrows_head());
            if (!runs) {
                continue;
            }
            const int d = alloc.layer_device(il, n_layer_all);
            if (prev != -2 && d != prev) {
                boundary += hop_us(prev, d) + wl.split_extra_us; // a crossing is a scheduler split like an excursion
                n_splits_last++;
            }
            prev = d;
        }
        // excursions: tensors away from their layer's device, in graph order; consecutive away ops on the same device
        // share one excursion, anything else in between starts a new one. each excursion moves its first op's inputs
        // out and its last op's output back
        struct away_op { int node_idx; int dev; int home; size_t act_bytes; double exec_mul; };
        std::vector<away_op> aways;
        for (size_t i = 0; i < inv.tensors.size() && i < uses.size(); i++) {
            const auto & t = inv.tensors[i];
            if (t.layer < 0 || uses[i].op == 0 || !tensor_selected(i, sel)) {
                continue;
            }
            const int home = alloc.layer_device(inv.home_layer(i), n_layer_all);
            const int dev  = alloc.tensor_device[i];
            if (dev == home) {
                continue;
            }
            const double emul = layer_exec_mul(inv, t.layer);
            if (dev == fit_advisor_allocation::DEV_CPU) {
                const int taker = fit_advisor_offload_taker(devices, batch, home, &wl);
                if (taker == home) {
                    continue; // offloaded to the layer's own device, no split
                }
                if (taker >= 0) {
                    aways.push_back({ uses[i].node_idx, taker, home, uses[i].act_bytes, emul }); // a trip to the taking device
                    continue;
                }
            }
            aways.push_back({ uses[i].node_idx, dev, home, uses[i].act_bytes, emul });
        }
        std::sort(aways.begin(), aways.end(), [](const away_op & a, const away_op & b) { return a.node_idx < b.node_idx; });
        for (size_t k = 0; k < aways.size();) {
            size_t j = k;
            while (j + 1 < aways.size() && aways[j + 1].dev == aways[k].dev && aways[j + 1].node_idx <= aways[j].node_idx + 2) {
                j++;
            }
            const double emul = aways[k].exec_mul;
            // the excursion as measured for the pair (or two hops), plus the per-split extra and the op's own bytes
            double exc_us = fit_advisor_excursion_us(inv, devices, pairs, aways[k].home, aways[k].dev, batch) + wl.split_extra_us;
            n_splits_last += (uint32_t) std::max(1.0, emul);
            const size_t a = aways[k].home < 0 ? devices.size() - 1 : (size_t) aways[k].home;
            const size_t b = aways[k].dev  < 0 ? devices.size() - 1 : (size_t) aways[k].dev;
            if (a < pairs.size() && b < pairs[a].size() && pairs[a][b].gb_s > 0) {
                exc_us += (double) (aways[k].act_bytes + aways[j].act_bytes) / (pairs[a][b].gb_s * 1e9) * 1e6;
            }
            boundary += emul * exc_us;
            k = j + 1;
        }
    };

    c.tokens_per_step = 1;
    c.mtp_draft_n     = 0;
    if (wl.use_mtp && inv.n_layer_draft() > 0) {
        // drafting: the trunk verifies 1 + depth tokens per slot in one batch, then the draft layers run once per draft
        // token at the generation batch (a block draft: once over the block's rows); a draft context that follows the
        // target decodes the verification rows as well. the step yields tokens_per_step(depth) tokens per slot. the depth is chosen
        // here: every further position adds a draft run and a verification row for a geometrically smaller expected
        // yield, so the rate over the depth rises and then falls; the scan stops at the first depth that is worse.
        // the loop bound is a guard, the decaying acceptance ends the scan long before it
        double w, a, o, b;
        step_us(batch_gen, SEL_MTP, w, a, o, b);
        c.t_mtp_draft_us = w + a + o + b;
        // the decode's overhead beyond its kernels depends on the device the draft layer runs on
        const double draft_extra = wl.mtp_draft_extra_for(alloc.layer_device(inv.draft_layer_begin(), n_layer_all), devices.size() - 1);

        const bool block   = inv.draft_is_block();
        const bool follows = inv.draft_follows_target();
        const uint32_t depth_guard = inv.draft_depth_max() > 0 ? std::min<uint32_t>(32, inv.draft_depth_max()) : 32;
        const double t_draft_token_us = c.t_mtp_draft_us;
        double best_rate = -1;
        for (uint32_t depth = 0; depth <= depth_guard; depth++) {
            // the draft context's rows of this step: the block it drafts, the verification rows it follows
            double t_rows_dft = 0;
            if (depth > 0 && (block || follows)) {
                step_us(batch_gen * (1 + depth), SEL_MTP, w, a, o, b);
                t_rows_dft = w + a + o + b;
            }
            const double t_draft = depth == 0 ? 0.0 : block ? t_rows_dft + draft_extra : depth * (t_draft_token_us + draft_extra);
            const double t_follow = follows ? t_rows_dft : 0.0;
            double sw, sa, so, sb;
            step_us(batch_gen * (1 + depth), SEL_TRUNK, sw, sa, so, sb);
            // a step rolls back unless every drafted token was accepted
            double p_all = 1.0;
            for (uint32_t k = 1; k <= depth; k++) {
                p_all *= wl.mtp_accept_at(k);
            }
            // the timed verification extras describe the validated partition's rows (how much of them streams from the
            // CPU, where the odd-row dip bites); another partition is priced on the kernel curves alone and, if it
            // wins, is validated in its own right by the next round
            bool same_homes = wl.mtp_extra_homes.empty();
            if (!same_homes && wl.mtp_extra_homes.size() == (size_t) n_layer_all + 1) {
                same_homes = true;
                for (uint32_t il = 0; il <= n_layer_all && same_homes; il++) {
                    same_homes = wl.mtp_extra_homes[il] == alloc.layer_device(il, n_layer_all);
                }
            }
            const double extra = !same_homes ? 0.0
                : depth > 0 && depth < wl.mtp_extra_by_depth_us.size() && wl.mtp_extra_by_depth_us[depth] != 0
                ? wl.mtp_extra_by_depth_us[depth] : depth * wl.mtp_extra_per_depth_us;
            const double t_step = std::max(1.0, sw + sa + so + sb + t_follow + t_draft + extra
                                + (depth > 0 ? (1.0 - p_all) * wl.mtp_rollback_us : 0.0));
            const double rate   = t_step > 0 ? batch_gen * wl.tokens_per_step(depth) * 1e6 / t_step : 0;
            c.mtp_depth_tok_s.push_back(rate);
            c.mtp_depth_step_us.push_back(t_step);
            c.mtp_depth_rows_us.push_back(sw + sa + so + sb + t_follow);
            if (depth == 0) {
                c.n_splits = n_splits_last;
            }
            // the rate over the depth is unimodal when the rows are priced from the kernel curves; where a validation
            // timed the depths it need not be (CPU kernels dip at odd row counts), so every timed depth is looked at
            const bool timed = depth + 1 < wl.mtp_extra_by_depth_us.size();
            if (rate <= best_rate && !timed) {
                break;
            }
            if (rate <= best_rate) {
                continue;
            }
            best_rate = rate;
            c.mtp_draft_n     = depth;
            if (block) {
                c.t_mtp_draft_us = t_rows_dft;
            }
            c.tokens_per_step = wl.tokens_per_step(depth);
            c.step_weights_us  = sw;
            c.step_attn_us     = sa;
            c.step_overhead_us = so;
            c.step_boundary_us = sb;
            c.t_gen_step_us    = t_step;
        }
    } else {
        step_us(batch_gen, SEL_ALL, c.step_weights_us, c.step_attn_us, c.step_overhead_us, c.step_boundary_us);
        c.t_gen_step_us = c.step_weights_us + c.step_attn_us + c.step_overhead_us + c.step_boundary_us;
        c.n_splits      = n_splits_last;
    }

    // prompt: ubatches of wl.n_ubatch tokens, attention grows with the prefix, approximated at half fill
    {
        double w, a, o, b;
        const uint32_t n_ub = std::max<uint32_t>(1, wl.n_ubatch);
        // a draft context with its own KV cache processes the prompt as well
        step_us(n_ub, inv.draft_shares_kv() ? SEL_TRUNK : SEL_ALL, w, a, o, b);
        const double n_steps = std::ceil((double) wl.prompt_tokens / n_ub);
        // attention during the prompt sees on average half the prompt, per ubatch of n_ub query rows:
        // scale the batch-1 attention figure by rows and by the prompt's share of the fill
        const double a_prompt = a * n_ub * (wl.prompt_tokens / 2.0) / std::max(1.0, fill_frac * n_ctx_slot);
        c.t_prompt_us = n_steps * (w + a_prompt + o + b);
    }

    c.t_request_us = c.t_prompt_us + wl.gen_tokens / c.tokens_per_step * c.t_gen_step_us;
    c.gen_tokens_per_s    = c.t_gen_step_us > 0 ? batch_gen * c.tokens_per_step * 1e6 / c.t_gen_step_us : 0;
    c.prompt_tokens_per_s = c.t_prompt_us > 0 ? wl.prompt_tokens * 1e6 / c.t_prompt_us : 0;
    c.ok = true;
    return c;
}
