#include "bench.h"

#include "common.h"
#include "ggml-backend.h"
#include "llama-ext.h"
#include "log.h"
#include "probe.h"

#include <algorithm>
#include <ctime>
#include <filesystem>
#include <unistd.h>

namespace {

std::string detect_hostname() {
    char buf[256] = {};
    if (gethostname(buf, sizeof(buf) - 1) == 0 && buf[0] != '\0') {
        return std::string(buf);
    }
    return "unknown-host";
}

std::string utc_now_iso() {
    const std::time_t now = std::time(nullptr);
    char buf[64] = {};
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
    return buf;
}

} // namespace

bool quant_advisor_bench(const quant_advisor_bench_options & opts,
                         quant_advisor_hardware & out,
                         std::string & err) {
    ggml_backend_load_all();

    out = quant_advisor_hardware{};
    out.version     = 1;
    out.hostname    = opts.hostname.empty() ? detect_hostname() : opts.hostname;
    out.measured_at = utc_now_iso();

    // Load incremental cache if present (either an existing hardware_<host>.json or fit-advisor default cache)
    if (!opts.cache_path.empty() && std::filesystem::exists(opts.cache_path)) {
        quant_advisor_hardware prev;
        std::string load_err;
        if (prev.load(opts.cache_path, load_err)) {
            out.measurements = prev.measurements;
            LOG_INF("%s: loaded incremental hardware cache from %s\n", __func__, opts.cache_path.c_str());
        } else {
            out.measurements.load(opts.cache_path);
        }
    } else {
        out.measurements.load(fit_advisor_measurements::default_path());
    }

    quant_advisor_inventory inv;
    bool has_inv = false;
    if (!opts.inventory_path.empty()) {
        if (!inv.load(opts.inventory_path, err)) {
            return false;
        }
        has_inv = true;
    }

    std::vector<ggml_type> ladder = opts.ladder.empty() ? quant_advisor_default_ladder() : opts.ladder;
    if (std::find(ladder.begin(), ladder.end(), GGML_TYPE_MXFP4) == ladder.end()) {
        ladder.push_back(GGML_TYPE_MXFP4);
    }

    fit_advisor_measure_options mopts;
    mopts.weight_types = ladder;
    mopts.kv_types     = opts.kv_types;
    mopts.batches      = opts.batches.empty()
        ? std::vector<int>{ 1, 2, 4, 6, 8, 16, 64, 512 }
        : opts.batches;
    mopts.n_batch_pp   = opts.n_batch_pp;
    mopts.n_threads    = opts.n_threads;
    mopts.measure_copy = true;
    mopts.verbose      = opts.verbose;

    if (has_inv) {
        mopts.head_size   = inv.head_size > 0 ? (int) inv.head_size : 128;
        mopts.head_size_v = inv.head_size_v > 0 ? (int) inv.head_size_v : mopts.head_size;
        mopts.n_head      = inv.n_head > 0 ? (int) inv.n_head : 32;
        mopts.n_head_kv   = inv.n_head_kv > 0 ? (int) inv.n_head_kv : 8;
        if (inv.is_moe()) {
            mopts.moe_types     = ladder;
            mopts.n_expert      = (int) inv.n_expert;
            mopts.n_expert_used = (int) inv.n_expert_used;
            mopts.moe_k         = (int64_t) inv.n_embd;
            mopts.moe_m         = (int64_t) inv.n_ff_exp;
        }
    } else {
        // Model-agnostic default: measure 3 canonical MoE expert sizes so `solve` interpolates
        // accurately across small-expert (Qwen4 2048x512), medium-expert (DeepSeek-V4.1 5120x2304),
        // and large-expert (GLM-5.2/5.4 6144x2048) models without cross-geometry extrapolation error.
        mopts.head_size     = 128;
        mopts.head_size_v   = 128;
        mopts.n_head        = 32;
        mopts.n_head_kv     = 8;
        mopts.moe_types     = ladder;
        mopts.n_expert      = 256;
        mopts.n_expert_used = 8;
        mopts.moe_k         = 2048;
        mopts.moe_m         = 512;
    }

    // Enumerate all GPU / accelerator devices first, then CPU last (matching fit-advisor convention)
    std::vector<ggml_backend_dev_t> devs;
    ggml_backend_dev_t cpu_dev = nullptr;
    const size_t n_all = ggml_backend_dev_count();
    for (size_t i = 0; i < n_all; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto dtype = ggml_backend_dev_type(d);
        if (dtype == GGML_BACKEND_DEVICE_TYPE_GPU || dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            devs.push_back(d);
        } else if (dtype == GGML_BACKEND_DEVICE_TYPE_CPU && !cpu_dev) {
            cpu_dev = d;
        }
    }
    if (cpu_dev) {
        devs.push_back(cpu_dev);
    }
    if (devs.empty()) {
        err = "no ggml backend devices found";
        return false;
    }

    const int n_threads = opts.n_threads > 0 ? opts.n_threads : common_cpu_get_num_math();

    // Snapshot free memory BEFORE running benchmark kernels (which lazily allocate CUDA context/modules)
    struct mem_snap {
        size_t free  = 0;
        size_t total = 0;
    };
    std::vector<mem_snap> snaps(devs.size());
    for (size_t i = 0; i < devs.size(); ++i) {
        ggml_backend_dev_memory(devs[i], &snaps[i].free, &snaps[i].total);
        if (ggml_backend_dev_type(devs[i]) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            const size_t avail = llama_get_memory_available();
            if (avail > 0) {
                snaps[i].free = avail;
            }
        }
    }

    for (size_t i = 0; i < devs.size(); ++i) {
        ggml_backend_dev_t dev = devs[i];
        const bool is_cpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
        const auto fp = fit_advisor_fingerprint(dev, is_cpu ? n_threads : 0);

        const auto & meas = out.measurements.ensure(dev, mopts, opts.force);
        if (!has_inv) {
            // Pass 2 (incremental, force=false): medium DeepSeek-V4.1-class MoE (e384x6, 5120x2304) + hd256
            fit_advisor_measure_options mopts_med = mopts;
            mopts_med.weight_types.clear();
            mopts_med.measure_copy  = false;
            mopts_med.head_size     = 256;
            mopts_med.head_size_v   = 256;
            mopts_med.n_head        = 24;
            mopts_med.n_head_kv     = 4;
            mopts_med.moe_types     = ladder;
            mopts_med.n_expert      = 384;
            mopts_med.n_expert_used = 6;
            mopts_med.moe_k         = 5120;
            mopts_med.moe_m         = 2304;
            (void) out.measurements.ensure(dev, mopts_med, /*force=*/false);

            // Pass 3 (incremental, force=false): frontier large-MoE (e256x8, 6144x2048)
            fit_advisor_measure_options mopts_large = mopts_med;
            mopts_large.n_expert      = 256;
            mopts_large.n_expert_used = 8;
            mopts_large.moe_k         = 6144;
            mopts_large.moe_m         = 2048;
            (void) out.measurements.ensure(dev, mopts_large, /*force=*/false);
        }

        quant_advisor_hw_device hd;
        hd.name              = ggml_backend_dev_name(dev);
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
        hd.buft              = buft ? ggml_backend_buft_name(buft) : hd.name;
        hd.fingerprint_key   = fp.key();
        hd.total_memory      = (int64_t) snaps[i].total;
        hd.free_memory       = (int64_t) snaps[i].free;
        hd.is_cpu            = is_cpu;
        hd.offload_min_batch = is_cpu ? 0 : fit_advisor_offload_min_batch(dev);
        if (is_cpu) {
            hd.margin = 4ll * 1024 * 1024 * 1024; // keep 4 GiB OS headroom on host RAM
        } else {
            const int64_t rt = meas.runtime_overhead_bytes > 0 ? meas.runtime_overhead_bytes : (512ll * 1024 * 1024);
            hd.margin = rt + FIT_ADVISOR_MARGIN_PAD;
        }
        out.devices.push_back(std::move(hd));
    }

    out.measurements.ensure_pairs(devs, n_threads, opts.force);

    // Also persist into fit-advisor's default cache so fit-advisor benefits immediately
    out.measurements.save(fit_advisor_measurements::default_path());

    if (!opts.out_path.empty()) {
        if (!out.save(opts.out_path, err)) {
            return false;
        }
    }
    return true;
}
