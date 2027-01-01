// llama-quant-advisor: modular hardware-aware dynamic quantization + placement advisor
//
// Subcommands:
//   inspect        <model.gguf> -o inventory.json
//   blend-imatrix  --imatrix poetry=p.gguf:2,lit=l.gguf:2,code=c.gguf:0.5 -o blended.gguf
//   bench          [--inventory inventory.json] -o hardware_<host>.json
//   profile        --inventory inventory.json --work-model ... --source ... --corpora ... -o sensitivity.json
//   solve          --inventory ... --sensitivity ... --hardware ... [--pareto N | --min-gen-tps X | --max-kld Y]
//   verify         --inventory ... --sensitivity ... --hardware ... --recipe ... --work-model ... --source ...
//   build          --recipe recipe.json --source model-q8_0.gguf [--imatrix blended.gguf] -o model-custom.gguf

#include "bench.h"
#include "imatrix_blend.h"
#include "inspect.h"
#include "quant_probe.h"
#include "quant_solve.h"
#include "schema.h"
#include "verify.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

void print_help() {
    std::printf(
        "usage: llama-quant-advisor <command> [options]\n\n"
        "Modular 4-stage hardware-aware dynamic quantization + placement advisor:\n"
        "  inspect        Export quant-invariant inventory.json from any GGUF header\n"
        "  baseline       Zero-disk high-precision (auto/BF16/F16/F32/Q8_0) imatrix + ref_logits capture\n"
        "  calibrate      Single-load end-to-end calibration: baseline + blend + Sim D profile + KV + MTP\n"
        "  blend-imatrix  Algebraically blend per-corpus .imatrix GGUFs with custom weights (<1s)\n"
        "  bench          Benchmark target machine GPUs+CPU across the quant ladder (no weights needed)\n"
        "  profile        Measure Tier-0 MSE + multi-corpus KLD/p95/Top-1/PPL sensitivities via hot-swap\n"
        "  solve          Offline HiGHS joint (device, quant_type) MILP + Pareto frontier (no GPU/weights)\n"
        "  verify         Trust-Region real-KLD optimization + paired swap polish (auto section fallback)\n"
        "  eval-gguf      Read-only whole-model KLD/Top-1/PPL evaluation of any GGUF (supports saved ref logits)\n"
        "  build          Invoke llama-quantize or safetensors streamer from a verified recipe_<host>.json\n\n"
        "Run 'llama-quant-advisor <command> --help' for command-specific options.\n");
}

std::map<std::string, double> parse_weights(const std::string & csv) {
    std::map<std::string, double> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const size_t eq = item.find('=');
        if (eq == std::string::npos) { continue; }
        out[item.substr(0, eq)] = std::stod(item.substr(eq + 1));
    }
    return out;
}

std::vector<std::string> parse_csv_list(const std::string & csv) {
    std::vector<std::string> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        while (!item.empty() && std::isspace((unsigned char) item.front())) { item.erase(item.begin()); }
        while (!item.empty() && std::isspace((unsigned char) item.back()))  { item.pop_back(); }
        if (!item.empty()) {
            out.push_back(std::move(item));
        }
    }
    return out;
}

int cmd_baseline(int argc, char ** argv) {
    quant_advisor_baseline_options opts;
    std::string imat_spec, probe_spec, val_spec, val_long_spec;
    int imat_chunks = 60, probe_chunks = 3, val_chunks = 3, val_long_chunks = 2;

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf(
                "usage: llama-quant-advisor baseline --source <safetensors_dir|model.gguf> --out-dir <dir>\n"
                "         [--baseline-type auto|bf16|f16|f32|q8_0] [--band 8]\n"
                "         [--imatrix-corpora poetry=p.txt,...] [--imatrix-ctx 512] [--imatrix-chunks 60]\n"
                "         [--long-imatrix long.txt] [--long-ctx 4096] [--long-chunks 25]\n"
                "         [--probe-corpora ...] [--probe-ctx 512] [--probe-chunks 3]\n"
                "         [--val-corpora ...] [--val-ctx 512] [--val-chunks 3]\n"
                "         [--val-long-corpora ...] [--val-long-ctx 4096] [--val-long-chunks 2]\n"
                "         [--pack-chunks 6] [--parse-special] [--ngl 999] [--force]\n");
            return 0;
        } else if (a == "--source" && i + 1 < argc)           { opts.source_path = argv[++i]; }
        else if ((a == "--out-dir" || a == "-o") && i + 1 < argc) { opts.out_dir = argv[++i]; }
        else if (a == "--baseline-type" && i + 1 < argc)      { opts.baseline_type = argv[++i]; }
        else if (a == "--band" && i + 1 < argc)               { opts.layer_band_size = std::stoi(argv[++i]); }
        else if (a == "--imatrix-corpora" && i + 1 < argc)    { imat_spec = argv[++i]; }
        else if (a == "--imatrix-ctx" && i + 1 < argc)        { opts.imatrix_ctx = std::stoi(argv[++i]); }
        else if (a == "--imatrix-chunks" && i + 1 < argc)     { imat_chunks = std::stoi(argv[++i]); }
        else if (a == "--long-imatrix" && i + 1 < argc)       { opts.long_imatrix_path = argv[++i]; }
        else if (a == "--long-ctx" && i + 1 < argc)           { opts.long_ctx = std::stoi(argv[++i]); }
        else if (a == "--long-chunks" && i + 1 < argc)        { opts.long_imatrix_chunks = std::stoi(argv[++i]); }
        else if (a == "--probe-corpora" && i + 1 < argc)      { probe_spec = argv[++i]; }
        else if (a == "--probe-ctx" && i + 1 < argc)          { opts.probe_ctx = std::stoi(argv[++i]); }
        else if (a == "--probe-chunks" && i + 1 < argc)       { probe_chunks = std::stoi(argv[++i]); }
        else if (a == "--val-corpora" && i + 1 < argc)        { val_spec = argv[++i]; }
        else if (a == "--val-ctx" && i + 1 < argc)            { opts.val_ctx = std::stoi(argv[++i]); }
        else if (a == "--val-chunks" && i + 1 < argc)         { val_chunks = std::stoi(argv[++i]); }
        else if (a == "--val-long-corpora" && i + 1 < argc)   { val_long_spec = argv[++i]; }
        else if (a == "--val-long-ctx" && i + 1 < argc)       { opts.val_long_ctx = std::stoi(argv[++i]); }
        else if (a == "--val-long-chunks" && i + 1 < argc)    { val_long_chunks = std::stoi(argv[++i]); }
        else if (a == "--pack-chunks" && i + 1 < argc)        { const std::string v = argv[++i]; opts.pack_chunks = (v == "auto" || v == "AUTO") ? 0 : std::stoi(v); }
        else if (a == "--split-mode" && i + 1 < argc)         { const std::string v = argv[++i]; opts.split_mode = (v == "row") ? LLAMA_SPLIT_MODE_ROW : LLAMA_SPLIT_MODE_LAYER; }
        else if (a == "--ngl" && i + 1 < argc)                { opts.n_gpu_layers = std::stoi(argv[++i]); }
        else if ((a == "-t" || a == "--threads") && i + 1 < argc) { opts.n_threads = std::stoi(argv[++i]); }
        else if (a == "--quant-threads" && i + 1 < argc)      { opts.n_quant_threads = std::stoi(argv[++i]); }
        else if (a == "--ram-reserve-gib" && i + 1 < argc)    { opts.ram_reserve_gib = std::stod(argv[++i]); }
        else if (a == "--vram-reserve-gib" && i + 1 < argc)   { opts.vram_reserve_gib = std::stod(argv[++i]); }
        else if (a == "--no-op-offload")                      { opts.op_offload = false; }
        else if (a == "--parse-special")                      { opts.parse_special = true; }
        else if (a == "--force")                              { opts.force_rerun = true; }
        else if (a == "--python" && i + 1 < argc)             { opts.source_opts.python_bin = argv[++i]; }
        else if (a == "--no-merge-shared")                    { opts.source_opts.no_merge_shared = true; }
        else if (a == "--lora" && i + 1 < argc)               { opts.source_opts.lora_path = argv[++i]; }
        else if (a == "--lora-scale" && i + 1 < argc)         { opts.source_opts.lora_scale = std::stof(argv[++i]); }
    }
    if (!imat_spec.empty())     { opts.imatrix_corpora  = quant_advisor_parse_corpora(imat_spec, imat_chunks); }
    if (!probe_spec.empty())    { opts.probe_corpora    = quant_advisor_parse_corpora(probe_spec, probe_chunks); }
    if (!val_spec.empty())      { opts.val_corpora      = quant_advisor_parse_corpora(val_spec, val_chunks); }
    if (!val_long_spec.empty()) { opts.val_long_corpora = quant_advisor_parse_corpora(val_long_spec, val_long_chunks); }

    std::string err;
    if (!quant_advisor_run_baseline(opts, err)) {
        std::fprintf(stderr, "baseline failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("Zero-disk baseline complete in %s\n", opts.out_dir.c_str());
    return 0;
}

int cmd_calibrate(int argc, char ** argv) {
    quant_advisor_calibrate_options opts;
    opts.baseline.pack_chunks = 0; // auto
    opts.profile.pack_chunks  = 0; // auto
    opts.profile.skip_mse     = true;
    int imat_chunks = 16, probe_chunks = 2;
    std::string imat_spec, probe_spec;

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf(
                "usage: llama-quant-advisor calibrate --source <safetensors_dir|model.gguf> --out-dir <dir>\n"
                "         [--baseline-type auto|bf16|f16|f32|q8_0] [--band 8]\n"
                "         [--imatrix-corpora poetry=p.txt,...] [--imatrix-ctx 512] [--imatrix-chunks 16]\n"
                "         [--long-imatrix long.txt] [--long-ctx 4096] [--long-chunks 12] [--long-weight 1.0]\n"
                "         [--probe-corpora poetry=p.txt,...] [--probe-ctx 512] [--probe-chunks 2]\n"
                "         [--ladder ...] [--pack-chunks auto] [--parse-special] [--ngl 999] [--force]\n"
                "         [--min-full-probe-share 0.005] [--no-pool-byte-cap] [--no-kv-probe] [--no-mtp-probe]\n"
                "         [-o sensitivity_base.json]\n");
            return 0;
        } else if (a == "--source" && i + 1 < argc)              { opts.baseline.source_path = argv[++i]; }
        else if (a == "--out-dir" && i + 1 < argc)               { opts.baseline.out_dir = argv[++i]; }
        else if ((a == "-o" || a == "--out") && i + 1 < argc)    { opts.profile.sensitivity_path = argv[++i]; }
        else if (a == "--baseline-type" && i + 1 < argc)         { opts.baseline.baseline_type = argv[++i]; }
        else if (a == "--band" && i + 1 < argc)                  { opts.baseline.layer_band_size = std::stoi(argv[++i]); }
        else if (a == "--imatrix-corpora" && i + 1 < argc)       { imat_spec = argv[++i]; }
        else if (a == "--imatrix-ctx" && i + 1 < argc)           { opts.baseline.imatrix_ctx = std::stoi(argv[++i]); }
        else if (a == "--imatrix-chunks" && i + 1 < argc)        { imat_chunks = std::stoi(argv[++i]); }
        else if (a == "--long-imatrix" && i + 1 < argc)          { opts.baseline.long_imatrix_path = argv[++i]; }
        else if (a == "--long-ctx" && i + 1 < argc)              { opts.baseline.long_ctx = std::stoi(argv[++i]); }
        else if (a == "--long-chunks" && i + 1 < argc)           { opts.baseline.long_imatrix_chunks = std::stoi(argv[++i]); }
        else if (a == "--long-weight" && i + 1 < argc)           { opts.long_imatrix_weight = std::stod(argv[++i]); }
        else if (a == "--probe-corpora" && i + 1 < argc)         { probe_spec = argv[++i]; }
        else if (a == "--probe-ctx" && i + 1 < argc)             { opts.baseline.probe_ctx = std::stoi(argv[++i]); opts.profile.n_ctx = opts.baseline.probe_ctx; opts.profile.n_batch = opts.baseline.probe_ctx; }
        else if (a == "--probe-chunks" && i + 1 < argc)          { probe_chunks = std::stoi(argv[++i]); }
        else if (a == "--ladder" && i + 1 < argc)                { opts.profile.ladder = quant_advisor_parse_ladder(argv[++i]); }
        else if (a == "--anchor" && i + 1 < argc)                { opts.profile.anchor_name = argv[++i]; }
        else if (a == "--pack-chunks" && i + 1 < argc)           { const std::string v = argv[++i]; const int p = (v == "auto" || v == "AUTO") ? 0 : std::stoi(v); opts.baseline.pack_chunks = p; opts.profile.pack_chunks = p; }
        else if (a == "--split-mode" && i + 1 < argc)            { const std::string v = argv[++i]; const auto sm = (v == "row") ? LLAMA_SPLIT_MODE_ROW : LLAMA_SPLIT_MODE_LAYER; opts.baseline.split_mode = sm; opts.profile.split_mode = sm; }
        else if (a == "--ngl" && i + 1 < argc)                   { opts.baseline.n_gpu_layers = std::stoi(argv[++i]); opts.profile.n_gpu_layers = opts.baseline.n_gpu_layers; }
        else if ((a == "-t" || a == "--threads") && i + 1 < argc){ opts.baseline.n_threads = std::stoi(argv[++i]); opts.profile.n_threads = opts.baseline.n_threads; }
        else if (a == "--quant-threads" && i + 1 < argc)         { opts.baseline.n_quant_threads = std::stoi(argv[++i]); opts.profile.n_quant_threads = opts.baseline.n_quant_threads; }
        else if (a == "--ram-reserve-gib" && i + 1 < argc)       { opts.baseline.ram_reserve_gib = std::stod(argv[++i]); }
        else if (a == "--vram-reserve-gib" && i + 1 < argc)      { opts.baseline.vram_reserve_gib = std::stod(argv[++i]); }
        else if (a == "--no-op-offload")                         { opts.baseline.op_offload = false; opts.profile.op_offload = false; }
        else if (a == "--parse-special")                         { opts.baseline.parse_special = true; opts.profile.parse_special = true; }
        else if (a == "--force")                                 { opts.baseline.force_rerun = true; }
        else if (a == "--python" && i + 1 < argc)                { opts.baseline.source_opts.python_bin = argv[++i]; opts.profile.source_opts.python_bin = opts.baseline.source_opts.python_bin; }
        else if (a == "--no-merge-shared")                       { opts.baseline.source_opts.no_merge_shared = true; opts.profile.source_opts.no_merge_shared = true; }
        else if (a == "--lora" && i + 1 < argc)                  { opts.baseline.source_opts.lora_path = argv[++i]; opts.profile.source_opts.lora_path = opts.baseline.source_opts.lora_path; }
        else if (a == "--lora-scale" && i + 1 < argc)            { opts.baseline.source_opts.lora_scale = std::stof(argv[++i]); opts.profile.source_opts.lora_scale = opts.baseline.source_opts.lora_scale; }
        else if (a == "--no-kv-probe")                           { opts.profile.probe_kv = false; }
        else if (a == "--no-mtp-probe")                          { opts.profile.probe_mtp = false; }
        else if (a == "--mtp-max-depth" && i + 1 < argc)         { opts.profile.mtp_max_depth = std::stoi(argv[++i]); }
        else if (a == "--mtp-rollout-toks" && i + 1 < argc)      { opts.profile.mtp_rollout_toks = std::stoi(argv[++i]); }
        else if (a == "--min-full-probe-share" && i + 1 < argc)  { opts.profile.min_full_probe_share = std::stod(argv[++i]); }
        else if (a == "--no-pool-byte-cap")                      { opts.profile.pool_byte_cap = false; }
        else if (a == "--no-adaptive-bisection")                 { opts.profile.adaptive_bisection = false; }
        else if (a == "--bisect-tol" && i + 1 < argc)            { opts.profile.bisect_tol = std::stod(argv[++i]); }
        else if (a == "--max-probe-slope" && i + 1 < argc)       { opts.profile.max_probe_slope = std::stod(argv[++i]); }
        else if (a == "--no-floor-anchor")                       { opts.profile.floor_anchor = false; }
        else if (a == "--no-joint-ffn")                          { opts.profile.joint_ffn_probe = false; }
    }
    if (!imat_spec.empty())  { opts.baseline.imatrix_corpora = quant_advisor_parse_corpora(imat_spec, imat_chunks); }
    if (!probe_spec.empty()) { opts.baseline.probe_corpora   = quant_advisor_parse_corpora(probe_spec, probe_chunks); }

    quant_advisor_sensitivity sens;
    std::string err;
    if (!quant_advisor_calibrate(opts, sens, err)) {
        std::fprintf(stderr, "calibrate failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("Single-load calibration complete in %s (%zu anchors, %zu kv entries, %zu mtp entries)\n",
        opts.baseline.out_dir.c_str(), sens.anchors.size(), sens.kv_entries.size(), sens.mtp_entries.size());
    return 0;
}

int cmd_inspect(int argc, char ** argv) {
    quant_advisor_inspect_options opts;
    std::string out_path = "inventory.json";
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf("usage: llama-quant-advisor inspect -m <model.gguf> [-o inventory.json] [--band N] [--no-graph]\n");
            return 0;
        } else if ((a == "-m" || a == "--model") && i + 1 < argc) {
            opts.model_path = argv[++i];
        } else if ((a == "-o" || a == "--out") && i + 1 < argc) {
            out_path = argv[++i];
        } else if (a == "--band" && i + 1 < argc) {
            opts.layer_band_size = std::stoi(argv[++i]);
        } else if (a == "--no-graph") {
            opts.with_graph = false;
        } else if (opts.model_path.empty() && a[0] != '-') {
            opts.model_path = a;
        }
    }
    quant_advisor_inventory inv;
    std::string err;
    if (!quant_advisor_inspect(opts, inv, err)) {
        std::fprintf(stderr, "inspect failed: %s\n", err.c_str());
        return 1;
    }
    if (!inv.save(out_path, err)) {
        std::fprintf(stderr, "failed saving %s: %s\n", out_path.c_str(), err.c_str());
        return 1;
    }
    std::printf("Wrote %s (%s, %u layers, %zu tensors, %zu groups, %.2fB params)\n",
        out_path.c_str(), inv.arch.c_str(), inv.n_layer, inv.tensors.size(), inv.groups.size(),
        (double) inv.total_elements() / 1e9);
    return 0;
}

int cmd_blend_imatrix(int argc, char ** argv) {
    std::string spec;
    std::string out_path = "imatrix-blended.gguf";
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf("usage: llama-quant-advisor blend-imatrix --imatrix label=file.gguf:weight,... [-o imatrix-blended.gguf]\n");
            return 0;
        } else if ((a == "--imatrix" || a == "-i") && i + 1 < argc) {
            spec = argv[++i];
        } else if ((a == "-o" || a == "--out") && i + 1 < argc) {
            out_path = argv[++i];
        }
    }
    if (spec.empty()) {
        std::fprintf(stderr, "error: --imatrix is required\n");
        return 1;
    }
    quant_advisor_blended_imatrix blended;
    std::string err;
    try {
        const auto sources = quant_advisor_parse_imatrix_spec(spec);
        if (!quant_advisor_blend_imatrix(sources, blended, err) ||
            !quant_advisor_save_imatrix_gguf(blended, out_path, err)) {
            std::fprintf(stderr, "blend-imatrix failed: %s\n", err.c_str());
            return 1;
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "blend-imatrix failed: %s\n", e.what());
        return 1;
    }
    std::printf("Wrote blended imatrix %s (hash=%s, %zu tensors)\n",
        out_path.c_str(), blended.blend_hash.c_str(), blended.imatrix.entries.size());
    return 0;
}

int cmd_bench(int argc, char ** argv) {
    quant_advisor_bench_options opts;
    opts.out_path = "hardware.json";
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf("usage: llama-quant-advisor bench [--inventory inventory.json] [--cache hardware.json] [-o hardware.json] [--ladder ...] [--threads N] [--force]\n");
            return 0;
        } else if (a == "--inventory" && i + 1 < argc) {
            opts.inventory_path = argv[++i];
        } else if (a == "--cache" && i + 1 < argc) {
            opts.cache_path = argv[++i];
        } else if ((a == "-o" || a == "--out") && i + 1 < argc) {
            opts.out_path = argv[++i];
        } else if (a == "--hostname" && i + 1 < argc) {
            opts.hostname = argv[++i];
        } else if (a == "--ladder" && i + 1 < argc) {
            opts.ladder = quant_advisor_parse_ladder(argv[++i]);
        } else if ((a == "-t" || a == "--threads") && i + 1 < argc) {
            opts.n_threads = std::stoi(argv[++i]);
        } else if (a == "--force") {
            opts.force = true;
        } else if (a == "-v" || a == "--verbose") {
            opts.verbose = true;
        }
    }
    quant_advisor_hardware hw;
    std::string err;
    if (!quant_advisor_bench(opts, hw, err)) {
        std::fprintf(stderr, "bench failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("Wrote %s for host '%s' (%zu devices)\n", opts.out_path.c_str(), hw.hostname.c_str(), hw.devices.size());
    for (const auto & d : hw.devices) {
        std::printf("  %-10s %-10s free=%6.1f GiB / total=%6.1f GiB (margin=%.2f GiB)\n",
            d.name.c_str(), d.buft.c_str(),
            (double) d.free_memory / (1024.0 * 1024.0 * 1024.0),
            (double) d.total_memory / (1024.0 * 1024.0 * 1024.0),
            (double) d.margin / (1024.0 * 1024.0 * 1024.0));
    }
    return 0;
}

int cmd_profile(int argc, char ** argv) {
    quant_advisor_profile_options opts;
    opts.sensitivity_path = "sensitivity.json";
    int default_chunks = 4;
    std::string corpora_spec;
    std::string imat_spec;

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf(
                "usage: llama-quant-advisor profile --inventory inventory.json --source model-q8_0.gguf\n"
                "         [--work-model model-base.gguf] [--ref-model model-q8_0.gguf]\n"
                "         [--imatrix poetry=p.gguf:2,lit=l.gguf:2] [--corpora poetry=p.txt,lit=l.txt]\n"
                "         [--anchor anchor_3.1bpw] [--ladder ...] [--chunks 4] [--ctx 512] [--ngl -1]\n"
                "         [--mse-only] [-o sensitivity.json]\n");
            return 0;
        } else if (a == "--inventory" && i + 1 < argc) { opts.inventory_path   = argv[++i]; }
        else if (a == "--work-model" && i + 1 < argc)  { opts.work_model_path  = argv[++i]; }
        else if (a == "--source" && i + 1 < argc)      { opts.source_gguf_path = argv[++i]; }
        else if (a == "--ref-model" && i + 1 < argc)   { opts.ref_model_path   = argv[++i]; }
        else if ((a == "-o" || a == "--out") && i + 1 < argc) { opts.sensitivity_path = argv[++i]; }
        else if (a == "--anchor" && i + 1 < argc)      { opts.anchor_name      = argv[++i]; }
        else if (a == "--imatrix" && i + 1 < argc)     { imat_spec             = argv[++i]; }
        else if (a == "--corpora" && i + 1 < argc)     { corpora_spec          = argv[++i]; }
        else if (a == "--ladder" && i + 1 < argc)      { opts.ladder = quant_advisor_parse_ladder(argv[++i]); }
        else if (a == "--chunks" && i + 1 < argc)      { default_chunks        = std::stoi(argv[++i]); }
        else if (a == "--ctx" && i + 1 < argc)         { opts.n_ctx            = std::stoi(argv[++i]); }
        else if (a == "--batch" && i + 1 < argc)       { opts.n_batch          = std::stoi(argv[++i]); }
        else if (a == "--ngl" && i + 1 < argc)         { opts.n_gpu_layers     = std::stoi(argv[++i]); }
        else if ((a == "-t" || a == "--threads") && i + 1 < argc) { opts.n_threads = std::stoi(argv[++i]); }
        else if (a == "--quant-threads" && i + 1 < argc) { opts.n_quant_threads = std::stoi(argv[++i]); }
        else if (a == "--pack-chunks" && i + 1 < argc)   { const std::string v = argv[++i]; opts.pack_chunks = (v == "auto" || v == "AUTO") ? 0 : std::stoi(v); }
        else if (a == "--split-mode" && i + 1 < argc)    { const std::string v = argv[++i]; opts.split_mode = (v == "row") ? LLAMA_SPLIT_MODE_ROW : LLAMA_SPLIT_MODE_LAYER; }
        else if (a == "--no-op-offload")                 { opts.op_offload      = false; }
        else if (a == "--no-kv-probe")                 { opts.probe_kv         = false; }
        else if (a == "--no-mtp-probe")                { opts.probe_mtp        = false; }
        else if (a == "--mtp-max-depth" && i + 1 < argc) { opts.mtp_max_depth  = std::stoi(argv[++i]); }
        else if (a == "--mtp-rollout-toks" && i + 1 < argc) { opts.mtp_rollout_toks = std::stoi(argv[++i]); }
        else if (a == "--mse-only")                    { opts.mse_only         = true; }
        else if (a == "--skip-mse")                    { opts.skip_mse         = true; }
        else if (a == "--parse-special")               { opts.parse_special    = true; }
        else if (a == "--save-ref-logits" && i + 1 < argc) { opts.save_ref_logits_path = argv[++i]; }
        else if (a == "--load-ref-logits" && i + 1 < argc) { opts.load_ref_logits_path = argv[++i]; }
        else if ((a == "-ot" || a == "--override-tensor") && i + 1 < argc) { opts.tensor_buft_overrides.push_back(argv[++i]); }
        else if (a == "--python" && i + 1 < argc)      { opts.source_opts.python_bin = argv[++i]; }
        else if (a == "--no-merge-shared")             { opts.source_opts.no_merge_shared = true; }
        else if (a == "--lora" && i + 1 < argc)        { opts.source_opts.lora_path = argv[++i]; }
        else if (a == "--lora-scale" && i + 1 < argc)  { opts.source_opts.lora_scale = std::stof(argv[++i]); }
        else if (a == "--work-type" && i + 1 < argc)   { opts.work_model_type = argv[++i]; }
        else if (a == "--window-bg" && i + 1 < argc)   { opts.window_bg = argv[++i]; }
        else if (a == "--window-mem-gib" && i + 1 < argc) { opts.window_mem_gib = std::stod(argv[++i]); }
        else if (a == "--min-full-probe-share" && i + 1 < argc) { opts.min_full_probe_share = std::stod(argv[++i]); }
        else if (a == "--no-adaptive-bisection")       { opts.adaptive_bisection = false; }
        else if (a == "--bisect-tol" && i + 1 < argc)  { opts.bisect_tol = std::stod(argv[++i]); }
        else if (a == "--max-probe-slope" && i + 1 < argc) { opts.max_probe_slope = std::stod(argv[++i]); }
        else if (a == "--no-floor-anchor")             { opts.floor_anchor = false; }
        else if (a == "--no-joint-ffn")                { opts.joint_ffn_probe = false; }
        else if (a == "--no-pool-byte-cap")            { opts.pool_byte_cap = false; }
    }
    if (opts.work_model_path.empty()) {
        opts.work_model_path = opts.source_gguf_path;
    }
    if (!imat_spec.empty()) {
        opts.imatrix_sources = quant_advisor_parse_imatrix_spec(imat_spec);
    }
    if (!corpora_spec.empty()) {
        opts.corpora = quant_advisor_parse_corpora(corpora_spec, default_chunks);
    }

    quant_advisor_sensitivity sens;
    std::string err;
    if (!quant_advisor_profile(opts, sens, err)) {
        std::fprintf(stderr, "profile failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("Wrote %s (%zu anchors, %zu kv entries, %zu mtp entries)\n",
        opts.sensitivity_path.c_str(), sens.anchors.size(), sens.kv_entries.size(), sens.mtp_entries.size());
    return 0;
}

int cmd_solve(int argc, char ** argv) {
    std::string inv_path, sens_path, hw_path;
    std::string out_recipe = "recipe.json";
    std::string out_ini;
    int pareto_n = 0;
    quant_advisor_solve_options opts;

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf(
                "usage: llama-quant-advisor solve --inventory inv.json --sensitivity sens.json --hardware hw.json\n"
                "         [--workload chat|rag|batch|agent] [--ctx 8192] [--slots 1] [--ubatch 512,2048,4096]\n"
                "         [--min-gen-tps X | --max-kld Y | --pareto N]\n"
                "         [--corpus-weight poetry=2,literature=2,code=0.5]\n"
                "         [--p95-thresh 0.15] [--top1-thresh 0.06]\n"
                "         [--gpus 0,1,2 | CUDA0,CUDA1] [--reserve-ram-gib N] [--reserve-vram-gib N]\n"
                "         [--time-limit S] [-o recipe.json] [--emit-ini preset.ini]\n");
            return 0;
        } else if (a == "--inventory" && i + 1 < argc)     { inv_path  = argv[++i]; }
        else if (a == "--sensitivity" && i + 1 < argc)     { sens_path = argv[++i]; }
        else if (a == "--hardware" && i + 1 < argc)        { hw_path   = argv[++i]; }
        else if ((a == "-o" || a == "--out") && i + 1 < argc) { out_recipe = argv[++i]; }
        else if (a == "--emit-ini" && i + 1 < argc)        { out_ini   = argv[++i]; }
        else if (a == "--workload" && i + 1 < argc)        { opts.workload = argv[++i]; }
        else if (a == "--ctx" && i + 1 < argc)             { opts.n_ctx    = (uint32_t) std::stoul(argv[++i]); }
        else if (a == "--slots" && i + 1 < argc)           { opts.n_slots  = (uint32_t) std::stoul(argv[++i]); }
        else if (a == "--ubatch" && i + 1 < argc) {
            opts.ubatch_opts.clear();
            for (const auto & tok : parse_csv_list(argv[++i])) {
                opts.ubatch_opts.push_back((uint32_t) std::stoul(tok));
            }
        }
        else if (a == "--min-gen-tps" && i + 1 < argc)     { opts.mode = QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED; opts.min_gen_tps = std::stod(argv[++i]); }
        else if (a == "--max-request-s" && i + 1 < argc)   { opts.mode = QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED; opts.max_request_s = std::stod(argv[++i]); }
        else if (a == "--max-kld" && i + 1 < argc)         { opts.mode = QUANT_ADVISOR_MODE_MIN_TIME_FOR_KLD; opts.max_kld = std::stod(argv[++i]); }
        else if (a == "--preset" && i + 1 < argc)          { quant_advisor_apply_solve_preset(argv[++i], opts); }
        else if (a == "--e-gen" && i + 1 < argc)           { opts.mode = QUANT_ADVISOR_MODE_ELASTIC; opts.e_gen = std::stod(argv[++i]); }
        else if (a == "--e-pp" && i + 1 < argc)            { opts.mode = QUANT_ADVISOR_MODE_ELASTIC; opts.e_pp  = std::stod(argv[++i]); }
        else if (a == "--target-gen-tps" && i + 1 < argc)  { opts.mode = QUANT_ADVISOR_MODE_ELASTIC; opts.target_gen_tps = std::stod(argv[++i]); }
        else if (a == "--target-pp-tps" && i + 1 < argc)   { opts.mode = QUANT_ADVISOR_MODE_ELASTIC; opts.target_pp_tps  = std::stod(argv[++i]); }
        else if (a == "--hard-speed-floor")                { opts.hard_speed_floor = true; }
        else if (a == "--vram-headroom" && i + 1 < argc)   { opts.vram_headroom_frac = std::stod(argv[++i]); }
        else if (a == "--headroom-penalty" && i + 1 < argc){ opts.vram_headroom_penalty = std::stod(argv[++i]); }
        else if (a == "--free-gpu-bonus" && i + 1 < argc)  { opts.free_gpu_bonus = std::stod(argv[++i]); }
        else if (a == "--max-band-kld" && i + 1 < argc)    { opts.max_band_kld_thresh = std::stod(argv[++i]); }
        else if (a == "--mainline-compat")                 { opts.mainline_compat = true; opts.allow_old = false; opts.allow_per_dev_op_offload = false; opts.allow_load_mode = false; }
        else if (a == "--no-old")                          { opts.allow_old = false; }
        else if (a == "--mtp-depth" && i + 1 < argc)       { opts.pin_mtp_depth = (uint32_t) std::stoul(argv[++i]); }
        else if (a == "--mtp-type" && i + 1 < argc)        { opts.pin_mtp_type = argv[++i]; }
        else if (a == "--mip-gap" && i + 1 < argc)         { opts.mip_rel_gap = std::stod(argv[++i]); }
        else if (a == "--solve-config" && i + 1 < argc) {
            std::string cerr;
            if (!quant_advisor_load_solve_config(argv[++i], opts, cerr)) {
                std::fprintf(stderr, "solve config error: %s\n", cerr.c_str());
                return 1;
            }
        }
        else if (a == "--pareto" && i + 1 < argc)          { pareto_n  = std::stoi(argv[++i]); }
        else if (a == "--corpus-weight" && i + 1 < argc)   { opts.corpus_weights = parse_weights(argv[++i]); }
        else if (a == "--p95-thresh" && i + 1 < argc)      { opts.p95_kld_threshold   = std::stod(argv[++i]); }
        else if (a == "--p95-penalty" && i + 1 < argc)     { opts.p95_kld_penalty     = std::stod(argv[++i]); }
        else if (a == "--top1-thresh" && i + 1 < argc)     { opts.top1_drop_threshold = std::stod(argv[++i]); }
        else if (a == "--top1-penalty" && i + 1 < argc)    { opts.top1_drop_penalty   = std::stod(argv[++i]); }
        else if (a == "--ladder" && i + 1 < argc)          { opts.ladder = quant_advisor_parse_ladder(argv[++i]); }
        else if (a == "--anchor" && i + 1 < argc)          { opts.anchor_name = argv[++i]; }
        else if (a == "--no-mtp")                          { opts.allow_mtp = false; }
        else if (a == "--mtp-max-depth" && i + 1 < argc)   { opts.max_mtp_depth = (uint32_t) std::stoul(argv[++i]); }
        else if (a == "--gpu-only" || a == "--no-cpu-offload") { opts.gpu_only = true; }
        else if (a == "--ple-mmap" || a == "--engram-mmap")    { opts.ple_mmap = true; }
        else if (a == "--gpus" && i + 1 < argc)            { opts.allowed_gpus = parse_csv_list(argv[++i]); }
        else if (a == "--reserve-ram-gib" && i + 1 < argc) { opts.reserve_ram_gib = std::stod(argv[++i]); }
        else if (a == "--reserve-vram-gib" && i + 1 < argc){ opts.reserve_vram_gib = std::stod(argv[++i]); }
        else if (a == "--time-limit" && i + 1 < argc)      { opts.time_limit_s = std::stod(argv[++i]); }
    }

    quant_advisor_inventory inv;
    quant_advisor_sensitivity sens;
    quant_advisor_hardware hw;
    std::string err;
    if (!inv.load(inv_path, err) || !sens.load(sens_path, err) || !hw.load(hw_path, err)) {
        std::fprintf(stderr, "solve input error: %s\n", err.c_str());
        return 1;
    }

    if (pareto_n > 0) {
        auto pts = quant_advisor_solve_pareto(inv, sens, hw, opts, pareto_n);
        if (pts.empty()) {
            std::fprintf(stderr, "solve pareto: no feasible points found\n");
            return 1;
        }
        std::printf("\nPareto Frontier for %s on %s (%zu points):\n", inv.model_name.c_str(), hw.hostname.c_str(), pts.size());
        std::printf("  #  Size (GiB)   BPW   Gen tok/s   PP tok/s    Pred KLD    p95 KLD   Top1Drop   KV      MTP\n");
        std::printf("-----------------------------------------------------------------------------------------------\n");
        for (size_t i = 0; i < pts.size(); ++i) {
            const auto & r = pts[i].recipe;
            std::string mtp_str = "off";
            if (r.use_mtp) {
                mtp_str = "d" + std::to_string(r.mtp_draft_n);
                if (!r.mtp_type.empty()) {
                    mtp_str += "/" + r.mtp_type;
                }
            }
            std::printf(" %2zu  %9.2f  %5.2f  %9.2f  %9.1f  %10.5f  %9.5f  %8.2f%%  %-4s/%-4s %s\n",
                i + 1,
                (double) r.predicted_bytes / (1024.0 * 1024.0 * 1024.0),
                r.predicted_bpw,
                r.predicted_gen_tps,
                r.predicted_prompt_tps,
                r.predicted_metrics.mean_kld,
                r.predicted_metrics.p95_kld,
                r.predicted_metrics.top1_drop * 100.0,
                ggml_type_name(r.kv_type_k), ggml_type_name(r.kv_type_v),
                mtp_str.c_str());
        }
        // Save midpoint / balanced knee recipe by default
        const auto & chosen = pts[pts.size() / 2].recipe;
        chosen.save(out_recipe, err);
        std::printf("\nSaved knee recipe (#%zu) to %s\n", pts.size() / 2 + 1, out_recipe.c_str());
        return 0;
    }

    auto res = quant_advisor_solve(inv, sens, hw, opts);
    if (!res.ok) {
        std::fprintf(stderr, "solve failed: %s\n", res.error.c_str());
        return 1;
    }
    if (!res.recipe.save(out_recipe, err)) {
        std::fprintf(stderr, "failed saving recipe: %s\n", err.c_str());
        return 1;
    }
    if (!out_ini.empty()) {
        std::ofstream f(out_ini);
        f << res.recipe.server_ini;
    }
    std::printf("Solved in %.2fs (%s, obj=%.6f): %.2f GiB (%.2f bpw), est %.2f gen tok/s, pred KLD=%.5f (slacks: p95=%.4f, top1=%.4f)\n",
        res.solve_time_s, res.optimal ? "optimal" : "feasible", res.pred_obj,
        (double) res.recipe.predicted_bytes / (1024.0 * 1024.0 * 1024.0),
        res.recipe.predicted_bpw, res.recipe.predicted_gen_tps,
        res.recipe.predicted_metrics.mean_kld, res.slack_p95, res.slack_top1);
    std::printf("Saved %s\n", out_recipe.c_str());
    return 0;
}

int cmd_verify(int argc, char ** argv) {
    quant_advisor_verify_options opts;
    int default_chunks = 4;
    std::string corpora_spec, imat_spec, batch_spec_path;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf(
                "usage: llama-quant-advisor verify --inventory inv.json --sensitivity sens.json --hardware hw.json\n"
                "         --recipe recipe.json --work-model base.gguf --source q8_0.gguf\n"
                "         [--ref-model q8_0.gguf] [--imatrix ...] --corpora ... [-o recipe-verified.json] [--emit-ini preset.ini]\n"
                "         [--batch-spec verify_batch.json] [--trust-iters 3] [--trust-radius 8] [--swap-polish 8] [--time-limit 60]\n");
            return 0;
        } else if (a == "--inventory" && i + 1 < argc)   { opts.inventory_path      = argv[++i]; }
        else if (a == "--sensitivity" && i + 1 < argc)   { opts.sensitivity_path    = argv[++i]; }
        else if (a == "--hardware" && i + 1 < argc)      { opts.hardware_path       = argv[++i]; }
        else if (a == "--recipe" && i + 1 < argc)        { opts.recipe_in_path      = argv[++i]; }
        else if ((a == "-o" || a == "--out") && i + 1 < argc) { opts.recipe_out_path = argv[++i]; }
        else if (a == "--emit-ini" && i + 1 < argc)      { opts.ini_out_path        = argv[++i]; }
        else if (a == "--batch-spec" && i + 1 < argc)    { batch_spec_path          = argv[++i]; }
        else if (a == "--work-model" && i + 1 < argc)    { opts.work_model_path     = argv[++i]; }
        else if (a == "--source" && i + 1 < argc)        { opts.source_gguf_path    = argv[++i]; }
        else if (a == "--ref-model" && i + 1 < argc)     { opts.ref_model_path      = argv[++i]; }
        else if (a == "--imatrix" && i + 1 < argc)       { imat_spec                = argv[++i]; }
        else if (a == "--corpora" && i + 1 < argc)       { corpora_spec             = argv[++i]; }
        else if (a == "--chunks" && i + 1 < argc)        { default_chunks           = std::stoi(argv[++i]); }
        else if (a == "--ctx" && i + 1 < argc)           { opts.n_ctx               = std::stoi(argv[++i]); }
        else if (a == "--ngl" && i + 1 < argc)           { opts.n_gpu_layers        = std::stoi(argv[++i]); }
        else if ((a == "-t" || a == "--threads") && i + 1 < argc) { opts.n_threads  = std::stoi(argv[++i]); }
        else if (a == "--quant-threads" && i + 1 < argc) { opts.n_quant_threads     = std::stoi(argv[++i]); }
        else if (a == "--pack-chunks" && i + 1 < argc)   { const std::string v = argv[++i]; opts.pack_chunks = (v == "auto" || v == "AUTO") ? 0 : std::stoi(v); }
        else if (a == "--split-mode" && i + 1 < argc)    { const std::string v = argv[++i]; opts.split_mode = (v == "row") ? LLAMA_SPLIT_MODE_ROW : LLAMA_SPLIT_MODE_LAYER; }
        else if (a == "--no-op-offload")                 { opts.op_offload          = false; }
        else if (a == "--trust-iters" && i + 1 < argc)   { opts.max_trust_iters     = std::stoi(argv[++i]); }
        else if (a == "--trust-radius" && i + 1 < argc)  { opts.initial_trust_radius = std::stoi(argv[++i]); }
        else if (a == "--swap-polish" && i + 1 < argc)   { opts.max_swap_polish     = std::stoi(argv[++i]); }
        else if (a == "--time-limit" && i + 1 < argc)    { opts.solve_opts.time_limit_s = std::stod(argv[++i]); }
        else if (a == "--corpus-weight" && i + 1 < argc) { opts.solve_opts.corpus_weights = parse_weights(argv[++i]); }
        else if (a == "--ladder" && i + 1 < argc)        { opts.solve_opts.ladder = quant_advisor_parse_ladder(argv[++i]); }
        else if (a == "--min-gen-tps" && i + 1 < argc)   { opts.solve_opts.mode = QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED; opts.solve_opts.min_gen_tps = std::stod(argv[++i]); }
        else if (a == "--solve-ctx" && i + 1 < argc)     { opts.solve_opts.n_ctx = (uint32_t) std::stoul(argv[++i]); }
        else if (a == "--parse-special")                 { opts.parse_special = true; }
        else if (a == "--save-ref-logits" && i + 1 < argc) { opts.save_ref_logits_path = argv[++i]; }
        else if (a == "--load-ref-logits" && i + 1 < argc) { opts.load_ref_logits_path = argv[++i]; }
        else if ((a == "-ot" || a == "--override-tensor") && i + 1 < argc) { opts.tensor_buft_overrides.push_back(argv[++i]); }
        else if (a == "--python" && i + 1 < argc)        { opts.source_opts.python_bin = argv[++i]; }
        else if (a == "--no-merge-shared")               { opts.source_opts.no_merge_shared = true; }
        else if (a == "--lora" && i + 1 < argc)          { opts.source_opts.lora_path = argv[++i]; }
        else if (a == "--lora-scale" && i + 1 < argc)    { opts.source_opts.lora_scale = std::stof(argv[++i]); }
        else if (a == "--work-type" && i + 1 < argc)     { opts.work_model_type = argv[++i]; }
        else if (a == "--verify-mem-gib" && i + 1 < argc){ opts.verify_mem_gib = std::stod(argv[++i]); }
        else if (a == "--gpus" && i + 1 < argc)          { opts.solve_opts.allowed_gpus = parse_csv_list(argv[++i]); }
        else if (a == "--gpu-only" || a == "--no-cpu-offload") { opts.solve_opts.gpu_only = true; }
        else if (a == "--ple-mmap" || a == "--engram-mmap")    { opts.solve_opts.ple_mmap = true; }
        else if (a == "--no-mtp")                        { opts.solve_opts.allow_mtp = false; }
        else if (a == "--mtp-max-depth" && i + 1 < argc) { opts.solve_opts.max_mtp_depth = (uint32_t) std::stoul(argv[++i]); }
        else if (a == "--reserve-ram-gib" && i + 1 < argc) { opts.solve_opts.reserve_ram_gib = std::stod(argv[++i]); }
        else if (a == "--reserve-vram-gib" && i + 1 < argc){ opts.solve_opts.reserve_vram_gib = std::stod(argv[++i]); }
    }
    if (!imat_spec.empty()) {
        opts.imatrix_sources = quant_advisor_parse_imatrix_spec(imat_spec);
    }
    if (!corpora_spec.empty()) {
        opts.corpora = quant_advisor_parse_corpora(corpora_spec, default_chunks);
    }
    if (!batch_spec_path.empty()) {
        std::vector<quant_advisor_verify_batch_job> jobs;
        std::string err;
        if (!quant_advisor_load_verify_batch_spec(batch_spec_path, opts, jobs, err)) {
            std::fprintf(stderr, "verify batch failed: %s\n", err.c_str());
            return 1;
        }
        std::vector<quant_advisor_verify_result> results;
        const bool all_ok = quant_advisor_verify_batch(opts, jobs, results, err);
        for (size_t i = 0; i < results.size() && i < jobs.size(); ++i) {
            const auto & r = results[i];
            if (r.ok) {
                std::printf("[%s] Verified recipe: real KLD %.6e -> %.6e (initial interaction=%.2fx, TR_steps=%d, swaps=%d%s)\n",
                    jobs[i].label.c_str(), r.initial_real_kld, r.final_real_kld, r.interaction_ratio,
                    r.trust_iters_accepted, r.swaps_accepted,
                    r.used_section_fallback ? (", section-fallback=" + std::to_string(r.sections_verified)).c_str() : "");
            } else {
                std::fprintf(stderr, "[%s] verify failed: %s\n", jobs[i].label.c_str(), r.error.c_str());
            }
        }
        if (!all_ok) {
            std::fprintf(stderr, "verify batch failed: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }
    auto res = quant_advisor_verify(opts);
    if (!res.ok) {
        std::fprintf(stderr, "verify failed: %s\n", res.error.c_str());
        return 1;
    }
    std::printf("Verified recipe: real KLD %.6e -> %.6e (initial interaction=%.2fx, TR_steps=%d, swaps=%d%s)\n",
        res.initial_real_kld, res.final_real_kld, res.interaction_ratio,
        res.trust_iters_accepted, res.swaps_accepted,
        res.used_section_fallback ? (", section-fallback=" + std::to_string(res.sections_verified)).c_str() : "");
    return 0;
}

int cmd_eval_gguf(int argc, char ** argv) {
    quant_advisor_eval_gguf_options opts;
    int default_chunks = 4;
    std::string corpora_spec, out_json;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf(
                "usage: llama-quant-advisor eval-gguf -m <cand.gguf> [--ref-model <ref.gguf> --corpora ...]\n"
                "         [--load-ref-logits ref.bin] [--save-ref-logits ref.bin] [--parse-special]\n"
                "         [--ctx 512] [--batch 512] [--ngl -1] [--kv-k f16] [--kv-v f16] [-o metrics.json]\n");
            return 0;
        } else if ((a == "-m" || a == "--model") && i + 1 < argc) { opts.model_path = argv[++i]; }
        else if (a == "--ref-model" && i + 1 < argc)              { opts.ref_model_path = argv[++i]; }
        else if (a == "--save-ref-logits" && i + 1 < argc)        { opts.save_ref_logits_path = argv[++i]; }
        else if (a == "--load-ref-logits" && i + 1 < argc)        { opts.load_ref_logits_path = argv[++i]; }
        else if (a == "--corpora" && i + 1 < argc)                { corpora_spec = argv[++i]; }
        else if (a == "--chunks" && i + 1 < argc)                 { default_chunks = std::stoi(argv[++i]); }
        else if (a == "--ctx" && i + 1 < argc)                    { opts.n_ctx = std::stoi(argv[++i]); }
        else if (a == "--batch" && i + 1 < argc)                  { opts.n_batch = std::stoi(argv[++i]); }
        else if (a == "--ngl" && i + 1 < argc)                    { opts.n_gpu_layers = std::stoi(argv[++i]); }
        else if ((a == "-t" || a == "--threads") && i + 1 < argc) { opts.n_threads = std::stoi(argv[++i]); }
        else if (a == "--pack-chunks" && i + 1 < argc)            { const std::string v = argv[++i]; opts.pack_chunks = (v == "auto" || v == "AUTO") ? 0 : std::stoi(v); }
        else if (a == "--split-mode" && i + 1 < argc)             { const std::string v = argv[++i]; opts.split_mode = (v == "row") ? LLAMA_SPLIT_MODE_ROW : LLAMA_SPLIT_MODE_LAYER; }
        else if (a == "--no-op-offload")                          { opts.op_offload  = false; }
        else if (a == "--kv-k" && i + 1 < argc)                   { opts.type_k = quant_advisor_parse_type(argv[++i]); }
        else if (a == "--kv-v" && i + 1 < argc)                   { opts.type_v = quant_advisor_parse_type(argv[++i]); }
        else if (a == "--parse-special")                          { opts.parse_special = true; }
        else if ((a == "-ot" || a == "--override-tensor") && i + 1 < argc) { opts.tensor_buft_overrides.push_back(argv[++i]); }
        else if ((a == "-o" || a == "--out") && i + 1 < argc)     { out_json = argv[++i]; }
    }
    if (!corpora_spec.empty()) {
        opts.corpora = quant_advisor_parse_corpora(corpora_spec, default_chunks);
    }
    quant_advisor_metrics m;
    std::string err;
    if (!quant_advisor_eval_gguf(opts, m, err)) {
        std::fprintf(stderr, "eval-gguf failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("eval-gguf overall: mean_kld=%.6e p95_kld=%.6e max_kld=%.6e top1_drop=%.4f top5_drop=%.4f ppl=%.4f (ref=%.4f, dPPL=%+.4f) (n=%lld)\n",
        m.overall.mean_kld, m.overall.p95_kld, m.overall.max_kld,
        m.overall.top1_drop, m.overall.top5_drop,
        m.overall.cand_ppl, m.overall.ref_ppl, m.overall.delta_ppl,
        (long long) m.overall.n_tokens);
    for (const auto & [lbl, cm] : m.by_corpus) {
        std::printf("  %-14s mean_kld=%.6e p95_kld=%.6e top1_drop=%.4f ppl=%.4f (ref=%.4f, dPPL=%+.4f) (n=%lld)\n",
            lbl.c_str(), cm.mean_kld, cm.p95_kld, cm.top1_drop,
            cm.cand_ppl, cm.ref_ppl, cm.delta_ppl, (long long) cm.n_tokens);
    }
    if (!out_json.empty()) {
        std::ofstream fout(out_json);
        fout << "{\n"
             << "  \"overall\": {\"mean_kld\": " << m.overall.mean_kld
             << ", \"p95_kld\": " << m.overall.p95_kld
             << ", \"max_kld\": " << m.overall.max_kld
             << ", \"top1_drop\": " << m.overall.top1_drop
             << ", \"top5_drop\": " << m.overall.top5_drop
             << ", \"ref_ppl\": " << m.overall.ref_ppl
             << ", \"cand_ppl\": " << m.overall.cand_ppl
             << ", \"delta_ppl\": " << m.overall.delta_ppl
             << ", \"n_tokens\": " << m.overall.n_tokens << "},\n"
             << "  \"by_corpus\": {\n";
        size_t idx = 0;
        for (const auto & [lbl, cm] : m.by_corpus) {
            fout << "    \"" << lbl << "\": {\"mean_kld\": " << cm.mean_kld
                 << ", \"p95_kld\": " << cm.p95_kld
                 << ", \"max_kld\": " << cm.max_kld
                 << ", \"top1_drop\": " << cm.top1_drop
                 << ", \"top5_drop\": " << cm.top5_drop
                 << ", \"ref_ppl\": " << cm.ref_ppl
                 << ", \"cand_ppl\": " << cm.cand_ppl
                 << ", \"delta_ppl\": " << cm.delta_ppl
                 << ", \"n_tokens\": " << cm.n_tokens << "}"
                 << (++idx < m.by_corpus.size() ? "," : "") << "\n";
        }
        fout << "  }\n}\n";
    }
    return 0;
}

int cmd_build(int argc, char ** argv) {
    quant_advisor_build_options opts;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf("usage: llama-quant-advisor build --recipe recipe.json --source model-q8_0.gguf -o model-out.gguf [--imatrix blended.gguf] [--quantize-bin llama-quantize] [--dry-run]\n");
            return 0;
        } else if (a == "--recipe" && i + 1 < argc)       { opts.recipe_path      = argv[++i]; }
        else if (a == "--source" && i + 1 < argc)         { opts.source_gguf_path = argv[++i]; }
        else if (a == "--imatrix" && i + 1 < argc)        { opts.imatrix_path     = argv[++i]; }
        else if ((a == "-o" || a == "--out") && i + 1 < argc) { opts.output_gguf_path = argv[++i]; }
        else if (a == "--quantize-bin" && i + 1 < argc)   { opts.quantize_bin     = argv[++i]; }
        else if ((a == "-t" || a == "--threads") && i + 1 < argc) { opts.n_threads = std::stoi(argv[++i]); }
        else if (a == "--dry-run")                        { opts.dry_run          = true; }
        else if (a == "--python" && i + 1 < argc)         { opts.source_opts.python_bin = argv[++i]; }
        else if (a == "--no-merge-shared")                { opts.source_opts.no_merge_shared = true; }
        else if (a == "--lora" && i + 1 < argc)           { opts.source_opts.lora_path = argv[++i]; }
        else if (a == "--lora-scale" && i + 1 < argc)     { opts.source_opts.lora_scale = std::stof(argv[++i]); }
    }
    std::string cmd_out, err;
    if (!quant_advisor_build(opts, cmd_out, err)) {
        std::fprintf(stderr, "build failed: %s\n", err.c_str());
        return 1;
    }
    if (opts.dry_run) {
        std::printf("%s\n", cmd_out.c_str());
    } else {
        std::printf("Built %s successfully\n", opts.output_gguf_path.c_str());
    }
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        print_help();
        return 1;
    }
    const std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help") { print_help(); return 0; }
    if (cmd == "inspect")       { return cmd_inspect(argc, argv); }
    if (cmd == "baseline")      { return cmd_baseline(argc, argv); }
    if (cmd == "calibrate")     { return cmd_calibrate(argc, argv); }
    if (cmd == "blend-imatrix") { return cmd_blend_imatrix(argc, argv); }
    if (cmd == "bench")         { return cmd_bench(argc, argv); }
    if (cmd == "profile")       { return cmd_profile(argc, argv); }
    if (cmd == "solve")         { return cmd_solve(argc, argv); }
    if (cmd == "verify")        { return cmd_verify(argc, argv); }
    if (cmd == "eval-gguf")     { return cmd_eval_gguf(argc, argv); }
    if (cmd == "build")         { return cmd_build(argc, argv); }

    std::fprintf(stderr, "unknown command '%s'\n", cmd.c_str());
    print_help();
    return 1;
}
