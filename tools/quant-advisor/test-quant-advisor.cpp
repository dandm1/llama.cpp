// Unit tests for llama-quant-advisor:
//   1. v1 quant ladder & block-size fallback math
//   2. Portable JSON round-trips (inventory, sensitivity, hardware, recipe)
//   3. Composable per-corpus imatrix algebraic blending + GGUF save/reload
//   4. Offline Joint HiGHS MILP:
//      - Heterogeneous 3090 + 3060 + CPU RAM device-aware quant selection
//      - Soft-gate hinge penalties (slack variables on p95_kld and top1_drop)
//      - Domain corpus re-weighting (literature/poetry vs code) with zero re-probing
//      - Trust-Region step-cap constraint (max_group_changes <= K)
//      - Loop Transformer exec_count = 2 priority
//      - Pareto frontier sweep monotonicity

#include "imatrix_blend.h"
#include "imatrix_collect.h"
#include "quant_probe.h"
#include "quant_solve.h"
#include "schema.h"
#include "verify.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

namespace {

quant_advisor_inventory make_synthetic_inventory(uint32_t n_layers, bool loop_middle) {
    quant_advisor_inventory inv;
    inv.model_name  = "synthetic-test";
    inv.arch        = "qwen2";
    inv.n_layer     = n_layers;
    inv.n_embd      = 4096;
    inv.n_embd_out  = 4096;
    inv.n_head      = 32;
    inv.n_head_kv   = 8;
    inv.head_size   = 128;
    inv.head_size_v = 128;
    inv.n_ctx_train = 32768;
    inv.layer_exec_count.assign(n_layers, 1);
    if (loop_middle && n_layers >= 4) {
        inv.layer_exec_count[1] = 2;
        inv.layer_exec_count[2] = 2;
    }

    for (uint32_t il = 0; il < n_layers; ++il) {
        auto add_t = [&](const std::string & suffix, int64_t ne0, int64_t ne1, fit_advisor_tensor_kind kind) {
            quant_advisor_tensor_desc t;
            t.name         = "blk." + std::to_string(il) + "." + suffix;
            t.ne[0]        = ne0;
            t.ne[1]        = ne1;
            t.layer        = (int32_t) il;
            t.kind         = kind;
            t.role         = quant_advisor_classify_role(t.name, kind);
            t.quantizable  = true;
            t.fixed_type   = GGML_TYPE_F16;
            t.is_matmul_tg = true;
            t.is_matmul_pp = true;
            inv.tensors.push_back(t);
        };
        add_t("attn_q.weight",      4096, 4096,  FIT_ADVISOR_TENSOR_ATTN);
        add_t("attn_output.weight", 4096, 4096,  FIT_ADVISOR_TENSOR_ATTN);
        add_t("ffn_gate.weight",    4096, 12288, FIT_ADVISOR_TENSOR_FFN);
        add_t("ffn_up.weight",      4096, 12288, FIT_ADVISOR_TENSOR_FFN);
        add_t("ffn_down.weight",    12288, 4096, FIT_ADVISOR_TENSOR_FFN);
    }
    inv.build_default_groups(0);
    return inv;
}

quant_advisor_hardware make_heterogeneous_ampere_hw(int64_t gpu0_gib, int64_t gpu1_gib, int64_t cpu_gib) {
    constexpr int64_t GiB = 1024ll * 1024ll * 1024ll;
    quant_advisor_hardware hw;
    hw.hostname = "ampere-test";

    auto add_dev = [&](const std::string & name, int64_t gib, bool is_cpu, double base_bw_gbs, double iq_penalty) {
        quant_advisor_hw_device d;
        d.name            = name;
        d.buft            = name;
        d.fingerprint_key = name + "_fp";
        d.total_memory    = gib * GiB;
        d.free_memory     = gib * GiB;
        d.margin          = is_cpu ? (2 * GiB) : (512ll * 1024ll * 1024ll);
        d.is_cpu          = is_cpu;
        hw.devices.push_back(d);

        fit_advisor_device_measurements dm;
        dm.fingerprint.name = name;
        for (const ggml_type q : quant_advisor_default_ladder()) {
            const bool is_iq = (q == GGML_TYPE_IQ2_S || q == GGML_TYPE_IQ3_XXS || q == GGML_TYPE_IQ3_S || q == GGML_TYPE_IQ4_XS);
            const double eff_bw = base_bw_gbs * 1e9 * (is_iq ? iq_penalty : 1.0);
            fit_advisor_matmul_rate mr;
            mr.supported     = true;
            mr.bytes_per_s   = eff_bw;
            mr.s_per_byte_b1 = 1.0 / eff_bw;
            mr.s_per_byte_b4 = 1.0 / eff_bw;
            mr.s_per_byte_bpp = 0.05 / eff_bw;
            mr.points[1]     = mr.s_per_byte_b1;
            mr.points[4]     = mr.s_per_byte_b4;
            mr.points[512]   = mr.s_per_byte_bpp;
            dm.matmul[ggml_type_name(q)] = mr;
        }
        fit_advisor_attn_rate ar;
        ar.supported_fa      = true;
        ar.kv_bytes_per_s_fa = base_bw_gbs * 0.8e9;
        dm.attn["hd128/f16"]  = ar;
        dm.attn["hd128/q8_0"] = ar;
        hw.measurements.devices[d.fingerprint_key] = dm;
    };

    // RTX 3090 (fast, handles IQ well), RTX 3060 (slower, mild IQ penalty), CPU RAM (slowest, heavy IQ penalty!)
    add_dev("CUDA0", gpu0_gib, false, 900.0, 0.92);
    add_dev("CUDA1", gpu1_gib, false, 350.0, 0.72);
    add_dev("CPU",   cpu_gib,  true,   60.0, 0.45);
    return hw;
}

quant_advisor_sensitivity make_synthetic_sensitivity(const quant_advisor_inventory & inv) {
    quant_advisor_sensitivity sens;
    sens.model_name = inv.model_name;
    sens.corpora    = { "poetry", "code" };

    quant_advisor_anchor a;
    a.name     = "anchor_4.0bpw";
    a.base_bpw = 4.0;
    for (const auto & g : inv.groups) {
        if (g.pinned) { continue; }
        a.base_group_types[g.id] = "q4_K";
        // Make early layers more sensitive on poetry, late layers more sensitive on code
        const double lit_mult  = (g.layer_begin <= 1) ? 4.0 : 0.6;
        const double code_mult = (g.layer_begin >= (int32_t) inv.n_layer - 2) ? 4.0 : 0.6;

        for (const ggml_type q : quant_advisor_default_ladder()) {
            const double bpw = 8.0 * (double) ggml_type_size(q) / (double) ggml_blck_size(q);
            const double raw = std::pow(2.0, 4.5 - bpw) * 0.002;
            quant_advisor_probe_entry pe;
            pe.group_id    = g.id;
            pe.type        = q;
            pe.bytes       = inv.group_bytes(g, q);
            pe.kld_probed  = true;

            quant_advisor_corpus_metrics cm_lit;
            cm_lit.mean_kld  = raw * lit_mult;
            cm_lit.p95_kld   = cm_lit.mean_kld * 3.0;
            cm_lit.top1_drop = cm_lit.mean_kld * 1.5;

            quant_advisor_corpus_metrics cm_code;
            cm_code.mean_kld  = raw * code_mult;
            cm_code.p95_kld   = cm_code.mean_kld * 3.0;
            cm_code.top1_drop = cm_code.mean_kld * 1.5;

            pe.delta.by_corpus["poetry"] = cm_lit;
            pe.delta.by_corpus["code"]   = cm_code;
            pe.delta.overall.mean_kld    = 0.5 * (cm_lit.mean_kld + cm_code.mean_kld);
            pe.delta.overall.p95_kld     = 0.5 * (cm_lit.p95_kld + cm_code.p95_kld);
            pe.delta.overall.top1_drop   = 0.5 * (cm_lit.top1_drop + cm_code.top1_drop);
            a.entries.push_back(pe);
        }
    }
    sens.anchors.push_back(a);
    return sens;
}

void test_ladder_and_fallbacks() {
    const auto ladder = quant_advisor_default_ladder();
    CHECK(ladder.size() == 14);
    CHECK(ladder[0] == GGML_TYPE_IQ1_S);
    CHECK(ladder[1] == GGML_TYPE_IQ1_M);
    CHECK(ladder[2] == GGML_TYPE_IQ2_XS);
    CHECK(ladder[3] == GGML_TYPE_IQ2_S);
    CHECK(quant_advisor_parse_type("q4_k") == GGML_TYPE_Q4_K);
    CHECK(quant_advisor_parse_type("IQ3_S") == GGML_TYPE_IQ3_S);
    CHECK(quant_advisor_parse_type("iq1_s") == GGML_TYPE_IQ1_S);
    CHECK(quant_advisor_parse_type("iq1_m") == GGML_TYPE_IQ1_M);
    CHECK(quant_advisor_parse_type("iq2_xs") == GGML_TYPE_IQ2_XS);

    // Smoke-verify ggml_quantize_init + ggml_quantize_chunk on IQ1_S, IQ1_M, IQ2_XS, IQ2_S
    std::vector<float> src(256);
    std::vector<float> ones(256, 1.0f);
    for (int i = 0; i < 256; ++i) {
        src[i] = std::sin((float) i * 0.13f) * 0.5f;
    }
    for (ggml_type qt : { GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S }) {
        ggml_quantize_init(qt);
        std::vector<uint8_t> dst(ggml_row_size(qt, 256));
        const size_t nb = ggml_quantize_chunk(qt, src.data(), dst.data(), 0, 1, 256, ones.data());
        CHECK(nb == dst.size());
    }

    int64_t ne256[4] = { 4096, 1024, 1, 1 };
    CHECK(quant_advisor_effective_type(ne256, true, GGML_TYPE_F16, GGML_TYPE_Q4_K) == GGML_TYPE_Q4_K);

    int64_t ne96[4] = { 96, 1024, 1, 1 }; // divisible by 32, NOT 256 -> fallback to block-32
    CHECK(quant_advisor_effective_type(ne96, true, GGML_TYPE_F16, GGML_TYPE_Q4_K) == GGML_TYPE_IQ4_NL);
    CHECK(quant_advisor_effective_type(ne96, false, GGML_TYPE_F32, GGML_TYPE_Q2_K) == GGML_TYPE_F32);
    std::printf("[PASS] test_ladder_and_fallbacks\n");
}

void test_imatrix_blending_roundtrip() {
    const std::string dir = "/tmp/test_quant_advisor_imat";
    std::filesystem::create_directories(dir);

    // Create two single-corpus imatrix files with different counts (100 vs 50000) and distinct channel profiles
    auto write_dummy = [&](const std::string & path, float val_e0, float val_e1, int64_t c0, int64_t c1) {
        quant_advisor_blended_imatrix bm;
        common_imatrix_entry e;
        e.counts = { c0, c1 }; // 2 experts
        e.sums.assign(64, 0.0f);
        for (int i = 0; i < 32; ++i) {
            e.sums[i]      = val_e0 * (float) c0;
            e.sums[32 + i] = val_e1 * (float) c1;
        }
        bm.imatrix.entries["blk.0.ffn_down_exps.weight"] = e;
        bm.imatrix.chunk_count = 10;
        bm.imatrix.chunk_size  = 512;
        std::string err;
        CHECK(quant_advisor_save_imatrix_gguf(bm, path, err));
    };

    const std::string p_poetry = dir + "/poetry.gguf";
    const std::string p_code   = dir + "/code.gguf";
    const std::string p_blend  = dir + "/blended.gguf";
    write_dummy(p_poetry, 10.0f, 20.0f, 100, 100);
    write_dummy(p_code,    2.0f,  4.0f, 50000, 50000);

    // Blend with poetry=3.0, code=1.0 -> expected channel mean = 0.75*10 + 0.25*2 = 8.0 (despite code having 500x more counts!)
    const auto sources = quant_advisor_parse_imatrix_spec("poetry=" + p_poetry + ":3.0,code=" + p_code + ":1.0");
    CHECK(sources.size() == 2);
    quant_advisor_blended_imatrix out;
    std::string err;
    CHECK(quant_advisor_blend_imatrix(sources, out, err));
    CHECK(quant_advisor_save_imatrix_gguf(out, p_blend, err));

    // Reload via llama-common's common_imatrix_load to prove full llama-quantize compatibility
    common_imatrix reloaded;
    CHECK(common_imatrix_load(p_blend, reloaded));
    const auto & re = reloaded.entries.at("blk.0.ffn_down_exps.weight");
    const float got_e0 = re.sums[0] / (float) re.counts[0];
    const float got_e1 = re.sums[32] / (float) re.counts[1];
    CHECK(std::abs(got_e0 - 8.0f) < 0.05f);
    CHECK(std::abs(got_e1 - 16.0f) < 0.1f);
    std::filesystem::remove_all(dir);
    std::printf("[PASS] test_imatrix_blending_roundtrip (got_e0=%.2f, got_e1=%.2f)\n", got_e0, got_e1);
}

void test_offline_solver_domain_weights_and_soft_gates() {
    auto inv  = make_synthetic_inventory(4, true);
    auto hw   = make_heterogeneous_ampere_hw(2, 2, 16); // tight GPU VRAM forces mixed precision + CPU offload
    auto sens = make_synthetic_sensitivity(inv);

    // 1. Solve with poetry-heavy weights vs code-heavy weights (ZERO re-probing!)
    quant_advisor_solve_options o_lit;
    o_lit.mode                = QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED;
    o_lit.min_gen_tps         = 40.0;
    o_lit.corpus_weights      = { { "poetry", 5.0 }, { "code", 0.2 } };
    o_lit.p95_kld_threshold   = 0.05;
    o_lit.top1_drop_threshold = 0.03;
    auto r_lit = quant_advisor_solve(inv, sens, hw, o_lit);
    CHECK(r_lit.ok);

    quant_advisor_solve_options o_code = o_lit;
    o_code.corpus_weights = { { "poetry", 0.2 }, { "code", 5.0 } };
    auto r_code = quant_advisor_solve(inv, sens, hw, o_code);
    CHECK(r_code.ok);

    // Poetry-weighted solve should allocate at least as many bits to layer 0 as code-weighted solve
    const size_t lit_L0  = inv.group_bytes(inv.groups[1], quant_advisor_parse_type(r_lit.recipe.group_types[inv.groups[1].id]));
    const size_t code_L0 = inv.group_bytes(inv.groups[1], quant_advisor_parse_type(r_code.recipe.group_types[inv.groups[1].id]));
    CHECK(lit_L0 >= code_L0);

    // 2. Soft-gate feasibility test: even with an impossibly tight p95 threshold (1e-6), soft slack stays feasible!
    quant_advisor_solve_options o_soft = o_lit;
    o_soft.p95_kld_threshold = 1e-6;
    auto r_soft = quant_advisor_solve(inv, sens, hw, o_soft);
    CHECK(r_soft.ok);
    CHECK(r_soft.slack_p95 > 0.0);

    // 3. Trust-region step-cap test: starting from r_lit, cap changes to K=2 when switching to code weights
    quant_advisor_solve_options o_tr = o_code;
    o_tr.prev_group_types  = r_lit.recipe.group_types;
    o_tr.max_group_changes = 2;
    auto r_tr = quant_advisor_solve(inv, sens, hw, o_tr);
    CHECK(r_tr.ok);
    int n_changed = 0;
    for (const auto & [gid, gt] : r_tr.recipe.group_types) {
        if (r_lit.recipe.group_types.count(gid) && r_lit.recipe.group_types[gid] != gt) {
            ++n_changed;
        }
    }
    CHECK(n_changed <= 2);

    // 4. Pareto frontier sweep test
    auto pareto = quant_advisor_solve_pareto(inv, sens, hw, o_lit, 5);
    CHECK(!pareto.empty());
    for (size_t i = 1; i < pareto.size(); ++i) {
        CHECK(pareto[i].recipe.predicted_gen_tps >= pareto[i - 1].recipe.predicted_gen_tps - 1e-3);
    }

    // 5. JSON round-trip test for all 4 portable artifacts
    const std::string dir = "/tmp/test_quant_advisor_json";
    std::filesystem::create_directories(dir);
    std::string err;
    CHECK(inv.save(dir + "/inv.json", err));
    CHECK(sens.save(dir + "/sens.json", err));
    CHECK(hw.save(dir + "/hw.json", err));
    CHECK(r_lit.recipe.save(dir + "/rec.json", err));

    quant_advisor_inventory inv2;
    quant_advisor_sensitivity sens2;
    quant_advisor_hardware hw2;
    quant_advisor_recipe rec2;
    CHECK(inv2.load(dir + "/inv.json", err));
    CHECK(sens2.load(dir + "/sens.json", err));
    CHECK(hw2.load(dir + "/hw.json", err));
    CHECK(rec2.load(dir + "/rec.json", err));
    CHECK(inv2.tensors.size() == inv.tensors.size());
    CHECK(sens2.anchors.size() == sens.anchors.size());
    CHECK(hw2.devices.size() == hw.devices.size());
    CHECK(rec2.hash() == r_lit.recipe.hash());
    std::filesystem::remove_all(dir);

    std::printf("[PASS] test_offline_solver_domain_weights_and_soft_gates (pareto=%zu pts, tr_changed=%d)\n",
        pareto.size(), n_changed);
}

void test_glm_loop_exec_count_and_pinning() {
    // 1. Verify GLM-5.4 loop gates & indexer projections classify as pinned norm
    CHECK(quant_advisor_classify_role("loop_gate_0.weight", FIT_ADVISOR_TENSOR_LAYER_OTHER) == "norm");
    CHECK(quant_advisor_classify_role("loop_gate_1.weight", FIT_ADVISOR_TENSOR_LAYER_OTHER) == "norm");
    CHECK(quant_advisor_classify_role("blk.3.indexer.k_proj.weight", FIT_ADVISOR_TENSOR_ATTN) == "norm");
    CHECK(quant_advisor_classify_role("blk.3.indexer.q_proj.weight", FIT_ADVISOR_TENSOR_ATTN) == "norm");

    // 2. Verify looped core layers (exec_count=2) get prioritized onto fast GPU over exec_count=1 layers
    auto inv = make_synthetic_inventory(4, true); // layers 1 & 2 have exec_count=2, layers 0 & 3 have exec_count=1
    // Uniform sensitivity across all 4 layers so placement is driven purely by exec_count=2 speed/KV priority
    quant_advisor_sensitivity sens;
    sens.model_name = "glm-loop-test";
    quant_advisor_anchor a;
    a.name = "anchor_4bpw";
    a.base_bpw = 4.0;
    for (const auto & g : inv.groups) {
        if (g.pinned) { continue; }
        for (const ggml_type q : quant_advisor_default_ladder()) {
            const double bpw = 8.0 * (double) ggml_type_size(q) / (double) ggml_blck_size(q);
            quant_advisor_probe_entry pe;
            pe.group_id = g.id;
            pe.type     = q;
            pe.bytes    = inv.group_bytes(g, q);
            pe.kld_probed = true;
            pe.delta.overall.mean_kld = std::pow(2.0, 4.5 - bpw) * 1e-3;
            a.entries.push_back(pe);
        }
    }
    sens.anchors.push_back(a);

    // 1 fast GPU whose usable VRAM (~220 MiB after 512M margin + 512M compute pad) fits only ~2 of the 4 layers + 16 GiB CPU
    auto hw = make_heterogeneous_ampere_hw(2, 0, 16);
    hw.devices.erase(hw.devices.begin() + 1); // keep only CUDA0 and CPU
    hw.devices[0].total_memory = 1244ll * 1024ll * 1024ll;
    hw.devices[0].free_memory  = 1244ll * 1024ll * 1024ll;

    quant_advisor_solve_options opts;
    opts.mode    = QUANT_ADVISOR_MODE_MIN_TIME_FOR_KLD;
    opts.max_kld = 0.20;
    opts.ladder  = { GGML_TYPE_Q4_K }; // fix quant type to isolate device placement!
    opts.n_ctx   = 4096;
    auto res = quant_advisor_solve(inv, sens, hw, opts);
    CHECK(res.ok);

    // Count how many groups from looped layers (L01, L02) vs non-looped layers (L00, L03) landed on CUDA0
    int looped_on_gpu = 0, outer_on_gpu = 0;
    for (const auto & [gid, dev] : res.recipe.group_devices) {
        if (dev != "CUDA0") { continue; }
        if (gid.rfind("L01_", 0) == 0 || gid.rfind("L02_", 0) == 0) {
            ++looped_on_gpu;
        } else if (gid.rfind("L00_", 0) == 0 || gid.rfind("L03_", 0) == 0) {
            ++outer_on_gpu;
        }
    }
    CHECK(looped_on_gpu > outer_on_gpu);
    std::printf("[PASS] test_glm_loop_exec_count_and_pinning (looped_on_gpu=%d vs outer_on_gpu=%d)\n",
        looped_on_gpu, outer_on_gpu);
}

void test_ref_logits_binary_roundtrip() {
    quant_advisor_ref_corpus c1;
    c1.label     = "poetry";
    c1.n_ctx     = 512;
    c1.n_chunks  = 2;
    c1.first_tok = 256;
    c1.n_scored  = 4;
    c1.n_vocab   = 8;
    c1.tokens    = { 1, 2, 3, 4, 5, 6 };
    c1.base_logp = { 100, 200, 300, 400, 500, 600, 700, 800 };
    c1.ref_top1  = { 3, 7 };

    quant_advisor_ref_corpus c2;
    c2.label     = "long_ctx";
    c2.n_ctx     = 4096;
    c2.n_chunks  = 1;
    c2.first_tok = 2048;
    c2.n_scored  = 2;
    c2.n_vocab   = 8;
    c2.tokens    = { 9, 10, 11 };
    c2.base_logp = { 42, 43, 44, 45 };
    c2.ref_top1  = { 1 };

    const std::string path = (std::filesystem::temp_directory_path() / "qa_test_ref_logits.bin").string();
    std::string err;
    CHECK(quant_advisor_save_ref_logits({ c1, c2 }, path, err));

    std::vector<quant_advisor_ref_corpus> loaded;
    CHECK(quant_advisor_load_ref_logits(path, loaded, err));
    CHECK(loaded.size() == 2);
    CHECK(loaded[0].label == "poetry");
    CHECK(loaded[0].n_ctx == 512);
    CHECK(loaded[0].tokens == c1.tokens);
    CHECK(loaded[0].base_logp == c1.base_logp);
    CHECK(loaded[0].ref_top1 == c1.ref_top1);
    CHECK(loaded[1].label == "long_ctx");
    CHECK(loaded[1].n_ctx == 4096);
    CHECK(loaded[1].ref_top1 == c2.ref_top1);

    std::filesystem::remove(path);
    std::printf("[PASS] test_ref_logits_binary_roundtrip\n");
}

void test_coexistence_constraints_gpu_subset_and_reserves() {
    auto inv  = make_synthetic_inventory(4, true);
    auto hw   = make_heterogeneous_ampere_hw(4, 4, 16); // CUDA0 + CUDA1 + CPU
    auto sens = make_synthetic_sensitivity(inv);

    // Restrict solver to GPU 1 only ("CUDA1") + reserve 10 GiB of CPU RAM + 0.5 GiB per GPU
    quant_advisor_solve_options opts;
    opts.mode             = QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED;
    opts.allowed_gpus     = { "CUDA1" };
    opts.reserve_ram_gib  = 10.0;
    opts.reserve_vram_gib = 0.5;
    auto res = quant_advisor_solve(inv, sens, hw, opts);
    CHECK(res.ok);

    // Every group and layer home must land ONLY on CUDA1 or CPU (never CUDA0!)
    for (const auto & [gid, dev] : res.recipe.group_devices) {
        CHECK(dev != "CUDA0");
    }
    for (const auto & [il, dev] : res.recipe.layer_homes) {
        CHECK(dev != "CUDA0");
    }
    CHECK(res.recipe.server_ini.find("device = CUDA1") != std::string::npos);

    // Verify numeric index matching ("0") keeps only CUDA0 + CPU
    opts.allowed_gpus = { "0" };
    auto res0 = quant_advisor_solve(inv, sens, hw, opts);
    CHECK(res0.ok);
    for (const auto & [gid, dev] : res0.recipe.group_devices) {
        CHECK(dev != "CUDA1");
    }

    // Verify excessive RAM reserve shrinks CPU budget properly (with GPUs disabled, huge RAM reserve makes solve infeasible!)
    opts.allowed_gpus    = { "none" };
    opts.reserve_ram_gib = 15.9; // leaves ~0.1 GiB < model size
    auto res_infeas = quant_advisor_solve(inv, sens, hw, opts);
    CHECK(!res_infeas.ok);

    std::printf("[PASS] test_coexistence_constraints_gpu_subset_and_reserves\n");
}

void test_window_and_verify_section_partitioning() {
    auto inv = make_synthetic_inventory(4, true); // L00 (exec=1), L01-L02 (exec=2), L03 (exec=1)
    std::map<std::string, std::string> base_types;
    std::map<std::string, std::string> cand_types;
    size_t one_layer_delta = 0;
    for (const auto & g : inv.groups) {
        if (g.pinned) { continue; }
        base_types[g.id] = "q2_K";
        cand_types[g.id] = "q8_0";
        if (g.layer_begin == 0) {
            one_layer_delta += inv.group_bytes(g, GGML_TYPE_Q8_0) - inv.group_bytes(g, GGML_TYPE_Q2_K);
        }
    }

    // 1. Sliding window partitioning: generous budget -> splits cleanly by exec_count regime (L00 | L01+L02 | L03)
    const auto w_regime = quant_advisor_partition_windows(inv, base_types, GGML_TYPE_Q8_0, one_layer_delta * 10);
    CHECK(w_regime.size() == 3);

    // Tight budget (1 layer delta) -> keeps each layer's paired groups together (4 windows)
    const auto w_tight = quant_advisor_partition_windows(inv, base_types, GGML_TYPE_Q8_0, one_layer_delta + 1024);
    CHECK(w_tight.size() == 4);

    // 2. Verify auto-fallback partitioning:
    // Generous budget -> single global section (no fallback!)
    const auto v_global = quant_advisor_partition_verify_sections(inv, base_types, cand_types, one_layer_delta * 10);
    CHECK(v_global.size() == 1);

    // Tight budget (1.5x layer delta) -> automatically splits into multiple sections!
    const auto v_split = quant_advisor_partition_verify_sections(inv, base_types, cand_types, (size_t) (one_layer_delta * 1.5));
    CHECK(v_split.size() >= 3);

    // 3. Sensitivity window_record JSON round-trip
    auto sens = make_synthetic_sensitivity(inv);
    quant_advisor_window_record wr;
    wr.window_id         = "W1_L00";
    wr.bg_type           = "bf16";
    wr.group_ids         = { "L00_ffn_gu", "L00_ffn_down" };
    wr.actual_gain_kld   = 0.042;
    wr.sum_single_kld    = 0.035;
    wr.interaction_ratio = 1.2;
    sens.anchors[0].upsert_window(wr);

    const std::string spath = (std::filesystem::temp_directory_path() / "qa_test_win_sens.json").string();
    std::string err;
    CHECK(sens.save(spath, err));
    quant_advisor_sensitivity sens2;
    CHECK(sens2.load(spath, err));
    CHECK(sens2.anchors[0].windows.size() == 1);
    CHECK(sens2.anchors[0].windows[0].bg_type == "bf16");
    CHECK(std::abs(sens2.anchors[0].windows[0].interaction_ratio - 1.2) < 1e-6);
    std::filesystem::remove(spath);

    std::printf("[PASS] test_window_and_verify_section_partitioning (w_reg=%zu, v_glob=%zu, v_split=%zu)\n",
        w_regime.size(), v_global.size(), v_split.size());
}

void test_inprocess_imatrix_collector_roundtrip() {
    // Build a tiny synthetic F32 ggml MUL_MAT node and verify quant_advisor_imatrix_collector
    // accumulates exact sum(x^2) and writes a valid GGUF loadable by common_imatrix_load!
    struct ggml_init_params gp = { 4 * 1024 * 1024, nullptr, false };
    struct ggml_context * ctx = ggml_init(gp);
    CHECK(ctx != nullptr);

    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    ggml_set_name(w, "blk.0.attn_q.weight");
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 16); // 16 tokens >= 16 threshold
    float * xd = (float *) x->data;
    for (int row = 0; row < 16; ++row) {
        for (int col = 0; col < 8; ++col) {
            xd[row * 8 + col] = (float) (col + 1); // sum(x^2) per col = 16 * (col+1)^2
        }
    }
    struct ggml_tensor * mm = ggml_mul_mat(ctx, w, x);

    // Attach CPU host buffer descriptor for src1 so ggml_backend_buffer_is_host() sees host memory
    ggml_backend_buffer_t hbuf = ggml_backend_cpu_buffer_from_ptr(x->data, ggml_nbytes(x));
    x->buffer = hbuf;

    quant_advisor_imatrix_collector col;
    col.chunk_size = 16;
    CHECK(col.on_eval(mm, /*ask=*/true));
    CHECK(col.on_eval(mm, /*ask=*/false));

    const std::string ipath = (std::filesystem::temp_directory_path() / "qa_test_inproc_imat.gguf").string();
    std::string err;
    CHECK(col.save_gguf(ipath, "unit_test", 1, err));

    common_imatrix loaded;
    CHECK(common_imatrix_load(ipath, loaded));
    CHECK(loaded.entries.count("blk.0.attn_q.weight") == 1);
    const auto & e = loaded.entries.at("blk.0.attn_q.weight");
    CHECK(e.counts.size() == 1 && e.counts[0] == 16);
    CHECK(e.sums.size() == 8);
    // col 0: 16 * 1^2 = 16.0; col 3: 16 * 4^2 = 256.0
    CHECK(std::abs(e.sums[0] - 16.0f) < 1e-4f);
    CHECK(std::abs(e.sums[3] - 256.0f) < 1e-3f);

    ggml_backend_buffer_free(hbuf);
    ggml_free(ctx);
    std::filesystem::remove(ipath);
    std::printf("[PASS] test_inprocess_imatrix_collector_roundtrip\n");
}

void test_moe_cross_geometry_interpolation() {
    // Target model: intermediate MoE shape e128x6 (4096x1536) NOT directly present in hardware cache
    quant_advisor_inventory inv;
    inv.model_name    = "mid-moe-test";
    inv.arch          = "qwen3moe";
    inv.n_layer       = 2;
    inv.n_embd        = 4096;
    inv.n_ff_exp      = 1536;
    inv.n_expert      = 128;
    inv.n_expert_used = 6;
    inv.n_head        = 32;
    inv.n_head_kv     = 8;
    inv.head_size     = 128;
    inv.head_size_v   = 128;

    for (int il = 0; il < 2; ++il) {
        quant_advisor_tensor_desc td;
        td.name        = "blk." + std::to_string(il) + ".ffn_down_exps.weight";
        td.layer       = il;
        td.kind        = FIT_ADVISOR_TENSOR_FFN_EXPS;
        td.ne[0]       = 1536;
        td.ne[1]       = 4096;
        td.ne[2]       = 128;
        td.ne[3]       = 1;
        td.quantizable = true;
        const size_t ti = inv.tensors.size();
        inv.tensors.push_back(td);

        quant_advisor_group_desc g;
        g.id          = "L0" + std::to_string(il) + "_ffn_exps_down";
        g.layer_begin = il;
        g.layer_end   = il + 1;
        g.kind        = FIT_ADVISOR_TENSOR_FFN_EXPS;
        g.tensor_indices.push_back(ti);
        inv.groups.push_back(g);
    }

    quant_advisor_sensitivity sens;
    sens.corpora = { "general" };
    quant_advisor_anchor anc;
    anc.name = "a0";
    for (const auto & g : inv.groups) {
        quant_advisor_probe_entry pe;
        pe.group_id   = g.id;
        pe.type       = GGML_TYPE_Q4_K;
        pe.kld_probed = true;
        anc.entries.push_back(pe);
    }
    sens.anchors.push_back(anc);

    auto make_hw = [&](double active_bw_small, double active_bw_large) {
        quant_advisor_hardware hw;
        hw.hostname = "interp-host";
        quant_advisor_hw_device gpu;
        gpu.name = "CUDA0"; gpu.buft = "CUDA0"; gpu.fingerprint_key = "gpu0";
        gpu.total_memory = 24ll * 1024 * 1024 * 1024;
        gpu.free_memory  = 22ll * 1024 * 1024 * 1024;
        gpu.margin       = 1ll  * 1024 * 1024 * 1024;
        hw.devices.push_back(gpu);

        fit_advisor_device_measurements dm;
        // Put intentionally huge dense matmul (10 TB/s) so we prove solver uses MoE interpolation, NOT matmul fallback!
        fit_advisor_matmul_rate mm;
        mm.supported = true; mm.bytes_per_s = 10000e9; mm.s_per_byte_b1 = 1.0 / 10000e9;
        dm.matmul["q4_K"] = mm;

        // Canonical compact MoE (e64x8, 2048x1024): active frac at b=1 is 8/64 = 0.125
        fit_advisor_moe_rate mr_small;
        mr_small.supported = true; mr_small.n_expert = 64; mr_small.n_expert_used = 8;
        mr_small.k = 2048; mr_small.m = 1024;
        mr_small.points[1]   = (8.0 / 64.0) / active_bw_small;
        mr_small.points[512] = 1.0 / active_bw_small;
        dm.moe[fit_advisor_moe_key(GGML_TYPE_Q4_K, 64, 8, 2048, 1024)] = mr_small;

        // Canonical frontier MoE (e256x8, 6144x2048): active frac at b=1 is 8/256 = 0.03125
        fit_advisor_moe_rate mr_large;
        mr_large.supported = true; mr_large.n_expert = 256; mr_large.n_expert_used = 8;
        mr_large.k = 6144; mr_large.m = 2048;
        mr_large.points[1]   = (8.0 / 256.0) / active_bw_large;
        mr_large.points[512] = 1.0 / active_bw_large;
        dm.moe[fit_advisor_moe_key(GGML_TYPE_Q4_K, 256, 8, 6144, 2048)] = mr_large;

        hw.measurements.devices["gpu0"] = dm;
        return hw;
    };

    quant_advisor_solve_options opts;
    opts.ladder  = { GGML_TYPE_Q4_K };
    opts.n_ctx   = 4096;
    opts.allow_mtp = false;

    const auto r_low  = quant_advisor_solve(inv, sens, make_hw(200e9, 200e9), opts);
    const auto r_mid  = quant_advisor_solve(inv, sens, make_hw(200e9, 600e9), opts);
    const auto r_high = quant_advisor_solve(inv, sens, make_hw(600e9, 600e9), opts);
    CHECK(r_low.ok && r_mid.ok && r_high.ok);
    CHECK(r_mid.recipe.predicted_gen_tps > r_low.recipe.predicted_gen_tps * 1.15);
    CHECK(r_mid.recipe.predicted_gen_tps < r_high.recipe.predicted_gen_tps * 0.90);
    std::printf("[PASS] test_moe_cross_geometry_interpolation (low=%.1f < mid=%.1f < high=%.1f tok/s)\n",
        r_low.recipe.predicted_gen_tps, r_mid.recipe.predicted_gen_tps, r_high.recipe.predicted_gen_tps);
}

void test_mtp_multi_depth_solver() {
    // 1. Verify exact multi-depth expected tokens/step and domain-weighted linear cum_by_depth averaging
    quant_advisor_mtp_entry me;
    me.anchor_name = "a_q8";
    me.mtp_type    = GGML_TYPE_Q4_K;
    me.mtp_accept  = 0.75;
    me.mtp_decay   = 0.80;

    // Code domain: strong multi-depth acceptance (d1..d5 stay high)
    quant_advisor_mtp_corpus_stats s_code;
    s_code.accept_by_depth = { 0.92, 0.88, 0.85, 0.80, 0.75 };
    s_code.cum_by_depth    = { 0.92, 0.92 * 0.88, 0.92 * 0.88 * 0.85, 0.92 * 0.88 * 0.85 * 0.80, 0.92 * 0.88 * 0.85 * 0.80 * 0.75 };
    s_code.n_positions     = 64;
    me.by_corpus["code"]   = s_code;

    // Poetry domain: steep drop after d1 (only d1 adds much value)
    quant_advisor_mtp_corpus_stats s_poetry;
    s_poetry.accept_by_depth = { 0.50, 0.15, 0.05, 0.02, 0.01 };
    s_poetry.cum_by_depth    = { 0.50, 0.075, 0.00375, 0.000075, 0.00000075 };
    s_poetry.n_positions     = 64;
    me.by_corpus["poetry"]   = s_poetry;
    me.overall               = s_code;

    // Exact expected tokens/step at d=2 for code = 1 + 0.92 + 0.92*0.88 = 2.7296
    CHECK(std::abs(s_code.tokens_per_step(2) - (1.0 + 0.92 + 0.92 * 0.88)) < 1e-9);
    // Exact linear weighting (50/50 code & poetry)
    const auto w50 = me.weighted({ { "code", 1.0 }, { "poetry", 1.0 } });
    CHECK(w50.cum_by_depth.size() == 5);
    CHECK(std::abs(w50.cum_by_depth[0] - 0.5 * (0.92 + 0.50)) < 1e-9);
    CHECK(std::abs(w50.tokens_per_step(3) - 0.5 * (s_code.tokens_per_step(3) + s_poetry.tokens_per_step(3))) < 1e-9);

    // 2. Build realistic 32-layer hybrid dense-attn + MoE model with 1 MTP layer (layer 32)
    quant_advisor_inventory inv;
    inv.model_name    = "mtp-depth-test";
    inv.arch          = "glm_dsa";
    inv.n_layer       = 32;
    inv.n_layer_nextn = 1;
    inv.n_expert      = 64;
    inv.n_expert_used = 8;
    inv.n_embd        = 4096;
    inv.n_ff_exp      = 2048;
    inv.n_head        = 32;
    inv.n_head_kv     = 4;
    inv.head_size     = 128;
    inv.head_size_v   = 128;
    inv.layer_exec_count.assign(33, 1);

    for (int il = 0; il < 33; ++il) {
        quant_advisor_tensor_desc ta;
        ta.name        = "blk." + std::to_string(il) + ".attn_q.weight";
        ta.layer       = il;
        ta.kind        = FIT_ADVISOR_TENSOR_ATTN;
        ta.role        = "attn_qkv";
        ta.ne[0]       = 4096;
        ta.ne[1]       = 4096;
        ta.ne[2]       = 1;
        ta.ne[3]       = 1;
        ta.quantizable = true;
        ta.fixed_type  = GGML_TYPE_Q8_0;
        inv.tensors.push_back(ta);

        quant_advisor_tensor_desc td;
        td.name        = "blk." + std::to_string(il) + ".ffn_gate_exps.weight";
        td.layer       = il;
        td.kind        = FIT_ADVISOR_TENSOR_FFN_EXPS;
        td.role        = "ffn_exps_gu";
        td.ne[0]       = 4096;
        td.ne[1]       = 2048;
        td.ne[2]       = 64;
        td.ne[3]       = 1;
        td.quantizable = true;
        td.fixed_type  = GGML_TYPE_Q8_0;
        inv.tensors.push_back(td);
    }
    inv.build_default_groups(8);
    CHECK(inv.trunk_elements() < inv.total_elements());
    CHECK(inv.trunk_elements() * 33 == inv.total_elements() * 32);

    quant_advisor_sensitivity sens;
    sens.model_name = inv.model_name;
    quant_advisor_anchor anch;
    anch.name     = "a_q8";
    anch.base_bpw = 8.5;
    for (const auto & g : inv.groups) {
        if (g.layer_begin >= (int32_t) inv.n_layer) { continue; }
        for (ggml_type q : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }) {
            quant_advisor_probe_entry pe;
            pe.group_id   = g.id;
            pe.type       = q;
            pe.bytes      = inv.group_bytes(g, q);
            pe.kld_probed = true;
            pe.delta.overall.mean_kld = (q == GGML_TYPE_Q8_0) ? 0.0 : 0.01;
            anch.entries.push_back(pe);
        }
    }
    sens.anchors.push_back(anch);

    // Add both Q4_K (fast/small) and Q8_0 (same acceptance, larger) MTP entries
    sens.mtp_entries.push_back(me);
    quant_advisor_mtp_entry me_q8 = me;
    me_q8.mtp_type = GGML_TYPE_Q8_0;
    sens.mtp_entries.push_back(me_q8);

    // Round-trip sensitivity.json with multi-depth mtp_entries
    const std::string spath = "/tmp/test_qa_mtp_sens.json";
    std::string err;
    CHECK(sens.save(spath, err));
    quant_advisor_sensitivity sens2;
    CHECK(sens2.load(spath, err));
    CHECK(sens2.mtp_entries.size() == 2);
    CHECK(sens2.mtp_entries[0].by_corpus.at("code").accept_by_depth.size() == 5);
    CHECK(std::abs(sens2.mtp_entries[0].by_corpus.at("poetry").cum_by_depth[1] - 0.075) < 1e-9);

    // Hardware with plenty of VRAM so speed drives MTP depth selection
    quant_advisor_hardware hw;
    hw.hostname = "mtp-gpu";
    quant_advisor_hw_device gpu;
    gpu.name = "CUDA0"; gpu.buft = "CUDA0"; gpu.fingerprint_key = "gpu0";
    gpu.total_memory = 140ll * 1024 * 1024 * 1024;
    gpu.free_memory  = 136ll * 1024 * 1024 * 1024;
    gpu.margin       = 1ll   * 1024 * 1024 * 1024;
    hw.devices.push_back(gpu);

    fit_advisor_device_measurements dm;
    for (ggml_type q : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }) {
        fit_advisor_matmul_rate mm;
        mm.supported = true; mm.bytes_per_s = 1000e9; mm.s_per_byte_b1 = 1.0 / 1000e9;
        dm.matmul[ggml_type_name(q)] = mm;
    }
    hw.measurements.devices["gpu0"] = dm;

    // Code-weighted solve (speed mode): should pick MTP ON with deeper draft-max than poetry-weighted solve!
    quant_advisor_solve_options opts_code;
    opts_code.ladder         = { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 };
    opts_code.mode           = QUANT_ADVISOR_MODE_MIN_TIME_FOR_KLD;
    opts_code.max_kld        = 1.0;
    opts_code.n_ctx          = 32768;
    opts_code.allow_mtp      = true;
    opts_code.max_mtp_depth  = 5;
    opts_code.corpus_weights = { { "code", 1.0 } };

    const auto r_code = quant_advisor_solve(inv, sens2, hw, opts_code);
    CHECK(r_code.ok);
    CHECK(r_code.recipe.use_mtp);
    CHECK(r_code.recipe.mtp_draft_n >= 2);
    CHECK(r_code.recipe.mtp_type == "q4_K"); // cheaper/faster Q4_K beats Q8_0 at equal acceptance

    // Poetry-weighted solve: steep dropoff after d1 should pick shorter depth (<= 1 or off) than code!
    quant_advisor_solve_options opts_poetry = opts_code;
    opts_poetry.corpus_weights = { { "poetry", 1.0 } };
    const auto r_poetry = quant_advisor_solve(inv, sens2, hw, opts_poetry);
    CHECK(r_poetry.ok);
    CHECK(!r_poetry.recipe.use_mtp || r_poetry.recipe.mtp_draft_n < r_code.recipe.mtp_draft_n);

    // Verify trunk_elements() bpw when use_mtp == false
    quant_advisor_solve_options opts_nomtp = opts_code;
    opts_nomtp.allow_mtp = false;
    opts_nomtp.ladder    = { GGML_TYPE_Q8_0 };
    const auto r_nomtp = quant_advisor_solve(inv, sens2, hw, opts_nomtp);
    CHECK(r_nomtp.ok && !r_nomtp.recipe.use_mtp);
    CHECK(std::abs(r_nomtp.recipe.predicted_bpw - 8.5) < 0.05);

    std::printf("[PASS] test_mtp_multi_depth_solver (code: mtp=%s d=%u/%s %.1f t/s | poetry: mtp=%s d=%u %.1f t/s | no-mtp bpw=%.2f)\n",
        r_code.recipe.use_mtp ? "on" : "off", r_code.recipe.mtp_draft_n, r_code.recipe.mtp_type.c_str(), r_code.recipe.predicted_gen_tps,
        r_poetry.recipe.use_mtp ? "on" : "off", r_poetry.recipe.mtp_draft_n, r_poetry.recipe.predicted_gen_tps,
        r_nomtp.recipe.predicted_bpw);
}

void test_dynamic_mem_profile_sizing() {
    quant_advisor_inventory inv;
    inv.model_name    = "dyn-mem-test";
    inv.arch          = "qwen4exp";
    inv.n_layer       = 4;
    inv.n_layer_nextn = 1;
    inv.n_embd        = 4096;
    inv.n_head        = 32;
    inv.n_head_kv     = 2;
    inv.head_size     = 256;
    inv.head_size_v   = 256;
    inv.layer_exec_count.assign(5, 1);

    for (int il = 0; il < 5; ++il) {
        quant_advisor_tensor_desc td;
        td.name        = "blk." + std::to_string(il) + ".ffn_gate.weight";
        td.layer       = il;
        td.kind        = FIT_ADVISOR_TENSOR_FFN;
        td.role        = "ffn_gu";
        td.ne[0]       = 4096;
        td.ne[1]       = 16384;
        td.ne[2]       = 1;
        td.ne[3]       = 1;
        td.quantizable = true;
        td.fixed_type  = GGML_TYPE_Q8_0;
        inv.tensors.push_back(td);
    }
    inv.build_default_groups(0);

    // Add dynamically measured mem_profile with extra architectural DSA indexer + 256K compute buffer
    quant_advisor_mem_profile_entry mp;
    mp.type_k                  = GGML_TYPE_Q8_0;
    mp.type_v                  = GGML_TYPE_Q8_0;
    mp.ubatch_ref              = 512;
    mp.ctx_fixed_bytes         = 512.0 * 1024 * 1024;    // 512 MiB SSM state
    mp.ctx_bytes_per_tok       = 16.0 * 1024;            // 16 KiB/tok -> 4.0 GiB at 256K
    mp.compute_fixed_bytes     = 1024.0 * 1024 * 1024;   // 1.0 GiB base compute
    mp.compute_bytes_per_tok   = 4.0 * 1024;             // +1.0 GiB compute growth at 256K -> 2.0 GiB compute!
    mp.mtp_ctx_fixed_bytes     = 0.0;
    mp.mtp_ctx_bytes_per_tok   = 2.0 * 1024;             // +0.5 GiB MTP KV at 256K
    mp.mtp_compute_extra_bytes = 512.0 * 1024 * 1024;    // +0.5 GiB h_nextn compute growth
    inv.mem_profiles.push_back(mp);

    // Verify JSON round-trip of mem_profiles
    const std::string ipath = "/tmp/test_qa_dyn_inv.json";
    std::string err;
    CHECK(inv.save(ipath, err));
    quant_advisor_inventory inv2;
    CHECK(inv2.load(ipath, err));
    const auto * mp2 = inv2.find_mem_profile(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
    CHECK(mp2 != nullptr);
    CHECK(std::abs(mp2->ctx_bytes_per_tok - 16.0 * 1024) < 1e-3);
    CHECK(std::abs(mp2->mtp_compute_extra_bytes - 512.0 * 1024 * 1024) < 1.0);

    quant_advisor_sensitivity sens;
    sens.model_name = inv.model_name;
    quant_advisor_anchor anch;
    anch.name     = "a_q8";
    anch.base_bpw = 8.5;
    for (const auto & g : inv2.groups) {
        if (g.layer_begin >= (int32_t) inv2.n_layer) { continue; }
        for (ggml_type q : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }) {
            quant_advisor_probe_entry pe;
            pe.group_id   = g.id;
            pe.type       = q;
            pe.bytes      = inv2.group_bytes(g, q);
            pe.kld_probed = true;
            pe.delta.overall.mean_kld = (q == GGML_TYPE_Q8_0) ? 0.0 : 0.02;
            anch.entries.push_back(pe);
        }
    }
    sens.anchors.push_back(anch);

    // Tight single GPU (7.0 GiB free):
    // Trunk at Q8_0 is ~0.27 GiB; let's verify dynamic profile budgets ~4.5 GiB ctx + 2.25 GiB compute = ~6.75 GiB -> leaves ~0.25 GiB,
    // forcing Q4_K (~0.14 GiB) whereas without mem_profiles Q8_0 (~0.27 GiB) would wrongly think it fits!
    quant_advisor_hardware hw;
    hw.hostname = "tight-gpu";
    quant_advisor_hw_device gpu;
    gpu.name = "CUDA0"; gpu.buft = "CUDA0"; gpu.fingerprint_key = "gpu0";
    gpu.total_memory = (int64_t) (7.1 * 1024 * 1024 * 1024);
    gpu.free_memory  = (int64_t) (7.0 * 1024 * 1024 * 1024);
    gpu.margin       = 0;
    hw.devices.push_back(gpu);
    fit_advisor_device_measurements dm;
    for (ggml_type q : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }) {
        fit_advisor_matmul_rate mm;
        mm.supported = true; mm.bytes_per_s = 900e9; mm.s_per_byte_b1 = 1.0 / 900e9;
        dm.matmul[ggml_type_name(q)] = mm;
    }
    hw.measurements.devices["gpu0"] = dm;

    quant_advisor_solve_options opts;
    opts.ladder    = { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 };
    opts.kv_opts   = { { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 } };
    opts.n_ctx     = 262144;
    opts.allow_mtp = false;
    opts.gpu_only  = true;

    const auto r_dyn = quant_advisor_solve(inv2, sens, hw, opts);
    CHECK(r_dyn.ok);
    // Without dynamic mem_profiles, all 4 layers fit in Q8_0 (~0.27 GiB); with mem_profiles, extra 256K ctx+compute forces lower precision
    inv2.mem_profiles.clear();
    const auto r_old = quant_advisor_solve(inv2, sens, hw, opts);
    CHECK(r_old.ok);
    CHECK(r_dyn.recipe.predicted_bytes < r_old.recipe.predicted_bytes);
    CHECK(r_dyn.recipe.server_ini.find("fit = off") != std::string::npos);
    CHECK(r_dyn.recipe.server_ini.find("group placements") == std::string::npos);
    std::printf("[PASS] test_dynamic_mem_profile_sizing (dyn=%.1f MiB < old_analytical=%.1f MiB @ 256K)\n",
        (double) r_dyn.recipe.predicted_bytes / (1024.0 * 1024.0),
        (double) r_old.recipe.predicted_bytes / (1024.0 * 1024.0));
}

void test_unified_per_layer_gpu_cpu_split_and_co_location() {
    // 8-layer MoE band (all 8 layers share 1 sensitivity band) on 1 fast GPU (fits ~3 layers) + slow CPU RAM.
    // Unified solver must:
    //  1) Keep gate+up+down of every layer co-located on the exact same device,
    //  2) Disaggregate the single 8-layer sensitivity band per layer so GPU layers get higher bpw than CPU layers under speed pressure,
    //  3) Emit load-mode = mmap automatically when CPU weights exceed 75% of host RAM.
    quant_advisor_inventory inv;
    inv.model_name    = "unified-band-split-test";
    inv.arch          = "glm-loop";
    inv.n_layer       = 8;
    inv.n_layer_nextn = 0;
    inv.n_expert      = 64;
    inv.n_expert_used = 8;
    inv.n_embd        = 2048;
    inv.n_ff_exp      = 1024;
    inv.n_head        = 16;
    inv.n_head_kv     = 4;
    inv.head_size     = 128;
    inv.head_size_v   = 128;
    inv.layer_exec_count.assign(8, 2); // all looped x2

    for (int il = 0; il < 8; ++il) {
        auto add_t = [&](const std::string & suf, fit_advisor_tensor_kind kind, const std::string & role, int64_t n0, int64_t n1, int64_t n2) {
            quant_advisor_tensor_desc td;
            td.name = "blk." + std::to_string(il) + "." + suf;
            td.layer = il; td.kind = kind; td.role = role;
            td.ne[0] = n0; td.ne[1] = n1; td.ne[2] = n2; td.ne[3] = 1;
            td.quantizable = true; td.fixed_type = GGML_TYPE_Q8_0;
            inv.tensors.push_back(td);
        };
        add_t("attn_q.weight",       FIT_ADVISOR_TENSOR_ATTN,     "attn_qkv",      2048, 2048, 1);
        add_t("ffn_gate_exps.weight", FIT_ADVISOR_TENSOR_FFN_EXPS, "ffn_exps_gu",   2048, 1024, 64);
        add_t("ffn_up_exps.weight",   FIT_ADVISOR_TENSOR_FFN_EXPS, "ffn_exps_gu",   2048, 1024, 64);
        add_t("ffn_down_exps.weight", FIT_ADVISOR_TENSOR_FFN_EXPS, "ffn_exps_down", 1024, 2048, 64);
    }
    inv.build_default_groups(8); // puts all 8 layers into ONE band for ffn_exps_gu & ONE band for ffn_exps_down!

    quant_advisor_sensitivity sens;
    sens.model_name = inv.model_name;
    quant_advisor_anchor anch;
    anch.name = "a_q4"; anch.base_bpw = 4.5;
    for (const auto & g : inv.groups) {
        for (ggml_type q : { GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }) {
            quant_advisor_probe_entry pe;
            pe.group_id = g.id; pe.type = q; pe.bytes = inv.group_bytes(g, q); pe.kld_probed = true;
            pe.delta.overall.mean_kld = (q == GGML_TYPE_Q8_0) ? 0.0 : (q == GGML_TYPE_Q4_K ? 0.02 : 0.08);
            anch.entries.push_back(pe);
        }
    }
    sens.anchors.push_back(anch);

    // 1 fast GPU (fits ~2-3 layers of Q8_0 exps: each layer at Q8_0 is ~408 MiB, Q2_K is ~132 MiB) + slow CPU (2.0 GiB total -> tight RAM triggers mmap!)
    quant_advisor_hardware hw;
    hw.hostname = "unified-test-host";
    quant_advisor_hw_device gpu;
    gpu.name = "CUDA0"; gpu.buft = "CUDA0"; gpu.fingerprint_key = "gpu0";
    gpu.total_memory = 1800ll * 1024 * 1024;
    gpu.free_memory  = 1750ll * 1024 * 1024;
    gpu.margin       = 128ll  * 1024 * 1024;
    quant_advisor_hw_device cpu;
    cpu.name = "CPU"; cpu.buft = "CPU"; cpu.is_cpu = true; cpu.fingerprint_key = "cpu0";
    cpu.total_memory = 3500ll * 1024 * 1024;
    cpu.free_memory  = 3400ll * 1024 * 1024;
    hw.devices = { gpu, cpu };

    fit_advisor_device_measurements dmg, dmc;
    for (ggml_type q : { GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }) {
        fit_advisor_matmul_rate mg, mc;
        mg.supported = true; mg.bytes_per_s = 900e9; mg.s_per_byte_b1 = 1.0 / 900e9;
        mc.supported = true; mc.bytes_per_s = 40e9;  mc.s_per_byte_b1 = 1.0 / 40e9;
        dmg.matmul[ggml_type_name(q)] = mg;
        dmc.matmul[ggml_type_name(q)] = mc;
    }
    hw.measurements.devices["gpu0"] = dmg;
    hw.measurements.devices["cpu0"] = dmc;

    // 1. Fixed 1-type ladder parity check (fit-advisor mode: |Q| == 1)
    quant_advisor_solve_options o_fit;
    o_fit.ladder  = { GGML_TYPE_Q4_K };
    o_fit.kv_opts = { { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 } };
    o_fit.mode    = QUANT_ADVISOR_MODE_MIN_TIME_FOR_KLD;
    o_fit.max_kld = 10.0;
    o_fit.n_ctx   = 4096;
    const auto r_fit = quant_advisor_solve(inv, sens, hw, o_fit);
    CHECK(r_fit.ok);
    CHECK(r_fit.recipe.server_ini.find("fit = off") != std::string::npos);
    CHECK(r_fit.recipe.server_ini.find("override-tensor") != std::string::npos);

    // 2. Variable ladder under a speed floor that requires CPU layers to shrink while GPU layers stay Q8_0!
    quant_advisor_solve_options o_mix = o_fit;
    o_mix.ladder      = { GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 };
    o_mix.mode        = QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED;
    o_mix.min_gen_tps = r_fit.recipe.predicted_gen_tps * 1.15; // faster than uniform Q4_K -> forces CPU layers to Q2_K while GPU stays high!
    const auto r_mix = quant_advisor_solve(inv, sens, hw, o_mix);
    CHECK(r_mix.ok);
    CHECK(r_mix.recipe.predicted_gen_tps >= o_mix.min_gen_tps - 0.1);

    // Verify per-layer mixed precision happened inside the single 8-layer band (not all layers identical!)
    std::set<std::string> distinct_gate_types;
    for (int il = 0; il < 8; ++il) {
        const std::string gname = "blk." + std::to_string(il) + ".ffn_gate_exps.weight";
        const std::string uname = "blk." + std::to_string(il) + ".ffn_up_exps.weight";
        CHECK(r_mix.recipe.tensor_types.count(gname) > 0);
        CHECK(r_mix.recipe.tensor_types.at(gname) == r_mix.recipe.tensor_types.at(uname));
        distinct_gate_types.insert(r_mix.recipe.tensor_types.at(gname));
    }
    CHECK(distinct_gate_types.size() >= 2);
    // Verify atomic gate+up+down co-location in server_ini: same layer regex must appear for gate, up, and down!
    CHECK(r_mix.recipe.server_ini.find("ffn_gate_exps") != std::string::npos);
    CHECK(r_mix.recipe.server_ini.find("ffn_up_exps") != std::string::npos);
    CHECK(r_mix.recipe.server_ini.find("ffn_down_exps") != std::string::npos);

    std::printf("[PASS] test_unified_per_layer_gpu_cpu_split_and_co_location (distinct_types=%zu, fit_tps=%.1f -> mix_tps=%.1f)\n",
        distinct_gate_types.size(), r_fit.recipe.predicted_gen_tps, r_mix.recipe.predicted_gen_tps);
}

void test_parallel_solve_and_batch_verify_spec() {
    // 1. Exercise outer parallel MILP pool with 3 MTP types x 4 depths + no-MTP = 13 concurrent jobs
    quant_advisor_inventory inv = make_synthetic_inventory(8, false);
    inv.n_layer_nextn = 1;
    {
        quant_advisor_tensor_desc td;
        td.name = "blk.8.ffn_gate.weight"; td.layer = 8; td.kind = FIT_ADVISOR_TENSOR_FFN;
        td.role = "mtp_ffn"; td.ne[0] = 2048; td.ne[1] = 2048; td.ne[2] = 1; td.ne[3] = 1;
        td.quantizable = true; td.fixed_type = GGML_TYPE_Q8_0;
        inv.tensors.push_back(td);
        inv.layer_exec_count.push_back(1);
    }
    inv.build_default_groups(4);

    quant_advisor_sensitivity sens;
    sens.model_name = inv.model_name;
    quant_advisor_anchor anch;
    anch.name = "a_q4"; anch.base_bpw = 4.5;
    for (const auto & g : inv.groups) {
        for (ggml_type q : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 }) {
            quant_advisor_probe_entry pe;
            pe.group_id = g.id; pe.type = q; pe.bytes = inv.group_bytes(g, q); pe.kld_probed = true;
            pe.delta.overall.mean_kld = (q == GGML_TYPE_Q8_0) ? 0.0 : 0.015;
            anch.entries.push_back(pe);
        }
    }
    sens.anchors.push_back(anch);
    for (ggml_type mq : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
        quant_advisor_mtp_entry me;
        me.anchor_name = "a_q4";
        me.mtp_type    = mq;
        me.mtp_accept  = (mq == GGML_TYPE_Q8_0) ? 0.85 : (mq == GGML_TYPE_Q6_K ? 0.84 : 0.78);
        me.mtp_decay   = 0.85;
        me.overall.accept_by_depth = { me.mtp_accept, me.mtp_accept * 0.9, me.mtp_accept * 0.8, me.mtp_accept * 0.7 };
        me.overall.cum_by_depth    = { me.mtp_accept, me.mtp_accept * 0.8, me.mtp_accept * 0.65, me.mtp_accept * 0.5 };
        sens.mtp_entries.push_back(me);
    }

    quant_advisor_hardware hw;
    hw.hostname = "parallel-solve-host";
    quant_advisor_hw_device gpu;
    gpu.name = "CUDA0"; gpu.buft = "CUDA0"; gpu.fingerprint_key = "gpu0";
    gpu.total_memory = 16ll * 1024 * 1024 * 1024;
    gpu.free_memory  = 15ll * 1024 * 1024 * 1024;
    hw.devices.push_back(gpu);
    fit_advisor_device_measurements dm;
    for (ggml_type q : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
        fit_advisor_matmul_rate mr;
        mr.supported = true; mr.bytes_per_s = 800e9; mr.s_per_byte_b1 = 1.0 / 800e9;
        dm.matmul[ggml_type_name(q)] = mr;
    }
    hw.measurements.devices["gpu0"] = dm;

    quant_advisor_solve_options opts;
    opts.ladder        = { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0 };
    opts.kv_opts       = { { GGML_TYPE_F16, GGML_TYPE_F16 } };
    opts.ubatch_opts   = { 512, 1024 };
    opts.allow_mtp     = true;
    opts.max_mtp_depth = 4;
    opts.mode          = QUANT_ADVISOR_MODE_MIN_TIME_FOR_KLD;
    opts.max_kld       = 1.0;

    // 2 ubatches x (1 no-MTP + 3*4 MTP) = 26 parallel jobs; verify deterministic repeated results!
    const auto r1 = quant_advisor_solve(inv, sens, hw, opts);
    const auto r2 = quant_advisor_solve(inv, sens, hw, opts);
    CHECK(r1.ok && r2.ok);
    CHECK(r1.recipe.hash() == r2.recipe.hash());
    CHECK(r1.recipe.use_mtp == r2.recipe.use_mtp);
    CHECK(r1.recipe.mtp_draft_n == r2.recipe.mtp_draft_n);

    // 2. Verify swapper reusable raw scratch buffer growth & reuse
    quant_advisor_raw_scratch scratch;
    uint8_t * p1 = scratch.ensure(4096);
    CHECK(p1 != nullptr && scratch.cap == 4096);
    uint8_t * p2 = scratch.ensure(1024);
    CHECK(p2 == p1 && scratch.cap == 4096);
    uint8_t * p3 = scratch.ensure(16384);
    CHECK(p3 != nullptr && scratch.cap == 16384);
    scratch.release();
    CHECK(scratch.data == nullptr && scratch.cap == 0);

    // 3. Verify batch verify JSON spec parser
    const std::string spec_path = "/tmp/test_qa_verify_batch_spec.json";
    {
        std::ofstream sf(spec_path);
        sf << R"({
          "jobs": [
            {
              "label": "literature/mlpc",
              "hardware": "/tmp/hw_mlpc.json",
              "recipe": "/tmp/rec1.json",
              "out": "/tmp/rec1_v.json",
              "emit_ini": "/tmp/preset1.ini",
              "imatrix": "0.5:/tmp/a.gguf,0.5:/tmp/b.gguf",
              "corpus_weight": "poetry=0.45,literature=0.45",
              "solve_ctx": 262144,
              "min_gen_tps": 8.0,
              "gpus": "0,1",
              "gpu_only": false,
              "reserve_ram_gib": 16.0,
              "trust_iters": 2,
              "trust_radius": 6,
              "swap_polish": 4,
              "time_limit": 45.0
            },
            {
              "label": "balanced_vram/6x3090_vram",
              "hardware": "/tmp/hw_6x3090.json",
              "recipe": "/tmp/rec2.json",
              "out": "/tmp/rec2_v.json",
              "gpu_only": true,
              "solve_ctx": 262144
            }
          ]
        })";
    }
    quant_advisor_verify_options base_v;
    base_v.max_trust_iters = 3;
    base_v.max_swap_polish = 8;
    std::vector<quant_advisor_verify_batch_job> jobs;
    std::string berr;
    CHECK(quant_advisor_load_verify_batch_spec(spec_path, base_v, jobs, berr));
    CHECK(jobs.size() == 2);
    CHECK(jobs[0].label == "literature/mlpc");
    CHECK(jobs[0].ini_out_path == "/tmp/preset1.ini");
    CHECK(jobs[0].imatrix_sources.size() == 2);
    CHECK(jobs[0].solve_opts.allowed_gpus.size() == 2);
    CHECK(jobs[0].solve_opts.min_gen_tps == 8.0);
    CHECK(jobs[0].solve_opts.reserve_ram_gib == 16.0);
    CHECK(jobs[0].solve_opts.time_limit_s == 45.0);
    CHECK(jobs[0].max_trust_iters == 2);
    CHECK(jobs[0].max_swap_polish == 4);
    CHECK(jobs[1].solve_opts.gpu_only == true);
    CHECK(jobs[1].max_trust_iters == -1);
    std::remove(spec_path.c_str());

    std::printf("[PASS] test_parallel_solve_and_batch_verify_spec (26 parallel MILP jobs deterministic + batch spec OK)\n");
}

void test_monotone_negative_delta_cleanup() {
    // Regression test for single-token MoE router-flip outliers on Q8_0 anchors:
    // if q4_K / q6_K report negative delta_kld relative to q8_0=0.0 on one corpus,
    // the solver must NOT prefer q4_K over q8_0 when VRAM fits q8_0!
    quant_advisor_inventory inv = make_synthetic_inventory(4, false);
    inv.build_default_groups(4);

    quant_advisor_sensitivity sens;
    sens.model_name = inv.model_name;
    quant_advisor_anchor anch;
    anch.name     = "anchor_q8_0";
    anch.base_bpw = 8.5;
    anch.base_metrics.overall.mean_kld = 0.015;
    for (const auto & g : inv.groups) {
        for (ggml_type q : { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
            quant_advisor_probe_entry pe;
            pe.group_id   = g.id;
            pe.type       = q;
            pe.bytes      = inv.group_bytes(g, q);
            pe.kld_probed = true;
            // Inject noisy negative deltas on poetry (simulating router flip), clean positive on lit
            double d_lit = (q == GGML_TYPE_Q8_0) ? 0.0 : (q == GGML_TYPE_Q6_K ? 0.001 : (q == GGML_TYPE_Q4_K ? 0.004 : 0.012));
            double d_poe = (q == GGML_TYPE_Q8_0) ? 0.0 : (q == GGML_TYPE_Q6_K ? -0.006 : (q == GGML_TYPE_Q4_K ? -0.010 : +0.005));
            pe.delta.by_corpus["literature"].mean_kld = d_lit;
            pe.delta.by_corpus["poetry"].mean_kld     = d_poe;
            pe.delta.overall.mean_kld = 0.5 * (d_lit + d_poe);
            anch.entries.push_back(pe);
        }
    }
    sens.anchors.push_back(anch);

    // Spacious GPU that easily holds 100% Q8_0
    quant_advisor_hardware hw;
    hw.hostname = "spacious-gpu";
    quant_advisor_hw_device gpu;
    gpu.name = "CUDA0"; gpu.buft = "CUDA0"; gpu.fingerprint_key = "gpu0";
    gpu.total_memory = 16ll * 1024 * 1024 * 1024;
    gpu.free_memory  = 15ll * 1024 * 1024 * 1024;
    hw.devices.push_back(gpu);
    fit_advisor_device_measurements dm;
    for (ggml_type q : { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
        fit_advisor_matmul_rate mr;
        mr.supported = true; mr.bytes_per_s = 900e9; mr.s_per_byte_b1 = 1.0 / 900e9;
        dm.matmul[ggml_type_name(q)] = mr;
    }
    hw.measurements.devices["gpu0"] = dm;

    quant_advisor_solve_options opts;
    opts.ladder         = { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 };
    opts.kv_opts        = { { GGML_TYPE_F16, GGML_TYPE_F16 } };
    opts.corpus_weights = { { "literature", 1.0 }, { "poetry", 3.0 } };
    opts.mode           = QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED;
    opts.min_gen_tps    = 0.0;
    opts.allow_mtp      = false;

    const auto r = quant_advisor_solve(inv, sens, hw, opts);
    CHECK(r.ok);
    for (const auto & [gid, qname] : r.recipe.group_types) {
        if (qname != "f32") {
            CHECK(qname == "q8_0");
        }
    }
    std::printf("[PASS] test_monotone_negative_delta_cleanup (100%% q8_0 chosen despite negative poetry noise)\n");
}

void test_non_monotone_dominated_quant_exclusion() {
    // Regression test for non-monotone higher-bpw spikes (e.g. IQ2_S blowing up on MXFP4 experts):
    // a strictly larger/worse quant must be EXCLUDED rather than dragging smaller quants (IQ1_M) up via PAVA!
    quant_advisor_inventory inv = make_synthetic_inventory(4, false);
    inv.build_default_groups(4);

    quant_advisor_sensitivity sens;
    sens.model_name = inv.model_name;
    quant_advisor_anchor anch;
    anch.name     = "anchor_q8_0";
    anch.base_bpw = 8.5;
    anch.base_metrics.overall.mean_kld = 0.0001;
    for (const auto & g : inv.groups) {
        if (g.pinned) { continue; }
        for (ggml_type q : { GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q8_0 }) {
            quant_advisor_probe_entry pe;
            pe.group_id   = g.id;
            pe.type       = q;
            pe.bytes      = inv.group_bytes(g, q);
            pe.kld_probed = true;
            double dk = 0.0;
            if      (q == GGML_TYPE_IQ1_M)  { dk = 0.020; }
            else if (q == GGML_TYPE_IQ2_XS) { dk = 1.500; } // dominated spike
            else if (q == GGML_TYPE_IQ2_S)  { dk = 2.000; } // dominated spike
            else if (q == GGML_TYPE_Q2_K)   { dk = 0.010; }
            else if (q == GGML_TYPE_Q3_K)   { dk = 0.004; }
            else if (q == GGML_TYPE_Q8_0)   { dk = 0.000; }
            pe.delta.overall.mean_kld  = dk;
            pe.delta.overall.p95_kld   = dk * 2.0;
            pe.delta.overall.top1_drop = std::min(1.0, dk * 1.5);
            pe.delta.by_corpus["general"] = pe.delta.overall;
            anch.entries.push_back(pe);
        }
    }
    sens.anchors.push_back(anch);

    // Tight VRAM GPU that forces IQ1_M for at least some groups to hit speed/memory target
    quant_advisor_hardware hw;
    hw.hostname = "tight-gpu";
    quant_advisor_hw_device gpu;
    gpu.name = "CUDA0"; gpu.buft = "CUDA0"; gpu.fingerprint_key = "gpu0";
    gpu.total_memory = 16ll * 1024 * 1024 * 1024;
    gpu.free_memory  = 15ll * 1024 * 1024 * 1024;
    hw.devices.push_back(gpu);
    fit_advisor_device_measurements dm;
    for (ggml_type q : { GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q8_0 }) {
        fit_advisor_matmul_rate mr;
        mr.supported = true; mr.bytes_per_s = 900e9; mr.s_per_byte_b1 = 1.0 / 900e9;
        dm.matmul[ggml_type_name(q)] = mr;
    }
    hw.measurements.devices["gpu0"] = dm;

    quant_advisor_solve_options opts;
    opts.ladder         = { GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q8_0 };
    opts.kv_opts        = { { GGML_TYPE_F16, GGML_TYPE_F16 } };
    opts.mode           = QUANT_ADVISOR_MODE_MIN_TIME_FOR_KLD;
    opts.max_kld        = 0.5; // feasible ONLY if iq1_m keeps true ~0.020/group KLD instead of PAVA-averaged ~2.0!
    opts.allow_mtp      = false;

    const auto r = quant_advisor_solve(inv, sens, hw, opts);
    CHECK(r.ok);
    // Must pick iq1_m (never dominated iq2_s or iq2_xs) and predicted KLD must stay near true iq1_m sum (<< 0.5)!
    bool saw_iq1m = false;
    for (const auto & [gid, qname] : r.recipe.group_types) {
        CHECK(qname != "iq2_s" && qname != "iq2_xs");
        if (qname == "iq1_m") { saw_iq1m = true; }
    }
    CHECK(saw_iq1m);
    CHECK(r.recipe.predicted_metrics.mean_kld < 0.5);
    std::printf("[PASS] test_non_monotone_dominated_quant_exclusion (pred_kld=%.4f, dominated iq2_s/iq2_xs excluded)\n", r.recipe.predicted_metrics.mean_kld);
}

void test_adaptive_bisection_floor_and_q2k() {
    const std::vector<ggml_type> ladder11 = {
        GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
        GGML_TYPE_Q3_K, GGML_TYPE_IQ3_XXS, GGML_TYPE_Q2_K, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ1_M
    };

    auto make_m = [](double ov, double poe, double cod) {
        quant_advisor_metrics m;
        m.overall.mean_kld = ov;
        m.overall.p95_kld  = ov * 2.0;
        m.overall.top1_drop = ov * 1.5;
        m.by_corpus["poetry"].mean_kld = poe;
        m.by_corpus["code"].mean_kld   = cod;
        return m;
    };

    // Case 1: Pure 2^(-1.75*b) rate-distortion curve + non-monotone Q2_K spike (higher KLD than IQ2_S)
    {
        const double x_ref = std::pow(2.0, -1.75 * 8.50);
        auto true_kld = [&](ggml_type q) {
            if (q == GGML_TYPE_Q2_K) { return 0.029; } // deliberately worse than iq2_s (~0.0086)
            const double b = quant_advisor_type_bpw(q);
            return 0.18 * (std::pow(2.0, -1.75 * b) - x_ref);
        };
        quant_advisor_adaptive_config cfg;
        cfg.enabled      = true;
        cfg.bisect_tol   = 0.0020;
        cfg.max_slope    = 0.50;
        cfg.min_dkld     = 0.0005;
        cfg.rd_alpha     = 1.75;
        cfg.floor_anchor = true;

        quant_advisor_adaptive_result res;
        std::string err;
        auto probe = [&](ggml_type q, quant_advisor_metrics & out_d, std::string &) {
            const double k = true_kld(q);
            out_d = make_m(k, k * 1.3, k * 0.7);
            return true;
        };
        // Large group (12% of model bytes) with gentle curve -> reaches iq1_m cleanly
        CHECK(quant_advisor_run_adaptive_ladder(ladder11, 12.0, 100.0, 8.50, cfg, probe, res, err));
        CHECK(res.deltas.size() == ladder11.size());
        // Q2_K must be directly measured and match its spike exactly (never interpolated from iq2_s!)
        CHECK(res.measured.count(GGML_TYPE_Q2_K) == 1);
        CHECK(std::abs(res.deltas[GGML_TYPE_Q2_K].overall.mean_kld - 0.029) < 1e-9);
        // Should only measure sparse skeleton + q2_K (5 probes out of 11!)
        CHECK(res.measured.size() <= 6);
        // Every smooth rung (including iq4_nl, q5_K, q4_K, iq4_xs, iq3_xxs, iq2_xs) matches 2^-1.75b curve exactly
        for (ggml_type q : ladder11) {
            CHECK(std::abs(res.deltas[q].overall.mean_kld - true_kld(q)) < 1e-6);
            CHECK(std::abs(res.deltas[q].by_corpus["poetry"].mean_kld - true_kld(q) * 1.3) < 1e-6);
        }
    }

    // Case 2: Steep cliff at q3_K -> must bisect (measure q4_K), trigger slope stop, AND measure floor anchor iq1_m
    {
        std::map<ggml_type, double> cliff = {
            { GGML_TYPE_Q6_K,    0.0005 },
            { GGML_TYPE_Q5_K,    0.0012 },
            { GGML_TYPE_Q4_K,    0.0025 },
            { GGML_TYPE_IQ4_NL,  0.0026 },
            { GGML_TYPE_IQ4_XS,  0.0030 },
            { GGML_TYPE_Q3_K,    0.0320 }, // steep jump -> high curvature AND slope > 0.50!
            { GGML_TYPE_IQ3_XXS, 0.0420 },
            { GGML_TYPE_Q2_K,    0.0750 },
            { GGML_TYPE_IQ2_S,   0.0560 },
            { GGML_TYPE_IQ2_XS,  0.0640 },
            { GGML_TYPE_IQ1_M,   0.0950 },
        };
        quant_advisor_adaptive_config cfg;
        cfg.enabled      = true;
        cfg.bisect_tol   = 0.0020;
        cfg.max_slope    = 0.50;
        cfg.min_dkld     = 0.0005;
        cfg.rd_alpha     = 1.75;
        cfg.floor_anchor = true;

        quant_advisor_adaptive_result res;
        std::string err;
        auto probe = [&](ggml_type q, quant_advisor_metrics & out_d, std::string &) {
            const double k = cliff.at(q);
            out_d = make_m(k, k * 1.2, k * 0.8);
            return true;
        };
        CHECK(quant_advisor_run_adaptive_ladder(ladder11, 5.0, 100.0, 8.50, cfg, probe, res, err));
        CHECK(res.stop_type == GGML_TYPE_Q3_K);
        // Must have bisected into q4_K, skipped iq2_s/iq2_xs, and probed floor anchor iq1_m + direct q2_K
        CHECK(res.measured.count(GGML_TYPE_Q4_K) == 1);
        CHECK(res.measured.count(GGML_TYPE_IQ2_S) == 0);
        CHECK(res.measured.count(GGML_TYPE_IQ2_XS) == 0);
        CHECK(res.measured.count(GGML_TYPE_IQ1_M) == 1);
        CHECK(res.measured.count(GGML_TYPE_Q2_K) == 1);
        // All 11 rungs populated, and iq2_s/iq2_xs are strictly bracketed between q3_K (0.032) and iq1_m (0.095)
        CHECK(res.deltas.size() == ladder11.size());
        CHECK(res.deltas[GGML_TYPE_IQ2_S].overall.mean_kld > 0.032 && res.deltas[GGML_TYPE_IQ2_S].overall.mean_kld < 0.095);
        CHECK(res.deltas[GGML_TYPE_IQ2_XS].overall.mean_kld > res.deltas[GGML_TYPE_IQ2_S].overall.mean_kld);
    }

    // Case 2b: Constant MoE/DSA router butterfly floor at q6_K (+0.034) with gentle real q6_K -> q3_K slope
    // Must NOT trip slope stop @ q6_K; must walk q3_K -> iq2_s and capture true quantization curvature!
    {
        std::map<ggml_type, double> butterfly = {
            { GGML_TYPE_Q6_K,    0.0340 },
            { GGML_TYPE_Q5_K,    0.0343 },
            { GGML_TYPE_Q4_K,    0.0350 },
            { GGML_TYPE_IQ4_NL,  0.0351 },
            { GGML_TYPE_IQ4_XS,  0.0356 },
            { GGML_TYPE_Q3_K,    0.0390 },
            { GGML_TYPE_IQ3_XXS, 0.0440 },
            { GGML_TYPE_Q2_K,    0.0820 },
            { GGML_TYPE_IQ2_S,   0.0680 },
            { GGML_TYPE_IQ2_XS,  0.0810 },
            { GGML_TYPE_IQ1_M,   0.1350 },
        };
        quant_advisor_adaptive_config cfg;
        cfg.enabled      = true;
        cfg.bisect_tol   = 0.0020;
        cfg.max_slope    = 0.50;
        cfg.min_dkld     = 0.0005;
        cfg.rd_alpha     = 1.75;
        cfg.floor_anchor = true;

        quant_advisor_adaptive_result res;
        std::string err;
        auto probe = [&](ggml_type q, quant_advisor_metrics & out_d, std::string &) {
            const double k = butterfly.at(q);
            out_d = make_m(k, k * 1.1, k * 0.9);
            return true;
        };
        CHECK(quant_advisor_run_adaptive_ladder(ladder11, 10.0, 100.0, 8.50, cfg, probe, res, err));
        CHECK(res.stop_type != GGML_TYPE_Q6_K);
        CHECK(res.measured.count(GGML_TYPE_Q3_K) == 1);
        CHECK(res.measured.count(GGML_TYPE_IQ2_S) == 1);
        CHECK(res.deltas.size() == ladder11.size());
        CHECK(std::abs(res.deltas[GGML_TYPE_Q3_K].overall.mean_kld - 0.0390) < 1e-9);
    }

    // Case 2c: Divergent domains — poetry explodes at q3_K (making overall slope > max_slope),
    // while code stays gentle until iq2_s. Min-domain rule must keep probing through iq2_s!
    {
        std::map<ggml_type, std::pair<double, double>> dom = { // { poetry, code }
            { GGML_TYPE_Q6_K,    { 0.0300, 0.0020 } },
            { GGML_TYPE_Q5_K,    { 0.0350, 0.0024 } },
            { GGML_TYPE_Q4_K,    { 0.0450, 0.0030 } },
            { GGML_TYPE_IQ4_NL,  { 0.0460, 0.0031 } },
            { GGML_TYPE_IQ4_XS,  { 0.0500, 0.0035 } },
            { GGML_TYPE_Q3_K,    { 0.1400, 0.0055 } }, // poetry slope >> 0.50 (overall >> 0.50), code slope ~0.21 < 0.50
            { GGML_TYPE_IQ3_XXS, { 0.1750, 0.0075 } },
            { GGML_TYPE_Q2_K,    { 0.2800, 0.0450 } },
            { GGML_TYPE_IQ2_S,   { 0.2400, 0.0320 } }, // NOW code slope also > 0.50 -> clean stop here!
            { GGML_TYPE_IQ2_XS,  { 0.2700, 0.0480 } },
            { GGML_TYPE_IQ1_M,   { 0.3800, 0.0950 } },
        };
        quant_advisor_adaptive_config cfg;
        cfg.enabled      = true;
        cfg.bisect_tol   = 0.0020;
        cfg.max_slope    = 0.50;
        cfg.min_dkld     = 0.0005;
        cfg.rd_alpha     = 1.75;
        cfg.floor_anchor = true;

        quant_advisor_adaptive_result res;
        std::string err;
        auto probe = [&](ggml_type q, quant_advisor_metrics & out_d, std::string &) {
            const auto [po, co] = dom.at(q);
            out_d = make_m(0.5 * (po + co), po, co);
            return true;
        };
        CHECK(quant_advisor_run_adaptive_ladder(ladder11, 10.0, 100.0, 8.50, cfg, probe, res, err));
        // Must NOT have stopped at q3_K despite poetry & overall blowing past max_slope
        CHECK(res.measured.count(GGML_TYPE_IQ2_S) == 1);
        CHECK(res.stop_type == GGML_TYPE_IQ2_S);
        // Must still probe floor anchor iq1_m and direct q2_K
        CHECK(res.measured.count(GGML_TYPE_IQ1_M) == 1);
        CHECK(res.measured.count(GGML_TYPE_Q2_K) == 1);
    }

    // Case 3: Schema JSON round-trip of `interpolated` flag
    {
        quant_advisor_sensitivity s;
        s.model_name = "test-interp";
        quant_advisor_anchor a;
        a.name = "anchor_q8_0";
        quant_advisor_probe_entry p1;
        p1.group_id = "G1"; p1.type = GGML_TYPE_Q6_K; p1.kld_probed = true; p1.interpolated = false;
        quant_advisor_probe_entry p2;
        p2.group_id = "G1"; p2.type = GGML_TYPE_Q5_K; p2.kld_probed = true; p2.interpolated = true;
        a.entries.push_back(p1);
        a.entries.push_back(p2);
        s.anchors.push_back(a);
        const std::string p = "/tmp/test_qa_interp_roundtrip.json";
        std::string err;
        CHECK(s.save(p, err));
        quant_advisor_sensitivity s2;
        CHECK(s2.load(p, err));
        std::remove(p.c_str());
        const auto * r1 = s2.anchors[0].find("G1", GGML_TYPE_Q6_K);
        const auto * r2 = s2.anchors[0].find("G1", GGML_TYPE_Q5_K);
        CHECK(r1 && !r1->interpolated);
        CHECK(r2 && r2->interpolated);
    }

    std::printf("[PASS] test_adaptive_bisection_floor_and_q2k (smooth RD, cliff bisect+floor, direct q2_K, JSON roundtrip OK)\n");
}

void test_joint_ffn_two_point_split() {
    auto make_m = [](double ov, double poe, double cod) {
        quant_advisor_metrics m;
        m.overall.mean_kld = ov;
        m.overall.delta_ppl = ov * 10.0;
        m.by_corpus["poetry"].mean_kld = poe;
        m.by_corpus["code"].mean_kld   = cod;
        return m;
    };

    std::map<ggml_type, quant_advisor_metrics> joint = {
        { GGML_TYPE_Q6_K,  make_m(0.0020, 0.0030, 0.0010) },
        { GGML_TYPE_Q4_K,  make_m(0.0060, 0.0090, 0.0030) },
        { GGML_TYPE_Q3_K,  make_m(0.0200, 0.0300, 0.0100) },
        { GGML_TYPE_IQ2_S, make_m(0.0500, 0.0700, 0.0300) },
        { GGML_TYPE_IQ1_M, make_m(0.1000, 0.1400, 0.0600) },
    };
    // gu_share drifts from 0.72 at q3_K (3.44 bpw) down to 0.58 at iq1_m (1.75 bpw)
    const quant_advisor_metrics gu_hi = make_m(0.0200 * 0.72, 0.0300 * 0.75, 0.0100 * 0.65);
    const quant_advisor_metrics gu_lo = make_m(0.1000 * 0.58, 0.1400 * 0.60, 0.0600 * 0.50);

    std::map<ggml_type, quant_advisor_metrics> out_gu, out_dn;
    quant_advisor_split_joint_ffn(joint, GGML_TYPE_Q3_K, gu_hi, GGML_TYPE_IQ1_M, gu_lo, out_gu, out_dn);

    CHECK(out_gu.size() == joint.size());
    CHECK(out_dn.size() == joint.size());
    // Exact preservation on split rungs + additive conservation everywhere
    for (const auto & [q, jm] : joint) {
        CHECK(std::abs((out_gu[q].overall.mean_kld + out_dn[q].overall.mean_kld) - jm.overall.mean_kld) < 1e-9);
        CHECK(std::abs((out_gu[q].by_corpus["poetry"].mean_kld + out_dn[q].by_corpus["poetry"].mean_kld) - jm.by_corpus.at("poetry").mean_kld) < 1e-9);
        CHECK(std::abs((out_gu[q].by_corpus["code"].mean_kld + out_dn[q].by_corpus["code"].mean_kld) - jm.by_corpus.at("code").mean_kld) < 1e-9);
    }
    // Above q3_K (q6_K, q4_K) clamps to split_hi share (0.72 overall, 0.75 poetry)
    CHECK(std::abs(out_gu[GGML_TYPE_Q4_K].overall.mean_kld / joint[GGML_TYPE_Q4_K].overall.mean_kld - 0.72) < 1e-6);
    CHECK(std::abs(out_gu[GGML_TYPE_Q4_K].by_corpus["poetry"].mean_kld / joint[GGML_TYPE_Q4_K].by_corpus["poetry"].mean_kld - 0.75) < 1e-6);
    // At iq2_s (2.50 bpw), frac = (3.44 - 2.50)/(3.44 - 1.75) = 0.55621 -> share ~ 0.6421
    const double exp_frac = (3.44 - 2.50) / (3.44 - 1.75);
    const double exp_s    = 0.72 + exp_frac * (0.58 - 0.72);
    CHECK(std::abs(out_gu[GGML_TYPE_IQ2_S].overall.mean_kld / joint[GGML_TYPE_IQ2_S].overall.mean_kld - exp_s) < 1e-6);

    std::printf("[PASS] test_joint_ffn_two_point_split (2-pt bpw-interpolated gu_share + conservation OK)\n");
}

void test_elastic_gpu_exclusion_mainline_and_solve_config() {
    // 6-layer synthetic MoE model on a 3-GPU heterogeneous rig:
    //   CUDA0 (fast, 24 GiB) + CUDA1 (fast, 24 GiB) + CUDA2 (slow, 12 GiB)
    // With 6 small layers (~3 GiB total at Q8_0), 1 GPU holds everything easily.
    // Verify:
    //   1) Elastic mode trades speed vs KLD smoothly as e_gen increases.
    //   2) free_gpu_bonus > 0 leaves redundant GPUs completely empty (device_used_bytes == 0).
    //   3) mainline_compat suppresses override-layer-device, op-offload-min-batch, and load-mode.
    //   4) quant_advisor_load_solve_config parses presets, per_gpu_reserve_gib, role_min_quant, and compat flags.
    quant_advisor_inventory inv = make_synthetic_inventory(6, false);
    inv.build_default_groups(3);

    quant_advisor_sensitivity sens;
    sens.model_name = inv.model_name;
    sens.corpora    = { "code", "literature" };
    quant_advisor_anchor anch;
    anch.name     = "anchor_q8_0";
    anch.base_bpw = 8.5;
    anch.base_metrics.overall.mean_kld = 0.012;
    for (const auto & g : inv.groups) {
        for (ggml_type q : { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
            quant_advisor_probe_entry pe;
            pe.group_id   = g.id;
            pe.type       = q;
            pe.bytes      = inv.group_bytes(g, q);
            pe.kld_probed = true;
            const double d = (q == GGML_TYPE_Q8_0) ? 0.000
                           : (q == GGML_TYPE_Q6_K) ? 0.0015
                           : (q == GGML_TYPE_Q4_K) ? 0.0055
                                                   : 0.0160;
            pe.delta.overall.mean_kld  = d;
            pe.delta.overall.p95_kld   = d * 2.5;
            pe.delta.overall.top1_drop = d * 1.5;
            pe.delta.by_corpus["code"].mean_kld       = d * 0.9;
            pe.delta.by_corpus["literature"].mean_kld = d * 1.1;
            anch.entries.push_back(pe);
        }
    }
    sens.anchors.push_back(anch);

    quant_advisor_hardware hw;
    hw.hostname = "hetero-3gpu";
    auto add_gpu = [&](const char * name, const char * fp, int64_t gib, double bw_gbps) {
        quant_advisor_hw_device d;
        d.name = name; d.buft = name; d.fingerprint_key = fp;
        d.total_memory = gib * 1024ll * 1024 * 1024;
        d.free_memory  = (gib - 1) * 1024ll * 1024 * 1024;
        d.margin       = 256ll * 1024 * 1024;
        hw.devices.push_back(d);
        fit_advisor_device_measurements dm;
        for (ggml_type q : { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
            fit_advisor_matmul_rate mr;
            mr.supported     = true;
            mr.bytes_per_s   = bw_gbps * 1e9;
            mr.s_per_byte_b1 = 1.0 / (bw_gbps * 1e9);
            dm.matmul[ggml_type_name(q)] = mr;
        }
        hw.measurements.devices[fp] = dm;
    };
    add_gpu("CUDA0", "fast0", 24, 900.0);
    add_gpu("CUDA1", "fast1", 24, 880.0);
    add_gpu("CUDA2", "slow2", 12, 320.0);

    // 1. Elastic continuum: max-quality vs fast
    quant_advisor_solve_options opts_q;
    opts_q.ladder    = { GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 };
    opts_q.kv_opts   = { { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 } };
    opts_q.allow_mtp = false;
    opts_q.n_ctx     = 8192;
    CHECK(quant_advisor_apply_solve_preset("max-quality", opts_q));
    CHECK(opts_q.mode == QUANT_ADVISOR_MODE_ELASTIC);

    quant_advisor_solve_options opts_f = opts_q;
    CHECK(quant_advisor_apply_solve_preset("fast", opts_f));
    opts_f.e_gen = 1.20; // strong speed preference

    const auto rq = quant_advisor_solve(inv, sens, hw, opts_q);
    const auto rf = quant_advisor_solve(inv, sens, hw, opts_f);
    CHECK(rq.ok && rf.ok);
    CHECK(rq.recipe.predicted_metrics.mean_kld <= rf.recipe.predicted_metrics.mean_kld + 1e-6);
    CHECK(rf.recipe.predicted_gen_tps >= rq.recipe.predicted_gen_tps - 1e-3);

    // 2. GPU-exclusion bonus: with free_gpu_bonus > 0 and ample room on CUDA0, unused GPUs must be completely empty (0 bytes)
    quant_advisor_solve_options opts_ex = opts_q;
    opts_ex.free_gpu_bonus = 0.05;
    opts_ex.gpu_only       = true;
    const auto rex = quant_advisor_solve(inv, sens, hw, opts_ex);
    CHECK(rex.ok);
    CHECK(rex.recipe.device_used_bytes.size() == 3);
    int active_gpus = 0;
    for (const auto & [dname, bytes] : rex.recipe.device_used_bytes) {
        if (bytes > 0) { active_gpus++; }
    }
    CHECK(active_gpus >= 1 && active_gpus <= 2);
    CHECK(rex.recipe.device_used_bytes.at("CUDA2") == 0);

    // 3. Mainline llama.cpp compat: emit INI without override-layer-device, op-offload-min-batch, or load-mode
    quant_advisor_solve_options opts_ml = opts_q;
    opts_ml.mainline_compat = true;
    opts_ml.gpu_only        = false;
    const auto rml = quant_advisor_solve(inv, sens, hw, opts_ml);
    CHECK(rml.ok);
    CHECK(rml.recipe.server_ini.find("override-layer-device") == std::string::npos);
    CHECK(rml.recipe.server_ini.find("op-offload-min-batch") == std::string::npos);
    CHECK(rml.recipe.server_ini.find("load-mode") == std::string::npos);

    // 4. --solve-config JSON loader + role_min_quant + per_gpu_reserve_gib
    const std::string cfg_path = "/tmp/test_qa_solve_config.json";
    {
        std::ofstream cf(cfg_path);
        cf << R"({
            "preset": "balanced",
            "e_gen": 0.35,
            "e_pp": 0.08,
            "target_gen_tps": 25.0,
            "target_pp_tps": 300.0,
            "hard_speed_floor": false,
            "vram_headroom_frac": 0.92,
            "vram_headroom_penalty": 0.005,
            "free_gpu_bonus": 0.025,
            "max_band_kld_thresh": 0.012,
            "max_band_kld_penalty": 4.0,
            "mainline_compat": true,
            "allow_mtp": false,
            "gpu_only": true,
            "n_ctx": 16384,
            "mip_rel_gap": 0.003,
            "time_limit_s": 10.0,
            "corpus_weights": { "code": 0.7, "literature": 0.3 },
            "per_gpu_reserve_gib": { "CUDA0": 2.0 },
            "role_min_quant": { "attn_qkv": "q6_K" },
            "ladder": ["q3_K", "q4_K", "q6_K", "q8_0"],
            "kv_opts": ["q8_0"]
        })";
    }
    quant_advisor_solve_options opts_cfg;
    std::string cerr;
    CHECK(quant_advisor_load_solve_config(cfg_path, opts_cfg, cerr));
    std::remove(cfg_path.c_str());
    CHECK(opts_cfg.mode == QUANT_ADVISOR_MODE_ELASTIC);
    CHECK(std::abs(opts_cfg.e_gen - 0.35) < 1e-9);
    CHECK(std::abs(opts_cfg.e_pp - 0.08) < 1e-9);
    CHECK(std::abs(opts_cfg.free_gpu_bonus - 0.025) < 1e-9);
    CHECK(opts_cfg.mainline_compat == true);
    CHECK(opts_cfg.per_gpu_reserve_gib.at("CUDA0") == 2.0);
    CHECK(opts_cfg.role_min_quant.at("attn_qkv") == "q6_K");

    const auto rcfg = quant_advisor_solve(inv, sens, hw, opts_cfg);
    CHECK(rcfg.ok);
    // Recipe JSON round-trip preserves device_used_bytes & tensor_devices
    const std::string rec_path = "/tmp/test_qa_elastic_rec.json";
    CHECK(rcfg.recipe.save(rec_path, cerr));
    quant_advisor_recipe rec2;
    CHECK(rec2.load(rec_path, cerr));
    std::remove(rec_path.c_str());
    CHECK(rec2.device_used_bytes.size() == 3);
    CHECK(!rec2.tensor_devices.empty());

    std::printf("[PASS] test_elastic_gpu_exclusion_mainline_and_solve_config (q_kld=%.4f@%.1f vs f_kld=%.4f@%.1f, active_gpus=%d, mainline_ini=clean)\n",
        rq.recipe.predicted_metrics.mean_kld, rq.recipe.predicted_gen_tps,
        rf.recipe.predicted_metrics.mean_kld, rf.recipe.predicted_gen_tps, active_gpus);
}

void test_pooled_byte_cap_bucketing_and_attribution() {
    quant_advisor_group_desc g_out;  g_out.id  = "G_output";
    quant_advisor_group_desc g_emb;  g_emb.id  = "G_token_embd";
    quant_advisor_group_desc g_attn; g_attn.id = "L09_16_attn";
    quant_advisor_group_desc g_ffn;  g_ffn.id  = "L09_16_ffn_down";
    CHECK(quant_advisor_byte_cap_pool_name(g_out)  == "embd_out");
    CHECK(quant_advisor_byte_cap_pool_name(g_emb)  == "embd_out");
    CHECK(quant_advisor_byte_cap_pool_name(g_attn) == "attn");
    CHECK(quant_advisor_byte_cap_pool_name(g_ffn)  == "shared_ffn");

    quant_advisor_metrics pooled;
    pooled.overall.mean_kld  = 0.010;
    pooled.overall.p95_kld   = 0.040;
    pooled.overall.top1_drop = 0.020;
    pooled.by_corpus["code"].mean_kld   = 0.012;
    pooled.by_corpus["poetry"].mean_kld = 0.008;

    const std::vector<size_t> bytes = { 100, 300, 600 };
    const auto shares = quant_advisor_distribute_pooled_delta(pooled, bytes);
    CHECK(shares.size() == 3);
    CHECK(std::abs(shares[0].overall.mean_kld - 0.001) < 1e-9);
    CHECK(std::abs(shares[1].overall.mean_kld - 0.003) < 1e-9);
    CHECK(std::abs(shares[2].overall.mean_kld - 0.006) < 1e-9);
    const double sum_code = shares[0].by_corpus.at("code").mean_kld
                          + shares[1].by_corpus.at("code").mean_kld
                          + shares[2].by_corpus.at("code").mean_kld;
    CHECK(std::abs(sum_code - 0.012) < 1e-9);
    std::printf("[PASS] test_pooled_byte_cap_bucketing_and_attribution\n");
}

void test_moe_compute_store_and_depolluted_mem_profile() {
    // Regression test for heterogeneous 24 GiB + 12 GiB MoE placement (e.g. 3090 + 3060):
    //  1) Legacy inspect.cpp compute_fixed_bytes (~3.57 GiB @ ub=512, polluted by a 3.26 GiB Q8_0
    //     MoE op-offload copy buffer) must be stripped before ubatch=2048 scaling so the 24 GiB GPU
    //     does NOT reserve ~9.5 GiB of phantom compute.
    //  2) Store-only 12 GiB GPU (tensor-split=0, holding -ot routed MoE layers at ubatch=2048) must
    //     reserve ~1.3 GiB compute_store rather than the old 384 MiB cap so it cannot pack 3x3.7 GiB
    //     (11.1 GiB) onto a 12.0 GiB card and OOM during sched_reserve.
    quant_advisor_inventory inv;
    inv.model_name    = "glm52-moe-mem-regression";
    inv.arch          = "deepseek2";
    inv.n_layer       = 6;
    inv.n_layer_nextn = 0;
    inv.n_expert      = 256;
    inv.n_expert_used = 8;
    inv.n_embd        = 6144;
    inv.n_ff_exp      = 2048;
    inv.n_head        = 64;
    inv.n_head_kv     = 64;
    inv.head_size     = 192;
    inv.head_size_v   = 128;

    for (int il = 0; il < 6; ++il) {
        quant_advisor_tensor_desc ta;
        ta.name = "blk." + std::to_string(il) + ".attn_q_b.weight";
        ta.layer = il; ta.kind = FIT_ADVISOR_TENSOR_ATTN; ta.role = "attn";
        ta.ne[0] = 6144; ta.ne[1] = 6144; ta.ne[2] = 1; ta.ne[3] = 1;
        ta.quantizable = true; ta.fixed_type = GGML_TYPE_Q8_0;
        inv.tensors.push_back(ta);

        for (const char * suf : { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" }) {
            quant_advisor_tensor_desc te;
            te.name = "blk." + std::to_string(il) + "." + suf + ".weight";
            te.layer = il; te.kind = FIT_ADVISOR_TENSOR_FFN_EXPS;
            te.role = (std::string(suf).find("down") != std::string::npos) ? "ffn_exps_down" : "ffn_exps_gu";
            te.ne[0] = 6144; te.ne[1] = 2048; te.ne[2] = 256; te.ne[3] = 1;
            te.quantizable = true; te.fixed_type = GGML_TYPE_Q8_0;
            inv.tensors.push_back(te);
        }
    }
    inv.build_default_groups(0);

    // Polluted GLM-5.2-style mem_profile (3.264 GiB Q8_0 MoE copy + ~307 MiB activation base @ ub=512)
    quant_advisor_mem_profile_entry mp;
    mp.type_k                  = GGML_TYPE_F16;
    mp.type_v                  = GGML_TYPE_F16;
    mp.ubatch_ref              = 512;
    mp.ctx_fixed_bytes         = 1.3 * 1024 * 1024;
    mp.ctx_bytes_per_tok       = 95232.0;
    mp.compute_fixed_bytes     = 3571.0 * 1024 * 1024;
    mp.compute_bytes_per_tok   = 981.33;
    inv.mem_profiles.push_back(mp);

    quant_advisor_sensitivity sens;
    sens.model_name = inv.model_name;
    quant_advisor_anchor anch;
    anch.name     = "a_q8";
    anch.base_bpw = 8.5;
    for (const auto & g : inv.groups) {
        for (ggml_type q : { GGML_TYPE_Q3_K, GGML_TYPE_Q8_0 }) {
            quant_advisor_probe_entry pe;
            pe.group_id = g.id; pe.type = q; pe.bytes = inv.group_bytes(g, q); pe.kld_probed = true;
            pe.delta.overall.mean_kld = (q == GGML_TYPE_Q8_0) ? 0.0 : 0.01;
            anch.entries.push_back(pe);
        }
    }
    sens.anchors.push_back(anch);

    // 1x 24 GiB 3090 (CUDA0) + 1x 12 GiB 3060 (CUDA1, 11.77 GiB free) + CPU RAM
    quant_advisor_hardware hw;
    hw.hostname = "hetero-3090-3060";
    quant_advisor_hw_device g0;
    g0.name = "CUDA0"; g0.buft = "CUDA0"; g0.fingerprint_key = "gpu3090";
    g0.total_memory = 24ll * 1024 * 1024 * 1024;
    g0.free_memory  = 23800ll * 1024 * 1024;
    g0.margin       = 164ll * 1024 * 1024;
    hw.devices.push_back(g0);

    quant_advisor_hw_device g1;
    g1.name = "CUDA1"; g1.buft = "CUDA1"; g1.fingerprint_key = "gpu3060";
    g1.total_memory = 12ll * 1024 * 1024 * 1024;
    g1.free_memory  = 12048ll * 1024 * 1024;
    g1.margin       = 146ll * 1024 * 1024;
    hw.devices.push_back(g1);

    quant_advisor_hw_device cpu;
    cpu.name = "CPU"; cpu.buft = "CPU"; cpu.fingerprint_key = "cpu";
    cpu.is_cpu = true;
    cpu.total_memory = 128ll * 1024 * 1024 * 1024;
    cpu.free_memory  = 120ll * 1024 * 1024 * 1024;
    cpu.margin       = 4ll * 1024 * 1024 * 1024;
    hw.devices.push_back(cpu);

    auto make_meas = [](double bw) {
        fit_advisor_device_measurements dm;
        for (ggml_type q : { GGML_TYPE_Q3_K, GGML_TYPE_Q8_0 }) {
            fit_advisor_matmul_rate mm;
            mm.supported = true; mm.bytes_per_s = bw; mm.s_per_byte_b1 = 1.0 / bw;
            dm.matmul[ggml_type_name(q)] = mm;
        }
        return dm;
    };
    hw.measurements.devices["gpu3090"] = make_meas(900e9);
    hw.measurements.devices["gpu3060"] = make_meas(350e9);
    hw.measurements.devices["cpu"]     = make_meas(55e9);

    quant_advisor_solve_options opts;
    opts.ladder      = { GGML_TYPE_Q3_K }; // each MoE layer = 3 x 1320 MiB = 3960 MiB (~3.87 GiB)
    opts.kv_opts     = { { GGML_TYPE_F16, GGML_TYPE_F16 } };
    opts.ubatch_opts = { 2048 };
    opts.n_ctx       = 32768;
    opts.allow_mtp   = false;
    opts.mode        = QUANT_ADVISOR_MODE_WEIGHTED;
    opts.time_weight = 10.0;

    const auto r = quant_advisor_solve(inv, sens, hw, opts);
    CHECK(r.ok);
    // Count MoE layers placed on CUDA0 (24 GiB) and CUDA1 (12 GiB)
    int moe_g0 = 0, moe_g1 = 0;
    for (int il = 0; il < 6; ++il) {
        const auto it = r.recipe.tensor_devices.find("blk." + std::to_string(il) + ".ffn_gate_exps.weight");
        CHECK(it != r.recipe.tensor_devices.end());
        if (it->second == "CUDA0") { ++moe_g0; }
        if (it->second == "CUDA1") { ++moe_g1; }
    }
    // With de-polluted compute_layers (~1.9 GiB instead of ~9.5 GiB), CUDA0 (24 GiB) easily holds >= 4 Q3_K MoE layers!
    CHECK(moe_g0 >= 4);
    // With physics-based MoE compute_store (~1.29 GiB @ ub=2048), CUDA1 (11.77 GiB free) can hold at most 2 Q3_K layers
    // (2 x 3960 = 7920 MiB), NOT 3 (3 x 3960 = 11880 MiB which would OOM during sched_reserve!).
    CHECK(moe_g1 <= 2);
    // Verify store-only compute overhead on CUDA1 is >= 1000 MiB (not the old 384 MiB cap) when CUDA1 holds MoE weights
    if (moe_g1 > 0 && r.recipe.device_used_bytes.count("CUDA1")) {
        const size_t weights_g1 = (size_t) moe_g1 * 3960ull * 1024 * 1024;
        const size_t used_g1    = r.recipe.device_used_bytes.at("CUDA1");
        CHECK(used_g1 > weights_g1 + 1000ull * 1024 * 1024);
    }
    std::printf("[PASS] test_moe_compute_store_and_depolluted_mem_profile (CUDA0=%d MoE layers, CUDA1=%d MoE layers)\n",
        moe_g0, moe_g1);
}

void test_solve_config_explicit_mode_preservation() {
    const std::string cfg_path = "/tmp/test_qa_explicit_mode.json";
    {
        std::ofstream f(cfg_path);
        f << R"({
            "mode": "min_kld_for_speed",
            "e_gen": 1.2,
            "e_pp": 0.25,
            "target_gen_tps": 42.5,
            "max_kld": 0.35
        })";
    }
    quant_advisor_solve_options opts;
    std::string err;
    CHECK(quant_advisor_load_solve_config(cfg_path, opts, err));
    CHECK(opts.mode == QUANT_ADVISOR_MODE_MIN_KLD_FOR_SPEED);
    CHECK(std::abs(opts.min_gen_tps - 42.5) < 1e-6);
    CHECK(std::abs(opts.max_kld - 0.35) < 1e-6);
    std::remove(cfg_path.c_str());
    std::printf("[PASS] test_solve_config_explicit_mode_preservation\n");
}

} // namespace

int main() {
    test_ladder_and_fallbacks();
    test_imatrix_blending_roundtrip();
    test_offline_solver_domain_weights_and_soft_gates();
    test_glm_loop_exec_count_and_pinning();
    test_ref_logits_binary_roundtrip();
    test_coexistence_constraints_gpu_subset_and_reserves();
    test_window_and_verify_section_partitioning();
    test_inprocess_imatrix_collector_roundtrip();
    test_moe_cross_geometry_interpolation();
    test_mtp_multi_depth_solver();
    test_dynamic_mem_profile_sizing();
    test_unified_per_layer_gpu_cpu_split_and_co_location();
    test_parallel_solve_and_batch_verify_spec();
    test_monotone_negative_delta_cleanup();
    test_non_monotone_dominated_quant_exclusion();
    test_adaptive_bisection_floor_and_q2k();
    test_joint_ffn_two_point_split();
    test_elastic_gpu_exclusion_mainline_and_solve_config();
    test_pooled_byte_cap_bucketing_and_attribution();
    test_moe_compute_store_and_depolluted_mem_profile();
    test_solve_config_explicit_mode_preservation();
    std::printf("All quant-advisor unit tests passed!\n");
    return 0;
}
