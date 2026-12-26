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
#include "quant_probe.h"
#include "quant_solve.h"
#include "schema.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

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
    CHECK(ladder.size() == 11);
    CHECK(quant_advisor_parse_type("q4_k") == GGML_TYPE_Q4_K);
    CHECK(quant_advisor_parse_type("IQ3_S") == GGML_TYPE_IQ3_S);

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

} // namespace

int main() {
    test_ladder_and_fallbacks();
    test_imatrix_blending_roundtrip();
    test_offline_solver_domain_weights_and_soft_gates();
    test_glm_loop_exec_count_and_pinning();
    test_ref_logits_binary_roundtrip();
    std::printf("All quant-advisor unit tests passed!\n");
    return 0;
}
