# GLM-5.4 (`glm-loop`) Upstream Review & Optimization Notes

Notes from reviewing upstream `ggml-org/llama.cpp` commit `29bf7a1b2` (`models : add GLM-5.4 text support (#35707)`), cross-checked against `~/sourcemodels/GLM_54_Q8` (`GlmLoopForConditionalGeneration`, MXFP8 UE8M0, 78 physical layers / 106 looped visits) on `mlpc`.

None of the items below block text-only quantization or inference quality, so they are deferred for a later optimization pass.

---

## 1. High-Impact Speed & VRAM Optimizations (Deferred)

### 1.1 Pass-2 Attention: Full-Context `ggml_concat` & Disabled Sparse FlashAttention
- **Location:** `src/models/glm-dsa.cpp:533-550`
- **What happens today:** On all 28 looped layers (`blk.26..53`) during pass 2 (`second == true`), the graph:
  1. Calls `ggml_concat(ctx0, base, window, 2)` — copying the entire `n_ctx`-long first-pass MLA KV cache (`base`) + the 128-token pass-2 SWA cache (`window`) into a temporary compute buffer **every token, for all 28 layers** (~2.1 GiB/tok extra VRAM traffic at 64K F16 MLA; ~8.4 GiB/tok at 256K).
  2. Passes `n_kv_max = 0` to `build_attn_mha(...)` instead of `top_k->ne[0] + hparams.n_swa` (`2048 + 128 = 2176`). Because `ggml/src/ggml-cuda/fattn.cu:374` bails out when `n_kv_max <= 0`, CUDA's sparse FlashAttention kernel is completely disabled on pass 2 and scans all `n_ctx + swa_size` keys densely.
  3. Bypasses `build_attn()`'s `--kv-offload-dir` host-gather optimization (`src/llama-graph.cpp:3943-3961`), causing pass 2 to copy host-mmap'd KV caches across PCIe on every token.
- **Optimization ideas for later:**
  - Quick win (1 line): pass `top_k->ne[0] + hparams.n_swa` (clamped to `k->ne[2]`) as `n_kv_max` to `build_attn_mha(...)` to re-enable CUDA sparse FlashAttention on pass 2.
  - Bigger win: gather only the `top_k` selected rows from `base` before concatenating with `window` (similar to `gather_host_kv` / `ggml_flash_attn_ext_rows`), eliminating the `O(n_ctx)` copy and restoring `--kv-offload-dir` performance.

### 1.2 Duplicate Full-Context Attention Mask Allocation on Pass 2
- **Location:** `src/models/glm-dsa.cpp:544` vs `src/llama-graph.cpp:3933-3938`
- **What happens today:** Pass 1 reuses `inp_attn_dsa->self_attn_mask_lid.raw` whenever its type matches `self_attn_mask_mla.raw`, explicitly leaving `self_attn_mask_mla.raw` unallocated. Pass 2 hardcodes `inp_attn_dsa->self_attn_mask_mla.raw`, forcing both `[n_kv, n_batch]` masks to be allocated and uploaded every batch.
- **Quick fix for later:** Select `self_attn_mask_lid.raw` when `self_attn_mask_lid.raw->type == self_attn_mask_mla.raw->type`, matching `build_attn()` in `src/llama-graph.cpp:3935-3938`.

### 1.3 `loop_gate_0` / `loop_gate_1` Placed on `LLM_TENSOR_LAYER_OUTPUT`
- **Location:** `src/llama-arch.cpp:1335-1336`
- **What happens today:** Both 12 KB loop gate projections (`loop_gate_0`, `loop_gate_1`, shape `[6144, 1]`) are tagged `LLM_TENSOR_LAYER_OUTPUT`, placing them on `dev_output` (last GPU, or CPU under partial offload) even though they execute at `blk.26` and `blk.53` (`src/models/glm-dsa.cpp:368-375`). On multi-GPU/CPU setups (`mlpc`: 3×3090 + 2×3060 + CPU), this introduces avoidable cross-device transfers mid-forward-pass.
- **Fix for later:** Assign `loop_gate[0]` / `loop_gate[1]` (and their biases) to `dev_layer(loop_start)` (or `dev_layer(loop_end - 1)`).

---

## 2. Numerical / Feature Edge Cases to Keep in Mind

### 2.1 Loop-Gate RMSNorm Epsilon Parity
- **Location:** `src/models/glm-dsa.cpp:371-373`
- **Detail:** Uses `std::numeric_limits<float>::epsilon()` (`1.19e-7`). If the reference PyTorch model invokes `F.rms_norm(x, shape, eps=None)` on raw BF16 tensors without upcasting to FP32 first, PyTorch uses `torch.finfo(bf16).eps` (`7.81e-3`). Impact is tiny (~0.05%–0.4% on the scalar damping gate `beta` at normal `rms ~ 1–5`), but worth a quick parity check against PyTorch reference logits if exact bit-level agreement is ever needed.

### 2.2 MTP (`blk.78`) Explicitly Disabled
- **Location:** `conversion/glm.py:390-391` (`no_mtp = True`, `supports_mtp_export = False`) and `src/models/glm-dsa.cpp:79` (throws if `hparams.n_layer_nextn != 0`).
- **Detail:** `~/sourcemodels/GLM_54_Q8` ships with `num_nextn_predict_layers = 1` (`layers.78.*`). Conversion cleanly strips `layers.78.*` today; speculative MTP drafting will require upstream (or custom) `graph_mtp` support for `LLM_ARCH_GLM_LOOP`.

### 2.3 Virtual Layer Expansion (`78 → 106`) Side Effects
- **Location:** `src/models/glm-dsa.cpp:88`, `src/llama-arch.cpp:1702`, `src/llama-kv-cache-dsa-iswa.cpp:215`
- **Details:**
  - `llama_model_n_layer()` returns **106** (virtual visits) while `llama_model_n_layer_offload()` returns **78** (physical layers).
  - `llama_arch_supports_save()` is `false` (KV cache save/restore to disk disabled).
  - Context shifting is disabled unless `--swa-full` is passed (`kv_dsa` size != `kv_swa` size).
  - `build_cvec(cur, il)` passes `il = 78..105` during pass 2.
  - `load_arch_hparams()` checks `is_indexer_full(0)` but not `is_indexer_full(loop_end)` (safe on GLM-5.4 because layer 54 is `"full"`).

---

## 3. GLM-5.4 Handoff Summary (Ready When Download Completes)

- **Branch:** `quant-advisor` (synced locally at `/home/david/VSCode/llama.cpp` and on `mlpc:~/llamacppfit/llama.cpp`, merged with upstream `9835ebd03` + GLM-5.4 `exec_count`/loop-KV hooks + `loop_gate_*` pinning).
- **Source checkpoint on `mlpc`:** `~/sourcemodels/GLM_54_Q8` (`282` shards, MXFP8 E8M0 `[1, 32]`, verified compatible with `conversion/base.py:dequant_simple` and `GlmLoopModel`).
- **Model layout:** 78 physical layers (0–2 dense, 3–77 MoE `256e × 8`, `hidden=6144`, `ffn_exp=2048`, MLA `kv_lora_rank=512`), looped core `26–53` (`loop_cycles = 2`, `exec_count = 2`).
- **Pre-measured hardware cache on `mlpc`:**
  - `/home/david/llamacppfit/glm54/hardware_mlpc_glm54.json` (and `~/.cache/llama.cpp/fit-advisor-measurements.json`) already has GLM-5.4 `256×8` MoE + new Ampere MMQ speeds:
  - Prefer `q2_K`, `q3_K`, `iq4_xs`, `iq4_nl`, `q4_K`, `q5_K`, `q6_K`, `q8_0` (`iq3_s` is strictly dominated on 3090, 3060, and CPU).
  - Prioritizing the 28 looped core layers (`blk.26–53`) onto the 3× RTX 3090 + 2× RTX 3060 GPUs avoids ~12× CPU slowdown × 2 loop passes.
- **Completed Qwen 3.8 reference run on `mlpc`:**
  - `/home/david/models/Qwen3.8-27B-Poetry-3090.gguf` (20.59 GiB, held-out poetry KLD `0.00376`, 97.12% Top-1, 37.74 tok/s `tg128` / 1,707 tok/s `pp512` on single RTX 3090).
