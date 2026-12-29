#!/usr/bin/env python3
"""Direct streaming Safetensors -> Custom-Quantized GGUF builder for llama-quant-advisor.

Reads each tensor lazily through llama.cpp's own `conversion/` ModelBase (preserving all
architecture-specific transforms, MoE stacking, MXFP8 dequantization, and RMSNorm shifts),
quantizes each tensor IN-FLIGHT via ctypes into libggml-base.so (`ggml_quantize_chunk`)
using recipe.json + blended .imatrix, and streams directly to the output .gguf.

Zero intermediate BF16 or Q8_0 GGUF file is ever written to disk.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


# Map ggml_type name -> (ggml_type enum id, gguf.GGMLQuantizationType name)
GGML_TYPE_IDS: dict[str, int] = {
    "f32": 0,
    "f16": 1,
    "q4_0": 2,
    "q4_1": 3,
    "q5_0": 6,
    "q5_1": 7,
    "q8_0": 8,
    "q8_1": 9,
    "q2_k": 10,
    "q3_k": 11,
    "q4_k": 12,
    "q5_k": 13,
    "q6_k": 14,
    "q8_k": 15,
    "iq2_xxs": 16,
    "iq2_xs": 17,
    "iq3_xxs": 18,
    "iq1_s": 19,
    "iq4_nl": 20,
    "iq3_s": 21,
    "iq2_s": 22,
    "iq4_xs": 23,
    "iq1_m": 29,
    "bf16": 30,
}


def setup_repo_imports(repo_root: Path) -> None:
    gguf_py = repo_root / "gguf-py"
    if gguf_py.is_dir():
        sys.path.insert(0, str(gguf_py))
    sys.path.insert(0, str(repo_root))


def install_tokenizers_backend_compat() -> None:
    """Allow transformers 4.x to load transformers 5.x `TokenizersBackend` checkpoints via PreTrainedTokenizerFast."""
    import transformers
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    if hasattr(transformers, "TokenizersBackend"):
        return
    orig_from_pretrained = AutoTokenizer.from_pretrained.__func__

    @classmethod  # type: ignore[misc]
    def _patched_from_pretrained(cls: Any, pretrained_model_name_or_path: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return orig_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs)
        except ValueError as exc:
            if "TokenizersBackend" not in str(exc):
                raise
            p = Path(pretrained_model_name_or_path)
            tok_file = p / "tokenizer.json"
            if not tok_file.is_file():
                raise
            cfg_file = p / "tokenizer_config.json"
            extra: dict[str, Any] = {}
            if cfg_file.is_file():
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                for k in ("eos_token", "pad_token", "bos_token", "unk_token", "clean_up_tokenization_spaces"):
                    if k in cfg and cfg[k] is not None:
                        extra[k] = cfg[k]
            return PreTrainedTokenizerFast(tokenizer_file=str(tok_file), **extra)

    AutoTokenizer.from_pretrained = _patched_from_pretrained


def load_ggml_lib(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))
    lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    lib.ggml_row_size.restype = ctypes.c_size_t
    lib.ggml_blck_size.argtypes = [ctypes.c_int]
    lib.ggml_blck_size.restype = ctypes.c_int64
    lib.ggml_quantize_init.argtypes = [ctypes.c_int]
    lib.ggml_quantize_init.restype = None
    lib.ggml_quantize_chunk.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    return lib


def load_imatrix_gguf(imatrix_path: Path) -> dict[str, np.ndarray]:
    import gguf

    reader = gguf.GGUFReader(str(imatrix_path))
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, np.ndarray] = {}
    for t in reader.tensors:
        name = t.name
        if name.endswith(".in_sum2"):
            sums[name[: -len(".in_sum2")]] = np.asarray(t.data, dtype=np.float32)
        elif name.endswith(".counts"):
            counts[name[: -len(".counts")]] = np.asarray(t.data, dtype=np.float32)

    out: dict[str, np.ndarray] = {}
    for name, s in sums.items():
        c = counts.get(name)
        if c is None:
            continue
        c_flat = c.reshape(-1)
        ncounts = len(c_flat)
        s_flat = s.reshape(ncounts, -1)
        imp = np.ones_like(s_flat, dtype=np.float32)
        for j in range(ncounts):
            if c_flat[j] > 0.0:
                imp[j] = s_flat[j] / c_flat[j]
        out[name] = np.ascontiguousarray(imp.reshape(-1), dtype=np.float32)
    return out


class StreamingQuantizedTensor:
    """Drop-in replacement for GGUFWriter's tensor object that quantizes 1 tensor in-flight on tofile().
    Uses Phase 2/2b native CUDA quantizers (with zero-dequant MXFP8/BF16/F16 fast path) when available,
    falling back seamlessly to 32-thread CPU ggml_quantize_chunk otherwise."""

    def __init__(
        self,
        name: str,
        src_lazy: Any,
        shape: tuple[int, ...],
        qtype_id: int,
        ggml_lib: ctypes.CDLL,
        imatrix: np.ndarray | None,
        cuda_quant: Any = None,
    ) -> None:
        self.name = name
        self.src_lazy = src_lazy
        self.shape = shape
        self.qtype_id = qtype_id
        self.ggml_lib = ggml_lib
        self.imatrix = imatrix
        self.cuda_quant = cuda_quant

        self.ne0 = int(shape[-1])
        self.n_rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
        self.rows_per_expert = int(shape[-2]) if len(shape) >= 2 else 1
        self.row_bytes = int(ggml_lib.ggml_row_size(qtype_id, self.ne0))
        self.nbytes = self.row_bytes * self.n_rows
        self.dtype = np.dtype(np.uint8)

    def tofile(self, fout: Any) -> None:
        from cuda_quant_bridge import (
            QA_CUDA_SRC_F32,
            extract_native_source,
            read_native_rows,
        )
        from safetensors_provider import materialize_f32
        import gguf

        n_experts = max(1, self.n_rows // self.rows_per_expert)
        has_imat = self.imatrix is not None and len(self.imatrix) == self.ne0 * n_experts
        im_arr = self.imatrix if has_imat else None
        im_exp = n_experts if has_imat else 0

        # Streaming path for gguf.LazyChunkedTensor (e.g. Qwen4 per_layer_token_embd.weight):
        # quantize and write one shard chunk at a time so 100+ GB tables never blow host RAM.
        if isinstance(self.src_lazy, gguf.LazyChunkedTensor):
            written_rows = 0
            for load_chunk in self.src_lazy._chunks:
                raw_ch = load_chunk()
                if isinstance(raw_ch, torch.Tensor):
                    f32_ch = raw_ch.detach().to(torch.float32).cpu().contiguous().numpy()
                else:
                    f32_ch = np.ascontiguousarray(raw_ch, dtype=np.float32)
                f32_ch = f32_ch.reshape(-1, self.ne0)
                c_rows = int(f32_ch.shape[0])
                c_dst = np.empty(self.row_bytes * c_rows, dtype=np.uint8)
                c_done = False
                if self.qtype_id in (GGML_TYPE_IDS["f32"], GGML_TYPE_IDS["f16"], GGML_TYPE_IDS["bf16"]):
                    if self.qtype_id == GGML_TYPE_IDS["f32"]:
                        raw = f32_ch.view(np.uint8).reshape(-1)
                    elif self.qtype_id == GGML_TYPE_IDS["f16"]:
                        raw = f32_ch.astype(np.float16).view(np.uint8).reshape(-1)
                    else:
                        raw = torch.from_numpy(f32_ch).to(torch.bfloat16).view(torch.uint16).numpy().view(np.uint8).reshape(-1)
                    c_dst[: len(raw)] = raw
                    c_done = True
                elif self.cuda_quant is not None and self.cuda_quant.supports_type(self.qtype_id):
                    c_done = self.cuda_quant.quantize_rows(
                        self.qtype_id,
                        QA_CUDA_SRC_F32,
                        f32_ch,
                        None,
                        c_dst,
                        c_rows,
                        self.ne0,
                        c_rows,
                        im_arr if n_experts == 1 else None,
                        1 if (has_imat and n_experts == 1) else 0,
                    )
                if not c_done:
                    self.ggml_lib.ggml_quantize_init(self.qtype_id)
                    fb_ones = None if (has_imat and n_experts == 1) else np.ones(self.ne0, dtype=np.float32)
                    im_ptr = ctypes.cast(
                        ctypes.c_void_p((self.imatrix if (has_imat and n_experts == 1 and self.imatrix is not None) else fb_ones).ctypes.data),
                        ctypes.POINTER(ctypes.c_float),
                    )
                    self.ggml_lib.ggml_quantize_chunk(
                        self.qtype_id,
                        ctypes.cast(ctypes.c_void_p(f32_ch.ctypes.data), ctypes.POINTER(ctypes.c_float)),
                        ctypes.c_void_p(c_dst.ctypes.data),
                        0,
                        c_rows,
                        self.ne0,
                        im_ptr,
                    )
                c_dst.tofile(fout)
                written_rows += c_rows
                del f32_ch, c_dst
            if written_rows != self.n_rows:
                raise RuntimeError(f"LazyChunkedTensor wrote {written_rows} rows, expected {self.n_rows}")
            self.src_lazy = None
            return

        dst = np.empty(self.row_bytes * self.n_rows, dtype=np.uint8)

        used_cuda = False
        freed_bytes = 0

        # Fast path 0: unquantized target types (F32 / F16 / BF16) — avoid ggml_quantize_chunk
        if self.qtype_id in (GGML_TYPE_IDS["f32"], GGML_TYPE_IDS["f16"], GGML_TYPE_IDS["bf16"]):
            nsrc = extract_native_source(self.src_lazy, self.shape)
            if nsrc is not None and (
                (self.qtype_id == GGML_TYPE_IDS["f32"] and nsrc.fmt == 0)
                or (self.qtype_id == GGML_TYPE_IDS["bf16"] and nsrc.fmt == 1)
                or (self.qtype_id == GGML_TYPE_IDS["f16"] and nsrc.fmt == 2)
            ):
                w_arr, _ = read_native_rows(nsrc, 0, self.n_rows)
                raw = np.ascontiguousarray(w_arr).view(np.uint8).reshape(-1)
                dst[: len(raw)] = raw
                freed_bytes = w_arr.nbytes
                del w_arr, raw
                used_cuda = True
            else:
                class _TiWrapFloat:
                    def __init__(self, t: Any) -> None:
                        self.tensor = t

                f32 = materialize_f32(_TiWrapFloat(self.src_lazy))
                f32 = np.ascontiguousarray(f32.reshape(self.n_rows, self.ne0), dtype=np.float32)
                freed_bytes = f32.nbytes
                if self.qtype_id == GGML_TYPE_IDS["f32"]:
                    raw = f32.view(np.uint8).reshape(-1)
                elif self.qtype_id == GGML_TYPE_IDS["f16"]:
                    raw = f32.astype(np.float16).view(np.uint8).reshape(-1)
                else:
                    raw = torch.from_numpy(f32).to(torch.bfloat16).view(torch.uint16).numpy().view(np.uint8).reshape(-1)
                dst[: len(raw)] = raw
                del f32, raw
                used_cuda = True

        # Fast path 1 (Phase 2b): Direct MXFP8 / BF16 / F16 pread -> multi-GPU CUDA quantization (zero Python dequant!)
        if not used_cuda and self.cuda_quant is not None and self.cuda_quant.supports_type(self.qtype_id):
            nsrc = extract_native_source(self.src_lazy, self.shape)
            if nsrc is not None:
                w_arr, s_arr = read_native_rows(nsrc, 0, self.n_rows)
                used_cuda = self.cuda_quant.quantize_rows(
                    self.qtype_id,
                    nsrc.fmt,
                    w_arr,
                    s_arr,
                    dst,
                    self.n_rows,
                    self.ne0,
                    self.rows_per_expert,
                    im_arr,
                    im_exp,
                )
                freed_bytes = w_arr.nbytes
                del w_arr, s_arr

        if not used_cuda:
            # Materialize F32 without mutating lazy DAG nodes (and drop safetensors page cache)
            class _TiWrap:
                def __init__(self, t: Any) -> None:
                    self.tensor = t

            f32 = materialize_f32(_TiWrap(self.src_lazy))
            f32 = np.ascontiguousarray(f32.reshape(self.n_rows, self.ne0), dtype=np.float32)
            freed_bytes = f32.nbytes

            # Fast path 2 (Phase 2): F32 -> multi-GPU CUDA quantization
            if self.cuda_quant is not None and self.cuda_quant.supports_type(self.qtype_id):
                used_cuda = self.cuda_quant.quantize_rows(
                    self.qtype_id,
                    QA_CUDA_SRC_F32,
                    f32,
                    None,
                    dst,
                    self.n_rows,
                    self.ne0,
                    self.rows_per_expert,
                    im_arr,
                    im_exp,
                )

            if not used_cuda:
                # Fallback: 32-thread CPU ggml_quantize_chunk (ctypes releases GIL)
                self.ggml_lib.ggml_quantize_init(self.qtype_id)
                fallback_ones = None if has_imat else np.ones(self.ne0, dtype=np.float32)
                n_threads = min(32, max(1, os.cpu_count() or 16))
                rows_per_job = 128
                jobs: list[tuple[int, int, int]] = []
                for exp in range(n_experts):
                    e_start = exp * self.rows_per_expert
                    e_end = min(e_start + self.rows_per_expert, self.n_rows)
                    for r0 in range(e_start, e_end, rows_per_job):
                        jobs.append((exp, r0, min(rows_per_job, e_end - r0)))

                def _quant_job(job: tuple[int, int, int]) -> None:
                    exp, r0, nr = job
                    src_ptr = ctypes.c_void_p(f32.ctypes.data + r0 * self.ne0 * 4)
                    dst_ptr = ctypes.c_void_p(dst.ctypes.data + r0 * self.row_bytes)
                    if has_imat and self.imatrix is not None:
                        im_ptr = ctypes.c_void_p(self.imatrix.ctypes.data + exp * self.ne0 * 4)
                    elif fallback_ones is not None:
                        im_ptr = ctypes.c_void_p(fallback_ones.ctypes.data)
                    else:
                        im_ptr = ctypes.c_void_p(0)
                    self.ggml_lib.ggml_quantize_chunk(
                        self.qtype_id,
                        ctypes.cast(src_ptr, ctypes.POINTER(ctypes.c_float)),
                        dst_ptr,
                        0,
                        nr,
                        self.ne0,
                        ctypes.cast(im_ptr, ctypes.POINTER(ctypes.c_float)),
                    )

                if len(jobs) > 1 and n_threads > 1:
                    with ThreadPoolExecutor(max_workers=n_threads) as ex:
                        for _ in ex.map(_quant_job, jobs):
                            pass
                else:
                    for j in jobs:
                        _quant_job(j)

            del f32

        dst.tofile(fout)
        self.src_lazy = None
        del dst
        if freed_bytes >= 256 * 1024 * 1024:
            try:
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass


def resolve_gguf_qtype(name: str) -> tuple[int, Any]:
    import gguf

    key = name.lower()
    if key not in GGML_TYPE_IDS:
        raise ValueError(f"unsupported target ggml_type '{name}'")
    tid = GGML_TYPE_IDS[key]
    qenum = gguf.GGMLQuantizationType(tid)
    return tid, qenum


def detect_auto_baseline_type(model: Any) -> str:
    """Inspect source safetensors weights to pick lossless baseline type:
    MXFP8/FP8 -> q8_0 (preserves 8-bit dynamic range without doubling memory),
    BF16 -> bf16, F16 -> f16, F32 -> f32."""
    from cuda_quant_bridge import (
        QA_CUDA_SRC_BF16,
        QA_CUDA_SRC_F16,
        QA_CUDA_SRC_F32,
        QA_CUDA_SRC_FP8_BLOCK128,
        QA_CUDA_SRC_MXFP8,
        extract_native_source,
    )

    saw_f32 = False
    for pass_idx in (0, 1):
        for shard in model.gguf_writer.tensors:
            for name, ti in shard.items():
                if len(ti.shape) < 2 or not name.endswith(".weight"):
                    continue
                if min(ti.shape[-2:]) < 512:
                    continue
                if any(k in name for k in ("_norm", "embed", "embd", "output", "lm_head", "ssm_conv", "ssm_beta", "ssm_alpha")):
                    continue
                is_pref = any(k in name for k in ("ffn_down", "ffn_up", "ffn_gate", "attn_output"))
                if (pass_idx == 0 and not is_pref) or (pass_idx == 1 and is_pref):
                    continue
                nsrc = extract_native_source(ti.tensor, tuple(ti.shape))
                if nsrc is not None:
                    if nsrc.fmt in (QA_CUDA_SRC_MXFP8, QA_CUDA_SRC_FP8_BLOCK128):
                        return "q8_0"
                    if nsrc.fmt == QA_CUDA_SRC_BF16:
                        return "bf16"
                    if nsrc.fmt == QA_CUDA_SRC_F16:
                        return "f16"
                    if nsrc.fmt == QA_CUDA_SRC_F32:
                        saw_f32 = True
                        continue
                dt = str(getattr(ti.tensor, "dtype", "")).lower()
                if "f8" in dt or "float8" in dt or "uint8" in dt:
                    return "q8_0"
                if "bfloat16" in dt or "bf16" in dt:
                    return "bf16"
                if "float16" in dt or "f16" in dt:
                    return "f16"
                if "float32" in dt or "f32" in dt:
                    saw_f32 = True
    return "f32" if saw_f32 else "q8_0"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--recipe", type=Path, default=None, help="optional recipe.json (not required for --skeleton-only or uniform --default-type)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--imatrix", type=Path, default=None)
    parser.add_argument("--ggml-lib", type=Path, default=None)
    parser.add_argument("--no-merge-shared", action="store_true")
    parser.add_argument("--lora", type=Path, default=None, help="optional PEFT LoRA adapter dir or adapter_model.safetensors")
    parser.add_argument("--lora-scale", type=float, default=1.0, help="LoRA merge scale multiplier (default: 1.0)")
    parser.add_argument("--default-type", type=str, default="", help="fallback type for 2D/3D weights not in recipe (supports 'auto')")
    parser.add_argument("--backbone-type", type=str, default="", help="fallback type for non-expert 2D weights (supports 'auto')")
    parser.add_argument("--skeleton-only", action="store_true", help="write ~5 MB header+metadata+tensor-info skeleton GGUF with zero tensor payload")
    parser.add_argument("--split-max-gib", type=float, default=0.0, help="if >0, split output GGUF into shards of at most this many GiB")
    parser.add_argument("--spill-dir", type=Path, default=None, help="optional second directory for shards >= --spill-after (symlinked into out dir)")
    parser.add_argument("--spill-after", type=int, default=0, help="1-based shard index starting at which shards are stored in --spill-dir")
    parser.add_argument("--no-cuda", action="store_true", help="disable CUDA quantization accelerator (force CPU)")
    parser.add_argument("--no-mtp", action="store_true", help="strip NextN/MTP draft layers from output GGUF")
    parser.add_argument("--keep-mtp", action="store_true", help="retain NextN/MTP draft layers even if recipe.json has use_mtp=false")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="build_from_safetensors: %(message)s")
    setup_repo_imports(args.repo_root)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    install_tokenizers_backend_compat()

    import gguf
    from conversion import ModelBase, ModelType, get_model_architecture, get_model_class

    lib_path = args.ggml_lib
    if lib_path is None:
        for cand in (
            args.repo_root / "build" / "bin" / "libggml-base.so",
            args.repo_root / "build" / "bin" / "libggml-base.dylib",
        ):
            if cand.is_file():
                lib_path = cand
                break
    if lib_path is None or not lib_path.is_file():
        raise FileNotFoundError("libggml-base shared library not found; pass --ggml-lib")

    ggml_lib = load_ggml_lib(lib_path)

    cuda_quant = None
    if not args.no_cuda and not args.skeleton_only:
        from cuda_quant_bridge import load_cuda_quantizer

        cuda_quant = load_cuda_quantizer(args.repo_root, lib_path)
        if cuda_quant is not None:
            logging.info("CUDA quantization enabled across %d GPU(s) (direct MXFP8/BF16/F16/F32 -> GPU)", cuda_quant.n_gpus)
        else:
            logging.info("CUDA quantizer unavailable; using multi-threaded CPU ggml_quantize_chunk")

    tensor_types: dict[str, str] = {}
    recipe_use_mtp: bool | None = None
    if args.recipe is not None:
        with open(args.recipe, "r", encoding="utf-8") as f:
            recipe = json.load(f)
        tensor_types = recipe.get("tensor_types", {})
        if "use_mtp" in recipe:
            recipe_use_mtp = bool(recipe["use_mtp"])

    imatrix_map = load_imatrix_gguf(args.imatrix) if (args.imatrix and not args.skeleton_only) else {}

    with torch.inference_mode():
        hparams = ModelBase.load_hparams(args.model_dir, is_mistral_format=False)
        arch = get_model_architecture(hparams, ModelType.TEXT)
        model_class = get_model_class(arch, mmproj=False)

        want_no_mtp = args.no_mtp or (not args.skeleton_only and not args.keep_mtp and recipe_use_mtp is False)
        if want_no_mtp and getattr(model_class, "supports_mtp_export", False):
            logging.info(
                "Stripping NextN/MTP draft layers from output GGUF (%s)",
                "--no-mtp" if args.no_mtp else "recipe use_mtp=false; pass --keep-mtp to retain",
            )
            model_class.no_mtp = True

        model = model_class(
            dir_model=args.model_dir,
            ftype=gguf.LlamaFileType.ALL_F32,
            fname_out=args.out,
            is_big_endian=False,
            use_temp_file=False,
            eager=False,
            dry_run=args.dry_run,
            hparams=hparams,
        )
        if args.no_merge_shared and hasattr(model, "_SHARED_INPUT_MERGES"):
            model._SHARED_INPUT_MERGES = ()
        if args.lora is not None:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from lora_merge import attach_lazy_lora

            attach_lazy_lora(model, args.lora, lora_scale=args.lora_scale)
        model.prepare_tensors()
        model.prepare_metadata(vocab_only=False)

        auto_type: str | None = None
        if args.default_type.lower() == "auto" or args.backbone_type.lower() == "auto":
            auto_type = detect_auto_baseline_type(model)
            logging.info("Auto-detected lossless baseline type from source safetensors: %s", auto_type)
        eff_default_type = auto_type if args.default_type.lower() == "auto" else args.default_type
        eff_backbone_type = auto_type if args.backbone_type.lower() == "auto" else args.backbone_type

        # Replace every recipe-targeted tensor with a StreamingQuantizedTensor in-place
        n_replaced = 0
        total_out_bytes = 0
        for shard in model.gguf_writer.tensors:
            for name, ti in shard.items():
                req = tensor_types.get(name)
                if req is None and len(ti.shape) >= 2 and name.endswith(".weight"):
                    if not any(
                        k in name
                        for k in (
                            "_norm",
                            "ssm_conv1d",
                            "ssm_alpha",
                            "ssm_beta",
                            "ssm_f_a",
                            "ssm_f_b",
                            "ssm_g_a",
                            "ssm_g_b",
                            "loop_gate_",
                            "ffn_gate_inp",
                            "exp_probs_b",
                            "enorm",
                            "hnorm",
                            "indexer.",
                            "indexer_compressor",
                            "hc_",
                            "engram_gate",
                            "engram_kv_b",
                            "engram_hc_scale",
                            "altup",
                            "laurel",
                            "per_layer_model_proj",
                        )
                    ):
                        is_routed_exp = "_exps." in name
                        if not is_routed_exp and eff_backbone_type:
                            req = eff_backbone_type
                        elif eff_default_type:
                            req = eff_default_type
                if req is not None:
                    qtype_id, qenum = resolve_gguf_qtype(req)
                    ne0 = int(ti.shape[-1])
                    blck = int(ggml_lib.ggml_blck_size(qtype_id))
                    if blck > 0 and (ne0 % blck) == 0:
                        sq = StreamingQuantizedTensor(
                            name=name,
                            src_lazy=ti.tensor,
                            shape=tuple(ti.shape),
                            qtype_id=qtype_id,
                            ggml_lib=ggml_lib,
                            imatrix=imatrix_map.get(name),
                            cuda_quant=cuda_quant,
                        )
                        ti.dtype = qenum
                        ti.nbytes = sq.nbytes
                        ti.tensor = sq
                        n_replaced += 1
                total_out_bytes += ti.nbytes

        if args.skeleton_only:
            logging.info(
                "Writing metadata-only skeleton GGUF to %s (%d targeted tensors, logical payload: %.2f GiB, 0 bytes tensor data written)",
                args.out,
                n_replaced,
                total_out_bytes / (1024 ** 3),
            )
            if args.dry_run:
                return 0
            args.out.parent.mkdir(parents=True, exist_ok=True)
            model.gguf_writer.write_header_to_file(path=args.out)
            model.gguf_writer.write_kv_data_to_file()
            model.gguf_writer.write_ti_data_to_file()
            for fout in model.gguf_writer.fout or []:
                model.gguf_writer.write_padding(fout, fout.tell())
                fout.flush()
            model.gguf_writer.close()
            logging.info("Done: wrote skeleton %s", args.out)
            return 0

        # Optional re-sharding by actual quantized tensor byte sizes (enables multi-drive split GGUFs!)
        if args.split_max_gib > 0.0:
            max_bytes = int(args.split_max_gib * (1024 ** 3))
            all_items: list[tuple[str, Any]] = []
            for shard in model.gguf_writer.tensors:
                all_items.extend(shard.items())
            new_shards: list[dict[str, Any]] = [{}]
            cur_bytes = 0
            for tname, ti in all_items:
                if new_shards[-1] and cur_bytes + ti.nbytes > max_bytes:
                    new_shards.append({})
                    cur_bytes = 0
                new_shards[-1][tname] = ti
                cur_bytes += ti.nbytes
            model.gguf_writer.tensors = new_shards
            model.gguf_writer.split_max_size = max_bytes
            shard_paths = model.gguf_writer.format_shard_names(args.out)
            logging.info("Split into %d shard(s) (max %.1f GiB/shard):", len(shard_paths), args.split_max_gib)
            for idx_s, (sp, sd) in enumerate(zip(shard_paths, new_shards), 1):
                sb = sum(x.nbytes for x in sd.values()) / (1024 ** 3)
                logging.info("  shard %02d/%02d: %s (%.2f GiB, %d tensors)", idx_s, len(shard_paths), sp.name, sb, len(sd))
            if not args.dry_run and args.spill_dir is not None and args.spill_after > 0:
                args.spill_dir.mkdir(parents=True, exist_ok=True)
                args.out.parent.mkdir(parents=True, exist_ok=True)
                for idx_s, sp in enumerate(shard_paths, 1):
                    if idx_s >= args.spill_after:
                        real_target = args.spill_dir / sp.name
                        if sp.exists() or sp.is_symlink():
                            sp.unlink()
                        sp.symlink_to(real_target)
                        logging.info("  symlinked shard %02d -> %s", idx_s, real_target)

        logging.info(
            "Streaming %d custom-quantized tensors to %s (projected size: %.2f GiB)",
            n_replaced,
            args.out,
            total_out_bytes / (1024 ** 3),
        )
        if args.dry_run:
            return 0

        args.out.parent.mkdir(parents=True, exist_ok=True)
        model.gguf_writer.write_header_to_file(path=args.out)
        model.gguf_writer.write_kv_data_to_file()
        model.gguf_writer.write_tensors_to_file(progress=True)
        model.gguf_writer.close()

    logging.info("Done: wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
