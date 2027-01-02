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
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import gc
import hashlib
import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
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
    "mxfp4": 39,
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


def load_imatrix_gguf(
    imatrix_path: Path,
    corpus_weights: dict[str, float] | None = None,
) -> dict[str, np.ndarray]:
    from imatrix_pack import load_imatrix_any

    return load_imatrix_any(imatrix_path, corpus_weights=corpus_weights)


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
        src_raw_dtype: Any = None,
    ) -> None:
        self.name = name
        self.src_lazy = src_lazy
        self.shape = shape
        self.qtype_id = qtype_id
        self.ggml_lib = ggml_lib
        self.imatrix = imatrix
        self.cuda_quant = cuda_quant
        self.src_raw_dtype = src_raw_dtype

        self.ne0 = int(shape[-1])
        self.n_rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
        self.rows_per_expert = int(shape[-2]) if len(shape) >= 2 else 1
        self.row_bytes = int(ggml_lib.ggml_row_size(qtype_id, self.ne0))
        self.nbytes = self.row_bytes * self.n_rows
        self.dtype = np.dtype(np.uint8)

    def prefetch_source(self) -> tuple[str, Any]:
        """Stage 1/2 reader hook: load raw weights from disk into host RAM and drop lazy DAG."""
        from cuda_quant_bridge import (
            extract_native_source,
            read_native_rows,
        )
        from safetensors_provider import is_streamed_bytes, materialize_f32
        import gguf

        if isinstance(self.src_lazy, gguf.LazyChunkedTensor) or is_streamed_bytes(self.src_lazy):
            return ("chunked", None)

        # Unquantized target types (F32 / F16 / BF16)
        if self.qtype_id in (GGML_TYPE_IDS["f32"], GGML_TYPE_IDS["f16"], GGML_TYPE_IDS["bf16"]):
            nsrc = extract_native_source(self.src_lazy, self.shape)
            if nsrc is not None and (
                (self.qtype_id == GGML_TYPE_IDS["f32"] and nsrc.fmt == 0)
                or (self.qtype_id == GGML_TYPE_IDS["bf16"] and nsrc.fmt == 1)
                or (self.qtype_id == GGML_TYPE_IDS["f16"] and nsrc.fmt == 2)
            ):
                w_arr, _ = read_native_rows(nsrc, 0, self.n_rows)
                self.src_lazy = None
                return ("native_raw", w_arr)

        # Native MXFP8 / FP8_BLOCK128 / BF16 / F16 direct pread -> GPU quant fast path
        if self.cuda_quant is not None and self.cuda_quant.supports_type(self.qtype_id):
            nsrc = extract_native_source(self.src_lazy, self.shape)
            if nsrc is not None:
                w_arr, s_arr = read_native_rows(nsrc, 0, self.n_rows)
                self.src_lazy = None
                return ("native_cuda", (nsrc.fmt, w_arr, s_arr))

        # General fallback: materialize FP32 in host RAM
        class _TiWrap:
            def __init__(self, t: Any) -> None:
                self.tensor = t

        f32 = materialize_f32(_TiWrap(self.src_lazy))
        f32 = np.ascontiguousarray(f32.reshape(self.n_rows, self.ne0), dtype=np.float32)
        self.src_lazy = None
        return ("f32", f32)

    def quantize_prepared(self, kind: str, payload: Any) -> tuple[np.ndarray, int]:
        """Stage 2 compute hook: quantize prefetched host buffer via CUDA or 32-thread CPU."""
        from cuda_quant_bridge import QA_CUDA_SRC_F32

        n_experts = max(1, self.n_rows // self.rows_per_expert)
        has_imat = self.imatrix is not None and len(self.imatrix) == self.ne0 * n_experts
        im_arr = self.imatrix if has_imat else None
        im_exp = n_experts if has_imat else 0

        dst = np.empty(self.row_bytes * self.n_rows, dtype=np.uint8)
        freed_bytes = 0

        if kind == "native_raw":
            w_arr = payload
            raw = np.ascontiguousarray(w_arr).view(np.uint8).reshape(-1)
            dst[: len(raw)] = raw
            freed_bytes = int(w_arr.nbytes)
            return dst, freed_bytes

        if kind == "native_cuda":
            fmt, w_arr, s_arr = payload
            freed_bytes = int(w_arr.nbytes)
            used_cuda = self.cuda_quant.quantize_rows(
                self.qtype_id,
                fmt,
                w_arr,
                s_arr,
                dst,
                self.n_rows,
                self.ne0,
                self.rows_per_expert,
                im_arr,
                im_exp,
            )
            if used_cuda:
                return dst, freed_bytes
            raise RuntimeError(f"CUDA native quantize_rows returned False for {self.name} (fmt={fmt})")

        # kind == "f32"
        f32 = payload
        freed_bytes = int(f32.nbytes)
        if self.qtype_id in (GGML_TYPE_IDS["f32"], GGML_TYPE_IDS["f16"], GGML_TYPE_IDS["bf16"]):
            if self.qtype_id == GGML_TYPE_IDS["f32"]:
                raw = f32.view(np.uint8).reshape(-1)
            elif self.qtype_id == GGML_TYPE_IDS["f16"]:
                raw = f32.astype(np.float16).view(np.uint8).reshape(-1)
            else:
                raw = torch.from_numpy(f32).to(torch.bfloat16).view(torch.uint16).numpy().view(np.uint8).reshape(-1)
            dst[: len(raw)] = raw
            return dst, freed_bytes

        used_cuda = False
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

        return dst, freed_bytes

    def quantize_chunk_rows(
        self,
        f32_ch: np.ndarray,
        row_offset: int,
        has_imat: bool,
        im_arr: np.ndarray | None,
        n_experts: int,
    ) -> tuple[np.ndarray, int]:
        from cuda_quant_bridge import QA_CUDA_SRC_F32

        f32_ch = np.ascontiguousarray(f32_ch, dtype=np.float32).reshape(-1, self.ne0)
        c_rows = int(f32_ch.shape[0])
        c_dst = np.empty(self.row_bytes * c_rows, dtype=np.uint8)
        c_done = False

        # Slice matching per-expert imatrix rows when streaming 3D MoE experts one (or more) experts per chunk
        chunk_im: np.ndarray | None = None
        chunk_im_exp = 0
        if has_imat and im_arr is not None:
            if n_experts == 1:
                chunk_im = im_arr
                chunk_im_exp = 1
            elif (row_offset % self.rows_per_expert) == 0 and (c_rows % self.rows_per_expert) == 0:
                e0 = row_offset // self.rows_per_expert
                ne_c = c_rows // self.rows_per_expert
                chunk_im = np.ascontiguousarray(im_arr[e0 * self.ne0 : (e0 + ne_c) * self.ne0], dtype=np.float32)
                chunk_im_exp = ne_c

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
                self.rows_per_expert if chunk_im_exp > 1 else c_rows,
                chunk_im,
                chunk_im_exp,
            )
        if not c_done:
            self.ggml_lib.ggml_quantize_init(self.qtype_id)
            fb_ones = None if chunk_im is not None else np.ones(self.ne0, dtype=np.float32)
            n_threads = min(32, max(1, os.cpu_count() or 16))
            rows_per_job = 128
            jobs: list[tuple[int, int, int]] = []
            step_exp = self.rows_per_expert if chunk_im_exp > 1 else c_rows
            for e_local in range(max(1, c_rows // max(1, step_exp))):
                es = e_local * step_exp
                ee = min(es + step_exp, c_rows)
                for r0 in range(es, ee, rows_per_job):
                    jobs.append((e_local, r0, min(rows_per_job, ee - r0)))

            def _qjob(job: tuple[int, int, int]) -> None:
                e_local, r0, nr = job
                src_ptr = ctypes.c_void_p(f32_ch.ctypes.data + r0 * self.ne0 * 4)
                dst_ptr = ctypes.c_void_p(c_dst.ctypes.data + r0 * self.row_bytes)
                if chunk_im is not None:
                    im_off = (e_local if chunk_im_exp > 1 else 0) * self.ne0 * 4
                    im_ptr = ctypes.c_void_p(chunk_im.ctypes.data + im_off)
                else:
                    im_ptr = ctypes.c_void_p(fb_ones.ctypes.data)  # type: ignore[union-attr]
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
                    for _ in ex.map(_qjob, jobs):
                        pass
            else:
                for j in jobs:
                    _qjob(j)
        return c_dst, c_rows

    def _quantize_chunk_rows_to_file(
        self,
        fout: Any,
        f32_ch: np.ndarray,
        row_offset: int,
        has_imat: bool,
        im_arr: np.ndarray | None,
        n_experts: int,
    ) -> int:
        c_dst, c_rows = self.quantize_chunk_rows(f32_ch, row_offset, has_imat, im_arr, n_experts)
        c_dst.tofile(fout)
        del c_dst
        return c_rows

    def tofile(self, fout: Any) -> None:
        from cuda_quant_bridge import QA_CUDA_SRC_BF16
        from safetensors_provider import decode_streamed_chunk_to_f32, is_streamed_bytes
        import gguf

        n_experts = max(1, self.n_rows // self.rows_per_expert)
        has_imat = self.imatrix is not None and len(self.imatrix) == self.ne0 * n_experts
        im_arr = self.imatrix if has_imat else None

        # Streaming path for DeepSeek-V4.1 _StreamedBytes (366 GiB BF16/F32 Engram OR 269 GiB MXFP4 routed experts):
        # quantize and write one chunk (or expert) at a time with <500 MiB peak RAM.
        if is_streamed_bytes(self.src_lazy):
            written_rows = 0
            for raw_ch in self.src_lazy._chunks():
                # Fast direct BF16 -> CUDA path for Engram chunks when GPU quantizer supports target type
                if (
                    self.src_raw_dtype == gguf.GGMLQuantizationType.BF16
                    and self.cuda_quant is not None
                    and self.cuda_quant.supports_type(self.qtype_id)
                    and n_experts == 1
                ):
                    u8 = np.ascontiguousarray(raw_ch, dtype=np.uint8).reshape(-1)
                    c_rows = int(u8.size // (self.ne0 * 2))
                    c_dst = np.empty(self.row_bytes * c_rows, dtype=np.uint8)
                    ok = self.cuda_quant.quantize_rows(
                        self.qtype_id,
                        QA_CUDA_SRC_BF16,
                        u8,
                        None,
                        c_dst,
                        c_rows,
                        self.ne0,
                        c_rows,
                        im_arr if has_imat else None,
                        1 if has_imat else 0,
                    )
                    if ok:
                        c_dst.tofile(fout)
                        written_rows += c_rows
                        del u8, c_dst
                        continue
                    del c_dst
                f32_ch = decode_streamed_chunk_to_f32(raw_ch, self.src_raw_dtype, self.ne0)
                written_rows += self._quantize_chunk_rows_to_file(fout, f32_ch, written_rows, has_imat, im_arr, n_experts)
                del f32_ch
            if written_rows != self.n_rows:
                raise RuntimeError(f"_StreamedBytes {self.name} wrote {written_rows} rows, expected {self.n_rows}")
            self.src_lazy = None
            return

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
                written_rows += self._quantize_chunk_rows_to_file(fout, f32_ch, written_rows, has_imat, im_arr, n_experts)
                del f32_ch
            if written_rows != self.n_rows:
                raise RuntimeError(f"LazyChunkedTensor wrote {written_rows} rows, expected {self.n_rows}")
            self.src_lazy = None
            return

        kind, payload = self.prefetch_source()
        dst, freed_bytes = self.quantize_prepared(kind, payload)
        del payload
        dst.tofile(fout)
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _upload_shard_to_hf(
    shard_path: Path,
    repo_id: str,
    subdir: str,
    *,
    private: bool = True,
    token: str | None = None,
) -> None:
    from huggingface_hub import HfApi

    token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    path_in_repo = f"{subdir.strip('/')}/{shard_path.name}" if subdir.strip("/") else shard_path.name
    t0 = time.perf_counter()
    sz = shard_path.stat().st_size
    api.upload_file(
        path_or_fileobj=str(shard_path),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {shard_path.name}",
    )
    dt = max(1e-3, time.perf_counter() - t0)
    logging.info(
        "upload_hf: uploaded %s -> %s/%s (%.2f GiB in %.1fs, %.0f MB/s)",
        shard_path.name,
        repo_id,
        path_in_repo,
        sz / (1024 ** 3),
        dt,
        (sz / (1024 * 1024)) / dt,
    )


def write_tensors_pipelined(
    gguf_writer: Any,
    shard_paths: list[Path],
    *,
    shard_mgr: Any = None,
    upload_hf_repo: str = "",
    upload_hf_subdir: str = "",
    upload_hf_private: bool = True,
    on_shard_complete: str = "",
    delete_uploaded_shards: bool = False,
    compute_sha256: bool = False,
    progress_json: bool = False,
) -> list[dict[str, Any]]:
    """3-stage parallel pipeline:
      Stage 1 (Reader Thread): waits on optional SlidingShardManager, prefetches raw weights
         into host RAM (releasing/deleting finished input shards immediately).
      Stage 2 (Main Thread): runs CUDA or 32-thread CPU quantization on prefetched buffers.
      Stage 3 (Writer Thread + Async Shard Uploader): writes quantized bytes to GGUF shards,
         closes each shard immediately upon completion, computes optional SHA-256, and uploads
         (optionally unlinking uploaded shards to keep cloud disk footprint tiny).
    """
    import gguf

    gguf_writer.write_ti_data_to_file()
    assert gguf_writer.fout is not None
    for fout in gguf_writer.fout:
        gguf_writer.write_padding(fout, fout.tell())

    # Flatten (shard_idx, is_last_in_shard, global_idx, name, ti)
    flat_items: list[tuple[int, bool, int, str, Any]] = []
    total_bytes = 0
    g_idx = 0
    for s_idx, shard_dict in enumerate(gguf_writer.tensors):
        items = list(shard_dict.items())
        n_in_shard = len(items)
        for pos, (name, ti) in enumerate(items):
            flat_items.append((s_idx, pos == n_in_shard - 1, g_idx, name, ti))
            total_bytes += int(ti.nbytes)
            g_idx += 1

    total_tensors = len(flat_items)
    n_shards = len(shard_paths)
    t_start = time.perf_counter()

    # Bounded queues keep host RAM bounded (~1-2 large tensors in flight per stage)
    read_q: queue.Queue[Any] = queue.Queue(maxsize=2)
    write_q: queue.Queue[Any] = queue.Queue(maxsize=2)
    stop_event = threading.Event()
    errors: list[BaseException] = []
    err_lock = threading.Lock()

    def record_error(exc: BaseException) -> None:
        with err_lock:
            errors.append(exc)
        stop_event.set()

    # Stage 3b: Async per-shard completion/upload worker (runs in parallel with next shard build!)
    has_shard_hook = bool(upload_hf_repo or on_shard_complete)
    upload_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shard_up") if has_shard_hook else None
    upload_futs: list[Future[None]] = []
    manifest_shards: list[dict[str, Any]] = [
        {"index": i + 1, "total": n_shards, "filename": sp.name, "path": str(sp), "bytes": 0, "sha256": ""}
        for i, sp in enumerate(shard_paths)
    ]

    def _finish_shard_hook(s_idx: int) -> None:
        sp = shard_paths[s_idx]
        sz = sp.stat().st_size if sp.exists() else 0
        sha = _sha256_file(sp) if (compute_sha256 or has_shard_hook) else ""
        manifest_shards[s_idx]["bytes"] = sz
        manifest_shards[s_idx]["sha256"] = sha
        if upload_hf_repo:
            _upload_shard_to_hf(sp, upload_hf_repo, upload_hf_subdir, private=upload_hf_private)
        if on_shard_complete:
            env = dict(os.environ)
            env.update({
                "SHARD_PATH": str(sp),
                "SHARD_NAME": sp.name,
                "SHARD_INDEX": str(s_idx + 1),
                "SHARD_TOTAL": str(n_shards),
                "SHARD_BYTES": str(sz),
                "SHARD_SHA256": sha,
            })
            subprocess.run(on_shard_complete, shell=True, check=True, env=env)
        if delete_uploaded_shards and has_shard_hook:
            try:
                sp.unlink(missing_ok=True)
                logging.info("pipeline: deleted uploaded shard %s to conserve disk", sp.name)
            except OSError as exc:
                logging.warning("pipeline: failed deleting uploaded shard %s: %s", sp.name, exc)

    def _emit_progress(done_tensors: int, written_bytes: int, cur_shard: int, cur_name: str, force: bool = False) -> None:
        if not progress_json:
            return
        now = time.perf_counter()
        if not force and (now - _emit_progress.last_t) < 0.5:  # type: ignore[attr-defined]
            return
        _emit_progress.last_t = now  # type: ignore[attr-defined]
        elapsed = max(1e-3, now - t_start)
        mbps = (written_bytes / (1024 * 1024)) / elapsed
        rem_bytes = max(0, total_bytes - written_bytes)
        eta_s = rem_bytes / max(1.0, written_bytes / elapsed) if written_bytes > 0 else 0.0
        rec: dict[str, Any] = {
            "stage": "quantizing",
            "tensor_idx": done_tensors,
            "tensor_total": total_tensors,
            "tensor_name": cur_name,
            "shard_idx": cur_shard + 1,
            "shard_total": n_shards,
            "written_bytes": written_bytes,
            "total_bytes": total_bytes,
            "pct": round(100.0 * written_bytes / max(1, total_bytes), 2),
            "mb_per_s": round(mbps, 1),
            "elapsed_s": round(elapsed, 1),
            "eta_s": round(eta_s, 1),
        }
        if shard_mgr is not None:
            rec["stream"] = shard_mgr.stats()
        print(f"[BUILD_PROGRESS] {json.dumps(rec)}", flush=True)

    _emit_progress.last_t = 0.0  # type: ignore[attr-defined]

    # Stage 1: Reader/Prefetch Thread
    def reader_worker() -> None:
        try:
            for s_idx, is_last, idx, name, ti in flat_items:
                if stop_event.is_set():
                    break
                if shard_mgr is not None:
                    shard_mgr.wait_for_tensor(idx)

                tensor_obj = ti.tensor
                if isinstance(tensor_obj, StreamingQuantizedTensor):
                    kind, payload = tensor_obj.prefetch_source()
                    if kind == "chunked":
                        # Chunked tensor streams directly in quant/writer; hold release until done
                        read_q.put((s_idx, is_last, idx, name, ti, "direct_stream", tensor_obj, True))
                    else:
                        if shard_mgr is not None:
                            shard_mgr.release_tensor(idx)
                        read_q.put((s_idx, is_last, idx, name, ti, "quant", (tensor_obj, kind, payload), False))
                elif isinstance(tensor_obj, gguf.LazyBase):
                    eager = gguf.LazyNumpyTensor.to_eager(tensor_obj)
                    if shard_mgr is not None:
                        shard_mgr.release_tensor(idx)
                    read_q.put((s_idx, is_last, idx, name, ti, "raw_buf", eager, False))
                elif isinstance(tensor_obj, np.ndarray):
                    if shard_mgr is not None:
                        shard_mgr.release_tensor(idx)
                    read_q.put((s_idx, is_last, idx, name, ti, "raw_buf", tensor_obj, False))
                else:
                    # Custom streaming tensor (e.g. LazyChunkedTensor)
                    read_q.put((s_idx, is_last, idx, name, ti, "direct_stream", tensor_obj, True))
        except BaseException as exc:
            record_error(exc)
        finally:
            while True:
                try:
                    read_q.put(None, timeout=0.2)
                    break
                except queue.Full:
                    if stop_event.is_set():
                        break

    # Stage 3a: Writer Thread
    def writer_worker() -> None:
        bar = None
        if not progress_json:
            try:
                from tqdm import tqdm
                bar = tqdm(desc="Writing (pipelined)", total=total_bytes, unit="byte", unit_scale=True)
            except Exception:
                bar = None
        written_bytes = 0
        done_tensors = 0
        try:
            while True:
                item = write_q.get()
                if item is None:
                    break
                if stop_event.is_set():
                    continue
                s_idx, is_last, idx, name, ti, mode, data_obj, freed_bytes, deferred_release = item
                fout = gguf_writer.fout[s_idx]
                start = fout.tell()
                if mode == "raw_buf":
                    data_obj.tofile(fout)
                else:
                    data_obj.tofile(fout)
                wrote = fout.tell() - start
                if wrote != ti.nbytes:
                    raise ValueError(f"tensor {name!r} wrote {wrote} bytes, expected {ti.nbytes}")
                gguf_writer.write_padding(fout, ti.nbytes)
                ti.tensor = None
                del data_obj

                if deferred_release and shard_mgr is not None:
                    shard_mgr.release_tensor(idx)

                if freed_bytes >= 256 * 1024 * 1024:
                    try:
                        ctypes.CDLL("libc.so.6").malloc_trim(0)
                    except Exception:
                        pass

                written_bytes += int(ti.nbytes)
                done_tensors += 1
                if bar is not None:
                    bar.update(ti.nbytes)
                _emit_progress(done_tensors, written_bytes, s_idx, name, force=(is_last or done_tensors == total_tensors))

                if is_last:
                    fout.flush()
                    fout.close()
                    gguf_writer.fout[s_idx] = None
                    if upload_pool is not None:
                        upload_futs.append(upload_pool.submit(_finish_shard_hook, s_idx))
                    else:
                        sp = shard_paths[s_idx]
                        manifest_shards[s_idx]["bytes"] = sp.stat().st_size if sp.exists() else 0
                        if compute_sha256:
                            manifest_shards[s_idx]["sha256"] = _sha256_file(sp)
        except BaseException as exc:
            record_error(exc)
        finally:
            if bar is not None:
                bar.close()

    r_thread = threading.Thread(target=reader_worker, name="st_reader", daemon=True)
    w_thread = threading.Thread(target=writer_worker, name="gguf_writer", daemon=True)
    r_thread.start()
    w_thread.start()

    # Stage 2: Main thread runs CUDA / CPU quantization
    try:
        while True:
            item = read_q.get()
            if item is None:
                break
            if stop_event.is_set():
                break
            s_idx, is_last, idx, name, ti, mode, obj, deferred_release = item
            if mode == "quant":
                sq_tensor, kind, payload = obj
                dst, freed_bytes = sq_tensor.quantize_prepared(kind, payload)
                del payload
                write_q.put((s_idx, is_last, idx, name, ti, "raw_buf", dst, freed_bytes, deferred_release))
            elif mode == "raw_buf":
                write_q.put((s_idx, is_last, idx, name, ti, "raw_buf", obj, 0, deferred_release))
            else:
                write_q.put((s_idx, is_last, idx, name, ti, "direct_stream", obj, 0, deferred_release))
    except BaseException as exc:
        record_error(exc)
    finally:
        # Drain/signal writer
        while True:
            try:
                write_q.put(None, timeout=0.2)
                break
            except queue.Full:
                if stop_event.is_set():
                    try:
                        write_q.get_nowait()
                    except queue.Empty:
                        pass
        r_thread.join()
        w_thread.join()

        # Close any remaining open shard handles safely
        if gguf_writer.fout is not None:
            for i, f in enumerate(gguf_writer.fout):
                if f is not None:
                    try:
                        f.close()
                    except Exception:
                        pass
                    gguf_writer.fout[i] = None
            gguf_writer.fout = None

        if upload_pool is not None:
            try:
                for fut in upload_futs:
                    fut.result()
            except BaseException as exc:
                record_error(exc)
            finally:
                upload_pool.shutdown(wait=True)

    if errors:
        raise errors[0]

    gguf_writer.state = gguf.WriterState.WEIGHTS
    return manifest_shards


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=None, help="Local HF safetensors directory (required unless --hf-repo is set)")
    parser.add_argument("--hf-repo", type=str, default="", help="Stream safetensors directly from a HuggingFace repo ID using a tiny sliding disk window")
    parser.add_argument("--hf-revision", type=str, default="main", help="HuggingFace revision/branch for --hf-repo")
    parser.add_argument("--hf-work-dir", type=Path, default=None, help="Directory for --hf-repo shards (default: temp dir unless --hf-keep-shards)")
    parser.add_argument("--hf-keep-shards", action="store_true", help="Keep downloaded safetensors shards on disk in --hf-work-dir (reusable as --model-dir; skips already-complete shards on resume)")
    parser.add_argument("--hf-window-shards", type=int, default=3, help="Max input safetensors shards kept on disk concurrently (default: 3)")
    parser.add_argument("--hf-dl-workers", type=int, default=2, help="Parallel HF shard download workers (default: 2)")
    parser.add_argument("--hf-min-speed-mbps", type=float, default=0.0, help="Fast-fail if HF download average drops below this MB/s after 2 shards")
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--recipe", type=Path, default=None, help="optional recipe.json (not required for --skeleton-only or uniform --default-type)")
    parser.add_argument("--out", type=Path, default=None, help="Output GGUF path (required unless --batch-spec is provided)")
    parser.add_argument("--batch-spec", type=Path, default=None, help="JSON list of target specs to build simultaneously off a single tensor stream")
    parser.add_argument("--imatrix", type=Path, default=None, help="GGUF .imatrix, .qimp pack, or dir of *.imatrix")
    parser.add_argument("--corpus-weights", type=str, default="", help="Optional domain weights for .qimp/dir blending (JSON or k=v,k2=v2)")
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
    parser.add_argument("--no-pipeline", action="store_true", help="disable 3-stage async read/quantize/write pipeline")
    parser.add_argument("--no-mtp", action="store_true", help="strip NextN/MTP draft layers from output GGUF")
    parser.add_argument("--keep-mtp", action="store_true", help="retain NextN/MTP draft layers even if recipe.json has use_mtp=false")
    parser.add_argument("--dspark-out", type=Path, default=None, help="Optionally also export DeepSeek-V4/V4.1 DSpark DFLASH draft sidecar GGUF to this path")
    parser.add_argument("--upload-hf-repo", type=str, default="", help="Upload each completed GGUF shard in parallel to this HuggingFace repo")
    parser.add_argument("--upload-hf-subdir", type=str, default="", help="Subdirectory inside --upload-hf-repo for uploaded shards")
    parser.add_argument("--upload-hf-public", action="store_true", help="Create --upload-hf-repo as public (default: private)")
    parser.add_argument("--on-shard-complete", type=str, default="", help="Shell command run asynchronously as each output shard finishes")
    parser.add_argument("--delete-uploaded-shards", action="store_true", help="Delete each output GGUF shard after upload/hook succeeds")
    parser.add_argument("--manifest-out", type=Path, default=None, help="Write JSON manifest with shard sizes and SHA-256 hashes")
    parser.add_argument("--progress-json", action="store_true", help="Emit [BUILD_PROGRESS] JSON lines for UI progress bars")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.model_dir and not args.hf_repo:
        parser.error("Either --model-dir or --hf-repo must be specified")
    if not args.batch_spec and not args.out:
        parser.error("Either --out or --batch-spec must be specified")

    batch_specs: list[dict[str, Any]] | None = None
    if args.batch_spec is not None:
        raw_bs = json.loads(args.batch_spec.read_text(encoding="utf-8"))
        batch_specs = raw_bs["targets"] if isinstance(raw_bs, dict) and "targets" in raw_bs else list(raw_bs)
        if not batch_specs:
            parser.error("--batch-spec must contain at least one target")
        if args.out is None:
            args.out = Path(str(batch_specs[0]["out"])).expanduser()

    logging.basicConfig(level=logging.INFO, format="build_from_safetensors: %(message)s")
    setup_repo_imports(args.repo_root)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    install_tokenizers_backend_compat()

    import gguf
    from conversion import ModelBase, ModelType, get_model_architecture, get_model_class

    tmp_hf_dir: Path | None = None
    model_dir: Path
    if args.hf_repo:
        from hf_shard_stream import prepare_hf_header_stubs

        if args.hf_work_dir is not None:
            work_dir = args.hf_work_dir
            work_dir.mkdir(parents=True, exist_ok=True)
        elif args.hf_keep_shards:
            repo_slug = args.hf_repo.rstrip("/").split("/")[-1] or "model"
            work_dir = args.out.parent / f"{repo_slug}-safetensors"
            work_dir.mkdir(parents=True, exist_ok=True)
        else:
            tmp_hf_dir = Path(tempfile.mkdtemp(prefix="qa_hf_stream_"))
            work_dir = tmp_hf_dir
        model_dir, _ = prepare_hf_header_stubs(
            args.hf_repo,
            work_dir,
            revision=args.hf_revision,
        )
    else:
        assert args.model_dir is not None
        model_dir = args.model_dir

    shard_mgr: Any = None
    try:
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
        recipe_corpus_weights: dict[str, float] | None = None
        if args.recipe is not None:
            with open(args.recipe, "r", encoding="utf-8") as f:
                recipe = json.load(f)
            tensor_types = recipe.get("tensor_types", {})
            if "use_mtp" in recipe:
                recipe_use_mtp = bool(recipe["use_mtp"])
            if isinstance(recipe.get("corpus_weights"), dict):
                recipe_corpus_weights = {str(k): float(v) for k, v in recipe["corpus_weights"].items() if float(v) > 0.0}

        from imatrix_pack import parse_corpus_weights

        eff_corpus_weights = parse_corpus_weights(args.corpus_weights) or recipe_corpus_weights
        imatrix_map = (
            load_imatrix_gguf(args.imatrix, corpus_weights=eff_corpus_weights)
            if (args.imatrix and not args.skeleton_only)
            else {}
        )

        with torch.inference_mode():
            hparams = ModelBase.load_hparams(model_dir, is_mistral_format=False)
            arch = get_model_architecture(hparams, ModelType.TEXT)
            model_class = get_model_class(arch, mmproj=False)

            want_no_mtp = args.no_mtp or (not args.skeleton_only and not args.keep_mtp and recipe_use_mtp is False)
            if batch_specs is not None:
                # Only strip MTP on the master model if EVERY batch target wants MTP stripped
                all_no_mtp = True
                for bsp in batch_specs:
                    b_use_mtp = None
                    if bsp.get("recipe"):
                        try:
                            b_rec = json.loads(Path(str(bsp["recipe"])).expanduser().read_text(encoding="utf-8"))
                            if "use_mtp" in b_rec:
                                b_use_mtp = bool(b_rec["use_mtp"])
                        except Exception:
                            pass
                    t_no_mtp = bool(bsp.get("no_mtp", False)) or (not bool(bsp.get("keep_mtp", False)) and b_use_mtp is False)
                    if not t_no_mtp:
                        all_no_mtp = False
                        break
                want_no_mtp = all_no_mtp
            if want_no_mtp and getattr(model_class, "supports_mtp_export", False):
                logging.info(
                    "Stripping NextN/MTP draft layers from output GGUF (%s)",
                    "--no-mtp" if args.no_mtp else "recipe use_mtp=false; pass --keep-mtp to retain",
                )
                model_class.no_mtp = True

            model = model_class(
                dir_model=model_dir,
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
            if args.hf_repo:
                from hf_shard_stream import patch_local_tensor_range_fallback

                with patch_local_tensor_range_fallback(args.hf_repo, model_dir, revision=args.hf_revision):
                    model.prepare_tensors()
                    model.prepare_metadata(vocab_only=False)
            else:
                model.prepare_tensors()
                model.prepare_metadata(vocab_only=False)

            auto_type: str | None = None
            if args.default_type.lower() == "auto" or args.backbone_type.lower() == "auto":
                auto_type = detect_auto_baseline_type(model)
                logging.info("Auto-detected lossless baseline type from source safetensors: %s", auto_type)
            eff_default_type = auto_type if args.default_type.lower() == "auto" else args.default_type
            eff_backbone_type = auto_type if args.backbone_type.lower() == "auto" else args.backbone_type

            # Multi-recipe single-stream fan-out path (--batch-spec)
            if batch_specs is not None:
                from multi_target_writer import prepare_fanout_target, write_tensors_fanout

                master_items: list[tuple[str, Any]] = []
                for shard in model.gguf_writer.tensors:
                    master_items.extend(shard.items())
                n_layer = int(hparams.get("num_hidden_layers", hparams.get("n_layer", 0)) or 0)
                imatrix_cache: dict[str, dict[str, np.ndarray]] = {}
                fanout_targets = [
                    prepare_fanout_target(
                        spec=bsp,
                        master_writer=model.gguf_writer,
                        master_items=master_items,
                        n_layer=n_layer,
                        ggml_lib=ggml_lib,
                        cuda_quant=cuda_quant,
                        imatrix_path=args.imatrix,
                        imatrix_cache=imatrix_cache,
                        eff_default_type=eff_default_type,
                        eff_backbone_type=eff_backbone_type,
                        dry_run=args.dry_run,
                    )
                    for bsp in batch_specs
                ]
                logging.info(
                    "Fan-out streaming %d master tensors into %d recipes (total projected: %.2f GiB, hf_stream=%s)",
                    len(master_items),
                    len(fanout_targets),
                    sum(t.total_bytes for t in fanout_targets) / (1024 ** 3),
                    bool(args.hf_repo),
                )
                if args.dry_run:
                    return 0

                if args.hf_repo:
                    from hf_shard_stream import SlidingShardManager, collect_lazy_file_deps

                    tensor_deps = [collect_lazy_file_deps(ti.tensor) for _, ti in master_items]
                    shard_mgr = SlidingShardManager(
                        args.hf_repo,
                        model_dir,
                        tensor_deps,
                        revision=args.hf_revision,
                        window_shards=args.hf_window_shards,
                        download_workers=args.hf_dl_workers,
                        min_speed_mbps=args.hf_min_speed_mbps,
                        keep_shards=args.hf_keep_shards,
                    )
                    logging.info(
                        "hf_shard_stream (fanout): tracking %d input shards (window=%d, workers=%d, keep_shards=%s)",
                        shard_mgr.total_shards,
                        args.hf_window_shards,
                        args.hf_dl_workers,
                        args.hf_keep_shards,
                    )

                write_tensors_fanout(
                    master_items,
                    fanout_targets,
                    shard_mgr=shard_mgr,
                    compute_sha256=(args.manifest_out is not None),
                    progress_json=args.progress_json,
                )

                for t in fanout_targets:
                    if t.manifest_out is not None:
                        t.manifest_out.parent.mkdir(parents=True, exist_ok=True)
                        m_obj = {
                            "version": 1,
                            "label": t.label,
                            "out": str(t.out_path),
                            "hf_repo": args.hf_repo or "",
                            "upload_hf_repo": t.upload_hf_repo,
                            "upload_hf_subdir": t.upload_hf_subdir,
                            "total_bytes": sum(s["bytes"] for s in t.manifest_shards),
                            "shards": t.manifest_shards,
                        }
                        t.manifest_out.write_text(json.dumps(m_obj, indent=2), encoding="utf-8")
                        if t.upload_hf_repo:
                            _upload_shard_to_hf(t.manifest_out, t.upload_hf_repo, t.upload_hf_subdir, private=t.upload_hf_private)

                if args.manifest_out is not None:
                    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
                    batch_manifest = {
                        "version": 1,
                        "mode": "fanout",
                        "hf_repo": args.hf_repo or "",
                        "targets": [
                            {
                                "label": t.label,
                                "out": str(t.out_path),
                                "total_bytes": sum(s["bytes"] for s in t.manifest_shards),
                                "shards": t.manifest_shards,
                            }
                            for t in fanout_targets
                        ],
                    }
                    args.manifest_out.write_text(json.dumps(batch_manifest, indent=2), encoding="utf-8")

                logging.info("Done: fan-out wrote %d recipes!", len(fanout_targets))
                return 0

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
                        # Native MXFP4 passthrough: if the source tensor is ALREADY native MXFP4
                        # (e.g. DeepSeek-V4.1 routed experts), keep it bit-exact whenever target is mxfp4
                        # OR would up-quantize above native 4.25 bpw (17B per 32 elems)!
                        if ti.dtype == gguf.GGMLQuantizationType.MXFP4:
                            mxfp4_row_b = int(ggml_lib.ggml_row_size(GGML_TYPE_IDS["mxfp4"], int(ti.shape[-1])))
                            req_row_b = int(ggml_lib.ggml_row_size(qtype_id, int(ti.shape[-1])))
                            if qenum == gguf.GGMLQuantizationType.MXFP4 or req_row_b >= mxfp4_row_b:
                                total_out_bytes += ti.nbytes
                                continue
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
                                src_raw_dtype=ti.dtype,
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
            shard_paths: list[Path] = [args.out]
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
                "Streaming %d custom-quantized tensors to %s (projected size: %.2f GiB, pipeline=%s, hf_stream=%s)",
                n_replaced,
                args.out,
                total_out_bytes / (1024 ** 3),
                not args.no_pipeline,
                bool(args.hf_repo),
            )
            if args.dry_run:
                return 0

            # Initialize SlidingShardManager if streaming directly from HuggingFace
            if args.hf_repo:
                from hf_shard_stream import SlidingShardManager, collect_lazy_file_deps

                tensor_deps: list[set[Path]] = []
                for shard in model.gguf_writer.tensors:
                    for _, ti in shard.items():
                        tensor_deps.append(collect_lazy_file_deps(ti.tensor))
                shard_mgr = SlidingShardManager(
                    args.hf_repo,
                    model_dir,
                    tensor_deps,
                    revision=args.hf_revision,
                    window_shards=args.hf_window_shards,
                    download_workers=args.hf_dl_workers,
                    min_speed_mbps=args.hf_min_speed_mbps,
                    keep_shards=args.hf_keep_shards,
                )
                logging.info(
                    "hf_shard_stream: tracking %d input shards (window=%d, workers=%d, keep_shards=%s)",
                    shard_mgr.total_shards,
                    args.hf_window_shards,
                    args.hf_dl_workers,
                    args.hf_keep_shards,
                )

            args.out.parent.mkdir(parents=True, exist_ok=True)
            model.gguf_writer.write_header_to_file(path=args.out)
            model.gguf_writer.write_kv_data_to_file()

            manifest_shards: list[dict[str, Any]] = []
            if args.no_pipeline and shard_mgr is None and not args.upload_hf_repo and not args.on_shard_complete:
                model.gguf_writer.write_tensors_to_file(progress=True)
                model.gguf_writer.close()
                for idx_s, sp in enumerate(shard_paths, 1):
                    manifest_shards.append({
                        "index": idx_s,
                        "total": len(shard_paths),
                        "filename": sp.name,
                        "path": str(sp),
                        "bytes": sp.stat().st_size if sp.exists() else 0,
                        "sha256": _sha256_file(sp) if args.manifest_out else "",
                    })
            else:
                manifest_shards = write_tensors_pipelined(
                    model.gguf_writer,
                    shard_paths,
                    shard_mgr=shard_mgr,
                    upload_hf_repo=args.upload_hf_repo,
                    upload_hf_subdir=args.upload_hf_subdir,
                    upload_hf_private=not args.upload_hf_public,
                    on_shard_complete=args.on_shard_complete,
                    delete_uploaded_shards=args.delete_uploaded_shards,
                    compute_sha256=args.manifest_out is not None,
                    progress_json=args.progress_json,
                )

            if args.manifest_out is not None:
                args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
                manifest_obj = {
                    "version": 1,
                    "out": str(args.out),
                    "hf_repo": args.hf_repo or "",
                    "upload_hf_repo": args.upload_hf_repo or "",
                    "upload_hf_subdir": args.upload_hf_subdir or "",
                    "total_bytes": sum(s["bytes"] for s in manifest_shards),
                    "shards": manifest_shards,
                }
                args.manifest_out.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
                if args.upload_hf_repo:
                    _upload_shard_to_hf(args.manifest_out, args.upload_hf_repo, args.upload_hf_subdir, private=not args.upload_hf_public)

            # Optional DeepSeek-V4 / V4.1 DSpark DFLASH draft sidecar export (shards 43-45, ~7.9 GiB)
            if args.dspark_out is not None:
                from conversion.deepseek41 import DeepseekV41DSparkModel
                from conversion.deepseek import DeepseekV4DSparkModel

                dspark_cls = DeepseekV41DSparkModel if arch == "DeepseekV41ForCausalLM" else (
                    DeepseekV4DSparkModel if arch == "DeepseekV4ForCausalLM" else None
                )
                if dspark_cls is None:
                    raise ValueError(f"--dspark-out requested, but architecture {arch!r} has no DSpark draft class")
                logging.info("Exporting %s DSpark draft sidecar to %s", arch, args.dspark_out)
                dspark_model = dspark_cls(
                    dir_model=model_dir,
                    ftype=gguf.LlamaFileType.ALL_F32,
                    fname_out=args.dspark_out,
                    is_big_endian=False,
                    use_temp_file=False,
                    eager=False,
                    dry_run=args.dry_run,
                    hparams=hparams,
                )
                if args.hf_repo:
                    from hf_shard_stream import SlidingShardManager, collect_lazy_file_deps, patch_local_tensor_range_fallback

                    with patch_local_tensor_range_fallback(args.hf_repo, model_dir, revision=args.hf_revision):
                        dspark_model.prepare_tensors()
                        dspark_model.prepare_metadata(vocab_only=False)
                else:
                    dspark_model.prepare_tensors()
                    dspark_model.prepare_metadata(vocab_only=False)

                dspark_bytes = sum(ti.nbytes for sh in dspark_model.gguf_writer.tensors for ti in sh.values())
                logging.info("DSpark sidecar ready: %.2f GiB (%d tensors)", dspark_bytes / (1024 ** 3), sum(len(sh) for sh in dspark_model.gguf_writer.tensors))
                if not args.dry_run:
                    dspark_mgr: Any = None
                    try:
                        if args.hf_repo:
                            ds_deps = [
                                collect_lazy_file_deps(ti.tensor)
                                for sh in dspark_model.gguf_writer.tensors
                                for ti in sh.values()
                            ]
                            dspark_mgr = SlidingShardManager(
                                args.hf_repo,
                                model_dir,
                                ds_deps,
                                revision=args.hf_revision,
                                window_shards=args.hf_window_shards,
                                download_workers=args.hf_dl_workers,
                                min_speed_mbps=args.hf_min_speed_mbps,
                                keep_shards=args.hf_keep_shards,
                            )
                            logging.info("hf_shard_stream (DSpark): tracking %d input shards", dspark_mgr.total_shards)
                        args.dspark_out.parent.mkdir(parents=True, exist_ok=True)
                        dspark_model.gguf_writer.write_header_to_file(path=args.dspark_out)
                        dspark_model.gguf_writer.write_kv_data_to_file()
                        write_tensors_pipelined(
                            dspark_model.gguf_writer,
                            [args.dspark_out],
                            shard_mgr=dspark_mgr,
                            compute_sha256=False,
                            progress_json=args.progress_json,
                        )
                    finally:
                        if dspark_mgr is not None:
                            dspark_mgr.close()
                    logging.info("Done: wrote DSpark sidecar %s", args.dspark_out)
    finally:
        if shard_mgr is not None:
            shard_mgr.close()
        if tmp_hf_dir is not None:
            shutil.rmtree(tmp_hf_dir, ignore_errors=True)

    logging.info("Done: wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
