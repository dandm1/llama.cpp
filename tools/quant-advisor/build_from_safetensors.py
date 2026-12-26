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


def load_ggml_lib(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))
    lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    lib.ggml_row_size.restype = ctypes.c_size_t
    lib.ggml_blck_size.argtypes = [ctypes.c_int]
    lib.ggml_blck_size.restype = ctypes.c_int64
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
    """Drop-in replacement for GGUFWriter's tensor object that quantizes 1 tensor in-flight on tofile()."""

    def __init__(
        self,
        name: str,
        src_lazy: Any,
        shape: tuple[int, ...],
        qtype_id: int,
        ggml_lib: ctypes.CDLL,
        imatrix: np.ndarray | None,
    ) -> None:
        self.name = name
        self.src_lazy = src_lazy
        self.shape = shape
        self.qtype_id = qtype_id
        self.ggml_lib = ggml_lib
        self.imatrix = imatrix

        self.ne0 = int(shape[-1])
        self.n_rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
        self.rows_per_expert = int(shape[-2]) if len(shape) >= 2 else 1
        self.row_bytes = int(ggml_lib.ggml_row_size(qtype_id, self.ne0))
        self.nbytes = self.row_bytes * self.n_rows
        self.dtype = np.dtype(np.uint8)

    def tofile(self, fout: Any) -> None:
        arr = self.src_lazy
        if hasattr(arr, "to_eager"):
            arr = type(arr).to_eager(arr)
        if isinstance(arr, torch.Tensor):
            f32 = arr.detach().to(torch.float32).cpu().numpy()
        else:
            f32 = np.asarray(arr, dtype=np.float32)
        f32 = np.ascontiguousarray(f32.reshape(self.n_rows, self.ne0), dtype=np.float32)

        # Quantize in parallel row slices (ctypes releases the GIL during ggml_quantize_chunk)
        dst = np.empty(self.row_bytes * self.n_rows, dtype=np.uint8)
        n_experts = max(1, self.n_rows // self.rows_per_expert)
        has_imat = self.imatrix is not None and len(self.imatrix) == self.ne0 * n_experts

        n_threads = min(16, max(1, (os.cpu_count() or 4) - 1))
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
            if has_imat:
                im_ptr = ctypes.c_void_p(self.imatrix.ctypes.data + exp * self.ne0 * 4)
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

        dst.tofile(fout)
        self.src_lazy = None
        del f32, dst
        gc.collect()


def resolve_gguf_qtype(name: str) -> tuple[int, Any]:
    import gguf

    key = name.lower()
    if key not in GGML_TYPE_IDS:
        raise ValueError(f"unsupported target ggml_type '{name}'")
    tid = GGML_TYPE_IDS[key]
    qenum = gguf.GGMLQuantizationType(tid)
    return tid, qenum


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--imatrix", type=Path, default=None)
    parser.add_argument("--ggml-lib", type=Path, default=None)
    parser.add_argument("--no-merge-shared", action="store_true")
    parser.add_argument("--lora", type=Path, default=None, help="optional PEFT LoRA adapter dir or adapter_model.safetensors")
    parser.add_argument("--lora-scale", type=float, default=1.0, help="LoRA merge scale multiplier (default: 1.0)")
    parser.add_argument("--default-type", type=str, default="", help="optional fallback type for 2D/3D weights not in recipe")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="build_from_safetensors: %(message)s")
    setup_repo_imports(args.repo_root)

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

    with open(args.recipe, "r", encoding="utf-8") as f:
        recipe = json.load(f)
    tensor_types: dict[str, str] = recipe.get("tensor_types", {})

    imatrix_map = load_imatrix_gguf(args.imatrix) if args.imatrix else {}

    with torch.inference_mode():
        hparams = ModelBase.load_hparams(args.model_dir, is_mistral_format=False)
        arch = get_model_architecture(hparams, ModelType.TEXT)
        model_class = get_model_class(arch, mmproj=False)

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
        model.set_vocab()
        model.set_gguf_parameters()
        model.prepare_tensors()

        # Replace every recipe-targeted tensor with a StreamingQuantizedTensor in-place
        n_replaced = 0
        total_out_bytes = 0
        for shard in model.gguf_writer.tensors:
            for name, ti in shard.items():
                req = tensor_types.get(name)
                if req is None and args.default_type and len(ti.shape) >= 2 and name.endswith(".weight"):
                    if not any(k in name for k in ("_norm", "ssm_conv1d", "ssm_alpha", "ssm_beta", "loop_gate_", "ffn_gate_inp", "exp_probs_b", "enorm", "hnorm")):
                        req = args.default_type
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
                        )
                        ti.dtype = qenum
                        ti.nbytes = sq.nbytes
                        ti.tensor = sq
                        n_replaced += 1
                total_out_bytes += ti.nbytes

        logging.info(
            "Streaming %d custom-quantized tensors to %s (projected size: %.2f GiB)",
            n_replaced,
            args.out,
            total_out_bytes / (1024 ** 3),
        )
        if args.dry_run:
            return 0

        model.gguf_writer.write_header_to_file(path=args.out)
        model.gguf_writer.write_kv_data_to_file()
        model.gguf_writer.write_tensors_to_file(progress=True)
        model.gguf_writer.close()

    logging.info("Done: wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
