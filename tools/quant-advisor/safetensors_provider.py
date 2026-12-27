#!/usr/bin/env python3
"""Lazy safetensors -> GGUF-layout tensor provider for llama-quant-advisor.

Uses llama.cpp's own `conversion/` ModelBase in lazy mmap mode so every architecture's
exact HF->GGUF transforms (Qwen3.5 V-reorder / shared-input merges, Llama RoPE permute,
MoE expert stacking, MXFP8 block dequant, RMSNorm +1 shifts) are applied identically
with zero intermediate BF16 GGUF written to disk.

Binary stdin/stdout protocol (stderr used for logging):
  LIST\n
    -> JSON line: [{"name": "...", "ne": [ne0, ne1, ne2, ne3], "dtype": "f32"}, ...]\n
  GET <gguf_name> <row0> <nr>\n
    -> 8-byte little-endian uint64 byte_len, followed by byte_len raw float32 bytes
       (byte_len == 0 indicates error; details logged to stderr)
  QUIT\n
    -> exits 0
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


def setup_repo_imports(repo_root: Path) -> None:
    gguf_py = repo_root / "gguf-py"
    if gguf_py.is_dir():
        sys.path.insert(0, str(gguf_py))
    sys.path.insert(0, str(repo_root))


def load_lazy_model(
    dir_model: Path,
    no_merge_shared: bool,
    lora_path: Path | None = None,
    lora_scale: float = 1.0,
) -> dict[str, Any]:
    import gguf
    from conversion import ModelBase, ModelType, get_model_architecture, get_model_class

    with torch.inference_mode():
        hparams = ModelBase.load_hparams(dir_model, is_mistral_format=False)
        arch = get_model_architecture(hparams, ModelType.TEXT)
        model_class = get_model_class(arch, mmproj=False)

        model = model_class(
            dir_model=dir_model,
            ftype=gguf.LlamaFileType.ALL_F32,
            fname_out=dir_model,
            is_big_endian=False,
            use_temp_file=False,
            eager=False,
            dry_run=True,
            hparams=hparams,
        )
        if no_merge_shared and hasattr(model, "_SHARED_INPUT_MERGES"):
            model._SHARED_INPUT_MERGES = ()
        if lora_path is not None:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from lora_merge import attach_lazy_lora

            attach_lazy_lora(model, lora_path, lora_scale=lora_scale)
        model.prepare_tensors()

        lazy_map: dict[str, Any] = {}
        for shard in model.gguf_writer.tensors:
            for name, ti in shard.items():
                lazy_map[name] = ti
        return lazy_map


def materialize_f32(ti: Any) -> np.ndarray:
    arr = ti.tensor
    if hasattr(arr, "to_eager"):
        arr = type(arr).to_eager(arr)
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().to(torch.float32).cpu().numpy()
    else:
        arr = np.asarray(arr, dtype=np.float32)
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
    return arr


def ggml_ne_from_shape(shape: tuple[int, ...]) -> list[int]:
    # GGUF/numpy shape is outermost-first; ggml ne[0..3] is innermost-first
    rev = list(reversed(shape))
    while len(rev) < 4:
        rev.append(1)
    return [int(x) for x in rev[:4]]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--no-merge-shared", action="store_true")
    parser.add_argument("--lora", type=Path, default=None)
    parser.add_argument("--lora-scale", type=float, default=1.0)
    args = parser.parse_args()

    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, format="safetensors_provider: %(message)s")
    setup_repo_imports(args.repo_root)

    lazy_map = load_lazy_model(args.model_dir, args.no_merge_shared, args.lora, args.lora_scale)

    # Single-tensor cache so consecutive row-slices of the same tensor only materialize once
    cached_name: str | None = None
    cached_f32: np.ndarray | None = None

    stdin_buf = sys.stdin.buffer
    stdout_buf = sys.stdout.buffer

    while True:
        raw_line = stdin_buf.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue

        if line == "QUIT":
            break

        if line == "LIST":
            entries = []
            for name, ti in lazy_map.items():
                ne = ggml_ne_from_shape(tuple(ti.shape))
                entries.append({
                    "name": name,
                    "ne": ne,
                    "dtype": "f32",
                })
            payload = (json.dumps(entries) + "\n").encode("utf-8")
            stdout_buf.write(payload)
            stdout_buf.flush()
            continue

        if line.startswith("GET "):
            parts = line.split()
            if len(parts) != 4:
                sys.stderr.write(f"safetensors_provider: invalid GET command: {line}\n")
                stdout_buf.write(struct.pack("<Q", 0))
                stdout_buf.flush()
                continue
            name = parts[1]
            row0 = int(parts[2])
            nr = int(parts[3])
            ti = lazy_map.get(name)
            if ti is None:
                sys.stderr.write(f"safetensors_provider: unknown tensor: {name}\n")
                stdout_buf.write(struct.pack("<Q", 0))
                stdout_buf.flush()
                continue
            try:
                if cached_name != name or cached_f32 is None:
                    cached_f32 = None
                    gc.collect()
                    cached_f32 = materialize_f32(ti)
                    cached_name = name
                ne0 = int(cached_f32.shape[-1])
                rows_2d = cached_f32.reshape(-1, ne0)
                total_rows = rows_2d.shape[0]
                view = np.ascontiguousarray(rows_2d[row0 : row0 + nr], dtype=np.float32)
                raw = view.tobytes()
                if row0 + nr >= total_rows:
                    # Final slice of this tensor delivered -> free F32 buffer immediately to keep RAM low
                    del rows_2d, view
                    cached_f32 = None
                    cached_name = None
                    gc.collect()
                stdout_buf.write(struct.pack("<Q", len(raw)))
                stdout_buf.write(raw)
                stdout_buf.flush()
            except Exception as exc:
                sys.stderr.write(f"safetensors_provider: error reading {name}: {exc}\n")
                stdout_buf.write(struct.pack("<Q", 0))
                stdout_buf.flush()
            continue

        sys.stderr.write(f"safetensors_provider: unknown command: {line}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
