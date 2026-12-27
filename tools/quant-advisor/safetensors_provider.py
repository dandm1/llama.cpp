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
  PREFETCH <gguf_name>\n
    -> OK\n (immediately starts materializing <gguf_name> on a background thread)
  QUIT\n
    -> exits 0
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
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


_LIBC: Any = None


def _malloc_trim() -> None:
    """Ask glibc to return freed anonymous arena pages to the OS immediately."""
    global _LIBC
    if sys.platform != "linux":
        return
    if _LIBC is None:
        try:
            _LIBC = ctypes.CDLL("libc.so.6")
        except OSError:
            _LIBC = False
    if _LIBC:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass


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


def _drop_file_page_cache(ranges_by_file: dict[Path, list[tuple[int, int]]]) -> None:
    """Advise Linux to drop safetensors pages from OS page cache right after reading
    so large MXFP8 reads never evict the mmap'd working anchor GGUF."""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    for path, ranges in ranges_by_file.items():
        try:
            fd = os.open(str(path), os.O_RDONLY)
        except OSError:
            continue
        try:
            for off, sz in ranges:
                try:
                    os.posix_fadvise(fd, off, sz, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
        finally:
            os.close(fd)


def _eval_lazy_no_cache(obj: Any, touched_ranges: dict[Path, list[tuple[int, int]]] | None = None) -> Any:
    """Evaluate a gguf.LazyBase tree WITHOUT mutating _t._data or _t._args.

    gguf.LazyBase.to_eager() caches materialized tensors in-place on every node
    in the lazy DAG (`_t._data = ...`, `_t._args = ...`). Because `lazy_map`
    keeps every TensorInfo alive for the lifetime of the provider, calling
    `to_eager()` permanently leaks every materialized tensor and intermediate
    (150+ GiB on 256-expert MXFP8 MoE models). This evaluator uses a transient
    per-call memo dict and clears any shared tuple-split caches on exit.
    """
    import gguf

    memo: dict[int, Any] = {}
    shared_memo: dict[int, list[Any]] = {}

    def _recurse(o: Any) -> Any:
        if isinstance(o, gguf.LazyBase):
            if o._data is not None:
                return o._data
            oid = id(o)
            if oid in memo:
                return memo[oid]
            assert o._func is not None
            # Detect gguf.LazyBase._wrap_fn's shared_args = [args_tuple, None] pattern
            if (
                len(o._args) == 2
                and isinstance(o._args[0], list)
                and len(o._args[0]) == 2
                and isinstance(o._args[1], int)
            ):
                shared = o._args[0]
                sid = id(shared)
                if sid not in shared_memo:
                    eval_inner = _recurse(shared[0])
                    shared_memo[sid] = [eval_inner, shared[1]]
                res = o._func(shared_memo[sid], o._args[1], **o._kwargs)
                memo[oid] = res
                return res
            eval_args = _recurse(o._args)
            res = o._func(*eval_args, **o._kwargs)
            memo[oid] = res
            return res
        if isinstance(o, tuple):
            return tuple(_recurse(x) for x in o)
        if isinstance(o, list):
            return [_recurse(x) for x in o]
        if touched_ranges is not None:
            dr = getattr(o, "data_range", None)
            if dr is not None and hasattr(dr, "filename") and hasattr(dr, "offset") and hasattr(dr, "size"):
                touched_ranges.setdefault(dr.filename, []).append((int(dr.offset), int(dr.size)))
        return o

    try:
        return _recurse(obj)
    finally:
        memo.clear()
        shared_memo.clear()


def materialize_f32(ti: Any) -> np.ndarray:
    import gguf

    touched_ranges: dict[Path, list[tuple[int, int]]] = {}
    arr = ti.tensor
    try:
        if isinstance(arr, gguf.LazyBase):
            arr = _eval_lazy_no_cache(arr, touched_ranges)
        elif hasattr(arr, "to_eager"):
            arr = type(arr).to_eager(arr)
        if isinstance(arr, torch.Tensor):
            t = arr.detach()
            if t.dtype != torch.float32:
                t = t.to(torch.float32)
            if t.device.type != "cpu":
                t = t.cpu()
            arr = t.contiguous().numpy()
            del t
        else:
            arr = np.asarray(arr, dtype=np.float32)
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr, dtype=np.float32)
        return arr
    finally:
        if touched_ranges:
            _drop_file_page_cache(touched_ranges)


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
    # Single-slot async prefetch so the next MoE tensor dequantizes while C++ quantizes the current one
    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    prefetch_name: str | None = None
    prefetch_fut: Future[np.ndarray] | None = None
    # Only call malloc_trim for large tensors (>= 256 MiB); never call full gen-2 gc.collect()
    # because lazy_map holds ~600K+ LazyBase nodes and full GC scans take ~3.5s per call!
    TRIM_THRESHOLD_BYTES = 256 * 1024 * 1024

    def _materialize_task(ti_obj: Any) -> np.ndarray:
        with torch.inference_mode():
            return materialize_f32(ti_obj)

    def _drop_prefetch() -> None:
        nonlocal prefetch_name, prefetch_fut
        if prefetch_fut is not None:
            try:
                arr = prefetch_fut.result()
                nbytes = arr.nbytes
                del arr
                if nbytes >= TRIM_THRESHOLD_BYTES:
                    _malloc_trim()
            except Exception:
                pass
            prefetch_fut = None
            prefetch_name = None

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
            _drop_prefetch()
            prefetch_pool.shutdown(wait=True)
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

        if line.startswith("PREFETCH "):
            parts = line.split()
            if len(parts) == 2:
                pname = parts[1]
                pti = lazy_map.get(pname)
                if pti is not None and pname != cached_name and pname != prefetch_name:
                    _drop_prefetch()
                    prefetch_name = pname
                    prefetch_fut = prefetch_pool.submit(_materialize_task, pti)
            stdout_buf.write(b"OK\n")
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
                    prev_bytes = cached_f32.nbytes if cached_f32 is not None else 0
                    cached_f32 = None
                    cached_name = None
                    if prev_bytes >= TRIM_THRESHOLD_BYTES:
                        _malloc_trim()
                    if prefetch_name == name and prefetch_fut is not None:
                        cached_f32 = prefetch_fut.result()
                        prefetch_fut = None
                        prefetch_name = None
                    else:
                        with torch.inference_mode():
                            cached_f32 = materialize_f32(ti)
                    cached_name = name
                ne0 = int(cached_f32.shape[-1])
                rows_2d = cached_f32.reshape(-1, ne0)
                total_rows = rows_2d.shape[0]
                view = np.ascontiguousarray(rows_2d[row0 : row0 + nr], dtype=np.float32)
                raw = view.tobytes()
                if row0 + nr >= total_rows:
                    # Final slice of this tensor delivered -> free F32 buffer immediately via refcount
                    cur_bytes = cached_f32.nbytes
                    del rows_2d, view
                    cached_f32 = None
                    cached_name = None
                    if cur_bytes >= TRIM_THRESHOLD_BYTES:
                        _malloc_trim()
                stdout_buf.write(struct.pack("<Q", len(raw)))
                stdout_buf.write(raw)
                stdout_buf.flush()
            except Exception as exc:
                sys.stderr.write(f"safetensors_provider: error reading {name}: {exc}\n")
                stdout_buf.write(struct.pack("<Q", 0))
                stdout_buf.flush()
            continue

        sys.stderr.write(f"safetensors_provider: unknown command: {line}\n")

    _drop_prefetch()
    prefetch_pool.shutdown(wait=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
