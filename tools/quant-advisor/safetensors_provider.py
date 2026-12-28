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
  GET_NATIVE <gguf_name> <row0> <nr>\n
    -> <uint32 fmt_id><uint64 data_bytes><uint64 scale_bytes> followed by raw data + scale bytes
       (fmt_id: 0=F32, 1=BF16, 2=F16, 3=MXFP8; data_bytes == 0 indicates error)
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
import mmap
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


_LIBC: Any = None


def _malloc_trim() -> None:
    """Ask glibc to return freed anonymous arena pages to the OS on memory-constrained hosts.
    Skipped on high-RAM (>=512 GiB) hosts where munmap triggers expensive cross-core TLB shootdowns."""
    global _LIBC
    if sys.platform != "linux":
        return
    try:
        from cuda_quant_bridge import _should_drop_page_cache
        if not _should_drop_page_cache():
            return
    except Exception:
        pass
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
    """Advise Linux to drop safetensors pages from OS page cache on memory-constrained hosts
    (skipped automatically on >=512 GiB RAM servers so the whole model stays hot in RAM)."""
    from cuda_quant_bridge import drop_file_page_cache

    drop_file_page_cache(ranges_by_file)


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
        if isinstance(arr, gguf.LazyChunkedTensor):
            parts = []
            for load_chunk in arr._chunks:
                ch = load_chunk()
                if isinstance(ch, torch.Tensor):
                    ch = ch.detach().to(torch.float32).cpu().contiguous().numpy()
                else:
                    ch = np.asarray(ch, dtype=np.float32)
                parts.append(ch)
            out = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
            return np.ascontiguousarray(out, dtype=np.float32)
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

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cuda_quant_bridge import (
        QA_CUDA_SRC_F32,
        QA_CUDA_SRC_FP8_BLOCK128,
        QA_CUDA_SRC_MXFP8,
        NativeSource,
        extract_native_source,
        read_native_rows,
        release_u8_buf,
    )

    # Cache native MXFP8/BF16/F16 descriptors lazily per tensor name
    import gguf
    native_desc_cache: dict[str, NativeSource | None] = {}
    # Streaming row-slice support for gguf.LazyChunkedTensor (e.g. Qwen4 per_layer_token_embd.weight)
    chunked_row_counts: dict[str, list[int]] = {}
    last_chunk_key: tuple[str, int] | None = None
    last_chunk_arr: np.ndarray | None = None

    def _read_lazy_chunked_f32(name: str, lct: Any, row0: int, nr: int) -> np.ndarray:
        nonlocal last_chunk_key, last_chunk_arr
        ne0 = int(lct.shape[-1])
        out = np.empty((nr, ne0), dtype=np.float32)
        counts = chunked_row_counts.setdefault(name, [-1] * len(lct._chunks))
        cur_row = 0
        dst_pos = 0
        want_end = row0 + nr
        for ci, load_chunk in enumerate(lct._chunks):
            c_rows = counts[ci]
            if c_rows >= 0 and cur_row + c_rows <= row0:
                cur_row += c_rows
                continue
            if last_chunk_key == (name, ci) and last_chunk_arr is not None:
                ch = last_chunk_arr
            else:
                last_chunk_arr = None
                last_chunk_key = None
                raw_ch = load_chunk()
                if isinstance(raw_ch, torch.Tensor):
                    ch = raw_ch.detach().to(torch.float32).cpu().contiguous().numpy()
                else:
                    ch = np.ascontiguousarray(raw_ch, dtype=np.float32)
                ch = ch.reshape(-1, ne0)
                counts[ci] = int(ch.shape[0])
                last_chunk_key = (name, ci)
                last_chunk_arr = ch
            c_rows = int(ch.shape[0])
            c_end = cur_row + c_rows
            if c_end > row0 and cur_row < want_end:
                ov0 = max(row0, cur_row)
                ov1 = min(want_end, c_end)
                take = ov1 - ov0
                out[dst_pos : dst_pos + take] = ch[ov0 - cur_row : ov1 - cur_row]
                dst_pos += take
            cur_row = c_end
            if dst_pos >= nr:
                break
        if dst_pos != nr:
            raise RuntimeError(f"LazyChunkedTensor {name}: got {dst_pos} rows, expected {nr}")
        if want_end >= int(np.prod(lct.shape[:-1])):
            last_chunk_arr = None
            last_chunk_key = None
        return out

    def _get_native_desc(name: str, ti_obj: Any) -> NativeSource | None:
        if name not in native_desc_cache:
            if isinstance(ti_obj.tensor, gguf.LazyChunkedTensor):
                native_desc_cache[name] = None
            else:
                native_desc_cache[name] = extract_native_source(ti_obj.tensor, tuple(ti_obj.shape))
        return native_desc_cache[name]

    # Single-tensor cache so consecutive row-slices of the same tensor only materialize once
    cached_name: str | None = None
    cached_f32: np.ndarray | None = None
    # Single-slot async prefetch (native bytes for MXFP8/BF16/F16, or F32 fallback)
    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    prefetch_name: str | None = None
    prefetch_kind: str | None = None  # "f32" or "native"
    prefetch_fut: Future[Any] | None = None
    # Only call malloc_trim for large tensors (>= 256 MiB); never call full gen-2 gc.collect()
    # because lazy_map holds ~600K+ LazyBase nodes and full GC scans take ~3.5s per call!
    TRIM_THRESHOLD_BYTES = 256 * 1024 * 1024

    def _materialize_task(ti_obj: Any) -> np.ndarray:
        with torch.inference_mode():
            return materialize_f32(ti_obj)

    def _materialize_native_task(nsrc: NativeSource) -> tuple[int, np.ndarray, np.ndarray | None]:
        total_rows = int(np.prod(nsrc.shape[:-1])) if len(nsrc.shape) > 1 else 1
        w, s = read_native_rows(nsrc, 0, total_rows)
        return (nsrc.fmt, w, s)

    cached_native_name: str | None = None
    cached_native_val: tuple[int, np.ndarray, np.ndarray | None] | None = None

    def _drop_prefetch() -> None:
        nonlocal prefetch_name, prefetch_kind, prefetch_fut
        if prefetch_fut is not None:
            try:
                res = prefetch_fut.result()
                nbytes = res.nbytes if isinstance(res, np.ndarray) else (res[1].nbytes if isinstance(res, tuple) else 0)
                del res
                if nbytes >= TRIM_THRESHOLD_BYTES:
                    _malloc_trim()
            except Exception:
                pass
            prefetch_fut = None
            prefetch_name = None
            prefetch_kind = None

    stdin_buf = sys.stdin.buffer
    stdout_buf = sys.stdout.buffer
    shm_file: Any = None
    shm_mm: Any = None
    shm_mv: memoryview | None = None
    shm_size: int = 0

    def _close_shm() -> None:
        nonlocal shm_file, shm_mm, shm_mv, shm_size
        if shm_mv is not None:
            shm_mv.release()
            shm_mv = None
        if shm_mm is not None:
            shm_mm.close()
            shm_mm = None
        if shm_file is not None:
            shm_file.close()
            shm_file = None
        shm_size = 0

    def _send_native_payload(fmt_id: int, w_view: Any, s_view: Any) -> None:
        w_len = len(w_view)
        s_len = len(s_view)
        if shm_mv is not None and (w_len + s_len) <= shm_size:
            shm_mv[0:w_len] = w_view
            if s_len:
                shm_mv[w_len : w_len + s_len] = s_view
            _write_all_pipe(struct.pack("<IQQ", fmt_id | 0x80000000, w_len, s_len))
            stdout_buf.flush()
            return
        _write_all_pipe(struct.pack("<IQQ", fmt_id, w_len, s_len))
        _write_all_pipe(w_view)
        if s_len:
            _write_all_pipe(s_view)
        stdout_buf.flush()

    def _write_all_pipe(data: Any) -> None:
        """Write arbitrary-sized buffers safely in <=64 MiB chunks so Linux's 2 GiB write() cap
        can never cause a partial write / pipe deadlock across any Python version."""
        mv = memoryview(data).cast("B")
        total = len(mv)
        off = 0
        CHUNK = 64 * 1024 * 1024
        while off < total:
            end = min(off + CHUNK, total)
            n = stdout_buf.write(mv[off:end])
            if n is None or n <= 0:
                raise BrokenPipeError("short write on safetensors_provider stdout")
            off += n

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
            _close_shm()
            break

        if line.startswith("SHM_ATTACH "):
            parts = line.split()
            ok = False
            if len(parts) == 3:
                try:
                    _close_shm()
                    spath = parts[1]
                    ssz = int(parts[2])
                    shm_file = open(spath, "r+b")
                    shm_mm = mmap.mmap(shm_file.fileno(), ssz)
                    shm_mv = memoryview(shm_mm)
                    shm_size = ssz
                    ok = True
                except Exception as exc:
                    sys.stderr.write(f"safetensors_provider: SHM_ATTACH failed: {exc}\n")
                    _close_shm()
            stdout_buf.write(b"OK\n" if ok else b"ERR\n")
            stdout_buf.flush()
            continue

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
                if (
                    pti is not None
                    and not isinstance(pti.tensor, gguf.LazyChunkedTensor)
                    and pname != cached_name
                    and pname != cached_native_name
                    and pname != prefetch_name
                ):
                    _drop_prefetch()
                    prefetch_name = pname
                    nsrc = _get_native_desc(pname, pti)
                    if nsrc is not None:
                        prefetch_kind = "native"
                        prefetch_fut = prefetch_pool.submit(_materialize_native_task, nsrc)
                    else:
                        prefetch_kind = "f32"
                        prefetch_fut = prefetch_pool.submit(_materialize_task, pti)
            stdout_buf.write(b"OK\n")
            stdout_buf.flush()
            continue

        if line.startswith("GET_NATIVE "):
            parts = line.split()
            if len(parts) != 4:
                sys.stderr.write(f"safetensors_provider: invalid GET_NATIVE command: {line}\n")
                stdout_buf.write(struct.pack("<IQQ", 0, 0, 0))
                stdout_buf.flush()
                continue
            name = parts[1]
            row0 = int(parts[2])
            nr = int(parts[3])
            ti = lazy_map.get(name)
            if ti is None:
                sys.stderr.write(f"safetensors_provider: unknown tensor: {name}\n")
                stdout_buf.write(struct.pack("<IQQ", 0, 0, 0))
                stdout_buf.flush()
                continue
            try:
                nsrc = _get_native_desc(name, ti)
                if nsrc is not None:
                    total_rows = int(np.prod(nsrc.shape[:-1])) if len(nsrc.shape) > 1 else 1
                    elem_bytes = 1 if nsrc.fmt in (QA_CUDA_SRC_MXFP8, QA_CUDA_SRC_FP8_BLOCK128) else 2
                    row_bytes = nsrc.ne0 * elem_bytes
                    if nsrc.fmt == QA_CUDA_SRC_MXFP8:
                        scale_rb = nsrc.ne0 // 32
                    elif nsrc.fmt == QA_CUDA_SRC_FP8_BLOCK128:
                        scale_rb = ((nsrc.ne0 + 127) // 128) * 4
                    else:
                        scale_rb = 0

                    # Use prefetched native buffer if available, else read only the requested [row0, row0+nr) rows directly!
                    if cached_native_name == name and cached_native_val is not None:
                        fmt_id, w_all, s_all = cached_native_val
                        w_view = memoryview(w_all)[row0 * row_bytes : (row0 + nr) * row_bytes]
                        s_view = memoryview(s_all)[row0 * scale_rb : (row0 + nr) * scale_rb] if s_all is not None else b""
                        _send_native_payload(fmt_id, w_view, s_view)
                        if row0 + nr >= total_rows:
                            cur_b = w_all.nbytes
                            del w_view, s_view
                            cached_native_val = None
                            cached_native_name = None
                            release_u8_buf(w_all)
                            release_u8_buf(s_all)
                            del w_all, s_all
                            if cur_b >= TRIM_THRESHOLD_BYTES:
                                _malloc_trim()
                    elif prefetch_name == name and prefetch_kind == "native" and prefetch_fut is not None:
                        cached_native_val = prefetch_fut.result()
                        prefetch_fut = None
                        prefetch_name = None
                        prefetch_kind = None
                        cached_native_name = name
                        fmt_id, w_all, s_all = cached_native_val
                        w_view = memoryview(w_all)[row0 * row_bytes : (row0 + nr) * row_bytes]
                        s_view = memoryview(s_all)[row0 * scale_rb : (row0 + nr) * scale_rb] if s_all is not None else b""
                        _send_native_payload(fmt_id, w_view, s_view)
                        if row0 + nr >= total_rows:
                            cur_b = w_all.nbytes
                            del w_view, s_view
                            cached_native_val = None
                            cached_native_name = None
                            release_u8_buf(w_all)
                            release_u8_buf(s_all)
                            del w_all, s_all
                            if cur_b >= TRIM_THRESHOLD_BYTES:
                                _malloc_trim()
                    else:
                        w_arr, s_arr = read_native_rows(nsrc, row0, nr)
                        w_mv = memoryview(w_arr)
                        s_mv = memoryview(s_arr) if s_arr is not None else b""
                        _send_native_payload(nsrc.fmt, w_mv, s_mv)
                        cur_b = w_arr.nbytes
                        del w_mv, s_mv
                        release_u8_buf(w_arr)
                        release_u8_buf(s_arr)
                        del w_arr, s_arr
                        if cur_b >= TRIM_THRESHOLD_BYTES:
                            _malloc_trim()
                elif isinstance(ti.tensor, gguf.LazyChunkedTensor):
                    # Stream only the requested [row0, row0+nr) slice without loading all shards into RAM!
                    view = _read_lazy_chunked_f32(name, ti.tensor, row0, nr)
                    mv = memoryview(view).cast("B")
                    _send_native_payload(QA_CUDA_SRC_F32, mv, b"")
                    mv.release()
                    del view
                else:
                    # Fallback to F32 materialization (RoPE-permuted, LoRA-merged, non-MXFP8, etc.)
                    if cached_name != name or cached_f32 is None:
                        prev_bytes = cached_f32.nbytes if cached_f32 is not None else 0
                        cached_f32 = None
                        cached_name = None
                        if prev_bytes >= TRIM_THRESHOLD_BYTES:
                            _malloc_trim()
                        if prefetch_name == name and prefetch_kind == "f32" and prefetch_fut is not None:
                            cached_f32 = prefetch_fut.result()
                            prefetch_fut = None
                            prefetch_name = None
                            prefetch_kind = None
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
                        cur_bytes = cached_f32.nbytes
                        del rows_2d, view
                        cached_f32 = None
                        cached_name = None
                        if cur_bytes >= TRIM_THRESHOLD_BYTES:
                            _malloc_trim()
                    _send_native_payload(QA_CUDA_SRC_F32, raw, b"")
            except Exception as exc:
                sys.stderr.write(f"safetensors_provider: error reading native {name}: {exc}\n")
                stdout_buf.write(struct.pack("<IQQ", 0, 0, 0))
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
                if isinstance(ti.tensor, gguf.LazyChunkedTensor):
                    view = _read_lazy_chunked_f32(name, ti.tensor, row0, nr)
                    raw = memoryview(view).cast("B")
                    _write_all_pipe(struct.pack("<Q", len(raw)))
                    _write_all_pipe(raw)
                    stdout_buf.flush()
                    raw.release()
                    del view
                    continue
                if cached_name != name or cached_f32 is None:
                    prev_bytes = cached_f32.nbytes if cached_f32 is not None else 0
                    cached_f32 = None
                    cached_name = None
                    if prev_bytes >= TRIM_THRESHOLD_BYTES:
                        _malloc_trim()
                    if prefetch_name == name and prefetch_kind == "f32" and prefetch_fut is not None:
                        cached_f32 = prefetch_fut.result()
                        prefetch_fut = None
                        prefetch_name = None
                        prefetch_kind = None
                    else:
                        if prefetch_name == name and prefetch_fut is not None:
                            _drop_prefetch()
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
                _write_all_pipe(struct.pack("<Q", len(raw)))
                _write_all_pipe(raw)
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
