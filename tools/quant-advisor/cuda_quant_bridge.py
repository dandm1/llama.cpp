#!/usr/bin/env python3
"""Shared native-source (MXFP8/BF16/F16) extractor and CUDA quantizer ctypes bridge
for safetensors_provider.py and build_from_safetensors.py (Phase 2b).

Inspects gguf.LazyBase DAGs produced by llama.cpp's conversion/ pipeline to detect
unmodified raw MXFP8 (FP8 E4M3FN + UE8M0 [1,32] block scales), BF16, or F16 tensors
so they can be read straight from safetensors files via pread() and quantized on GPU
without ever materializing a 4x-larger FP32 tensor in Python.

Any tensor with architecture transforms (RoPE permute, LoRA merge, non-1x32 scales,
shared-input concat, etc.) returns None and falls back cleanly to standard lazy F32 eval.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import threading
from typing import Any

import numpy as np
import torch


# Must match qa_cuda_src_fmt in cuda_quantize.h
QA_CUDA_SRC_F32 = 0
QA_CUDA_SRC_BF16 = 1
QA_CUDA_SRC_F16 = 2
QA_CUDA_SRC_MXFP8 = 3
QA_CUDA_SRC_FP8_BLOCK128 = 4
QA_CUDA_SRC_MXFP4 = 5


@dataclass
class DataRangeRef:
    filename: Path
    offset: int
    size: int


@dataclass
class NativeSource:
    fmt: int                                # QA_CUDA_SRC_*
    shape: tuple[int, ...]                  # full GGUF/numpy shape (outermost first)
    rows_per_item: int                      # rows per shard/expert item
    ne0: int                                # row width
    weight_refs: list[DataRangeRef]         # 1 ref (2D) or n_experts refs (3D stacked)
    scale_refs: list[DataRangeRef] | None   # parallel scale refs for MXFP8 or FP8_BLOCK128, else None
    scale_dtype: str = "u8"                 # "u8" (MXFP8 UE8M0) or "f32"/"bf16"/"f16" (FP8 block128)
    scale_cols: int = 0                     # raw columns in each scale tensor
    scale_block_r: int = 1                  # row repeat factor for FP8 block scales (e.g. 128)


_SHOULD_DROP_PAGE_CACHE: bool | None = None


def _should_drop_page_cache() -> bool:
    """Keep safetensors hot in Linux page cache on high-RAM hosts (>=512 GiB total and
    >=256 GiB available, e.g. H200 pods with 1.9 TiB RAM) so repeated model loads read at
    RAM speed (~30 GB/s). Always drop on <=256 GiB workstations like mlpc to protect mmap."""
    global _SHOULD_DROP_PAGE_CACHE
    env = os.environ.get("QA_KEEP_PAGE_CACHE", "").strip()
    if env == "1":
        return False
    if env == "0":
        return True
    if _SHOULD_DROP_PAGE_CACHE is not None:
        return _SHOULD_DROP_PAGE_CACHE
    try:
        mem_total_kb = 0
        mem_avail_kb = 0
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    mem_avail_kb = int(line.split()[1])
        # High-RAM host: keep page cache as long as >=256 GiB remains available
        if mem_total_kb >= 512 * 1024 * 1024:
            return mem_avail_kb < 256 * 1024 * 1024
        _SHOULD_DROP_PAGE_CACHE = True
        return True
    except OSError:
        _SHOULD_DROP_PAGE_CACHE = True
        return True


def drop_file_page_cache(ranges_by_file: dict[Path, list[tuple[int, int]]]) -> None:
    """Advise Linux to drop safetensors pages from OS page cache on memory-constrained hosts."""
    if not _should_drop_page_cache():
        return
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


def _func_name(node: Any) -> str:
    fn = getattr(node, "_func", None)
    if fn is None:
        return ""
    return getattr(fn, "__qualname__", "") or getattr(fn, "__name__", "") or repr(fn)


def _get_local_tensor_ref(obj: Any) -> tuple[DataRangeRef, tuple[int, ...], Any] | None:
    dr = getattr(obj, "data_range", None)
    if dr is None or not hasattr(dr, "filename") or not hasattr(dr, "offset") or not hasattr(dr, "size"):
        return None
    shape = getattr(obj, "shape", None)
    dtype = getattr(obj, "dtype", None)
    if shape is None or dtype is None:
        return None
    return (
        DataRangeRef(Path(dr.filename), int(dr.offset), int(dr.size)),
        tuple(int(x) for x in shape),
        dtype,
    )


def _peel_from_local_tensor(node: Any) -> tuple[DataRangeRef, tuple[int, ...], Any] | None:
    import gguf

    if isinstance(node, gguf.LazyBase):
        fname = _func_name(node)
        if "from_local_tensor" in fname and isinstance(node._args, (tuple, list)) and len(node._args) == 1:
            return _get_local_tensor_ref(node._args[0])
        return None
    return _get_local_tensor_ref(node)


def _peel_to_float(node: Any) -> Any:
    """Peel a single `.float()` / `.to(torch.float32)` LazyBase wrapper if present."""
    import gguf

    if not isinstance(node, gguf.LazyBase):
        return node
    fname = _func_name(node)
    if "__getattr__" in fname and isinstance(node._args, (tuple, list)) and len(node._args) >= 1:
        # LazyTorchTensor.float() has args=(inner,) or .to(torch.float32) has args=(inner, torch.float32)
        if len(node._args) == 1 or (len(node._args) == 2 and node._args[1] == torch.float32):
            return node._args[0]
    return node


def _collect_local_tensors_and_ops(node: Any, leaves: list[tuple[DataRangeRef, tuple[int, ...], Any]], ops: set[str], depth: int = 0) -> bool:
    import gguf

    if depth > 24:
        return False
    if isinstance(node, gguf.LazyBase):
        if node._data is not None:
            return False
        fname = _func_name(node)
        ops.add(fname)
        # Look for exp2 in kwargs or closure/args if called via __getattr__
        if "exp2" in fname:
            ops.add("exp2")
        if hasattr(node._func, "__closure__") and node._func.__closure__:
            for cell in node._func.__closure__:
                try:
                    val = cell.cell_contents
                    if isinstance(val, str):
                        ops.add(val)
                except ValueError:
                    pass
        if isinstance(node._args, (tuple, list)):
            for a in node._args:
                if not _collect_local_tensors_and_ops(a, leaves, ops, depth + 1):
                    return False
        return True
    if isinstance(node, (tuple, list)):
        for x in node:
            if not _collect_local_tensors_and_ops(x, leaves, ops, depth + 1):
                return False
        return True
    ref = _get_local_tensor_ref(node)
    if ref is not None:
        leaves.append(ref)
    return True


_DTYPE_STR_ALIASES: dict[Any, str] = {
    "F8_E4M3": "fp8_e4m3",
    "U8": "u8",
    "F8_E8M0": "u8",
    "BF16": "bf16",
    "F16": "f16",
    "F32": "f32",
    torch.float8_e4m3fn: "fp8_e4m3",
    torch.uint8: "u8",
    torch.bfloat16: "bf16",
    torch.float16: "f16",
    torch.float32: "f32",
}


def _norm_dtype(dt: Any) -> str:
    return _DTYPE_STR_ALIASES.get(dt, str(dt))


def _match_mxfp8_mul(node: Any) -> tuple[DataRangeRef, DataRangeRef, int, int] | None:
    """Match conversion/base.py:dequant_simple(fp8_e4m3fn, uint8_e8m0, block_size=(1, 32))."""
    import gguf

    if not isinstance(node, gguf.LazyBase):
        return None
    if "__mul__" not in _func_name(node):
        return None
    if not isinstance(node._args, (tuple, list)) or len(node._args) != 2:
        return None

    lhs_inner = _peel_to_float(node._args[0])
    w_info = _peel_from_local_tensor(lhs_inner)
    if w_info is None:
        return None
    w_ref, w_shape, w_dtype = w_info
    if _norm_dtype(w_dtype) != "fp8_e4m3" or len(w_shape) != 2:
        return None
    rows, cols = w_shape
    if cols <= 0 or (cols % 32) != 0 or w_ref.size != rows * cols:
        return None

    # Validate RHS scale subtree: must have exactly 1 LocalTensor leaf of uint8/F8_E8M0 shape (rows, cols//32)
    # and must apply exp2 (UE8M0) without any extra tensor operands (e.g. LoRA).
    leaves: list[tuple[DataRangeRef, tuple[int, ...], Any]] = []
    ops: set[str] = set()
    if not _collect_local_tensors_and_ops(node._args[1], leaves, ops):
        return None
    if len(leaves) != 1 or "exp2" not in ops:
        return None
    s_ref, s_shape, s_dtype = leaves[0]
    if _norm_dtype(s_dtype) != "u8" or s_shape != (rows, cols // 32) or s_ref.size != rows * (cols // 32):
        return None
    return (w_ref, s_ref, rows, cols)


def _match_fp8_block128_mul(node: Any) -> tuple[DataRangeRef, DataRangeRef, int, int, str, int, int] | None:
    """Match conversion/base.py:dequant_simple(fp8_e4m3fn, f32/bf16/f16 scale, block_size=(R, 128))."""
    import gguf

    if not isinstance(node, gguf.LazyBase):
        return None
    if "__mul__" not in _func_name(node):
        return None
    if not isinstance(node._args, (tuple, list)) or len(node._args) != 2:
        return None

    lhs_inner = _peel_to_float(node._args[0])
    w_info = _peel_from_local_tensor(lhs_inner)
    if w_info is None:
        return None
    w_ref, w_shape, w_dtype = w_info
    if _norm_dtype(w_dtype) != "fp8_e4m3" or len(w_shape) != 2:
        return None
    rows, cols = w_shape
    if rows <= 0 or cols <= 0 or w_ref.size != rows * cols:
        return None

    leaves: list[tuple[DataRangeRef, tuple[int, ...], Any]] = []
    ops: set[str] = set()
    if not _collect_local_tensors_and_ops(node._args[1], leaves, ops):
        return None
    if len(leaves) != 1 or "exp2" in ops:
        return None
    s_ref, s_shape, s_dtype = leaves[0]
    sdt = _norm_dtype(s_dtype)
    if sdt not in ("f32", "bf16", "f16"):
        return None
    s_elem_b = 4 if sdt == "f32" else 2

    # Accept 2D (sr, sc), ModelOpt 4D (sr, 1, sc, 1), 1D per-row (rows,) or scalar (1,)/()
    if len(s_shape) == 4 and s_shape[1] == 1 and s_shape[3] == 1:
        sr, sc = s_shape[0], s_shape[2]
    elif len(s_shape) == 2:
        sr, sc = s_shape
    elif len(s_shape) == 1 and s_shape[0] in (1, rows):
        sr, sc = s_shape[0], 1
    elif len(s_shape) == 0:
        sr, sc = 1, 1
    else:
        return None
    if sr <= 0 or sc <= 0 or s_ref.size != sr * sc * s_elem_b:
        return None

    n_sc128 = (cols + 127) // 128
    if sc != n_sc128 and sc != 1:
        return None
    if sr > rows:
        return None
    block_r = (rows + sr - 1) // sr
    if (rows + block_r - 1) // block_r != sr:
        return None
    return (w_ref, s_ref, rows, cols, sdt, sc, block_r)


def _match_fp8_block128_mul_3d(node: Any) -> NativeSource | None:
    """Match pre-stacked 3D FP8 tensors (e.g. Mistral-Small-4-119B-2602 where merge_expert=False):
    weight (E, R, C) fp8_e4m3fn * scale (E, sr, sc) | (E, 1, 1) | (E,) | (1,) | () f32/bf16/f16."""
    import gguf

    if not isinstance(node, gguf.LazyBase):
        return None
    if "__mul__" not in _func_name(node):
        return None
    if not isinstance(node._args, (tuple, list)) or len(node._args) != 2:
        return None

    lhs_inner = _peel_to_float(node._args[0])
    w_info = _peel_from_local_tensor(lhs_inner)
    if w_info is None:
        return None
    w_ref, w_shape, w_dtype = w_info
    if _norm_dtype(w_dtype) != "fp8_e4m3" or len(w_shape) != 3:
        return None
    n_exp, rows, cols = w_shape
    if n_exp <= 0 or rows <= 0 or cols <= 0 or w_ref.size != n_exp * rows * cols:
        return None

    leaves: list[tuple[DataRangeRef, tuple[int, ...], Any]] = []
    ops: set[str] = set()
    if not _collect_local_tensors_and_ops(node._args[1], leaves, ops):
        return None
    if len(leaves) != 1 or "exp2" in ops:
        return None
    s_ref, s_shape, s_dtype = leaves[0]
    sdt = _norm_dtype(s_dtype)
    if sdt not in ("f32", "bf16", "f16"):
        return None
    s_elem_b = 4 if sdt == "f32" else 2

    per_tensor_scalar = False
    if len(s_shape) == 3 and s_shape[0] == n_exp:
        sr, sc = s_shape[1], s_shape[2]
    elif len(s_shape) == 1 and s_shape[0] == n_exp:
        sr, sc = 1, 1
    elif (len(s_shape) == 1 and s_shape[0] == 1) or len(s_shape) == 0:
        sr, sc = 1, 1
        per_tensor_scalar = True
    else:
        return None

    expected_s_bytes = (1 if per_tensor_scalar else n_exp) * sr * sc * s_elem_b
    if sr <= 0 or sc <= 0 or s_ref.size != expected_s_bytes:
        return None

    n_sc128 = (cols + 127) // 128
    if sc != n_sc128 and sc != 1:
        return None
    if sr > rows:
        return None
    block_r = (rows + sr - 1) // sr
    if (rows + block_r - 1) // block_r != sr:
        return None

    exp_w_bytes = rows * cols
    exp_s_bytes = sr * sc * s_elem_b
    w_refs = [DataRangeRef(w_ref.filename, w_ref.offset + e * exp_w_bytes, exp_w_bytes) for e in range(n_exp)]
    if per_tensor_scalar:
        s_refs = [DataRangeRef(s_ref.filename, s_ref.offset, exp_s_bytes) for _ in range(n_exp)]
    else:
        s_refs = [DataRangeRef(s_ref.filename, s_ref.offset + e * exp_s_bytes, exp_s_bytes) for e in range(n_exp)]
    return NativeSource(
        fmt=QA_CUDA_SRC_FP8_BLOCK128,
        shape=(n_exp, rows, cols),
        rows_per_item=rows,
        ne0=cols,
        weight_refs=w_refs,
        scale_refs=s_refs,
        scale_dtype=sdt,
        scale_cols=sc,
        scale_block_r=block_r,
    )


def extract_native_source(lazy_tensor: Any, expected_shape: tuple[int, ...]) -> NativeSource | None:
    """Attempt to extract a zero-dequant NativeSource (MXFP8/FP8_BLOCK128/BF16/F16) from a GGUF LazyBase tensor."""
    import gguf

    # Case 0: Unscaled raw BF16/F16 gguf.LazyChunkedTensor shards (e.g. Qwen4 per_layer_token_embd.weight)
    if isinstance(lazy_tensor, gguf.LazyChunkedTensor):
        if lazy_tensor._qtype is None and not lazy_tensor._byteswap and len(lazy_tensor._chunks) > 0 and len(expected_shape) == 2:
            w_refs: list[DataRangeRef] = []
            r_per: int | None = None
            ne0_ch: int | None = None
            fmt_ch: int | None = None
            ok = True
            for fn_ch in lazy_tensor._chunks:
                cl = getattr(fn_ch, "__closure__", None)
                fn_name = getattr(fn_ch, "__qualname__", "")
                if not cl or "_load_ple_shard" not in fn_name:
                    ok = False
                    break
                shard_name: str | None = None
                keep_fp8 = True
                model_obj: Any = None
                for cell in cl:
                    val = cell.cell_contents
                    if isinstance(val, bool):
                        keep_fp8 = val
                    elif isinstance(val, str):
                        shard_name = val
                    elif hasattr(val, "model_tensors") and hasattr(val, "_ple_scale"):
                        model_obj = val
                if keep_fp8 or shard_name is None or model_obj is None or getattr(model_obj, "_ple_scale", None) is not None:
                    ok = False
                    break
                gen = model_obj.model_tensors.get(shard_name)
                if gen is None:
                    ok = False
                    break
                leaf = _peel_from_local_tensor(_peel_to_float(gen()))
                if leaf is None:
                    ok = False
                    break
                ref, lshape, ldtype = leaf
                dt_n = _norm_dtype(ldtype)
                if dt_n not in ("bf16", "f16") or len(lshape) != 2:
                    ok = False
                    break
                c_fmt = QA_CUDA_SRC_BF16 if dt_n == "bf16" else QA_CUDA_SRC_F16
                cr, cc = int(lshape[0]), int(lshape[1])
                if ref.size != cr * cc * 2:
                    ok = False
                    break
                if r_per is None:
                    r_per, ne0_ch, fmt_ch = cr, cc, c_fmt
                elif cr != r_per or cc != ne0_ch or c_fmt != fmt_ch:
                    ok = False
                    break
                w_refs.append(ref)
            if ok and r_per is not None and ne0_ch is not None and fmt_ch is not None:
                if tuple(expected_shape) == (len(w_refs) * r_per, ne0_ch):
                    return NativeSource(fmt_ch, tuple(expected_shape), r_per, ne0_ch, w_refs, None)
        return None

    if not isinstance(lazy_tensor, gguf.LazyBase):
        return None

    node = lazy_tensor
    # Peel outer LazyNumpyTensor.astype(f32) and LazyTorchTensor.numpy()
    for _ in range(4):
        if not isinstance(node, gguf.LazyBase):
            break
        fn = _func_name(node)
        if ("LazyNumpyTensor.astype" in fn or "LazyTorchTensor.numpy" in fn) and isinstance(node._args, (tuple, list)) and len(node._args) >= 1:
            node = node._args[0]
        else:
            break

    if not isinstance(node, gguf.LazyBase):
        return None

    # Case 1: Stacked 3D MXFP8 or FP8_BLOCK128 MoE tensor (`torch.stack([dequant_simple(...), ...], dim=0)`)
    fn = _func_name(node)
    if "stack" in fn and isinstance(node._args, (tuple, list)) and len(node._args) == 1:
        dim = node._kwargs.get("dim", 0) if isinstance(node._kwargs, dict) else 0
        items = node._args[0]
        if dim == 0 and isinstance(items, (list, tuple)) and len(items) > 0:
            # 1a: MXFP8
            w_refs: list[DataRangeRef] = []
            s_refs: list[DataRangeRef] = []
            r_exp: int | None = None
            ne0: int | None = None
            ok = True
            for it in items:
                m = _match_mxfp8_mul(it)
                if m is None:
                    ok = False
                    break
                wr, sr, r, c = m
                if r_exp is None:
                    r_exp, ne0 = r, c
                elif r != r_exp or c != ne0:
                    ok = False
                    break
                w_refs.append(wr)
                s_refs.append(sr)
            if ok and r_exp is not None and ne0 is not None and tuple(expected_shape) == (len(items), r_exp, ne0):
                return NativeSource(
                    fmt=QA_CUDA_SRC_MXFP8,
                    shape=tuple(expected_shape),
                    rows_per_item=r_exp,
                    ne0=ne0,
                    weight_refs=w_refs,
                    scale_refs=s_refs,
                )

            # 1b: FP8 blockwise (128-col F32/BF16/F16 scales, e.g. GLM-5.2-FP8 / DeepSeek-V3)
            w_refs = []
            s_refs = []
            r_exp = None
            ne0 = None
            s_dt: str | None = None
            s_cols: int | None = None
            s_br: int | None = None
            ok = True
            for it in items:
                mb = _match_fp8_block128_mul(it)
                if mb is None:
                    ok = False
                    break
                wr, sr, r, c, dt, sc, br = mb
                if r_exp is None:
                    r_exp, ne0, s_dt, s_cols, s_br = r, c, dt, sc, br
                elif r != r_exp or c != ne0 or dt != s_dt or sc != s_cols or br != s_br:
                    ok = False
                    break
                w_refs.append(wr)
                s_refs.append(sr)
            if ok and r_exp is not None and ne0 is not None and s_dt is not None and s_cols is not None and s_br is not None:
                if tuple(expected_shape) == (len(items), r_exp, ne0):
                    return NativeSource(
                        fmt=QA_CUDA_SRC_FP8_BLOCK128,
                        shape=tuple(expected_shape),
                        rows_per_item=r_exp,
                        ne0=ne0,
                        weight_refs=w_refs,
                        scale_refs=s_refs,
                        scale_dtype=s_dt,
                        scale_cols=s_cols,
                        scale_block_r=s_br,
                    )

    # Case 2: Single 2D MXFP8 or FP8_BLOCK128 tensor
    m = _match_mxfp8_mul(node)
    if m is not None:
        wr, sr, r, c = m
        if tuple(expected_shape) == (r, c):
            return NativeSource(
                fmt=QA_CUDA_SRC_MXFP8,
                shape=tuple(expected_shape),
                rows_per_item=r,
                ne0=c,
                weight_refs=[wr],
                scale_refs=[sr],
            )
    mb = _match_fp8_block128_mul(node)
    if mb is not None:
        wr, sr, r, c, dt, sc, br = mb
        if tuple(expected_shape) == (r, c):
            return NativeSource(
                fmt=QA_CUDA_SRC_FP8_BLOCK128,
                shape=tuple(expected_shape),
                rows_per_item=r,
                ne0=c,
                weight_refs=[wr],
                scale_refs=[sr],
                scale_dtype=dt,
                scale_cols=sc,
                scale_block_r=br,
            )

    # Case 2b: Pre-stacked 3D FP8 tensor (e.g. Mistral-Small-4-119B-2602)
    ns3 = _match_fp8_block128_mul_3d(node)
    if ns3 is not None and tuple(expected_shape) == tuple(ns3.shape):
        return ns3

    # Case 3: Direct unmodified BF16 / F16 leaf tensor
    inner = _peel_to_float(node)
    leaf = _peel_from_local_tensor(inner)
    if leaf is not None:
        ref, lshape, ldtype = leaf
        if tuple(lshape) == tuple(expected_shape) and len(lshape) >= 2:
            ne0 = int(lshape[-1])
            n_rows = int(np.prod(lshape[:-1]))
            if _norm_dtype(ldtype) == "bf16" and ref.size == n_rows * ne0 * 2:
                return NativeSource(QA_CUDA_SRC_BF16, tuple(lshape), n_rows, ne0, [ref], None)
            if _norm_dtype(ldtype) == "f16" and ref.size == n_rows * ne0 * 2:
                return NativeSource(QA_CUDA_SRC_F16, tuple(lshape), n_rows, ne0, [ref], None)

    # Case 3b: Contiguous row-slice (`__getitem__`) of a 2D or 3D BF16/F16 LocalTensor
    # (e.g. fused MoE `gate_up_proj[..., :H, :]` / `gate_up_proj[..., H:, :]` in Qwen4 / Qwen3.5 / GLM)
    if isinstance(inner, gguf.LazyBase) and "__getitem__" in _func_name(inner) and isinstance(inner._args, (tuple, list)) and len(inner._args) == 2:
        base_leaf = _peel_from_local_tensor(_peel_to_float(inner._args[0]))
        idx_spec = inner._args[1]
        if base_leaf is not None and isinstance(idx_spec, tuple):
            ref, lshape, ldtype = base_leaf
            dt_n = _norm_dtype(ldtype)
            if dt_n in ("bf16", "f16") and len(lshape) in (2, 3) and ref.size == int(np.prod(lshape)) * 2:
                fmt = QA_CUDA_SRC_BF16 if dt_n == "bf16" else QA_CUDA_SRC_F16
                # Expand Ellipsis into slice(None) entries
                expanded: list[Any] = []
                n_ell = sum(1 for x in idx_spec if x is Ellipsis)
                if n_ell <= 1:
                    for x in idx_spec:
                        if x is Ellipsis:
                            expanded.extend([slice(None)] * (len(lshape) - (len(idx_spec) - 1)))
                        else:
                            expanded.append(x)
                if len(expanded) == len(lshape) and all(isinstance(s, slice) for s in expanded):
                    norm = [s.indices(int(d)) for s, d in zip(expanded, lshape)]
                    # Innermost dim must be a full contiguous slice with stride 1
                    w_start, w_stop, w_step = norm[-1]
                    if w_start == 0 and w_stop == int(lshape[-1]) and w_step == 1:
                        W = int(lshape[-1])
                        if len(lshape) == 3:
                            e_start, e_stop, e_step = norm[0]
                            r_start, r_stop, r_step = norm[1]
                            if e_step == 1 and r_step == 1 and r_stop > r_start and e_stop > e_start:
                                E_out = e_stop - e_start
                                R_out = r_stop - r_start
                                H_full = int(lshape[1])
                                if tuple(expected_shape) == (E_out, R_out, W):
                                    w_refs = [
                                        DataRangeRef(
                                            ref.filename,
                                            ref.offset + ((e * H_full) + r_start) * W * 2,
                                            R_out * W * 2,
                                        )
                                        for e in range(e_start, e_stop)
                                    ]
                                    return NativeSource(fmt, tuple(expected_shape), R_out, W, w_refs, None)
                        elif len(lshape) == 2:
                            r_start, r_stop, r_step = norm[0]
                            if r_step == 1 and r_stop > r_start:
                                R_out = r_stop - r_start
                                if tuple(expected_shape) == (R_out, W):
                                    w_ref = DataRangeRef(ref.filename, ref.offset + r_start * W * 2, R_out * W * 2)
                                    return NativeSource(fmt, tuple(expected_shape), R_out, W, [w_ref], None)

    return None


_BUF_POOL_LOCK = threading.Lock()
_BUF_POOL_U8: list[np.ndarray] = []
_IO_POOL_LOCK = threading.Lock()
_IO_POOL: ThreadPoolExecutor | None = None


def _get_io_pool(max_workers: int = 16) -> ThreadPoolExecutor:
    global _IO_POOL
    if _IO_POOL is None:
        with _IO_POOL_LOCK:
            if _IO_POOL is None:
                _IO_POOL = ThreadPoolExecutor(max_workers=max(1, max_workers))
    return _IO_POOL


def _alloc_u8_buf(nbytes: int) -> np.ndarray:
    """Reuse pre-faulted uint8 arrays on high-RAM hosts to avoid per-tensor mmap/munmap
    page faults and TLB shootdowns across 100+ CPU cores."""
    if nbytes >= 16 * 1024 * 1024 and not _should_drop_page_cache():
        with _BUF_POOL_LOCK:
            best_i = -1
            best_sz = 0
            for i, arr in enumerate(_BUF_POOL_U8):
                if arr.nbytes >= nbytes and arr.nbytes <= max(nbytes * 2, nbytes + 64 * 1024 * 1024):
                    if best_i < 0 or arr.nbytes < best_sz:
                        best_i = i
                        best_sz = arr.nbytes
            if best_i >= 0:
                arr = _BUF_POOL_U8.pop(best_i)
                return arr[:nbytes]
    return np.empty(nbytes, dtype=np.uint8)


def release_u8_buf(arr: np.ndarray | None) -> None:
    if arr is None or _should_drop_page_cache():
        return
    base = arr.base if isinstance(arr.base, np.ndarray) else arr
    if base.dtype != np.uint8 or base.ndim != 1 or base.nbytes < 16 * 1024 * 1024:
        return
    with _BUF_POOL_LOCK:
        if len(_BUF_POOL_U8) < 8:
            _BUF_POOL_U8.append(base)


_HAS_PREADV = hasattr(os, "preadv")


def _pread_exact(fd: int, offset: int, size: int, dst_mv: memoryview) -> None:
    done = 0
    if _HAS_PREADV:
        while done < size:
            n = os.preadv(fd, [dst_mv[done:size]], offset + done)
            if n <= 0:
                raise EOFError(f"short preadv at offset={offset + done}, remaining={size - done}")
            done += n
        return
    while done < size:
        chunk = os.pread(fd, size - done, offset + done)
        if not chunk:
            raise EOFError(f"short pread at offset={offset + done}, remaining={size - done}")
        n = len(chunk)
        dst_mv[done : done + n] = chunk
        done += n


def read_native_rows(
    src: NativeSource,
    row0: int,
    nr: int,
    io_threads: int = 16,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Read raw [row0, row0 + nr) rows directly from safetensors files via pread()
    and immediately advise Linux to drop those file pages from OS page cache."""
    elem_bytes = {
        QA_CUDA_SRC_F32: 4,
        QA_CUDA_SRC_BF16: 2,
        QA_CUDA_SRC_F16: 2,
        QA_CUDA_SRC_MXFP8: 1,
        QA_CUDA_SRC_FP8_BLOCK128: 1,
    }[src.fmt]
    row_bytes = src.ne0 * elem_bytes
    n_sc128 = (src.ne0 + 127) // 128
    if src.fmt == QA_CUDA_SRC_MXFP8:
        scale_row_bytes = src.ne0 // 32
    elif src.fmt == QA_CUDA_SRC_FP8_BLOCK128:
        scale_row_bytes = n_sc128 * 4
    else:
        scale_row_bytes = 0

    w_out = _alloc_u8_buf(nr * row_bytes)
    s_out = _alloc_u8_buf(nr * scale_row_bytes) if scale_row_bytes > 0 else None
    s_out_f32 = s_out.view(np.float32).reshape(nr, n_sc128) if (s_out is not None and src.fmt == QA_CUDA_SRC_FP8_BLOCK128) else None

    # Build exact list of (file_path, file_off, nbytes, dst_off, is_scale) read ops
    ops_by_file: dict[Path, list[tuple[int, int, int, bool]]] = {}
    # For FP8_BLOCK128: (file_path, file_off, nbytes, n_sr, dst_row0, take, off_in_block)
    fp8_scale_ops: dict[Path, list[tuple[int, int, int, int, int, int]]] = {}
    ranges_by_file: dict[Path, list[tuple[int, int]]] = {}

    r_cur = row0
    r_end = row0 + nr
    while r_cur < r_end:
        item_idx = r_cur // src.rows_per_item
        local_r0 = r_cur - item_idx * src.rows_per_item
        take = min(r_end - r_cur, src.rows_per_item - local_r0)

        wref = src.weight_refs[item_idx]
        w_off = wref.offset + local_r0 * row_bytes
        w_sz = take * row_bytes
        dst_w_off = (r_cur - row0) * row_bytes
        ops_by_file.setdefault(wref.filename, []).append((w_off, w_sz, dst_w_off, False))
        ranges_by_file.setdefault(wref.filename, []).append((w_off, w_sz))

        if src.scale_refs is not None and scale_row_bytes > 0:
            sref = src.scale_refs[item_idx]
            if src.fmt == QA_CUDA_SRC_MXFP8:
                s_off = sref.offset + local_r0 * scale_row_bytes
                s_sz = take * scale_row_bytes
                dst_s_off = (r_cur - row0) * scale_row_bytes
                ops_by_file.setdefault(sref.filename, []).append((s_off, s_sz, dst_s_off, True))
                ranges_by_file.setdefault(sref.filename, []).append((s_off, s_sz))
            elif src.fmt == QA_CUDA_SRC_FP8_BLOCK128:
                br = max(1, src.scale_block_r)
                sr0 = local_r0 // br
                sr1 = (local_r0 + take - 1) // br + 1
                n_sr = sr1 - sr0
                s_elem_b = 4 if src.scale_dtype == "f32" else 2
                s_raw_rb = src.scale_cols * s_elem_b
                s_off = sref.offset + sr0 * s_raw_rb
                s_sz = n_sr * s_raw_rb
                fp8_scale_ops.setdefault(sref.filename, []).append(
                    (s_off, s_sz, n_sr, r_cur - row0, take, local_r0 - sr0 * br)
                )
                ranges_by_file.setdefault(sref.filename, []).append((s_off, s_sz))

        r_cur += take

    w_mv = memoryview(w_out)
    s_mv = memoryview(s_out) if s_out is not None else None

    all_paths = list(dict.fromkeys(list(ops_by_file.keys()) + list(fp8_scale_ops.keys())))

    def _read_file(path: Path) -> None:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            f_ops = ops_by_file.get(path, ())
            # For a single large contiguous read (e.g. 256 MB dense BF16 or 3 GB 3D tensor),
            # parallelize preadv across 8 threads to hit ~25+ GB/s from page cache.
            if (
                len(all_paths) == 1
                and len(f_ops) == 1
                and io_threads > 1
                and f_ops[0][1] >= 32 * 1024 * 1024
            ):
                foff, sz, doff, is_scale = f_ops[0]
                target = s_mv if is_scale else w_mv
                assert target is not None
                n_chunks = min(io_threads, 8, max(2, sz // (16 * 1024 * 1024)))
                step = (sz + n_chunks - 1) // n_chunks
                sub_tasks = []
                for ci in range(n_chunks):
                    cs = ci * step
                    ce = min(sz, cs + step)
                    if cs < ce:
                        sub_tasks.append((foff + cs, ce - cs, doff + cs))

                def _read_sub(arg: tuple[int, int, int]) -> None:
                    s_off, s_sz, s_doff = arg
                    _pread_exact(fd, s_off, s_sz, target[s_doff : s_doff + s_sz])

                for _ in _get_io_pool(io_threads).map(_read_sub, sub_tasks):
                    pass
            else:
                for foff, sz, doff, is_scale in f_ops:
                    target = s_mv if is_scale else w_mv
                    assert target is not None
                    _pread_exact(fd, foff, sz, target[doff : doff + sz])
            if s_out_f32 is not None:
                br = max(1, src.scale_block_r)
                sc_raw = src.scale_cols
                sdt = src.scale_dtype
                for foff, sz, n_sr, dst_r0, take, off_blk in fp8_scale_ops.get(path, ()):
                    tmp = bytearray(sz)
                    _pread_exact(fd, foff, sz, memoryview(tmp))
                    if sdt == "f32":
                        arr = np.frombuffer(tmp, dtype=np.float32).reshape(n_sr, sc_raw)
                    elif sdt == "f16":
                        arr = np.frombuffer(tmp, dtype=np.float16).astype(np.float32).reshape(n_sr, sc_raw)
                    else:  # bf16
                        u32 = np.frombuffer(tmp, dtype=np.uint16).astype(np.uint32) << 16
                        arr = u32.view(np.float32).reshape(n_sr, sc_raw)
                    exp = np.repeat(arr, br, axis=0)[off_blk : off_blk + take]
                    if sc_raw == 1 and n_sc128 > 1:
                        s_out_f32[dst_r0 : dst_r0 + take, :] = exp
                    else:
                        s_out_f32[dst_r0 : dst_r0 + take, :] = exp
        finally:
            os.close(fd)

    try:
        if len(all_paths) > 1 and io_threads > 1:
            for _ in _get_io_pool(io_threads).map(_read_file, all_paths):
                pass
        else:
            for p in all_paths:
                _read_file(p)
    finally:
        drop_file_page_cache(ranges_by_file)

    return w_out, s_out


class CudaQuantizer:
    """Thin ctypes wrapper around libllama-quant-advisor-cuda.so."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self.lib = lib
        self.lib.qa_cuda_quant_available.argtypes = []
        self.lib.qa_cuda_quant_available.restype = ctypes.c_int
        self.lib.qa_cuda_quant_supports_type.argtypes = [ctypes.c_int]
        self.lib.qa_cuda_quant_supports_type.restype = ctypes.c_int
        self.lib.qa_cuda_quantize_rows.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int,
        ]
        self.lib.qa_cuda_quantize_rows.restype = ctypes.c_int
        self.n_gpus = int(self.lib.qa_cuda_quant_available())

    def supports_type(self, qtype_id: int) -> bool:
        return self.n_gpus > 0 and int(self.lib.qa_cuda_quant_supports_type(qtype_id)) != 0

    def quantize_rows(
        self,
        qtype_id: int,
        src_fmt: int,
        src_arr: np.ndarray,
        scale_arr: np.ndarray | None,
        dst_arr: np.ndarray,
        n_rows: int,
        n_per_row: int,
        rows_per_expert: int,
        imatrix: np.ndarray | None,
        imatrix_n_experts: int,
        max_vram_mb: int = 256,
    ) -> bool:
        if not self.supports_type(qtype_id):
            return False
        scale_ptr = ctypes.c_void_p(scale_arr.ctypes.data) if scale_arr is not None else ctypes.c_void_p(0)
        if imatrix is not None and imatrix_n_experts > 0:
            imat_ptr = ctypes.cast(ctypes.c_void_p(imatrix.ctypes.data), ctypes.POINTER(ctypes.c_float))
        else:
            imat_ptr = ctypes.POINTER(ctypes.c_float)()
            imatrix_n_experts = 0
        rc = int(
            self.lib.qa_cuda_quantize_rows(
                qtype_id,
                src_fmt,
                ctypes.c_void_p(src_arr.ctypes.data),
                scale_ptr,
                ctypes.c_void_p(dst_arr.ctypes.data),
                n_rows,
                n_per_row,
                rows_per_expert,
                imat_ptr,
                imatrix_n_experts,
                max_vram_mb,
            )
        )
        return rc == 0


def load_cuda_quantizer(repo_root: Path, ggml_lib_path: Path | None = None) -> CudaQuantizer | None:
    if os.environ.get("QA_NO_CUDA_QUANT") == "1":
        return None
    candidates: list[Path] = []
    if ggml_lib_path is not None:
        candidates.append(ggml_lib_path.parent / "libllama-quant-advisor-cuda.so")
    candidates.append(repo_root / "build" / "bin" / "libllama-quant-advisor-cuda.so")
    for cand in candidates:
        if cand.is_file():
            try:
                q = CudaQuantizer(ctypes.CDLL(str(cand)))
                if q.n_gpus > 0:
                    return q
            except OSError:
                continue
    return None
