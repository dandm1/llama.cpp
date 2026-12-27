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
from typing import Any

import numpy as np
import torch


# Must match qa_cuda_src_fmt in cuda_quantize.h
QA_CUDA_SRC_F32 = 0
QA_CUDA_SRC_BF16 = 1
QA_CUDA_SRC_F16 = 2
QA_CUDA_SRC_MXFP8 = 3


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
    scale_refs: list[DataRangeRef] | None   # parallel UE8M0 scale refs for MXFP8, else None


def drop_file_page_cache(ranges_by_file: dict[Path, list[tuple[int, int]]]) -> None:
    """Advise Linux to drop safetensors pages from OS page cache right after reading."""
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


def extract_native_source(lazy_tensor: Any, expected_shape: tuple[int, ...]) -> NativeSource | None:
    """Attempt to extract a zero-dequant NativeSource (MXFP8/BF16/F16) from a GGUF LazyBase tensor."""
    import gguf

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

    # Case 1: Stacked 3D MXFP8 MoE tensor (`torch.stack([dequant_simple(...), ...], dim=0)`)
    fn = _func_name(node)
    if "stack" in fn and isinstance(node._args, (tuple, list)) and len(node._args) == 1:
        dim = node._kwargs.get("dim", 0) if isinstance(node._kwargs, dict) else 0
        items = node._args[0]
        if dim == 0 and isinstance(items, (list, tuple)) and len(items) > 0:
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

    # Case 2: Single 2D MXFP8 tensor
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

    return None


def _pread_exact(fd: int, offset: int, size: int, dst_mv: memoryview) -> None:
    done = 0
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
    io_threads: int = 8,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Read raw [row0, row0 + nr) rows directly from safetensors files via pread()
    and immediately advise Linux to drop those file pages from OS page cache."""
    elem_bytes = {
        QA_CUDA_SRC_F32: 4,
        QA_CUDA_SRC_BF16: 2,
        QA_CUDA_SRC_F16: 2,
        QA_CUDA_SRC_MXFP8: 1,
    }[src.fmt]
    row_bytes = src.ne0 * elem_bytes
    scale_row_bytes = (src.ne0 // 32) if src.fmt == QA_CUDA_SRC_MXFP8 else 0

    w_out = np.empty(nr * row_bytes, dtype=np.uint8)
    s_out = np.empty(nr * scale_row_bytes, dtype=np.uint8) if scale_row_bytes > 0 else None

    # Build exact list of (file_path, file_off, nbytes, dst_off, is_scale) read ops
    ops_by_file: dict[Path, list[tuple[int, int, int, bool]]] = {}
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
            s_off = sref.offset + local_r0 * scale_row_bytes
            s_sz = take * scale_row_bytes
            dst_s_off = (r_cur - row0) * scale_row_bytes
            ops_by_file.setdefault(sref.filename, []).append((s_off, s_sz, dst_s_off, True))
            ranges_by_file.setdefault(sref.filename, []).append((s_off, s_sz))

        r_cur += take

    w_mv = memoryview(w_out)
    s_mv = memoryview(s_out) if s_out is not None else None

    def _read_file(item: tuple[Path, list[tuple[int, int, int, bool]]]) -> None:
        path, ops = item
        fd = os.open(str(path), os.O_RDONLY)
        try:
            for foff, sz, doff, is_scale in ops:
                target = s_mv if is_scale else w_mv
                assert target is not None
                _pread_exact(fd, foff, sz, target[doff : doff + sz])
        finally:
            os.close(fd)

    try:
        items = list(ops_by_file.items())
        if len(items) > 1 and io_threads > 1:
            with ThreadPoolExecutor(max_workers=min(io_threads, len(items))) as ex:
                for _ in ex.map(_read_file, items):
                    pass
        else:
            for it in items:
                _read_file(it)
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
