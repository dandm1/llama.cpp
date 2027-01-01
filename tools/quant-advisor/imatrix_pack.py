#!/usr/bin/env python3
"""Compact multi-domain imatrix packer & on-the-fly blender (.qimp format).

Compresses multi-domain llama.cpp GGUF imatrices (e.g. 7 x 2.2 GB = 15.4 GB) by ~10x
down to ~1.5 GB (all 7 domains) or ~250 MB (single blended imatrix) while keeping
99%+ exact byte match in ggml_quantize_chunk:
  - Drops auxiliary non-quantization tensors (e.g. raw activations / in_sum).
  - Encodes per-expert geometric-mean base in per-row log-uint8 (~0.5% relative error).
  - For multi-domain packs (D > 1), encodes each domain as int8 log-ratio delta
    from the base (default step=0.03, ~0.75% median relative error) + exact float32 counts.
  - Streams through zstd (via `zstandard` if installed, else `zstd` CLI).
  - Blends arbitrary `corpus_weights` identically to `imatrix_blend.cpp`.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

MAGIC = b"QIMP0001"
SYNTH_COUNT_SCALE = 10000.0
EPS = 1e-12


def _has_py_zstd() -> bool:
    try:
        import zstandard  # noqa: F401
        return True
    except ImportError:
        return False


class _ZstdWriter:
    """Context manager writing compressed bytes to `out_path` via zstandard or zstd CLI."""

    def __init__(self, out_path: Path, level: int = 3) -> None:
        self.out_path = out_path
        self.level = level
        self._fp: Any = None
        self._writer: Any = None
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> "_ZstdWriter":
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        if _has_py_zstd():
            import zstandard as zstd

            self._fp = open(self.out_path, "wb")
            cctx = zstd.ZstdCompressor(level=self.level, threads=-1)
            self._writer = cctx.stream_writer(self._fp)
        else:
            zstd_bin = shutil.which("zstd")
            if not zstd_bin:
                raise RuntimeError("Neither python 'zstandard' nor 'zstd' CLI is available")
            self._fp = open(self.out_path, "wb")
            self._proc = subprocess.Popen(
                [zstd_bin, f"-{self.level}", "-T0", "-c"],
                stdin=subprocess.PIPE,
                stdout=self._fp,
                stderr=subprocess.PIPE,
            )
            self._writer = self._proc.stdin
        return self

    def write(self, data: bytes | memoryview) -> None:
        assert self._writer is not None
        self._writer.write(data)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._proc is not None:
                if self._writer is not None:
                    self._writer.close()
                err = self._proc.stderr.read() if self._proc.stderr is not None else b""
                self._proc.wait()
                if exc_type is None and self._proc.returncode != 0:
                    raise RuntimeError(f"zstd compression failed: {(err or b'').decode('utf-8', 'replace')}")
            elif self._writer is not None:
                self._writer.flush()
                self._writer.close()
        finally:
            if self._fp is not None:
                self._fp.close()


class _ZstdReader:
    """Context manager reading decompressed bytes from `in_path` via zstandard or zstd CLI."""

    def __init__(self, in_path: Path) -> None:
        self.in_path = in_path
        self._fp: Any = None
        self._reader: Any = None
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> "_ZstdReader":
        if _has_py_zstd():
            import zstandard as zstd

            self._fp = open(self.in_path, "rb")
            dctx = zstd.ZstdDecompressor()
            self._reader = io.BufferedReader(dctx.stream_reader(self._fp), buffer_size=4 * 1024 * 1024)
        else:
            zstd_bin = shutil.which("zstd")
            if not zstd_bin:
                raise RuntimeError("Neither python 'zstandard' nor 'zstd' CLI is available")
            self._proc = subprocess.Popen(
                [zstd_bin, "-d", "-c", str(self.in_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert self._proc.stdout is not None
            self._reader = io.BufferedReader(self._proc.stdout, buffer_size=4 * 1024 * 1024)
        return self

    def read_exact(self, n: int) -> bytes:
        assert self._reader is not None
        if n == 0:
            return b""
        buf = self._reader.read(n)
        if len(buf) != n:
            raise EOFError(f"Unexpected EOF reading {n} bytes from {self.in_path} (got {len(buf)})")
        return buf

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._reader is not None:
                self._reader.close()
            if self._proc is not None:
                self._proc.wait()
        finally:
            if self._fp is not None:
                self._fp.close()


def is_qimp_file(path: Path) -> bool:
    p = str(path).lower()
    if p.endswith(".qimp") or p.endswith(".qimp.zst"):
        return True
    try:
        with open(path, "rb") as f:
            head = f.read(4)
        # zstd magic 0xFD2FB528 (little-endian: 28 b5 2f fd) or raw QIMP magic
        return head == b"\x28\xb5\x2f\xfd" or head == MAGIC[:4]
    except OSError:
        return False


def parse_corpus_weights(spec: str | dict[str, float] | None) -> dict[str, float] | None:
    if spec is None:
        return None
    if isinstance(spec, dict):
        return {str(k): float(v) for k, v in spec.items() if float(v) > 0.0}
    s = str(spec).strip()
    if not s:
        return None
    if s.startswith("{"):
        raw = json.loads(s)
        return {str(k): float(v) for k, v in raw.items() if float(v) > 0.0}
    out: dict[str, float] = {}
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid corpus weight entry '{part}' (expected name=weight)")
        k, v = part.split("=", 1)
        val = float(v.strip())
        if val > 0.0:
            out[k.strip()] = val
    return out or None


def _encode_base_logu8(base_log: np.ndarray, base_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize [nc, ne0] log-importance matrix to per-row uint8 (0=zero, 1..255=log-linear)."""
    lmin = np.where(base_pos, base_log, np.inf).min(axis=-1, keepdims=True)
    lmax = np.where(base_pos, base_log, -np.inf).max(axis=-1, keepdims=True)
    valid = np.isfinite(lmin)
    lmin_f16 = np.where(valid, lmin, 0.0).astype(np.float16)
    span_f16 = np.where(valid, np.maximum(lmax - lmin_f16.astype(np.float32), 1e-4), 1.0).astype(np.float16)
    lmin32 = lmin_f16.astype(np.float32)
    span32 = span_f16.astype(np.float32)
    q = np.where(
        base_pos,
        np.clip(np.rint((base_log - lmin32) / span32 * 254.0) + 1.0, 1.0, 255.0),
        0.0,
    ).astype(np.uint8)
    rec_log = np.where(q > 0, lmin32 + (q.astype(np.float32) - 1.0) * (span32 / 254.0), 0.0)
    return lmin_f16.reshape(-1), span_f16.reshape(-1), q, rec_log


def pack_imatrix_files(
    sources: list[tuple[str, Path]],
    out_path: Path,
    *,
    level: int = 3,
    delta_step: float = 0.03,
) -> dict[str, Any]:
    """Pack 1 or more standard GGUF .imatrix files into a compact .qimp archive."""
    import gguf

    if not sources:
        raise ValueError("No input imatrix files provided")

    t0 = time.perf_counter()
    domains = [lbl for lbl, _ in sources]
    D = len(domains)
    readers = [gguf.GGUFReader(str(p)) for _, p in sources]
    maps: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for r in readers:
        d_sum: dict[str, Any] = {}
        d_cnt: dict[str, Any] = {}
        for t in r.tensors:
            if t.name.endswith(".in_sum2"):
                d_sum[t.name[:-8]] = t.data
            elif t.name.endswith(".counts"):
                d_cnt[t.name[:-7]] = t.data
        maps.append((d_sum, d_cnt))

    # Union of tensor names across domains (preserving deterministic order)
    all_names = sorted({k for d_sum, _ in maps for k in d_sum.keys()})
    tensor_meta: list[dict[str, Any]] = []
    for name in all_names:
        ref_s = None
        ref_c = None
        for d_sum, d_cnt in maps:
            if name in d_sum and name in d_cnt:
                ref_s = d_sum[name]
                ref_c = d_cnt[name]
                break
        if ref_s is None or ref_c is None:
            continue
        ncounts = int(np.asarray(ref_c).size)
        total_el = int(np.asarray(ref_s).size)
        if ncounts <= 0 or total_el % ncounts != 0:
            continue
        ne0 = total_el // ncounts
        tensor_meta.append({"name": name, "ncounts": ncounts, "ne0": ne0})

    header = {
        "version": 1,
        "delta_step": float(delta_step),
        "domains": domains,
        "tensors": tensor_meta,
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    raw_in_bytes = sum(p.stat().st_size for _, p in sources)
    with _ZstdWriter(out_path, level=level) as zw:
        zw.write(MAGIC)
        zw.write(struct.pack("<I", len(header_bytes)))
        zw.write(header_bytes)

        for tm in tensor_meta:
            name = tm["name"]
            nc = tm["ncounts"]
            ne0 = tm["ne0"]

            imps = np.zeros((D, nc, ne0), dtype=np.float32)
            cnts = np.zeros((D, nc), dtype=np.float32)
            for di in range(D):
                d_sum, d_cnt = maps[di]
                if name not in d_sum or name not in d_cnt:
                    continue
                c = np.asarray(d_cnt[name], dtype=np.float32).reshape(-1)
                s = np.asarray(d_sum[name], dtype=np.float32).reshape(nc, ne0)
                if len(c) != nc:
                    continue
                cnts[di] = np.maximum(c, 0.0)
                nz = cnts[di] > 0.0
                if nz.any():
                    imps[di, nz] = s[nz] / cnts[di, nz, None]

            pos = imps > 0.0
            log_a = np.where(pos, np.log(np.maximum(imps, EPS)), 0.0)
            if D == 1:
                base_log = log_a[0]
                base_pos = pos[0]
            else:
                pos_cnt = pos.sum(axis=0)
                base_pos = pos_cnt > 0
                base_log = np.where(base_pos, (log_a * pos).sum(axis=0) / np.maximum(pos_cnt, 1), 0.0)

            lmin_f16, span_f16, q_base, rec_base_log = _encode_base_logu8(base_log, base_pos)

            zw.write(np.ascontiguousarray(cnts, dtype="<f4").tobytes())
            zw.write(np.ascontiguousarray(lmin_f16, dtype="<f2").tobytes())
            zw.write(np.ascontiguousarray(span_f16, dtype="<f2").tobytes())
            zw.write(np.ascontiguousarray(q_base, dtype=np.uint8).tobytes())

            if D > 1:
                diff = log_a - rec_base_log[None, :, :]
                q_del = np.where(pos, np.clip(np.rint(diff / delta_step), -127.0, 127.0), -128.0).astype(np.int8)
                zw.write(np.ascontiguousarray(q_del, dtype=np.int8).tobytes())

    out_bytes = out_path.stat().st_size
    elapsed = time.perf_counter() - t0
    return {
        "domains": domains,
        "n_tensors": len(tensor_meta),
        "raw_in_bytes": raw_in_bytes,
        "out_bytes": out_bytes,
        "ratio": raw_in_bytes / max(1, out_bytes),
        "elapsed_s": round(elapsed, 2),
    }


def _blend_from_arrays(
    imps: np.ndarray,
    cnts: np.ndarray,
    domain_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend [D, nc, ne0] importance + [D, nc] counts identically to imatrix_blend.cpp.
    Returns (blended_imp [nc, ne0] float32, blended_counts [nc] float32)."""
    D, nc, ne0 = imps.shape
    w_sum = float(domain_weights.sum())
    if w_sum <= 0.0:
        domain_weights = np.ones(D, dtype=np.float64)
        w_sum = float(D)
    w_norm = domain_weights / w_sum

    dst_sums = np.zeros((nc, ne0), dtype=np.float64)
    dst_cnts = np.zeros(nc, dtype=np.float64)

    for di in range(D):
        if w_norm[di] <= 0.0:
            continue
        c_src = np.maximum(cnts[di].astype(np.float64), 0.0)
        mean_c = float(c_src.mean()) if nc > 0 else 0.0
        if mean_c <= 0.0:
            continue
        scale = w_norm[di] * SYNTH_COUNT_SCALE / mean_c
        c_add = np.rint(c_src * scale)
        valid = (c_src > 0.0) & (c_add > 0.0)
        if not valid.any():
            continue
        dst_cnts[valid] += c_add[valid]
        dst_sums[valid] += imps[di, valid].astype(np.float64) * c_add[valid, None]

    out_imp = np.ones((nc, ne0), dtype=np.float32)
    nz = dst_cnts > 0.0
    if nz.any():
        out_imp[nz] = (dst_sums[nz] / dst_cnts[nz, None]).astype(np.float32)
    return out_imp, dst_cnts.astype(np.float32)


def read_qimp_header(pack_path: Path) -> dict[str, Any]:
    with _ZstdReader(pack_path) as zr:
        magic = zr.read_exact(8)
        if magic != MAGIC:
            raise ValueError(f"Invalid QIMP magic in {pack_path}: {magic!r}")
        (hlen,) = struct.unpack("<I", zr.read_exact(4))
        return json.loads(zr.read_exact(hlen).decode("utf-8"))


def load_imatrix_qimp(
    pack_path: Path,
    corpus_weights: dict[str, float] | None = None,
    *,
    return_counts: bool = False,
) -> dict[str, np.ndarray] | tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load & blend a .qimp archive directly into `name -> float32[nc * ne0]`."""
    out_imp: dict[str, np.ndarray] = {}
    out_cnt: dict[str, np.ndarray] = {}

    with _ZstdReader(pack_path) as zr:
        magic = zr.read_exact(8)
        if magic != MAGIC:
            raise ValueError(f"Invalid QIMP magic in {pack_path}: {magic!r}")
        (hlen,) = struct.unpack("<I", zr.read_exact(4))
        header = json.loads(zr.read_exact(hlen).decode("utf-8"))

        domains: list[str] = header["domains"]
        D = len(domains)
        step = float(header.get("delta_step", 0.03))

        if corpus_weights:
            w_arr = np.array([max(0.0, float(corpus_weights.get(dom, 0.0))) for dom in domains], dtype=np.float64)
            if float(w_arr.sum()) <= 0.0:
                w_arr = np.ones(D, dtype=np.float64)
        else:
            w_arr = np.ones(D, dtype=np.float64)

        active_doms = [i for i in range(D) if w_arr[i] > 0.0]

        for tm in header["tensors"]:
            name = tm["name"]
            nc = int(tm["ncounts"])
            ne0 = int(tm["ne0"])

            cnts = np.frombuffer(zr.read_exact(D * nc * 4), dtype="<f4").reshape(D, nc).copy()
            lmin = np.frombuffer(zr.read_exact(nc * 2), dtype="<f2").astype(np.float32).reshape(nc, 1)
            span = np.frombuffer(zr.read_exact(nc * 2), dtype="<f2").astype(np.float32).reshape(nc, 1)
            q_base = np.frombuffer(zr.read_exact(nc * ne0), dtype=np.uint8).reshape(nc, ne0)

            base_log = np.where(q_base > 0, lmin + (q_base.astype(np.float32) - 1.0) * (span / 254.0), 0.0)

            if D == 1:
                imp = np.where(q_base > 0, np.exp(base_log), 1.0).astype(np.float32)
                # Preserve exact zeros where count == 0 -> load_imatrix_gguf falls back to 1.0
                nz_c = cnts[0] > 0.0
                if not nz_c.all():
                    imp[~nz_c] = 1.0
                out_imp[name] = np.ascontiguousarray(imp.reshape(-1), dtype=np.float32)
                if return_counts:
                    out_cnt[name] = cnts[0]
            else:
                q_del = np.frombuffer(zr.read_exact(D * nc * ne0), dtype=np.int8).reshape(D, nc, ne0)
                imps = np.zeros((D, nc, ne0), dtype=np.float32)
                for di in active_doms:
                    qd = q_del[di]
                    valid = qd != -128
                    imps[di] = np.where(valid, np.exp(base_log + qd.astype(np.float32) * step), 0.0)
                blended_imp, blended_cnt = _blend_from_arrays(imps, cnts, w_arr)
                out_imp[name] = np.ascontiguousarray(blended_imp.reshape(-1), dtype=np.float32)
                if return_counts:
                    out_cnt[name] = blended_cnt

    if return_counts:
        return out_imp, out_cnt
    return out_imp


def blend_qimp_to_single_qimp(
    pack_path: Path,
    out_path: Path,
    corpus_weights: dict[str, float] | None = None,
    *,
    level: int = 3,
) -> dict[str, Any]:
    """Blend a multi-domain .qimp into a tiny (~250 MB) single-domain .qimp ready for fast upload."""
    t0 = time.perf_counter()
    hdr = read_qimp_header(pack_path)
    imp_map, cnt_map = load_imatrix_qimp(pack_path, corpus_weights=corpus_weights, return_counts=True)

    out_hdr = {
        "version": 1,
        "delta_step": 0.0,
        "domains": ["blended"],
        "source_domains": hdr["domains"],
        "corpus_weights": corpus_weights or {d: 1.0 for d in hdr["domains"]},
        "tensors": hdr["tensors"],
    }
    hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")

    with _ZstdWriter(out_path, level=level) as zw:
        zw.write(MAGIC)
        zw.write(struct.pack("<I", len(hdr_bytes)))
        zw.write(hdr_bytes)

        for tm in hdr["tensors"]:
            name = tm["name"]
            nc = int(tm["ncounts"])
            ne0 = int(tm["ne0"])
            imp = imp_map[name].reshape(nc, ne0)
            cnt = cnt_map[name].reshape(1, nc)
            pos = (imp > 0.0) & (cnt[0, :, None] > 0.0)
            log_a = np.where(pos, np.log(np.maximum(imp, EPS)), 0.0)
            lmin_f16, span_f16, q_base, _ = _encode_base_logu8(log_a, pos)
            zw.write(np.ascontiguousarray(cnt, dtype="<f4").tobytes())
            zw.write(np.ascontiguousarray(lmin_f16, dtype="<f2").tobytes())
            zw.write(np.ascontiguousarray(span_f16, dtype="<f2").tobytes())
            zw.write(np.ascontiguousarray(q_base, dtype=np.uint8).tobytes())

    return {
        "out_bytes": out_path.stat().st_size,
        "n_tensors": len(hdr["tensors"]),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def load_imatrix_gguf_raw(imatrix_path: Path) -> dict[str, np.ndarray]:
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


def load_imatrix_dir(imat_dir: Path, corpus_weights: dict[str, float] | None = None) -> dict[str, np.ndarray]:
    """Blend a directory of `*.imatrix` GGUF files on the fly using `corpus_weights`."""
    import gguf

    files = sorted(imat_dir.glob("*.imatrix"))
    if not files:
        raise FileNotFoundError(f"No *.imatrix files found in {imat_dir}")
    domains = [f.stem for f in files]
    D = len(domains)
    if corpus_weights:
        w_arr = np.array([max(0.0, float(corpus_weights.get(dom, 0.0))) for dom in domains], dtype=np.float64)
        if float(w_arr.sum()) <= 0.0:
            w_arr = np.ones(D, dtype=np.float64)
    else:
        w_arr = np.ones(D, dtype=np.float64)

    active = [(i, domains[i], files[i], float(w_arr[i])) for i in range(D) if w_arr[i] > 0.0]
    readers = [gguf.GGUFReader(str(p)) for _, _, p, _ in active]
    maps: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for r in readers:
        ds, dc = {}, {}
        for t in r.tensors:
            if t.name.endswith(".in_sum2"):
                ds[t.name[:-8]] = t.data
            elif t.name.endswith(".counts"):
                dc[t.name[:-7]] = t.data
        maps.append((ds, dc))

    active_w = np.array([w for _, _, _, w in active], dtype=np.float64)
    all_names = sorted({k for ds, _ in maps for k in ds.keys()})
    out: dict[str, np.ndarray] = {}
    for name in all_names:
        ref_s = next((ds[name] for ds, dc in maps if name in ds and name in dc), None)
        ref_c = next((dc[name] for ds, dc in maps if name in ds and name in dc), None)
        if ref_s is None or ref_c is None:
            continue
        nc = int(np.asarray(ref_c).size)
        ne0 = int(np.asarray(ref_s).size) // nc
        imps = np.zeros((len(active), nc, ne0), dtype=np.float32)
        cnts = np.zeros((len(active), nc), dtype=np.float32)
        for ai, (ds, dc) in enumerate(maps):
            if name not in ds or name not in dc:
                continue
            c = np.maximum(np.asarray(dc[name], dtype=np.float32).reshape(-1), 0.0)
            s = np.asarray(ds[name], dtype=np.float32).reshape(nc, ne0)
            cnts[ai] = c
            nz = c > 0.0
            if nz.any():
                imps[ai, nz] = s[nz] / c[nz, None]
        blended_imp, _ = _blend_from_arrays(imps, cnts, active_w)
        out[name] = np.ascontiguousarray(blended_imp.reshape(-1), dtype=np.float32)
    return out


def load_imatrix_any(
    imatrix_path: Path,
    corpus_weights: dict[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Unified loader accepting a .qimp archive, a directory of .imatrix files, or a single GGUF .imatrix."""
    if imatrix_path.is_dir():
        return load_imatrix_dir(imatrix_path, corpus_weights=corpus_weights)
    if is_qimp_file(imatrix_path):
        return load_imatrix_qimp(imatrix_path, corpus_weights=corpus_weights)
    return load_imatrix_gguf_raw(imatrix_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compact multi-domain imatrix packer & blender (.qimp)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pack 1 or more .imatrix GGUF files into a .qimp archive")
    p_pack.add_argument("--in-dir", type=Path, help="Directory containing *.imatrix files")
    p_pack.add_argument("--in", dest="in_files", nargs="*", type=Path, help="Explicit .imatrix file(s)")
    p_pack.add_argument("--out", required=True, type=Path, help="Output .qimp file path")
    p_pack.add_argument("--level", type=int, default=3, help="zstd compression level (default: 3)")
    p_pack.add_argument("--delta-step", type=float, default=0.03, help="log-space int8 delta step (default: 0.03)")
    p_pack.add_argument("--repo-root", type=Path, default=None, help="llama.cpp repo root (for gguf-py)")

    p_blend = sub.add_parser("blend", help="Blend a multi-domain .qimp into a tiny single-domain .qimp")
    p_blend.add_argument("--pack", required=True, type=Path, help="Input multi-domain .qimp")
    p_blend.add_argument("--weights", type=str, default="", help="Corpus weights (JSON or k=v,k2=v2)")
    p_blend.add_argument("--out", required=True, type=Path, help="Output single-domain .qimp")
    p_blend.add_argument("--level", type=int, default=3, help="zstd compression level")

    p_info = sub.add_parser("info", help="Inspect a .qimp archive header")
    p_info.add_argument("pack", type=Path)

    args = parser.parse_args()

    if args.cmd == "pack":
        if args.repo_root:
            gguf_py = args.repo_root / "gguf-py"
            if gguf_py.is_dir():
                sys.path.insert(0, str(gguf_py))
        else:
            auto_gguf = Path(__file__).resolve().parents[2] / "gguf-py"
            if auto_gguf.is_dir():
                sys.path.insert(0, str(auto_gguf))
        sources: list[tuple[str, Path]] = []
        if args.in_dir:
            for f in sorted(args.in_dir.glob("*.imatrix")):
                sources.append((f.stem, f))
        if args.in_files:
            for f in args.in_files:
                sources.append((f.stem, f))
        res = pack_imatrix_files(sources, args.out, level=args.level, delta_step=args.delta_step)
        print(
            f"Packed {len(res['domains'])} domain(s) ({res['n_tensors']} tensors): "
            f"{res['raw_in_bytes']/1e9:.2f} GB -> {res['out_bytes']/1e9:.3f} GB "
            f"({res['ratio']:.1f}x) in {res['elapsed_s']:.1f}s -> {args.out}"
        )
        return 0

    if args.cmd == "blend":
        weights = parse_corpus_weights(args.weights)
        res = blend_qimp_to_single_qimp(args.pack, args.out, corpus_weights=weights, level=args.level)
        print(
            f"Blended {res['n_tensors']} tensors -> {res['out_bytes']/1e6:.1f} MB "
            f"in {res['elapsed_s']:.1f}s -> {args.out}"
        )
        return 0

    if args.cmd == "info":
        hdr = read_qimp_header(args.pack)
        sz_mb = args.pack.stat().st_size / (1024 * 1024)
        print(
            f"{args.pack.name}: {sz_mb:.1f} MiB | version={hdr.get('version')} | "
            f"domains={hdr.get('domains')} | tensors={len(hdr.get('tensors', []))} | "
            f"delta_step={hdr.get('delta_step')}"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
