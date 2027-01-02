#!/usr/bin/env python3
"""Sliding-window HuggingFace Safetensors shard streamer for cloud quantization.

Downloads ONLY the tiny JSON headers (~20 KB/shard) of all safetensors files via parallel
HTTP Range requests so llama.cpp's ModelBase.prepare_tensors() can plan the exact GGUF
architecture DAG without downloading hundreds of gigabytes upfront.

Then downloads full input shards on a bounded sliding window (default: 3 shards ahead,
~15-20 GB peak disk) using huggingface_hub (Xet high-speed) and immediately deletes each
input shard as soon as the last output tensor referencing it finishes reading.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Iterator
import urllib.request

import numpy as np


def _hf_headers(token: str | None) -> dict[str, str]:
    h = {"User-Agent": "llama-quant-advisor/hf-stream"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _fetch_range(url: str, start: int, end_inclusive: int, token: str | None, timeout: float = 60.0) -> bytes:
    headers = _hf_headers(token)
    headers["Range"] = f"bytes={start}-{end_inclusive}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _is_complete_safetensors_shard(path: Path) -> bool:
    """Return True if `path` already exists on disk with full safetensors payload (not a header-only stub)."""
    try:
        if not path.is_file():
            return False
        sz = path.stat().st_size
        if sz < 8:
            return False
        with path.open("rb") as f:
            hdr_len = int.from_bytes(f.read(8), byteorder="little")
            if hdr_len <= 0 or 8 + hdr_len > sz or hdr_len > 128 * 1024 * 1024:
                return False
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        max_end = 0
        n_tensors = 0
        for k, v in hdr.items():
            if k == "__metadata__" or not isinstance(v, dict):
                continue
            offs = v.get("data_offsets")
            if isinstance(offs, list) and len(offs) == 2:
                n_tensors += 1
                if int(offs[1]) > max_end:
                    max_end = int(offs[1])
        return (n_tensors == 0) or (max_end > 0 and sz >= 8 + hdr_len + max_end)
    except Exception:
        return False


def _fetch_safetensors_header_stub(
    repo_id: str,
    rel_filename: str,
    dest_path: Path,
    revision: str = "main",
    token: str | None = None,
) -> int:
    """Download only the 8-byte length prefix + JSON header of a remote .safetensors shard."""
    if _is_complete_safetensors_shard(dest_path):
        return 0
    url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{rel_filename}"
    chunk = _fetch_range(url, 0, 131071, token=token)
    if len(chunk) < 8:
        raise RuntimeError(f"Short range response ({len(chunk)}B) for {rel_filename}")
    header_len = int.from_bytes(chunk[:8], byteorder="little")
    need = 8 + header_len
    if need > 128 * 1024 * 1024:
        raise RuntimeError(f"Unreasonable safetensors header length {header_len} in {rel_filename}")
    if len(chunk) < need:
        rest = _fetch_range(url, len(chunk), need - 1, token=token)
        buf = chunk + rest
    else:
        buf = chunk[:need]
    if len(buf) < need:
        raise RuntimeError(f"Incomplete header for {rel_filename}: got {len(buf)}/{need} bytes")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(buf)
    return need


def prepare_hf_header_stubs(
    repo_id: str,
    work_dir: Path,
    *,
    revision: str = "main",
    token: str | None = None,
    max_workers: int = 16,
) -> tuple[Path, list[Path]]:
    """Populate `work_dir` with config/tokenizer files and header-only .safetensors stubs.

    Returns (work_dir, list_of_stub_shard_paths).
    """
    from huggingface_hub import HfApi, hf_hub_download

    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    work_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    api = HfApi(token=token)
    all_files = api.list_repo_files(repo_id=repo_id, revision=revision)

    # 1. Download small metadata/config/tokenizer/index files directly into work_dir
    meta_exts = (".json", ".txt", ".model", ".tiktoken", ".py", ".jinja")
    meta_files = [
        f for f in all_files
        if not f.endswith(".safetensors")
        and not f.endswith(".bin")
        and not f.endswith(".gguf")
        and not f.startswith(".")
        and (f.endswith(meta_exts) or "tokenizer" in f.lower() or "vocab" in f.lower() or "merges" in f.lower())
    ]

    dl_cache_root = work_dir / ".hf_meta_cache"
    for mf in meta_files:
        try:
            hf_hub_download(
                repo_id=repo_id,
                filename=mf,
                revision=revision,
                token=token,
                local_dir=str(work_dir),
                cache_dir=str(dl_cache_root),
            )
        except Exception as exc:
            logging.warning("hf_shard_stream: optional metadata file %s failed: %s", mf, exc)
    shutil.rmtree(dl_cache_root, ignore_errors=True)

    # 2. Identify required .safetensors files (prefer index.json weight_map if present)
    idx_path = work_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        st_files = sorted(set(idx_data.get("weight_map", {}).values()))
    else:
        st_files = sorted(f for f in all_files if f.endswith(".safetensors") and "/" not in f)
        if not st_files:
            st_files = sorted(f for f in all_files if f.endswith(".safetensors"))

    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in HF repo {repo_id}")

    # 3. Fetch header-only stubs in parallel via HTTP Range requests
    stub_paths: list[Path] = []
    total_hdr_bytes = 0
    with ThreadPoolExecutor(max_workers=min(max_workers, len(st_files))) as ex:
        futs = [
            (rel, ex.submit(_fetch_safetensors_header_stub, repo_id, rel, work_dir / rel, revision, token))
            for rel in st_files
        ]
        for rel, fut in futs:
            total_hdr_bytes += fut.result()
            stub_paths.append((work_dir / rel).resolve())

    logging.info(
        "hf_shard_stream: planned %s (%d safetensors header stubs, %.1f MiB total) in %.2fs",
        repo_id,
        len(stub_paths),
        total_hdr_bytes / (1024 * 1024),
        time.perf_counter() - t0,
    )
    return work_dir, stub_paths


@contextmanager
def patch_local_tensor_range_fallback(
    repo_id: str,
    work_dir: Path,
    *,
    revision: str = "main",
    token: str | None = None,
) -> Iterator[None]:
    """Allow ModelBase.prepare_tensors() to eagerly read tiny metadata tensors (e.g. ple_multipliers)
    from header-only .safetensors stubs via targeted HTTP Range requests without downloading full shards."""
    import gguf.utility as gu

    work_root = work_dir.resolve()
    eff_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    orig_mmap_bytes = gu.LocalTensor.mmap_bytes

    def _range_aware_mmap_bytes(self: Any) -> np.ndarray:
        dr = self.data_range
        fpath = Path(dr.filename).resolve()
        try:
            fsize = fpath.stat().st_size
        except OSError:
            fsize = 0
        if fsize >= int(dr.offset) + int(dr.size):
            return orig_mmap_bytes(self)
        rel = fpath.relative_to(work_root).as_posix()
        url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{rel}"
        raw = _fetch_range(url, int(dr.offset), int(dr.offset) + int(dr.size) - 1, token=eff_token)
        if len(raw) != int(dr.size):
            raise RuntimeError(f"Short HTTP Range read for {rel}@{dr.offset}+{dr.size}: got {len(raw)}B")
        return np.frombuffer(raw, dtype=np.uint8).copy()

    gu.LocalTensor.mmap_bytes = _range_aware_mmap_bytes  # type: ignore[assignment]
    try:
        yield
    finally:
        gu.LocalTensor.mmap_bytes = orig_mmap_bytes  # type: ignore[assignment]


def collect_lazy_file_deps(obj: Any) -> set[Path]:
    """Walk a gguf.LazyBase DAG (or StreamingQuantizedTensor / LazyChunkedTensor) and collect all referenced file paths."""
    import gguf

    files: set[Path] = set()
    visited: set[int] = set()
    keepalive: list[Any] = []

    def _walk(node: Any, depth: int = 0) -> None:
        if node is None or depth > 32:
            return
        nid = id(node)
        if nid in visited:
            return
        visited.add(nid)
        keepalive.append(node)

        if isinstance(node, Path):
            if node.suffix == ".safetensors":
                files.add(node.resolve())
            return

        dr = getattr(node, "data_range", None)
        if dr is not None and hasattr(dr, "filename"):
            files.add(Path(dr.filename).resolve())
            return

        if hasattr(node, "src_lazy"):
            _walk(getattr(node, "src_lazy"), depth + 1)
            return

        if isinstance(node, gguf.LazyBase):
            args = getattr(node, "_args", None)
            if isinstance(args, (tuple, list)):
                for a in args:
                    _walk(a, depth + 1)
            kwargs = getattr(node, "_kwargs", None)
            if isinstance(kwargs, dict):
                for v in kwargs.values():
                    _walk(v, depth + 1)
            return

        if isinstance(node, (tuple, list)):
            for x in node:
                _walk(x, depth + 1)
            return

        def _walk_callable(fn: Any, d: int) -> None:
            cell_vals: list[Any] = []
            closure = getattr(fn, "__closure__", None)
            if closure:
                for cell in closure:
                    try:
                        cell_vals.append(cell.cell_contents)
                    except ValueError:
                        pass
            defaults = getattr(fn, "__defaults__", None)
            if isinstance(defaults, tuple):
                cell_vals.extend(defaults)
            kwdefaults = getattr(fn, "__kwdefaults__", None)
            if isinstance(kwdefaults, dict):
                cell_vals.extend(kwdefaults.values())
            for val in cell_vals:
                # Never walk a whole ModelBase instance directly; resolve (self.model_tensors, str_name) below.
                if getattr(val, "model_tensors", None) is not None:
                    continue
                _walk(val, d + 1)
            for val in cell_vals:
                mt = getattr(val, "model_tensors", None)
                if isinstance(mt, dict):
                    for other in cell_vals:
                        if isinstance(other, str) and other in mt:
                            try:
                                _walk(mt[other](), d + 1)
                            except Exception:
                                pass

        # Handle both LazyChunkedTensor (_chunks is a list/tuple of callables) and
        # DeepSeek-V4.1 _StreamedBytes (_chunks is a single generator callable).
        chunks = getattr(node, "_chunks", None)
        if callable(chunks):
            _walk_callable(chunks, depth)
            return
        if isinstance(chunks, (tuple, list)):
            for ch in chunks:
                if callable(ch):
                    _walk_callable(ch, depth)
            return

        if callable(node):
            _walk_callable(node, depth)
            return

    _walk(obj)
    return files


class SlidingShardManager:
    """Downloads HF safetensors shards on a bounded lookahead window and deletes completed shards immediately."""

    def __init__(
        self,
        repo_id: str,
        work_dir: Path,
        tensor_deps: list[set[Path]],
        *,
        revision: str = "main",
        token: str | None = None,
        window_shards: int = 3,
        download_workers: int = 2,
        min_speed_mbps: float = 0.0,
        keep_shards: bool = False,
    ) -> None:
        self.repo_id = repo_id
        self.work_dir = work_dir.resolve()
        self.revision = revision
        self.token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
        self.window_shards = max(1, int(window_shards))
        self.download_workers = max(1, int(download_workers))
        self.min_speed_mbps = float(min_speed_mbps)
        self.keep_shards = bool(keep_shards)
        self.tensor_deps = tensor_deps

        # Build refcounts and first-needed ordering across all shards inside work_dir
        self._refcount: dict[Path, int] = {}
        self._shard_order: list[Path] = []
        seen: set[Path] = set()
        for deps in tensor_deps:
            for p in sorted(deps):
                try:
                    p.relative_to(self.work_dir)
                except ValueError:
                    continue
                self._refcount[p] = self._refcount.get(p, 0) + 1
                if p not in seen:
                    seen.add(p)
                    self._shard_order.append(p)

        self._lock = threading.Lock()
        self._in_flight: dict[Path, Future[None]] = {}
        self._ready: set[Path] = set()
        self._deleted: set[Path] = set()
        self._error: BaseException | None = None
        self._pool = ThreadPoolExecutor(max_workers=self.download_workers, thread_name_prefix="hf_dl")
        self._total_dl_bytes = 0
        self._active_dl_workers = 0
        self._active_dl_since: float | None = None
        self._active_dl_wall_s = 0.0
        self._shards_downloaded = 0
        self._shards_deleted = 0
        self._shards_reused = 0
        self._next_order_idx = 0

        # Pre-register any shards already completely present on disk (resumes cleanly & avoids re-downloading)
        for p in self._shard_order:
            if _is_complete_safetensors_shard(p):
                self._ready.add(p)
                self._shards_reused += 1
        if self._shards_reused > 0:
            logging.info(
                "hf_shard_stream: reusing %d/%d complete safetensors shard(s) already present in %s",
                self._shards_reused,
                len(self._shard_order),
                self.work_dir,
            )

        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        self._schedule_window()

    @property
    def total_shards(self) -> int:
        return len(self._shard_order)

    def _aggregate_mbps_locked(self, now: float) -> float:
        wall = self._active_dl_wall_s + ((now - self._active_dl_since) if self._active_dl_since is not None else 0.0)
        return (self._total_dl_bytes / (1024 * 1024)) / max(1e-3, wall) if wall > 0 and self._total_dl_bytes > 0 else 0.0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            avg_mbps = self._aggregate_mbps_locked(time.perf_counter())
            return {
                "shards_total": len(self._shard_order),
                "shards_downloaded": self._shards_downloaded,
                "shards_deleted": self._shards_deleted,
                "shards_on_disk": len(self._ready) - len(self._deleted),
                "shards_in_flight": len(self._in_flight),
                "avg_dl_mbps": round(avg_mbps, 1),
            }

    def _download_one(self, shard_path: Path) -> None:
        from huggingface_hub import hf_hub_download

        rel = shard_path.relative_to(self.work_dir).as_posix()
        dl_tmp = self.work_dir / ".dl_tmp" / f"{shard_path.stem}_{threading.get_ident()}"
        dl_tmp.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with self._lock:
            if self._active_dl_workers == 0:
                self._active_dl_since = t0
            self._active_dl_workers += 1
        try:
            got = hf_hub_download(
                repo_id=self.repo_id,
                filename=rel,
                revision=self.revision,
                token=self.token,
                local_dir=str(dl_tmp),
                cache_dir=str(dl_tmp / ".cache"),
            )
            got_p = Path(got).resolve()
            sz = got_p.stat().st_size
            # Atomically replace header-only stub with full downloaded shard
            os.replace(str(got_p), str(shard_path))
            now = time.perf_counter()
            dt = max(1e-3, now - t0)
            with self._lock:
                self._ready.add(shard_path)
                self._in_flight.pop(shard_path, None)
                self._total_dl_bytes += sz
                self._shards_downloaded += 1
                avg_mbps = self._aggregate_mbps_locked(now)
                min_shards = max(3, self.download_workers)
                if self.min_speed_mbps > 0.0 and self._shards_downloaded >= min_shards and avg_mbps < self.min_speed_mbps:
                    raise RuntimeError(
                        f"HF download too slow ({avg_mbps:.1f} MB/s aggregate < {self.min_speed_mbps:.0f} MB/s floor after {self._shards_downloaded} shards)"
                    )
            logging.info(
                "hf_shard_stream: downloaded %s (%.2f GiB in %.1fs, %.0f MB/s; agg=%.0f MB/s; %d/%d)",
                rel,
                sz / (1024 ** 3),
                dt,
                (sz / (1024 * 1024)) / dt,
                avg_mbps,
                self._shards_downloaded,
                len(self._shard_order),
            )
        except BaseException as exc:
            with self._lock:
                self._in_flight.pop(shard_path, None)
                if self._error is None:
                    self._error = exc
            raise
        finally:
            now_end = time.perf_counter()
            with self._lock:
                self._active_dl_workers = max(0, self._active_dl_workers - 1)
                if self._active_dl_workers == 0 and self._active_dl_since is not None:
                    self._active_dl_wall_s += now_end - self._active_dl_since
                    self._active_dl_since = None
            shutil.rmtree(dl_tmp, ignore_errors=True)

    def _schedule_window(self) -> None:
        with self._lock:
            if self._error is not None:
                return
            active_on_disk = (len(self._ready) - len(self._deleted)) + len(self._in_flight)
            while active_on_disk < self.window_shards and self._next_order_idx < len(self._shard_order):
                p = self._shard_order[self._next_order_idx]
                self._next_order_idx += 1
                if p in self._ready or p in self._in_flight or p in self._deleted:
                    continue
                self._in_flight[p] = self._pool.submit(self._download_one, p)
                active_on_disk += 1

    def wait_for_tensor(self, tensor_idx: int) -> None:
        deps = self.tensor_deps[tensor_idx]
        if not deps:
            return
        # Ensure all required shards for this tensor are scheduled (even if outside sliding window)
        futs: list[Future[None]] = []
        with self._lock:
            if self._error is not None:
                raise self._error
            for p in sorted(deps):
                if p not in self._refcount:
                    continue
                if p in self._ready:
                    continue
                fut = self._in_flight.get(p)
                if fut is None:
                    fut = self._pool.submit(self._download_one, p)
                    self._in_flight[p] = fut
                futs.append(fut)
        for fut in futs:
            fut.result()
        self._schedule_window()

    def release_tensor(self, tensor_idx: int) -> None:
        deps = self.tensor_deps[tensor_idx]
        if not deps:
            return
        to_delete: list[Path] = []
        with self._lock:
            for p in deps:
                if p not in self._refcount:
                    continue
                self._refcount[p] -= 1
                if self._refcount[p] <= 0 and p not in self._deleted:
                    self._deleted.add(p)
                    to_delete.append(p)
        for p in to_delete:
            if self.keep_shards:
                continue
            try:
                p.unlink(missing_ok=True)
                with self._lock:
                    self._shards_deleted += 1
            except OSError as exc:
                logging.warning("hf_shard_stream: failed deleting finished shard %s: %s", p.name, exc)
        self._schedule_window()

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
