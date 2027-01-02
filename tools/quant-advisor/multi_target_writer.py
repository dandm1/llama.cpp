#!/usr/bin/env python3
"""Single-stream multi-recipe GGUF fan-out builder.

Reads each raw tensor (and each HuggingFace safetensors shard) ONCE into host RAM,
deduplicates quantization by (qtype_id, imatrix_blend_key) across all output recipes,
and fans out quantized buffers to N parallel per-recipe GGUF writers (each with its
own shard splitting, SHA-256 manifest, and optional async HF shard upload).
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import copy
import ctypes
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
from typing import Any

import numpy as np
import torch


@dataclass
class FanoutTarget:
    label: str
    out_path: Path
    recipe_path: Path | None
    gguf_writer: Any
    shard_paths: list[Path]
    tensor_plan: dict[str, tuple[int, bool, Any, Any]]  # name -> (shard_idx, is_last, ti, sq_or_None)
    blend_key: str
    manifest_out: Path | None = None
    upload_hf_repo: str = ""
    upload_hf_subdir: str = ""
    upload_hf_private: bool = True
    on_shard_complete: str = ""
    delete_uploaded_shards: bool = False
    total_bytes: int = 0
    total_tensors: int = 0
    manifest_shards: list[dict[str, Any]] = field(default_factory=list)


def _is_mtp_tensor_name(name: str, n_layer: int) -> bool:
    if n_layer <= 0:
        return False
    if "nextn" in name.lower() or "mtp" in name.lower():
        return True
    if name.startswith("blk."):
        parts = name.split(".", 2)
        if len(parts) >= 2 and parts[1].isdigit() and int(parts[1]) >= n_layer:
            return True
    return False


def _canonical_blend_key(corpus_weights: dict[str, float] | None) -> str:
    if not corpus_weights:
        return ""
    items = sorted((str(k), round(float(v), 6)) for k, v in corpus_weights.items() if float(v) > 0.0)
    return json.dumps(items, separators=(",", ":"))


def _resolve_target_req_type(
    name: str,
    shape: tuple[int, ...],
    tensor_types: dict[str, str],
    eff_default_type: str,
    eff_backbone_type: str,
) -> str | None:
    req = tensor_types.get(name)
    if req is None and len(shape) >= 2 and name.endswith(".weight"):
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
    return req


def prepare_fanout_target(
    *,
    spec: dict[str, Any],
    master_writer: Any,
    master_items: list[tuple[str, Any]],
    n_layer: int,
    ggml_lib: Any,
    cuda_quant: Any,
    imatrix_path: Path | None,
    imatrix_cache: dict[str, dict[str, np.ndarray]],
    eff_default_type: str,
    eff_backbone_type: str,
    dry_run: bool,
) -> FanoutTarget:
    """Clone master GGUFWriter metadata/tensors and attach per-target quantizer specs & shard splits."""
    import gguf
    from build_from_safetensors import (
        GGML_TYPE_IDS,
        StreamingQuantizedTensor,
        load_imatrix_gguf,
        resolve_gguf_qtype,
    )
    from imatrix_pack import parse_corpus_weights

    out_path = Path(str(spec["out"])).expanduser()
    label = str(spec.get("label") or out_path.stem)
    recipe_path = Path(str(spec["recipe"])).expanduser() if spec.get("recipe") else None
    manifest_out = Path(str(spec["manifest_out"])).expanduser() if spec.get("manifest_out") else None
    split_max_gib = float(spec.get("split_max_gib", 0.0) or 0.0)

    tensor_types: dict[str, str] = {}
    recipe_use_mtp: bool | None = None
    recipe_cw: dict[str, float] | None = None
    if recipe_path is not None:
        with recipe_path.open("r", encoding="utf-8") as f:
            rec = json.load(f)
        tensor_types = rec.get("tensor_types", {})
        if "use_mtp" in rec:
            recipe_use_mtp = bool(rec["use_mtp"])
        if isinstance(rec.get("corpus_weights"), dict):
            recipe_cw = {str(k): float(v) for k, v in rec["corpus_weights"].items() if float(v) > 0.0}

    spec_cw_raw = spec.get("corpus_weights")
    if isinstance(spec_cw_raw, dict):
        eff_cw = {str(k): float(v) for k, v in spec_cw_raw.items() if float(v) > 0.0} or recipe_cw
    elif isinstance(spec_cw_raw, str) and spec_cw_raw.strip():
        eff_cw = parse_corpus_weights(spec_cw_raw) or recipe_cw
    else:
        eff_cw = recipe_cw

    blend_key = _canonical_blend_key(eff_cw)
    if imatrix_path is not None:
        if blend_key not in imatrix_cache:
            imatrix_cache[blend_key] = load_imatrix_gguf(imatrix_path, corpus_weights=eff_cw)
        imatrix_map = imatrix_cache[blend_key]
    else:
        imatrix_map = {}

    want_no_mtp = bool(spec.get("no_mtp", False)) or (
        not bool(spec.get("keep_mtp", False)) and recipe_use_mtp is False
    )

    writer = gguf.GGUFWriter(
        path=out_path,
        arch=master_writer.arch,
        use_temp_file=False,
        endianess=master_writer.endianess,
        dry_run=dry_run,
    )
    writer.data_alignment = master_writer.data_alignment
    writer.kv_data = [copy.deepcopy(master_writer.kv_data[0])]

    if want_no_mtp:
        for k_rm in (f"{writer.arch}.nextn_predict_layers",):
            writer.kv_data[0].pop(k_rm, None)

    target_items: list[tuple[str, Any, Any]] = []  # (name, ti_copy, sq_or_None)
    total_bytes = 0
    n_replaced = 0

    for name, master_ti in master_items:
        if want_no_mtp and _is_mtp_tensor_name(name, n_layer):
            continue
        ti_copy = copy.copy(master_ti)
        req = _resolve_target_req_type(name, tuple(ti_copy.shape), tensor_types, eff_default_type, eff_backbone_type)
        sq: Any = None
        if req is not None:
            qtype_id, qenum = resolve_gguf_qtype(req)
            keep_native_mxfp4 = False
            if ti_copy.dtype == gguf.GGMLQuantizationType.MXFP4:
                mxfp4_row_b = int(ggml_lib.ggml_row_size(GGML_TYPE_IDS["mxfp4"], int(ti_copy.shape[-1])))
                req_row_b = int(ggml_lib.ggml_row_size(qtype_id, int(ti_copy.shape[-1])))
                if qenum == gguf.GGMLQuantizationType.MXFP4 or req_row_b >= mxfp4_row_b:
                    keep_native_mxfp4 = True
            if not keep_native_mxfp4:
                ne0 = int(ti_copy.shape[-1])
                blck = int(ggml_lib.ggml_blck_size(qtype_id))
                if blck > 0 and (ne0 % blck) == 0:
                    sq = StreamingQuantizedTensor(
                        name=name,
                        src_lazy=master_ti.tensor,
                        shape=tuple(ti_copy.shape),
                        qtype_id=qtype_id,
                        ggml_lib=ggml_lib,
                        imatrix=imatrix_map.get(name),
                        cuda_quant=cuda_quant,
                        src_raw_dtype=ti_copy.dtype,
                    )
                    ti_copy.dtype = qenum
                    ti_copy.nbytes = sq.nbytes
                    ti_copy.tensor = sq
                    n_replaced += 1
        target_items.append((name, ti_copy, sq))
        total_bytes += int(ti_copy.nbytes)

    # Shard independently by this target's actual quantized tensor sizes while preserving canonical order
    if split_max_gib > 0.0:
        max_bytes = int(split_max_gib * (1024 ** 3))
        new_shards: list[dict[str, Any]] = [{}]
        cur_bytes = 0
        for name, ti_copy, _ in target_items:
            if new_shards[-1] and cur_bytes + ti_copy.nbytes > max_bytes:
                new_shards.append({})
                cur_bytes = 0
            new_shards[-1][name] = ti_copy
            cur_bytes += int(ti_copy.nbytes)
        writer.tensors = new_shards
        writer.split_max_size = max_bytes
        shard_paths = writer.format_shard_names(out_path)
    else:
        writer.tensors = [{name: ti_copy for name, ti_copy, _ in target_items}]
        shard_paths = [out_path]

    sq_by_name = {name: sq for name, _, sq in target_items}
    tensor_plan: dict[str, tuple[int, bool, Any, Any]] = {}
    for s_idx, s_dict in enumerate(writer.tensors):
        s_items = list(s_dict.items())
        n_in = len(s_items)
        for pos, (name, ti_copy) in enumerate(s_items):
            tensor_plan[name] = (s_idx, pos == n_in - 1, ti_copy, sq_by_name[name])

    logging.info(
        "fanout target [%s]: %s (%d quantized/%d total tensors, %.2f GiB across %d shard(s))",
        label,
        out_path,
        n_replaced,
        len(target_items),
        total_bytes / (1024 ** 3),
        len(shard_paths),
    )

    return FanoutTarget(
        label=label,
        out_path=out_path,
        recipe_path=recipe_path,
        gguf_writer=writer,
        shard_paths=shard_paths,
        tensor_plan=tensor_plan,
        blend_key=blend_key,
        manifest_out=manifest_out,
        upload_hf_repo=str(spec.get("upload_hf_repo", "") or ""),
        upload_hf_subdir=str(spec.get("upload_hf_subdir", "") or ""),
        upload_hf_private=not bool(spec.get("upload_hf_public", False)),
        on_shard_complete=str(spec.get("on_shard_complete", "") or ""),
        delete_uploaded_shards=bool(spec.get("delete_uploaded_shards", False)),
        total_bytes=total_bytes,
        total_tensors=len(target_items),
    )


def _needs_imatrix_key(qtype_id: int) -> bool:
    from build_from_safetensors import GGML_TYPE_IDS

    return qtype_id not in (
        GGML_TYPE_IDS["f32"],
        GGML_TYPE_IDS["f16"],
        GGML_TYPE_IDS["bf16"],
        GGML_TYPE_IDS["q8_0"],
        GGML_TYPE_IDS["mxfp4"],
    )


def write_tensors_fanout(
    master_items: list[tuple[str, Any]],
    targets: list[FanoutTarget],
    *,
    shard_mgr: Any = None,
    compute_sha256: bool = False,
    progress_json: bool = False,
) -> None:
    """Single-stream 3-stage fan-out pipeline across N targets with quant deduplication."""
    import gguf
    from build_from_safetensors import (
        GGML_TYPE_IDS,
        _sha256_file,
        _upload_shard_to_hf,
    )
    from cuda_quant_bridge import (
        QA_CUDA_SRC_BF16,
        QA_CUDA_SRC_F16,
        QA_CUDA_SRC_F32,
        QA_CUDA_SRC_MXFP4,
        extract_native_source,
        read_native_rows,
    )
    from safetensors_provider import decode_streamed_chunk_to_f32, is_streamed_bytes, materialize_f32

    n_targets = len(targets)
    total_all_bytes = sum(t.total_bytes for t in targets)
    total_master = len(master_items)
    t_start = time.perf_counter()

    # Open all target GGUF files and write headers + KV + tensor info upfront
    for t in targets:
        t.out_path.parent.mkdir(parents=True, exist_ok=True)
        t.gguf_writer.write_header_to_file(path=t.out_path)
        t.gguf_writer.write_kv_data_to_file()
        t.gguf_writer.write_ti_data_to_file()
        assert t.gguf_writer.fout is not None
        for fout in t.gguf_writer.fout:
            t.gguf_writer.write_padding(fout, fout.tell())
        t.manifest_shards = [
            {"index": i + 1, "total": len(t.shard_paths), "filename": sp.name, "path": str(sp), "bytes": 0, "sha256": ""}
            for i, sp in enumerate(t.shard_paths)
        ]

    stop_event = threading.Event()
    errors: list[BaseException] = []
    err_lock = threading.Lock()
    prog_lock = threading.Lock()

    def record_error(exc: BaseException) -> None:
        with err_lock:
            errors.append(exc)
        stop_event.set()

    # Per-target progress counters & bounded writer queues
    t_written = [0] * n_targets
    t_done_tensors = [0] * n_targets
    t_cur_shard = [0] * n_targets
    last_emit_t = [0.0]

    def emit_progress(cur_name: str, force: bool = False) -> None:
        if not progress_json:
            return
        now = time.perf_counter()
        with prog_lock:
            if not force and (now - last_emit_t[0]) < 0.5:
                return
            last_emit_t[0] = now
            tot_w = sum(t_written)
            elapsed = max(1e-3, now - t_start)
            mbps = (tot_w / (1024 * 1024)) / elapsed
            rem = max(0, total_all_bytes - tot_w)
            eta_s = rem / max(1.0, tot_w / elapsed) if tot_w > 0 else 0.0
            rec: dict[str, Any] = {
                "stage": "quantizing",
                "tensor_idx": max(t_done_tensors) if t_done_tensors else 0,
                "tensor_total": total_master,
                "tensor_name": cur_name,
                "shard_idx": t_cur_shard[0] + 1,
                "shard_total": len(targets[0].shard_paths),
                "written_bytes": tot_w,
                "total_bytes": total_all_bytes,
                "pct": round(100.0 * tot_w / max(1, total_all_bytes), 2),
                "mb_per_s": round(mbps, 1),
                "elapsed_s": round(elapsed, 1),
                "eta_s": round(eta_s, 1),
                "fanout_targets": [
                    {
                        "label": targets[i].label,
                        "pct": round(100.0 * t_written[i] / max(1, targets[i].total_bytes), 2),
                        "written_bytes": t_written[i],
                        "total_bytes": targets[i].total_bytes,
                        "shard_idx": t_cur_shard[i] + 1,
                        "shard_total": len(targets[i].shard_paths),
                    }
                    for i in range(n_targets)
                ],
            }
            if shard_mgr is not None:
                rec["stream"] = shard_mgr.stats()
            print(f"[BUILD_PROGRESS] {json.dumps(rec)}", flush=True)

    # Start N per-target writer threads + optional async uploaders
    write_qs: list[queue.Queue[Any]] = [queue.Queue(maxsize=2) for _ in range(n_targets)]
    upload_pools: list[ThreadPoolExecutor | None] = []
    upload_futs: list[list[Future[None]]] = [[] for _ in range(n_targets)]

    for ti_idx, t in enumerate(targets):
        has_hook = bool(t.upload_hf_repo or t.on_shard_complete)
        upload_pools.append(ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"up_{ti_idx}") if has_hook else None)

    def make_finish_hook(ti_idx: int):
        t = targets[ti_idx]
        has_hook = bool(t.upload_hf_repo or t.on_shard_complete)

        def _hook(s_idx: int) -> None:
            sp = t.shard_paths[s_idx]
            sz = sp.stat().st_size if sp.exists() else 0
            sha = _sha256_file(sp) if (compute_sha256 or t.manifest_out is not None or has_hook) else ""
            t.manifest_shards[s_idx]["bytes"] = sz
            t.manifest_shards[s_idx]["sha256"] = sha
            if t.upload_hf_repo:
                _upload_shard_to_hf(sp, t.upload_hf_repo, t.upload_hf_subdir, private=t.upload_hf_private)
            if t.on_shard_complete:
                env = dict(os.environ)
                env.update({
                    "SHARD_PATH": str(sp),
                    "SHARD_NAME": sp.name,
                    "SHARD_INDEX": str(s_idx + 1),
                    "SHARD_TOTAL": str(len(t.shard_paths)),
                    "SHARD_BYTES": str(sz),
                    "SHARD_SHA256": sha,
                    "TARGET_LABEL": t.label,
                })
                subprocess.run(t.on_shard_complete, shell=True, check=True, env=env)
            if t.delete_uploaded_shards and has_hook:
                try:
                    sp.unlink(missing_ok=True)
                    logging.info("fanout[%s]: deleted uploaded shard %s", t.label, sp.name)
                except OSError as exc:
                    logging.warning("fanout[%s]: failed deleting shard %s: %s", t.label, sp.name, exc)

        return _hook

    def writer_worker(ti_idx: int) -> None:
        t = targets[ti_idx]
        wq = write_qs[ti_idx]
        up_pool = upload_pools[ti_idx]
        finish_hook = make_finish_hook(ti_idx)
        active_start: int | None = None
        try:
            while True:
                item = wq.get()
                if item is None:
                    break
                if stop_event.is_set():
                    continue
                op = item[0]
                if op == "whole":
                    _, s_idx, is_last, name, ti_obj, buf = item
                    fout = t.gguf_writer.fout[s_idx]
                    start = fout.tell()
                    buf.tofile(fout)
                    wrote = fout.tell() - start
                    if wrote != ti_obj.nbytes:
                        raise ValueError(f"fanout[{t.label}] tensor {name!r} wrote {wrote}B, expected {ti_obj.nbytes}B")
                    t.gguf_writer.write_padding(fout, ti_obj.nbytes)
                    ti_obj.tensor = None
                    del buf
                    with prog_lock:
                        t_written[ti_idx] += int(ti_obj.nbytes)
                        t_done_tensors[ti_idx] += 1
                        t_cur_shard[ti_idx] = s_idx
                    emit_progress(name, force=(is_last or t_done_tensors[ti_idx] == t.total_tensors))
                    if is_last:
                        fout.flush()
                        fout.close()
                        t.gguf_writer.fout[s_idx] = None
                        if up_pool is not None:
                            upload_futs[ti_idx].append(up_pool.submit(finish_hook, s_idx))
                        else:
                            sp = t.shard_paths[s_idx]
                            t.manifest_shards[s_idx]["bytes"] = sp.stat().st_size if sp.exists() else 0
                            if compute_sha256 or t.manifest_out is not None:
                                t.manifest_shards[s_idx]["sha256"] = _sha256_file(sp)
                elif op == "chunk":
                    _, s_idx, name, buf = item
                    fout = t.gguf_writer.fout[s_idx]
                    if active_start is None:
                        active_start = fout.tell()
                    buf.tofile(fout)
                    with prog_lock:
                        t_written[ti_idx] += int(buf.nbytes)
                        t_cur_shard[ti_idx] = s_idx
                    del buf
                    emit_progress(name, force=False)
                elif op == "chunk_end":
                    _, s_idx, is_last, name, ti_obj = item
                    fout = t.gguf_writer.fout[s_idx]
                    wrote = fout.tell() - (active_start if active_start is not None else fout.tell())
                    active_start = None
                    if wrote != ti_obj.nbytes:
                        raise ValueError(f"fanout[{t.label}] chunked tensor {name!r} wrote {wrote}B, expected {ti_obj.nbytes}B")
                    t.gguf_writer.write_padding(fout, ti_obj.nbytes)
                    ti_obj.tensor = None
                    with prog_lock:
                        t_done_tensors[ti_idx] += 1
                        t_cur_shard[ti_idx] = s_idx
                    emit_progress(name, force=(is_last or t_done_tensors[ti_idx] == t.total_tensors))
                    if is_last:
                        fout.flush()
                        fout.close()
                        t.gguf_writer.fout[s_idx] = None
                        if up_pool is not None:
                            upload_futs[ti_idx].append(up_pool.submit(finish_hook, s_idx))
                        else:
                            sp = t.shard_paths[s_idx]
                            t.manifest_shards[s_idx]["bytes"] = sp.stat().st_size if sp.exists() else 0
                            if compute_sha256 or t.manifest_out is not None:
                                t.manifest_shards[s_idx]["sha256"] = _sha256_file(sp)
        except BaseException as exc:
            record_error(exc)

    w_threads = [
        threading.Thread(target=writer_worker, args=(i,), name=f"gguf_w{i}", daemon=True)
        for i in range(n_targets)
    ]
    for wt in w_threads:
        wt.start()

    # Stage 1: Single shared Reader thread (reads each input shard / raw tensor ONCE!)
    read_q: queue.Queue[Any] = queue.Queue(maxsize=2)

    def reader_worker() -> None:
        try:
            for g_idx, (name, master_ti) in enumerate(master_items):
                if stop_event.is_set():
                    break
                active_targets = [i for i, t in enumerate(targets) if name in t.tensor_plan]
                if not active_targets:
                    if shard_mgr is not None:
                        shard_mgr.release_tensor(g_idx)
                    continue

                if shard_mgr is not None:
                    shard_mgr.wait_for_tensor(g_idx)

                src_lazy = master_ti.tensor
                shape = tuple(master_ti.shape)
                src_dtype = master_ti.dtype

                # Giant chunked tensors (_StreamedBytes / LazyChunkedTensor) stream chunk-by-chunk
                if is_streamed_bytes(src_lazy) or isinstance(src_lazy, gguf.LazyChunkedTensor):
                    read_q.put(("chunked", g_idx, name, src_lazy, shape, src_dtype, active_targets))
                    continue

                # Determine whether all quantized targets can consume a single native CUDA source
                need_raw = any(targets[i].tensor_plan[name][3] is None for i in active_targets)
                sqs = [targets[i].tensor_plan[name][3] for i in active_targets if targets[i].tensor_plan[name][3] is not None]

                if not sqs:
                    # Every target uses raw passthrough
                    if isinstance(src_lazy, gguf.LazyBase):
                        eager = gguf.LazyNumpyTensor.to_eager(src_lazy)
                    else:
                        eager = src_lazy
                    master_ti.tensor = None
                    if shard_mgr is not None:
                        shard_mgr.release_tensor(g_idx)
                    read_q.put(("raw_only", g_idx, name, eager, active_targets))
                    continue

                # Try native CUDA fast path when all quantized targets support CUDA on native source
                nsrc = extract_native_source(src_lazy, shape)
                can_native_cuda = (
                    nsrc is not None
                    and all(sq.cuda_quant is not None and sq.cuda_quant.supports_type(sq.qtype_id) for sq in sqs)
                    and (not need_raw or nsrc.fmt in (QA_CUDA_SRC_MXFP4, QA_CUDA_SRC_BF16, QA_CUDA_SRC_F16, QA_CUDA_SRC_F32))
                )
                if can_native_cuda and nsrc is not None:
                    n_rows = sqs[0].n_rows
                    w_arr, s_arr = read_native_rows(nsrc, 0, n_rows)
                    master_ti.tensor = None
                    if shard_mgr is not None:
                        shard_mgr.release_tensor(g_idx)
                    read_q.put(("native_cuda", g_idx, name, (nsrc.fmt, w_arr, s_arr), active_targets))
                    continue

                # General fallback: materialize FP32 once (and raw if any target passes through)
                class _TiWrap:
                    def __init__(self, t_obj: Any) -> None:
                        self.tensor = t_obj

                raw_eager = None
                if need_raw:
                    raw_eager = gguf.LazyNumpyTensor.to_eager(src_lazy) if isinstance(src_lazy, gguf.LazyBase) else src_lazy
                f32 = materialize_f32(_TiWrap(src_lazy))
                f32 = np.ascontiguousarray(f32.reshape(sqs[0].n_rows, sqs[0].ne0), dtype=np.float32)
                master_ti.tensor = None
                if shard_mgr is not None:
                    shard_mgr.release_tensor(g_idx)
                read_q.put(("f32", g_idx, name, (f32, raw_eager), active_targets))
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

    r_thread = threading.Thread(target=reader_worker, name="st_fanout_reader", daemon=True)
    r_thread.start()

    dedup_hits = 0
    dedup_total = 0

    # Stage 2: Main thread — deduplicated CUDA/CPU quantization + fan-out
    try:
        while True:
            item = read_q.get()
            if item is None:
                break
            if stop_event.is_set():
                break
            mode = item[0]

            if mode == "raw_only":
                _, g_idx, name, eager, active_targets = item
                for i in active_targets:
                    s_idx, is_last, ti_obj, _ = targets[i].tensor_plan[name]
                    write_qs[i].put(("whole", s_idx, is_last, name, ti_obj, eager))
                del eager

            elif mode == "native_cuda":
                _, g_idx, name, (fmt, w_arr, s_arr), active_targets = item
                cache: dict[tuple[Any, ...], np.ndarray] = {}
                raw_view: np.ndarray | None = None
                for i in active_targets:
                    s_idx, is_last, ti_obj, sq = targets[i].tensor_plan[name]
                    if sq is None:
                        if raw_view is None:
                            if fmt == QA_CUDA_SRC_MXFP4:
                                # Re-interleave MXFP4 scale + packed nibbles into ggml block_mxfp4 (1B E8M0 + 16B qs)
                                # Note: read_native_rows returns (blocks_u8, scales_u8) -> pack per 32-elem block
                                sb = np.ascontiguousarray(s_arr, dtype=np.uint8).reshape(-1, 1)
                                wb = np.ascontiguousarray(w_arr, dtype=np.uint8).reshape(-1, 16)
                                raw_view = np.ascontiguousarray(np.concatenate([sb, wb], axis=1)).reshape(-1)
                            else:
                                raw_view = np.ascontiguousarray(w_arr).view(np.uint8).reshape(-1)
                        write_qs[i].put(("whole", s_idx, is_last, name, ti_obj, raw_view))
                        continue
                    key = (sq.qtype_id, targets[i].blend_key if _needs_imatrix_key(sq.qtype_id) else "")
                    dedup_total += 1
                    if key in cache:
                        dedup_hits += 1
                        dst = cache[key]
                    else:
                        dst, _ = sq.quantize_prepared("native_cuda", (fmt, w_arr, s_arr))
                        cache[key] = dst
                    write_qs[i].put(("whole", s_idx, is_last, name, ti_obj, dst))
                freed = int(w_arr.nbytes)
                del cache, raw_view, w_arr, s_arr
                if freed >= 256 * 1024 * 1024:
                    try:
                        ctypes.CDLL("libc.so.6").malloc_trim(0)
                    except Exception:
                        pass

            elif mode == "f32":
                _, g_idx, name, (f32, raw_eager), active_targets = item
                cache = {}
                for i in active_targets:
                    s_idx, is_last, ti_obj, sq = targets[i].tensor_plan[name]
                    if sq is None:
                        write_qs[i].put(("whole", s_idx, is_last, name, ti_obj, raw_eager))
                        continue
                    key = (sq.qtype_id, targets[i].blend_key if _needs_imatrix_key(sq.qtype_id) else "")
                    dedup_total += 1
                    if key in cache:
                        dedup_hits += 1
                        dst = cache[key]
                    else:
                        dst, _ = sq.quantize_prepared("f32", f32)
                        cache[key] = dst
                    write_qs[i].put(("whole", s_idx, is_last, name, ti_obj, dst))
                freed = int(f32.nbytes)
                del cache, f32, raw_eager
                if freed >= 256 * 1024 * 1024:
                    try:
                        ctypes.CDLL("libc.so.6").malloc_trim(0)
                    except Exception:
                        pass

            elif mode == "chunked":
                _, g_idx, name, src_lazy, shape, src_dtype, active_targets = item
                # Stream each chunk ONCE and fan out deduplicated quantized chunks to all targets!
                try:
                    if is_streamed_bytes(src_lazy):
                        chunk_iter = src_lazy._chunks()
                        is_streamed = True
                    else:
                        chunk_iter = (fn() for fn in src_lazy._chunks)
                        is_streamed = False

                    row_offset = 0
                    for raw_ch in chunk_iter:
                        if stop_event.is_set():
                            break
                        ch_cache: dict[tuple[Any, ...], np.ndarray] = {}
                        f32_ch: np.ndarray | None = None
                        c_rows = 0

                        for i in active_targets:
                            s_idx, _, ti_obj, sq = targets[i].tensor_plan[name]
                            if sq is None:
                                # Raw passthrough chunk
                                raw_u8 = np.ascontiguousarray(raw_ch).view(np.uint8).reshape(-1)
                                write_qs[i].put(("chunk", s_idx, name, raw_u8))
                                continue

                            n_experts = max(1, sq.n_rows // sq.rows_per_expert)
                            has_imat = sq.imatrix is not None and len(sq.imatrix) == sq.ne0 * n_experts
                            key = (sq.qtype_id, targets[i].blend_key if _needs_imatrix_key(sq.qtype_id) else "")
                            dedup_total += 1
                            if key in ch_cache:
                                dedup_hits += 1
                                c_dst = ch_cache[key]
                            else:
                                c_dst = None
                                if (
                                    is_streamed
                                    and src_dtype == gguf.GGMLQuantizationType.BF16
                                    and sq.cuda_quant is not None
                                    and sq.cuda_quant.supports_type(sq.qtype_id)
                                    and n_experts == 1
                                ):
                                    u8 = np.ascontiguousarray(raw_ch, dtype=np.uint8).reshape(-1)
                                    c_rows = int(u8.size // (sq.ne0 * 2))
                                    buf = np.empty(sq.row_bytes * c_rows, dtype=np.uint8)
                                    ok = sq.cuda_quant.quantize_rows(
                                        sq.qtype_id,
                                        QA_CUDA_SRC_BF16,
                                        u8,
                                        None,
                                        buf,
                                        c_rows,
                                        sq.ne0,
                                        c_rows,
                                        sq.imatrix if has_imat else None,
                                        1 if has_imat else 0,
                                    )
                                    if ok:
                                        c_dst = buf
                                    del u8
                                if c_dst is None:
                                    if f32_ch is None:
                                        if is_streamed:
                                            f32_ch = decode_streamed_chunk_to_f32(raw_ch, src_dtype, sq.ne0)
                                        elif isinstance(raw_ch, torch.Tensor):
                                            f32_ch = raw_ch.detach().to(torch.float32).cpu().contiguous().numpy()
                                        else:
                                            f32_ch = np.ascontiguousarray(raw_ch, dtype=np.float32)
                                    c_dst, c_rows = sq.quantize_chunk_rows(
                                        f32_ch, row_offset, has_imat, sq.imatrix if has_imat else None, n_experts
                                    )
                                ch_cache[key] = c_dst
                            write_qs[i].put(("chunk", s_idx, name, c_dst))

                        if c_rows == 0 and f32_ch is not None:
                            c_rows = int(f32_ch.shape[0])
                        row_offset += c_rows
                        del ch_cache, f32_ch, raw_ch

                    for i in active_targets:
                        s_idx, is_last, ti_obj, _ = targets[i].tensor_plan[name]
                        write_qs[i].put(("chunk_end", s_idx, is_last, name, ti_obj))
                finally:
                    if shard_mgr is not None:
                        shard_mgr.release_tensor(g_idx)

    except BaseException as exc:
        record_error(exc)
    finally:
        for wq in write_qs:
            while True:
                try:
                    wq.put(None, timeout=0.2)
                    break
                except queue.Full:
                    if stop_event.is_set():
                        try:
                            wq.get_nowait()
                        except queue.Empty:
                            pass
        r_thread.join()
        for wt in w_threads:
            wt.join()

        for ti_idx, t in enumerate(targets):
            if t.gguf_writer.fout is not None:
                for i, f in enumerate(t.gguf_writer.fout):
                    if f is not None:
                        try:
                            f.close()
                        except Exception:
                            pass
                        t.gguf_writer.fout[i] = None
                t.gguf_writer.fout = None
            up_pool = upload_pools[ti_idx]
            if up_pool is not None:
                try:
                    for fut in upload_futs[ti_idx]:
                        fut.result()
                except BaseException as exc:
                    record_error(exc)
                finally:
                    up_pool.shutdown(wait=True)

    if errors:
        raise errors[0]

    for t in targets:
        t.gguf_writer.state = gguf.WriterState.WEIGHTS

    if dedup_total > 0:
        logging.info(
            "fanout: completed %d targets in %.1fs (quant dedup saved %d/%d ops = %.1f%%)",
            n_targets,
            time.perf_counter() - t_start,
            dedup_hits,
            dedup_total,
            100.0 * dedup_hits / dedup_total,
        )
