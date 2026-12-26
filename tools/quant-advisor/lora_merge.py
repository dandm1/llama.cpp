"""Lazy on-the-fly PEFT LoRA adapter merge for safetensors_provider.py and build_from_safetensors.py.

Hooks `model.model_tensors` BEFORE `model.prepare_tensors()` so every architecture-specific
transform (MXFP8 UE8M0 block dequantization, MLA `kv_b_proj` splitting into `attn_k_b`/`attn_v_b`,
RoPE permutations, shared-input merges, MoE expert stacking) runs on the exact merged weight
`W' = W + lora_scale * (alpha / r) * (B @ A)` lazily, one tensor at a time, with zero second
full-precision checkpoint on disk.
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import torch


_LORA_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?P<base>.+?)\.(?P<ab>lora_A|lora_B)(?:\.[^.]+)?\.weight$"
)


def _normalize_hf_module_key(raw_base: str) -> str:
    """Normalize PEFT module prefix to match `conversion/base.py`'s `model.model_tensors` keys."""
    name = raw_base
    if name.startswith("base_model.model."):
        name = name[len("base_model.model.") :]
    if "language_model." in name:
        name = name.replace("language_model.", "")
    return f"{name}.weight"


def _resolve_adapter_files(lora_path: Path) -> tuple[Path, Path | None]:
    """Accept either an adapter directory or a direct path to adapter_model.safetensors."""
    if lora_path.is_dir():
        st_file = lora_path / "adapter_model.safetensors"
        cfg_file = lora_path / "adapter_config.json"
        if not st_file.is_file():
            raise FileNotFoundError(f"adapter_model.safetensors not found in {lora_path}")
        return st_file, cfg_file if cfg_file.is_file() else None
    if lora_path.is_file():
        cfg_file = lora_path.parent / "adapter_config.json"
        return lora_path, cfg_file if cfg_file.is_file() else None
    raise FileNotFoundError(f"LoRA path not found: {lora_path}")


def _lookup_pattern(pattern_dict: dict[str, Any], module_name: str, default_val: float) -> float:
    for pat, val in pattern_dict.items():
        if re.search(pat, module_name):
            return float(val)
    return float(default_val)


def load_peft_lora_pairs(
    lora_path: Path,
    lora_scale: float = 1.0,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    """Load PEFT LoRA A/B pairs into CPU float32 keyed by normalized HF `.weight` tensor name."""
    from safetensors.torch import load_file

    st_file, cfg_file = _resolve_adapter_files(lora_path)
    cfg: dict[str, Any] = {}
    if cfg_file is not None:
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))

    default_r = float(cfg.get("r", 16))
    default_alpha = float(cfg.get("lora_alpha", default_r))
    use_rslora = bool(cfg.get("use_rslora", False))
    rank_pattern = cfg.get("rank_pattern") or {}
    alpha_pattern = cfg.get("alpha_pattern") or {}

    raw_tensors = load_file(str(st_file), device="cpu")
    by_base: dict[str, dict[str, torch.Tensor]] = {}

    for key, tensor in raw_tensors.items():
        m = _LORA_KEY_RE.match(key)
        if not m:
            continue
        base = m.group("base")
        ab = m.group("ab")
        by_base.setdefault(base, {})[ab] = tensor.detach().to(torch.float32)

    pairs: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for base, ab_map in by_base.items():
        if "lora_A" not in ab_map or "lora_B" not in ab_map:
            continue
        a_t = ab_map["lora_A"]
        b_t = ab_map["lora_B"]
        r_val = float(a_t.shape[0]) if a_t.ndim == 2 else _lookup_pattern(rank_pattern, base, default_r)
        alpha_val = _lookup_pattern(alpha_pattern, base, default_alpha)
        denom = math.sqrt(r_val) if use_rslora else r_val
        eff_scale = float(lora_scale) * (alpha_val / max(denom, 1e-8))
        hf_weight_name = _normalize_hf_module_key(base)
        pairs[hf_weight_name] = (a_t, b_t, eff_scale)

    if not pairs:
        raise ValueError(f"No valid lora_A/lora_B pairs found in {st_file}")
    return pairs


def attach_lazy_lora(model: Any, lora_path: Path, lora_scale: float = 1.0) -> int:
    """Wrap matching tensors in `model.model_tensors` with lazy on-the-fly LoRA merge.

    Must be called AFTER `model.__init__()` and BEFORE `model.prepare_tensors()`.
    Returns the number of base tensors hooked (raises ValueError if 0 matched).
    """
    from conversion.base import LazyTorchTensor

    pairs = load_peft_lora_pairs(lora_path, lora_scale=lora_scale)
    matched = 0

    for hf_name, (a_t, b_t, eff_scale) in pairs.items():
        orig_gen = model.model_tensors.get(hf_name)
        if orig_gen is None:
            continue

        def _make_wrapped_gen(gen_fn: Any, lora_a: torch.Tensor, lora_b: torch.Tensor, scale: float, tname: str):
            def _wrapped() -> torch.Tensor:
                base_t = gen_fn()

                def _merge(w: torch.Tensor) -> torch.Tensor:
                    delta = (lora_b @ lora_a) * scale
                    if tuple(delta.shape) != tuple(w.shape):
                        raise ValueError(
                            f"LoRA shape mismatch on {tname}: base={tuple(w.shape)} vs B@A={tuple(delta.shape)}"
                        )
                    return w.to(torch.float32) + delta

                if isinstance(base_t, LazyTorchTensor):
                    return LazyTorchTensor(
                        meta=LazyTorchTensor.meta_with_dtype_and_shape(torch.float32, tuple(base_t.shape)),
                        args=(base_t,),
                        func=_merge,
                    )
                return _merge(base_t)

            return _wrapped

        model.model_tensors[hf_name] = _make_wrapped_gen(orig_gen, a_t, b_t, eff_scale, hf_name)
        matched += 1

    if matched == 0:
        sample_lora = sorted(pairs.keys())[:5]
        sample_model = sorted(model.model_tensors.keys())[:5]
        raise ValueError(
            f"LoRA adapter {lora_path} matched 0 tensors in model! "
            f"Sample LoRA keys={sample_lora}, sample model keys={sample_model}"
        )

    logging.info(
        "Attached lazy on-the-fly LoRA merge from %s (scale=%.3f): %d/%d adapter tensors matched",
        lora_path,
        lora_scale,
        matched,
        len(pairs),
    )
    return matched
