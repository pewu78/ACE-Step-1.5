"""Shared CUDA device parsing, validation, and multi-GPU discovery helpers."""

import argparse
import re
from typing import Optional

import torch
from loguru import logger

_CUDA_INDEX_RE = re.compile(r"^cuda:(\d+)$")
_BASE_DEVICES = ("auto", "cuda", "mps", "xpu", "cpu")
_FLASH_ATTN_DEVICE_SUPPORT: dict[int, bool] = {}


def is_cuda_device(device: object) -> bool:
    """Return whether ``device`` refers to a CUDA device (``cuda`` or ``cuda:<N>``)."""
    if device is None:
        return False
    if isinstance(device, torch.device):
        return device.type == "cuda"
    normalized = str(device).strip().lower()
    return normalized == "cuda" or _CUDA_INDEX_RE.match(normalized) is not None


def get_cuda_device_index(device: object, default: int = 0) -> int:
    """Return the CUDA device index implied by ``device``, or ``default``."""
    if isinstance(device, torch.device):
        if device.type == "cuda":
            return default if device.index is None else device.index
        return default
    if device is None:
        return default
    match = _CUDA_INDEX_RE.match(str(device).strip().lower())
    if match is not None:
        return int(match.group(1))
    return default


def validate_cuda_device_index(device: str) -> str:
    """Clamp out-of-range ``cuda:<N>`` device strings back to ``cuda:0``."""
    if not is_cuda_device(device):
        return device
    try:
        if not torch.cuda.is_available():
            return device
        count = torch.cuda.device_count()
    except Exception:
        return device
    if isinstance(count, int) and count > 0:
        idx = get_cuda_device_index(device)
        if idx >= count:
            logger.warning(
                f"Requested CUDA device '{device}' (index {idx}) is out of range "
                f"(available GPUs: {count}). Falling back to 'cuda:0'."
            )
            return "cuda:0"
    return device


def resolve_lm_device(lm_device: Optional[str], dit_device: str) -> str:
    """Resolve the effective 5Hz LM device from an optional override and DiT device."""
    if lm_device is None:
        return dit_device
    cleaned = lm_device.strip()
    if not cleaned or cleaned.lower() == "same":
        return dit_device
    return cleaned


def _resolve_auto_device(device: object) -> object:
    """Map ``'auto'`` to ``'cuda:0'`` when CUDA is available."""
    if isinstance(device, str) and device.strip().lower() == "auto":
        try:
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return device


def are_split_cuda_devices(dit_device: object, lm_device: object) -> bool:
    """Return True when DiT and LM target distinct CUDA GPU indices."""
    dit_resolved = _resolve_auto_device(dit_device)
    lm_resolved = _resolve_auto_device(lm_device)
    if not (is_cuda_device(dit_resolved) and is_cuda_device(lm_resolved)):
        return False
    return get_cuda_device_index(dit_resolved) != get_cuda_device_index(lm_resolved)


def list_cuda_devices() -> list[tuple[int, str, float]]:
    """Return ``[(index, name, total_gb), ...]`` for all available CUDA GPUs."""
    try:
        if not torch.cuda.is_available():
            return []
        count = torch.cuda.device_count()
        if not isinstance(count, int) or count <= 0:
            return []
        devices: list[tuple[int, str, float]] = []
        for idx in range(count):
            name = torch.cuda.get_device_name(idx)
            total_gb = torch.cuda.get_device_properties(idx).total_memory / (1024**3)
            devices.append((idx, name, total_gb))
        return devices
    except Exception:
        return []


def build_device_dropdown_choices(include_same: bool = False) -> list[tuple[str, str]]:
    """Build Gradio dropdown choices, appending indexed CUDA GPUs on multi-GPU hosts."""
    choices: list[tuple[str, str]] = [(name, name) for name in _BASE_DEVICES]
    cuda_devices = list_cuda_devices()
    if len(cuda_devices) > 1:
        indexed = [
            (f"cuda:{idx} — {name} ({gb:.1f} GB)", f"cuda:{idx}")
            for idx, name, gb in cuda_devices
        ]
        choices[2:2] = indexed
    if include_same:
        choices.insert(0, ("Same as DiT", "same"))
    return choices


def validate_device_arg(value: str, *, allow_same: bool = False) -> str:
    """Validate CLI ``--device`` / ``--lm_device`` arguments for argparse."""
    normalized = (value or "").strip().lower()
    allowed = set(_BASE_DEVICES)
    if allow_same:
        allowed.add("same")
    if normalized in allowed or _CUDA_INDEX_RE.match(normalized) is not None:
        return normalized
    raise argparse.ArgumentTypeError(
        f"Invalid device '{value}'. Expected one of {sorted(allowed)} or 'cuda:<index>'."
    )


def cuda_device_supports_flash_attn(device_index: int = 0) -> bool:
    """Return whether ``flash_attn`` has compiled kernels for ``cuda:{device_index}``."""
    if device_index in _FLASH_ATTN_DEVICE_SUPPORT:
        return _FLASH_ATTN_DEVICE_SUPPORT[device_index]
    try:
        if not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability(device_index)
        if major < 8:
            return False
        import flash_attn
    except ImportError:
        return False
    except Exception:
        return False

    flash_attn_func = getattr(flash_attn, "flash_attn_func", None)
    if flash_attn_func is None:
        return True

    try:
        with torch.cuda.device(device_index):
            q = torch.empty((1, 1, 1, 64), device=f"cuda:{device_index}", dtype=torch.bfloat16)
            flash_attn_func(q, q, q)
            torch.cuda.synchronize(device_index)
        _FLASH_ATTN_DEVICE_SUPPORT[device_index] = True
        return True
    except RuntimeError as exc:
        summary = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        logger.warning(
            f"flash_attn kernel is unsupported on cuda:{device_index} ({summary}); "
            "falling back to SDPA."
        )
        _FLASH_ATTN_DEVICE_SUPPORT[device_index] = False
        return False
