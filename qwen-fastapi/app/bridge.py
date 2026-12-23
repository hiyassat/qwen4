"""Bridge to the parent Qwen project (generation, config, modalities)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from app.config import settings

logger = logging.getLogger(__name__)

_qwen_ready: bool | None = None
_qwen_error: str | None = None


def qwen_project_root() -> Path:
    return settings.qwen_project_root.resolve()


def _ensure_qwen_path() -> None:
    root = qwen_project_root()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    venv_lib = root / ".venv" / "lib"
    if venv_lib.is_dir():
        for py_dir in sorted(venv_lib.glob("python*/site-packages"), reverse=True):
            sp = str(py_dir)
            if sp not in sys.path:
                sys.path.insert(0, sp)


def check_qwen_available() -> tuple[bool, str | None]:
    global _qwen_ready, _qwen_error
    if _qwen_ready is not None:
        return _qwen_ready, _qwen_error
    if not settings.qwen_enabled:
        _qwen_ready = False
        _qwen_error = "Qwen bridge disabled"
        return _qwen_ready, _qwen_error
    if not qwen_project_root().is_dir():
        _qwen_ready = False
        _qwen_error = f"Qwen project not found: {qwen_project_root()}"
        return _qwen_ready, _qwen_error
    try:
        _ensure_qwen_path()
        import os

        import config as qwen_config  # noqa: F401

        hf_cache = getattr(qwen_config, "HF_CACHE", None)
        if hf_cache:
            os.environ.setdefault("HF_HOME", str(hf_cache))

        from generation import chat, chat_ocr, chat_omni  # noqa: F401

        _qwen_ready = True
        _qwen_error = None
    except Exception as exc:
        _qwen_ready = False
        _qwen_error = str(exc)
        logger.warning("Qwen bridge unavailable: %s", exc)
    return _qwen_ready, _qwen_error


def require_qwen() -> None:
    ok, err = check_qwen_available()
    if not ok:
        raise RuntimeError(err or "Qwen is not available")
    ensure_gpu_ready()


def get_device_info() -> dict:
    """Report PyTorch CUDA visibility (same check used by model_loader.py / generation.py)."""
    _ensure_qwen_path()
    import torch

    cuda = torch.cuda.is_available()
    info: dict = {
        "cuda_available": cuda,
        "inference_device": "cuda" if cuda else "cpu",
        "dtype": "bfloat16" if cuda else "float32",
    }
    if cuda:
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
        props = torch.cuda.get_device_properties(0)
        info["vram_gb"] = round(props.total_memory / 1e9, 2)
    loaded = get_loaded_model_device()
    if loaded:
        info["loaded_model_device"] = loaded
    return info


def get_loaded_model_device() -> str | None:
    """After first request loads weights, report where the model actually lives."""
    try:
        _ensure_qwen_path()
        import model_loader

        model = getattr(model_loader, "_model", None)
        if model is not None:
            return str(next(model.parameters()).device)
    except Exception:
        pass
    return None


def ensure_gpu_ready() -> None:
    if not settings.require_cuda:
        return
    info = get_device_info()
    if not info["cuda_available"]:
        raise RuntimeError(
            "CUDA GPU required but not available. PyTorch sees inference_device=cpu. "
            "Install CUDA PyTorch (see ../requirements.txt) and verify nvidia-smi."
        )
