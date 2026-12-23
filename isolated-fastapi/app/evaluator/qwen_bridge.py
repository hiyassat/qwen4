"""Bridge to the parent Qwen project for OCR and multimodal inference."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

from app.config import settings
from app.evaluator.gpu_lock import gpu_inference_lock
from app.evaluator.ocr_cache import get_cached, put_cached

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
        _qwen_error = "Qwen bridge disabled in settings"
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

        from generation import chat, chat_ocr  # noqa: F401
        from ocr_pipeline import extract_ocr_text  # noqa: F401

        _qwen_ready = True
        _qwen_error = None
    except Exception as exc:
        _qwen_ready = False
        _qwen_error = str(exc)
        logger.warning("Qwen bridge unavailable: %s", exc)
    return _qwen_ready, _qwen_error


def parent_assess_ocr_quality(text: str) -> dict[str, Any] | None:
    _ensure_qwen_path()
    try:
        from ocr_postprocess import assess_ocr_quality as parent_assess

        return parent_assess(text)
    except Exception:
        return None


def extract_text_from_file(path: Path, session_base: str) -> tuple[str, str, dict[str, Any]]:
    """
    Extract plain text using unified OCR pipeline.
    Returns (text, method, quality_meta).
    """
    cached = get_cached(path)
    if cached is not None:
        text, method, meta = cached
        return text, method, meta or {}

    ok, err = check_qwen_available()
    if not ok:
        raise RuntimeError(err or "Qwen not available")

    _ensure_qwen_path()
    suf = path.suffix.lower()
    abs_path = str(path.resolve())

    if suf in (".txt", ".md"):
        text = path.read_text(encoding="utf-8", errors="replace")
        return text, "text", {}
    if suf == ".docx":
        from government_check.docx_text import read_docx_as_plain_text

        text = read_docx_as_plain_text(path)
        put_cached(path, text, "docx")
        return text, "docx", {}

    with gpu_inference_lock():
        from ocr_pipeline import extract_ocr_text

        text, method, meta = extract_ocr_text(
            abs_path,
            session_base,
            max_attempts=settings.evaluator_image_ocr_max_attempts,
            max_new_tokens=settings.qwen_image_ocr_max_tokens,
        )
        put_cached(path, text, method, quality_meta=meta)
        return text, method, meta


def run_qwen_chat(messages: list, session_id: str, max_new_tokens: int) -> str:
    ok, err = check_qwen_available()
    if not ok:
        raise RuntimeError(err or "Qwen not available")
    _ensure_qwen_path()
    from generation import chat

    with gpu_inference_lock():
        return chat(
            messages,
            session_id,
            enable_thinking=False,
            max_new_tokens=max_new_tokens,
            strip_answer=True,
        )


def prewarm_qwen() -> tuple[bool, str | None]:
    """Load Qwen model weights once at startup to avoid cold-start latency."""
    ok, err = check_qwen_available()
    if not ok:
        return False, err
    try:
        _ensure_qwen_path()
        from generation import chat

        with gpu_inference_lock():
            chat(
                [{"role": "user", "content": [{"type": "text", "text": "ping"}]}],
                "prewarm",
                enable_thinking=False,
                max_new_tokens=4,
                strip_answer=True,
            )
        return True, None
    except Exception as exc:
        logger.warning("Qwen prewarm failed: %s", exc)
        return False, str(exc)
