from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from app.config import settings


def file_content_hash(path: Path) -> str:
    version = (settings.evaluator_ocr_cache_version or "1").encode("utf-8")
    raw = path.read_bytes()
    return hashlib.sha256(version + b":" + raw).hexdigest()


def _cache_path(content_hash: str) -> Path:
    root = settings.evaluator_ocr_cache_dir
    return root / content_hash[:2] / f"{content_hash}.json"


def get_cached(path: Path) -> tuple[str, str, dict[str, Any] | None] | None:
    if not settings.evaluator_ocr_cache_enabled:
        return None
    try:
        key = file_content_hash(path)
        cache_file = _cache_path(key)
        if not cache_file.is_file():
            return None
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        text = str(data.get("text", ""))
        method = str(data.get("method", "cache"))
        meta = data.get("quality_meta")
        return text, f"{method}_cache", meta if isinstance(meta, dict) else None
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def put_cached(
    path: Path,
    text: str,
    method: str,
    *,
    quality_meta: dict[str, Any] | None = None,
) -> None:
    if not settings.evaluator_ocr_cache_enabled:
        return
    if method in ("text", "fallback_text"):
        return
    try:
        key = file_content_hash(path)
        cache_file = _cache_path(key)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"text": text, "method": method}
        if quality_meta:
            payload["quality_meta"] = quality_meta
        cache_file.write_text(
            json.dumps(payload, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError:
        pass
