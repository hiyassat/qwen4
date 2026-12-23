from __future__ import annotations

import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from app.config import settings


def _safe_suffix(filename: str | None, default: str = "") -> str:
    if not filename:
        return default
    suffix = Path(filename).suffix
    cleaned = re.sub(r"[^a-zA-Z0-9_\.]", "", suffix)
    return cleaned if len(cleaned) <= 16 else default


def is_upload_file(obj: Any) -> bool:
    return (
        obj is not None
        and hasattr(obj, "read")
        and hasattr(obj, "filename")
        and bool(obj.filename and str(obj.filename).strip())
    )


async def read_upload(upload: Any, *, max_bytes: int | None = None) -> tuple[str, bytes]:
    limit = max_bytes if max_bytes is not None else settings.max_upload_bytes
    if hasattr(upload, "seek"):
        try:
            await upload.seek(0)
        except Exception:
            pass
    data = await upload.read()
    if len(data) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"File {upload.filename!r} exceeds max size ({limit} bytes)",
        )
    return upload.filename or "file", data


async def save_upload(upload: Any, *, max_bytes: int | None = None) -> Path | None:
    if not is_upload_file(upload):
        return None
    name, data = await read_upload(upload, max_bytes=max_bytes)
    suffix = _safe_suffix(name)
    settings.ensure_dirs()
    path = settings.upload_dir / f"{uuid.uuid4().hex}{suffix}"
    path.write_bytes(data)
    return path


async def save_uploads(uploads: Any) -> list[Path]:
    if not uploads:
        return []
    if not isinstance(uploads, (list, tuple)):
        uploads = [uploads]
    results: list[Path] = []
    for u in uploads:
        p = await save_upload(u)
        if p:
            results.append(p)
    return results


def write_bytes(data: bytes, filename: str | None = None) -> Path:
    settings.ensure_dirs()
    suffix = _safe_suffix(filename)
    path = settings.upload_dir / f"{uuid.uuid4().hex}{suffix}"
    path.write_bytes(data)
    return path


def write_text(text: str, suffix: str = ".txt") -> Path:
    settings.ensure_dirs()
    fd, raw = tempfile.mkstemp(suffix=suffix, dir=settings.upload_dir, prefix="qwen_txt_")
    os.close(fd)
    path = Path(raw)
    path.write_text(text, encoding="utf-8")
    return path


def cleanup_paths(*paths: Path | str | None) -> None:
    for p in paths:
        if not p:
            continue
        try:
            Path(p).unlink(missing_ok=True)
        except OSError:
            pass
