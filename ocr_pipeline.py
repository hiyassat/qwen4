"""Unified OCR extraction: PDF delegate, image retry, offload detection."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Callable

import config
from ocr_page_profile import profile_for_attempt
from ocr_postprocess import assess_ocr_quality, sanitize_ocr_text

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif"}


def _use_profile_prompts() -> bool:
    if bool(getattr(config, "OCR_PAGE_RETRY_USE_PROFILE_PROMPTS", True)):
        return True
    return bool(getattr(config, "OCR_PAGE_RETRY_USE_TABLE_PROMPT", True))


def _resolve_retry_profile(
    attempt: int,
    *,
    last_text: str,
    last_quality: dict[str, Any] | None,
    profiles_used: list[str],
) -> str | None:
    if attempt <= 1:
        return None
    if _use_profile_prompts():
        profile = profile_for_attempt(
            attempt,
            last_text=last_text,
            last_quality=last_quality,
            profiles_used=profiles_used,
        )
        return profile
    if last_quality and last_quality.get("looks_table") and bool(
        getattr(config, "OCR_PAGE_RETRY_USE_TABLE_PROMPT", True)
    ):
        return "table"
    return None


def _retry_render_path(
    *,
    pdf_path: str | None,
    page_index: int,
    tmpdir: str | None,
    dpi_kw: int | None,
    attempt: int,
    fallback_image: str,
) -> str:
    if not pdf_path or not tmpdir:
        return fallback_image
    if dpi_kw:
        step = int(getattr(config, "OCR_PAGE_RETRY_DPI_STEP", 80))
        max_dpi = int(getattr(config, "OCR_PAGE_RETRY_MAX_DPI", 420))
        next_dpi = min(max_dpi, int(dpi_kw + step * attempt))
    else:
        next_dpi = None
    zoom_mult = float(getattr(config, "OCR_PAGE_RETRY_ZOOM_MULTIPLIER", 1.2))
    next_zoom = float(config.PDF_RENDER_ZOOM) * (zoom_mult ** attempt)
    from modalities.pdf import render_pdf_single_page_to_temp_png

    return render_pdf_single_page_to_temp_png(
        pdf_path,
        page_index=page_index,
        tmpdir=tmpdir,
        zoom=next_zoom,
        dpi=next_dpi,
        tag=f"retry{attempt}",
    )


def _pdf_max_tokens_for_profile(page_profile: str | None, base: int) -> int:
    if page_profile in ("table", "financial"):
        table_toks = int(getattr(config, "OCR_TABLE_MAX_NEW_TOKENS", 1280))
        return max(base, table_toks)
    return base


def _maybe_preprocess_image(path: str, *, attempt: int) -> tuple[str, list[str]]:
    """Apply pre-vision enhancement on retry when configured."""
    temp_paths: list[str] = []
    if attempt <= 1 and bool(getattr(config, "OCR_IMAGE_PREPROCESS_ON_RETRY_ONLY", True)):
        return path, temp_paths
    if not bool(getattr(config, "OCR_IMAGE_PREPROCESS_ENABLED", True)):
        return path, temp_paths
    from ocr_image_preprocess import preprocess_ocr_image

    mode = str(getattr(config, "OCR_IMAGE_PREPROCESS_MODE", "table"))
    out = preprocess_ocr_image(path, mode=mode)
    if out != path:
        temp_paths.append(out)
    return out, temp_paths


def ocr_pdf_page_with_retries(
    *,
    image_path: str,
    pdf_path: str | None,
    page_num: int,
    total_pages: int,
    session_base: str,
    user_text: str | None,
    tmpdir: str | None,
    dpi_kw: int | None,
    max_attempts: int,
    pdf_max_toks: int,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[str, dict[str, Any]]:
    """
    Run per-page PDF OCR with quality-gated profile-aware retries.
    Returns (best_text, meta).
    """
    from generation import chat_ocr
    from prompts import pdf_single_page_ocr_messages

    candidates: list[tuple[float, str]] = []
    img_for_attempt = image_path
    profiles_used: list[str] = []
    last_text = ""
    last_quality: dict[str, Any] | None = None
    last_profile: str | None = None
    quality_enabled = bool(getattr(config, "OCR_PAGE_QUALITY_ENABLED", True))
    temp_preprocess: list[str] = []

    try:
        for attempt in range(1, max(1, max_attempts) + 1):
            page_profile = _resolve_retry_profile(
                attempt,
                last_text=last_text,
                last_quality=last_quality,
                profiles_used=profiles_used,
            )
            if page_profile:
                profiles_used.append(page_profile)
                last_profile = page_profile

            attempt_img, new_temp = _maybe_preprocess_image(img_for_attempt, attempt=attempt)
            temp_preprocess.extend(new_temp)
            token_budget = _pdf_max_tokens_for_profile(page_profile, pdf_max_toks)

            msgs = pdf_single_page_ocr_messages(
                attempt_img,
                page_num,
                total_pages,
                user_text,
                page_profile=page_profile,
            )
            part = chat_ocr(
                msgs,
                f"{session_base}_pdf_p{page_num}_t{attempt}",
                max_new_tokens=token_budget,
                strip_answer=False,
                use_eqraa_pdf_path=getattr(config, "PDF_USE_QWEN_VL_UTILS_PATH", True),
            )
            q = assess_ocr_quality(part)
            candidates.append((float(q["score"]), part))
            last_text = part
            last_quality = q

            if not quality_enabled or q.get("pass"):
                break
            if attempt < max_attempts:
                img_for_attempt = _retry_render_path(
                    pdf_path=pdf_path,
                    page_index=page_num - 1,
                    tmpdir=tmpdir,
                    dpi_kw=dpi_kw,
                    attempt=attempt,
                    fallback_image=img_for_attempt,
                )
                if log_fn:
                    log_fn(
                        f"retry page {page_num}/{total_pages} score={q['score']:.2f} "
                        f"reasons={q.get('reasons')} profile={page_profile} "
                        f"suggested={q.get('suggested_profile')} tokens={token_budget}"
                    )
    finally:
        for p in temp_preprocess:
            try:
                os.unlink(p)
            except OSError:
                pass

    candidates.sort(key=lambda x: x[0], reverse=True)
    best_text = candidates[0][1] if candidates else ""
    meta: dict[str, Any] = {
        "attempts": len(candidates),
        "page_profile": last_profile,
        "profiles_used": profiles_used,
    }
    if last_quality:
        meta.update(last_quality)
    return best_text, meta


def detect_model_offload() -> tuple[bool, str | None]:
    """True when any model parameter lives on CPU (partial offload)."""
    try:
        import model_loader

        model = getattr(model_loader, "_model", None)
        if model is None:
            return False, None
        devices = {str(p.device) for p in model.parameters()}
        offload = any("cpu" in d for d in devices)
        primary = str(next(model.parameters()).device)
        return offload, primary
    except Exception:
        return False, None


def _upscale_image(src: str, scale: float = 1.25) -> str:
    from PIL import Image

    img = Image.open(src)
    w, h = img.size
    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))
    upscaled = img.resize((nw, nh), Image.Resampling.LANCZOS)
    fd, path = tempfile.mkstemp(suffix=Path(src).suffix or ".png", prefix="qwen_ocr_up_")
    os.close(fd)
    upscaled.save(path)
    return path


def _extract_image_ocr(
    abs_path: str,
    session_base: str,
    *,
    max_attempts: int,
    max_new_tokens: int | None,
    user_text: str | None,
    offload_detected: bool,
) -> tuple[str, dict[str, Any]]:
    from generation import chat_ocr
    from prompts import image_ocr_messages

    attempts = max(1, max_attempts + (1 if offload_detected else 0))
    base_toks = int(max_new_tokens or getattr(config, "MAX_NEW_TOKENS", 512))
    candidates: list[tuple[float, str, dict]] = []
    temp_paths: list[str] = []

    try:
        for attempt in range(1, attempts + 1):
            img_path = abs_path
            page_profile: str | None = None
            token_budget = base_toks
            last_text = ""
            last_quality: dict[str, Any] | None = None

            if attempt == 2:
                img_path = _upscale_image(abs_path, 1.25)
                temp_paths.append(img_path)
            elif attempt >= 3:
                if offload_detected:
                    token_budget = max(64, int(base_toks * 0.75))

            if attempt > 1 and candidates:
                last_text = candidates[-1][1]
                last_quality = candidates[-1][2]
                page_profile = _resolve_retry_profile(
                    attempt,
                    last_text=last_text,
                    last_quality=last_quality,
                    profiles_used=[
                        str(m.get("page_profile"))
                        for _, _, m in candidates
                        if m.get("page_profile")
                    ],
                )

            msgs = image_ocr_messages(img_path, page_profile=page_profile)
            if user_text and user_text.strip():
                for block in msgs:
                    if block.get("role") == "user":
                        content = block.get("content")
                        if isinstance(content, list):
                            for item in content:
                                if isinstance(item, dict) and item.get("type") == "text":
                                    item["text"] = (
                                        str(item.get("text", ""))
                                        + "\n\n--- إضافة من المستخدم ---\n"
                                        + user_text.strip()
                                    )

            raw = chat_ocr(
                msgs,
                f"{session_base}_img_t{attempt}",
                max_new_tokens=token_budget,
                strip_answer=True,
                use_eqraa_pdf_path=False,
            )
            text, sanitize_meta = sanitize_ocr_text(raw)
            q = assess_ocr_quality(text)
            meta = {
                **q,
                **sanitize_meta,
                "attempt": attempt,
                "page_profile": page_profile,
                "table_mode": page_profile == "table",
            }
            candidates.append((float(q["score"]), text, meta))

            if q.get("pass") and bool(getattr(config, "OCR_PAGE_QUALITY_ENABLED", True)):
                break
    finally:
        for p in temp_paths:
            try:
                os.unlink(p)
            except OSError:
                pass

    if not candidates:
        return "", {"pass": False, "reasons": ["empty_output"], "attempts": 0}

    candidates.sort(key=lambda x: x[0], reverse=True)
    best_score, best_text, best_meta = candidates[0]
    return best_text, {
        **best_meta,
        "score": best_score,
        "attempts": len(candidates),
        "candidates": len(candidates),
    }


def extract_ocr_text(
    path: str,
    session_base: str,
    *,
    max_attempts: int | None = None,
    max_new_tokens: int | None = None,
    user_text: str | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """
    Extract OCR text from PDF or image path.
    Returns (text, method, meta).
    """
    abs_path = str(Path(path).resolve())
    suf = Path(abs_path).suffix.lower()
    n_attempts = max_attempts if max_attempts is not None else int(
        getattr(config, "OCR_PAGE_MAX_ATTEMPTS", 3)
    )

    import model_loader

    model_loader.ensure_loaded()
    offload_detected, loaded_device = detect_model_offload()

    meta_base: dict[str, Any] = {
        "offload_detected": offload_detected,
        "loaded_model_device": loaded_device,
    }

    if suf == ".pdf":
        from government_check.document_extract import extract_document_text

        text = extract_document_text(abs_path, session_base=session_base)
        text, sanitize_meta = sanitize_ocr_text(text)
        q = assess_ocr_quality(text)
        meta = {
            **meta_base,
            **q,
            **sanitize_meta,
            "method": "pdf_ocr",
            "attempts": n_attempts,
        }
        return text, "pdf_ocr", meta

    if suf in IMAGE_SUFFIXES:
        text, img_meta = _extract_image_ocr(
            abs_path,
            session_base,
            max_attempts=n_attempts,
            max_new_tokens=max_new_tokens,
            user_text=user_text,
            offload_detected=offload_detected,
        )
        meta = {**meta_base, **img_meta, "method": "image_ocr"}
        return text, "image_ocr", meta

    raise ValueError(f"Unsupported OCR path type: {suf}")
