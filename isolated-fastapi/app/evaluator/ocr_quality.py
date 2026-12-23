from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from app.evaluator.qwen_bridge import parent_assess_ocr_quality

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif"}

_NOISE_RE = re.compile(r"[\ufffd\u0000-\u0008\x0b\x0c\x0e-\x1f]")
_GARBAGE_RE = re.compile(r"(.)\1{6,}")


def is_image_file(path: str, title: str) -> bool:
    suf = Path(path or "").suffix.lower()
    if suf in IMAGE_SUFFIXES:
        return True
    t = (title or "").lower()
    return "screenshot" in t or suf in IMAGE_SUFFIXES


def _notes_from_meta(pipeline_meta: dict[str, Any] | None) -> str:
    if not pipeline_meta:
        return ""
    parts: list[str] = []
    score = pipeline_meta.get("score")
    if score is not None:
        parts.append(f"score={float(score):.2f}")
    reasons = pipeline_meta.get("reasons") or []
    if reasons:
        parts.append("reasons=" + ",".join(str(r) for r in reasons))
    if pipeline_meta.get("offload_detected"):
        parts.append("offload_detected=true")
    if pipeline_meta.get("gibberish_lines_removed"):
        parts.append(f"gibberish_removed={pipeline_meta['gibberish_lines_removed']}")
    if pipeline_meta.get("attempts"):
        parts.append(f"attempts={pipeline_meta['attempts']}")
    return "; ".join(parts)


def assess_ocr_quality(
    text: str,
    *,
    method: str,
    path: str = "",
    title: str = "",
    pipeline_meta: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """
    Returns (quality, notes).
    quality: good | low | poor | failed
    """
    if method == "error" or not (text or "").strip():
        return "failed", "فشل استخراج النص أو النص فارغ."

    cleaned = text.strip()
    n = len(cleaned)
    image = is_image_file(path, title)
    meta_notes = _notes_from_meta(pipeline_meta)

    if image and n < 200:
        return "poor", f"صورة/لقطة شاشة: نص OCR قصير جداً ({n} حرف). {meta_notes}".strip()
    if image and n < 600:
        return "low", f"صورة/لقطة شاشة: نص OCR محدود ({n} حرف). {meta_notes}".strip()

    if method in ("pdf_ocr", "image_ocr"):
        parent_q = pipeline_meta if pipeline_meta else parent_assess_ocr_quality(cleaned)
        if isinstance(parent_q, dict):
            score = float(parent_q.get("score", 1.0))
            reasons = parent_q.get("reasons") or []
            passed = bool(parent_q.get("pass", True))
            if not passed or score < 0.52:
                reason_txt = ", ".join(reasons) if reasons else "quality_gate"
                if score < 0.35 or "empty_output" in reasons:
                    note = f"جودة OCR ضعيفة ({reason_txt}). {meta_notes}".strip()
                    return "poor", note or "جودة OCR ضعيفة."
                if "high_repeat_ratio" in reasons:
                    return "poor", f"تكرار مفرط في OCR. {meta_notes}".strip()
                note = f"جودة OCR متوسطة ({reason_txt}). {meta_notes}".strip()
                return "low", note or "جودة OCR متوسطة."

        if n < 80:
            return "poor", f"نص OCR قصير جداً ({n} حرف) من {method}. {meta_notes}".strip()

    noise = len(_NOISE_RE.findall(cleaned))
    if n > 0 and noise / n > 0.02:
        return "poor", f"نسبة عالية من رموز تالفة في نص OCR. {meta_notes}".strip()

    if _GARBAGE_RE.search(cleaned):
        return "low", f"تكرار غير طبيعي لأحرف — احتمال تشويه OCR. {meta_notes}".strip()

    words = re.findall(r"[\w\u0600-\u06FF]{3,}", cleaned)
    if method in ("pdf_ocr", "image_ocr") and n > 400 and len(words) < 15:
        return "low", f"النص طويل لكن كلمات قليلة — قد يكون OCR غير دقيق. {meta_notes}".strip()

    base = "جودة OCR مقبولة."
    if meta_notes:
        return "good", f"{base} {meta_notes}"
    return "good", base


def format_ocr_warnings(blocks: list[dict]) -> str:
    lines: list[str] = []
    for b in blocks:
        q = b.get("ocr_quality", "good")
        if q == "good":
            continue
        notes = b.get("ocr_quality_notes", "")
        lines.append(f"- [{q}] {b.get('title', '?')}: {notes}")
    if not lines:
        return "(لا تحذيرات OCR)"
    return "\n".join(lines)
