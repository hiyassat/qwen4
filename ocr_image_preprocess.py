"""Pre-vision image enhancement before Qwen OCR (does not modify model weights)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import config

_TABLE_BOX_CHARS = set("─│┌┐└┘├┤┬┴┼-_=~")


def preprocess_ocr_image(src: str, mode: str | None = None) -> str:
    """
    Return path to enhanced PNG (temp file) or original when disabled/none.
    Modes: none | sharpen | contrast | table (sharpen + local contrast).
    """
    if not bool(getattr(config, "OCR_IMAGE_PREPROCESS_ENABLED", True)):
        return src
    chosen = (mode or getattr(config, "OCR_IMAGE_PREPROCESS_MODE", "table") or "none").strip().lower()
    if chosen in ("none", "off", "false"):
        return src

    from PIL import Image, ImageEnhance, ImageFilter, ImageOps

    if not Path(src).is_file():
        return src
    img = Image.open(src).convert("RGB")
    if chosen == "sharpen":
        img = img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=140, threshold=2))
    elif chosen == "contrast":
        img = ImageOps.autocontrast(img, cutoff=1)
        img = ImageEnhance.Contrast(img).enhance(1.15)
    elif chosen == "table":
        img = ImageOps.autocontrast(img, cutoff=1)
        img = ImageEnhance.Contrast(img).enhance(1.2)
        img = ImageEnhance.Sharpness(img).enhance(1.35)
        img = img.filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=2))
    else:
        return src

    fd, out = tempfile.mkstemp(suffix=Path(src).suffix or ".png", prefix="qwen_ocr_pp_")
    os.close(fd)
    img.save(out)
    return out
