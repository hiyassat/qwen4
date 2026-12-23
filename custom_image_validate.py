"""Validate Mushaf layout JSON from mode 9 (Quran ayah rectangles)."""

from __future__ import annotations

import json
from typing import Any


def validate_mushaf_layout_payload(data: Any) -> list[str]:
    """Return a list of validation errors; empty list means OK."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["root must be a JSON object"]

    for key in ("page_width", "page_height"):
        if key not in data:
            errors.append(f"missing {key!r}")
        elif not isinstance(data[key], (int, float)) or data[key] <= 0:
            errors.append(f"{key} must be a positive number")

    ayahs = data.get("ayahs")
    if not isinstance(ayahs, list):
        errors.append("ayahs must be an array")
        return errors

    for i, ayah in enumerate(ayahs):
        if not isinstance(ayah, dict):
            errors.append(f"ayahs[{i}] must be an object")
            continue
        num = ayah.get("ayah_number")
        if not isinstance(num, int) or num < 1:
            errors.append(f"ayahs[{i}].ayah_number must be a positive integer")
        rects = ayah.get("rectangles")
        if not isinstance(rects, list) or not rects:
            errors.append(f"ayahs[{i}].rectangles must be a non-empty array")
            continue
        for j, rect in enumerate(rects):
            if not isinstance(rect, dict):
                errors.append(f"ayahs[{i}].rectangles[{j}] must be an object")
                continue
            for k in ("x", "y", "width", "height"):
                v = rect.get(k)
                if not isinstance(v, (int, float)) or v < 0:
                    errors.append(
                        f"ayahs[{i}].rectangles[{j}].{k} must be a non-negative number"
                    )
    return errors


def parse_mushaf_layout_json(text: str) -> tuple[dict | None, list[str]]:
    """Parse model text → dict; return (payload, errors)."""
    from government_check.verification import extract_json_from_answer

    raw = (text or "").strip()
    if not raw:
        return None, ["empty response"]
    try:
        blob = extract_json_from_answer(raw)
        data = json.loads(blob)
    except (json.JSONDecodeError, ValueError) as e:
        return None, [f"invalid JSON: {e}"]
    errs = validate_mushaf_layout_payload(data)
    if errs:
        return None, errs
    return data, []
