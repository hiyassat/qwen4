"""Page content profile detection and retry ordering for PDF OCR."""

from __future__ import annotations

import re
from typing import Any

import config

PAGE_PROFILES = (
    "table",
    "form",
    "list",
    "stamp",
    "financial",
    "dense_text",
    "mixed_columns",
    "generic",
)

_FORM_LABEL_RE = re.compile(r"[\w\u0600-\u06FF][\w\u0600-\u06FF\s\-]{0,40}:\s*\S")
_CHECKBOX_RE = re.compile(r"\[\s*[xX]?\s*\]")
_LIST_BULLET_RE = re.compile(r"^\s*(?:[•\-*]|\d+\.)\s+\S")
_STAMP_RE = re.compile(r"\[(?:STAMP|LOGO|ختم|توقيع)\]", re.IGNORECASE)
_FINANCIAL_RE = re.compile(
    r"(?:[\d]{1,3}(?:[,\.]\d{3})*(?:\.\d+)?|\+\s*[\d,\.]|\-\s*[\d,\.]|%|\bSAR\b|\bUSD\b|ريال|د\.?ك\.?)"
)
# BOQ equipment distribution rows: counts + 6-digit school ID
BOQ_TABLE_ROW_RE = re.compile(
    r"(?:^\s*\|?\s*\d+\s*\|?\s*)?"
    r"\d+\s+\d+\s+\d+\s+\d{5,7}\b"
)
_RULE_CHARS = set("─-_=~")

_PROFILE_RETRY_CHAIN: dict[str, list[str]] = {
    "table": ["financial", "form", "generic"],
    "form": ["table", "financial", "generic"],
    "list": ["dense_text", "generic"],
    "stamp": ["form", "generic"],
    "financial": ["table", "form", "generic"],
    "dense_text": ["mixed_columns", "generic"],
    "mixed_columns": ["table", "dense_text", "generic"],
    "generic": ["table", "form", "generic"],
}

_REASON_PROFILE_HINTS: dict[str, list[str]] = {
    "rule_line_collapse": ["table", "financial"],
    "too_few_lines": ["form", "stamp"],
    "line_overflow": ["table", "dense_text"],
    "high_repeat_ratio": ["table", "form"],
    "low_unique_diversity": ["mixed_columns", "dense_text"],
    "junk_table_lines": ["table", "financial"],
    "markdown_fence": ["table", "generic"],
}


def _normalize_line(line: str) -> str:
    return " ".join(line.split()).strip()


def _is_rule_line(line: str) -> bool:
    s = line.strip()
    if len(s) < 20:
        return False
    chars = [c for c in s if not c.isspace()]
    if not chars:
        return False
    same = sum(1 for c in chars if c in _RULE_CHARS)
    return (same / max(1, len(chars))) >= 0.9


def _numeric_density(line: str) -> float:
    s = line.strip()
    if not s:
        return 0.0
    num = sum(1 for c in s if c.isdigit())
    return num / max(1, len(s))


def _score_table(lines: list[str], metrics: dict[str, Any]) -> float:
    rule_lines = sum(1 for ln in lines if _is_rule_line(ln))
    numeric_lines = int(metrics.get("numeric_lines", 0))
    max_line_len = int(metrics.get("max_line_len", 0))
    score = 0.0
    if rule_lines >= int(getattr(config, "OCR_TABLE_HEURISTIC_RULE_LINES", 1)):
        score += 0.45
    if numeric_lines >= int(getattr(config, "OCR_TABLE_HEURISTIC_NUMERIC_LINES", 4)):
        score += 0.35
    if max_line_len >= int(getattr(config, "OCR_QUALITY_MAX_LINE_LENGTH", 300)):
        score += 0.25
    if any("|" in ln for ln in lines):
        score += 0.4
    box_lines = sum(1 for ln in lines if "│" in ln or "|" in ln)
    if box_lines >= 2:
        score += 0.55
    return score


def _score_form(lines: list[str]) -> float:
    if not lines:
        return 0.0
    label_lines = sum(1 for ln in lines if _FORM_LABEL_RE.search(ln))
    checkbox_lines = sum(1 for ln in lines if _CHECKBOX_RE.search(ln))
    min_labels = int(getattr(config, "OCR_FORM_HEURISTIC_LABEL_LINES", 2))
    score = 0.0
    if label_lines >= min_labels:
        score += 0.5 + min(0.3, (label_lines - min_labels) * 0.05)
    if checkbox_lines >= 1:
        score += 0.35
    return score


def _score_list(lines: list[str]) -> float:
    if not lines:
        return 0.0
    bullet_lines = sum(1 for ln in lines if _LIST_BULLET_RE.match(ln))
    min_items = int(getattr(config, "OCR_LIST_HEURISTIC_BULLET_LINES", 2))
    if bullet_lines >= min_items:
        return 0.55 + min(0.35, (bullet_lines - min_items) * 0.05)
    return 0.0


def _score_stamp(lines: list[str], metrics: dict[str, Any]) -> float:
    if not lines:
        return 0.0
    stamp_markers = sum(1 for ln in lines if _STAMP_RE.search(ln))
    total = int(metrics.get("total_lines", len(lines)))
    max_short = int(getattr(config, "OCR_STAMP_HEURISTIC_MAX_LINES", 8))
    avg_len = sum(len(ln.strip()) for ln in lines) / max(1, total)
    score = 0.0
    if stamp_markers >= 1:
        score += 0.6
    if total <= max_short and avg_len < 40:
        score += 0.35
    return score


def _score_financial(lines: list[str], metrics: dict[str, Any]) -> float:
    if not lines:
        return 0.0
    numeric_lines = int(metrics.get("numeric_lines", 0))
    financial_hits = sum(1 for ln in lines if _FINANCIAL_RE.search(ln))
    min_numeric = int(getattr(config, "OCR_FINANCIAL_HEURISTIC_NUMERIC_LINES", 3))
    score = 0.0
    if numeric_lines >= min_numeric:
        score += 0.4
    if financial_hits >= min_numeric:
        score += 0.45
    return score


def _score_dense_text(lines: list[str], metrics: dict[str, Any]) -> float:
    if not lines:
        return 0.0
    total = len(lines)
    avg_len = sum(len(ln.strip()) for ln in lines) / max(1, total)
    rule_ratio = float(metrics.get("rule_ratio", 0.0))
    numeric_lines = int(metrics.get("numeric_lines", 0))
    min_avg = int(getattr(config, "OCR_DENSE_TEXT_MIN_AVG_LINE_LEN", 55))
    score = 0.0
    if avg_len >= min_avg and rule_ratio < 0.1:
        score += 0.55
    if numeric_lines <= max(1, total // 4):
        score += 0.2
    return score


def count_boq_table_rows(text: str) -> int:
    """Count lines matching BOQ equipment-table row pattern."""
    return sum(1 for ln in text.splitlines() if BOQ_TABLE_ROW_RE.search(ln))


def _score_boq_table(lines: list[str]) -> float:
    min_rows = int(getattr(config, "OCR_BOQ_TABLE_MIN_ROWS", 3))
    hits = sum(1 for ln in lines if BOQ_TABLE_ROW_RE.search(ln))
    if hits >= min_rows:
        return 0.65 + min(0.3, (hits - min_rows) * 0.03)
    return 0.0


def _score_mixed_columns(lines: list[str]) -> float:
    if len(lines) < 4:
        return 0.0
    leading_spaces = [len(ln) - len(ln.lstrip(" ")) for ln in lines if ln.strip()]
    if not leading_spaces:
        return 0.0
    buckets: dict[int, int] = {}
    for sp in leading_spaces:
        bucket = sp // 4
        buckets[bucket] = buckets.get(bucket, 0) + 1
    if len(buckets) < 2:
        return 0.0
    top_two = sorted(buckets.values(), reverse=True)[:2]
    min_bucket_lines = int(getattr(config, "OCR_MIXED_COLUMNS_MIN_BUCKET_LINES", 3))
    if top_two[0] >= min_bucket_lines and top_two[1] >= min_bucket_lines:
        return 0.5
    return 0.0


def detect_page_profile(text: str, quality: dict[str, Any] | None = None) -> str:
    """
    Infer the best OCR retry profile from attempt-1 text and optional quality dict.
    """
    lines = [_normalize_line(ln) for ln in text.splitlines() if _normalize_line(ln)]
    if not lines:
        return "generic"

    metrics = (quality or {}).get("metrics") or {}
    if not metrics:
        metrics = {
            "total_lines": len(lines),
            "numeric_lines": sum(1 for ln in lines if _numeric_density(ln) > 0.2),
            "max_line_len": max(len(ln) for ln in lines),
            "rule_ratio": sum(1 for ln in lines if _is_rule_line(ln)) / len(lines),
        }

    boq_boost = _score_boq_table(lines)
    scores = {
        "table": _score_table(lines, metrics) + boq_boost,
        "form": _score_form(lines),
        "list": _score_list(lines),
        "stamp": _score_stamp(lines, metrics),
        "financial": _score_financial(lines, metrics) + boq_boost * 0.85,
        "dense_text": _score_dense_text(lines, metrics),
        "mixed_columns": _score_mixed_columns(lines),
        "generic": 0.05,
    }

    reasons = (quality or {}).get("reasons") or []
    for reason in reasons:
        for profile in _REASON_PROFILE_HINTS.get(reason, []):
            scores[profile] = scores.get(profile, 0.0) + 0.15
        if reason == "rule_line_collapse":
            scores["table"] = scores.get("table", 0.0) + 0.25
            scores["financial"] = scores.get("financial", 0.0) + 0.15

    best = max(scores.items(), key=lambda kv: kv[1])
    if best[1] < 0.2:
        return "generic"
    return best[0]


def profile_retry_order(primary: str) -> list[str]:
    """Primary profile first, then alternates for later retry attempts."""
    chain = _PROFILE_RETRY_CHAIN.get(primary, ["generic"])
    ordered = [primary]
    for p in chain:
        if p not in ordered:
            ordered.append(p)
    if "generic" not in ordered:
        ordered.append("generic")
    return ordered


def profile_for_attempt(
    attempt: int,
    *,
    last_text: str,
    last_quality: dict[str, Any] | None,
    profiles_used: list[str],
) -> str | None:
    """
    Return page_profile for this attempt number (1-based).
    Attempt 1 → None (base layout only). Attempt 2+ → profile boost.
    """
    if attempt <= 1:
        return None
    primary = detect_page_profile(last_text, last_quality)
    order = profile_retry_order(primary)
    idx = min(attempt - 2, len(order) - 1)
    candidate = order[idx]
    if candidate in profiles_used and idx + 1 < len(order):
        candidate = order[idx + 1]
    return candidate
