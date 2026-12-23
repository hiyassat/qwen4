"""Shared OCR cleanup + quality scoring helpers."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import config

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_BIDI_CTRL_RE = re.compile(r"[\u200e\u200f]{2,}")
_VISIBLE_RLM_RE = re.compile(r"^[\u200e\u200f\s]*RLM[:\s-]*", flags=re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_CHAR_RUN_RE = re.compile(r"(.)\1{3,}")
_RLM = "\u200f"
_RULE_CHARS = set("─-_=~")
_DECOR_RULE_CHARS = set("─│┌┐└┘├┤┬┴┼-_=~")
_PUNCT_NOISE = set("!@#$%^&*()[]{}<>|\\/`~…·•")


def _contains_arabic(text: str) -> bool:
    return bool(_ARABIC_RE.search(text))


def _normalize_for_compare(line: str) -> str:
    s = _BIDI_CTRL_RE.sub("", line)
    s = _VISIBLE_RLM_RE.sub("", s)
    return _WS_RE.sub(" ", s).strip()


def _clean_params(*, aggressive: bool) -> dict[str, int]:
    if aggressive:
        return {
            "word_keep": int(getattr(config, "OCR_MAX_CONSECUTIVE_WORD_REPEAT_AGGRESSIVE", 1)),
            "phrase_keep": int(getattr(config, "OCR_MAX_CONSECUTIVE_PHRASE_REPEAT_AGGRESSIVE", 1)),
            "line_keep": int(getattr(config, "OCR_MAX_CONSECUTIVE_IDENTICAL_LINE_AGGRESSIVE", 0)),
            "word_trigger": 2,
            "phrase_trigger": 2,
        }
    return {
        "word_keep": int(getattr(config, "OCR_MAX_CONSECUTIVE_WORD_REPEAT", 2)),
        "phrase_keep": int(getattr(config, "OCR_MAX_CONSECUTIVE_PHRASE_REPEAT", 2)),
        "line_keep": int(getattr(config, "OCR_MAX_CONSECUTIVE_IDENTICAL_LINE", 1)),
        "word_trigger": int(getattr(config, "OCR_REPEAT_WORD_TRIGGER", 4)),
        "phrase_trigger": int(getattr(config, "OCR_REPEAT_PHRASE_TRIGGER", 3)),
    }


def _collapse_char_runs(line: str) -> str:
    max_run = int(getattr(config, "OCR_CHAR_RUN_MAX", 3))
    if max_run < 1:
        return line

    def _repl(m: re.Match) -> str:
        ch = m.group(1)
        return ch * max_run

    return _CHAR_RUN_RE.sub(_repl, line)


def _collapse_token_loops(line: str) -> str:
    """Collapse pathological glued/spaced token repetition on one line."""
    min_repeat = int(getattr(config, "OCR_TOKEN_LOOP_MIN_REPEAT", 5))
    words = line.split()
    if len(words) >= min_repeat:
        out: list[str] = []
        prev = None
        run = 0
        keep = 2
        for w in words:
            if w == prev:
                run += 1
                if run <= keep:
                    out.append(w)
            else:
                prev = w
                run = 1
                out.append(w)
        if run >= min_repeat:
            line = " ".join(out)

    # Glued same-character or same-token runs without spaces (e.g. wordwordword)
    for token in set(_WORD_RE.findall(line)):
        if len(token) < 2:
            continue
        glued = token * min_repeat
        if glued in line:
            line = line.replace(glued, token)
    return line


def _line_word_ratio(line: str) -> float:
    s = line.strip()
    if not s:
        return 0.0
    words = _WORD_RE.findall(s)
    word_chars = sum(len(w) for w in words)
    return word_chars / max(1, len(s))


def _is_gibberish_line(line: str) -> bool:
    s = line.strip()
    if not s or len(s) < 8:
        return False
    min_ratio = float(getattr(config, "OCR_GIBBERISH_MIN_WORD_RATIO", 0.15))
    if _line_word_ratio(s) < min_ratio:
        return True
    chars = [c for c in s if not c.isspace()]
    if not chars:
        return True
    punct = sum(1 for c in chars if c in _PUNCT_NOISE)
    if punct / len(chars) > 0.45:
        return True
    has_ar = bool(_ARABIC_RE.search(s))
    has_lat = bool(_LATIN_RE.search(s))
    words = _WORD_RE.findall(s)
    if has_ar and has_lat and len(words) < 3 and len(s) > 40:
        return True
    if len(words) <= 1 and len(s) > 60:
        return True
    return False


def _drop_gibberish_lines(lines: list[str]) -> tuple[list[str], int]:
    kept: list[str] = []
    dropped = 0
    for line in lines:
        if _is_gibberish_line(line):
            dropped += 1
            continue
        kept.append(line)
    return kept, dropped


def _document_repeat_ratio(text: str) -> float:
    lines = [_normalize_for_compare(ln) for ln in text.splitlines() if _normalize_for_compare(ln)]
    if not lines:
        return 0.0
    counts = Counter(lines)
    repeated = sum(1 for ln in lines if counts[ln] > 1)
    return repeated / len(lines)


def _collapse_repeated_words(line: str, *, keep: int, trigger: int) -> str:
    if trigger <= keep or keep < 1:
        return line

    parts = line.split(" ")
    out: list[str] = []
    prev = None
    run = 0
    for token in parts:
        is_word = bool(_WORD_RE.fullmatch(token))
        if is_word and token == prev:
            run += 1
            if run <= keep:
                out.append(token)
        else:
            prev = token if is_word else None
            run = 1 if is_word else 0
            out.append(token)
    if line.count(" ") < trigger - 1:
        return line
    return " ".join(out)


def _collapse_repeated_phrases(line: str, *, keep: int, trigger: int) -> str:
    if trigger <= keep or keep < 1:
        return line
    words = line.split()
    if len(words) < 4:
        return line
    for n in (4, 3, 2):
        i = 0
        out: list[str] = []
        changed = False
        while i < len(words):
            phrase = words[i : i + n]
            if len(phrase) < n:
                out.extend(words[i:])
                break
            repeats = 1
            j = i + n
            while j + n <= len(words) and words[j : j + n] == phrase:
                repeats += 1
                j += n
            if repeats >= trigger:
                changed = True
                out.extend(phrase * keep)
                i = j
            else:
                out.append(words[i])
                i += 1
        if changed:
            words = out
    return " ".join(words)


def _is_rule_line(line: str) -> bool:
    s = line.strip()
    if len(s) < 20:
        return False
    chars = [c for c in s if not c.isspace()]
    if not chars:
        return False
    same = sum(1 for c in chars if c in _RULE_CHARS)
    return (same / max(1, len(chars))) >= 0.9


def _is_decorative_rule_line(line: str) -> bool:
    """Pure border/decoration lines with no meaningful text."""
    s = line.strip()
    if len(s) < 20:
        return False
    chars = [c for c in s if not c.isspace()]
    if not chars:
        return True
    decor = sum(1 for c in chars if c in _DECOR_RULE_CHARS)
    if decor / max(1, len(chars)) < 0.9:
        return False
    word_chars = sum(1 for c in s if c.isalnum() or _ARABIC_RE.search(c))
    return word_chars < 3


def _drop_decorative_rule_lines(text: str) -> tuple[str, int]:
    kept: list[str] = []
    dropped = 0
    for line in text.splitlines():
        if _is_decorative_rule_line(line):
            dropped += 1
            continue
        kept.append(line)
    return "\n".join(kept), dropped


def _trim_artifact_rule_line(line: str) -> str:
    s = line.strip()
    if not _is_rule_line(s):
        return line
    max_len = int(getattr(config, "OCR_QUALITY_MAX_LINE_LENGTH", 300))
    if len(s) > max_len:
        return s[:max_len]
    return line


def _numeric_density(line: str) -> float:
    s = line.strip()
    if not s:
        return 0.0
    num = sum(1 for c in s if c.isdigit())
    return num / max(1, len(s))


def _unreverse_arabic_word(word: str) -> str:
    """If an Arabic word has reversed characters (e.g. starts with ة or ءا), un-reverse it."""
    clean = word.strip(".,;:!?()[]{}'\"*`#-")
    if len(clean) >= 2 and _contains_arabic(clean):
        # In Arabic, a word NEVER starts with Ta Marbuta (ة) or ends with 'la' (لا) from definite article
        if clean.startswith(("ة", "ى")) or (clean.startswith("ء") and len(clean) >= 3):
            # preserve outer punctuation
            lead_punct = word[: len(word) - len(word.lstrip(".,;:!?()[]{}'\"*`#-"))]
            trail_punct = word[len(word.rstrip(".,;:!?()[]{}'\"*`#-")) :]
            return lead_punct + clean[::-1] + trail_punct
    return word


_AUTOCAD_REVERSED_TERMS = {
    "لودج", "طلاب", "فرغ", "روكيد", "ناخد", "نامع", "قودنص", "سفنت", "بشخ",
    "بتاكملا", "روديرك", "تادوك", "ءانبلا", "نيطولا", "يندرلأا", "تاييطتسلا",
    "هيلخادلا", "هيجارخلاو", "تاينجرالا", "فقسلاا", "طاوحملا", "شاطرب", "ليتاب",
    "قوشل", "ةعبطلا", "ىلولأا", "هابملا", "فرصلا", "يحصلا"
}


def _is_reversed_arabic_token(c: str) -> bool:
    if len(c) < 2 or not _contains_arabic(c):
        return False
    # Starts with Ta Marbuta or Hamza followed by letters
    if c.startswith(("ة", "ى")) or (c.startswith("ء") and len(c) >= 3):
        return True
    # Ends with reversed definite article (لا / لاو / لاب)
    if len(c) >= 4 and c.endswith(("لا", "لاو", "لاب")):
        return True
    # Known AutoCAD reversed terms
    if c in _AUTOCAD_REVERSED_TERMS:
        return True
    return False


def _unreverse_arabic_line_if_reversed(line: str) -> str:
    """
    Detect if an Arabic line has reversed words/characters (common in visual PDF text extraction
    and AutoCAD SHX drawings) and un-reverse them to proper logical Arabic.
    Example: 'هيجارخلاو هيلخادلا تاييطتسلا لودج' -> 'جدول التشطيبات الداخلية والخارجية'
    """
    if not line or not _contains_arabic(line) or line.strip().startswith("---"):
        return line
    # If line is a markdown table row, process cells individually
    if line.strip().startswith("|") and line.strip().endswith("|"):
        cells = line.split("|")
        fixed_cells = [_unreverse_arabic_line_if_reversed(c) for c in cells]
        return "|".join(fixed_cells)

    tokens = line.split()
    if not tokens:
        return line
    rev_count = sum(1 for t in tokens if _is_reversed_arabic_token(t.strip(".,;:!?()[]{}*`#-")))
    ar_count = sum(1 for t in tokens if _contains_arabic(t))

    if rev_count >= 1 and (rev_count / max(1, ar_count) >= 0.2 or rev_count >= 2):
        # The line has inverted word order AND inverted character order
        new_tokens = []
        for t in reversed(tokens):
            c = t.strip(".,;:!?()[]{}*`#-")
            lead = t[: len(t) - len(t.lstrip(".,;:!?()[]{}*`#-"))]
            trail = t[len(t.rstrip(".,;:!?()[]{}*`#-")) :]
            if _contains_arabic(c):
                new_tokens.append(lead + c[::-1] + trail)
            else:
                new_tokens.append(t)
        return " ".join(new_tokens)
    return line


def _strip_html_tags(text: str) -> str:
    """Strip inline HTML tags like <span style="...">, <div>, <br>, <sup> from markdown."""
    if not text or "<" not in text:
        return text
    # Replace line break tags
    s = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    # Strip span, div, sup, sub, font, td, p tags but keep inner content
    s = re.sub(r"<(span|div|sup|sub|font|p|td|strong|b|em|i)[^>]*>(.*?)</\1>", r"\2", s, flags=re.IGNORECASE | re.DOTALL)
    # Strip any remaining stray HTML tags
    s = re.sub(r"</?(span|div|sup|sub|font|p|td|style)[^>]*>", "", s, flags=re.IGNORECASE)
    return s


def _strip_conversational_boilerplate(text: str) -> str:
    """Remove polite filler, notes, and apologetic commentary hallucinated by LLMs."""
    if not text:
        return text
    lines = text.splitlines()
    cleaned = []
    for ln in lines:
        s = re.sub(r"[\u200e\u200f]", "", ln).strip()
        # Remove common apologetic / filler phrases
        if re.search(r"^[*_(\s]*(ملاحظة|تنبيه|توضيح)\s*:\s*.*(الجدول|الصورة|أعمدة|غير واضحة|غير واضحة بشكل كامل)", s):
            continue
        if "الحمد لله رب العالمين" in s:
            s = s.replace("الحمد لله رب العالمين", "").strip(" .،")
            if not s:
                continue
            cleaned.append(s)
            continue
        if re.search(r"^(لا توجد نصوص أو جداول قابلة للاستخراج|الصفحة فارغة تماما|ورقة بيضاء فارغة|لا يوجد محتوى نصي)", s):
            cleaned.append("[صفحة فارغة]")
            continue
        cleaned.append(ln)
    return "\n".join(cleaned)


def _bidi_cleanup_line(line: str) -> str:
    if not line:
        return line
    s = _BIDI_CTRL_RE.sub(lambda m: m.group(0)[0], line)
    if bool(getattr(config, "OCR_STRIP_LITERAL_RLM_TOKEN", True)):
        s = _VISIBLE_RLM_RE.sub("", s)
        s = s.replace("RLM", "")
        s = s.lstrip()
    if _contains_arabic(s):
        if not s.startswith(_RLM):
            s = _RLM + s
    return s


def _strip_markdown_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    return t


def _is_junk_table_line(line: str) -> bool:
    s = line.strip()
    if len(s) < 6:
        return True
    if s.startswith("```"):
        return True
    tokens = s.replace("\u200f", "").split()
    if len(tokens) >= 4 and sum(1 for t in tokens if len(t) <= 2) / len(tokens) > 0.55:
        return True
    if re.search(r"\bRL\b|\bRM\b|\bRLM\b", s) and len(s) < 40:
        return True
    return False


def _collapse_repeated_blocks(lines: list[str]) -> list[str]:
    keep = int(getattr(config, "OCR_MAX_CONSECUTIVE_BLOCK_REPEAT", 1))
    if keep < 1 or len(lines) < 4:
        return lines
    out: list[str] = []
    i = 0
    while i < len(lines):
        matched = False
        for block_size in (4, 3):
            if i + block_size > len(lines):
                continue
            block = lines[i : i + block_size]
            if any(not _normalize_for_compare(x) for x in block):
                continue
            repeats = 1
            j = i + block_size
            while j + block_size <= len(lines):
                other = lines[j : j + block_size]
                if [
                    _normalize_for_compare(x) for x in block
                ] == [_normalize_for_compare(x) for x in other]:
                    repeats += 1
                    j += block_size
                else:
                    break
            if repeats > keep:
                out.extend(block * keep)
                i = j
                matched = True
                break
        if not matched:
            out.append(lines[i])
            i += 1
    return out


def clean_ocr_text(text: str, *, aggressive: bool = False) -> str:
    """Apply OCR cleanup: repetition loops + optional bidi stabilization."""
    if not text:
        return text

    text = _strip_markdown_fences(text)
    text = _strip_html_tags(text)
    text = _strip_conversational_boilerplate(text)
    params = _clean_params(aggressive=aggressive)
    lines = _collapse_repeated_blocks(text.splitlines())
    cleaned: list[str] = []
    max_same_line = params["line_keep"]
    prev_norm = None
    prev_count = 0
    bidi = bool(getattr(config, "OCR_ENABLE_BIDI_CLEANUP", True))

    for line in lines:
        s = _trim_artifact_rule_line(line)
        s = _collapse_char_runs(s)
        s = _collapse_token_loops(s)
        s = _collapse_repeated_words(
            s, keep=params["word_keep"], trigger=params["word_trigger"]
        )
        s = _collapse_repeated_phrases(
            s, keep=params["phrase_keep"], trigger=params["phrase_trigger"]
        )
        s = _unreverse_arabic_line_if_reversed(s)
        if bidi:
            s = _bidi_cleanup_line(s)

        norm = _normalize_for_compare(s)
        if norm and norm == prev_norm:
            prev_count += 1
            if prev_count > max_same_line:
                continue
        else:
            prev_norm = norm if norm else None
            prev_count = 1 if norm else 0
        cleaned.append(s)
    return "\n".join(cleaned)


def sanitize_ocr_text(text: str, *, aggressive: bool = False) -> tuple[str, dict[str, Any]]:
    """
    Full OCR sanitize pipeline: clean → char/token filters → gibberish drop → re-assess.
    Returns (best_text, meta).
    """
    if not text:
        return text, {"pass": False, "reasons": ["empty_output"], "score": 0.0}

    candidates: list[tuple[str, dict]] = []

    def _run(pass_text: str, *, aggr: bool) -> tuple[str, dict]:
        out = clean_ocr_text(pass_text, aggressive=aggr)
        lines = out.splitlines()
        lines = [_collapse_char_runs(ln) for ln in lines]
        lines = [_collapse_token_loops(ln) for ln in lines]
        lines, dropped = _drop_gibberish_lines(lines)
        out = "\n".join(lines)
        if aggr:
            out = clean_ocr_text(out, aggressive=True)
        q = assess_ocr_quality(out)
        meta = dict(q)
        meta["aggressive"] = aggr
        meta["gibberish_lines_removed"] = dropped
        meta["document_repeat_ratio"] = _document_repeat_ratio(out)
        return out, meta

    normal_text, normal_meta = _run(text, aggr=aggressive)
    candidates.append((normal_text, normal_meta))

    if (
        not normal_meta.get("pass")
        and bool(getattr(config, "OCR_SANITIZE_AGGRESSIVE_ON_FAIL", True))
        and not aggressive
    ):
        aggr_text, aggr_meta = _run(text, aggr=True)
        candidates.append((aggr_text, aggr_meta))

    candidates.sort(key=lambda x: float(x[1].get("score", 0.0)), reverse=True)
    best_text, best_meta = candidates[0]
    return best_text, best_meta


def assess_ocr_quality(text: str) -> dict:
    """
    Lightweight OCR quality heuristics for per-page retry routing.
    Returns score, pass flag, and hints (e.g. looks_table).
    """
    cleaned, decor_dropped = _drop_decorative_rule_lines(text)
    if decor_dropped:
        text = cleaned
    text = _strip_markdown_fences(text)
    lines = [ln for ln in text.splitlines() if _normalize_for_compare(ln)]
    total = len(lines)
    if total == 0:
        return {
            "score": 0.0,
            "pass": False,
            "reasons": ["empty_output"],
            "looks_table": False,
            "suggested_profile": "generic",
        }

    norms = [_normalize_for_compare(ln) for ln in lines]
    counts = Counter(norms)
    repeated = sum(1 for n in norms if counts[n] > 1)
    rule_lines = sum(1 for ln in lines if _is_rule_line(ln))
    numeric_lines = sum(1 for ln in lines if _numeric_density(ln) > 0.2)
    max_line_len = max(len(ln.strip()) for ln in lines) if lines else 0
    unique_ratio = len(set(norms)) / total
    repeat_ratio = repeated / total
    rule_ratio = rule_lines / total

    score = 1.0
    score -= min(0.55, repeat_ratio * 0.8)
    score -= min(0.55, rule_ratio * 0.9)
    if unique_ratio < float(getattr(config, "OCR_QUALITY_MIN_UNIQUE_LINE_RATIO", 0.45)):
        score -= 0.2
    if total < int(getattr(config, "OCR_QUALITY_MIN_TEXT_LINE_COUNT", 4)):
        score -= 0.25
    if max_line_len >= int(getattr(config, "OCR_QUALITY_MAX_LINE_LENGTH", 300)):
        score -= 0.3
    junk_lines = sum(1 for ln in lines if _is_junk_table_line(ln))
    junk_ratio = junk_lines / total
    if junk_ratio > 0.25:
        score -= min(0.45, junk_ratio * 0.7)
    if "```" in text:
        score -= 0.15
    score = max(0.0, min(1.0, score))

    reasons: list[str] = []
    if repeat_ratio > float(getattr(config, "OCR_QUALITY_MAX_REPEAT_LINE_RATIO", 0.25)):
        reasons.append("high_repeat_ratio")
    if rule_ratio > float(getattr(config, "OCR_QUALITY_MAX_RULE_LINE_RATIO", 0.18)):
        reasons.append("rule_line_collapse")
    if unique_ratio < float(getattr(config, "OCR_QUALITY_MIN_UNIQUE_LINE_RATIO", 0.45)):
        reasons.append("low_unique_diversity")
    if total < int(getattr(config, "OCR_QUALITY_MIN_TEXT_LINE_COUNT", 4)):
        reasons.append("too_few_lines")
    if max_line_len >= int(getattr(config, "OCR_QUALITY_MAX_LINE_LENGTH", 300)):
        reasons.append("line_overflow")
    if junk_ratio > 0.25:
        reasons.append("junk_table_lines")
    if "```" in text:
        reasons.append("markdown_fence")

    looks_table = (
        rule_lines >= int(getattr(config, "OCR_TABLE_HEURISTIC_RULE_LINES", 1))
        or numeric_lines >= int(getattr(config, "OCR_TABLE_HEURISTIC_NUMERIC_LINES", 4))
        or max_line_len >= int(getattr(config, "OCR_QUALITY_MAX_LINE_LENGTH", 300))
        or any("|" in ln for ln in lines)
    )

    min_score = float(getattr(config, "OCR_PAGE_QUALITY_MIN_SCORE", 0.52))
    quality_result = {
        "score": score,
        "pass": score >= min_score and not reasons,
        "reasons": reasons,
        "looks_table": bool(looks_table),
        "metrics": {
            "total_lines": total,
            "repeat_ratio": repeat_ratio,
            "rule_ratio": rule_ratio,
            "unique_ratio": unique_ratio,
            "numeric_lines": numeric_lines,
            "max_line_len": max_line_len,
        },
    }
    from ocr_page_profile import detect_page_profile

    suggested = detect_page_profile(text, quality_result)
    quality_result["suggested_profile"] = suggested
    if looks_table and suggested != "table":
        quality_result["looks_table"] = True
    return quality_result
