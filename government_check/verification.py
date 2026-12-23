"""Parse Qwen JSON output and format human-readable verification reports."""

from __future__ import annotations

import json
import re

import config
import monitor
from generation import chat
from prompts import government_check_messages


def _truncate_verify_block(text: str, max_chars: int | None, label: str) -> tuple[str, bool]:
    """
    Shorten one policy/document block for the verification prompt.

    Uses head + tail with a marker so the model sees both beginnings and ends when truncated.
    Returns (possibly_truncated_text, was_truncated).
    """
    if not text:
        return "", False
    if max_chars is None or max_chars <= 0 or len(text) <= max_chars:
        return text, False
    reserve = 120 + len(label)
    half = max(800, (max_chars - reserve) // 2)
    head = text[:half]
    tail = text[-half:]
    note = (
        f"\n\n[… {label}: truncated from {len(text)} to ~{max_chars} chars; "
        f"middle omitted for GPU context …]\n\n"
    )
    return head + note + tail, True


def cap_verification_corpus(
    public_text: str,
    private_text: str,
    document_text: str,
) -> tuple[str, str, str, list[str]]:
    """
    Apply ``GOV_VERIFY_MAX_*_CHARS`` so the single verification forward pass fits in VRAM.

    Returns (public, private, document, warnings) where warnings list notes for the report.
    """
    mp = getattr(config, "GOV_VERIFY_MAX_PUBLIC_CHARS", None)
    mpr = getattr(config, "GOV_VERIFY_MAX_PRIVATE_CHARS", None)
    md = getattr(config, "GOV_VERIFY_MAX_DOCUMENT_CHARS", None)
    warnings: list[str] = []
    pub, t1 = _truncate_verify_block(public_text, mp, "PUBLIC POLICY")
    priv, t2 = _truncate_verify_block(private_text, mpr, "PRIVATE POLICY")
    doc, t3 = _truncate_verify_block(document_text, md, "DOCUMENT")
    if t1:
        warnings.append("Public policy text was truncated for verification context size.")
    if t2:
        warnings.append("Private policy text was truncated for verification context size.")
    if t3:
        warnings.append("Document text was truncated for verification context size.")
    return pub, priv, doc, warnings


def extract_json_from_answer(text: str) -> str:
    """Strip optional markdown fences; otherwise take outermost JSON object."""
    t = (text or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", t)
    if m:
        return m.group(1).strip()
    start = t.find("{")
    end = t.rfind("}")
    if start != -1 and end > start:
        return t[start : end + 1]
    return t


def parse_verification_json(text: str) -> dict:
    raw = extract_json_from_answer(text)
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("root must be a JSON object")
    if "overall_pass" not in data:
        raise ValueError("missing overall_pass")
    if not isinstance(data["overall_pass"], bool):
        raise ValueError("overall_pass must be boolean")
    summary = data.get("summary", "")
    if summary is not None and not isinstance(summary, str):
        raise ValueError("summary must be a string")
    findings = data.get("findings", [])
    if findings is None:
        findings = []
    if not isinstance(findings, list):
        raise ValueError("findings must be an array")
    for i, f in enumerate(findings):
        if not isinstance(f, dict):
            raise ValueError(f"findings[{i}] must be an object")
        for key in ("pass", "topic", "source", "document_where", "policy_where", "reason"):
            if key not in f:
                raise ValueError(f"findings[{i}] missing {key}")
        if not isinstance(f["pass"], bool):
            raise ValueError(f"findings[{i}].pass must be boolean")
        src = f.get("source", "")
        if src not in ("private", "public"):
            raise ValueError(f'findings[{i}].source must be "private" or "public"')
        for sk in ("topic", "document_where", "policy_where", "reason"):
            if not isinstance(f.get(sk), str):
                raise ValueError(f"findings[{i}].{sk} must be a string")
    return data


def run_verification(
    public_text: str,
    private_text: str,
    document_text: str,
    *,
    session_id: str,
) -> dict:
    """One Qwen call + optional JSON retry."""
    pub_c, priv_c, doc_c, trunc_notes = cap_verification_corpus(
        public_text, private_text, document_text
    )
    if trunc_notes:
        for line in trunc_notes:
            monitor.mlog("gov_check", line)
        print(
            "[gov verify] Input was truncated to avoid GPU OOM; see GOV_VERIFY_MAX_*_CHARS in config.py.",
            flush=True,
        )
    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()

    messages = government_check_messages(pub_c, priv_c, doc_c)
    mtoks = int(getattr(config, "GOV_CHECK_VERIFICATION_MAX_NEW_TOKENS", 2048))
    try:
        answer = chat(
            messages,
            session_id,
            enable_thinking=False,
            max_new_tokens=mtoks,
            strip_answer=True,
        )
    except RuntimeError as e:
        err = str(e).lower()
        if "out of memory" in err:
            monitor.mlog("gov_check", f"verification OOM: {e!r}")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
            return {
                "overall_pass": False,
                "summary": (
                    "Verification step failed: GPU out of memory during the policy+document comparison. "
                    "Lower GOV_VERIFY_MAX_PUBLIC_CHARS, GOV_VERIFY_MAX_PRIVATE_CHARS, and "
                    "GOV_VERIFY_MAX_DOCUMENT_CHARS in config.py (or reduce OCR policy files), then retry."
                ),
                "findings": [],
            }
        raise

    trunc_prefix = (
        "[Note: policy/document excerpts were truncated for GPU context; "
        "tune GOV_VERIFY_MAX_*_CHARS in config.py.]\n\n"
        if trunc_notes
        else ""
    )

    def _apply_trunc_to_summary(data: dict) -> dict:
        if trunc_notes and isinstance(data.get("summary"), str):
            data = dict(data)
            data["summary"] = trunc_prefix + data["summary"]
        return data

    try:
        return _apply_trunc_to_summary(parse_verification_json(answer))
    except (json.JSONDecodeError, ValueError) as e:
        monitor.mlog("gov_check", f"verification JSON parse failed ({e!r}); one retry")
        messages.append(
            {"role": "assistant", "content": [{"type": "text", "text": answer}]}
        )
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": config.GOV_CHECK_JSON_RETRY_INSTRUCTION}
                ],
            }
        )
        try:
            answer2 = chat(
                messages,
                f"{session_id}_retry",
                enable_thinking=False,
                max_new_tokens=mtoks,
                strip_answer=True,
            )
        except RuntimeError as e2:
            err2 = str(e2).lower()
            if "out of memory" in err2:
                monitor.mlog("gov_check", f"verification retry OOM: {e2!r}")
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return {
                    "overall_pass": False,
                    "summary": (
                        "Verification retry failed: GPU out of memory. "
                        "Lower GOV_VERIFY_MAX_*_CHARS in config.py and retry."
                    ),
                    "findings": [],
                }
            raise
        try:
            return _apply_trunc_to_summary(parse_verification_json(answer2))
        except (json.JSONDecodeError, ValueError) as e2:
            monitor.mlog("gov_check", f"verification JSON retry failed: {e2!r}")
            return {
                "overall_pass": False,
                "summary": (
                    "Could not parse model output as required JSON after one retry. "
                    f"Details: {e2}"
                ),
                "findings": [],
            }


def _norm_ws(s: str) -> str:
    return " ".join((s or "").split())


def _document_where_grounded(document_text: str, document_where: str) -> bool:
    """True if a substantive span from document_where appears in DOCUMENT (whitespace-normalized)."""
    dt = _norm_ws(document_text)
    dw = _norm_ws(document_where)
    if len(dw) < 16:
        return True
    if dw in dt:
        return True
    step = 48
    for start in range(0, min(len(dw), 200), step // 2):
        chunk = dw[start : start + step]
        if len(chunk) >= 16 and chunk in dt:
            return True
    return False


def _possible_policy_bleed(document_where: str, policy_where: str) -> bool:
    """Heuristic: same long span in both fields suggests policy was pasted into document_where."""
    a, b = _norm_ws(document_where), _norm_ws(policy_where)
    if len(a) < 35 or len(b) < 35:
        return False
    return a == b or (a in b or b in a)


def format_verification_report(data: dict, document_text: str | None = None) -> str:
    """Plain-text report for console or file. Optional ``document_text`` enables automated grounding hints."""
    lines: list[str] = []
    op = data.get("overall_pass")
    lines.append(f"Overall pass: {op}")
    lines.append("")
    lines.append("Summary:")
    lines.append(data.get("summary") or "(none)")
    lines.append("")
    findings = data.get("findings") or []
    lines.append(f"Findings ({len(findings)}):")
    for i, f in enumerate(findings, start=1):
        if not isinstance(f, dict):
            continue
        lines.append(f"  [{i}] pass={f.get('pass')}  source={f.get('source')}")
        lines.append(f"      topic: {f.get('topic', '')}")
        lines.append(f"      document_where: {f.get('document_where', '')}")
        lines.append(f"      policy_where: {f.get('policy_where', '')}")
        lines.append(f"      reason: {f.get('reason', '')}")
        lines.append("")
    if document_text and findings:
        lines.append("--- Grounding check (automated; verify unusual rows manually) ---")
        doc_plain = document_text
        for i, f in enumerate(findings, start=1):
            if not isinstance(f, dict):
                continue
            dw = f.get("document_where") or ""
            pw = f.get("policy_where") or ""
            g = _document_where_grounded(doc_plain, dw)
            bleed = _possible_policy_bleed(dw, pw)
            notes: list[str] = []
            if not g:
                notes.append("document_where not found as contiguous text in DOCUMENT (may be paraphrase/OCR)")
            if bleed:
                notes.append("document_where looks identical or nested in policy_where — possible policy bleed")
            tag = "CHECK" if (not g or bleed) else "OK"
            note_s = "; ".join(notes) if notes else "substring alignment OK"
            lines.append(f"  [{i}] {tag}: {note_s}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
