from __future__ import annotations

import json
import re
from typing import Any

from app.agent.llm import llm_client
from app.config import settings
from app.evaluator.tokens import output_tokens_for_criteria
from app.evaluator.models import CompanyEvaluationResult, EvaluationCriterion, PolicyEvaluation
from app.evaluator.ocr_quality import is_image_file
from app.evaluator.parser import extract_json_from_answer, parse_company_evaluation
from app.evaluator.prompts import (
    CRITERIA_EXTRACTION_RETRY,
    CRITERIA_EXTRACTION_SYSTEM,
    CRITERIA_EXTRACTION_USER_TEMPLATE,
    EVALUATOR_MISSING_CRITERIA_TEMPLATE,
    LANGUAGE_HINTS,
)

SCORABLE_STATUSES = frozenset({"met", "partially_met", "not_met"})


def _segment_policy_text(text: str) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []

    for pattern in (
        r"(?=(?:^|\n)\s*(?:المادة|البند|الفصل|الشرط)\s+)",
        r"(?=(?:^|\n)\s*\d+[\.\)]\s+)",
        r"(?=(?:^|\n)\s*[-•●]\s+)",
        r"(?<=[\.؛])\s+(?=(?:يجب|يشترط|يلتزم|لا يجوز|يُشترط|يتعين|ضروري))",
    ):
        parts = re.split(pattern, text, flags=re.MULTILINE)
        parts = [p.strip() for p in parts if p.strip() and len(p.strip()) > 25]
        if len(parts) >= 2:
            return parts

    parts = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 35]
    if len(parts) >= 2:
        return parts

    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 30]
    if len(lines) >= 3:
        return lines

    return [text] if text else []


def _title_from_segment(segment: str, source: str, index: int) -> str:
    first = segment.split("\n", 1)[0].strip()
    first = re.sub(r"\s+", " ", first)
    if len(first) > 120:
        first = first[:117] + "…"
    if len(first) >= 12:
        return first
    return f"{source} — معيار {index}"


def _equipment_sections(text: str, source: str) -> list[tuple[str, str]]:
    markers = [
        "Mini Computer 1",
        "Mini Computer 2",
        "Laptop 1",
        "Laptop 2",
        "Interactive Touch Screen",
        "Multifunction Laser Printer",
        "الشاشة التفاعلية",
        "اللابتوب",
        "الحاسوب الصغير",
        "طابعة",
        "الشريك المعتمد",
        "مركز خدمة",
    ]
    found: list[tuple[str, str]] = []
    lower = text.lower()
    for marker in markers:
        pos = lower.find(marker.lower())
        if pos != -1:
            chunk = text[pos : pos + 2500].strip()
            title = f"مواصفات فنية - {marker}" if marker[0].isascii() else marker
            found.append((title, chunk))
    if found:
        return found
    segments = _segment_policy_text(text)
    return [(_title_from_segment(s, source, i), s) for i, s in enumerate(segments, 1)]


def anchor_criteria_from_blocks(blocks: list[dict], policy_type: str) -> list[EvaluationCriterion]:
    """Guarantee at least one criterion per uploaded file; images always get their own row."""
    anchors: list[EvaluationCriterion] = []
    for block in blocks:
        title = block["title"]
        path = block.get("path", "")
        image = block.get("is_image") or is_image_file(path, title)
        ocr_q = block.get("ocr_quality", "good")
        text = (block.get("text") or "").strip()

        if image:
            anchors.append(
                EvaluationCriterion(
                    criterion_id="tmp",
                    policy_title=f"[لقطة/صورة] {title}",
                    policy_type=policy_type,
                    source_document=title,
                    requirement=text[:800] or f"متطلبات وثيقة مرئية من الملف: {title}",
                    source_kind="image",
                    ocr_quality=ocr_q,
                )
            )
        else:
            anchors.append(
                EvaluationCriterion(
                    criterion_id="tmp",
                    policy_title=f"[وثيقة] {title}",
                    policy_type=policy_type,
                    source_document=title,
                    requirement=text[:500] or f"الامتثال لمتطلبات الوثيقة: {title}",
                    source_kind="file",
                    ocr_quality=ocr_q,
                )
            )
    return anchors


def rule_based_criteria(public_blocks: list[dict], private_blocks: list[dict]) -> list[EvaluationCriterion]:
    criteria: list[EvaluationCriterion] = []

    def add(
        ptype: str,
        title: str,
        source: str,
        requirement: str,
        *,
        source_kind: str = "segment",
        ocr_quality: str = "good",
    ) -> None:
        criteria.append(
            EvaluationCriterion(
                criterion_id="tmp",
                policy_title=title,
                policy_type=ptype,
                source_document=source,
                requirement=(requirement or title)[:1000],
                source_kind=source_kind,
                ocr_quality=ocr_quality,
            )
        )

    for block in public_blocks:
        source = block["title"]
        ocr_q = block.get("ocr_quality", "good")
        for i, segment in enumerate(_segment_policy_text(block.get("text", "")), 1):
            add(
                "public",
                _title_from_segment(segment, source, i),
                source,
                segment,
                ocr_quality=ocr_q,
            )

    for block in private_blocks:
        source = block["title"]
        ocr_q = block.get("ocr_quality", "good")
        for seg_title, segment in _equipment_sections(block.get("text", ""), source):
            add("private", seg_title, source, segment, ocr_quality=ocr_q)

    if not criteria:
        for block in public_blocks + private_blocks:
            ptype = block.get("type", "public")
            add(ptype, block["title"], block["title"], block.get("text", "")[:500], source_kind="file")

    return criteria


def _normalize_key(title: str, ptype: str) -> tuple[str, str]:
    t = re.sub(r"\s+", " ", (title or "").strip().lower())
    return t, ptype


def _title_similar(a: str, b: str) -> bool:
    ka, kb = _normalize_key(a, "x")[0], _normalize_key(b, "x")[0]
    if ka == kb:
        return True
    if ka in kb or kb in ka:
        return True
    return False


def _renumber_criteria(items: list[EvaluationCriterion]) -> list[EvaluationCriterion]:
    counters = {"public": 0, "private": 0}
    out: list[EvaluationCriterion] = []
    for c in items:
        counters[c.policy_type] += 1
        prefix = "pub" if c.policy_type == "public" else "priv"
        out.append(
            c.model_copy(update={"criterion_id": f"{prefix}-{counters[c.policy_type]:03d}"})
        )
    return out


def merge_criteria_sources(
    llm_criteria: list[EvaluationCriterion],
    public_blocks: list[dict],
    private_blocks: list[dict],
) -> list[EvaluationCriterion]:
    """
    Union: file anchors (incl. screenshots) + LLM segments + rule segments not duplicated.
    """
    merged: list[EvaluationCriterion] = []
    seen: set[tuple[str, str]] = set()

    def push(c: EvaluationCriterion) -> None:
        key = _normalize_key(c.policy_title, c.policy_type)
        if key in seen:
            return
        seen.add(key)
        merged.append(c)

    for c in anchor_criteria_from_blocks(public_blocks, "public"):
        push(c)
    for c in anchor_criteria_from_blocks(private_blocks, "private"):
        push(c)

    for c in llm_criteria:
        push(c)

    rule = rule_based_criteria(public_blocks, private_blocks)
    for c in rule:
        if any(_title_similar(c.policy_title, m.policy_title) and c.policy_type == m.policy_type for m in merged):
            continue
        push(c)

    return _renumber_criteria(merged)


def _format_policy_block_for_extraction(blocks: list[dict], *, max_chars: int) -> str:
    if not blocks:
        return "(none)"
    parts: list[str] = []
    for b in blocks:
        text = (b.get("text") or "").strip()
        ocr_note = ""
        if b.get("ocr_quality") not in (None, "good"):
            ocr_note = f"\n[OCR: {b.get('ocr_quality')} — {b.get('ocr_quality_notes', '')}]"
        if len(text) > max_chars:
            text = text[:max_chars] + "\n[… truncated …]"
        parts.append(f"### {b['title']} ({b['type']}){ocr_note}\n{text}")
    return "\n\n".join(parts)


def _parse_criteria_matrix(text: str) -> list[EvaluationCriterion]:
    raw = extract_json_from_answer(text)
    data = json.loads(raw)
    items = data.get("criteria", data) if isinstance(data, dict) else data
    if not isinstance(items, list) or not items:
        raise ValueError("criteria must be a non-empty array")

    out: list[EvaluationCriterion] = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"criteria[{i}] must be an object")
        for key in ("criterion_id", "policy_title", "policy_type"):
            if key not in item:
                raise ValueError(f"criteria[{i}] missing {key}")
        ptype = item["policy_type"]
        if ptype not in ("public", "private"):
            raise ValueError(f"criteria[{i}].policy_type invalid")
        out.append(
            EvaluationCriterion(
                criterion_id=str(item["criterion_id"]),
                policy_title=str(item["policy_title"]),
                policy_type=ptype,
                source_document=str(item.get("source_document", "")),
                requirement=str(item.get("requirement", "")),
                source_kind=str(item.get("source_kind", "segment")),
                ocr_quality=str(item.get("ocr_quality", "good")),
            )
        )
    return out


def extract_criteria_matrix(
    public_blocks: list[dict],
    private_blocks: list[dict],
    output_language: str,
    session_id: str,
) -> list[EvaluationCriterion]:
    rule = rule_based_criteria(public_blocks, private_blocks)
    if llm_client.provider == "rule_based":
        return merge_criteria_sources(rule, public_blocks, private_blocks)

    lang = output_language if output_language in LANGUAGE_HINTS else "match_document"
    max_chars = settings.evaluator_max_policy_chars_extraction
    user_body = CRITERIA_EXTRACTION_USER_TEMPLATE.format(
        public_block=_format_policy_block_for_extraction(public_blocks, max_chars=max_chars),
        private_block=_format_policy_block_for_extraction(private_blocks, max_chars=max_chars),
        language_hint=LANGUAGE_HINTS[lang],
        file_count=len(public_blocks) + len(private_blocks),
        image_count=sum(1 for b in public_blocks + private_blocks if b.get("is_image")),
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": CRITERIA_EXTRACTION_SYSTEM}]},
        {"role": "user", "content": [{"type": "text", "text": user_body}]},
    ]
    answer = llm_client.chat_messages(
        messages,
        session_id=f"{session_id}_criteria",
        max_new_tokens=output_tokens_for_criteria(len(public_blocks) + len(private_blocks) + 20),
    )
    try:
        llm_criteria = _parse_criteria_matrix(answer)
    except (json.JSONDecodeError, ValueError):
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
        messages.append({"role": "user", "content": [{"type": "text", "text": CRITERIA_EXTRACTION_RETRY}]})
        answer2 = llm_client.chat_messages(
            messages,
            session_id=f"{session_id}_criteria_retry",
            max_new_tokens=output_tokens_for_criteria(len(public_blocks) + len(private_blocks) + 20),
        )
        llm_criteria = _parse_criteria_matrix(answer2)

    return merge_criteria_sources(llm_criteria or rule, public_blocks, private_blocks)


def _recalculate_overall(evals: list[PolicyEvaluation]) -> tuple[float, str]:
    scored = [e for e in evals if e.compliance_status in SCORABLE_STATUSES]
    if not scored:
        return 0.0, "non_compliant"
    overall = sum(e.score for e in scored) / len(scored)
    if overall >= 80:
        st = "compliant"
    elif overall >= 40:
        st = "partially_compliant"
    else:
        st = "non_compliant"
    return round(overall, 1), st


def _insufficient_for_ocr(criterion: EvaluationCriterion) -> PolicyEvaluation:
    return PolicyEvaluation(
        criterion_id=criterion.criterion_id,
        policy_title=criterion.policy_title,
        policy_type=criterion.policy_type,
        compliance_status="insufficient_evidence",
        score=0,
        gaps_identified=(
            f"جودة OCR للوثيقة المصدر ({criterion.source_document}) ضعيفة — "
            "لا يمكن إصدار حكم امتثال موثوق."
        ),
        recommendations="أعد رفع الوثيقة بجودة أعلى (PDF نصي أو صورة أوضح) ثم أعد التقييم.",
    )


def align_company_result(
    result: CompanyEvaluationResult,
    criteria: list[EvaluationCriterion],
) -> CompanyEvaluationResult:
    by_id = {e.criterion_id: e for e in result.policy_evaluations if e.criterion_id}
    by_title: dict[tuple[str, str], PolicyEvaluation] = {}
    for e in result.policy_evaluations:
        by_title.setdefault(_normalize_key(e.policy_title, e.policy_type), e)

    aligned: list[PolicyEvaluation] = []
    for c in criteria:
        if c.ocr_quality in ("poor", "failed"):
            aligned.append(_insufficient_for_ocr(c))
            continue

        pe = by_id.get(c.criterion_id)
        if not pe:
            pe = by_title.get(_normalize_key(c.policy_title, c.policy_type))

        if pe:
            status = pe.compliance_status
            if c.ocr_quality == "low" and status == "met":
                status = "partially_met"
                score = min(pe.score, 50)
                gap = (pe.gaps_identified or "") + " [تحذير: جودة OCR منخفضة للمصدر.]"
            else:
                score = pe.score
                gap = pe.gaps_identified
            aligned.append(
                PolicyEvaluation(
                    criterion_id=c.criterion_id,
                    policy_title=c.policy_title,
                    policy_type=c.policy_type,
                    compliance_status=status,
                    score=score,
                    gaps_identified=gap,
                    recommendations=pe.recommendations,
                )
            )
        else:
            aligned.append(
                PolicyEvaluation(
                    criterion_id=c.criterion_id,
                    policy_title=c.policy_title,
                    policy_type=c.policy_type,
                    compliance_status="not_evaluated",
                    score=0,
                    gaps_identified="لم يُرجع النموذج تقييماً لهذا المعيار — سيتم إعادة المحاولة أو يحتاج مراجعة يدوية.",
                    recommendations="أعد تشغيل التقييم أو راجع المعيار يدوياً.",
                )
            )

    overall, status = _recalculate_overall(aligned)
    return CompanyEvaluationResult(
        company_id=result.company_id,
        company_name=result.company_name,
        overall_score=overall,
        status=status,
        policy_evaluations=aligned,
    )


def parse_and_align_company_evaluation(text: str, criteria: list[EvaluationCriterion]) -> CompanyEvaluationResult:
    result = parse_company_evaluation(text)
    return align_company_result(result, criteria)


def _format_blocks(blocks: list[dict], *, max_chars: int, default_type: str = "") -> str:
    if not blocks:
        return "(none)"
    parts: list[str] = []
    for b in blocks:
        text = (b.get("text") or "").strip()
        if len(text) > max_chars:
            text = text[:max_chars] + "\n[… truncated …]"
        label = b.get("type") or default_type
        parts.append(f"### {b['title']}" + (f" ({label})" if label else "") + f"\n{text}")
    return "\n\n".join(parts)


def missing_criteria(
    result: CompanyEvaluationResult,
    criteria: list[EvaluationCriterion],
) -> list[EvaluationCriterion]:
    pe_map = {p.criterion_id: p for p in result.policy_evaluations}
    missing: list[EvaluationCriterion] = []
    for c in criteria:
        if c.ocr_quality in ("poor", "failed"):
            continue
        pe = pe_map.get(c.criterion_id)
        if pe is None or pe.compliance_status == "not_evaluated":
            missing.append(c)
    return missing


def retry_missing_evaluations(
    company: Any,
    missing: list[EvaluationCriterion],
    public_blocks: list[dict],
    private_blocks: list[dict],
    company_blocks: list[dict],
    output_language: str,
    session_id: str,
) -> list[PolicyEvaluation]:
    if not missing or llm_client.provider == "rule_based":
        return []

    from app.evaluator.ocr_quality import format_ocr_warnings
    from app.evaluator.prompts import EVALUATOR_SYSTEM

    lang = output_language if output_language in LANGUAGE_HINTS else "match_document"
    body = EVALUATOR_MISSING_CRITERIA_TEMPLATE.format(
        company_json=json.dumps(company.model_dump(), ensure_ascii=False),
        criteria_block=json.dumps([c.model_dump() for c in missing], ensure_ascii=False, indent=2),
        public_block=_format_blocks(public_blocks, max_chars=settings.evaluator_max_policy_chars, default_type="public"),
        private_block=_format_blocks(private_blocks, max_chars=settings.evaluator_max_policy_chars, default_type="private"),
        company_block=_format_blocks(company_blocks, max_chars=settings.evaluator_max_document_chars),
        ocr_warnings=format_ocr_warnings(public_blocks + private_blocks + company_blocks),
        language_hint=LANGUAGE_HINTS[lang],
    )
    messages = [
        {"role": "system", "content": [{"type": "text", "text": EVALUATOR_SYSTEM}]},
        {"role": "user", "content": [{"type": "text", "text": body}]},
    ]
    answer = llm_client.chat_messages(
        messages,
        session_id=f"{session_id}_missing",
        max_new_tokens=output_tokens_for_criteria(len(missing)),
    )
    from app.evaluator.parser import parse_policy_evaluations_list

    try:
        return parse_policy_evaluations_list(answer)
    except (json.JSONDecodeError, ValueError):
        return []


def merge_retry_into_result(
    result: CompanyEvaluationResult,
    retry_evals: list[PolicyEvaluation],
    criteria: list[EvaluationCriterion],
) -> CompanyEvaluationResult:
    if not retry_evals:
        return result
    by_id = {e.criterion_id: e for e in retry_evals if e.criterion_id}
    by_title = {_normalize_key(e.policy_title, e.policy_type): e for e in retry_evals}
    updated: list[PolicyEvaluation] = []
    for pe in result.policy_evaluations:
        if pe.compliance_status != "not_evaluated":
            updated.append(pe)
            continue
        fix = by_id.get(pe.criterion_id) or by_title.get(_normalize_key(pe.policy_title, pe.policy_type))
        if fix and fix.compliance_status in SCORABLE_STATUSES | {"insufficient_evidence"}:
            updated.append(
                PolicyEvaluation(
                    criterion_id=pe.criterion_id,
                    policy_title=pe.policy_title,
                    policy_type=pe.policy_type,
                    compliance_status=fix.compliance_status,
                    score=fix.score,
                    gaps_identified=fix.gaps_identified,
                    recommendations=fix.recommendations,
                )
            )
        else:
            updated.append(pe)
    overall, status = _recalculate_overall(updated)
    return CompanyEvaluationResult(
        company_id=result.company_id,
        company_name=result.company_name,
        overall_score=overall,
        status=status,
        policy_evaluations=updated,
    )
