"""Deterministic admin, financial, weighted, and summary scoring for evaluator runs."""

from __future__ import annotations

import re
from typing import Literal

from app.evaluator.models import (
    CompanyEvaluationResult,
    CompanyInput,
    EvaluationCriterion,
    EvaluationSettings,
    ExtractionLog,
    EvaluatorProgress,
    PolicyEvaluation,
)

AdministrativeStatus = Literal["pass", "fail", "insufficient_data"]

_BOND_KEYWORDS = re.compile(
    r"(كفالة|ضمان|bond|guarantee|bank\s*guarantee|bid\s*bond|خطاب\s*ضمان)",
    re.IGNORECASE,
)


def normalize_weights(settings: EvaluationSettings) -> tuple[float, float]:
    total = settings.tech_weight + settings.fin_weight
    if total <= 0:
        return 1.0, 0.0
    if abs(total - 1.0) < 1e-6:
        return settings.tech_weight, settings.fin_weight
    return settings.tech_weight / total, settings.fin_weight / total


def required_bond_amount(settings: EvaluationSettings) -> float | None:
    if settings.tender_estimated_value is None:
        return None
    return settings.tender_estimated_value * settings.bond_percentage / 100.0


def infer_bond_proof_from_filenames(filenames: list[str]) -> bool:
    return any(_BOND_KEYWORDS.search(name or "") for name in filenames)


def check_administrative(
    company: CompanyInput,
    settings: EvaluationSettings,
    company_filenames: list[str],
) -> tuple[AdministrativeStatus, bool, list[str]]:
    """Return (status, excluded, notes)."""
    notes: list[str] = []
    required = required_bond_amount(settings)

    has_proof = company.has_bond_proof_document
    if has_proof is None:
        has_proof = bool(company_filenames) and infer_bond_proof_from_filenames(company_filenames)
        if has_proof:
            notes.append("وثيقة إثبات الكفالة مستنتجة من اسم الملف.")
        elif company_filenames and settings.require_bond_proof_document:
            has_proof = True
            notes.append("وُجدت ملفات للشركة — تُعتبر وثيقة إثبات افتراضياً.")

    bond_value = company.bid_bond_value
    if bond_value is None and required is None and not settings.require_bond_proof_document:
        return "insufficient_data", False, notes

    if required is None and bond_value is None:
        notes.append("لم تُحدَّد قيمة المناقسة التقديرية أو قيمة كفالة الدخول.")
        if settings.require_bond_proof_document and not has_proof:
            return "fail", True, notes + ["لا توجد وثيقة إثبات كفالة."]
        return "insufficient_data", False, notes

    if required is not None and bond_value is None:
        notes.append("قيمة كفالة الدخول غير متوفرة.")
        if settings.require_bond_proof_document and not has_proof:
            return "fail", True, notes + ["لا توجد وثيقة إثبات كفالة."]
        return "insufficient_data", False, notes

    if settings.require_bond_proof_document and not has_proof:
        notes.append("لم تُرفع وثيقة إثبات كفالة.")
        return "fail", True, notes

    if required is not None and bond_value is not None and bond_value < required:
        notes.append(
            f"كفالة الدخول ({bond_value:,.2f}) أقل من المطلوب ({required:,.2f} = "
            f"{settings.bond_percentage}% من {settings.tender_estimated_value:,.2f})."
        )
        return "fail", True, notes

    if bond_value is not None and required is not None:
        notes.append(f"كفالة الدخول ({bond_value:,.2f}) تستوفي الحد ({required:,.2f}).")
    return "pass", False, notes


def compute_financial_scores(
    companies: list[CompanyInput],
) -> dict[int, float | None]:
    bids: dict[int, float] = {}
    for co in companies:
        if co.financial_bid_value is not None and co.financial_bid_value > 0:
            bids[co.company_id] = co.financial_bid_value

    if not bids:
        return {co.company_id: None for co in companies}

    if len(bids) == 1:
        cid = next(iter(bids))
        return {co.company_id: (100.0 if co.company_id == cid else None) for co in companies}

    lowest = min(bids.values())
    out: dict[int, float | None] = {}
    for co in companies:
        bid = bids.get(co.company_id)
        if bid is None:
            out[co.company_id] = None
        else:
            out[co.company_id] = round((lowest / bid) * 100.0, 2)
    return out


def _ocr_logs_for_company(logs: list[ExtractionLog], company_id: int) -> list[ExtractionLog]:
    return [log for log in logs if log.company_number == company_id]


def _policy_logs(logs: list[ExtractionLog]) -> list[ExtractionLog]:
    return [log for log in logs if log.policy_side in ("public", "private")]


def compute_confidence_score(
    company_id: int,
    logs: list[ExtractionLog],
    policy_logs: list[ExtractionLog],
) -> int:
    relevant = _ocr_logs_for_company(logs, company_id) + policy_logs
    if not relevant:
        return 50
    good = sum(1 for log in relevant if log.ocr_quality == "good" and log.success)
    return round((good / len(relevant)) * 100)


def compute_completeness_score(
    result: CompanyEvaluationResult,
    criteria_total: int,
    files_done: int,
    files_total: int,
) -> int:
    if criteria_total <= 0:
        criteria_ratio = 1.0
    else:
        evaluated = sum(
            1
            for pe in result.policy_evaluations
            if pe.compliance_status not in ("not_evaluated",)
        )
        criteria_ratio = evaluated / criteria_total

    if files_total <= 0:
        files_ratio = 1.0
    else:
        files_ratio = min(1.0, files_done / files_total)

    return round(criteria_ratio * files_ratio * 100)


def compute_risk_score(
    result: CompanyEvaluationResult,
    admin_status: AdministrativeStatus,
    admin_excluded: bool,
    company_logs: list[ExtractionLog],
    financial_missing: bool,
) -> int:
    evals = result.policy_evaluations
    if not evals:
        base = 50
    else:
        risk_count = sum(
            1
            for pe in evals
            if pe.compliance_status in ("not_met", "insufficient_evidence", "not_evaluated")
        )
        partial = sum(1 for pe in evals if pe.compliance_status == "partially_met")
        base = round(((risk_count + partial * 0.5) / len(evals)) * 100)

    ocr_bad = sum(1 for log in company_logs if log.ocr_quality in ("poor", "failed"))
    if company_logs:
        base = min(100, base + round((ocr_bad / len(company_logs)) * 20))

    if admin_excluded or admin_status == "fail":
        base = min(100, base + 30)
    if financial_missing:
        base = min(100, base + 10)
    return base


def build_strengths(result: CompanyEvaluationResult, limit: int = 5) -> str:
    met = [
        pe
        for pe in result.policy_evaluations
        if pe.compliance_status == "met" and pe.score >= 80
    ]
    if not met:
        return ""
    lines = [f"• {pe.policy_title}" for pe in met[:limit]]
    if len(met) > limit:
        lines.append(f"• … و{len(met) - limit} معايير أخرى مطابقة")
    return "\n".join(lines)


def build_weaknesses(result: CompanyEvaluationResult, limit: int = 8) -> str:
    weak = [
        pe
        for pe in result.policy_evaluations
        if pe.compliance_status in ("not_met", "partially_met", "insufficient_evidence")
    ]
    if not weak:
        return ""
    lines: list[str] = []
    for pe in weak[:limit]:
        gap = (pe.gaps_identified or pe.policy_title).strip()
        if gap:
            lines.append(f"• {gap[:200]}")
    if len(weak) > limit:
        lines.append(f"• … و{len(weak) - limit} فجوات أخرى")
    return "\n".join(lines)


def build_risk_details(
    admin_notes: list[str],
    company_logs: list[ExtractionLog],
    financial_missing: bool,
    financial_score: float | None,
) -> str:
    parts: list[str] = []
    parts.extend(admin_notes)
    for log in company_logs:
        if log.ocr_quality in ("poor", "failed", "low"):
            note = log.ocr_quality_notes or log.title
            parts.append(f"OCR {log.ocr_quality}: {note}")
    if financial_missing:
        parts.append("قيمة العطاء المالي غير متوفرة — لم تُحسب الدرجة المالية.")
    elif financial_score is None:
        parts.append("الدرجة المالية غير متاحة.")
    return "\n".join(p for p in parts if p.strip())


def weighted_overall(
    technical: float,
    financial: float | None,
    tech_w: float,
    fin_w: float,
) -> float:
    if financial is None:
        return round(technical * tech_w + (100.0 if fin_w > 0 else 0.0) * fin_w, 2)
    return round(technical * tech_w + financial * fin_w, 2)


def apply_scoring_layer(
    results: list[CompanyEvaluationResult],
    companies: list[CompanyInput],
    settings: EvaluationSettings,
    extraction_logs: list[ExtractionLog],
    progress: EvaluatorProgress,
    criteria: list[EvaluationCriterion],
    company_filenames: dict[int, list[str]],
) -> tuple[list[CompanyEvaluationResult], list[str]]:
    tech_w, fin_w = normalize_weights(settings)
    financial_map = compute_financial_scores(companies)
    policy_logs = _policy_logs(extraction_logs)
    scoring_notes: list[str] = []

    if settings.tender_estimated_value is None:
        scoring_notes.append("tender_estimated_value غير محدد — الفرز الإداري قد يكون insufficient_data.")
    if not any(co.financial_bid_value for co in companies):
        scoring_notes.append("financial_bid_value غير متوفرة لأي شركة — الدرجة المالية null.")

    company_by_id = {co.company_id: co for co in companies}
    updated: list[CompanyEvaluationResult] = []

    for result in results:
        co = company_by_id.get(result.company_id)
        if not co:
            updated.append(result)
            continue

        filenames = company_filenames.get(result.company_id, [])
        admin_status, admin_excluded, admin_notes = check_administrative(co, settings, filenames)
        financial_score = financial_map.get(result.company_id)
        financial_missing = co.financial_bid_value is None

        technical = result.overall_score
        result.technical_score = technical

        if admin_excluded:
            result.administrative_status = admin_status
            result.administrative_excluded = True
            result.status = "administratively_excluded"
            result.financial_score = financial_score
            result.weighted_overall_score = 0.0
        else:
            result.administrative_status = admin_status
            result.administrative_excluded = False
            result.financial_score = financial_score
            result.weighted_overall_score = weighted_overall(
                technical, financial_score, tech_w, fin_w
            )

        co_logs = _ocr_logs_for_company(extraction_logs, result.company_id)
        result.confidence_score = compute_confidence_score(
            result.company_id, extraction_logs, policy_logs
        )
        result.completeness_score = compute_completeness_score(
            result,
            len(criteria),
            progress.files_done,
            progress.files_total,
        )
        result.risk_score = compute_risk_score(
            result,
            admin_status,
            admin_excluded,
            co_logs,
            financial_missing,
        )
        result.strengths = build_strengths(result)
        result.weaknesses = build_weaknesses(result)
        result.risk_details = build_risk_details(
            admin_notes, co_logs, financial_missing, financial_score
        )
        updated.append(result)

    return updated, scoring_notes
