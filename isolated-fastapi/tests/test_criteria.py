from app.evaluator.criteria import (
    align_company_result,
    anchor_criteria_from_blocks,
    merge_criteria_sources,
    rule_based_criteria,
)
from app.evaluator.models import CompanyEvaluationResult, EvaluationCriterion, PolicyEvaluation


def test_public_policy_splits_into_multiple_criteria():
    public = [
        {
            "title": "الشروط المرجعية",
            "type": "public",
            "text": "المادة الأولى: الالتزام بالنظام.\n\nالمادة الثانية: تقديم الضمانات.\n\nيجب تسليم العينات.",
        }
    ]
    criteria = rule_based_criteria(public, [])
    assert len(criteria) >= 2
    assert all(c.policy_type == "public" for c in criteria)


def test_private_policy_splits_equipment_sections():
    private = [
        {
            "title": "مواصفات BTEC",
            "type": "private",
            "text": "Mini Computer 1 Intel Core Ultra RAM 16GB.\n\nLaptop 2 Intel Core Ultra 7 RAM 16GB.",
        }
    ]
    criteria = rule_based_criteria([], private)
    assert len(criteria) >= 2
    assert all(c.policy_type == "private" for c in criteria)


def test_screenshot_gets_anchor_criterion():
    blocks = [
        {
            "title": "Screenshot 2026-04-05 130301.png",
            "type": "public",
            "text": "tiny",
            "path": "/f.png",
            "is_image": True,
            "ocr_quality": "poor",
        }
    ]
    anchors = anchor_criteria_from_blocks(blocks, "public")
    assert len(anchors) == 1
    assert anchors[0].source_kind == "image"
    assert "[لقطة/صورة]" in anchors[0].policy_title


def test_merge_includes_file_anchors():
    public = [{"title": "اقرار.pdf", "type": "public", "text": "يجب التوقيع.", "path": "/a.pdf"}]
    merged = merge_criteria_sources([], public, [])
    assert any("[وثيقة]" in c.policy_title for c in merged)


def test_align_missing_uses_not_evaluated_not_not_met():
    criteria = [
        EvaluationCriterion(
            criterion_id="pub-001",
            policy_title="معيار أ",
            policy_type="public",
        ),
        EvaluationCriterion(
            criterion_id="pub-002",
            policy_title="معيار ب",
            policy_type="public",
        ),
    ]
    partial = CompanyEvaluationResult(
        company_id=1,
        company_name="Co",
        overall_score=100,
        status="compliant",
        policy_evaluations=[
            PolicyEvaluation(
                criterion_id="pub-001",
                policy_title="معيار أ",
                policy_type="public",
                compliance_status="met",
                score=100,
            )
        ],
    )
    aligned = align_company_result(partial, criteria)
    missing_pe = aligned.policy_evaluations[1]
    assert missing_pe.compliance_status == "not_evaluated"


def test_align_poor_ocr_uses_insufficient_evidence():
    criteria = [
        EvaluationCriterion(
            criterion_id="pub-001",
            policy_title="صورة BOQ",
            policy_type="public",
            source_document="shot.png",
            ocr_quality="poor",
            source_kind="image",
        )
    ]
    aligned = align_company_result(
        CompanyEvaluationResult(
            company_id=1,
            company_name="Co",
            overall_score=0,
            status="non_compliant",
            policy_evaluations=[],
        ),
        criteria,
    )
    assert aligned.policy_evaluations[0].compliance_status == "insufficient_evidence"
