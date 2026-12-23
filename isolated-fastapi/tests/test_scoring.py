import json

import pytest

from app.evaluator.models import (
    CompanyEvaluationResult,
    CompanyInput,
    EvaluationSettings,
    EvaluatorProgress,
    ExtractionLog,
    PolicyEvaluation,
)
from app.evaluator.scoring import (
    apply_scoring_layer,
    check_administrative,
    compute_financial_scores,
    normalize_weights,
    required_bond_amount,
    weighted_overall,
)


def _company_result(
    company_id: int,
    overall: float,
    *,
    status: str = "partially_compliant",
    evals: list[PolicyEvaluation] | None = None,
) -> CompanyEvaluationResult:
    if evals is None:
        evals = [
            PolicyEvaluation(
                criterion_id="pub-001",
                policy_title="Security",
                policy_type="public",
                compliance_status="met",
                score=100,
            ),
            PolicyEvaluation(
                criterion_id="pub-002",
                policy_title="Backup",
                policy_type="public",
                compliance_status="not_met",
                score=0,
                gaps_identified="No backup plan",
            ),
        ]
    return CompanyEvaluationResult(
        company_id=company_id,
        company_name=f"Co {company_id}",
        overall_score=overall,
        status=status,
        policy_evaluations=evals,
    )


def test_normalize_weights():
    settings = EvaluationSettings(tech_weight=0.7, fin_weight=0.3)
    assert normalize_weights(settings) == (0.7, 0.3)

    settings2 = EvaluationSettings(tech_weight=0.6, fin_weight=0.6)
    assert normalize_weights(settings2) == (0.5, 0.5)


def test_required_bond_amount():
    settings = EvaluationSettings(bond_percentage=5.0, tender_estimated_value=100_000)
    assert required_bond_amount(settings) == 5000.0


def test_admin_pass():
    settings = EvaluationSettings(bond_percentage=5.0, tender_estimated_value=100_000)
    company = CompanyInput(
        company_id=1,
        company_name="A",
        bid_bond_value=6000,
        has_bond_proof_document=True,
    )
    status, excluded, _ = check_administrative(company, settings, ["كفالة.pdf"])
    assert status == "pass"
    assert excluded is False


def test_admin_fail_low_bond():
    settings = EvaluationSettings(bond_percentage=5.0, tender_estimated_value=100_000)
    company = CompanyInput(
        company_id=1,
        company_name="A",
        bid_bond_value=1000,
        has_bond_proof_document=True,
    )
    status, excluded, notes = check_administrative(company, settings, ["bond.pdf"])
    assert status == "fail"
    assert excluded is True
    assert any("أقل" in n for n in notes)


def test_admin_insufficient_data():
    settings = EvaluationSettings(require_bond_proof_document=False)
    company = CompanyInput(company_id=1, company_name="A")
    status, excluded, _ = check_administrative(company, settings, [])
    assert status == "insufficient_data"
    assert excluded is False


def test_financial_scores_three_companies():
    companies = [
        CompanyInput(company_id=1, company_name="A", financial_bid_value=90_000),
        CompanyInput(company_id=2, company_name="B", financial_bid_value=100_000),
        CompanyInput(company_id=3, company_name="C", financial_bid_value=120_000),
    ]
    scores = compute_financial_scores(companies)
    assert scores[1] == 100.0
    assert scores[2] == 90.0
    assert scores[3] == 75.0


def test_financial_single_company():
    companies = [CompanyInput(company_id=1, company_name="A", financial_bid_value=50_000)]
    assert compute_financial_scores(companies)[1] == 100.0


def test_weighted_overall():
    assert weighted_overall(80.0, 90.0, 0.7, 0.3) == pytest.approx(83.0)
    assert weighted_overall(80.0, None, 0.7, 0.3) == pytest.approx(86.0)


def test_apply_scoring_layer_admin_excluded():
    settings = EvaluationSettings(
        bond_percentage=5.0,
        tender_estimated_value=100_000,
        tech_weight=0.7,
        fin_weight=0.3,
    )
    companies = [
        CompanyInput(
            company_id=1,
            company_name="Fail Co",
            bid_bond_value=100,
            financial_bid_value=90_000,
            has_bond_proof_document=True,
        ),
        CompanyInput(
            company_id=2,
            company_name="Pass Co",
            bid_bond_value=6000,
            financial_bid_value=100_000,
            has_bond_proof_document=True,
        ),
    ]
    results = [_company_result(1, 70.0), _company_result(2, 80.0)]
    progress = EvaluatorProgress(files_done=2, files_total=2)
    updated, notes = apply_scoring_layer(
        results,
        companies,
        settings,
        [],
        progress,
        [],
        {1: ["bid.pdf"], 2: ["bid.pdf"]},
    )
    fail = next(r for r in updated if r.company_id == 1)
    ok = next(r for r in updated if r.company_id == 2)
    assert fail.administrative_excluded is True
    assert fail.status == "administratively_excluded"
    assert fail.weighted_overall_score == 0.0
    assert fail.technical_score == 70.0
    assert fail.overall_score == 70.0
    assert ok.administrative_status == "pass"
    assert ok.financial_score == 90.0
    assert ok.weighted_overall_score == pytest.approx(83.0)
    assert isinstance(notes, list)


def test_overall_score_alias_preserved():
    settings = EvaluationSettings()
    companies = [CompanyInput(company_id=1, company_name="A")]
    result = _company_result(1, 55.5)
    updated, _ = apply_scoring_layer(
        [result],
        companies,
        settings,
        [],
        EvaluatorProgress(files_done=1, files_total=1),
        [],
        {1: ["evidence.txt"]},
    )
    assert updated[0].overall_score == 55.5
    assert updated[0].technical_score == 55.5


def test_confidence_from_extraction_logs():
    settings = EvaluationSettings()
    companies = [CompanyInput(company_id=1, company_name="A")]
    logs = [
        ExtractionLog(
            file_index=0,
            title="co",
            path="/x",
            chars=100,
            method="txt",
            success=True,
            company_number=1,
            ocr_quality="good",
        ),
        ExtractionLog(
            file_index=1,
            title="co2",
            path="/y",
            chars=50,
            method="pdf_ocr",
            success=True,
            company_number=1,
            ocr_quality="poor",
        ),
    ]
    updated, _ = apply_scoring_layer(
        [_company_result(1, 50.0)],
        companies,
        settings,
        logs,
        EvaluatorProgress(files_done=2, files_total=2),
        [],
        {1: ["a.pdf"]},
    )
    assert 0 <= updated[0].confidence_score <= 100
    assert updated[0].risk_score >= 0
