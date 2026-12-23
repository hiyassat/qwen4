import importlib

from app.evaluator.criteria import align_company_result, rule_based_criteria
from app.evaluator.engine import _rule_based_evaluation
from app.evaluator.models import CompanyEvaluationResult, CompanyInfo, EvaluationFileBundle, PolicyEvaluation
from app.evaluator.request_builder import build_manifest_and_payloads, validate_bundle

from tests.conftest import wait_for_evaluator


def test_rule_based_evaluation():
    company = type("C", (), {"company_id": 1, "company_name": "Co"})()
    public = [{"title": "P1", "type": "public", "text": "يجب تقديم الاقرار.\n\nيشترط الالتزام بالمواصفات."}]
    criteria = rule_based_criteria(public, [])
    result = _rule_based_evaluation(company, criteria, [{"title": "E1", "text": "evidence"}])
    assert result.company_id == 1
    assert len(result.policy_evaluations) == len(criteria)


def test_align_company_result_same_titles():
    criteria = rule_based_criteria(
        [{"title": "Pub", "type": "public", "text": "يجب أ.\n\nيجب ب."}],
        [{"title": "Priv", "type": "private", "text": "Mini Computer 1 specs here."}],
    )
    partial = CompanyEvaluationResult(
        company_id=1,
        company_name="Co",
        overall_score=50,
        status="partially_compliant",
        policy_evaluations=[
            PolicyEvaluation(
                criterion_id=criteria[0].criterion_id,
                policy_title=criteria[0].policy_title,
                policy_type="public",
                compliance_status="met",
                score=100,
            )
        ],
    )
    aligned = align_company_result(partial, criteria)
    assert len(aligned.policy_evaluations) == len(criteria)
    assert aligned.policy_evaluations[0].policy_title == criteria[0].policy_title
    assert aligned.policy_evaluations[1].policy_title == criteria[1].policy_title


def test_build_manifest_from_lists(sample_files):
    companies = [CompanyInfo(company_number=1, company_name="Tech Co")]
    bundle = EvaluationFileBundle(
        public_files=sample_files["public"],
        private_files=[],
        company_files={1: sample_files["company_1"]},
    )
    manifest, payloads, snapshot = build_manifest_and_payloads(companies, bundle, "match_document")
    assert snapshot.public_policies == ["pub.txt"]
    assert snapshot.companies[0].files == ["co.txt"]
    assert len(manifest.public_policies) == 1
    assert len(payloads) == 2


def test_evaluator_run_completes(sample_files, isolated_paths):
    evaluator_engine = importlib.import_module("app.evaluator.engine").evaluator_engine
    companies = [CompanyInfo(company_number=1, company_name="Tech Co")]
    bundle = EvaluationFileBundle(
        public_files=sample_files["public"],
        private_files=[],
        company_files={1: sample_files["company_1"]},
    )
    manifest, payloads, snapshot = build_manifest_and_payloads(companies, bundle, "match_document")
    run = evaluator_engine.start_run_async(snapshot, manifest, payloads)
    data = wait_for_evaluator(run.id)
    assert data["status"] == "completed"
    assert data["request"]["companies"][0]["files"] == ["co.txt"]


def test_validate_missing_company_files_raises():
    companies = [CompanyInfo(company_number=1, company_name="X")]
    bundle = EvaluationFileBundle(company_files={1: []})
    try:
        validate_bundle(companies, bundle)
        assert False
    except ValueError:
        pass
