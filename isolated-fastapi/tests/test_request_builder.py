from app.evaluator.models import CompanyInfo, EvaluationFileBundle
from app.evaluator.request_builder import build_manifest_and_payloads


def test_multi_company_file_lists():
    companies = [
        CompanyInfo(company_number=1, company_name="Co1"),
        CompanyInfo(company_number=2, company_name="Co2"),
    ]
    bundle = EvaluationFileBundle(
        public_files=[("pubA.pdf", b"a"), ("pubB.pdf", b"b")],
        private_files=[("priv.pdf", b"x")],
        company_files={
            1: [("c1.pdf", b"1")],
            2: [("c2a.pdf", b"2a"), ("c2b.pdf", b"2b")],
        },
    )
    manifest, payloads, snapshot = build_manifest_and_payloads(companies, bundle, "ar")
    assert len(snapshot.public_policies) == 2
    assert len(snapshot.private_policies) == 1
    assert snapshot.companies[1].files == ["c2a.pdf", "c2b.pdf"]
    assert len(payloads) == 6
