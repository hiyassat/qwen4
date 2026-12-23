import pytest

from app.evaluator.parser import extract_json_from_answer, parse_company_evaluation


SAMPLE = """
```json
{
  "company_id": 1,
  "company_name": "Tech Co",
  "overall_score": 75,
  "status": "partially_compliant",
  "policy_evaluations": [
    {
      "policy_title": "Cyber Policy",
      "policy_type": "public",
      "compliance_status": "partially_met",
      "score": 50,
      "gaps_identified": "Missing audit logs",
      "recommendations": "Enable SIEM"
    }
  ]
}
```
"""


def test_extract_json_from_markdown_fence():
    raw = extract_json_from_answer(SAMPLE)
    assert raw.startswith("{")


def test_parse_company_evaluation():
    result = parse_company_evaluation(SAMPLE)
    assert result.company_id == 1
    assert result.status == "partially_compliant"
    assert result.overall_score == 75
    assert len(result.policy_evaluations) == 1
    assert result.policy_evaluations[0].score == 50


def test_parse_invalid_status_raises():
    bad = '{"company_id":1,"company_name":"X","overall_score":10,"status":"bad","policy_evaluations":[]}'
    with pytest.raises(ValueError):
        parse_company_evaluation(bad)


def test_parse_not_evaluated_and_insufficient_evidence():
    raw = """{
      "company_id": 1,
      "company_name": "Co",
      "overall_score": 50,
      "status": "partially_compliant",
      "policy_evaluations": [
        {"criterion_id": "pub-001", "policy_title": "A", "policy_type": "public",
         "compliance_status": "not_evaluated", "score": 0, "gaps_identified": "", "recommendations": ""},
        {"criterion_id": "pub-002", "policy_title": "B", "policy_type": "public",
         "compliance_status": "insufficient_evidence", "score": 0, "gaps_identified": "ocr", "recommendations": ""}
      ]
    }"""
    result = parse_company_evaluation(raw)
    assert result.policy_evaluations[0].compliance_status == "not_evaluated"
    assert result.policy_evaluations[1].compliance_status == "insufficient_evidence"
