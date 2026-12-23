import json
import re

from app.evaluator.models import CompanyEvaluationResult, PolicyEvaluation


def extract_json_from_answer(text: str) -> str:
    t = (text or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", t)
    if m:
        return m.group(1).strip()
    start = t.find("{")
    end = t.rfind("}")
    if start != -1 and end > start:
        return t[start : end + 1]
    start = t.find("[")
    end = t.rfind("]")
    if start != -1 and end > start:
        return t[start : end + 1]
    return t


def _validate_policy_eval(item: dict, idx: int) -> PolicyEvaluation:
    required = ("policy_title", "policy_type", "compliance_status", "score")
    for key in required:
        if key not in item:
            raise ValueError(f"policy_evaluations[{idx}] missing {key}")
    ptype = item["policy_type"]
    if ptype not in ("public", "private"):
        raise ValueError(f"policy_evaluations[{idx}].policy_type invalid")
    status = item["compliance_status"]
    allowed = ("met", "partially_met", "not_met", "insufficient_evidence", "not_evaluated")
    if status not in allowed:
        raise ValueError(f"policy_evaluations[{idx}].compliance_status invalid")
    score = int(item["score"])
    if score < 0 or score > 100:
        raise ValueError(f"policy_evaluations[{idx}].score out of range")
    return PolicyEvaluation(
        criterion_id=str(item.get("criterion_id", "")),
        policy_title=str(item["policy_title"]),
        policy_type=ptype,
        compliance_status=status,
        score=score,
        gaps_identified=str(item.get("gaps_identified", "")),
        recommendations=str(item.get("recommendations", "")),
    )


def parse_policy_evaluations_list(text: str) -> list[PolicyEvaluation]:
    raw = extract_json_from_answer(text)
    data = json.loads(raw)
    if isinstance(data, dict) and "policy_evaluations" in data:
        items = data["policy_evaluations"]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError("expected policy_evaluations array")
    if not isinstance(items, list):
        raise ValueError("policy_evaluations must be an array")
    return [_validate_policy_eval(e, i) for i, e in enumerate(items)]


def parse_company_evaluation(text: str) -> CompanyEvaluationResult:
    raw = extract_json_from_answer(text)
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("company evaluation must be a JSON object")

    for key in ("company_id", "company_name", "overall_score", "status"):
        if key not in data:
            raise ValueError(f"missing {key}")

    status = data["status"]
    if status not in ("compliant", "partially_compliant", "non_compliant"):
        raise ValueError("status must be compliant | partially_compliant | non_compliant")

    evals = data.get("policy_evaluations", [])
    if not isinstance(evals, list):
        raise ValueError("policy_evaluations must be an array")

    return CompanyEvaluationResult(
        company_id=int(data["company_id"]),
        company_name=str(data["company_name"]),
        overall_score=float(data["overall_score"]),
        status=status,
        policy_evaluations=[_validate_policy_eval(e, i) for i, e in enumerate(evals)],
    )
