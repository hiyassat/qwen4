import json
import time

from app.evaluator.models import EvaluatorRunStatus


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_evaluator_governance_template(client):
    body = client.get("/evaluator/governance-template").json()
    assert "public_policies" in body["shape"]
    assert "companies" in body["shape"]


def test_evaluator_governance_template(client):
    body = client.get("/evaluator/governance-template").json()
    assert "public_policies" in body["shape"]
    assert "companies" in body["shape"]
    assert "evaluation_settings" in body["shape"]
    assert "example_evaluation_settings" in body


def test_evaluator_status_scoring_features(client):
    body = client.get("/evaluator/status").json()
    assert "scoring_features" in body
    assert body["scoring_features"]["administrative_compliance"] is True


def test_evaluator_multipart_with_scoring_settings(client, tmp_path):
    pub = tmp_path / "pub.txt"
    co = tmp_path / "co.txt"
    pub.write_text("Public policy", encoding="utf-8")
    co.write_text("Company evidence", encoding="utf-8")

    companies = json.dumps(
        [
            {
                "company_number": 1,
                "company_name": "Tech Co",
                "bid_bond_value": 6000,
                "financial_bid_value": 95000,
            }
        ]
    )
    settings = json.dumps(
        {
            "bond_percentage": 5,
            "tender_estimated_value": 100000,
            "tech_weight": 0.7,
            "fin_weight": 0.3,
        }
    )

    with pub.open("rb") as f1, co.open("rb") as f2:
        r = client.post(
            "/evaluator/run",
            data={"companies": companies, "evaluation_settings": settings},
            files=[
                ("public_policies", ("pub.txt", f1, "text/plain")),
                ("company_1_files", ("co.txt", f2, "text/plain")),
            ],
        )
    assert r.status_code == 200
    run_id = r.json()["run_id"]

    deadline = time.time() + 10
    poll = None
    while time.time() < deadline:
        poll = client.get(f"/evaluator/runs/{run_id}").json()
        if poll["status"] in (EvaluatorRunStatus.COMPLETED, EvaluatorRunStatus.FAILED):
            break
        time.sleep(0.05)
    assert poll["status"] == "completed"
    assert poll["evaluation_settings"]["bond_percentage"] == 5.0
    result = poll["results"][0]
    assert result["technical_score"] == result["overall_score"]
    assert "weighted_overall_score" in result
    assert "administrative_status" in result
    assert "risk_score" in result


def test_evaluator_multipart_run(client, sample_companies_json, tmp_path):
    pub = tmp_path / "pub.txt"
    co = tmp_path / "co.txt"
    pub.write_text("Public policy", encoding="utf-8")
    co.write_text("Company evidence", encoding="utf-8")

    with pub.open("rb") as f1, co.open("rb") as f2:
        r = client.post(
            "/evaluator/run",
            data={"companies": sample_companies_json},
            files=[
                ("public_policies", ("pub.txt", f1, "text/plain")),
                ("company_1_files", ("co.txt", f2, "text/plain")),
            ],
        )
    assert r.status_code == 200
    body = r.json()
    assert "progress" in client.get(f"/evaluator/runs/{body['run_id']}").json()
    assert body["request"]["public_policies"] == ["pub.txt"]
    assert body["request"]["companies"][0]["files"] == ["co.txt"]
    run_id = body["run_id"]

    deadline = time.time() + 10
    while time.time() < deadline:
        poll = client.get(f"/evaluator/runs/{run_id}").json()
        if poll["status"] in (EvaluatorRunStatus.COMPLETED, EvaluatorRunStatus.FAILED):
            break
        time.sleep(0.05)
    assert poll["status"] == "completed"


def test_evaluator_auto_companies_from_files(client, tmp_path):
    co = tmp_path / "co.txt"
    co.write_text("evidence", encoding="utf-8")
    with co.open("rb") as f:
        r = client.post(
            "/evaluator/run",
            data={"companies": "[]"},
            files=[("company_1_files", ("co.txt", f, "text/plain"))],
        )
    assert r.status_code == 200
    assert r.json()["request"]["companies"][0]["company_number"] == 1


def test_evaluator_missing_company_files(client, sample_companies_json, tmp_path):
    pub = tmp_path / "pub.txt"
    pub.write_text("only public", encoding="utf-8")
    with pub.open("rb") as f1:
        r = client.post(
            "/evaluator/run",
            data={"companies": sample_companies_json},
            files=[("public_policies", ("pub.txt", f1, "text/plain"))],
        )
    assert r.status_code == 400


def test_clear_evaluator_runs(client):
    r = client.delete("/evaluator/runs")
    assert r.status_code == 200
    assert client.get("/evaluator/runs").json() == []
