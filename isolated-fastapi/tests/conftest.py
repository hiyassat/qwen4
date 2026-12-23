import importlib
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agent.orchestrator import AgentOrchestrator
from app.agent.sandbox import Sandbox
from app.config import settings
from app.evaluator.engine import EvaluatorEngine
from app.ftp.server import ftp_server_manager


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path: Path, monkeypatch):
    sandbox = tmp_path / "sandbox"
    data = tmp_path / "data"
    audit = data / "audit"
    memory_db = data / "memory.db"
    evaluator_dir = data / "evaluator"
    evaluator_runs_dir = evaluator_dir / "runs"
    evaluator_ocr_cache_dir = evaluator_dir / "ocr_cache"
    sandbox_db = sandbox / "agent.db"

    for p in (sandbox, audit, evaluator_dir, evaluator_runs_dir, evaluator_ocr_cache_dir):
        p.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(settings, "ftp_enabled", False)
    monkeypatch.setattr(settings, "sandbox_root", sandbox)
    monkeypatch.setattr(settings, "sandbox_db_path", sandbox_db)
    monkeypatch.setattr(settings, "audit_dir", audit)
    monkeypatch.setattr(settings, "data_dir", data)
    monkeypatch.setattr(settings, "memory_db_path", memory_db)
    monkeypatch.setattr(settings, "evaluator_upload_dir", evaluator_dir)
    monkeypatch.setattr(settings, "evaluator_runs_dir", evaluator_runs_dir)
    monkeypatch.setattr(settings, "evaluator_persist_runs", True)
    monkeypatch.setattr(settings, "evaluator_ocr_cache_dir", evaluator_ocr_cache_dir)
    monkeypatch.setattr(settings, "evaluator_ocr_workers", 2)
    monkeypatch.setattr(settings, "evaluator_prewarm_qwen", False)
    monkeypatch.setattr(settings, "qwen_enabled", False)
    monkeypatch.setattr(settings, "llm_api_key", "")

    from app.agent.audit import AuditLogger

    monkeypatch.setattr("app.agent.audit.audit_logger", AuditLogger(log_dir=audit))

    from app.agent.memory.short_term import ShortTermMemory
    from app.agent.memory.long_term import LongTermMemory

    monkeypatch.setattr("app.agent.memory.short_term_memory", ShortTermMemory())
    monkeypatch.setattr("app.agent.memory.long_term_memory", LongTermMemory(db_path=memory_db))

    sandbox_instance = Sandbox(root=sandbox, db_path=sandbox_db)
    monkeypatch.setattr("app.agent.sandbox.sandbox", sandbox_instance)

    agent_orch = AgentOrchestrator()
    eval_engine = EvaluatorEngine()

    orch_module = importlib.import_module("app.agent.orchestrator")
    monkeypatch.setattr(orch_module, "orchestrator", agent_orch)
    monkeypatch.setattr("app.api.routes.agent.orchestrator", agent_orch)
    monkeypatch.setattr("app.agent.orchestrator", agent_orch, raising=False)

    eval_module = importlib.import_module("app.evaluator.engine")
    monkeypatch.setattr(eval_module, "evaluator_engine", eval_engine)
    monkeypatch.setattr("app.api.routes.evaluator.evaluator_engine", eval_engine)
    monkeypatch.setattr("app.evaluator.engine", eval_engine, raising=False)

    ftp_server_manager._running = False
    ftp_server_manager._server = None


@pytest.fixture
def client(isolated_paths):
    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def sample_companies_json() -> str:
    return json.dumps([{"company_number": 1, "company_name": "Tech Co"}])


@pytest.fixture
def sample_files(tmp_path: Path) -> dict[str, list[tuple[str, bytes]]]:
    pub = tmp_path / "pub.txt"
    co = tmp_path / "co.txt"
    pub.write_text("Public: require security controls.", encoding="utf-8")
    co.write_text("Company: we have firewall controls.", encoding="utf-8")
    return {
        "public": [("pub.txt", pub.read_bytes())],
        "company_1": [("co.txt", co.read_bytes())],
    }


def wait_for_evaluator(run_id: str, timeout: float = 10.0) -> dict:
    eval_module = importlib.import_module("app.evaluator.engine")
    evaluator_engine = eval_module.evaluator_engine
    from app.evaluator.models import EvaluatorRunStatus

    deadline = time.time() + timeout
    while time.time() < deadline:
        run = evaluator_engine.get_run(run_id)
        if run and run.status in (EvaluatorRunStatus.COMPLETED, EvaluatorRunStatus.FAILED):
            return run.model_dump(mode="json")
        time.sleep(0.05)
    raise TimeoutError(f"Evaluator run {run_id} did not finish in {timeout}s")
