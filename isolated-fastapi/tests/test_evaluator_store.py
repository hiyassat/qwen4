from app.evaluator.engine import EvaluatorEngine
from app.evaluator.models import EvaluatorProgress, EvaluatorRun, EvaluatorRunStatus
from app.evaluator.store import EvaluatorRunStore


def test_store_save_and_load(tmp_path, monkeypatch):
    runs_dir = tmp_path / "runs"
    monkeypatch.setattr("app.config.settings.evaluator_runs_dir", runs_dir)
    monkeypatch.setattr("app.config.settings.evaluator_persist_runs", True)

    store = EvaluatorRunStore(runs_dir)
    run = EvaluatorRun(
        id="abc-123",
        status=EvaluatorRunStatus.COMPLETED,
        progress=EvaluatorProgress(percent=100.0, phase="completed", message="done"),
    )
    store.save(run)
    loaded = store.load("abc-123")
    assert loaded is not None
    assert loaded.status == EvaluatorRunStatus.COMPLETED
    assert loaded.progress.percent == 100.0


def test_engine_loads_persisted_runs(tmp_path, monkeypatch):
    runs_dir = tmp_path / "runs"
    monkeypatch.setattr("app.config.settings.evaluator_runs_dir", runs_dir)
    monkeypatch.setattr("app.config.settings.evaluator_persist_runs", True)

    store = EvaluatorRunStore(runs_dir)
    store.save(EvaluatorRun(id="persist-me", status=EvaluatorRunStatus.FAILED, error="x"))

    engine = EvaluatorEngine()
    assert engine.get_run("persist-me") is not None
    assert engine.get_run("persist-me").status == EvaluatorRunStatus.FAILED
