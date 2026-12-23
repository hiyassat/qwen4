from __future__ import annotations

import json
from pathlib import Path

from app.config import settings
from app.evaluator.models import EvaluatorRun


class EvaluatorRunStore:
    """Persist evaluator runs as JSON so they survive server restarts."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or settings.evaluator_runs_dir
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, run_id: str) -> Path:
        return self.root / f"{run_id}.json"

    def save(self, run: EvaluatorRun) -> None:
        if not settings.evaluator_persist_runs:
            return
        data = run.model_dump(mode="json")
        self._path(run.id).write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load(self, run_id: str) -> EvaluatorRun | None:
        path = self._path(run_id)
        if not path.is_file():
            return None
        return EvaluatorRun.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def list_runs(self) -> list[EvaluatorRun]:
        runs: list[EvaluatorRun] = []
        for path in sorted(self.root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                runs.append(EvaluatorRun.model_validate(json.loads(path.read_text(encoding="utf-8"))))
            except (json.JSONDecodeError, ValueError):
                continue
        return runs

    def delete_all(self) -> int:
        count = 0
        for path in self.root.glob("*.json"):
            path.unlink(missing_ok=True)
            count += 1
        return count

    def delete(self, run_id: str) -> None:
        self._path(run_id).unlink(missing_ok=True)
