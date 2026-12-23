import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4

from app.config import settings


class AuditLogger:
    """Append-only, hash-chained audit log for compliance review."""

    def __init__(self, log_dir: Path | None = None) -> None:
        self.log_dir = log_dir or settings.audit_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._chain_file = self.log_dir / "chain_head.json"

    def _current_head(self) -> str:
        if not self._chain_file.exists():
            return "genesis"
        return json.loads(self._chain_file.read_text(encoding="utf-8")).get("head", "genesis")

    def _set_head(self, head: str) -> None:
        self._chain_file.write_text(
            json.dumps({"head": head, "updated_at": datetime.now(timezone.utc).isoformat()}),
            encoding="utf-8",
        )

    def log(self, event_type: str, payload: dict, run_id: str | None = None) -> dict:
        entry_id = str(uuid4())
        created_at = datetime.now(timezone.utc).isoformat()
        prev_hash = self._current_head()
        body = {
            "id": entry_id,
            "run_id": run_id,
            "event_type": event_type,
            "payload": payload,
            "created_at": created_at,
            "prev_hash": prev_hash,
        }
        digest = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        body["hash"] = digest

        day_file = self.log_dir / f"audit-{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.jsonl"
        with self._lock:
            with day_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(body, ensure_ascii=False, default=str) + "\n")
            self._set_head(digest)
        return body

    def list_logs(self, limit: int = 100, run_id: str | None = None) -> list[dict]:
        files = sorted(self.log_dir.glob("audit-*.jsonl"), reverse=True)
        results: list[dict] = []
        for path in files:
            lines = path.read_text(encoding="utf-8").splitlines()
            for line in reversed(lines):
                if not line.strip():
                    continue
                entry = json.loads(line)
                if run_id and entry.get("run_id") != run_id:
                    continue
                results.append(entry)
                if len(results) >= limit:
                    return results
        return results


audit_logger = AuditLogger()
