from datetime import datetime

from fastapi import APIRouter

from app.agent.audit import audit_logger
from app.agent.models import AuditLogEntry

router = APIRouter(prefix="/audit", tags=["audit"])


def _parse_ts(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


@router.get("/logs", response_model=list[AuditLogEntry])
def list_audit_logs(limit: int = 100, run_id: str | None = None) -> list[AuditLogEntry]:
    raw = audit_logger.list_logs(limit=limit, run_id=run_id)
    return [
        AuditLogEntry(
            id=e["id"],
            run_id=e.get("run_id"),
            event_type=e["event_type"],
            payload=e.get("payload", {}),
            created_at=_parse_ts(e["created_at"]),
        )
        for e in raw
    ]
