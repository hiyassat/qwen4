from threading import Lock

from app.agent.models import PermissionRequest, RiskLevel, ToolCall
from app.config import settings


SENSITIVE_TOOLS = {
    "write_file": RiskLevel.HIGH,
    "delete_file": RiskLevel.HIGH,
    "ftp_put": RiskLevel.HIGH,
    "ftp_delete": RiskLevel.HIGH,
    "sql_execute": RiskLevel.HIGH,
    "http_post": RiskLevel.MEDIUM,
    "run_python": RiskLevel.HIGH,
}


class PermissionGate:
    """Human-in-the-loop approval for sensitive operations."""

    def __init__(self) -> None:
        self._pending: dict[str, PermissionRequest] = {}
        self._lock = Lock()

    def assess(self, tool_call: ToolCall) -> tuple[bool, RiskLevel, str]:
        risk = SENSITIVE_TOOLS.get(tool_call.tool, RiskLevel.LOW)
        if tool_call.tool in ("write_file", "ftp_put", "ftp_delete", "delete_file") and not settings.require_approval_for_writes:
            return False, risk, "Write approval disabled in settings"
        if tool_call.tool == "sql_execute" and not settings.require_approval_for_sql_write:
            return False, risk, "SQL write approval disabled in settings"
        if risk == RiskLevel.LOW:
            return False, risk, "Low-risk operation"
        return True, risk, f"Tool '{tool_call.tool}' requires explicit user approval"

    def create_request(
        self,
        run_id: str,
        step_id: str,
        tool_call: ToolCall,
        risk_level: RiskLevel,
        reason: str,
    ) -> PermissionRequest:
        req = PermissionRequest(
            run_id=run_id,
            step_id=step_id,
            tool=tool_call.tool,
            arguments=tool_call.arguments,
            risk_level=risk_level,
            reason=reason,
        )
        with self._lock:
            self._pending[req.id] = req
        return req

    def get(self, request_id: str) -> PermissionRequest | None:
        with self._lock:
            return self._pending.get(request_id)

    def resolve(self, request_id: str, approved: bool) -> PermissionRequest | None:
        from app.agent.models import utcnow

        with self._lock:
            req = self._pending.get(request_id)
            if not req:
                return None
            req.status = "approved" if approved else "rejected"
            req.resolved_at = utcnow()
            return req


permission_gate = PermissionGate()
