from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class RunStatus(str, Enum):
    PENDING = "pending"
    PLANNING = "planning"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    REFLECTING = "reflecting"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StepPhase(str, Enum):
    REASONING = "reasoning"
    ACTION = "action"
    OBSERVATION = "observation"
    REFLECTION = "reflection"
    PLANNING = "planning"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ToolCall(BaseModel):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class AgentStep(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    phase: StepPhase
    content: str
    tool_call: ToolCall | None = None
    observation: str | None = None
    success: bool | None = None
    created_at: datetime = Field(default_factory=utcnow)


class SubTask(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    title: str
    description: str
    suggested_tool: str | None = None
    status: str = "pending"


class ImplementationPlan(BaseModel):
    goal: str
    summary: str
    subtasks: list[SubTask] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)


class PermissionRequest(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    run_id: str
    step_id: str
    tool: str
    arguments: dict[str, Any]
    risk_level: RiskLevel
    reason: str
    status: str = "pending"
    created_at: datetime = Field(default_factory=utcnow)
    resolved_at: datetime | None = None


class AgentRun(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    session_id: str
    goal: str
    status: RunStatus = RunStatus.PENDING
    plan: ImplementationPlan | None = None
    steps: list[AgentStep] = Field(default_factory=list)
    final_output: str | None = None
    error: str | None = None
    pending_approval: PermissionRequest | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class AgentRunRequest(BaseModel):
    goal: str = Field(..., min_length=3, max_length=4000)
    session_id: str | None = None
    auto_approve_low_risk: bool = False


class ApprovalRequest(BaseModel):
    approved: bool
    comment: str | None = None


class MemorySearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    limit: int = Field(default=5, ge=1, le=20)


class MemoryEntry(BaseModel):
    id: str
    session_id: str | None
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None
    created_at: datetime


class AuditLogEntry(BaseModel):
    id: str
    run_id: str | None
    event_type: str
    payload: dict[str, Any]
    created_at: datetime
