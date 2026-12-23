from fastapi import APIRouter, HTTPException

from app.agent.models import AgentRun, AgentRunRequest, ApprovalRequest
from app.agent.orchestrator import orchestrator
from app.agent.tools import tool_registry

router = APIRouter(prefix="/agent", tags=["agent"])


@router.get("/tools")
def list_tools() -> list[dict]:
    return tool_registry.list_specs()


@router.post("/run", response_model=AgentRun)
def run_agent(payload: AgentRunRequest) -> AgentRun:
    return orchestrator.start_run(
        goal=payload.goal,
        session_id=payload.session_id,
        auto_approve_low_risk=payload.auto_approve_low_risk,
    )


@router.delete("/runs")
def clear_agent_runs() -> dict:
    removed = orchestrator.clear_all_runs()
    return {"cleared": removed, "message": "All agent runs removed."}


@router.get("/runs", response_model=list[AgentRun])
def list_runs(limit: int = 50) -> list[AgentRun]:
    return orchestrator.list_runs(limit=limit)


@router.get("/runs/{run_id}", response_model=AgentRun)
def get_run(run_id: str) -> AgentRun:
    run = orchestrator.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@router.post("/runs/{run_id}/approve", response_model=AgentRun)
def approve_run(run_id: str, payload: ApprovalRequest) -> AgentRun:
    run = orchestrator.get_run(run_id)
    if not run or not run.pending_approval:
        raise HTTPException(status_code=400, detail="No pending approval for this run")
    try:
        return orchestrator.approve_and_resume(
            run_id=run_id,
            request_id=run.pending_approval.id,
            approved=payload.approved,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
