import json
from threading import Lock
from uuid import uuid4

from app.agent.audit import audit_logger
from app.agent.llm import llm_client
from app.agent.memory import long_term_memory, short_term_memory
from app.agent.models import (
    AgentRun,
    AgentStep,
    ImplementationPlan,
    RunStatus,
    StepPhase,
    SubTask,
    ToolCall,
    utcnow,
)
from app.agent.permissions import permission_gate
from app.agent.reflection import reflection_engine
from app.agent.tools import tool_registry
from app.config import settings


class AgentOrchestrator:
    """ReAct loop: Reasoning → Action → Observation → Reflection."""

    def __init__(self) -> None:
        self._runs: dict[str, AgentRun] = {}
        self._lock = Lock()

    def get_run(self, run_id: str) -> AgentRun | None:
        with self._lock:
            return self._runs.get(run_id)

    def list_runs(self, limit: int = 50) -> list[AgentRun]:
        with self._lock:
            runs = sorted(self._runs.values(), key=lambda r: r.created_at, reverse=True)
            return runs[:limit]

    def clear_all_runs(self) -> int:
        with self._lock:
            count = len(self._runs)
            self._runs.clear()
            return count

    def _save(self, run: AgentRun) -> None:
        run.updated_at = utcnow()
        with self._lock:
            self._runs[run.id] = run

    def start_run(self, goal: str, session_id: str | None = None, auto_approve_low_risk: bool = False) -> AgentRun:
        settings.ensure_dirs()
        sid = session_id or str(uuid4())
        run = AgentRun(session_id=sid, goal=goal)
        short_term_memory.add_goal(sid, goal)
        audit_logger.log("run_started", {"goal": goal, "session_id": sid}, run_id=run.id)
        self._save(run)

        try:
            run.status = RunStatus.PLANNING
            run.plan = self._create_plan(run)
            short_term_memory.set_plan(sid, run.plan)
            audit_logger.log("plan_created", run.plan.model_dump(mode="json"), run_id=run.id)

            run.status = RunStatus.RUNNING
            self._react_loop(run, auto_approve_low_risk=auto_approve_low_risk)

            if run.status == RunStatus.AWAITING_APPROVAL:
                return run

            run.status = RunStatus.COMPLETED
            run.final_output = self._build_final_output(run)
            long_term_memory.store(
                content=f"Goal: {goal}\nOutcome: {run.final_output}",
                session_id=sid,
                metadata={"run_id": run.id, "status": run.status.value},
            )
            audit_logger.log("run_completed", {"final_output": run.final_output}, run_id=run.id)
        except Exception as exc:
            run.status = RunStatus.FAILED
            run.error = str(exc)
            audit_logger.log("run_failed", {"error": str(exc)}, run_id=run.id)

        self._save(run)
        return run

    def approve_and_resume(self, run_id: str, request_id: str, approved: bool) -> AgentRun:
        run = self.get_run(run_id)
        if not run:
            raise KeyError(f"Run not found: {run_id}")
        if run.status != RunStatus.AWAITING_APPROVAL or not run.pending_approval:
            raise ValueError("Run is not awaiting approval")

        req = permission_gate.resolve(request_id, approved)
        if not req:
            raise ValueError("Permission request not found")

        audit_logger.log(
            "permission_resolved",
            {"request_id": request_id, "approved": approved, "tool": req.tool},
            run_id=run.id,
        )

        if not approved:
            run.status = RunStatus.FAILED
            run.error = "User rejected sensitive operation"
            run.pending_approval = None
            self._save(run)
            return run

        tool_call = ToolCall(tool=req.tool, arguments=req.arguments)
        run.pending_approval = None
        run.status = RunStatus.RUNNING
        self._execute_tool_step(run, tool_call)
        self._react_loop(run, auto_approve_low_risk=False)

        if run.status != RunStatus.AWAITING_APPROVAL:
            run.status = RunStatus.COMPLETED
            run.final_output = self._build_final_output(run)
            long_term_memory.store(
                content=f"Goal: {run.goal}\nOutcome: {run.final_output}",
                session_id=run.session_id,
                metadata={"run_id": run.id},
            )
        self._save(run)
        return run

    def _create_plan(self, run: AgentRun) -> ImplementationPlan:
        memory_hits = long_term_memory.search(run.goal, limit=3, session_id=run.session_id)
        context = short_term_memory.get_context(run.session_id)
        system = (
            "You are an orchestrator planner. Break the user goal into concrete sub-tasks. "
            "Respond ONLY with JSON: "
            '{"summary": "...", "subtasks": [{"title":"", "description":"", "suggested_tool":""}]}'
        )
        user = json.dumps(
            {
                "goal": run.goal,
                "memory": [m.model_dump(mode="json") for m in memory_hits],
                "session_context": context,
                "available_tools": [t["name"] for t in tool_registry.list_specs()],
            },
            ensure_ascii=False,
        )
        raw = llm_client.chat(system, user)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {"summary": raw[:300], "subtasks": []}

        subtasks = [
            SubTask(
                title=st.get("title", f"Step {i+1}"),
                description=st.get("description", ""),
                suggested_tool=st.get("suggested_tool"),
            )
            for i, st in enumerate(data.get("subtasks", []))
        ]
        plan = ImplementationPlan(goal=run.goal, summary=data.get("summary", ""), subtasks=subtasks)
        step = AgentStep(phase=StepPhase.PLANNING, content=plan.summary)
        run.steps.append(step)
        short_term_memory.add_step(run.session_id, step)
        return plan

    def _react_loop(self, run: AgentRun, auto_approve_low_risk: bool) -> None:
        for _ in range(settings.max_react_steps):
            if run.status == RunStatus.AWAITING_APPROVAL:
                return

            action = self._decide_next_action(run)
            if action.get("done"):
                reason_step = AgentStep(
                    phase=StepPhase.REASONING,
                    content=action.get("thought", "Goal achieved; stopping loop."),
                    success=True,
                )
                run.steps.append(reason_step)
                short_term_memory.add_step(run.session_id, reason_step)
                return

            tool_name = action.get("tool")
            if not tool_name:
                continue

            tool_call = ToolCall(tool=tool_name, arguments=action.get("arguments", {}))
            needs_approval, risk, reason = permission_gate.assess(tool_call)
            if needs_approval and not (auto_approve_low_risk and risk.value == "medium"):
                req = permission_gate.create_request(run.id, run.steps[-1].id if run.steps else "", tool_call, risk, reason)
                run.pending_approval = req
                run.status = RunStatus.AWAITING_APPROVAL
                audit_logger.log("approval_required", req.model_dump(mode="json"), run_id=run.id)
                self._save(run)
                return

            self._execute_tool_step(run, tool_call)

            if reflection_engine.should_retry(run.steps[-1]) if run.steps else False:
                audit_logger.log("reflection_retry", {"message": "Retry suggested"}, run_id=run.id)
                continue

    def _decide_next_action(self, run: AgentRun) -> dict:
        system = (
            "You are a ReAct agent. Decide the next action. "
            'Respond ONLY with JSON: {"thought":"", "tool":"name_or_null", "arguments":{}, "done": false}'
        )
        user = json.dumps(
            {
                "goal": run.goal,
                "plan": run.plan.model_dump(mode="json") if run.plan else None,
                "recent_steps": [s.model_dump(mode="json") for s in run.steps[-8:]],
                "tools": tool_registry.list_specs(),
            },
            ensure_ascii=False,
        )
        reason_raw = llm_client.chat(system, user)
        try:
            action = json.loads(reason_raw)
        except json.JSONDecodeError:
            action = {"thought": reason_raw[:300], "tool": None, "done": True}

        reason_step = AgentStep(phase=StepPhase.REASONING, content=action.get("thought", ""))
        run.steps.append(reason_step)
        short_term_memory.add_step(run.session_id, reason_step)
        audit_logger.log("reasoning", action, run_id=run.id)
        return action

    def _execute_tool_step(self, run: AgentRun, tool_call: ToolCall) -> None:
        action_step = AgentStep(
            phase=StepPhase.ACTION,
            content=f"Execute {tool_call.tool}",
            tool_call=tool_call,
        )
        run.steps.append(action_step)
        short_term_memory.add_step(run.session_id, action_step)
        audit_logger.log("tool_call", tool_call.model_dump(), run_id=run.id)

        result = tool_registry.execute(tool_call.tool, tool_call.arguments)
        obs_text = result.output if result.success else (result.error or "Tool failed")
        obs_step = AgentStep(
            phase=StepPhase.OBSERVATION,
            content=obs_text[:2000],
            observation=obs_text[:4000],
            success=result.success,
        )
        run.steps.append(obs_step)
        short_term_memory.add_step(run.session_id, obs_step)
        audit_logger.log("tool_result", result.model_dump(), run_id=run.id)

        reflection_step = reflection_engine.evaluate(run.goal, tool_call.tool, result, run.steps)
        run.steps.append(reflection_step)
        short_term_memory.add_step(run.session_id, reflection_step)
        audit_logger.log("reflection", {"content": reflection_step.content, "success": reflection_step.success}, run_id=run.id)
        self._save(run)

    def _build_final_output(self, run: AgentRun) -> str:
        observations = [s.content for s in run.steps if s.phase == StepPhase.OBSERVATION and s.success]
        reflections = [s.content for s in run.steps if s.phase == StepPhase.REFLECTION]
        parts = [
            f"Goal: {run.goal}",
            f"Plan: {run.plan.summary if run.plan else 'N/A'}",
            f"Steps executed: {len(run.steps)}",
        ]
        if observations:
            parts.append("Last observation: " + observations[-1][:500])
        if reflections:
            parts.append("Reflection: " + reflections[-1][:300])
        return "\n".join(parts)


orchestrator = AgentOrchestrator()
