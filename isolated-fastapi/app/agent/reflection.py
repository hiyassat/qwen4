import json

from app.agent.llm import llm_client
from app.agent.models import AgentStep, StepPhase
from app.agent.tools.base import ToolResult


class ReflectionEngine:
    """Post-action quality check and self-correction signals."""

    def evaluate(self, goal: str, tool_name: str | None, result: ToolResult | None, prior_steps: list[AgentStep]) -> AgentStep:
        context = {
            "goal": goal,
            "tool": tool_name,
            "result": result.model_dump() if result else None,
            "prior_steps": [s.model_dump(mode="json") for s in prior_steps[-5:]],
        }
        system = (
            "You are a reflection module. Assess whether the last agent action succeeded "
            "and meets the goal. Respond ONLY with JSON: "
            '{"passed": bool, "issues": [], "retry": bool, "summary": "..."}'
        )
        raw = llm_client.chat(system, json.dumps(context, ensure_ascii=False))
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {
                "passed": result.success if result else False,
                "issues": [],
                "retry": not (result.success if result else False),
                "summary": raw[:500],
            }

        return AgentStep(
            phase=StepPhase.REFLECTION,
            content=parsed.get("summary", "Reflection complete"),
            success=bool(parsed.get("passed", False)),
            observation=json.dumps(parsed, ensure_ascii=False),
        )

    def should_retry(self, reflection_step: AgentStep) -> bool:
        if not reflection_step.observation:
            return False
        try:
            data = json.loads(reflection_step.observation)
            return bool(data.get("retry"))
        except json.JSONDecodeError:
            return reflection_step.success is False


reflection_engine = ReflectionEngine()
