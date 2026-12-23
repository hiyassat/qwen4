from threading import Lock

from app.agent.models import AgentStep, ImplementationPlan


class ShortTermMemory:
    """Session-scoped context: conversation state, plan, and completed steps."""

    def __init__(self) -> None:
        self._sessions: dict[str, dict] = {}
        self._lock = Lock()

    def _ensure(self, session_id: str) -> dict:
        if session_id not in self._sessions:
            self._sessions[session_id] = {
                "goals": [],
                "plans": [],
                "steps": [],
                "observations": [],
                "metadata": {},
            }
        return self._sessions[session_id]

    def add_goal(self, session_id: str, goal: str) -> None:
        with self._lock:
            self._ensure(session_id)["goals"].append(goal)

    def set_plan(self, session_id: str, plan: ImplementationPlan) -> None:
        with self._lock:
            self._ensure(session_id)["plans"].append(plan)

    def add_step(self, session_id: str, step: AgentStep) -> None:
        with self._lock:
            self._ensure(session_id)["steps"].append(step)
            if step.observation:
                self._ensure(session_id)["observations"].append(step.observation)

    def get_context(self, session_id: str, max_steps: int = 20) -> dict:
        with self._lock:
            data = self._ensure(session_id)
            return {
                "goals": data["goals"][-5:],
                "latest_plan": data["plans"][-1].model_dump(mode="json") if data["plans"] else None,
                "recent_steps": [s.model_dump(mode="json") for s in data["steps"][-max_steps:]],
                "recent_observations": data["observations"][-10:],
                "metadata": data["metadata"],
            }

    def set_metadata(self, session_id: str, key: str, value) -> None:
        with self._lock:
            self._ensure(session_id)["metadata"][key] = value


short_term_memory = ShortTermMemory()
