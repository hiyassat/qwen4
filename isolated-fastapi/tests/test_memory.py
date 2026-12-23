from app.agent.memory import long_term_memory, short_term_memory
from app.agent.models import AgentStep, ImplementationPlan, StepPhase, SubTask


def test_short_term_context(isolated_paths):
    sid = "sess-1"
    short_term_memory.add_goal(sid, "goal one")
    plan = ImplementationPlan(goal="g", summary="s", subtasks=[SubTask(title="t", description="d")])
    short_term_memory.set_plan(sid, plan)
    short_term_memory.add_step(sid, AgentStep(phase=StepPhase.REASONING, content="think"))
    ctx = short_term_memory.get_context(sid)
    assert ctx["goals"] == ["goal one"]
    assert ctx["latest_plan"]["summary"] == "s"
    assert len(ctx["recent_steps"]) == 1


def test_long_term_search(isolated_paths):
    long_term_memory.store("cybersecurity policy compliance", session_id="s1")
    long_term_memory.store("unrelated cooking recipe", session_id="s1")
    hits = long_term_memory.search("cybersecurity compliance", limit=2)
    assert len(hits) >= 1
    assert hits[0].score is not None
