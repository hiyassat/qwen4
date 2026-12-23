import json
import re
from uuid import uuid4

import httpx

from app.config import settings


def _qwen_messages(system: str, user: str) -> list:
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [{"type": "text", "text": user}]},
    ]


class LLMClient:
    """
    Unified LLM client.

    Default: local Qwen3.5-9B via parent project (generation.chat).
    Optional: external OpenAI-compatible API when LLM_PROVIDER=openai.
    Fallback: rule-based planner when Qwen unavailable.
    """

    def __init__(self) -> None:
        self._provider_cache: str | None = None

    @property
    def provider(self) -> str:
        return self._resolve_provider()

    @property
    def enabled(self) -> bool:
        return self.provider in ("qwen", "openai")

    def _resolve_provider(self) -> str:
        if self._provider_cache:
            return self._provider_cache

        configured = (settings.llm_provider or "qwen").strip().lower()
        if configured == "openai" and settings.llm_api_key.strip():
            self._provider_cache = "openai"
            return self._provider_cache
        if configured == "rule_based":
            self._provider_cache = "rule_based"
            return self._provider_cache

        from app.evaluator.qwen_bridge import check_qwen_available

        qwen_ok, _ = check_qwen_available()
        if qwen_ok:
            self._provider_cache = "qwen"
        elif settings.llm_api_key.strip():
            self._provider_cache = "openai"
        else:
            self._provider_cache = "rule_based"
        return self._provider_cache

    def reset_provider_cache(self) -> None:
        self._provider_cache = None

    def chat(
        self,
        system: str,
        user: str,
        *,
        session_id: str | None = None,
        max_new_tokens: int | None = None,
    ) -> str:
        provider = self._resolve_provider()
        if provider == "qwen":
            from app.evaluator.qwen_bridge import run_qwen_chat

            sid = session_id or f"llm_{uuid4().hex[:12]}"
            tokens = max_new_tokens or settings.qwen_agent_max_new_tokens
            return run_qwen_chat(_qwen_messages(system, user), sid, tokens)
        if provider == "openai":
            return self._openai_chat(system, user)
        return self._rule_based_response(system, user)

    def chat_messages(
        self,
        messages: list,
        *,
        session_id: str | None = None,
        max_new_tokens: int | None = None,
    ) -> str:
        provider = self._resolve_provider()
        if provider == "qwen":
            from app.evaluator.qwen_bridge import run_qwen_chat

            sid = session_id or f"llm_{uuid4().hex[:12]}"
            tokens = max_new_tokens or settings.qwen_agent_max_new_tokens
            return run_qwen_chat(messages, sid, tokens)
        if provider == "openai":
            system = ""
            user = ""
            for m in messages:
                text = ""
                content = m.get("content")
                if isinstance(content, list):
                    text = content[0].get("text", "") if content else ""
                else:
                    text = str(content)
                if m.get("role") == "system":
                    system = text
                elif m.get("role") == "user":
                    user = text
            return self._openai_chat(system, user)
        system = ""
        user = ""
        for m in messages:
            if m.get("role") == "system":
                c = m.get("content")
                system = c[0].get("text", "") if isinstance(c, list) else str(c)
            if m.get("role") == "user":
                c = m.get("content")
                user = c[0].get("text", "") if isinstance(c, list) else str(c)
        return self._rule_based_response(system, user)

    def _openai_chat(self, system: str, user: str) -> str:
        headers = {
            "Authorization": f"Bearer {settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": settings.llm_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
        }
        url = f"{settings.llm_base_url.rstrip('/')}/chat/completions"
        with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

    def _rule_based_response(self, system: str, user: str) -> str:
        if "implementation plan" in system.lower() or "sub-tasks" in system.lower():
            return self._plan_from_goal(user)
        if "next action" in system.lower() or "react" in system.lower():
            return self._next_action(user)
        if "reflect" in system.lower() or "quality" in system.lower():
            return self._reflect(user)
        return json.dumps({"thought": "Proceed with available tools", "done": False})

    def _plan_from_goal(self, user: str) -> str:
        goal = user
        try:
            data = json.loads(user)
            goal = data.get("goal", user)
        except json.JSONDecodeError:
            goal_match = re.search(r"Goal:\s*(.+)", user, re.I | re.S)
            if goal_match:
                goal = goal_match.group(1).strip()
        subtasks = []
        if "file" in goal.lower() or "ملف" in goal:
            subtasks.append({"title": "Inspect sandbox files", "description": "List and read relevant files", "suggested_tool": "list_directory"})
            subtasks.append({"title": "Apply file changes", "description": "Write updated content if needed", "suggested_tool": "write_file"})
        if "search" in goal.lower() or "بحث" in goal:
            subtasks.append({"title": "Web research", "description": "Gather external information", "suggested_tool": "web_search"})
        if "sql" in goal.lower() or "database" in goal.lower() or "قاعدة" in goal:
            subtasks.append({"title": "Query sandbox DB", "description": "Run SELECT to inspect data", "suggested_tool": "sql_query"})
        if not subtasks:
            subtasks = [
                {"title": "Gather context", "description": "Search memory and list workspace", "suggested_tool": "list_directory"},
                {"title": "Execute main action", "description": goal[:200], "suggested_tool": "read_file"},
                {"title": "Validate output", "description": "Review results and summarize", "suggested_tool": None},
            ]
        return json.dumps(
            {
                "summary": f"Plan to accomplish: {goal[:300]}",
                "subtasks": subtasks[: settings.max_plan_subtasks],
            },
            ensure_ascii=False,
        )

    def _next_action(self, user: str) -> str:
        goal = ""
        steps_text = user
        try:
            data = json.loads(user)
            goal = (data.get("goal") or "").lower()
            steps_text = json.dumps(data.get("recent_steps", []))
        except json.JSONDecodeError:
            goal = user.lower()

        listed = "list_directory" in steps_text and '"success": true' in steps_text.lower()
        wrote = "write_file" in steps_text and '"success": true' in steps_text.lower()

        if not listed:
            return json.dumps(
                {"thought": "Need workspace context", "tool": "list_directory", "arguments": {"path": "."}, "done": False}
            )
        if not wrote and ("write" in goal or "create" in goal or "summary" in goal or "summarize" in goal):
            return json.dumps(
                {
                    "thought": "Create output artifact in sandbox",
                    "tool": "write_file",
                    "arguments": {
                        "path": "output/summary.txt",
                        "content": "Sandbox workspace summary generated by agent.",
                    },
                    "done": False,
                }
            )
        return json.dumps({"thought": "Task appears complete", "tool": None, "arguments": {}, "done": True})

    def _reflect(self, user: str) -> str:
        failed = False
        try:
            data = json.loads(user)
            result = data.get("result") or {}
            failed = result.get("success") is False
        except json.JSONDecodeError:
            failed = '"success": false' in user.lower()

        return json.dumps(
            {
                "passed": not failed,
                "issues": [] if not failed else ["Tool execution reported an error"],
                "retry": failed,
                "summary": "Step validated successfully." if not failed else "Step failed; replan recommended.",
            }
        )


llm_client = LLMClient()
