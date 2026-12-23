"""OpenAI, Gemini & Claude Compatible API (/v1/chat/completions & /v1/models).
Supports standard multi-turn message history, custom user-defined system prompts,
session memory persistence, and standard client library interoperability.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query

from app.config import settings
from app.models import (
    ChatMessage,
    OpenAIChatChoice,
    OpenAIChatRequest,
    OpenAIChatResponse,
    OpenAIModelCard,
    OpenAIModelsResponse,
    OpenAIUsage,
    SessionDetail,
    SessionSummary,
    SystemPromptUpdate,
)
from app.services import modes_service, session_store
from app.services.llm_provider import resolve_credentials

router = APIRouter(prefix="/v1", tags=["OpenAI / Gemini / Claude Compatible API"])

SUPPORTED_MODELS: list[dict[str, str]] = [
    # Gemini
    {"id": "gemini-2.5-flash", "provider": "gemini", "owned_by": "google"},
    {"id": "gemini-1.5-pro", "provider": "gemini", "owned_by": "google"},
    {"id": "gemini-1.5-flash", "provider": "gemini", "owned_by": "google"},
    # Claude
    {"id": "claude-3-5-sonnet-20241022", "provider": "claude", "owned_by": "anthropic"},
    {"id": "claude-3-5-sonnet", "provider": "claude", "owned_by": "anthropic"},
    {"id": "claude-3-5-haiku-20241022", "provider": "claude", "owned_by": "anthropic"},
    # OpenAI
    {"id": "gpt-4o", "provider": "openai", "owned_by": "openai"},
    {"id": "gpt-4o-mini", "provider": "openai", "owned_by": "openai"},
    {"id": "gpt-4-turbo", "provider": "openai", "owned_by": "openai"},
    # Local / Self-hosted Qwen4
    {"id": "Qwen4-35B-A3B", "provider": "qwen", "owned_by": "qwen-local"},
    {"id": "Qwen/Qwen4-35B-A3B", "provider": "qwen", "owned_by": "qwen-local"},
    {"id": "qwen4", "provider": "qwen", "owned_by": "qwen-local"},
    {"id": "qwen", "provider": "qwen", "owned_by": "qwen-local"},
]


def _infer_provider_from_model(model_name: str) -> str | None:
    m = model_name.strip().lower()
    if "gemini" in m:
        return "gemini"
    if "claude" in m or "anthropic" in m:
        return "claude"
    if "gpt" in m or "o1" in m or "o3" in m or "o4" in m or "dall-e" in m:
        return "openai"
    if "qwen" in m or "local" in m:
        return "qwen"
    return None


async def _run_sync(fn, *args, **kwargs):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, lambda: fn(*args, **kwargs))


def _verify_v1_auth(
    authorization: str | None = Header(default=None, alias="Authorization"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str | None:
    """Require Authorization: Bearer <KEY> on /v1/* endpoints (except GET /v1/models)."""
    bearer_token: str | None = None
    if authorization and authorization.lower().startswith("bearer "):
        bearer_token = authorization[7:].strip()
    token = bearer_token or (x_api_key.strip() if x_api_key else None)

    expected = settings.get_effective_v1_key()
    if expected:
        if not token or token != expected:
            raise HTTPException(
                status_code=401,
                detail="Unauthorized: valid Authorization: Bearer <KEY> is required",
                headers={"WWW-Authenticate": "Bearer"},
            )
    elif not token:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: Authorization: Bearer <KEY> header is required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return token


# ==============================================================================
# /v1/models (Standard Model Discovery — kept open)
# ==============================================================================

@router.get("/models", response_model=OpenAIModelsResponse)
def list_models() -> OpenAIModelsResponse:
    """Return catalog of available models across Google Gemini, Anthropic Claude, OpenAI, and Local Qwen."""
    cards = [
        OpenAIModelCard(id=m["id"], owned_by=m["owned_by"])
        for m in SUPPORTED_MODELS
    ]
    return OpenAIModelsResponse(data=cards)


# ==============================================================================
# /v1/chat/completions (OpenAI Compatible Chat Completions)
# ==============================================================================

@router.post("/chat/completions", response_model=OpenAIChatResponse)
async def chat_completions(
    req: OpenAIChatRequest,
    _auth: str | None = Depends(_verify_v1_auth),
    authorization: str | None = Header(default=None, alias="Authorization"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_provider: str | None = Header(default=None, alias="X-Provider"),
    x_gemini_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
    x_claude_key: str | None = Header(default=None, alias="X-Claude-API-Key"),
    x_openai_key: str | None = Header(default=None, alias="X-OpenAI-API-Key"),
    x_session_id: str | None = Header(default=None, alias="X-Session-ID"),
) -> OpenAIChatResponse:
    """
    Standard OpenAI-compatible Chat Completions API.
    Works seamlessly with Gemini, Claude, OpenAI, and local Qwen models.
    Supports user-supplied system prompt, full conversation history, and session memory.
    """
    # Extract Bearer token if passed
    bearer_token = None
    if authorization and authorization.lower().startswith("bearer "):
        bearer_token = authorization[7:].strip()

    api_key_candidate = bearer_token or x_api_key

    # Infer provider from model name or key
    inferred_provider = _infer_provider_from_model(req.model)
    target_provider = x_provider or inferred_provider

    prov_args = {
        "provider": target_provider,
        "api_key": api_key_candidate,
        "model": req.model,
        "header_provider": x_provider,
        "header_key": api_key_candidate,
        "header_gemini_key": x_gemini_key,
        "header_claude_key": x_claude_key,
        "header_openai_key": x_openai_key,
    }

    # Session identifier (body session_id or header X-Session-ID)
    session_id = req.session_id or x_session_id

    # Preserve full OpenAI message structure including tool_calls, tool_call_id, and content=None
    conv_messages = [m.model_dump(exclude_none=False) for m in req.messages]

    try:
        answer, session, meta = await _run_sync(
            modes_service.run_text_chat,
            message=None,
            session_id=session_id,
            messages=conv_messages,
            system_prompt=req.system_prompt,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            min_p=req.min_p,
            presence_penalty=req.presence_penalty,
            max_tokens=req.max_tokens,
            reasoning_effort=req.reasoning_effort,
            preserve_thinking=req.preserve_thinking,
            tools=req.tools,
            tool_choice=req.tool_choice,
            **prov_args,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    tool_calls = meta.get("tool_calls") or None
    finish_reason = meta.get("finish_reason") or ("tool_calls" if tool_calls else "stop")
    assistant_content = None if tool_calls else answer

    raw_usage = meta.get("usage")
    if isinstance(raw_usage, dict) and (raw_usage.get("prompt_tokens") or raw_usage.get("completion_tokens")):
        prompt_tokens = int(raw_usage.get("prompt_tokens") or 0)
        completion_tokens = int(raw_usage.get("completion_tokens") or 0)
    else:
        prompt_chars = sum(len(str(m.get("content") or "")) for m in conv_messages)
        ans_chars = len(answer or "")
        prompt_tokens = max(1, prompt_chars // 4)
        completion_tokens = max(1, ans_chars // 4)

    return OpenAIChatResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        created=int(time.time()),
        model=meta.get("model", req.model),
        choices=[
            OpenAIChatChoice(
                index=0,
                message=ChatMessage(
                    role="assistant",
                    content=assistant_content,
                    tool_calls=tool_calls,
                ),
                finish_reason=finish_reason,
            )
        ],
        usage=OpenAIUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


# ==============================================================================
# Multi-Turn Session Memory Management Endpoints
# ==============================================================================

@router.get("/chat/sessions", response_model=list[SessionSummary], tags=["Sessions"])
def list_active_sessions(_auth: str | None = Depends(_verify_v1_auth)) -> list[SessionSummary]:
    """List all active conversation sessions and their metadata."""
    sessions = session_store.list_sessions()
    return [SessionSummary(**s) for s in sessions]


@router.get("/chat/sessions/{session_id}", response_model=SessionDetail, tags=["Sessions"])
def get_session_history(session_id: str, _auth: str | None = Depends(_verify_v1_auth)) -> SessionDetail:
    """Retrieve full conversation history, system prompt, and turns for a given session_id."""
    sess = session_store.get_full_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")
    return SessionDetail(**sess)


@router.delete("/chat/sessions/{session_id}", tags=["Sessions"])
def delete_or_clear_session(
    session_id: str,
    clear_only: bool = Query(default=False, description="If true, clear history but retain session; if false, delete"),
    _auth: str | None = Depends(_verify_v1_auth),
) -> dict[str, Any]:
    """Clear message history or completely delete a conversation session."""
    if clear_only:
        session_store.clear_history(session_id)
        return {"status": "ok", "message": f"Cleared history for session {session_id!r}", "session_id": session_id}
    ok = session_store.delete_session(session_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found or could not be deleted")
    return {"status": "ok", "message": f"Deleted session {session_id!r}", "session_id": session_id}


@router.put("/chat/sessions/{session_id}/system-prompt", response_model=SessionDetail, tags=["Sessions"])
def update_session_system_prompt(
    session_id: str,
    payload: SystemPromptUpdate,
    _auth: str | None = Depends(_verify_v1_auth),
) -> SessionDetail:
    """Update custom system prompt persona for an ongoing session."""
    updated = session_store.set_system_prompt(session_id, payload.system_prompt)
    return SessionDetail(**updated)
