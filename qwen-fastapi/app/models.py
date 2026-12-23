from __future__ import annotations

import time
from typing import Any
from pydantic import BaseModel, Field


class ModeInfo(BaseModel):
    mode: str
    label: str
    endpoint: str
    method: str = "POST"
    content_type: str = "multipart/form-data"
    fields: dict[str, str] = Field(default_factory=dict)


class ModeResponse(BaseModel):
    mode: str
    label: str
    answer: str
    session_id: str
    meta: dict[str, Any] = Field(default_factory=dict)


class GovCheckResponse(ModeResponse):
    report: str
    result: dict[str, Any] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    role: str = Field(..., description="Message role: 'system', 'user', 'assistant', or 'tool'")
    content: str | list[Any] | None = Field(
        default=None,
        description="Text or multimodal content of the message (null allowed when assistant emits tool_calls)",
    )
    tool_calls: list[dict[str, Any]] | None = Field(
        default=None,
        description="Optional OpenAI-format tool_calls for assistant messages",
    )
    tool_call_id: str | None = Field(
        default=None,
        description="Optional tool_call_id for role='tool' messages",
    )
    name: str | None = Field(
        default=None,
        description="Optional tool/function name",
    )


class ChatRequest(BaseModel):
    message: str | None = Field(
        default=None,
        description="User prompt or message (optional if 'messages' list is provided)",
    )
    messages: list[ChatMessage] | None = Field(
        default=None,
        description="Optional full conversation history. If provided, overrides or seeds session history.",
    )
    system_prompt: str | None = Field(
        default=None,
        description="Custom system prompt defined by the user (sets model persona / instructions)",
    )
    session_id: str | None = Field(
        default=None,
        description="Optional session ID. If provided, server automatically retains and accumulates multi-turn history.",
    )
    clear_history: bool = Field(
        default=False,
        description="If true, clear previous history for this session before chatting.",
    )
    provider: str | None = Field(
        default=None,
        description="LLM provider: gemini | claude | openai | qwen (or auto-detected from api_key)",
    )
    api_key: str | None = Field(
        default=None,
        description="Optional API key override",
    )
    model: str | None = Field(
        default=None,
        description="Optional model override (e.g. Qwen4-35B-A3B, gemini-2.5-flash, claude-3-5-sonnet, gpt-4o)",
    )
    temperature: float | None = Field(
        default=None,
        description="Sampling temperature (0.0 to 2.0). Qwen4 defaults: 1.0 thinking / 0.7 non-thinking.",
    )
    top_p: float | None = Field(
        default=None,
        description="Nucleus sampling top_p (Qwen4 defaults: 0.95 thinking / 0.80 non-thinking)",
    )
    top_k: int | None = Field(
        default=None,
        description="Top-k sampling (Qwen4 default: 20)",
    )
    min_p: float | None = Field(
        default=None,
        description="Min-p sampling threshold (Qwen4 default: 0.0)",
    )
    presence_penalty: float | None = Field(
        default=None,
        description="Presence penalty 0..2 (Qwen4 defaults: 0.0 thinking / 1.5 non-thinking)",
    )
    max_tokens: int | None = Field(
        default=None,
        description="Max response tokens to generate",
    )
    reasoning_effort: str | None = Field(
        default=None,
        description="Qwen4 reasoning effort: 'xhigh' | 'high' (default) | 'low' | 'off'",
    )
    preserve_thinking: bool | None = Field(
        default=None,
        description="Preserve reasoning content across multi-turn Qwen4 context (default: true)",
    )


class ChatResponse(BaseModel):
    mode: str = "1"
    label: str = "Text chat"
    answer: str
    session_id: str
    provider: str
    model: str
    history: list[ChatMessage] = Field(
        default_factory=list,
        description="Complete conversation history for this session including system, user, and assistant turns",
    )
    meta: dict[str, Any] = Field(default_factory=dict)


# ==============================================================================
# OpenAI-Compatible Schemas (/v1/chat/completions & /v1/models)
# ==============================================================================

class OpenAIChatRequest(BaseModel):
    model: str = Field(default="Qwen4-35B-A3B", description="Model identifier or provider name")
    messages: list[ChatMessage] = Field(..., description="List of messages in conversation")
    system_prompt: str | None = Field(default=None, description="Optional custom system prompt")
    session_id: str | None = Field(default=None, description="Optional session id for conversation memory")
    temperature: float | None = Field(default=None, description="Temperature (Qwen4 defaults: 1.0 thinking / 0.7 non-thinking)")
    top_p: float | None = Field(default=None, description="Nucleus sampling top_p")
    top_k: int | None = Field(default=None, description="Top-k sampling (Qwen4 default: 20)")
    min_p: float | None = Field(default=None, description="Min-p sampling threshold (Qwen4 default: 0.0)")
    presence_penalty: float | None = Field(default=None, description="Presence penalty (0.0 thinking / 1.5 non-thinking)")
    max_tokens: int | None = Field(default=None, description="Max tokens")
    reasoning_effort: str | None = Field(default=None, description="Qwen4 reasoning effort: xhigh | high | low | off")
    preserve_thinking: bool | None = Field(default=None, description="Preserve reasoning across turns (Qwen4 default: true)")
    tools: list[dict[str, Any]] | None = Field(default=None, description="OpenAI-format tool definitions")
    tool_choice: str | dict[str, Any] | None = Field(
        default=None,
        description="Tool choice ('auto', 'none', 'required', or {'type': 'function', 'function': {'name': '...'}})",
    )
    stream: bool = Field(default=False, description="Streaming output (default: false)")
    user: str | None = Field(default=None, description="User identifier")


class OpenAIChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class OpenAIUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class OpenAIChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[OpenAIChatChoice]
    usage: OpenAIUsage = Field(default_factory=OpenAIUsage)


class OpenAIModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "multimodal-api"


class OpenAIModelsResponse(BaseModel):
    object: str = "list"
    data: list[OpenAIModelCard]


# ==============================================================================
# Session Management Schemas
# ==============================================================================

class SessionSummary(BaseModel):
    session_id: str
    system_prompt: str | None = None
    message_count: int = 0
    created_at: float | None = None
    updated_at: float | None = None


class SessionDetail(BaseModel):
    session_id: str
    system_prompt: str | None = None
    messages: list[dict[str, Any]] = Field(default_factory=list)
    created_at: float | None = None
    updated_at: float | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class SystemPromptUpdate(BaseModel):
    system_prompt: str = Field(..., description="New system prompt instructions for this session")


# ==============================================================================
# Providers & Catalog Schemas
# ==============================================================================

class ProviderTestRequest(BaseModel):
    provider: str = Field(..., description="gemini | claude | openai")
    api_key: str = Field(..., description="API key to validate")
    model: str | None = Field(default=None, description="Optional model name")


class ProviderTestResponse(BaseModel):
    status: str
    provider: str
    model: str
    reply: str
    elapsed_seconds: float | None = None


class ProviderStatus(BaseModel):
    name: str
    configured: bool
    default_model: str
    description: str
