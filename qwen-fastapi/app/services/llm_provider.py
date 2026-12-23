"""Multi-provider LLM service supporting Google Gemini, Anthropic Claude, OpenAI, and local Qwen."""

from __future__ import annotations

import base64
import io
import json
import logging
import mimetypes
import os
import time
from pathlib import Path
from typing import Any

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

SUPPORTED_PROVIDERS = ("auto", "gemini", "claude", "anthropic", "openai", "qwen", "local")

DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "claude": "claude-3-5-sonnet-20241022",
    "anthropic": "claude-3-5-sonnet-20241022",
    "openai": "gpt-4o",
    "qwen": "Qwen4-35B-A3B",
    "qwen4": "Qwen4-35B-A3B",
    "local": "Qwen4-35B-A3B",
}


def normalize_provider(name: str | None) -> str:
    if not name:
        return ""
    p = name.strip().lower()
    if p in ("anthropic", "claude"):
        return "claude"
    if p in ("local", "qwen", "qwen4", "qwen-4", "qwen4-35b-a3b", "qwen3.5", "qwen-3.5"):
        return "qwen"
    return p


def get_mime_type(file_path: str | Path, default: str = "application/octet-stream") -> str:
    path_str = str(file_path).lower()
    if path_str.endswith(".pdf"):
        return "application/pdf"
    if path_str.endswith(".png"):
        return "image/png"
    if path_str.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if path_str.endswith(".webp"):
        return "image/webp"
    if path_str.endswith(".mp3"):
        return "audio/mp3"
    if path_str.endswith(".wav"):
        return "audio/wav"
    if path_str.endswith(".ogg"):
        return "audio/ogg"
    if path_str.endswith(".mp4"):
        return "video/mp4"
    if path_str.endswith(".txt"):
        return "text/plain"
    mime, _ = mimetypes.guess_type(str(file_path))
    return mime or default


def encode_file_base64(file_path: str | Path) -> str:
    with open(file_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def resolve_credentials(
    *,
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    header_provider: str | None = None,
    header_key: str | None = None,
    header_gemini_key: str | None = None,
    header_claude_key: str | None = None,
    header_openai_key: str | None = None,
    header_model: str | None = None,
) -> tuple[str, str, str]:
    """
    Resolve effective (provider, api_key, model) from request parameters, headers, or settings.

    Returns:
        (provider_name, api_key, model_name)
    """
    # 1. Determine target provider
    raw_provider = (provider or header_provider or "").strip()
    passed_key = (api_key or header_key or "").strip()

    # Auto-detect provider if key prefix indicates it and no explicit provider was given
    if not raw_provider or raw_provider.lower() in ("auto", "default"):
        if passed_key.startswith("AIza"):
            raw_provider = "gemini"
        elif passed_key.startswith("sk-ant-"):
            raw_provider = "claude"
        elif passed_key.startswith("sk-"):
            raw_provider = "openai"
        elif header_gemini_key:
            raw_provider = "gemini"
        elif header_claude_key:
            raw_provider = "claude"
        elif header_openai_key:
            raw_provider = "openai"
        else:
            raw_provider = settings.default_provider or "qwen"

    req_provider = normalize_provider(raw_provider)

    # 2. Extract potential keys
    gemini_key = (
        passed_key if req_provider == "gemini" else None
    ) or header_gemini_key or settings.gemini_api_key

    claude_key = (
        passed_key if req_provider == "claude" else None
    ) or header_claude_key or settings.get_effective_claude_key()

    openai_key = (
        passed_key if req_provider == "openai" else None
    ) or header_openai_key or settings.openai_api_key

    # Generic key fallback if provider was explicitly specified
    if passed_key:
        if req_provider == "gemini" and not gemini_key:
            gemini_key = passed_key
        elif req_provider == "claude" and not claude_key:
            claude_key = passed_key
        elif req_provider == "openai" and not openai_key:
            openai_key = passed_key

    # 3. Resolve 'auto' provider
    effective_provider = req_provider
    if effective_provider in ("auto", ""):
        if gemini_key:
            effective_provider = "gemini"
        elif claude_key:
            effective_provider = "claude"
        elif openai_key:
            effective_provider = "openai"
        else:
            # Check if local Qwen is available
            from app.bridge import check_qwen_available
            qwen_ok, _ = check_qwen_available()
            if qwen_ok:
                effective_provider = "qwen"
            else:
                raise ValueError(
                    "No LLM provider or API key configured. Provide an API key via:\n"
                    "- Form field: 'api_key' with 'provider=gemini' (or claude/openai)\n"
                    "- Request Header: 'X-Gemini-API-Key', 'X-Claude-API-Key', or 'X-OpenAI-API-Key'\n"
                    "- Environment variables: GEMINI_API_KEY, ANTHROPIC_API_KEY, or OPENAI_API_KEY"
                )

    # 4. Resolve key & model for the chosen provider
    effective_key = ""
    req_model = (model or header_model or "").strip()

    if effective_provider == "gemini":
        effective_key = (gemini_key or "").strip()
        if not effective_key:
            raise ValueError(
                "Gemini API key is required. Supply via 'api_key' form field, 'X-Gemini-API-Key' header, or GEMINI_API_KEY env."
            )
        effective_model = req_model or settings.gemini_model or DEFAULT_MODELS["gemini"]

    elif effective_provider == "claude":
        effective_key = (claude_key or "").strip()
        if not effective_key:
            raise ValueError(
                "Claude / Anthropic API key is required. Supply via 'api_key' form field, 'X-Claude-API-Key' header, or ANTHROPIC_API_KEY env."
            )
        effective_model = req_model or settings.claude_model or DEFAULT_MODELS["claude"]

    elif effective_provider == "openai":
        effective_key = (openai_key or "").strip()
        if not effective_key:
            raise ValueError(
                "OpenAI API key is required. Supply via 'api_key' form field, 'X-OpenAI-API-Key' header, or OPENAI_API_KEY env."
            )
        effective_model = req_model or settings.openai_model or DEFAULT_MODELS["openai"]

    elif effective_provider == "qwen":
        effective_model = req_model or DEFAULT_MODELS["qwen"]

    else:
        raise ValueError(f"Unknown provider '{effective_provider}'. Supported: gemini, claude, openai, qwen")

    return effective_provider, effective_key, effective_model


# ==============================================================================
# Provider HTTP Callers
# ==============================================================================

def _call_gemini_api(
    parts: list[dict[str, Any]] | None = None,
    *,
    api_key: str,
    model: str,
    system_prompt: str | None = None,
    temperature: float = 0.2,
    contents: list[dict[str, Any]] | None = None,
) -> str:
    """Call Google Gemini generateContent REST API."""
    url = f"{settings.gemini_base_url.rstrip('/')}/models/{model}:generateContent?key={api_key}"
    payload_contents = contents if contents is not None else [{"role": "user", "parts": parts or []}]
    payload: dict[str, Any] = {
        "contents": payload_contents,
        "generationConfig": {"temperature": temperature},
    }
    if system_prompt and system_prompt.strip():
        payload["system_instruction"] = {"parts": [{"text": system_prompt.strip()}]}

    headers = {"Content-Type": "application/json"}
    with httpx.Client(timeout=settings.request_timeout_seconds) as client:
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code != 200:
            err_msg = resp.text
            try:
                err_json = resp.json()
                err_msg = err_json.get("error", {}).get("message", err_msg)
            except Exception:
                pass
            raise RuntimeError(f"Gemini API error ({resp.status_code}): {err_msg}")

        data = resp.json()
        try:
            candidates = data.get("candidates", [])
            if not candidates:
                prompt_feedback = data.get("promptFeedback", {})
                block_reason = prompt_feedback.get("blockReason")
                if block_reason:
                    raise RuntimeError(f"Gemini API blocked request: {block_reason}")
                raise RuntimeError("Gemini API returned no candidates.")
            candidate = candidates[0]
            finish_reason = candidate.get("finishReason")
            part_list = candidate.get("content", {}).get("parts", [])
            answer = "".join(p.get("text", "") for p in part_list)
            if not answer and finish_reason and finish_reason != "STOP":
                return f"[Gemini completed with status: {finish_reason}]"
            return answer
        except Exception as exc:
            raise RuntimeError(f"Failed to parse Gemini API response: {exc}") from exc


def _call_claude_api(
    content_blocks: list[dict[str, Any]] | str | None = None,
    *,
    api_key: str,
    model: str,
    system_prompt: str | None = None,
    max_tokens: int = 4096,
    temperature: float = 0.2,
    messages: list[dict[str, Any]] | None = None,
) -> str:
    """Call Anthropic Claude messages REST API."""
    url = f"{settings.anthropic_base_url.rstrip('/')}/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    payload_messages = messages if messages is not None else [{"role": "user", "content": content_blocks}]
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": payload_messages,
    }
    if system_prompt and system_prompt.strip():
        payload["system"] = system_prompt.strip()

    with httpx.Client(timeout=settings.request_timeout_seconds) as client:
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code != 200:
            err_msg = resp.text
            try:
                err_json = resp.json()
                err_msg = err_json.get("error", {}).get("message", err_msg)
            except Exception:
                pass
            raise RuntimeError(f"Claude API error ({resp.status_code}): {err_msg}")

        data = resp.json()
        try:
            content = data.get("content", [])
            answer = "".join(block.get("text", "") for block in content if block.get("type") == "text")
            return answer
        except Exception as exc:
            raise RuntimeError(f"Failed to parse Claude API response: {exc}") from exc


def _call_openai_api(
    content_blocks: list[dict[str, Any]] | str | None = None,
    *,
    api_key: str,
    model: str,
    system_prompt: str | None = None,
    temperature: float = 0.2,
    messages: list[dict[str, Any]] | None = None,
    max_tokens: int | None = None,
) -> str:
    """Call OpenAI chat completions REST API."""
    url = f"{settings.openai_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    all_msgs: list[dict[str, Any]] = []
    if system_prompt and system_prompt.strip():
        all_msgs.append({"role": "system", "content": system_prompt.strip()})

    if messages is not None:
        all_msgs.extend(messages)
    elif content_blocks is not None:
        all_msgs.append({"role": "user", "content": content_blocks})

    payload: dict[str, Any] = {
        "model": model,
        "messages": all_msgs,
        "temperature": temperature,
    }
    if max_tokens:
        payload["max_tokens"] = max_tokens

    with httpx.Client(timeout=settings.request_timeout_seconds) as client:
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code != 200:
            err_msg = resp.text
            try:
                err_json = resp.json()
                err_msg = err_json.get("error", {}).get("message", err_msg)
            except Exception:
                pass
            raise RuntimeError(f"OpenAI API error ({resp.status_code}): {err_msg}")

        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except Exception as exc:
            raise RuntimeError(f"Failed to parse OpenAI API response: {exc}") from exc


def _transcribe_audio_openai(audio_path: str | Path, api_key: str) -> str:
    """Transcribe audio using OpenAI Whisper API."""
    url = f"{settings.openai_base_url.rstrip('/')}/audio/transcriptions"
    headers = {"Authorization": f"Bearer {api_key}"}
    p = Path(audio_path)
    with open(p, "rb") as f:
        files = {"file": (p.name, f.read(), get_mime_type(p))}
    data = {"model": "whisper-1"}

    with httpx.Client(timeout=settings.request_timeout_seconds) as client:
        resp = client.post(url, headers=headers, files=files, data=data)
        if resp.status_code != 200:
            raise RuntimeError(f"OpenAI Whisper error ({resp.status_code}): {resp.text}")
        return resp.json().get("text", "")


def extract_video_frames_base64(video_path: str, max_frames: int = 8) -> list[str]:
    """Sample representative frames from video and return as base64 JPEG strings."""
    try:
        import av
        container = av.open(video_path)
        stream = container.streams.video[0]
        total_frames = stream.frames
        if not total_frames:
            # Fallback estimation
            if stream.duration and stream.time_base and stream.average_rate:
                total_frames = int(float(stream.duration * stream.time_base) * float(stream.average_rate))
            else:
                total_frames = 100

        step = max(1, total_frames // max_frames)
        sampled_frames = []
        for i, frame in enumerate(container.decode(video=0)):
            if i % step == 0:
                img = frame.to_image()
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=85)
                sampled_frames.append(base64.b64encode(buf.getvalue()).decode("utf-8"))
                if len(sampled_frames) >= max_frames:
                    break
        container.close()
        return sampled_frames
    except Exception as exc:
        logger.warning("PyAV video frame sampling failed: %s; falling back to empty frames list", exc)
        return []


# ==============================================================================
# Unified Modality Dispatchers
# ==============================================================================

def chat_text(
    message: str,
    *,
    system_prompt: str | None = None,
    provider: str,
    api_key: str,
    model: str,
) -> tuple[str, dict[str, Any]]:
    """Dispatch plain text conversation to resolved provider."""
    t0 = time.perf_counter()
    if provider == "gemini":
        answer = _call_gemini_api([{"text": message}], api_key=api_key, model=model, system_prompt=system_prompt)
    elif provider == "claude":
        answer = _call_claude_api(message, api_key=api_key, model=model, system_prompt=system_prompt)
    elif provider == "openai":
        answer = _call_openai_api(message, api_key=api_key, model=model, system_prompt=system_prompt)
    elif provider == "qwen":
        from app.services.modes_service import run_text_chat as local_text_chat
        answer, _, local_meta = local_text_chat(message)
        meta = {**local_meta, "provider": "qwen", "model": model, "elapsed_seconds": round(time.perf_counter() - t0, 2)}
        return answer, meta
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    meta = {
        "provider": provider,
        "model": model,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "input_chars": len(message),
    }
    return answer, meta


def chat_conversation(
    messages: list[dict[str, Any]],
    *,
    system_prompt: str | None = None,
    session_id: str | None = None,
    provider: str,
    api_key: str,
    model: str,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    preserve_thinking: bool | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """
    Dispatch multi-turn conversation with custom system prompt, history, and tool calls.
    Supports Gemini, Claude, OpenAI, and Local Qwen4.
    """
    t0 = time.perf_counter()
    eff_sys_prompt = system_prompt.strip() if system_prompt and system_prompt.strip() else None
    chat_turns: list[dict[str, Any]] = []
    api_temp = 0.7 if temperature is None else float(temperature)

    for m in messages:
        role = (m.get("role") or "user").strip().lower()
        raw_content = m.get("content")
        has_tool_calls = bool(m.get("tool_calls"))
        if isinstance(raw_content, str):
            content: Any = raw_content.strip()
        else:
            content = raw_content
        if not content and not has_tool_calls and role != "tool":
            continue
        if role == "system":
            if not eff_sys_prompt and isinstance(content, str):
                eff_sys_prompt = content
        else:
            turn: dict[str, Any] = {"role": role, "content": content}
            if has_tool_calls:
                turn["tool_calls"] = m["tool_calls"]
            if m.get("tool_call_id"):
                turn["tool_call_id"] = m["tool_call_id"]
            if m.get("name"):
                turn["name"] = m["name"]
            chat_turns.append(turn)

    if not chat_turns:
        raise ValueError("At least one user message is required in the conversation history.")

    if provider == "gemini":
        gemini_contents: list[dict[str, Any]] = []
        for t in chat_turns:
            role = "user" if t["role"] == "user" else "model"
            if gemini_contents and gemini_contents[-1]["role"] == role:
                gemini_contents[-1]["parts"].append({"text": t["content"]})
            else:
                gemini_contents.append({"role": role, "parts": [{"text": t["content"]}]})
        answer = _call_gemini_api(
            [],
            api_key=api_key,
            model=model,
            system_prompt=eff_sys_prompt,
            temperature=api_temp,
            contents=gemini_contents,
        )

    elif provider == "claude":
        claude_messages: list[dict[str, Any]] = []
        for t in chat_turns:
            role = "assistant" if t["role"] in ("assistant", "model") else "user"
            if claude_messages and claude_messages[-1]["role"] == role:
                claude_messages[-1]["content"] += "\n" + t["content"]
            else:
                claude_messages.append({"role": role, "content": t["content"]})
        if claude_messages and claude_messages[0]["role"] != "user":
            claude_messages.insert(0, {"role": "user", "content": "Hello"})
        answer = _call_claude_api(
            None,
            api_key=api_key,
            model=model,
            system_prompt=eff_sys_prompt,
            temperature=api_temp,
            max_tokens=max_tokens or 4096,
            messages=claude_messages,
        )

    elif provider == "openai":
        openai_messages: list[dict[str, Any]] = []
        for t in chat_turns:
            role = "assistant" if t["role"] in ("assistant", "model") else "user"
            openai_messages.append({"role": role, "content": t["content"]})
        answer = _call_openai_api(
            None,
            api_key=api_key,
            model=model,
            system_prompt=eff_sys_prompt,
            temperature=api_temp,
            max_tokens=max_tokens,
            messages=openai_messages,
        )

    elif provider == "qwen":
        from app.bridge import _ensure_qwen_path
        _ensure_qwen_path()
        import config
        from generation import chat_completion_result as local_chat_result
        from app.gpu_lock import gpu_inference_lock

        qwen_messages: list[dict[str, Any]] = []
        sys_text = eff_sys_prompt or getattr(config, "DEFAULT_SYSTEM_TEXT", "You are a helpful assistant.")
        qwen_messages.append({"role": "system", "content": sys_text})
        for t in chat_turns:
            role = t["role"]
            if role == "model":
                role = "assistant"
            msg_item: dict[str, Any] = {"role": role, "content": t.get("content")}
            if t.get("tool_calls"):
                msg_item["tool_calls"] = t["tool_calls"]
            if t.get("tool_call_id"):
                msg_item["tool_call_id"] = t["tool_call_id"]
            if t.get("name"):
                msg_item["name"] = t["name"]
            qwen_messages.append(msg_item)

        qwen_kw: dict[str, Any] = {}
        if reasoning_effort is not None:
            qwen_kw["reasoning_effort"] = reasoning_effort
        if preserve_thinking is not None:
            qwen_kw["preserve_thinking"] = preserve_thinking
        if temperature is not None:
            qwen_kw["temperature"] = temperature
        if top_p is not None:
            qwen_kw["top_p"] = top_p
        if top_k is not None:
            qwen_kw["top_k"] = top_k
        if min_p is not None:
            qwen_kw["min_p"] = min_p
        if presence_penalty is not None:
            qwen_kw["presence_penalty"] = presence_penalty
        if max_tokens is not None:
            qwen_kw["max_new_tokens"] = max_tokens
        if tools is not None:
            qwen_kw["tools"] = tools
        if tool_choice is not None:
            qwen_kw["tool_choice"] = tool_choice

        with gpu_inference_lock():
            res = local_chat_result(qwen_messages, session_id or "conv_session", **qwen_kw)
        answer = res.get("content") or ""
        meta = {
            "provider": provider,
            "model": model,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "turns": len(chat_turns),
            "has_system_prompt": bool(eff_sys_prompt),
            "tool_calls": res.get("tool_calls"),
            "finish_reason": res.get("finish_reason", "stop"),
            "usage": res.get("usage"),
        }
        return answer, meta

    else:
        raise ValueError(f"Unsupported provider: {provider}")

    meta = {
        "provider": provider,
        "model": model,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "turns": len(chat_turns),
        "has_system_prompt": bool(eff_sys_prompt),
    }
    return answer, meta


def chat_image(
    image_path: str,
    prompt: str,
    *,
    system_prompt: str | None = None,
    provider: str,
    api_key: str,
    model: str,
) -> tuple[str, dict[str, Any]]:
    """Dispatch image OCR / vision analysis."""
    t0 = time.perf_counter()
    mime = get_mime_type(image_path, "image/jpeg")
    b64_img = encode_file_base64(image_path)

    if provider == "gemini":
        parts = [
            {"inline_data": {"mime_type": mime, "data": b64_img}},
            {"text": prompt},
        ]
        answer = _call_gemini_api(parts, api_key=api_key, model=model, system_prompt=system_prompt)

    elif provider == "claude":
        content = [
            {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64_img}},
            {"type": "text", "text": prompt},
        ]
        answer = _call_claude_api(content, api_key=api_key, model=model, system_prompt=system_prompt)

    elif provider == "openai":
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64_img}"}},
        ]
        answer = _call_openai_api(content, api_key=api_key, model=model, system_prompt=system_prompt)

    elif provider == "qwen":
        from app.services.modes_service import run_image_ocr as local_image_ocr
        answer, _, local_meta = local_image_ocr(image_path)
        meta = {**local_meta, "provider": "qwen", "model": model, "elapsed_seconds": round(time.perf_counter() - t0, 2)}
        return answer, meta
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    meta = {
        "provider": provider,
        "model": model,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "image_path": image_path,
        "mime_type": mime,
    }
    return answer, meta


def chat_audio(
    audio_path: str,
    prompt: str | None = None,
    *,
    system_prompt: str | None = None,
    provider: str,
    api_key: str,
    model: str,
) -> tuple[str, dict[str, Any]]:
    """Dispatch audio file or mic recording analysis."""
    t0 = time.perf_counter()
    mime = get_mime_type(audio_path, "audio/wav")
    task_prompt = prompt or "Please transcribe this audio accurately and summarize its key contents in detail."

    if provider == "gemini":
        # Gemini natively supports audio inline data
        b64_audio = encode_file_base64(audio_path)
        parts = [
            {"inline_data": {"mime_type": mime, "data": b64_audio}},
            {"text": task_prompt},
        ]
        answer = _call_gemini_api(parts, api_key=api_key, model=model, system_prompt=system_prompt)

    elif provider == "openai":
        # Transcribe audio with Whisper first, then query model
        transcript = _transcribe_audio_openai(audio_path, api_key=api_key)
        augmented_prompt = f"{task_prompt}\n\n[Audio Transcript]:\n{transcript}"
        answer = _call_openai_api(augmented_prompt, api_key=api_key, model=model, system_prompt=system_prompt)

    elif provider == "claude":
        # Claude does not accept raw audio binary; if OpenAI key or Gemini key is configured, fallback to transcribe,
        # otherwise instruct user
        if settings.openai_api_key:
            transcript = _transcribe_audio_openai(audio_path, api_key=settings.openai_api_key)
            augmented_prompt = f"{task_prompt}\n\n[Audio Transcript]:\n{transcript}"
            answer = _call_claude_api(augmented_prompt, api_key=api_key, model=model, system_prompt=system_prompt)
        elif settings.gemini_api_key:
            # Transcribe via Gemini and reason with Claude
            b64_audio = encode_file_base64(audio_path)
            transcript = _call_gemini_api(
                [{"inline_data": {"mime_type": mime, "data": b64_audio}}, {"text": "Transcribe this audio verbatim."}],
                api_key=settings.gemini_api_key,
                model=settings.gemini_model,
            )
            augmented_prompt = f"{task_prompt}\n\n[Audio Transcript]:\n{transcript}"
            answer = _call_claude_api(augmented_prompt, api_key=api_key, model=model, system_prompt=system_prompt)
        else:
            raise ValueError(
                "Claude API does not accept raw audio files directly. Provide an OpenAI or Gemini API key to transcribe audio, "
                "or use provider=gemini which natively supports direct audio."
            )

    elif provider == "qwen":
        from app.services.modes_service import run_audio_file as local_audio_file
        answer, _, local_meta = local_audio_file(audio_path)
        meta = {**local_meta, "provider": "qwen", "model": model, "elapsed_seconds": round(time.perf_counter() - t0, 2)}
        return answer, meta
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    meta = {
        "provider": provider,
        "model": model,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "audio_path": audio_path,
        "mime_type": mime,
    }
    return answer, meta


def chat_combined(
    *,
    audio_path: str | None,
    image_path: str | None,
    transcript: str | None,
    user_text: str,
    system_prompt: str | None = None,
    provider: str,
    api_key: str,
    model: str,
) -> tuple[str, dict[str, Any]]:
    """Dispatch combined multimodal request (audio, image, transcript, text)."""
    t0 = time.perf_counter()
    task_text = user_text.strip() or "Analyze the provided multimodal materials comprehensively."
    if transcript and transcript.strip():
        task_text = f"{task_text}\n\n[Provided Transcript]:\n{transcript.strip()}"

    if provider == "gemini":
        parts: list[dict[str, Any]] = []
        if image_path:
            img_b64 = encode_file_base64(image_path)
            parts.append({"inline_data": {"mime_type": get_mime_type(image_path, "image/jpeg"), "data": img_b64}})
        if audio_path:
            aud_b64 = encode_file_base64(audio_path)
            parts.append({"inline_data": {"mime_type": get_mime_type(audio_path, "audio/wav"), "data": aud_b64}})
        parts.append({"text": task_text})
        answer = _call_gemini_api(parts, api_key=api_key, model=model, system_prompt=system_prompt)

    elif provider == "claude":
        content: list[dict[str, Any]] = []
        if image_path:
            img_b64 = encode_file_base64(image_path)
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": get_mime_type(image_path, "image/jpeg"), "data": img_b64},
            })
        if audio_path and not transcript:
            # Transcribe audio if helper key exists
            if settings.openai_api_key:
                aud_text = _transcribe_audio_openai(audio_path, api_key=settings.openai_api_key)
                task_text += f"\n\n[Audio Transcript]:\n{aud_text}"
            elif settings.gemini_api_key:
                aud_text = _call_gemini_api(
                    [{"inline_data": {"mime_type": get_mime_type(audio_path, "audio/wav"), "data": encode_file_base64(audio_path)}}, {"text": "Transcribe this audio."}],
                    api_key=settings.gemini_api_key,
                    model=settings.gemini_model,
                )
                task_text += f"\n\n[Audio Transcript]:\n{aud_text}"
        content.append({"type": "text", "text": task_text})
        answer = _call_claude_api(content, api_key=api_key, model=model, system_prompt=system_prompt)

    elif provider == "openai":
        content_items: list[dict[str, Any]] = []
        if audio_path and not transcript:
            aud_text = _transcribe_audio_openai(audio_path, api_key=api_key)
            task_text += f"\n\n[Audio Transcript]:\n{aud_text}"
        content_items.append({"type": "text", "text": task_text})
        if image_path:
            img_b64 = encode_file_base64(image_path)
            mime = get_mime_type(image_path, "image/jpeg")
            content_items.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{img_b64}"}})
        answer = _call_openai_api(content_items, api_key=api_key, model=model, system_prompt=system_prompt)

    elif provider == "qwen":
        from app.services.modes_service import run_combined as local_combined
        answer, _, local_meta = local_combined(
            audio_path=audio_path,
            image_path=image_path,
            transcript=transcript,
            user_text=user_text,
        )
        meta = {**local_meta, "provider": "qwen", "model": model, "elapsed_seconds": round(time.perf_counter() - t0, 2)}
        return answer, meta
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    meta = {
        "provider": provider,
        "model": model,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "has_audio": bool(audio_path),
        "has_image": bool(image_path),
        "has_transcript": bool(transcript),
    }
    return answer, meta


def chat_pdf(
    pdf_path: str,
    user_text: str | None = None,
    *,
    system_prompt: str | None = None,
    page_by_page: bool = False,
    provider: str,
    api_key: str,
    model: str,
) -> tuple[str, dict[str, Any]]:
    """Dispatch PDF OCR / extraction analysis."""
    t0 = time.perf_counter()
    from app.bridge import _ensure_qwen_path
    _ensure_qwen_path()
    prompt = user_text or (
        "Extract all Arabic and English text, tables, and formatted information from this PDF document. "
        "Maintain accurate reading order, headers, and markdown structure."
    )

    if provider == "gemini":
        if page_by_page:
            # Render page images and call page by page
            from modalities.pdf import cleanup_pdf_temp_dir, render_pdf_pages_to_temp_pngs
            tmpdir, page_paths = render_pdf_pages_to_temp_pngs(pdf_path, max_pages=50)
            chunks = []
            try:
                for idx, page_img in enumerate(page_paths, start=1):
                    p_prompt = f"(Page {idx} of {len(page_paths)})\n\n{prompt}"
                    ans, _ = chat_image(page_img, p_prompt, system_prompt=system_prompt, provider=provider, api_key=api_key, model=model)
                    chunks.append(f"\n--- PAGE {idx} ---\n\n{ans}")
                answer = "".join(chunks)
            finally:
                cleanup_pdf_temp_dir(tmpdir)
        else:
            # Gemini natively processes PDF documents directly
            b64_pdf = encode_file_base64(pdf_path)
            parts = [
                {"inline_data": {"mime_type": "application/pdf", "data": b64_pdf}},
                {"text": prompt},
            ]
            answer = _call_gemini_api(parts, api_key=api_key, model=model, system_prompt=system_prompt)

    elif provider == "claude":
        # Claude 3.5 Sonnet supports native PDF documents
        b64_pdf = encode_file_base64(pdf_path)
        content = [
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": b64_pdf}},
            {"type": "text", "text": prompt},
        ]
        answer = _call_claude_api(content, api_key=api_key, model=model, system_prompt=system_prompt)

    elif provider == "openai":
        # OpenAI chat completions does not accept application/pdf directly; render pages to PNG
        from modalities.pdf import cleanup_pdf_temp_dir, render_pdf_pages_to_temp_pngs
        tmpdir, page_paths = render_pdf_pages_to_temp_pngs(pdf_path, max_pages=30)
        chunks = []
        try:
            for idx, page_img in enumerate(page_paths, start=1):
                p_prompt = f"(Page {idx} of {len(page_paths)})\n\n{prompt}"
                ans, _ = chat_image(page_img, p_prompt, system_prompt=system_prompt, provider=provider, api_key=api_key, model=model)
                chunks.append(f"\n--- PAGE {idx} ---\n\n{ans}")
            answer = "".join(chunks)
        finally:
            cleanup_pdf_temp_dir(tmpdir)

    elif provider == "qwen":
        from app.services.modes_service import run_pdf_ocr as local_pdf_ocr
        answer, _, local_meta = local_pdf_ocr(pdf_path, user_text=user_text)
        meta = {**local_meta, "provider": "qwen", "model": model, "elapsed_seconds": round(time.perf_counter() - t0, 2)}
        return answer, meta
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    meta = {
        "provider": provider,
        "model": model,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "pdf_path": pdf_path,
        "page_by_page": page_by_page,
    }
    return answer, meta


def chat_video(
    video_path: str,
    user_text: str | None = None,
    *,
    system_prompt: str | None = None,
    provider: str,
    api_key: str,
    model: str,
) -> tuple[str, dict[str, Any]]:
    """Dispatch video analysis using sampled frames or native video."""
    t0 = time.perf_counter()
    prompt = user_text or "Analyze this video clip, describe what happens, and summarize key actions and dialogue."

    if provider == "gemini":
        file_size = os.path.getsize(video_path)
        if file_size <= 20 * 1024 * 1024:
            # Inline video for files under 20MB
            b64_vid = encode_file_base64(video_path)
            parts = [
                {"inline_data": {"mime_type": "video/mp4", "data": b64_vid}},
                {"text": prompt},
            ]
            answer = _call_gemini_api(parts, api_key=api_key, model=model, system_prompt=system_prompt)
        else:
            # Sample frames for larger videos
            frames = extract_video_frames_base64(video_path, max_frames=10)
            parts = [{"inline_data": {"mime_type": "image/jpeg", "data": f}} for f in frames]
            parts.append({"text": f"{prompt}\n(These are chronological frames extracted from the video)"})
            answer = _call_gemini_api(parts, api_key=api_key, model=model, system_prompt=system_prompt)

    elif provider == "claude":
        frames = extract_video_frames_base64(video_path, max_frames=8)
        content: list[dict[str, Any]] = []
        if frames:
            for f in frames:
                content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": f}})
            content.append({"type": "text", "text": f"{prompt}\n(Chronological frames sampled from the video)"})
        else:
            content.append({"type": "text", "text": prompt})
        answer = _call_claude_api(content, api_key=api_key, model=model, system_prompt=system_prompt)

    elif provider == "openai":
        frames = extract_video_frames_base64(video_path, max_frames=8)
        content_items: list[dict[str, Any]] = [
            {"type": "text", "text": f"{prompt}\n(Chronological frames sampled from the video)" if frames else prompt}
        ]
        for f in frames:
            content_items.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{f}"}})
        answer = _call_openai_api(content_items, api_key=api_key, model=model, system_prompt=system_prompt)

    elif provider == "qwen":
        from app.services.modes_service import run_video as local_video
        answer, _, local_meta = local_video(video_path, user_text=user_text)
        meta = {**local_meta, "provider": "qwen", "model": model, "elapsed_seconds": round(time.perf_counter() - t0, 2)}
        return answer, meta
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    meta = {
        "provider": provider,
        "model": model,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "video_path": video_path,
    }
    return answer, meta


def chat_government_check(
    doc_path: str,
    public_paths: list[str],
    private_paths: list[str],
    *,
    output_language: str = "match_document",
    provider: str,
    api_key: str,
    model: str,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Dispatch government policy verification using resolved provider."""
    t0 = time.perf_counter()
    from app.bridge import _ensure_qwen_path
    _ensure_qwen_path()

    import config
    from government_check.document_extract import extract_document_text
    from government_check.policy_loader import load_policies_from_path_lists
    from government_check.verification import (
        cap_verification_corpus,
        format_verification_report,
        parse_verification_json,
    )
    from prompts import government_check_messages

    public_text, private_text, meta = load_policies_from_path_lists(public_paths, private_paths)
    session = f"gov_{abs(hash(doc_path)) % config.SESSION_HASH_MOD_COMBO}"
    document_text = extract_document_text(doc_path, session_base=session)

    pub, priv, doc, warnings = cap_verification_corpus(public_text, private_text, document_text)
    messages = government_check_messages(pub, priv, doc)

    system_prompt = ""
    user_body = ""
    for m in messages:
        if m.get("role") == "system":
            c = m.get("content", [])
            system_prompt = c[0].get("text", "") if c else ""
        elif m.get("role") == "user":
            c = m.get("content", [])
            user_body = c[0].get("text", "") if c else ""

    if provider == "gemini":
        raw_answer = _call_gemini_api([{"text": user_body}], api_key=api_key, model=model, system_prompt=system_prompt)
    elif provider == "claude":
        raw_answer = _call_claude_api(user_body, api_key=api_key, model=model, system_prompt=system_prompt)
    elif provider == "openai":
        raw_answer = _call_openai_api(user_body, api_key=api_key, model=model, system_prompt=system_prompt)
    elif provider == "qwen":
        from app.services.modes_service import run_government_check as local_gov_check
        data, report, _, local_meta = local_gov_check(doc_path, public_paths, private_paths)
        meta = {**local_meta, "provider": "qwen", "model": model, "elapsed_seconds": round(time.perf_counter() - t0, 2)}
        return data, report, meta
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    # Parse JSON report
    try:
        cleaned_answer = raw_answer.replace('"public_policy"', '"public"').replace('"private_policy"', '"private"')
        data = parse_verification_json(cleaned_answer)
    except Exception as exc:
        data = {
            "overall_pass": False,
            "summary": raw_answer[:300] if raw_answer else "Verification failed to produce valid JSON.",
            "findings": [
                {
                    "pass": False,
                    "topic": "Verification Analysis",
                    "source": "public",
                    "document_where": "N/A",
                    "policy_where": "N/A",
                    "reason": raw_answer or "No response from LLM",
                }
            ],
            "raw_output": raw_answer,
            "parse_error": str(exc),
        }
    report = format_verification_report(data, document_text=doc)
    if warnings:
        report = "\n".join(f"[Warning] {w}" for w in warnings) + "\n\n" + report

    meta_res = {
        **meta,
        "provider": provider,
        "model": model,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "output_language": output_language,
        "doc_path": doc_path,
        "warnings": warnings,
    }
    return data, report, meta_res


def test_provider_connection(provider: str, api_key: str, model: str | None = None) -> dict[str, Any]:
    """Test API connection with a lightweight prompt."""
    req_model = model or DEFAULT_MODELS.get(provider, "")
    test_prompt = "Hello! Please reply in one word: 'CONNECTED'."
    answer, meta = chat_text(test_prompt, provider=provider, api_key=api_key, model=req_model)
    return {
        "status": "ok",
        "provider": provider,
        "model": req_model,
        "reply": answer.strip(),
        "elapsed_seconds": meta.get("elapsed_seconds"),
    }
