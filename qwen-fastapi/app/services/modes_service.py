"""Run Multimodal assistant modes with Multi-Provider LLM routing (Gemini, Claude, OpenAI, Qwen)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from app.bridge import require_qwen
from app.gpu_lock import gpu_inference_lock
from app.services.llm_provider import (
    chat_audio,
    chat_combined,
    chat_government_check,
    chat_image,
    chat_pdf,
    chat_text,
    chat_video,
    resolve_credentials,
)


def _device_meta() -> dict:
    from app.bridge import get_device_info

    return get_device_info()


def _merge_meta(meta: dict) -> dict:
    return {**_device_meta(), **meta}


def _ensure_imports():
    require_qwen()
    import config  # noqa: F401

    return config


# ==============================================================================
# Mode 1: Text Chat
# ==============================================================================

def run_text_chat(
    message: str | None = None,
    session_id: str | None = None,
    *,
    messages: list[dict[str, Any]] | None = None,
    system_prompt: str | None = None,
    clear_history: bool = False,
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
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    **kwargs,
) -> tuple[str, str, dict]:
    eff_prov, eff_key, eff_model = resolve_credentials(
        provider=provider,
        api_key=api_key,
        model=model,
        **kwargs,
    )
    session = session_id or f"text_{int(time.time())}"

    from app.services.session_store import (
        add_turn,
        clear_history as reset_history,
        get_history,
        get_or_create_session,
    )

    if clear_history:
        reset_history(session)

    sess_obj = get_or_create_session(session, system_prompt=system_prompt)
    effective_system_prompt = system_prompt or sess_obj.get("system_prompt")

    # Build conversation messages
    if messages:
        conv_messages = [dict(m) for m in messages]
        last_user_text = ""
        for m in reversed(conv_messages):
            if m.get("role") == "user":
                last_user_text = m.get("content", "")
                break
    elif message and message.strip():
        existing = get_history(session)
        last_user_text = message.strip()
        conv_messages = existing + [{"role": "user", "content": last_user_text}]
    else:
        raise ValueError("Please provide a message or messages list.")

    from app.services.llm_provider import chat_conversation

    answer, meta = chat_conversation(
        conv_messages,
        system_prompt=effective_system_prompt,
        session_id=session,
        provider=eff_prov,
        api_key=eff_key,
        model=eff_model,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        presence_penalty=presence_penalty,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
        tools=tools,
        tool_choice=tool_choice,
    )

    # Persist completed turn to session store
    if last_user_text and isinstance(last_user_text, str):
        add_turn(
            session,
            last_user_text,
            answer or "",
            provider=eff_prov,
            model=eff_model,
        )

    # Include updated session history in metadata
    meta["history"] = get_history(session)
    meta["session_id"] = session
    return answer, session, _merge_meta(meta)


# ==============================================================================
# Mode 2 & 3: Audio (Microphone / File)
# ==============================================================================

def run_audio_file(
    audio_path: str,
    session_id: str | None = None,
    *,
    prompt: str | None = None,
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    **kwargs,
) -> tuple[str, str, dict]:
    eff_prov, eff_key, eff_model = resolve_credentials(
        provider=provider,
        api_key=api_key,
        model=model,
        **kwargs,
    )
    session = session_id or f"audio_{abs(hash(audio_path)) % 100000}"

    if eff_prov == "qwen":
        config = _ensure_imports()
        from generation import chat, chat_omni
        from modalities.audio import process_audio_file
        from prompts import audio_file_summary_messages, omni_audio_file_messages

        use_omni = getattr(config, "OMNI_USE_FOR_SPEECH_MODES", False)
        meta: dict[str, Any] = {"omni": use_omni, "audio_path": audio_path, "provider": "qwen", "model": eff_model}

        if use_omni:
            messages = omni_audio_file_messages(audio_path)
            with gpu_inference_lock():
                answer = chat_omni(messages, session)
            return answer, session, _merge_meta(meta)

        video_path = process_audio_file(audio_path)
        meta["temp_video"] = video_path
        try:
            messages = audio_file_summary_messages(video_path)
            with gpu_inference_lock():
                answer = chat(messages, session)
            return answer, session, _merge_meta(meta)
        finally:
            os.unlink(video_path)

    answer, meta = chat_audio(
        audio_path,
        prompt=prompt,
        system_prompt=system_prompt,
        provider=eff_prov,
        api_key=eff_key,
        model=eff_model,
    )
    return answer, session, meta


# ==============================================================================
# Mode 4: Image Analysis / OCR
# ==============================================================================

def run_image_ocr(
    image_path: str,
    session_id: str | None = None,
    *,
    prompt: str | None = None,
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    **kwargs,
) -> tuple[str, str, dict]:
    eff_prov, eff_key, eff_model = resolve_credentials(
        provider=provider,
        api_key=api_key,
        model=model,
        **kwargs,
    )
    session = session_id or f"ocr_{abs(hash(image_path)) % 100000}"

    if eff_prov == "qwen":
        config = _ensure_imports()
        from ocr_pipeline import extract_ocr_text

        with gpu_inference_lock():
            answer, method, meta = extract_ocr_text(
                image_path,
                session,
                max_attempts=int(getattr(config, "OCR_PAGE_MAX_ATTEMPTS", 3)),
                max_new_tokens=int(getattr(config, "MAX_NEW_TOKENS", 512)),
            )
        return answer, session, _merge_meta({**meta, "method": method, "image_path": image_path, "provider": "qwen", "model": eff_model})

    task_prompt = prompt or (
        "Perform accurate, high-fidelity OCR on this image. Extract all text preserving exact layout, "
        "tables, headers, and language (Arabic and English). Output clean, formatted markdown."
    )
    answer, meta = chat_image(
        image_path,
        prompt=task_prompt,
        system_prompt=system_prompt,
        provider=eff_prov,
        api_key=eff_key,
        model=eff_model,
    )
    return answer, session, meta


# ==============================================================================
# Mode 5: Combined (Audio + Image + Transcript + Text)
# ==============================================================================

def run_combined(
    *,
    audio_path: str | None,
    image_path: str | None,
    transcript: str | None,
    user_text: str,
    session_id: str | None = None,
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    **kwargs,
) -> tuple[str, str, dict]:
    if not audio_path and not image_path and not user_text.strip():
        raise ValueError("Provide at least one of: audio file, image file, or user_text")

    eff_prov, eff_key, eff_model = resolve_credentials(
        provider=provider,
        api_key=api_key,
        model=model,
        **kwargs,
    )
    session_key = 0
    if audio_path:
        session_key ^= abs(hash(audio_path))
    if image_path:
        session_key ^= abs(hash(image_path))
    session = session_id or f"combo_{session_key % 100000}"

    if eff_prov == "qwen":
        config = _ensure_imports()
        from generation import chat
        from modalities.audio import process_audio_file
        from prompts import combined_audio_image_transcript_messages

        video_path = None
        try:
            if audio_path:
                video_path = process_audio_file(audio_path)
            messages = combined_audio_image_transcript_messages(
                video_path=video_path,
                image_path=image_path or None,
                transcript=transcript,
                user_text=user_text.strip(),
            )
            with gpu_inference_lock():
                answer = chat(messages, session)
            meta = {
                "audio": bool(audio_path),
                "image": bool(image_path),
                "transcript_chars": len(transcript or ""),
                "user_text_chars": len(user_text.strip()),
                "provider": "qwen",
                "model": eff_model,
            }
            return answer, session, _merge_meta(meta)
        finally:
            if video_path:
                os.unlink(video_path)

    answer, meta = chat_combined(
        audio_path=audio_path,
        image_path=image_path,
        transcript=transcript,
        user_text=user_text,
        system_prompt=system_prompt,
        provider=eff_prov,
        api_key=eff_key,
        model=eff_model,
    )
    return answer, session, meta


# ==============================================================================
# Mode 6: PDF OCR
# ==============================================================================

def run_pdf_ocr(
    pdf_path: str,
    user_text: str | None = None,
    session_id: str | None = None,
    *,
    page_by_page: bool = False,
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    **kwargs,
) -> tuple[str, str, dict]:
    eff_prov, eff_key, eff_model = resolve_credentials(
        provider=provider,
        api_key=api_key,
        model=model,
        **kwargs,
    )
    session = session_id or f"pdf_{abs(hash(pdf_path)) % 100000}"

    if eff_prov == "qwen":
        config = _ensure_imports()
        from ocr_pipeline import extract_ocr_text

        _pdf_mt = getattr(config, "PDF_MAX_NEW_TOKENS", None)
        _pdf_max_toks = int(_pdf_mt) if _pdf_mt is not None else int(config.MAX_NEW_TOKENS)
        t0 = time.perf_counter()
        with gpu_inference_lock():
            answer, method, meta = extract_ocr_text(
                pdf_path,
                session,
                max_attempts=int(getattr(config, "OCR_PAGE_MAX_ATTEMPTS", 3)),
                max_new_tokens=_pdf_max_toks,
                user_text=user_text,
            )
        meta = {
            **meta,
            "method": method,
            "total_seconds": round(time.perf_counter() - t0, 2),
            "provider": "qwen",
            "model": eff_model,
        }
        return answer, session, _merge_meta(meta)

    answer, meta = chat_pdf(
        pdf_path,
        user_text=user_text,
        system_prompt=system_prompt,
        page_by_page=page_by_page,
        provider=eff_prov,
        api_key=eff_key,
        model=eff_model,
    )
    return answer, session, meta


# ==============================================================================
# Mode 7: Video Analysis
# ==============================================================================

def run_video(
    video_path: str,
    user_text: str | None = None,
    session_id: str | None = None,
    *,
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    **kwargs,
) -> tuple[str, str, dict]:
    eff_prov, eff_key, eff_model = resolve_credentials(
        provider=provider,
        api_key=api_key,
        model=model,
        **kwargs,
    )
    session = session_id or f"video_{abs(hash(video_path)) % 100000}"

    if eff_prov == "qwen":
        config = _ensure_imports()
        from generation import chat
        from prompts import video_file_messages

        messages = video_file_messages(video_path, (user_text or "").strip() or None)
        with gpu_inference_lock():
            answer = chat(messages, session)
        return answer, session, _merge_meta({"video_path": video_path, "provider": "qwen", "model": eff_model})

    answer, meta = chat_video(
        video_path,
        user_text=user_text,
        system_prompt=system_prompt,
        provider=eff_prov,
        api_key=eff_key,
        model=eff_model,
    )
    return answer, session, meta


# ==============================================================================
# Mode 8: Government Policy Check
# ==============================================================================

def run_government_check(
    doc_path: str,
    public_paths: list[str],
    private_paths: list[str],
    *,
    output_language: str = "match_document",
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    **kwargs,
) -> tuple[dict, str, str, dict]:
    if not public_paths or not private_paths:
        raise ValueError("Both public_policies and private_policies are required")

    eff_prov, eff_key, eff_model = resolve_credentials(
        provider=provider,
        api_key=api_key,
        model=model,
        **kwargs,
    )
    session = f"gov_{abs(hash(doc_path)) % 100000}"

    if eff_prov == "qwen":
        _ensure_imports()
        from government_check import run_government_check as local_gov_check

        with gpu_inference_lock():
            data, report, meta = local_gov_check(doc_path, public_paths, private_paths)
        return data, report, session, _merge_meta({**meta, "provider": "qwen", "model": eff_model})

    data, report, meta = chat_government_check(
        doc_path,
        public_paths,
        private_paths,
        output_language=output_language,
        provider=eff_prov,
        api_key=eff_key,
        model=eff_model,
    )
    return data, report, session, meta


# ==============================================================================
# Mode 9: Custom Image / PDF + Dynamic Prompt
# ==============================================================================

def run_custom_image(
    file_path: str,
    user_prompt: str,
    *,
    system_prompt: str | None = None,
    page_by_page: bool | None = None,
    session_id: str | None = None,
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    **kwargs,
) -> tuple[str, str, dict]:
    if not user_prompt.strip():
        raise ValueError("user_prompt is required")

    eff_prov, eff_key, eff_model = resolve_credentials(
        provider=provider,
        api_key=api_key,
        model=model,
        **kwargs,
    )
    session = session_id or f"custom_{abs(hash(file_path)) % 100000}"
    is_pdf = file_path.lower().endswith(".pdf")

    if eff_prov == "qwen":
        config = _ensure_imports()
        from generation import chat
        from modalities.pdf import cleanup_pdf_temp_dir, render_pdf_pages_to_temp_pngs
        from prompts import custom_image_messages, custom_pdf_messages

        sys_text = (system_prompt or "").strip() or None
        mt = getattr(config, "CUSTOM_IMAGE_MAX_NEW_TOKENS", None)
        max_toks = int(mt) if mt is not None else int(config.MAX_NEW_TOKENS)

        if is_pdf:
            pbp = (
                bool(page_by_page)
                if page_by_page is not None
                else bool(getattr(config, "CUSTOM_IMAGE_PDF_PAGE_BY_PAGE", True))
            )
            tmpdir = None
            bar = "=" * max(int(getattr(config, "PDF_PAGE_SEPARATOR_BAR_LEN", 70)), 3)
            try:
                tmpdir, page_paths = render_pdf_pages_to_temp_pngs(
                    file_path,
                    max_pages=config.PDF_MAX_PAGES,
                    zoom=config.PDF_RENDER_ZOOM,
                )
                total = len(page_paths)
                if not total:
                    raise ValueError(f"PDF has no pages: {file_path}")

                with gpu_inference_lock():
                    if pbp:
                        chunks: list[str] = []
                        for i, pth in enumerate(page_paths, start=1):
                            page_task = f"(صفحة {i} من {total})\n\n{user_prompt}" if total > 1 else user_prompt
                            msgs = custom_image_messages(pth, page_task, system_prompt=sys_text)
                            part = chat(msgs, f"{session}_p{i}", enable_thinking=False, max_new_tokens=max_toks, strip_answer=True)
                            chunks.append(f"\n{bar}\nPAGE {i}\n{bar}\n\n{part}" if total > 1 else part)
                        answer = "".join(chunks)
                    else:
                        msgs = custom_pdf_messages(page_paths, user_prompt, system_prompt=sys_text)
                        answer = chat(msgs, session, enable_thinking=False, max_new_tokens=max_toks, strip_answer=True)
            finally:
                cleanup_pdf_temp_dir(tmpdir)
            return answer, session, _merge_meta({"pages": total, "page_by_page": pbp, "type": "pdf", "provider": "qwen", "model": eff_model})

        messages = custom_image_messages(file_path, user_prompt, system_prompt=sys_text)
        with gpu_inference_lock():
            answer = chat(messages, session, enable_thinking=False, max_new_tokens=max_toks, strip_answer=True)
        return answer, session, _merge_meta({"type": "image", "provider": "qwen", "model": eff_model})

    if is_pdf:
        answer, meta = chat_pdf(
            file_path,
            user_text=user_prompt,
            system_prompt=system_prompt,
            page_by_page=bool(page_by_page),
            provider=eff_prov,
            api_key=eff_key,
            model=eff_model,
        )
        return answer, session, meta

    answer, meta = chat_image(
        file_path,
        prompt=user_prompt,
        system_prompt=system_prompt,
        provider=eff_prov,
        api_key=eff_key,
        model=eff_model,
    )
    return answer, session, meta
