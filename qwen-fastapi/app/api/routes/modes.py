import asyncio
import importlib
from typing import Any, Union

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile

from app.bridge import check_qwen_available, get_device_info
from app.config import settings
from app.models import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    GovCheckResponse,
    ModeInfo,
    ModeResponse,
    ProviderStatus,
    ProviderTestRequest,
    ProviderTestResponse,
)
from app.uploads import cleanup_paths, is_upload_file, save_upload, save_uploads

router = APIRouter(tags=["modes"])

MODE_CATALOG: list[ModeInfo] = [
    ModeInfo(
        mode="all",
        label="Unified Multimodal (All-in-One)",
        endpoint="/all",
        fields={
            "file": "Optional — any file (image, audio, PDF, video, document)",
            "message": "Optional — prompt, text, or question",
            "mode": "Optional — auto (default) or 1-9",
            "provider": "Optional — gemini | claude | openai | qwen",
            "api_key": "Optional — API key override",
            "model": "Optional — model override",
        },
    ),
    ModeInfo(
        mode="1",
        label="Text chat",
        endpoint="/modes/1/text",
        fields={
            "message": "Required — user message",
            "session_id": "Optional session id",
            "provider": "Optional: gemini | claude | openai | qwen (or header X-Provider)",
            "api_key": "Optional API key override (or header X-API-Key / X-Gemini-API-Key / X-Claude-API-Key)",
            "model": "Optional model override (or header X-Model)",
        },
    ),
    ModeInfo(
        mode="2",
        label="Microphone input (upload audio)",
        endpoint="/modes/2/microphone",
        fields={
            "audio": "Required — recorded audio file (.wav, .mp3, …)",
            "session_id": "Optional session id",
            "provider": "Optional: gemini | claude | openai | qwen",
            "api_key": "Optional API key",
            "model": "Optional model",
        },
    ),
    ModeInfo(
        mode="3",
        label="Audio file",
        endpoint="/modes/3/audio",
        fields={
            "audio": "Required — audio file",
            "session_id": "Optional session id",
            "provider": "Optional: gemini | claude | openai | qwen",
            "api_key": "Optional API key",
            "model": "Optional model",
        },
    ),
    ModeInfo(
        mode="4",
        label="Image analysis (Vision / OCR)",
        endpoint="/modes/4/image",
        fields={
            "image": "Required — image file (.png, .jpg, …)",
            "session_id": "Optional session id",
            "provider": "Optional: gemini | claude | openai | qwen",
            "api_key": "Optional API key",
            "model": "Optional model",
        },
    ),
    ModeInfo(
        mode="5",
        label="Audio + image + transcript + text",
        endpoint="/modes/5/combined",
        fields={
            "audio": "Optional audio file",
            "image": "Optional image file",
            "transcript": "Optional inline transcript text",
            "transcript_file": "Optional transcript .txt upload",
            "user_text": "Required if no audio/image — instruction / question",
            "session_id": "Optional session id",
            "provider": "Optional: gemini | claude | openai | qwen",
            "api_key": "Optional API key",
            "model": "Optional model",
        },
    ),
    ModeInfo(
        mode="6",
        label="PDF → page images → OCR / Extraction",
        endpoint="/modes/6/pdf",
        fields={
            "pdf": "Required — PDF file",
            "user_text": "Optional OCR instruction (default layout OCR rules)",
            "page_by_page": "Optional: true|false (force page-by-page vision)",
            "session_id": "Optional session id",
            "provider": "Optional: gemini | claude | openai | qwen",
            "api_key": "Optional API key",
            "model": "Optional model",
        },
    ),
    ModeInfo(
        mode="7",
        label="Video file (frames) → Vision analysis",
        endpoint="/modes/7/video",
        fields={
            "video": "Required — video file (.mp4, …)",
            "user_text": "Optional instruction",
            "session_id": "Optional session id",
            "provider": "Optional: gemini | claude | openai | qwen",
            "api_key": "Optional API key",
            "model": "Optional model",
        },
    ),
    ModeInfo(
        mode="8",
        label="Government policy check",
        endpoint="/modes/8/government-check",
        fields={
            "document": "Required — document to verify (.pdf, .txt, .docx)",
            "public_policies": "Required list — public policy files",
            "private_policies": "Required list — private policy files",
            "output_language": "Optional: match_document | ar | en",
            "provider": "Optional: gemini | claude | openai | qwen",
            "api_key": "Optional API key",
            "model": "Optional model",
        },
    ),
    ModeInfo(
        mode="9",
        label="Custom image/PDF + your prompt",
        endpoint="/modes/9/custom",
        fields={
            "file": "Required — image or PDF",
            "user_prompt": "Required unless prompt_file is sent",
            "prompt_file": "Optional .txt prompt file",
            "system_prompt": "Optional system role text",
            "page_by_page": "Optional bool for PDF: true|false",
            "session_id": "Optional session id",
            "provider": "Optional: gemini | claude | openai | qwen",
            "api_key": "Optional API key",
            "model": "Optional model",
        },
    ),
]


def _modes_service():
    return importlib.import_module("app.services.modes_service")


async def _run_sync(fn, *args, **kwargs):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, lambda: fn(*args, **kwargs))


def _mode_label(mode: str) -> str:
    for m in MODE_CATALOG:
        if m.mode == mode:
            return m.label
    return mode


def _provider_args(
    provider: str = "",
    api_key: str = "",
    model: str = "",
    x_provider: str | None = None,
    x_api_key: str | None = None,
    x_gemini_key: str | None = None,
    x_claude_key: str | None = None,
    x_openai_key: str | None = None,
    x_model: str | None = None,
) -> dict:
    return {
        "provider": provider.strip() or None,
        "api_key": api_key.strip() or None,
        "model": model.strip() or None,
        "header_provider": x_provider,
        "header_key": x_api_key,
        "header_gemini_key": x_gemini_key,
        "header_claude_key": x_claude_key,
        "header_openai_key": x_openai_key,
        "header_model": x_model,
    }


def _categorize_file_type(filename: str) -> str:
    name = filename.lower()
    if name.endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff")):
        return "image"
    if name.endswith((".mp3", ".wav", ".ogg", ".m4a", ".aac", ".flac", ".wma")):
        return "audio"
    if name.endswith(".pdf"):
        return "pdf"
    if name.endswith((".mp4", ".avi", ".mov", ".mkv", ".webm")):
        return "video"
    if name.endswith((".doc", ".docx", ".txt")):
        return "document"
    return "unknown"


# ==============================================================================
# Providers & Catalog Endpoints
# ==============================================================================

@router.get("/modes", response_model=list[ModeInfo], tags=["⚙️ System & Providers"])
def list_modes() -> list[ModeInfo]:
    return MODE_CATALOG


@router.get("/providers", response_model=list[ProviderStatus], tags=["⚙️ System & Providers"])
def list_providers() -> list[ProviderStatus]:
    qwen_ok, _ = check_qwen_available()
    return [
        ProviderStatus(
            name="qwen",
            configured=qwen_ok,
            default_model="Qwen4-35B-A3B",
            description="Qwen4-35B-A3B multimodal MoE (1M context; AutoModelForMultimodalLM / Ollama / vLLM)",
        ),
        ProviderStatus(
            name="gemini",
            configured=bool(settings.gemini_api_key),
            default_model=settings.gemini_model,
            description="Google Gemini (gemini-2.5-flash, gemini-1.5-pro, native audio, PDF, vision)",
        ),
        ProviderStatus(
            name="claude",
            configured=bool(settings.get_effective_claude_key()),
            default_model=settings.claude_model,
            description="Anthropic Claude (claude-3-5-sonnet, native PDF documents, vision, text)",
        ),
        ProviderStatus(
            name="openai",
            configured=bool(settings.openai_api_key),
            default_model=settings.openai_model,
            description="OpenAI (gpt-4o, whisper audio transcription, vision, text)",
        ),
    ]


@router.post("/providers/test", response_model=ProviderTestResponse, tags=["⚙️ System & Providers"])
def test_provider(req: ProviderTestRequest) -> ProviderTestResponse:
    from app.services.llm_provider import test_provider_connection
    try:
        res = test_provider_connection(req.provider, req.api_key, req.model)
        return ProviderTestResponse(
            status=res["status"],
            provider=res["provider"],
            model=res["model"],
            reply=res["reply"],
            elapsed_seconds=res.get("elapsed_seconds"),
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/modes/status", tags=["⚙️ System & Providers"])
def modes_status() -> dict[str, Any]:
    ok, err = check_qwen_available()
    device = get_device_info()
    return {
        "qwen_available": ok,
        "qwen_error": err,
        "require_cuda": settings.require_cuda,
        "default_provider": settings.default_provider,
        "providers": {
            "qwen": {"configured": ok, "device": device},
            "gemini": {"configured": bool(settings.gemini_api_key), "model": settings.gemini_model},
            "claude": {"configured": bool(settings.get_effective_claude_key()), "model": settings.claude_model},
            "openai": {"configured": bool(settings.openai_api_key), "model": settings.openai_model},
        },
        "device": device,
        "modes": [m.model_dump() for m in MODE_CATALOG],
        "content_type": "multipart/form-data",
        "docs": "/docs",
    }


# ==============================================================================
# JSON Chat Endpoint
# ==============================================================================

@router.post("/chat", response_model=ChatResponse, tags=["💬 Text Chat & Multi-Turn History"])
async def chat_json(
    req: ChatRequest,
    x_provider: str | None = Header(default=None, alias="X-Provider"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_gemini_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
    x_claude_key: str | None = Header(default=None, alias="X-Claude-API-Key"),
    x_openai_key: str | None = Header(default=None, alias="X-OpenAI-API-Key"),
    x_model: str | None = Header(default=None, alias="X-Model"),
) -> ChatResponse:
    has_message = bool(req.message and req.message.strip())
    has_messages = bool(req.messages)
    if not has_message and not has_messages:
        raise HTTPException(status_code=400, detail="User message or messages list cannot be empty")
    prov_args = _provider_args(
        provider=req.provider or "",
        api_key=req.api_key or "",
        model=req.model or "",
        x_provider=x_provider,
        x_api_key=x_api_key,
        x_gemini_key=x_gemini_key,
        x_claude_key=x_claude_key,
        x_openai_key=x_openai_key,
        x_model=x_model,
    )
    svc = _modes_service()
    conv_msgs = [{"role": m.role, "content": m.content} for m in req.messages] if req.messages else None
    try:
        answer, session, meta = await _run_sync(
            svc.run_text_chat,
            message=req.message,
            session_id=req.session_id,
            messages=conv_msgs,
            system_prompt=req.system_prompt,
            clear_history=req.clear_history,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            min_p=req.min_p,
            presence_penalty=req.presence_penalty,
            max_tokens=req.max_tokens,
            reasoning_effort=req.reasoning_effort,
            preserve_thinking=req.preserve_thinking,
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

    history_objs = [
        ChatMessage(role=h["role"], content=h["content"])
        for h in meta.get("history", [])
    ]
    return ChatResponse(
        mode="1",
        label=_mode_label("1"),
        answer=answer,
        session_id=session,
        provider=meta.get("provider", req.provider or "qwen"),
        model=meta.get("model", req.model or "default"),
        history=history_objs,
        meta=meta,
    )


# ==============================================================================
# Unified Multipart All-in-One Endpoint (/all, /multimodal, /process)
# ==============================================================================

@router.post("/all", response_model=ModeResponse, include_in_schema=False)
@router.post("/multimodal", response_model=ModeResponse, include_in_schema=False)
@router.post("/process", response_model=ModeResponse, include_in_schema=False)
async def process_all_unified(
    message: str = Form(default="", description="Prompt, question, or text instruction"),
    mode: str = Form(default="", description="Optional: leave blank for automatic detection or specify 1-9"),
    system_prompt: str = Form(default="", description="Optional system prompt"),
    page_by_page: str = Form(default="", description="true|false for PDF"),
    session_id: str = Form(default=""),
    provider: str = Form(default=""),
    api_key: str = Form(default=""),
    model: str = Form(default=""),
    # General file upload (safely handles empty strings from Swagger UI)
    file: Union[UploadFile, str, None] = File(default=None, description="Primary file (image, audio, PDF, video, document)"),
    files: Union[list[Union[UploadFile, str]], str, None] = File(default=None, description="Additional files if uploading multiple"),
    # Specific file uploads
    image: Union[UploadFile, str, None] = File(default=None),
    audio: Union[UploadFile, str, None] = File(default=None),
    pdf: Union[UploadFile, str, None] = File(default=None),
    video: Union[UploadFile, str, None] = File(default=None),
    document: Union[UploadFile, str, None] = File(default=None),
    public_policies: Union[list[Union[UploadFile, str]], str, None] = File(default=None),
    private_policies: Union[list[Union[UploadFile, str]], str, None] = File(default=None),
    # Headers
    x_provider: str | None = Header(default=None, alias="X-Provider"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_gemini_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
    x_claude_key: str | None = Header(default=None, alias="X-Claude-API-Key"),
    x_openai_key: str | None = Header(default=None, alias="X-OpenAI-API-Key"),
    x_model: str | None = Header(default=None, alias="X-Model"),
) -> ModeResponse:
    """
    Unified Endpoint: accepts any file, text, or combination of inputs.
    Automatically detects modality or accepts explicit mode (1-9).
    Safely ignores empty file inputs submitted by Swagger UI.
    """
    prov_args = _provider_args(
        provider, api_key, model,
        x_provider, x_api_key, x_gemini_key, x_claude_key, x_openai_key, x_model,
    )
    svc = _modes_service()
    saved_paths: list = []

    try:
        # Collect & save uploads (save_upload safely ignores strings / empty files)
        saved_file = await save_upload(file)
        if saved_file:
            saved_paths.append(saved_file)

        saved_extra_files = await save_uploads(files)
        saved_paths.extend(saved_extra_files)

        saved_image = await save_upload(image)
        if saved_image:
            saved_paths.append(saved_image)

        saved_audio = await save_upload(audio)
        if saved_audio:
            saved_paths.append(saved_audio)

        saved_pdf = await save_upload(pdf)
        if saved_pdf:
            saved_paths.append(saved_pdf)

        saved_video = await save_upload(video)
        if saved_video:
            saved_paths.append(saved_video)

        saved_doc = await save_upload(document)
        if saved_doc:
            saved_paths.append(saved_doc)

        saved_public_policies = await save_uploads(public_policies)
        saved_paths.extend(saved_public_policies)

        saved_private_policies = await save_uploads(private_policies)
        saved_paths.extend(saved_private_policies)

        # Categorize primary input files
        effective_image = saved_image
        effective_audio = saved_audio
        effective_pdf = saved_pdf
        effective_video = saved_video
        effective_doc = saved_doc

        all_input_files = ([saved_file] if saved_file else []) + saved_extra_files
        for sf in all_input_files:
            ft = _categorize_file_type(sf.name)
            if ft == "image" and not effective_image:
                effective_image = sf
            elif ft == "audio" and not effective_audio:
                effective_audio = sf
            elif ft == "pdf" and not effective_pdf:
                effective_pdf = sf
            elif ft == "video" and not effective_video:
                effective_video = sf
            elif ft in ("document", "unknown") and not effective_doc:
                effective_doc = sf

        req_mode = (mode or "").strip().lower()
        pbp = page_by_page.strip().lower() in ("1", "true", "yes", "on")

        # Routing decision
        if req_mode in ("8", "gov", "policy", "government-check") or (
            effective_doc and (saved_public_policies or saved_private_policies)
        ):
            target_doc = effective_doc or effective_pdf
            if not target_doc or not saved_public_policies or not saved_private_policies:
                raise ValueError("Government policy check requires document, public_policies, and private_policies.")
            data, report, session, meta = await _run_sync(
                svc.run_government_check,
                str(target_doc),
                [str(p) for p in saved_public_policies],
                [str(p) for p in saved_private_policies],
                **prov_args,
            )
            return GovCheckResponse(
                mode="8",
                label=_mode_label("8"),
                answer=report,
                report=report,
                result=data,
                session_id=session,
                meta={**meta, "unified_route": "/all"},
            )

        elif req_mode in ("7", "video") or effective_video:
            target_vid = effective_video or saved_file
            if not target_vid:
                raise ValueError("No video file uploaded.")
            answer, session, meta = await _run_sync(
                svc.run_video, str(target_vid), message or None, session_id or None, **prov_args
            )
            return ModeResponse(mode="7", label=_mode_label("7"), answer=answer, session_id=session, meta={**meta, "unified_route": "/all"})

        elif req_mode in ("5", "combined", "combo") or (effective_audio and effective_image):
            answer, session, meta = await _run_sync(
                svc.run_combined,
                audio_path=str(effective_audio) if effective_audio else None,
                image_path=str(effective_image) if effective_image else None,
                transcript=None,
                user_text=message,
                session_id=session_id or None,
                **prov_args,
            )
            return ModeResponse(mode="5", label=_mode_label("5"), answer=answer, session_id=session, meta={**meta, "unified_route": "/all"})

        elif req_mode in ("6", "pdf_ocr") or (effective_pdf and not message.strip() and req_mode not in ("9", "custom")):
            target_pdf = effective_pdf or saved_file
            if not target_pdf:
                raise ValueError("No PDF file uploaded.")
            answer, session, meta = await _run_sync(
                svc.run_pdf_ocr, str(target_pdf), message or None, session_id or None, page_by_page=pbp, **prov_args
            )
            return ModeResponse(mode="6", label=_mode_label("6"), answer=answer, session_id=session, meta={**meta, "unified_route": "/all"})

        elif req_mode in ("9", "custom") or (effective_pdf and message.strip()):
            target_file = effective_pdf or effective_image or saved_file
            if not target_file:
                raise ValueError("No image or PDF file provided for custom prompt.")
            answer, session, meta = await _run_sync(
                svc.run_custom_image,
                str(target_file),
                message,
                system_prompt=system_prompt or None,
                page_by_page=pbp,
                session_id=session_id or None,
                **prov_args,
            )
            return ModeResponse(mode="9", label=_mode_label("9"), answer=answer, session_id=session, meta={**meta, "unified_route": "/all"})

        elif req_mode in ("4", "image", "ocr") or (effective_image and not message.strip()):
            target_img = effective_image or saved_file
            if not target_img:
                raise ValueError("No image file uploaded.")
            answer, session, meta = await _run_sync(
                svc.run_image_ocr, str(target_img), session_id or None, **prov_args
            )
            return ModeResponse(mode="4", label=_mode_label("4"), answer=answer, session_id=session, meta={**meta, "unified_route": "/all"})

        elif req_mode in ("2", "3", "audio", "mic", "microphone") or effective_audio:
            target_aud = effective_audio or saved_file
            if not target_aud:
                raise ValueError("No audio file uploaded.")
            answer, session, meta = await _run_sync(
                svc.run_audio_file, str(target_aud), session_id or None, prompt=message or None, **prov_args
            )
            return ModeResponse(mode="3", label=_mode_label("3"), answer=answer, session_id=session, meta={**meta, "unified_route": "/all"})

        elif req_mode in ("1", "text") or (message.strip() and not saved_paths):
            if not message.strip():
                raise ValueError("Please provide a text message or prompt.")
            answer, session, meta = await _run_sync(
                svc.run_text_chat, message, session_id or None, system_prompt=system_prompt or None, **prov_args
            )
            return ModeResponse(mode="1", label=_mode_label("1"), answer=answer, session_id=session, meta={**meta, "unified_route": "/all"})

        else:
            raise ValueError(
                "Could not determine modality. Please provide a message, a file (image, audio, PDF, video), or specify mode=1..9."
            )

    except ValueError as exc:
        cleanup_paths(*saved_paths)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        cleanup_paths(*saved_paths)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except HTTPException:
        cleanup_paths(*saved_paths)
        raise
    except Exception as exc:
        cleanup_paths(*saved_paths)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        cleanup_paths(*saved_paths)


# ==============================================================================
# Multipart Mode Endpoints (1 to 9)
# ==============================================================================

@router.post("/modes/1/text", response_model=ModeResponse, tags=["💬 Text Chat & Multi-Turn History"])
async def mode_text(
    message: str = Form(..., description="User message"),
    session_id: str = Form(default=""),
    provider: str = Form(default=""),
    api_key: str = Form(default=""),
    model: str = Form(default=""),
    x_provider: str | None = Header(default=None, alias="X-Provider"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_gemini_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
    x_claude_key: str | None = Header(default=None, alias="X-Claude-API-Key"),
    x_openai_key: str | None = Header(default=None, alias="X-OpenAI-API-Key"),
    x_model: str | None = Header(default=None, alias="X-Model"),
) -> ModeResponse:
    if not (message and message.strip()):
        raise HTTPException(status_code=400, detail="User message cannot be empty")
    prov_args = _provider_args(
        provider, api_key, model,
        x_provider, x_api_key, x_gemini_key, x_claude_key, x_openai_key, x_model,
    )
    svc = _modes_service()
    try:
        answer, session, meta = await _run_sync(
            svc.run_text_chat, message, session_id or None, **prov_args
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return ModeResponse(mode="1", label=_mode_label("1"), answer=answer, session_id=session, meta=meta)


@router.post("/modes/2/microphone", response_model=ModeResponse, tags=["🎙️ Audio Transcription & Analysis"])
async def mode_microphone(
    audio: Union[UploadFile, str, None] = File(default=None, description="Recorded audio (substitute for live mic)"),
    session_id: str = Form(default=""),
    provider: str = Form(default=""),
    api_key: str = Form(default=""),
    model: str = Form(default=""),
    x_provider: str | None = Header(default=None, alias="X-Provider"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_gemini_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
    x_claude_key: str | None = Header(default=None, alias="X-Claude-API-Key"),
    x_openai_key: str | None = Header(default=None, alias="X-OpenAI-API-Key"),
    x_model: str | None = Header(default=None, alias="X-Model"),
) -> ModeResponse:
    path = await save_upload(audio)
    if not path:
        raise HTTPException(status_code=400, detail="Audio file is required")
    prov_args = _provider_args(
        provider, api_key, model,
        x_provider, x_api_key, x_gemini_key, x_claude_key, x_openai_key, x_model,
    )
    svc = _modes_service()
    try:
        answer, session, meta = await _run_sync(
            svc.run_audio_file, str(path), session_id or None, **prov_args
        )
    except ValueError as exc:
        cleanup_paths(path)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        cleanup_paths(path)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except HTTPException:
        cleanup_paths(path)
        raise
    except Exception as exc:
        cleanup_paths(path)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        cleanup_paths(path)
    return ModeResponse(mode="2", label=_mode_label("2"), answer=answer, session_id=session, meta=meta)


@router.post("/audio/transcribe", response_model=ModeResponse, tags=["🎙️ Audio Transcription & Analysis"])
@router.post("/modes/3/audio", response_model=ModeResponse, tags=["🎙️ Audio Transcription & Analysis"])
async def mode_audio(
    audio: Union[UploadFile, str, None] = File(default=None, description="Audio file (.mp3, .wav, .m4a, .ogg)"),
    prompt: str = Form(default="", description="Optional transcription or summary instruction"),
    session_id: str = Form(default=""),
    provider: str = Form(default=""),
    api_key: str = Form(default=""),
    model: str = Form(default=""),
    x_provider: str | None = Header(default=None, alias="X-Provider"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_gemini_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
    x_claude_key: str | None = Header(default=None, alias="X-Claude-API-Key"),
    x_openai_key: str | None = Header(default=None, alias="X-OpenAI-API-Key"),
    x_model: str | None = Header(default=None, alias="X-Model"),
) -> ModeResponse:
    path = await save_upload(audio)
    if not path:
        raise HTTPException(status_code=400, detail="Audio file is required")
    prov_args = _provider_args(
        provider, api_key, model,
        x_provider, x_api_key, x_gemini_key, x_claude_key, x_openai_key, x_model,
    )
    svc = _modes_service()
    try:
        answer, session, meta = await _run_sync(
            svc.run_audio_file, str(path), session_id or None, prompt=prompt or None, **prov_args
        )
    except ValueError as exc:
        cleanup_paths(path)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        cleanup_paths(path)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except HTTPException:
        cleanup_paths(path)
        raise
    except Exception as exc:
        cleanup_paths(path)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        cleanup_paths(path)
    return ModeResponse(mode="3", label=_mode_label("3"), answer=answer, session_id=session, meta=meta)


@router.post("/vision/image", response_model=ModeResponse, tags=["🖼️ Vision & Image Analysis (OCR)"])
@router.post("/modes/4/image", response_model=ModeResponse, tags=["🖼️ Vision & Image Analysis (OCR)"])
async def mode_image(
    image: Union[UploadFile, str, None] = File(default=None, description="Image file (.png, .jpg, .webp)"),
    prompt: str = Form(default="", description="Question or OCR instruction for this image"),
    system_prompt: str = Form(default="", description="Optional system persona"),
    session_id: str = Form(default=""),
    provider: str = Form(default=""),
    api_key: str = Form(default=""),
    model: str = Form(default=""),
    x_provider: str | None = Header(default=None, alias="X-Provider"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_gemini_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
    x_claude_key: str | None = Header(default=None, alias="X-Claude-API-Key"),
    x_openai_key: str | None = Header(default=None, alias="X-OpenAI-API-Key"),
    x_model: str | None = Header(default=None, alias="X-Model"),
) -> ModeResponse:
    path = await save_upload(image)
    if not path:
        raise HTTPException(status_code=400, detail="Image file is required")
    prov_args = _provider_args(
        provider, api_key, model,
        x_provider, x_api_key, x_gemini_key, x_claude_key, x_openai_key, x_model,
    )
    svc = _modes_service()
    try:
        answer, session, meta = await _run_sync(
            svc.run_image_ocr, str(path), session_id or None, prompt=prompt or None, system_prompt=system_prompt or None, **prov_args
        )
    except ValueError as exc:
        cleanup_paths(path)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        cleanup_paths(path)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except HTTPException:
        cleanup_paths(path)
        raise
    except Exception as exc:
        cleanup_paths(path)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        cleanup_paths(path)
    return ModeResponse(mode="4", label=_mode_label("4"), answer=answer, session_id=session, meta=meta)


@router.post("/multimodal/combo", response_model=ModeResponse, tags=["🔀 Combined Multimodal"])
@router.post("/modes/5/combined", response_model=ModeResponse, tags=["🔀 Combined Multimodal"])
async def mode_combined(
    user_text: str = Form(default="", description="Instruction / question"),
    transcript: str = Form(default="", description="Inline transcript text"),
    session_id: str = Form(default=""),
    provider: str = Form(default=""),
    api_key: str = Form(default=""),
    model: str = Form(default=""),
    audio: Union[UploadFile, str, None] = File(default=None),
    image: Union[UploadFile, str, None] = File(default=None),
    transcript_file: Union[UploadFile, str, None] = File(default=None),
    x_provider: str | None = Header(default=None, alias="X-Provider"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_gemini_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
    x_claude_key: str | None = Header(default=None, alias="X-Claude-API-Key"),
    x_openai_key: str | None = Header(default=None, alias="X-OpenAI-API-Key"),
    x_model: str | None = Header(default=None, alias="X-Model"),
) -> ModeResponse:
    paths: list = []
    try:
        audio_path = await save_upload(audio)
        if audio_path:
            paths.append(audio_path)

        image_path = await save_upload(image)
        if image_path:
            paths.append(image_path)

        transcript_text = transcript.strip() or None
        if is_upload_file(transcript_file):
            raw = await transcript_file.read()
            transcript_text = raw.decode("utf-8", errors="replace").strip() or transcript_text

        if not audio_path and not image_path and not transcript_text and not user_text.strip():
            raise ValueError("Provide at least one input: user_text, audio, image, or transcript")

        prov_args = _provider_args(
            provider, api_key, model,
            x_provider, x_api_key, x_gemini_key, x_claude_key, x_openai_key, x_model,
        )
        svc = _modes_service()
        answer, session, meta = await _run_sync(
            svc.run_combined,
            audio_path=str(audio_path) if audio_path else None,
            image_path=str(image_path) if image_path else None,
            transcript=transcript_text,
            user_text=user_text,
            session_id=session_id or None,
            **prov_args,
        )
    except ValueError as exc:
        cleanup_paths(*paths)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        cleanup_paths(*paths)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except HTTPException:
        cleanup_paths(*paths)
        raise
    except Exception as exc:
        cleanup_paths(*paths)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        cleanup_paths(*paths)
    return ModeResponse(mode="5", label=_mode_label("5"), answer=answer, session_id=session, meta=meta)


@router.post("/pdf/extract", response_model=ModeResponse, tags=["📄 PDF Extraction & OCR"])
@router.post("/modes/6/pdf", response_model=ModeResponse, tags=["📄 PDF Extraction & OCR"])
async def mode_pdf(
    pdf: Union[UploadFile, str, None] = File(default=None, description="PDF file to extract / OCR"),
    user_text: str = Form(default="", description="Specific extraction instructions or prompt"),
    system_prompt: str = Form(default="", description="Optional system persona or rules"),
    page_by_page: str = Form(default="", description="true|false for PDF"),
    session_id: str = Form(default=""),
    provider: str = Form(default="", description="gemini | claude | openai | qwen (Gemini recommended for fast multi-page PDFs)"),
    api_key: str = Form(default="", description="Optional API Key for Gemini / Claude / OpenAI"),
    model: str = Form(default="", description="Optional model override"),
    x_provider: str | None = Header(default=None, alias="X-Provider"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_gemini_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
    x_claude_key: str | None = Header(default=None, alias="X-Claude-API-Key"),
    x_openai_key: str | None = Header(default=None, alias="X-OpenAI-API-Key"),
    x_model: str | None = Header(default=None, alias="X-Model"),
) -> ModeResponse:
    path = await save_upload(pdf)
    if not path:
        raise HTTPException(status_code=400, detail="PDF file is required")
    pbp = page_by_page.strip().lower() in ("1", "true", "yes", "on")
    prov_args = _provider_args(
        provider, api_key, model,
        x_provider, x_api_key, x_gemini_key, x_claude_key, x_openai_key, x_model,
    )
    svc = _modes_service()
    try:
        answer, session, meta = await _run_sync(
            svc.run_pdf_ocr,
            str(path),
            user_text or None,
            session_id or None,
            page_by_page=pbp,
            system_prompt=system_prompt or None,
            **prov_args,
        )
    except ValueError as exc:
        cleanup_paths(path)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        cleanup_paths(path)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except HTTPException:
        cleanup_paths(path)
        raise
    except Exception as exc:
        cleanup_paths(path)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        cleanup_paths(path)
    return ModeResponse(mode="6", label=_mode_label("6"), answer=answer, session_id=session, meta=meta)


@router.post("/video/analyze", response_model=ModeResponse, tags=["🎬 Video Understanding & Analysis"])
@router.post("/modes/7/video", response_model=ModeResponse, tags=["🎬 Video Understanding & Analysis"])
async def mode_video(
    video: Union[UploadFile, str, None] = File(default=None),
    user_text: str = Form(default=""),
    session_id: str = Form(default=""),
    provider: str = Form(default=""),
    api_key: str = Form(default=""),
    model: str = Form(default=""),
    x_provider: str | None = Header(default=None, alias="X-Provider"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_gemini_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
    x_claude_key: str | None = Header(default=None, alias="X-Claude-API-Key"),
    x_openai_key: str | None = Header(default=None, alias="X-OpenAI-API-Key"),
    x_model: str | None = Header(default=None, alias="X-Model"),
) -> ModeResponse:
    path = await save_upload(video)
    if not path:
        raise HTTPException(status_code=400, detail="Video file is required")
    prov_args = _provider_args(
        provider, api_key, model,
        x_provider, x_api_key, x_gemini_key, x_claude_key, x_openai_key, x_model,
    )
    svc = _modes_service()
    try:
        answer, session, meta = await _run_sync(
            svc.run_video, str(path), user_text or None, session_id or None, **prov_args
        )
    except ValueError as exc:
        cleanup_paths(path)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        cleanup_paths(path)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except HTTPException:
        cleanup_paths(path)
        raise
    except Exception as exc:
        cleanup_paths(path)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        cleanup_paths(path)
    return ModeResponse(mode="7", label=_mode_label("7"), answer=answer, session_id=session, meta=meta)


@router.post("/government/verify", response_model=GovCheckResponse, tags=["⚖️ Government Policy Verification"])
@router.post("/modes/8/government-check", response_model=GovCheckResponse, tags=["⚖️ Government Policy Verification"])
async def mode_government_check(
    document: Union[UploadFile, str, None] = File(default=None),
    public_policies: Union[list[Union[UploadFile, str]], str, None] = File(default=None, description="Public policy files (list)"),
    private_policies: Union[list[Union[UploadFile, str]], str, None] = File(default=None, description="Private policy files (list)"),
    output_language: str = Form(default="match_document"),
    provider: str = Form(default=""),
    api_key: str = Form(default=""),
    model: str = Form(default=""),
    x_provider: str | None = Header(default=None, alias="X-Provider"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_gemini_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
    x_claude_key: str | None = Header(default=None, alias="X-Claude-API-Key"),
    x_openai_key: str | None = Header(default=None, alias="X-OpenAI-API-Key"),
    x_model: str | None = Header(default=None, alias="X-Model"),
) -> GovCheckResponse:
    paths: list = []
    try:
        doc_path = await save_upload(document)
        if not doc_path:
            raise ValueError("Main document is required for government policy check")
        paths.append(doc_path)

        pub_paths = await save_uploads(public_policies)
        priv_paths = await save_uploads(private_policies)
        paths.extend(pub_paths)
        paths.extend(priv_paths)

        if not pub_paths or not priv_paths:
            raise ValueError("Both public_policies and private_policies are required")

        prov_args = _provider_args(
            provider, api_key, model,
            x_provider, x_api_key, x_gemini_key, x_claude_key, x_openai_key, x_model,
        )
        svc = _modes_service()
        data, report, session, meta = await _run_sync(
            svc.run_government_check,
            str(doc_path),
            [str(p) for p in pub_paths],
            [str(p) for p in priv_paths],
            output_language=output_language,
            **prov_args,
        )
    except ValueError as exc:
        cleanup_paths(*paths)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        cleanup_paths(*paths)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except HTTPException:
        cleanup_paths(*paths)
        raise
    except Exception as exc:
        cleanup_paths(*paths)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        cleanup_paths(*paths)
    return GovCheckResponse(
        mode="8",
        label=_mode_label("8"),
        answer=report,
        report=report,
        result=data,
        session_id=session,
        meta=meta,
    )


@router.post("/custom/analyze", response_model=ModeResponse, tags=["🎯 Custom Prompt on Document / Image"])
@router.post("/modes/9/custom", response_model=ModeResponse, tags=["🎯 Custom Prompt on Document / Image"])
async def mode_custom(
    file: Union[UploadFile, str, None] = File(default=None, description="Image or PDF"),
    user_prompt: str = Form(default=""),
    system_prompt: str = Form(default=""),
    page_by_page: str = Form(default="", description="true|false for PDF; empty = config default"),
    session_id: str = Form(default=""),
    provider: str = Form(default=""),
    api_key: str = Form(default=""),
    model: str = Form(default=""),
    prompt_file: Union[UploadFile, str, None] = File(default=None),
    x_provider: str | None = Header(default=None, alias="X-Provider"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_gemini_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
    x_claude_key: str | None = Header(default=None, alias="X-Claude-API-Key"),
    x_openai_key: str | None = Header(default=None, alias="X-OpenAI-API-Key"),
    x_model: str | None = Header(default=None, alias="X-Model"),
) -> ModeResponse:
    path = await save_upload(file)
    if not path:
        raise HTTPException(status_code=400, detail="Image or PDF file is required")
    prompt_path = None
    try:
        prompt = user_prompt.strip()
        if is_upload_file(prompt_file):
            raw = await prompt_file.read()
            prompt = raw.decode("utf-8", errors="replace").strip() or prompt
        if not prompt:
            raise ValueError("user_prompt or prompt_file is required")

        pbp: bool | None = None
        if page_by_page.strip():
            pbp = page_by_page.strip().lower() in ("1", "true", "yes", "on")

        prov_args = _provider_args(
            provider, api_key, model,
            x_provider, x_api_key, x_gemini_key, x_claude_key, x_openai_key, x_model,
        )
        svc = _modes_service()
        answer, session, meta = await _run_sync(
            svc.run_custom_image,
            str(path),
            prompt,
            system_prompt=system_prompt or None,
            page_by_page=pbp,
            session_id=session_id or None,
            **prov_args,
        )
    except ValueError as exc:
        cleanup_paths(path, prompt_path)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        cleanup_paths(path, prompt_path)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except HTTPException:
        cleanup_paths(path, prompt_path)
        raise
    except Exception as exc:
        cleanup_paths(path, prompt_path)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        cleanup_paths(path, prompt_path)
    return ModeResponse(mode="9", label=_mode_label("9"), answer=answer, session_id=session, meta=meta)
