from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import modes, openai_compat
from app.bridge import check_qwen_available, get_device_info
from app.config import settings


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.ensure_dirs()
    yield


app = FastAPI(
    title=settings.app_name,
    description=(
        "FastAPI service for Multimodal Assistant modes (1–9). "
        "Supports Google Gemini, Anthropic Claude, OpenAI, and Local Qwen. "
        "All file inputs use multipart/form-data, and JSON chat is available at /chat."
    ),
    version="2.0.0",
    debug=settings.debug,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(modes.router)
app.include_router(openai_compat.router)


@app.get("/", tags=["root"])
def root() -> dict:
    return {
        "service": settings.app_name,
        "docs": "/docs",
        "modes": "/modes",
        "providers": "/providers",
        "status": "/modes/status",
        "health": "/health",
        "chat": "/chat",
        "openai_compatible": "/v1/chat/completions",
        "models": "/v1/models",
        "sessions": "/v1/chat/sessions",
    }


@app.get("/health", tags=["health"])
def health() -> dict:
    ok, err = check_qwen_available()
    device = get_device_info()
    gpu_ok = device["cuda_available"] or not settings.require_cuda
    return {
        "status": "ok" if (ok and gpu_ok) or settings.gemini_api_key or settings.get_effective_claude_key() or settings.openai_api_key else "degraded",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "default_provider": settings.default_provider,
        "providers_configured": {
            "gemini": bool(settings.gemini_api_key),
            "claude": bool(settings.get_effective_claude_key()),
            "openai": bool(settings.openai_api_key),
            "qwen": ok,
        },
        "qwen_available": ok,
        "qwen_error": err,
        "require_cuda": settings.require_cuda,
        "device": device,
    }
