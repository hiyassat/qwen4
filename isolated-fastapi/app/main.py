import logging
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import agent, audit, evaluator, ftp, memory
from app.config import settings
from app.ftp.server import ftp_server_manager

logger = logging.getLogger(__name__)


def _prewarm_qwen_background() -> None:
    if not settings.evaluator_prewarm_qwen or not settings.qwen_enabled:
        return

    def _run() -> None:
        from app.evaluator.qwen_bridge import prewarm_qwen

        ok, err = prewarm_qwen()
        if ok:
            logger.info("Qwen model prewarmed")
        else:
            logger.warning("Qwen prewarm skipped: %s", err)

    threading.Thread(target=_run, name="qwen-prewarm", daemon=True).start()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.ensure_dirs()
    ftp_server_manager.start()
    _prewarm_qwen_background()
    yield
    ftp_server_manager.stop()


app = FastAPI(
    title=settings.app_name,
    description=(
        "نظام الحوكمة والوكلاء الأذكياء — Agentic AI framework with ReAct loop, "
        "memory, sandboxed tools, FTP, reflection, HITL approvals, and audit logs."
    ),
    version="2.2.0",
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

app.include_router(agent.router)
app.include_router(memory.router)
app.include_router(audit.router)
app.include_router(ftp.router)
app.include_router(evaluator.router)


@app.get("/", tags=["root"])
def root() -> dict:
    return {
        "service": settings.app_name,
        "docs": "/docs",
        "architecture": {
            "orchestrator": "/agent/run",
            "memory": "/memory/sessions/{session_id}",
            "tools": "/agent/tools",
            "ftp": "/ftp/status",
            "evaluator": "/evaluator/run",
            "audit": "/audit/logs",
        },
        "react_loop": "Reasoning → Action → Observation → Reflection",
    }


@app.get("/health", tags=["health"])
def health() -> dict:
    from app.agent.llm import llm_client
    from app.evaluator.qwen_bridge import check_qwen_available

    qwen_ok, qwen_err = check_qwen_available()
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "llm": {
            "provider": llm_client.provider,
            "model": settings.qwen_model_name if llm_client.provider == "qwen" else settings.llm_model,
            "qwen_available": qwen_ok,
            "qwen_error": qwen_err,
        },
        "sandbox_root": str(settings.sandbox_root),
        "ftp": ftp_server_manager.status(),
        "evaluator": "/evaluator/status",
    }
