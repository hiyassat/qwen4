from fastapi import APIRouter

from app.agent.memory import long_term_memory, short_term_memory
from app.agent.models import MemoryEntry, MemorySearchRequest

router = APIRouter(prefix="/memory", tags=["memory"])


@router.get("/sessions/{session_id}")
def get_session_context(session_id: str) -> dict:
    return short_term_memory.get_context(session_id)


@router.post("/search", response_model=list[MemoryEntry])
def search_long_term(payload: MemorySearchRequest, session_id: str | None = None) -> list[MemoryEntry]:
    return long_term_memory.search(payload.query, limit=payload.limit, session_id=session_id)
