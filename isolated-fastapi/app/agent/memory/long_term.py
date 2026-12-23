import json
import math
import re
import sqlite3
from datetime import datetime, timezone
from threading import Lock
from uuid import uuid4

from app.agent.models import MemoryEntry
from app.config import settings


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9\u0600-\u06FF]+", text.lower())


def _embed(text: str, dim: int) -> list[float]:
    """Lightweight deterministic bag-of-tokens embedding (no external model)."""
    vec = [0.0] * dim
    tokens = _tokenize(text)
    if not tokens:
        return vec
    for token in tokens:
        idx = hash(token) % dim
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class LongTermMemory:
    """Semantic memory backed by SQLite + local vector similarity."""

    def __init__(self, db_path=None) -> None:
        self.db_path = db_path or settings.memory_db_path
        self.dim = settings.vector_dim
        self._lock = Lock()
        self._init_db()

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_entries (
                    id TEXT PRIMARY KEY,
                    session_id TEXT,
                    content TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    embedding TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def store(
        self,
        content: str,
        session_id: str | None = None,
        metadata: dict | None = None,
    ) -> str:
        entry_id = str(uuid4())
        embedding = _embed(content, self.dim)
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO memory_entries (id, session_id, content, metadata, embedding, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry_id,
                        session_id,
                        content,
                        json.dumps(metadata or {}, ensure_ascii=False),
                        json.dumps(embedding),
                        created_at,
                    ),
                )
                conn.commit()
        return entry_id

    def search(self, query: str, limit: int = 5, session_id: str | None = None) -> list[MemoryEntry]:
        q_vec = _embed(query, self.dim)
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute("SELECT * FROM memory_entries ORDER BY created_at DESC LIMIT 500").fetchall()

        scored: list[tuple[float, sqlite3.Row]] = []
        for row in rows:
            if session_id and row["session_id"] not in (session_id, None):
                continue
            emb = json.loads(row["embedding"])
            score = _cosine(q_vec, emb)
            scored.append((score, row))

        scored.sort(key=lambda x: x[0], reverse=True)
        results: list[MemoryEntry] = []
        for score, row in scored[:limit]:
            results.append(
                MemoryEntry(
                    id=row["id"],
                    session_id=row["session_id"],
                    content=row["content"],
                    metadata=json.loads(row["metadata"]),
                    score=round(score, 4),
                    created_at=datetime.fromisoformat(row["created_at"]),
                )
            )
        return results


long_term_memory = LongTermMemory()
