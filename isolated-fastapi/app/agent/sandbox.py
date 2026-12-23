import re
import sqlite3
from pathlib import Path

from app.config import settings


class SandboxError(Exception):
    pass


class Sandbox:
    """Isolated workspace: file I/O and SQLite confined to sandbox paths."""

    def __init__(self, root: Path | None = None, db_path: Path | None = None) -> None:
        self.root = (root or settings.sandbox_root).resolve()
        self.db_path = (db_path or settings.sandbox_db_path).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def resolve_path(self, relative_path: str) -> Path:
        rel = relative_path.strip().lstrip("/")
        if ".." in Path(rel).parts:
            raise SandboxError("Path traversal is not allowed")
        target = (self.root / rel).resolve()
        if not str(target).startswith(str(self.root)):
            raise SandboxError("Path escapes sandbox root")
        return target

    def read_file(self, relative_path: str, max_bytes: int = 100_000) -> str:
        path = self.resolve_path(relative_path)
        if not path.exists():
            raise SandboxError(f"File not found: {relative_path}")
        if not path.is_file():
            raise SandboxError(f"Not a file: {relative_path}")
        data = path.read_bytes()
        if len(data) > max_bytes:
            raise SandboxError(f"File exceeds max size ({max_bytes} bytes)")
        return data.decode("utf-8", errors="replace")

    def write_file(self, relative_path: str, content: str) -> str:
        path = self.resolve_path(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {relative_path}"

    def delete_file(self, relative_path: str) -> str:
        path = self.resolve_path(relative_path)
        if not path.exists():
            raise SandboxError(f"File not found: {relative_path}")
        path.unlink()
        return f"Deleted {relative_path}"

    def list_directory(self, relative_path: str = ".") -> list[str]:
        path = self.resolve_path(relative_path)
        if not path.exists():
            raise SandboxError(f"Directory not found: {relative_path}")
        if not path.is_dir():
            raise SandboxError(f"Not a directory: {relative_path}")
        return sorted(p.name + ("/" if p.is_dir() else "") for p in path.iterdir())

    def list_entries(self, relative_path: str = ".") -> list[dict]:
        path = self.resolve_path(relative_path)
        if not path.exists():
            raise SandboxError(f"Directory not found: {relative_path}")
        if not path.is_dir():
            raise SandboxError(f"Not a directory: {relative_path}")
        entries = []
        for item in sorted(path.iterdir(), key=lambda p: p.name.lower()):
            info = {
                "name": item.name,
                "path": str(item.relative_to(self.root)).replace("\\", "/"),
                "type": "dir" if item.is_dir() else "file",
                "size": item.stat().st_size if item.is_file() else None,
            }
            entries.append(info)
        return entries

    def read_bytes(self, relative_path: str, max_bytes: int | None = None) -> bytes:
        path = self.resolve_path(relative_path)
        if not path.exists() or not path.is_file():
            raise SandboxError(f"File not found: {relative_path}")
        data = path.read_bytes()
        if max_bytes is not None and len(data) > max_bytes:
            raise SandboxError(f"File exceeds max size ({max_bytes} bytes)")
        return data

    def write_bytes(self, relative_path: str, data: bytes) -> str:
        path = self.resolve_path(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return f"Wrote {len(data)} bytes to {relative_path}"

    def sql_query(self, query: str, params: tuple = ()) -> dict:
        query_stripped = query.strip()
        if not query_stripped:
            raise SandboxError("Empty SQL query")
        if ";" in query_stripped.rstrip(";"):
            raise SandboxError("Multiple SQL statements are not allowed")

        is_write = bool(
            re.match(r"^\s*(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE)\b", query_stripped, re.I)
        )
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute(query_stripped, params)
            if is_write:
                conn.commit()
                return {"type": "write", "rowcount": cur.rowcount}
            rows = [dict(r) for r in cur.fetchall()]
            return {"type": "select", "rows": rows, "count": len(rows)}


sandbox = Sandbox()
