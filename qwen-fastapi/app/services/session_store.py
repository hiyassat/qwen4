"""Persistent multi-turn conversation session store.
Supports user-defined system prompts, history persistence, and multi-turn context.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from app.config import settings

logger = logging.getLogger(__name__)

_lock = threading.RLock()
_memory_cache: dict[str, dict[str, Any]] = {}


def _session_file(session_id: str) -> Path:
    settings.ensure_dirs()
    # Sanitize session_id for filesystem safety
    safe_name = "".join(c for c in session_id if c.isalnum() or c in ("-", "_", "."))
    if not safe_name:
        safe_name = "default"
    return settings.sessions_dir / f"{safe_name}.json"


def get_or_create_session(
    session_id: str,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    """Retrieve an existing session or initialize a new one."""
    with _lock:
        if session_id in _memory_cache:
            sess = _memory_cache[session_id]
            if system_prompt and system_prompt.strip():
                sess["system_prompt"] = system_prompt.strip()
                _save_to_disk(session_id, sess)
            return sess

        # Check disk
        path = _session_file(session_id)
        if path.exists():
            try:
                sess = json.loads(path.read_text(encoding="utf-8"))
                if system_prompt and system_prompt.strip():
                    sess["system_prompt"] = system_prompt.strip()
                    _save_to_disk(session_id, sess)
                _memory_cache[session_id] = sess
                return sess
            except Exception as exc:
                logger.warning("Failed to load session %r from disk: %s", session_id, exc)

        # Create new session
        now = time.time()
        sess = {
            "session_id": session_id,
            "system_prompt": system_prompt.strip() if system_prompt and system_prompt.strip() else None,
            "messages": [],
            "created_at": now,
            "updated_at": now,
            "meta": {},
        }
        _memory_cache[session_id] = sess
        _save_to_disk(session_id, sess)
        return sess


def append_message(
    session_id: str,
    role: str,
    content: str,
    *,
    provider: str | None = None,
    model: str | None = None,
) -> None:
    """Append a single message (user, assistant, or system) to the session."""
    with _lock:
        sess = get_or_create_session(session_id)
        turn = {
            "role": role,
            "content": content,
            "timestamp": time.time(),
        }
        if provider:
            turn["provider"] = provider
        if model:
            turn["model"] = model

        sess["messages"].append(turn)
        sess["updated_at"] = time.time()
        _save_to_disk(session_id, sess)


def add_turn(
    session_id: str,
    user_content: str,
    assistant_content: str,
    *,
    provider: str | None = None,
    model: str | None = None,
) -> None:
    """Convenience helper to record a completed user-assistant turn."""
    with _lock:
        sess = get_or_create_session(session_id)
        now = time.time()
        sess["messages"].append({
            "role": "user",
            "content": user_content,
            "timestamp": now,
        })
        assistant_entry = {
            "role": "assistant",
            "content": assistant_content,
            "timestamp": now,
        }
        if provider:
            assistant_entry["provider"] = provider
        if model:
            assistant_entry["model"] = model
        sess["messages"].append(assistant_entry)
        sess["updated_at"] = now
        _save_to_disk(session_id, sess)


def get_history(session_id: str) -> list[dict[str, str]]:
    """Return clean list of [{role: ..., content: ...}] for LLM prompting."""
    with _lock:
        sess = get_or_create_session(session_id)
        return [{"role": m["role"], "content": m["content"]} for m in sess.get("messages", [])]


def get_full_session(session_id: str) -> dict[str, Any] | None:
    """Return full session object or None if not found."""
    with _lock:
        if session_id in _memory_cache:
            return dict(_memory_cache[session_id])
        path = _session_file(session_id)
        if path.exists():
            try:
                sess = json.loads(path.read_text(encoding="utf-8"))
                _memory_cache[session_id] = sess
                return dict(sess)
            except Exception:
                pass
        return None


def set_system_prompt(session_id: str, system_prompt: str) -> dict[str, Any]:
    """Update custom system prompt for this session."""
    with _lock:
        sess = get_or_create_session(session_id)
        sess["system_prompt"] = system_prompt.strip() if system_prompt else None
        sess["updated_at"] = time.time()
        _save_to_disk(session_id, sess)
        return dict(sess)


def clear_history(session_id: str) -> bool:
    """Clear messages in a session while keeping the session and its system prompt."""
    with _lock:
        sess = get_or_create_session(session_id)
        sess["messages"] = []
        sess["updated_at"] = time.time()
        _save_to_disk(session_id, sess)
        return True


def delete_session(session_id: str) -> bool:
    """Permanently delete a session from memory and disk."""
    with _lock:
        _memory_cache.pop(session_id, None)
        path = _session_file(session_id)
        if path.exists():
            try:
                path.unlink(missing_ok=True)
                return True
            except OSError:
                return False
        return True


def list_sessions() -> list[dict[str, Any]]:
    """List all known sessions with summary info."""
    settings.ensure_dirs()
    results: dict[str, dict[str, Any]] = {}

    with _lock:
        # Load from disk
        for p in settings.sessions_dir.glob("*.json"):
            try:
                sid = p.stem
                if sid not in _memory_cache:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    _memory_cache[sid] = data
            except Exception:
                pass

        for sid, sess in _memory_cache.items():
            results[sid] = {
                "session_id": sid,
                "system_prompt": sess.get("system_prompt"),
                "message_count": len(sess.get("messages", [])),
                "created_at": sess.get("created_at"),
                "updated_at": sess.get("updated_at"),
            }

    return sorted(results.values(), key=lambda x: x.get("updated_at", 0), reverse=True)


def _save_to_disk(session_id: str, sess: dict[str, Any]) -> None:
    try:
        path = _session_file(session_id)
        path.write_text(json.dumps(sess, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning("Failed to save session %r to disk: %s", session_id, exc)
