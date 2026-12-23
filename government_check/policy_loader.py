"""Resolve policy paths and load text from .txt, .md, .docx, .pdf, or images (.png, …)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import config
from generation import chat_ocr
from government_check.docx_text import read_docx_as_plain_text
from government_check.document_extract import extract_document_text
from prompts import image_ocr_messages


def _resolved(path_raw: str) -> Path:
    return Path(config.resolve_input_path(path_raw.strip()))


def _image_ocr_max_tokens() -> int:
    raw = getattr(config, "GOV_POLICY_IMAGE_MAX_NEW_TOKENS", None)
    if raw is not None:
        try:
            return int(raw)
        except (TypeError, ValueError):
            pass
    pdf_mt = getattr(config, "GOV_CHECK_PDF_MAX_NEW_TOKENS", None)
    if pdf_mt is not None:
        try:
            return int(pdf_mt)
        except (TypeError, ValueError):
            pass
    raw2 = getattr(config, "PDF_MAX_NEW_TOKENS", None)
    if raw2 is not None:
        try:
            return int(raw2)
        except (TypeError, ValueError):
            pass
    return int(config.MAX_NEW_TOKENS)


def _read_one(path: Path, *, session_base: str) -> str:
    suf = path.suffix.lower()
    if suf == ".docx":
        return read_docx_as_plain_text(path)
    if suf == ".pdf":
        session = (
            f"{session_base}_{abs(hash(str(path.resolve()))) % config.SESSION_HASH_MOD_COMBO}"
        )
        return extract_document_text(str(path.resolve()), session_base=session)
    if suf in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        msgs = image_ocr_messages(str(path.resolve()))
        return chat_ocr(
            msgs,
            session_base,
            max_new_tokens=_image_ocr_max_tokens(),
            strip_answer=True,
            use_eqraa_pdf_path=False,
        )
    if suf in (".txt", ".md") or not suf:
        return path.read_text(encoding="utf-8", errors="replace")
    raise ValueError(f"unsupported policy file type ({suf!r}): {path}")


def load_policy_paths(paths: Sequence[str], *, session_prefix: str) -> tuple[str, list[str]]:
    """Load each path and concatenate; banners separate files only when there is more than one."""
    raw_list = [(raw or "").strip() for raw in paths if (raw or "").strip()]
    n = len(raw_list)
    chunks: list[str] = []
    resolved: list[str] = []
    bodies: list[str] = []
    verbose = getattr(config, "GOV_CHECK_PRINT_LOAD_PROGRESS", True)
    for i, raw in enumerate(raw_list):
        p = _resolved(raw)
        if not p.is_file():
            raise FileNotFoundError(str(p))
        if verbose:
            side = "public" if session_prefix.startswith("gov_pub") else "private"
            print(
                f"  [gov policy {side} {i + 1}/{n}] Loading {p.name!r} …",
                flush=True,
            )
        resolved.append(str(p.resolve()))
        body = _read_one(p, session_base=f"{session_prefix}_{i}")
        bodies.append(body)
    multi = len(bodies) > 1
    for pth, body in zip(resolved, bodies):
        label = Path(pth).name
        if multi:
            chunks.append(f"\n\n===== POLICY FILE: {label} =====\n\n")
        chunks.append(body)
    return "".join(chunks), resolved


def load_policies_from_path_lists(
    public_paths: Sequence[str],
    private_paths: Sequence[str],
) -> tuple[str, str, dict]:
    """
    Load public and private sides; each side may concatenate many files (PDF/txt/docx/images).

    Returns:
        (public_text, private_text, meta) with ``public_paths`` / ``private_paths`` lists
        and legacy ``public_path`` / ``private_path`` (first file each side).
    """
    pub_list = [p.strip() for p in public_paths if (p or "").strip()]
    priv_list = [p.strip() for p in private_paths if (p or "").strip()]
    public_text, pub_res = load_policy_paths(pub_list, session_prefix="gov_pub")
    private_text, priv_res = load_policy_paths(priv_list, session_prefix="gov_priv")
    meta = {
        "public_paths": pub_res,
        "private_paths": priv_res,
        "public_path": pub_res[0] if pub_res else "",
        "private_path": priv_res[0] if priv_res else "",
    }
    return public_text, private_text, meta


def load_policies(public_path: str, private_path: str) -> tuple[str, str, dict]:
    """One path per side (backward compatible)."""
    pub = (public_path or "").strip()
    priv = (private_path or "").strip()
    return load_policies_from_path_lists([pub] if pub else [], [priv] if priv else [])
