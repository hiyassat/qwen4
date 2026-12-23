"""Orchestrate policy load, document extraction, and verification."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import config
from government_check.document_extract import extract_document_text
from government_check.policy_loader import load_policies_from_path_lists
from government_check.verification import format_verification_report, run_verification


def run_government_check(
    doc_path: str,
    public_paths: str | Sequence[str],
    private_paths: str | Sequence[str],
) -> tuple[dict, str, dict]:
    """
    Load policies and document, run Qwen verification, return parsed JSON + report + meta.

    ``public_paths`` / ``private_paths`` may each be one path (str) or a sequence; each entry
    is loaded and concatenated (see ``config.GOV_POLICY_*_PATHS``).

    Returns:
        (result_dict, report_text, meta) where meta has ``public_paths`` / ``private_paths`` lists.
    """
    pub_seq = [public_paths] if isinstance(public_paths, str) else list(public_paths)
    priv_seq = [private_paths] if isinstance(private_paths, str) else list(private_paths)
    verbose = getattr(config, "GOV_CHECK_PRINT_LOAD_PROGRESS", True)
    if verbose:
        print(
            "\n[Mode 8] Loading policies (each PDF/image may take several minutes) …",
            flush=True,
        )
    public_text, private_text, meta = load_policies_from_path_lists(pub_seq, priv_seq)
    if verbose:
        print(
            f"  [gov] Public text length: {len(public_text)} chars; "
            f"private: {len(private_text)} chars.",
            flush=True,
        )
    session = f"gov_{abs(hash(doc_path)) % config.SESSION_HASH_MOD_COMBO}"
    if verbose:
        print(
            f"  [gov document] Loading {Path(doc_path).name!r} …",
            flush=True,
        )
    document_text = extract_document_text(doc_path, session_base=session)
    if verbose:
        print(
            f"  [gov document] Extracted {len(document_text)} chars. Running verification …\n",
            flush=True,
        )
    data = run_verification(
        public_text,
        private_text,
        document_text,
        session_id=f"{session}_verify",
    )
    report = format_verification_report(data, document_text=document_text)
    return data, report, meta
