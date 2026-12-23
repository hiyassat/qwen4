"""Extract plain text from .txt or PDF (rasterize + Qwen layout OCR)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import config
import monitor
from generation import chat_ocr
from modalities.pdf import (
    cleanup_pdf_temp_dir,
    render_pdf_pages_to_temp_pngs,
)
from government_check.docx_text import read_docx_as_plain_text
from ocr_pipeline import ocr_pdf_page_with_retries
from prompts import pdf_pages_ocr_messages


def extract_document_text(doc_path: str, *, session_base: str) -> str:
    """
    Load document text: UTF-8 for ``.txt``; ``.docx`` via python-docx; PDF via mode 6 OCR pipeline.

    ``session_base`` is used to build unique chat session ids per page (PDF only).
    """
    p = Path(config.resolve_input_path(doc_path.strip()))
    if not p.is_file():
        raise FileNotFoundError(str(p))
    suf = p.suffix.lower()
    if suf == ".txt":
        return p.read_text(encoding="utf-8", errors="replace")
    if suf == ".docx":
        return read_docx_as_plain_text(p)
    if suf == ".pdf":
        return _extract_pdf_text(str(p.resolve()), session_base=session_base)
    raise ValueError(f"unsupported document type: {suf}")


def _pdf_ocr_cache_dir() -> Path:
    raw = getattr(config, "PDF_OCR_CACHE_DIR", None)
    root = Path(raw) if isinstance(raw, str) else (raw or config.PROJECT_ROOT / "pdf_ocr_cache")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _pdf_ocr_cache_fingerprint(pdf_path: str, *, pdf_max_new_tokens: int) -> str:
    """Stable hash when PDF bytes and OCR-relevant settings match."""
    path = Path(pdf_path).resolve()
    st = path.stat()
    dpi_raw = getattr(config, "PDF_RENDER_DPI", None)
    try:
        dpi_val = int(dpi_raw) if dpi_raw is not None else None
    except (TypeError, ValueError):
        dpi_val = None
    parts = {
        "path": str(path),
        "mtime_ns": int(st.st_mtime_ns),
        "size": int(st.st_size),
        "max_pages": int(getattr(config, "PDF_MAX_PAGES", 0)),
        "zoom": float(getattr(config, "PDF_RENDER_ZOOM", 1.0)),
        "dpi": dpi_val,
        "page_by_page": bool(getattr(config, "PDF_OCR_PAGE_BY_PAGE", True)),
        "bar_len": int(getattr(config, "PDF_PAGE_SEPARATOR_BAR_LEN", 70)),
        "ocr_user_extra": (getattr(config, "GOV_CHECK_PDF_USER_TEXT", None) or "").strip(),
        "max_new_tokens": int(pdf_max_new_tokens),
        "ocr_rep_penalty": float(getattr(config, "OCR_REPETITION_PENALTY", 1.0)),
        "ocr_postprocess": bool(getattr(config, "OCR_ENABLE_POSTPROCESS", True)),
        "ocr_bidi": bool(getattr(config, "OCR_ENABLE_BIDI_CLEANUP", True)),
        "ocr_page_batch_size": int(getattr(config, "PDF_OCR_PAGE_BATCH_SIZE", 4)),
        "ocr_page_max_attempts": int(getattr(config, "OCR_PAGE_MAX_ATTEMPTS", 2)),
        "ocr_retry_dpi_step": int(getattr(config, "OCR_PAGE_RETRY_DPI_STEP", 80)),
        "ocr_retry_max_dpi": int(getattr(config, "OCR_PAGE_RETRY_MAX_DPI", 420)),
        "ocr_retry_zoom_mul": float(
            getattr(config, "OCR_PAGE_RETRY_ZOOM_MULTIPLIER", 1.2)
        ),
        "ocr_retry_use_profile_prompts": bool(
            getattr(config, "OCR_PAGE_RETRY_USE_PROFILE_PROMPTS", True)
        ),
        "ocr_table_max_tokens": int(getattr(config, "OCR_TABLE_MAX_NEW_TOKENS", 1280)),
        "ocr_image_preprocess": bool(getattr(config, "OCR_IMAGE_PREPROCESS_ENABLED", True)),
        "ocr_image_preprocess_mode": str(getattr(config, "OCR_IMAGE_PREPROCESS_MODE", "table")),
    }
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _pdf_ocr_cache_file(pdf_path: str, fingerprint: str) -> Path:
    stem = Path(pdf_path).stem
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in stem)[:100]
    return _pdf_ocr_cache_dir() / f"{fingerprint[:32]}_{safe}.txt"


def _read_pdf_ocr_cache(cache_file: Path) -> str | None:
    if not cache_file.is_file():
        return None
    try:
        return cache_file.read_text(encoding="utf-8")
    except OSError:
        return None


def _write_pdf_ocr_cache(cache_file: Path, text: str) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(cache_file.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(cache_file)


def _is_clean_digital_text(text: str) -> bool:
    if not text or len(text.strip()) < 15:
        return False
    # Check control characters (except \n, \t, \r)
    bad_ctrls = sum(1 for c in text if ord(c) < 32 and c not in "\n\t\r")
    if bad_ctrls > 2:
        return False
    # Check corrupted / mismatched unicode scripts common in broken font CMaps (Armenian, Canadian Syllabics, Private Use)
    broken_codepoints = sum(1 for c in text if (0x1400 <= ord(c) <= 0x167F) or (0x0530 <= ord(c) <= 0x058F) or (0xE000 <= ord(c) <= 0xF8FF))
    if broken_codepoints > 2:
        return False
    return True


def _extract_pdf_text(pdf_path: str, *, session_base: str) -> str:
    dpi_kw: int | None
    _dpi_raw = getattr(config, "PDF_RENDER_DPI", None)
    try:
        dpi_kw = int(_dpi_raw) if _dpi_raw is not None else None
    except (TypeError, ValueError):
        dpi_kw = None
    if dpi_kw is not None and dpi_kw <= 0:
        dpi_kw = None

    page_by_page = getattr(config, "PDF_OCR_PAGE_BY_PAGE", True)
    bar_len = int(getattr(config, "PDF_PAGE_SEPARATOR_BAR_LEN", 70))
    bar = "=" * max(bar_len, 3)

    _pdf_mt = getattr(config, "GOV_CHECK_PDF_MAX_NEW_TOKENS", None)
    if _pdf_mt is None:
        _pdf_mt = getattr(config, "PDF_MAX_NEW_TOKENS", None)
    _pdf_max_toks = (
        int(_pdf_mt) if _pdf_mt is not None else int(config.MAX_NEW_TOKENS)
    )
    _batch_size = max(1, int(getattr(config, "PDF_OCR_PAGE_BATCH_SIZE", 4)))
    _long_doc_thr = int(getattr(config, "PDF_OCR_LONG_DOC_PAGE_THRESHOLD", 12))
    _long_doc_batch = max(1, int(getattr(config, "PDF_OCR_LONG_DOC_BATCH_SIZE", 2)))

    extra = (getattr(config, "GOV_CHECK_PDF_USER_TEXT", None) or "").strip()
    user_text = extra or None

    cache_enabled = bool(getattr(config, "PDF_OCR_CACHE_ENABLED", True))
    cache_file: Path | None = None
    if cache_enabled:
        fp = _pdf_ocr_cache_fingerprint(pdf_path, pdf_max_new_tokens=_pdf_max_toks)
        cache_file = _pdf_ocr_cache_file(pdf_path, fp)
        cached = _read_pdf_ocr_cache(cache_file)
        if cached is not None:
            monitor.mlog(
                "gov_check",
                f"PDF OCR cache hit {Path(pdf_path).name!r} → {cache_file.name}",
            )
            if getattr(config, "PDF_OCR_CACHE_PRINT_HIT", True):
                print(
                    f"  [pdf OCR cache] {Path(pdf_path).name!r} → reused {cache_file.name}",
                    flush=True,
                )
            return cached

    tmpdir = None
    try:
        # Fast-path: Check for embedded digital text first (takes ~0.05s)
        try:
            import fitz
            doc = fitz.open(pdf_path)
            digital_pages: list[str] = []
            has_digital = True
            for pno in range(len(doc)):
                ptxt = doc[pno].get_text().strip()
                if not _is_clean_digital_text(ptxt):
                    has_digital = False
                    break
                digital_pages.append(f"\n{bar}\nPAGE {pno + 1}\n{bar}\n\n{ptxt}")
            if has_digital and digital_pages:
                monitor.mlog("gov_check", f"Extracted digital text natively for {len(digital_pages)} pages")
                return "".join(digital_pages)
        except Exception:
            pass

        with monitor.mtime(
            "gov_check",
            f"PDF extract text {Path(pdf_path).name}",
        ):
            tmpdir, page_paths = render_pdf_pages_to_temp_pngs(
                pdf_path,
                max_pages=config.PDF_MAX_PAGES,
                zoom=config.PDF_RENDER_ZOOM,
                dpi=dpi_kw,
            )
            if page_by_page:
                chunks: list[str] = []
                total = len(page_paths)
                if total >= _long_doc_thr:
                    _batch_size = min(_batch_size, _long_doc_batch)
                from ocr_pipeline import detect_model_offload
                offload_detected, _ = detect_model_offload()
                cfg_attempts = int(getattr(config, "OCR_PAGE_MAX_ATTEMPTS", 2))
                effective_attempts = 1 if offload_detected else max(1, cfg_attempts)

                for start in range(0, total, _batch_size):
                    batch = page_paths[start : start + _batch_size]
                    for offset, pth in enumerate(batch, start=1):
                        i = start + offset
                        sep = f"\n{bar}\nPAGE {i}\n{bar}\n\n"
                        chunks.append(sep)
                        page_text, _page_meta = ocr_pdf_page_with_retries(
                            image_path=pth,
                            pdf_path=pdf_path,
                            page_num=i,
                            total_pages=total,
                            session_base=session_base,
                            user_text=user_text,
                            tmpdir=tmpdir,
                            dpi_kw=dpi_kw,
                            max_attempts=effective_attempts,
                            pdf_max_toks=_pdf_max_toks,
                        )
                        chunks.append(page_text)
                out = "".join(chunks)
            else:
                messages = pdf_pages_ocr_messages(page_paths, user_text)
                out = chat_ocr(
                    messages,
                    f"{session_base}_pdf_all",
                    max_new_tokens=_pdf_max_toks,
                    strip_answer=False,
                    use_eqraa_pdf_path=getattr(
                        config, "PDF_USE_QWEN_VL_UTILS_PATH", True
                    ),
                )
        if cache_enabled and cache_file is not None:
            try:
                from ocr_postprocess import assess_ocr_quality
                q = assess_ocr_quality(out)
                if q.get("pass", True) and float(q.get("score", 1.0)) >= 0.5:
                    _write_pdf_ocr_cache(cache_file, out)
                    monitor.mlog(
                        "gov_check",
                        f"PDF OCR cache saved {Path(pdf_path).name!r} → {cache_file.name}",
                    )
                else:
                    monitor.mlog(
                        "gov_check",
                        f"PDF OCR cache skipped (low quality score={q.get('score', 0):.2f})",
                    )
            except Exception as e:
                monitor.mlog("gov_check", f"PDF OCR cache write error: {e!r}")
        return out
    finally:
        cleanup_pdf_temp_dir(tmpdir)
