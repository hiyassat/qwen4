"""
Render PDF pages to temporary PNG files for Qwen vision (OCR / layout).
Uses PyMuPDF (no system poppler required).
"""
from __future__ import annotations

import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import monitor

try:
    import fitz  # PyMuPDF
except ImportError as e:
    fitz = None
    _FITZ_ERR = e
else:
    _FITZ_ERR = None


def _effective_workers(requested_workers: int | None, pages: int) -> int:
    import config as _cfg

    if requested_workers is None:
        requested_workers = getattr(_cfg, "PDF_RENDER_PAGE_WORKERS", 1)
    try:
        w = int(requested_workers)
    except (TypeError, ValueError):
        w = 1
    try:
        cap = int(getattr(_cfg, "PDF_RENDER_MAX_WORKERS", 8))
    except (TypeError, ValueError):
        cap = 8
    cap = max(1, cap)
    return max(1, min(w, cap, max(1, int(pages))))


def _effective_dpi(requested_dpi: int | None, pages: int) -> int | None:
    import config as _cfg

    if requested_dpi is None:
        return None
    dpi_val = int(requested_dpi)
    if dpi_val <= 0:
        return None
    if not bool(getattr(_cfg, "PDF_RENDER_ADAPTIVE_DPI", True)):
        return dpi_val
    try:
        page_thr = int(getattr(_cfg, "PDF_RENDER_ADAPTIVE_DPI_PAGE_THRESHOLD", 16))
    except (TypeError, ValueError):
        page_thr = 16
    try:
        large_doc_dpi = int(getattr(_cfg, "PDF_RENDER_ADAPTIVE_DPI_VALUE", dpi_val))
    except (TypeError, ValueError):
        large_doc_dpi = dpi_val
    if pages >= max(1, page_thr):
        new_dpi = max(72, min(dpi_val, large_doc_dpi))
        if new_dpi != dpi_val:
            monitor.mlog(
                "pdf",
                f"adaptive dpi: pages={pages} dpi {dpi_val} -> {new_dpi}",
            )
        return new_dpi
    return dpi_val


def require_pymupdf() -> None:
    if fitz is None:
        raise RuntimeError(
            "PDF support needs PyMuPDF. Install: pip install pymupdf\n"
            f"(import error: {_FITZ_ERR})"
        )


def _render_single_page_png(
    pdf_path: Path,
    page_index: int,
    tmpdir: str,
    *,
    use_dpi: bool,
    dpi_int: int,
    mat: "fitz.Matrix",
) -> tuple[int, str]:
    """Worker: open PDF, render one page, save PNG. Each thread uses its own ``fitz`` document."""
    require_pymupdf()
    out = Path(tmpdir) / f"page_{page_index + 1:04d}.png"
    doc = fitz.open(pdf_path)
    try:
        page = doc.load_page(page_index)
        if use_dpi:
            pix = page.get_pixmap(dpi=dpi_int, alpha=False)
        else:
            pix = page.get_pixmap(matrix=mat, alpha=False)
        pix.save(str(out))
    finally:
        doc.close()
    return page_index, str(out)


def render_pdf_single_page_to_temp_png(
    pdf_path: str | Path,
    *,
    page_index: int,
    tmpdir: str,
    zoom: float,
    dpi: int | None = None,
    tag: str = "retry",
) -> str:
    """Render one page variant (used for per-page OCR retries)."""
    require_pymupdf()
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)
    if page_index < 0:
        raise ValueError("page_index must be >= 0")
    use_dpi = dpi is not None and int(dpi) > 0
    dpi_int = int(dpi) if use_dpi else 0
    mat = fitz.Matrix(float(zoom), float(zoom))
    out = Path(tmpdir) / f"page_{page_index + 1:04d}_{tag}.png"
    doc = fitz.open(pdf_path)
    try:
        if page_index >= len(doc):
            raise IndexError(f"page_index {page_index} out of range ({len(doc)})")
        page = doc.load_page(page_index)
        if use_dpi:
            pix = page.get_pixmap(dpi=dpi_int, alpha=False)
        else:
            pix = page.get_pixmap(matrix=mat, alpha=False)
        pix.save(str(out))
    finally:
        doc.close()
    return str(out)


def render_pdf_pages_to_temp_pngs(
    pdf_path: str | Path,
    *,
    max_pages: int,
    zoom: float,
    dpi: int | None = None,
    page_workers: int | None = None,
) -> tuple[str, list[str]]:
    """
    Rasterize up to ``max_pages`` pages to PNG files in a new temp directory.

    If ``dpi`` is a positive int, uses PyMuPDF ``get_pixmap(dpi=...)`` (Eqraa-style).
    Otherwise uses ``zoom`` via ``fitz.Matrix(zoom, zoom)``.

    When ``page_workers`` > 1 (or ``config.PDF_RENDER_PAGE_WORKERS`` > 1), page rasterization
    runs in parallel threads (CPU). Qwen OCR remains sequential in the caller.

    Returns (temp_dir, list of png paths in order). Caller must shutil.rmtree(temp_dir)
    when finished.
    """
    require_pymupdf()
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)

    tmpdir = tempfile.mkdtemp(prefix="qwen_pdf_")
    mat = fitz.Matrix(zoom, zoom)
    use_dpi = dpi is not None and int(dpi) > 0
    dpi_int = int(dpi) if use_dpi else 0
    render_mode = f"dpi={dpi_int}" if use_dpi else f"zoom={zoom}"

    with monitor.mtime("pdf", f"render {pdf_path.name} → PNGs ({render_mode})"):
        doc = fitz.open(pdf_path)
        try:
            n = min(len(doc), max(1, int(max_pages)))
        finally:
            doc.close()
        if use_dpi:
            dpi_int = int(_effective_dpi(dpi_int, n) or 0)
            use_dpi = dpi_int > 0
        render_mode = f"dpi={dpi_int}" if use_dpi else f"zoom={zoom}"
        workers = _effective_workers(page_workers, n)

        paths: list[str]
        if workers <= 1 or n <= 1:
            paths = []
            doc2 = fitz.open(pdf_path)
            try:
                for i in range(n):
                    page = doc2.load_page(i)
                    if use_dpi:
                        pix = page.get_pixmap(dpi=dpi_int, alpha=False)
                    else:
                        pix = page.get_pixmap(matrix=mat, alpha=False)
                    out = Path(tmpdir) / f"page_{i + 1:04d}.png"
                    pix.save(str(out))
                    paths.append(str(out))
            finally:
                doc2.close()
        else:
            w = workers
            monitor.mlog("pdf", f"parallel page render workers={w} pages={n}")
            results: list[tuple[int, str]] = []
            with ThreadPoolExecutor(max_workers=w) as pool:
                futs = [
                    pool.submit(
                        _render_single_page_png,
                        pdf_path,
                        i,
                        tmpdir,
                        use_dpi=use_dpi,
                        dpi_int=dpi_int,
                        mat=mat,
                    )
                    for i in range(n)
                ]
                for fut in as_completed(futs):
                    results.append(fut.result())
            results.sort(key=lambda t: t[0])
            paths = [p for _, p in results]

    if not paths:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise ValueError(f"No pages rendered from {pdf_path}")

    monitor.mlog("pdf", f"{len(paths)} page image(s) in {tmpdir!r}")
    return tmpdir, paths


def cleanup_pdf_temp_dir(tmpdir: str | None) -> None:
    if tmpdir:
        shutil.rmtree(tmpdir, ignore_errors=True)
