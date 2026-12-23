#!/usr/bin/env python3
"""Benchmark PDF OCR with BOQ-specific metrics and optional config grid search."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from ocr_page_profile import BOQ_TABLE_ROW_RE, count_boq_table_rows
from ocr_postprocess import assess_ocr_quality

ROW_INDEX_RE = re.compile(r"(?:^|\s)(\d{1,4})\s*$")
TRUNCATION_RE = re.compile(r"[\ufffd\uFFFD]|[^\s]{1,3}$")


@dataclass
class PageMetrics:
    page_num: int
    score: float
    passed: bool
    reasons: list[str] = field(default_factory=list)
    boq_rows: int = 0
    rule_line_ratio: float = 0.0
    row_indices: list[int] = field(default_factory=list)
    row_continuity: float = 0.0
    truncated: bool = False
    profiles_used: list[str] = field(default_factory=list)
    text_preview: str = ""


@dataclass
class BenchmarkReport:
    pdf: str
    pages_run: list[int]
    config_snapshot: dict[str, Any]
    composite_score: float
    all_passed: bool
    pages: list[PageMetrics] = field(default_factory=list)
    duration_s: float = 0.0
    offload_detected: bool = False
    notes: list[str] = field(default_factory=list)


def parse_page_range(spec: str, total: int) -> list[int]:
    spec = spec.strip().lower()
    if spec in ("all", "full", "*"):
        return list(range(1, total + 1))
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    return sorted({p for p in out if 1 <= p <= total})


def row_indices_from_text(text: str) -> list[int]:
    indices: list[int] = []
    for line in text.splitlines():
        m = ROW_INDEX_RE.search(line.strip())
        if m:
            indices.append(int(m.group(1)))
    return indices


def row_continuity_ratio(indices: list[int]) -> float:
    if len(indices) < 2:
        return 1.0 if indices else 0.0
    good = 0
    for i in range(1, len(indices)):
        if indices[i] >= indices[i - 1]:
            good += 1
    return good / (len(indices) - 1)


def page_has_truncation(text: str) -> bool:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return True
    last = lines[-1].strip()
    if "\ufffd" in last or "�" in last:
        return True
    if len(last) < 8 and any(c.isalpha() or "\u0600" <= c <= "\u06ff" for c in last):
        return True
    return False


def score_page(page_num: int, text: str, meta: dict[str, Any]) -> PageMetrics:
    q = assess_ocr_quality(text)
    metrics = q.get("metrics") or {}
    indices = row_indices_from_text(text)
    preview = "\n".join(text.splitlines()[:8])
    if len(preview) > 400:
        preview = preview[:400] + "…"
    return PageMetrics(
        page_num=page_num,
        score=float(q.get("score", 0.0)),
        passed=bool(q.get("pass")),
        reasons=list(q.get("reasons") or []),
        boq_rows=count_boq_table_rows(text),
        rule_line_ratio=float(metrics.get("rule_ratio", 0.0)),
        row_indices=indices[:20],
        row_continuity=row_continuity_ratio(indices),
        truncated=page_has_truncation(text),
        profiles_used=list(meta.get("profiles_used") or []),
        text_preview=preview,
    )


def composite_report_score(pages: list[PageMetrics]) -> float:
    if not pages:
        return 0.0
    parts = []
    for p in pages:
        s = p.score
        if p.boq_rows >= 3:
            s += 0.05
        if p.truncated:
            s -= 0.2
        if p.rule_line_ratio > 0.05:
            s -= 0.15
        s += 0.05 * p.row_continuity
        parts.append(max(0.0, min(1.0, s)))
    return sum(parts) / len(parts)


def config_snapshot() -> dict[str, Any]:
    keys = [
        "PDF_MAX_NEW_TOKENS",
        "OCR_TABLE_MAX_NEW_TOKENS",
        "OCR_REPETITION_PENALTY",
        "OCR_NO_REPEAT_NGRAM_SIZE",
        "PDF_RENDER_DPI",
        "OCR_PAGE_MAX_ATTEMPTS",
        "OCR_IMAGE_PREPROCESS_ENABLED",
        "OCR_IMAGE_PREPROCESS_MODE",
    ]
    return {k: getattr(config, k, None) for k in keys}


@contextmanager
def config_overrides(overrides: dict[str, Any]) -> Iterator[None]:
    saved = {k: getattr(config, k, None) for k in overrides}
    try:
        for k, v in overrides.items():
            setattr(config, k, v)
        yield
    finally:
        for k, v in saved.items():
            setattr(config, k, v)


def run_pages(
    pdf_path: str,
    page_nums: list[int],
    *,
    session_base: str,
    out_dir: Path,
    save_pngs: bool,
) -> tuple[str, BenchmarkReport]:
    import model_loader
    from modalities.pdf import (
        cleanup_pdf_temp_dir,
        render_pdf_pages_to_temp_pngs,
        render_pdf_single_page_to_temp_png,
    )
    from ocr_pipeline import detect_model_offload, ocr_pdf_page_with_retries

    model_loader.ensure_loaded()
    offload, device = detect_model_offload()

    dpi_kw: int | None
    try:
        dpi_kw = int(getattr(config, "PDF_RENDER_DPI", 300))
    except (TypeError, ValueError):
        dpi_kw = None

    pdf_max_toks = int(getattr(config, "PDF_MAX_NEW_TOKENS", 1024))
    max_attempts = int(getattr(config, "OCR_PAGE_MAX_ATTEMPTS", 3))
    bar = "=" * int(getattr(config, "PDF_PAGE_SEPARATOR_BAR_LEN", 70))

    tmpdir, all_paths = render_pdf_pages_to_temp_pngs(
        pdf_path,
        max_pages=max(page_nums),
        zoom=config.PDF_RENDER_ZOOM,
        dpi=dpi_kw,
    )
    total = len(all_paths)
    page_map = {i + 1: p for i, p in enumerate(all_paths)}

    chunks: list[str] = []
    page_metrics: list[PageMetrics] = []
    t0 = time.perf_counter()

    try:
        for page_num in page_nums:
            if page_num not in page_map:
                continue
            pth = page_map[page_num]
            if save_pngs:
                dest = out_dir / f"page_{page_num:03d}.png"
                shutil.copy2(pth, dest)

            sep = f"\n{bar}\nPAGE {page_num}\n{bar}\n\n"
            chunks.append(sep)
            text, meta = ocr_pdf_page_with_retries(
                image_path=pth,
                pdf_path=pdf_path,
                page_num=page_num,
                total_pages=total,
                session_base=session_base,
                user_text=None,
                tmpdir=tmpdir,
                dpi_kw=dpi_kw,
                max_attempts=max_attempts,
                pdf_max_toks=pdf_max_toks,
            )
            chunks.append(text)
            page_metrics.append(score_page(page_num, text, meta))
    finally:
        cleanup_pdf_temp_dir(tmpdir)

    full_text = "".join(chunks)
    comp = composite_report_score(page_metrics)
    all_passed = all(
        p.passed
        and not p.truncated
        and p.rule_line_ratio < 0.05
        and (p.boq_rows >= 1 or p.score >= 0.52)
        for p in page_metrics
    )

    report = BenchmarkReport(
        pdf=pdf_path,
        pages_run=page_nums,
        config_snapshot=config_snapshot(),
        composite_score=comp,
        all_passed=all_passed,
        pages=page_metrics,
        duration_s=time.perf_counter() - t0,
        offload_detected=offload,
        notes=[f"device={device}"],
    )
    return full_text, report


def grid_configs() -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for rep in (1.08, 1.12, 1.15):
        for ngram in (3, 4):
            for toks in (1024, 1280):
                for dpi in (300, 360):
                    configs.append(
                        {
                            "OCR_REPETITION_PENALTY": rep,
                            "OCR_NO_REPEAT_NGRAM_SIZE": ngram,
                            "PDF_MAX_NEW_TOKENS": toks,
                            "OCR_TABLE_MAX_NEW_TOKENS": max(toks, 1280),
                            "PDF_RENDER_DPI": dpi,
                        }
                    )
    return configs


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark PDF OCR with BOQ metrics")
    parser.add_argument(
        "--pdf",
        default=str(
            ROOT
            / "goverment_policy/كشف+وقائمة+التوزيعات+-تجهيزات+حوسبية+مشاغل+التعليم+المهني+BTEC.pdf"
        ),
    )
    parser.add_argument("--pages", default="1-3", help="e.g. 1-3, 5, or all")
    parser.add_argument("--full", action="store_true", help="Run all pages")
    parser.add_argument("--out-dir", default=str(ROOT / "ocr_benchmark_out"))
    parser.add_argument("--no-cache", action="store_true", help="Ignored; always fresh per-page OCR")
    parser.add_argument("--grid", action="store_true", help="Grid search configs on selected pages")
    parser.add_argument("--save-pngs", action="store_true", default=True)
    args = parser.parse_args()

    pdf_path = str(Path(args.pdf).resolve())
    if not Path(pdf_path).is_file():
        print(f"PDF not found: {pdf_path}", file=sys.stderr)
        return 1

    import fitz

    total_pages = fitz.open(pdf_path).page_count
    fitz.open(pdf_path).close()
    page_nums = list(range(1, total_pages + 1)) if args.full else parse_page_range(args.pages, total_pages)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config.PDF_OCR_CACHE_ENABLED = False

    if args.grid:
        best_text = ""
        best_report: BenchmarkReport | None = None
        best_cfg: dict[str, Any] | None = None
        for i, overrides in enumerate(grid_configs()):
            print(f"[grid {i+1}/{len(grid_configs())}] {overrides}", flush=True)
            with config_overrides(overrides):
                text, report = run_pages(
                    pdf_path,
                    page_nums,
                    session_base=f"bench_grid_{i}",
                    out_dir=out_dir / f"grid_{i}",
                    save_pngs=False,
                )
            if best_report is None or report.composite_score > best_report.composite_score:
                best_text, best_report, best_cfg = text, report, overrides
        assert best_report is not None and best_cfg is not None
        (out_dir / "best_config.json").write_text(json.dumps(best_cfg, indent=2), encoding="utf-8")
        (out_dir / "ocr_output.txt").write_text(best_text, encoding="utf-8")
        (out_dir / "report.json").write_text(
            json.dumps(
                {
                    **asdict(best_report),
                    "pages": [asdict(p) for p in best_report.pages],
                    "best_config": best_cfg,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Best composite={best_report.composite_score:.3f} config={best_cfg}")
        return 0 if best_report.all_passed else 2

    text, report = run_pages(
        pdf_path,
        page_nums,
        session_base="bench_run",
        out_dir=out_dir,
        save_pngs=args.save_pngs,
    )
    (out_dir / "ocr_output.txt").write_text(text, encoding="utf-8")
    (out_dir / "report.json").write_text(
        json.dumps(
            {**asdict(report), "pages": [asdict(p) for p in report.pages]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Composite score: {report.composite_score:.3f} passed={report.all_passed} duration={report.duration_s:.1f}s")
    for p in report.pages:
        print(
            f"  page {p.page_num}: score={p.score:.2f} boq_rows={p.boq_rows} "
            f"trunc={p.truncated} profiles={p.profiles_used} reasons={p.reasons}"
        )
    return 0 if report.all_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
