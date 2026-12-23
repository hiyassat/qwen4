from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from app.config import settings
from app.evaluator.models import (
    CompanyFileRef,
    EvaluationRequestManifest,
    ExtractionLog,
    FileRef,
)
from app.evaluator.ocr_quality import assess_ocr_quality, is_image_file
from app.evaluator.qwen_bridge import check_qwen_available, extract_text_from_file


SUPPORTED_EXTENSIONS = {
    ".txt", ".md", ".docx", ".pdf",
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif",
}


@dataclass
class _ExtractJob:
    order: int
    path: Path
    title: str
    file_index: int
    session_base: str
    policy_side: str | None
    company_number: int | None
    block_type: str


class DocumentProcessor:
    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.run_dir = settings.evaluator_upload_dir / run_id
        self.files_dir = self.run_dir / "files"
        self.files_dir.mkdir(parents=True, exist_ok=True)

    def save_uploads(self, files: list[tuple[str, bytes]]) -> list[Path]:
        saved: list[Path] = []
        for i, (filename, data) in enumerate(files):
            suffix = Path(filename or f"file_{i}").suffix.lower()
            if suffix not in SUPPORTED_EXTENSIONS:
                raise ValueError(f"Unsupported file type {suffix!r} for {filename}")
            if len(data) > settings.evaluator_max_file_bytes:
                raise ValueError(f"File too large: {filename}")
            dest = self.files_dir / f"{i:03d}_{Path(filename or f'file_{i}').name}"
            dest.write_bytes(data)
            saved.append(dest)
        return saved

    def _enrich_block(self, block: dict, log: ExtractionLog) -> dict:
        block["ocr_quality"] = log.ocr_quality
        block["ocr_quality_notes"] = log.ocr_quality_notes
        block["is_image"] = is_image_file(log.path, log.title)
        return block

    def _extract_one(
        self,
        path: Path,
        title: str,
        file_index: int,
        session_base: str,
        *,
        policy_side: str | None = None,
        company_number: int | None = None,
    ) -> tuple[str, ExtractionLog]:
        ok, err = check_qwen_available()
        try:
            if ok:
                text, method, pipeline_meta = extract_text_from_file(
                    path, session_base=session_base
                )
            else:
                text, method, pipeline_meta = self._fallback_extract(path), "fallback_text", {}
            quality, notes = assess_ocr_quality(
                text,
                method=method,
                path=str(path),
                title=title,
                pipeline_meta=pipeline_meta or None,
            )
            log = ExtractionLog(
                file_index=file_index,
                title=title,
                path=str(path),
                chars=len(text),
                method=method,
                success=True,
                policy_side=policy_side,
                company_number=company_number,
                ocr_quality=quality,
                ocr_quality_notes=notes,
            )
            return text, log
        except Exception as exc:
            log = ExtractionLog(
                file_index=file_index,
                title=title,
                path=str(path),
                chars=0,
                method="error",
                success=False,
                error=str(exc) if ok else f"{err}; {exc}",
                policy_side=policy_side,
                company_number=company_number,
                ocr_quality="failed",
                ocr_quality_notes=str(exc) if ok else f"{err}; {exc}",
            )
            return "", log

    def _fallback_extract(self, path: Path) -> str:
        suf = path.suffix.lower()
        if suf in (".txt", ".md"):
            return path.read_text(encoding="utf-8", errors="replace")
        raise RuntimeError("Qwen OCR required for non-text files")

    def _run_extract_job(self, job: _ExtractJob) -> tuple[int, str, ExtractionLog, dict]:
        text, log = self._extract_one(
            job.path,
            job.title,
            job.file_index,
            job.session_base,
            policy_side=job.policy_side,
            company_number=job.company_number,
        )
        payload: dict = {
            "title": job.title,
            "type": job.block_type,
            "text": text,
            "path": str(job.path),
        }
        if job.company_number is not None:
            payload["company_number"] = job.company_number
        block = self._enrich_block(payload, log)
        return job.order, text, log, block

    def _extract_jobs_parallel(
        self,
        jobs: list[_ExtractJob],
        on_file_done: Callable[[str, str], None] | None = None,
    ) -> tuple[list[dict], list[ExtractionLog]]:
        if not jobs:
            return [], []

        workers = max(1, settings.evaluator_ocr_workers)
        blocks: list[dict | None] = [None] * len(jobs)
        logs: list[ExtractionLog | None] = [None] * len(jobs)

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="eval-ocr") as pool:
            futures = [pool.submit(self._run_extract_job, job) for job in jobs]
            for fut in as_completed(futures):
                order, _text, log, block = fut.result()
                blocks[order] = block
                logs[order] = log
                if on_file_done:
                    side = log.policy_side or (
                        f"company_{log.company_number}" if log.company_number else "file"
                    )
                    on_file_done(log.title, side)

        return [b for b in blocks if b is not None], [ln for ln in logs if ln is not None]

    def extract_policies(
        self,
        refs: list[FileRef],
        saved_paths: list[Path],
        *,
        side: str,
        session_base: str,
        on_file_done: Callable[[str, str], None] | None = None,
    ) -> tuple[list[dict], list[ExtractionLog]]:
        jobs: list[_ExtractJob] = []
        for i, ref in enumerate(refs):
            if ref.file_index >= len(saved_paths):
                raise ValueError(f"Invalid file_index {ref.file_index} for {side} policy")
            jobs.append(
                _ExtractJob(
                    order=i,
                    path=saved_paths[ref.file_index],
                    title=ref.title,
                    file_index=ref.file_index,
                    session_base=f"{session_base}_{side}_{ref.file_index}",
                    policy_side=side,
                    company_number=None,
                    block_type=side,
                )
            )
        return self._extract_jobs_parallel(jobs, on_file_done)

    def extract_company_files(
        self,
        refs: list[CompanyFileRef],
        saved_paths: list[Path],
        *,
        company_id: int,
        session_base: str,
        on_file_done: Callable[[str, str], None] | None = None,
    ) -> tuple[list[dict], list[ExtractionLog]]:
        jobs: list[_ExtractJob] = []
        order = 0
        for ref in refs:
            if ref.company_id != company_id:
                continue
            if ref.file_index >= len(saved_paths):
                raise ValueError(f"Invalid file_index {ref.file_index} for company {company_id}")
            jobs.append(
                _ExtractJob(
                    order=order,
                    path=saved_paths[ref.file_index],
                    title=ref.title,
                    file_index=ref.file_index,
                    session_base=f"{session_base}_co{company_id}_{ref.file_index}",
                    policy_side=None,
                    company_number=company_id,
                    block_type="company",
                )
            )
            order += 1
        return self._extract_jobs_parallel(jobs, on_file_done)

    @staticmethod
    def count_extractable_files(manifest: EvaluationRequestManifest) -> int:
        total = len(manifest.public_policies) + len(manifest.private_policies)
        for company in manifest.companies:
            total += sum(1 for ref in manifest.company_files if ref.company_id == company.company_id)
        return total

    def build_blocks(
        self,
        manifest: EvaluationRequestManifest,
        saved_paths: list[Path],
        session_base: str,
        *,
        on_file_done: Callable[[str, str], None] | None = None,
    ):
        jobs: list[_ExtractJob] = []
        order = 0

        for ref in manifest.public_policies:
            if ref.file_index >= len(saved_paths):
                raise ValueError(f"Invalid file_index {ref.file_index} for public policy")
            jobs.append(
                _ExtractJob(
                    order=order,
                    path=saved_paths[ref.file_index],
                    title=ref.title,
                    file_index=ref.file_index,
                    session_base=f"{session_base}_public_{ref.file_index}",
                    policy_side="public",
                    company_number=None,
                    block_type="public",
                )
            )
            order += 1

        for ref in manifest.private_policies:
            if ref.file_index >= len(saved_paths):
                raise ValueError(f"Invalid file_index {ref.file_index} for private policy")
            jobs.append(
                _ExtractJob(
                    order=order,
                    path=saved_paths[ref.file_index],
                    title=ref.title,
                    file_index=ref.file_index,
                    session_base=f"{session_base}_private_{ref.file_index}",
                    policy_side="private",
                    company_number=None,
                    block_type="private",
                )
            )
            order += 1

        for company in manifest.companies:
            for ref in manifest.company_files:
                if ref.company_id != company.company_id:
                    continue
                if ref.file_index >= len(saved_paths):
                    raise ValueError(f"Invalid file_index {ref.file_index} for company {company.company_id}")
                jobs.append(
                    _ExtractJob(
                        order=order,
                        path=saved_paths[ref.file_index],
                        title=ref.title,
                        file_index=ref.file_index,
                        session_base=f"{session_base}_co{company.company_id}_{ref.file_index}",
                        policy_side=None,
                        company_number=company.company_id,
                        block_type="company",
                    )
                )
                order += 1

        all_blocks, all_logs = self._extract_jobs_parallel(jobs, on_file_done)

        public_blocks = [b for b in all_blocks if b.get("type") == "public"]
        private_blocks = [b for b in all_blocks if b.get("type") == "private"]
        company_blocks: dict[int, list[dict]] = {c.company_id: [] for c in manifest.companies}
        for block in all_blocks:
            cid = block.get("company_number")
            if block.get("type") == "company" and cid in company_blocks:
                company_blocks[cid].append(block)

        return public_blocks, private_blocks, company_blocks, all_logs
