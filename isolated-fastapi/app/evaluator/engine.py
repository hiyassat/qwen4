from __future__ import annotations

import json
import threading
from typing import Any

from app.agent.audit import audit_logger
from app.agent.llm import llm_client
from app.config import settings
from app.evaluator.criteria import (
    align_company_result,
    extract_criteria_matrix,
    merge_retry_into_result,
    missing_criteria,
    parse_and_align_company_evaluation,
    retry_missing_evaluations,
    rule_based_criteria,
)
from app.evaluator.document_processor import DocumentProcessor
from app.evaluator.models import (
    CompanyEvaluationResult,
    CompanyInput,
    EvaluationCriterion,
    EvaluatorProgress,
    EvaluatorRun,
    EvaluatorRunStatus,
    EvaluationRequestManifest,
    EvaluationRequestSnapshot,
    PolicyEvaluation,
    utcnow,
)
from app.evaluator.ocr_quality import format_ocr_warnings
from app.evaluator.prompts import (
    EVALUATOR_JSON_RETRY,
    EVALUATOR_SYSTEM,
    EVALUATOR_USER_TEMPLATE,
    LANGUAGE_HINTS,
)
from app.evaluator.qwen_bridge import check_qwen_available
from app.evaluator.scoring import apply_scoring_layer
from app.evaluator.store import EvaluatorRunStore
from app.evaluator.tokens import criteria_batch_size, output_tokens_for_criteria


def _format_policy_block(blocks: list[dict]) -> str:
    if not blocks:
        return "(none)"
    parts: list[str] = []
    for b in blocks:
        text = (b.get("text") or "").strip()
        if len(text) > settings.evaluator_max_policy_chars:
            text = text[: settings.evaluator_max_policy_chars] + "\n[… truncated …]"
        parts.append(f"### {b['title']} ({b['type']})\n{text}")
    return "\n\n".join(parts)


def _format_criteria_block(criteria: list[EvaluationCriterion]) -> str:
    payload = [c.model_dump() for c in criteria]
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _format_company_block(blocks: list[dict]) -> str:
    if not blocks:
        return "(no company evidence files)"
    parts: list[str] = []
    for b in blocks:
        text = (b.get("text") or "").strip()
        if len(text) > settings.evaluator_max_document_chars:
            text = text[: settings.evaluator_max_document_chars] + "\n[… truncated …]"
        parts.append(f"### {b['title']}\n{text}")
    return "\n\n".join(parts)


def _build_messages(
    company: CompanyInput,
    criteria: list[EvaluationCriterion],
    public_blocks: list[dict],
    private_blocks: list[dict],
    company_blocks: list[dict],
    output_language: str,
) -> list[dict[str, Any]]:
    lang = output_language if output_language in LANGUAGE_HINTS else "match_document"
    user_body = EVALUATOR_USER_TEMPLATE.format(
        company_json=json.dumps(company.model_dump(), ensure_ascii=False),
        criteria_block=_format_criteria_block(criteria),
        public_block=_format_policy_block(public_blocks),
        private_block=_format_policy_block(private_blocks),
        company_block=_format_company_block(company_blocks),
        ocr_warnings=format_ocr_warnings(public_blocks + private_blocks + company_blocks),
        language_hint=LANGUAGE_HINTS[lang],
    )
    return [
        {"role": "system", "content": [{"type": "text", "text": EVALUATOR_SYSTEM}]},
        {"role": "user", "content": [{"type": "text", "text": user_body}]},
    ]


def _evaluate_company_once(
    company: CompanyInput,
    criteria: list[EvaluationCriterion],
    public_blocks: list[dict],
    private_blocks: list[dict],
    company_blocks: list[dict],
    output_language: str,
    session_id: str,
) -> CompanyEvaluationResult:
    if llm_client.provider == "rule_based":
        return align_company_result(
            _rule_based_evaluation(company, criteria, company_blocks),
            criteria,
        )

    token_budget = output_tokens_for_criteria(len(criteria))
    messages = _build_messages(
        company, criteria, public_blocks, private_blocks, company_blocks, output_language
    )
    answer = llm_client.chat_messages(
        messages,
        session_id=session_id,
        max_new_tokens=token_budget,
    )
    try:
        result = parse_and_align_company_evaluation(answer, criteria)
    except (json.JSONDecodeError, ValueError):
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
        messages.append({"role": "user", "content": [{"type": "text", "text": EVALUATOR_JSON_RETRY}]})
        answer2 = llm_client.chat_messages(
            messages,
            session_id=f"{session_id}_retry",
            max_new_tokens=token_budget,
        )
        result = parse_and_align_company_evaluation(answer2, criteria)

    gap = missing_criteria(result, criteria)
    if gap:
        retry_evals = retry_missing_evaluations(
            company,
            gap,
            public_blocks,
            private_blocks,
            company_blocks,
            output_language,
            session_id,
        )
        result = merge_retry_into_result(result, retry_evals, criteria)
    return result


def _evaluate_company(
    company: CompanyInput,
    criteria: list[EvaluationCriterion],
    public_blocks: list[dict],
    private_blocks: list[dict],
    company_blocks: list[dict],
    output_language: str,
    session_id: str,
) -> CompanyEvaluationResult:
    batch = criteria_batch_size()
    if len(criteria) <= batch or llm_client.provider == "rule_based":
        return _evaluate_company_once(
            company, criteria, public_blocks, private_blocks, company_blocks, output_language, session_id
        )

    combined: list[PolicyEvaluation] = []
    for i in range(0, len(criteria), batch):
        chunk = criteria[i : i + batch]
        partial = _evaluate_company_once(
            company,
            chunk,
            public_blocks,
            private_blocks,
            company_blocks,
            output_language,
            f"{session_id}_b{i // batch}",
        )
        combined.extend(partial.policy_evaluations)

    merged = CompanyEvaluationResult(
        company_id=company.company_id,
        company_name=company.company_name,
        overall_score=0,
        status="partially_compliant",
        policy_evaluations=combined,
    )
    return align_company_result(merged, criteria)


def _rule_based_evaluation(
    company: CompanyInput,
    criteria: list[EvaluationCriterion],
    company_blocks: list[dict],
) -> CompanyEvaluationResult:
    """Fallback when neither Qwen nor external LLM is configured."""
    has_evidence = any((cb.get("text") or "").strip() for cb in company_blocks)
    evals: list[PolicyEvaluation] = []
    for c in criteria:
        score = 50 if has_evidence else 0
        status = "partially_met" if has_evidence else "not_met"
        evals.append(
            PolicyEvaluation(
                criterion_id=c.criterion_id,
                policy_title=c.policy_title,
                policy_type=c.policy_type,
                compliance_status=status,
                score=score,
                gaps_identified="" if has_evidence else "No evidence found in company files.",
                recommendations="Provide documented proof of compliance." if not has_evidence else "",
            )
        )
    overall = sum(e.score for e in evals) / len(evals) if evals else 0.0
    if overall >= 80:
        st = "compliant"
    elif overall >= 40:
        st = "partially_compliant"
    else:
        st = "non_compliant"
    return CompanyEvaluationResult(
        company_id=company.company_id,
        company_name=company.company_name,
        overall_score=round(overall, 1),
        status=st,
        policy_evaluations=evals,
    )


def _format_report(criteria: list[EvaluationCriterion], results: list[CompanyEvaluationResult]) -> str:
    lines = ["=== Evaluator Compliance Matrix ===", ""]
    lines.append(f"Criteria count: {len(criteria)} (same policy_title for all companies)")
    lines.append("")
    for r in results:
        lines.append(f"Company {r.company_id}: {r.company_name}")
        tech = r.technical_score if r.technical_score is not None else r.overall_score
        lines.append(
            f"  Technical: {tech}% | Financial: {r.financial_score} | "
            f"Weighted: {r.weighted_overall_score} | Admin: {r.administrative_status} | Status: {r.status}"
        )
        lines.append(
            f"  Risk: {r.risk_score} | Completeness: {r.completeness_score} | Confidence: {r.confidence_score}"
        )
        for pe in r.policy_evaluations:
            cid = f" [{pe.criterion_id}]" if pe.criterion_id else ""
            lines.append(f"  - [{pe.policy_type}]{cid} {pe.policy_title}: {pe.compliance_status} ({pe.score}%)")
            if pe.gaps_identified:
                lines.append(f"    Gap: {pe.gaps_identified[:200]}")
        if r.strengths:
            lines.append(f"  Strengths: {r.strengths[:300]}")
        if r.weaknesses:
            lines.append(f"  Weaknesses: {r.weaknesses[:300]}")
        lines.append("")
    return "\n".join(lines)


def _company_filenames_from_manifest(manifest: EvaluationRequestManifest) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for ref in manifest.company_files:
        out.setdefault(ref.company_id, []).append(ref.title)
    return out


class EvaluatorEngine:
    def __init__(self) -> None:
        self._runs: dict[str, EvaluatorRun] = {}
        self._lock = threading.Lock()
        self._store = EvaluatorRunStore()
        for run in self._store.list_runs():
            self._runs[run.id] = run

    def get_run(self, run_id: str) -> EvaluatorRun | None:
        with self._lock:
            cached = self._runs.get(run_id)
        if cached:
            return cached
        loaded = self._store.load(run_id)
        if loaded:
            with self._lock:
                self._runs[run_id] = loaded
            return loaded
        return None

    def list_runs(self, limit: int = 50) -> list[EvaluatorRun]:
        with self._lock:
            if self._runs:
                runs = sorted(self._runs.values(), key=lambda r: r.created_at, reverse=True)
            else:
                runs = self._store.list_runs()
                for run in runs:
                    self._runs[run.id] = run
        return runs[:limit]

    def clear_all_runs(self, *, delete_uploads: bool = True) -> int:
        import shutil

        with self._lock:
            count = len(self._runs)
            self._runs.clear()

        self._store.delete_all()

        if delete_uploads and settings.evaluator_upload_dir.exists():
            for child in settings.evaluator_upload_dir.iterdir():
                if child.is_dir() and child.name != "runs":
                    shutil.rmtree(child, ignore_errors=True)
                elif child.is_file():
                    child.unlink(missing_ok=True)
        return count

    def _set_progress(
        self,
        run: EvaluatorRun,
        *,
        percent: float,
        phase: str,
        message: str,
        current_file: str | None = None,
        files_done: int | None = None,
        files_total: int | None = None,
        companies_done: int | None = None,
        companies_total: int | None = None,
        criteria_count: int | None = None,
    ) -> None:
        p = run.progress
        run.progress = EvaluatorProgress(
            percent=round(min(100.0, max(0.0, percent)), 1),
            phase=phase,
            message=message,
            current_file=current_file,
            files_total=files_total if files_total is not None else p.files_total,
            files_done=files_done if files_done is not None else p.files_done,
            companies_total=companies_total if companies_total is not None else p.companies_total,
            companies_done=companies_done if companies_done is not None else p.companies_done,
            criteria_count=criteria_count if criteria_count is not None else p.criteria_count,
        )

    def _save(self, run: EvaluatorRun) -> None:
        run.updated_at = utcnow()
        with self._lock:
            self._runs[run.id] = run
        self._store.save(run)

    def start_run_async(
        self,
        request: EvaluationRequestSnapshot,
        manifest: EvaluationRequestManifest,
        file_payloads: list[tuple[str, bytes]],
    ) -> EvaluatorRun:
        run = EvaluatorRun(
            request=request,
            manifest=manifest,
            evaluation_settings=manifest.evaluation_settings,
        )
        qwen_ok, _ = check_qwen_available()
        run.qwen_available = qwen_ok
        files_total = DocumentProcessor.count_extractable_files(manifest)
        companies_total = len(manifest.companies)
        self._set_progress(
            run,
            percent=1.0,
            phase="pending",
            message="Run queued",
            files_total=files_total,
            companies_total=companies_total,
        )
        self._save(run)
        audit_logger.log("evaluator_started", {"run_id": run.id, "companies": companies_total}, run_id=run.id)

        thread = threading.Thread(
            target=self._execute_run,
            args=(run.id, manifest, file_payloads),
            name=f"evaluator-{run.id[:8]}",
            daemon=True,
        )
        thread.start()
        return run

    def _execute_run(
        self,
        run_id: str,
        manifest: EvaluationRequestManifest,
        file_payloads: list[tuple[str, bytes]],
    ) -> None:
        run = self.get_run(run_id)
        if not run:
            return

        files_total = DocumentProcessor.count_extractable_files(manifest)
        companies_total = len(manifest.companies)
        extract_weight = 55.0
        criteria_weight = 10.0
        evaluate_weight = 35.0

        try:
            run.status = EvaluatorRunStatus.EXTRACTING
            self._set_progress(
                run,
                percent=2.0,
                phase="extracting",
                message="Saving uploaded files",
                files_total=files_total,
                companies_total=companies_total,
            )
            self._save(run)

            processor = DocumentProcessor(run_id)
            saved_paths = processor.save_uploads(file_payloads)

            files_done = 0

            def on_file_done(title: str, side: str) -> None:
                nonlocal files_done
                files_done += 1
                pct = 5.0 + (files_done / max(files_total, 1)) * extract_weight
                self._set_progress(
                    run,
                    percent=pct,
                    phase="extracting",
                    message=f"OCR / extract ({side})",
                    current_file=title,
                    files_done=files_done,
                    files_total=files_total,
                )
                self._save(run)

            session_base = f"eval_{run_id[:8]}"
            public_blocks, private_blocks, company_blocks_map, logs = processor.build_blocks(
                manifest,
                saved_paths,
                session_base,
                on_file_done=on_file_done,
            )
            run.extraction_logs = logs
            self._set_progress(
                run,
                percent=5.0 + extract_weight,
                phase="extracting",
                message="Extraction complete",
                files_done=files_total,
                current_file=None,
            )
            self._save(run)

            run.status = EvaluatorRunStatus.EVALUATING
            self._set_progress(
                run,
                percent=5.0 + extract_weight + 1.0,
                phase="criteria",
                message="Extracting criteria matrix",
                files_done=files_total,
            )
            self._save(run)

            criteria = extract_criteria_matrix(
                public_blocks,
                private_blocks,
                manifest.output_language,
                session_id=session_base,
            )
            if not criteria:
                criteria = rule_based_criteria(public_blocks, private_blocks)
            run.criteria_matrix = criteria
            self._set_progress(
                run,
                percent=5.0 + extract_weight + criteria_weight,
                phase="criteria",
                message=f"Criteria ready ({len(criteria)} items)",
                criteria_count=len(criteria),
            )
            self._save(run)
            audit_logger.log(
                "evaluator_criteria_extracted",
                {"count": len(criteria), "public": sum(1 for c in criteria if c.policy_type == "public")},
                run_id=run_id,
            )

            results: list[CompanyEvaluationResult] = []
            for idx, company in enumerate(manifest.companies):
                co_blocks = company_blocks_map.get(company.company_id, [])
                self._set_progress(
                    run,
                    percent=5.0 + extract_weight + criteria_weight + (idx / max(companies_total, 1)) * evaluate_weight,
                    phase="evaluating",
                    message=f"Evaluating company {company.company_id}: {company.company_name}",
                    companies_done=idx,
                    criteria_count=len(criteria),
                )
                self._save(run)

                result = _evaluate_company(
                    company,
                    criteria,
                    public_blocks,
                    private_blocks,
                    co_blocks,
                    manifest.output_language,
                    session_id=f"{session_base}_c{company.company_id}",
                )
                results.append(result)
                self._set_progress(
                    run,
                    percent=5.0 + extract_weight + criteria_weight + ((idx + 1) / max(companies_total, 1)) * evaluate_weight,
                    phase="evaluating",
                    message=f"Finished company {company.company_id}",
                    companies_done=idx + 1,
                )
                self._save(run)
                audit_logger.log(
                    "evaluator_company_done",
                    {
                        "company_id": company.company_id,
                        "score": result.overall_score,
                        "criteria_evaluated": len(result.policy_evaluations),
                    },
                    run_id=run_id,
                )

            company_filenames = _company_filenames_from_manifest(manifest)
            results, scoring_notes = apply_scoring_layer(
                results,
                manifest.companies,
                manifest.evaluation_settings,
                logs,
                run.progress,
                criteria,
                company_filenames,
            )
            run.scoring_notes = scoring_notes

            run.results = results
            run.report_text = _format_report(criteria, results)
            run.status = EvaluatorRunStatus.COMPLETED
            run.completed_at = utcnow()
            self._set_progress(
                run,
                percent=100.0,
                phase="completed",
                message="Evaluation complete",
                companies_done=companies_total,
                files_done=files_total,
                criteria_count=len(criteria),
                current_file=None,
            )
            audit_logger.log(
                "evaluator_completed",
                {
                    "companies": len(results),
                    "technical_scores": [r.technical_score or r.overall_score for r in results],
                    "weighted_scores": [r.weighted_overall_score for r in results],
                    "admin_statuses": [r.administrative_status for r in results],
                },
                run_id=run_id,
            )
        except Exception as exc:
            run.status = EvaluatorRunStatus.FAILED
            run.error = str(exc)
            self._set_progress(run, percent=run.progress.percent, phase="failed", message=str(exc))
            audit_logger.log("evaluator_failed", {"error": str(exc)}, run_id=run_id)
        self._save(run)


evaluator_engine = EvaluatorEngine()
