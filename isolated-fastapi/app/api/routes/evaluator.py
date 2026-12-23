import json
import re

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from app.config import settings
from app.evaluator.engine import evaluator_engine
from app.evaluator.governance import governance_template
from app.evaluator.models import (
    CompanyInfo,
    EvaluationFileBundle,
    EvaluationRequest,
    EvaluationSettings,
    EvaluatorRun,
    EvaluatorRunResponse,
)
from app.evaluator.qwen_bridge import check_qwen_available
from app.evaluator.request_builder import build_manifest_and_payloads, infer_companies_from_bundle

router = APIRouter(prefix="/evaluator", tags=["evaluator"])

_COMPANY_FILES_RE = re.compile(r"^company_(\d+)_files$")


async def _read_uploads(uploads: list[UploadFile]) -> list[tuple[str, bytes]]:
    out: list[tuple[str, bytes]] = []
    for upload in uploads:
        data = await upload.read()
        out.append((upload.filename or "file", data))
    return out


async def _parse_company_files(request: Request) -> dict[int, list[tuple[str, bytes]]]:
    form = await request.form()
    company_map: dict[int, list[tuple[str, bytes]]] = {}
    for key, value in form.multi_items():
        m = _COMPANY_FILES_RE.match(key)
        if not m or not hasattr(value, "read"):
            continue
        num = int(m.group(1))
        data = await value.read()
        company_map.setdefault(num, []).append((value.filename or "file", data))
    return company_map


@router.get("/governance-template")
def get_governance_template() -> dict:
    return governance_template()


@router.get("/status")
def evaluator_status() -> dict:
    qwen_ok, qwen_err = check_qwen_available()
    from app.agent.llm import llm_client

    return {
        "evaluator": "The Evaluator Engine",
        "llm_provider": llm_client.provider,
        "llm_model": settings.qwen_model_name if llm_client.provider == "qwen" else settings.llm_model,
        "qwen_available": qwen_ok,
        "qwen_error": qwen_err,
        "supported_extensions": [".txt", ".md", ".docx", ".pdf", ".png", ".jpg", ".jpeg", ".webp", ".gif"],
        "endpoint": "POST /evaluator/run",
        "shape": {
            "public_policies": "[file, file, ...]",
            "private_policies": "[file, file, ...]",
            "companies": [
                {"company_number": 1, "company_name": "...", "files": "→ company_1_files[]"},
                {"company_number": 2, "company_name": "...", "files": "→ company_2_files[]"},
            ],
        },
        "multipart_fields": {
            "companies": 'Optional JSON: [{"company_number":1,"company_name":"...","bid_bond_value":5000,"financial_bid_value":95000}]',
            "evaluation_settings": 'Optional JSON: {"bond_percentage":5,"tender_estimated_value":100000,"tech_weight":0.7,"fin_weight":0.3}',
            "public_policies": "List of public policy files",
            "private_policies": "List of private policy files",
            "company_{N}_files": "List of files for company number N",
        },
        "scoring_features": {
            "administrative_compliance": True,
            "financial_relative_score": True,
            "weighted_overall": True,
            "summary_fields": [
                "risk_score",
                "completeness_score",
                "confidence_score",
                "strengths",
                "weaknesses",
                "risk_details",
            ],
        },
        "performance": {
            "ocr_workers": settings.evaluator_ocr_workers,
            "gpu_max_concurrent": settings.evaluator_gpu_max_concurrent,
            "ocr_cache_enabled": settings.evaluator_ocr_cache_enabled,
            "ocr_cache_dir": str(settings.evaluator_ocr_cache_dir),
            "ocr_cache_version": settings.evaluator_ocr_cache_version,
            "image_ocr_max_attempts": settings.evaluator_image_ocr_max_attempts,
            "image_ocr_max_tokens": settings.qwen_image_ocr_max_tokens,
            "runs_persisted": settings.evaluator_persist_runs,
            "prewarm_qwen": settings.evaluator_prewarm_qwen,
        },
    }


@router.post("/run", response_model=EvaluatorRunResponse)
async def run_evaluator(
    request: Request,
    companies: str = Form(
        default="[]",
        description='JSON list: [{"company_number":1,"company_name":"شركة 1"}, ...] — optional if company_N_files uploaded',
    ),
    output_language: str = Form(default="match_document"),
    evaluation_settings: str = Form(
        default="{}",
        description='Optional JSON: {"bond_percentage":5,"tender_estimated_value":100000,"tech_weight":0.7,"fin_weight":0.3}',
    ),
    public_policies: list[UploadFile] = File(
        default=[],
        description="Public policy files (list)",
    ),
    private_policies: list[UploadFile] = File(
        default=[],
        description="Private policy files (list)",
    ),
) -> EvaluatorRunResponse:
    try:
        company_list = [CompanyInfo.model_validate(c) for c in json.loads(companies or "[]")]
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid companies JSON: {exc}") from exc

    try:
        settings_obj = EvaluationSettings.model_validate(json.loads(evaluation_settings or "{}"))
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid evaluation_settings JSON: {exc}") from exc

    eval_request = EvaluationRequest(
        companies=company_list,
        output_language=output_language,
        evaluation_settings=settings_obj,
    )

    try:
        bundle = EvaluationFileBundle(
            public_files=await _read_uploads(public_policies),
            private_files=await _read_uploads(private_policies),
            company_files=await _parse_company_files(request),
        )
        if not eval_request.companies:
            eval_request.companies = infer_companies_from_bundle(bundle)

        manifest, file_payloads, snapshot = build_manifest_and_payloads(
            eval_request.companies,
            bundle,
            eval_request.output_language,
            eval_request.evaluation_settings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    run = evaluator_engine.start_run_async(snapshot, manifest, file_payloads)
    return EvaluatorRunResponse(
        run_id=run.id,
        status=run.status,
        message="Evaluator run started. Poll GET /evaluator/runs/{run_id} for results.",
        request=snapshot,
    )


@router.delete("/runs")
def clear_evaluator_runs() -> dict:
    removed = evaluator_engine.clear_all_runs(delete_uploads=True)
    return {"cleared": removed, "message": "All evaluator runs removed."}


@router.get("/runs", response_model=list[EvaluatorRun])
def list_evaluator_runs(limit: int = 50) -> list[EvaluatorRun]:
    return evaluator_engine.list_runs(limit=limit)


@router.get("/runs/{run_id}", response_model=EvaluatorRun)
def get_evaluator_run(run_id: str) -> EvaluatorRun:
    run = evaluator_engine.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Evaluator run not found")
    return run
