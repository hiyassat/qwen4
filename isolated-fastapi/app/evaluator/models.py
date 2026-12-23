from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class EvaluatorRunStatus(str, Enum):
    PENDING = "pending"
    EXTRACTING = "extracting"
    EVALUATING = "evaluating"
    COMPLETED = "completed"
    FAILED = "failed"


class EvaluationSettings(BaseModel):
    bond_percentage: float = Field(default=5.0, ge=0.0, le=100.0)
    tender_estimated_value: float | None = Field(default=None, ge=0.0)
    tech_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    fin_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    require_bond_proof_document: bool = True


class CompanyInfo(BaseModel):
    company_number: int = Field(..., ge=1)
    company_name: str = Field(..., min_length=1)
    bid_bond_value: float | None = Field(default=None, ge=0.0)
    financial_bid_value: float | None = Field(default=None, gt=0.0)
    has_bond_proof_document: bool | None = None


class CompanyWithFiles(BaseModel):
    """Company + list of uploaded file names."""

    company_number: int
    company_name: str
    files: list[str] = Field(default_factory=list)
    bid_bond_value: float | None = None
    financial_bid_value: float | None = None
    has_bond_proof_document: bool | None = None


class EvaluationRequest(BaseModel):
    """
    Evaluator input shape:

        public_policies:  [file, file, ...]   ← multipart list
        private_policies: [file, file, ...]   ← multipart list
        companies: [
            company_1: [file, file, ...],     ← multipart company_1_files
            company_2: [file, ...],           ← multipart company_2_files
        ]

    JSON `companies` field only carries company_number + company_name.
    All documents are uploaded as file lists.
    """

    companies: list[CompanyInfo] = Field(default_factory=list)
    output_language: str = Field(default="match_document", description="match_document | ar | en")
    evaluation_settings: EvaluationSettings = Field(default_factory=EvaluationSettings)


class EvaluationRequestSnapshot(BaseModel):
    """What was submitted (file names per list)."""

    public_policies: list[str] = Field(default_factory=list)
    private_policies: list[str] = Field(default_factory=list)
    companies: list[CompanyWithFiles] = Field(default_factory=list)
    output_language: str = "match_document"
    evaluation_settings: EvaluationSettings = Field(default_factory=EvaluationSettings)


# Internal flat index for OCR pipeline
class CompanyInput(BaseModel):
    company_id: int
    company_name: str
    bid_bond_value: float | None = None
    financial_bid_value: float | None = None
    has_bond_proof_document: bool | None = None


class FileRef(BaseModel):
    title: str
    file_index: int = Field(..., ge=0)


class CompanyFileRef(BaseModel):
    company_id: int
    title: str
    file_index: int = Field(..., ge=0)


class EvaluationRequestManifest(BaseModel):
    companies: list[CompanyInput] = Field(..., min_length=1)
    public_policies: list[FileRef] = Field(default_factory=list)
    private_policies: list[FileRef] = Field(default_factory=list)
    company_files: list[CompanyFileRef] = Field(default_factory=list)
    output_language: str = Field(default="match_document")
    evaluation_settings: EvaluationSettings = Field(default_factory=EvaluationSettings)


class EvaluationCriterion(BaseModel):
    """Canonical policy item — same titles for every company."""

    criterion_id: str
    policy_title: str
    policy_type: str
    source_document: str = ""
    requirement: str = ""
    source_kind: str = "segment"  # file | segment | image
    ocr_quality: str = "good"  # good | low | poor | failed


class PolicyEvaluation(BaseModel):
    criterion_id: str = ""
    policy_title: str
    policy_type: str
    compliance_status: str
    score: int = Field(..., ge=0, le=100)
    gaps_identified: str = ""
    recommendations: str = ""


class CompanyEvaluationResult(BaseModel):
    company_id: int
    company_name: str
    overall_score: float = Field(..., ge=0, le=100)
    technical_score: float | None = Field(default=None, ge=0, le=100)
    financial_score: float | None = Field(default=None, ge=0, le=100)
    weighted_overall_score: float | None = Field(default=None, ge=0, le=100)
    administrative_status: str = "insufficient_data"
    administrative_excluded: bool = False
    status: str
    risk_score: int = Field(default=0, ge=0, le=100)
    completeness_score: int = Field(default=0, ge=0, le=100)
    confidence_score: int = Field(default=0, ge=0, le=100)
    strengths: str = ""
    weaknesses: str = ""
    risk_details: str = ""
    policy_evaluations: list[PolicyEvaluation] = Field(default_factory=list)


class EvaluatorProgress(BaseModel):
    percent: float = Field(0.0, ge=0.0, le=100.0)
    phase: str = "pending"
    message: str = ""
    current_file: str | None = None
    files_total: int = 0
    files_done: int = 0
    companies_total: int = 0
    companies_done: int = 0
    criteria_count: int = 0


class ExtractionLog(BaseModel):
    file_index: int
    title: str
    path: str
    chars: int
    method: str
    success: bool
    error: str | None = None
    company_number: int | None = None
    policy_side: str | None = None
    ocr_quality: str = "good"
    ocr_quality_notes: str = ""


class EvaluatorRun(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    status: EvaluatorRunStatus = EvaluatorRunStatus.PENDING
    progress: EvaluatorProgress = Field(default_factory=EvaluatorProgress)
    request: EvaluationRequestSnapshot | None = None
    manifest: EvaluationRequestManifest | None = None
    criteria_matrix: list[EvaluationCriterion] = Field(default_factory=list)
    results: list[CompanyEvaluationResult] = Field(default_factory=list)
    extraction_logs: list[ExtractionLog] = Field(default_factory=list)
    evaluation_settings: EvaluationSettings = Field(default_factory=EvaluationSettings)
    scoring_notes: list[str] = Field(default_factory=list)
    report_text: str | None = None
    error: str | None = None
    qwen_available: bool = False
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    completed_at: datetime | None = None


class EvaluatorRunResponse(BaseModel):
    run_id: str
    status: EvaluatorRunStatus
    message: str
    request: EvaluationRequestSnapshot | None = None


@dataclass
class EvaluationFileBundle:
    public_files: list[tuple[str, bytes]] = field(default_factory=list)
    private_files: list[tuple[str, bytes]] = field(default_factory=list)
    company_files: dict[int, list[tuple[str, bytes]]] = field(default_factory=dict)
