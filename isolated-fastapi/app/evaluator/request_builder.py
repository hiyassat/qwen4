from pathlib import Path

from app.evaluator.models import (
    CompanyFileRef,
    CompanyInfo,
    CompanyInput,
    CompanyWithFiles,
    EvaluationFileBundle,
    EvaluationRequest,
    EvaluationRequestManifest,
    EvaluationRequestSnapshot,
    EvaluationSettings,
    FileRef,
)


def title_from_filename(filename: str) -> str:
    stem = Path(filename or "document").stem
    return stem or "document"


def infer_companies_from_bundle(bundle: EvaluationFileBundle) -> list[CompanyInfo]:
    return [
        CompanyInfo(company_number=num, company_name=f"Company {num}")
        for num in sorted(bundle.company_files.keys())
    ]


def build_snapshot(
    companies: list[CompanyInfo],
    bundle: EvaluationFileBundle,
    output_language: str,
    evaluation_settings: EvaluationSettings | None = None,
) -> EvaluationRequestSnapshot:
    company_rows: list[CompanyWithFiles] = []
    for co in companies:
        files = [name for name, _ in bundle.company_files.get(co.company_number, [])]
        company_rows.append(
            CompanyWithFiles(
                company_number=co.company_number,
                company_name=co.company_name,
                files=files,
                bid_bond_value=co.bid_bond_value,
                financial_bid_value=co.financial_bid_value,
                has_bond_proof_document=co.has_bond_proof_document,
            )
        )
    return EvaluationRequestSnapshot(
        public_policies=[name for name, _ in bundle.public_files],
        private_policies=[name for name, _ in bundle.private_files],
        companies=company_rows,
        output_language=output_language,
        evaluation_settings=evaluation_settings or EvaluationSettings(),
    )


def validate_bundle(companies: list[CompanyInfo], bundle: EvaluationFileBundle) -> None:
    if not companies:
        raise ValueError("At least one company is required (JSON companies[] or company_{N}_files uploads)")
    for co in companies:
        files = bundle.company_files.get(co.company_number, [])
        if not files:
            raise ValueError(
                f"company {co.company_number} has no files — upload list to company_{co.company_number}_files"
            )
    uploaded_nums = set(bundle.company_files.keys())
    declared_nums = {c.company_number for c in companies}
    extra = uploaded_nums - declared_nums
    if extra:
        raise ValueError(
            f"Files uploaded for company_{min(extra)}_files but company {min(extra)} missing in companies JSON"
        )
    if not bundle.public_files and not bundle.private_files and not any(bundle.company_files.values()):
        raise ValueError("At least one file required in public_policies, private_policies, or company_{N}_files")


def build_manifest_and_payloads(
    companies: list[CompanyInfo],
    bundle: EvaluationFileBundle,
    output_language: str,
    evaluation_settings: EvaluationSettings | None = None,
) -> tuple[EvaluationRequestManifest, list[tuple[str, bytes]], EvaluationRequestSnapshot]:
    validate_bundle(companies, bundle)
    settings = evaluation_settings or EvaluationSettings()

    all_payloads: list[tuple[str, bytes]] = []
    public_refs: list[FileRef] = []
    private_refs: list[FileRef] = []
    company_refs: list[CompanyFileRef] = []

    for filename, data in bundle.public_files:
        idx = len(all_payloads)
        all_payloads.append((filename, data))
        public_refs.append(FileRef(title=title_from_filename(filename), file_index=idx))

    for filename, data in bundle.private_files:
        idx = len(all_payloads)
        all_payloads.append((filename, data))
        private_refs.append(FileRef(title=title_from_filename(filename), file_index=idx))

    for company in companies:
        for filename, data in bundle.company_files.get(company.company_number, []):
            idx = len(all_payloads)
            all_payloads.append((filename, data))
            company_refs.append(
                CompanyFileRef(
                    company_id=company.company_number,
                    title=title_from_filename(filename),
                    file_index=idx,
                )
            )

    manifest = EvaluationRequestManifest(
        companies=[
            CompanyInput(
                company_id=c.company_number,
                company_name=c.company_name,
                bid_bond_value=c.bid_bond_value,
                financial_bid_value=c.financial_bid_value,
                has_bond_proof_document=c.has_bond_proof_document,
            )
            for c in companies
        ],
        public_policies=public_refs,
        private_policies=private_refs,
        company_files=company_refs,
        output_language=output_language,
        evaluation_settings=settings,
    )
    snapshot = build_snapshot(companies, bundle, output_language, settings)
    return manifest, all_payloads, snapshot
