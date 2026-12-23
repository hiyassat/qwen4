from app.evaluator.document_processor import DocumentProcessor
from app.evaluator.models import CompanyInput, CompanyFileRef, EvaluationRequestManifest, FileRef


def test_build_blocks_parallel_txt(isolated_paths, monkeypatch):
    monkeypatch.setattr("app.config.settings.evaluator_ocr_workers", 3)
    monkeypatch.setattr("app.config.settings.evaluator_ocr_cache_enabled", True)

    processor = DocumentProcessor("run-par")
    files = [
        ("pub1.txt", b"public one"),
        ("pub2.txt", b"public two"),
        ("co1.txt", b"company evidence"),
    ]
    saved = processor.save_uploads(files)
    manifest = EvaluationRequestManifest(
        companies=[CompanyInput(company_id=1, company_name="Co")],
        public_policies=[
            FileRef(title="pub1.txt", file_index=0),
            FileRef(title="pub2.txt", file_index=1),
        ],
        private_policies=[],
        company_files=[CompanyFileRef(company_id=1, title="co1.txt", file_index=2)],
    )
    public, private, company_map, logs = processor.build_blocks(manifest, saved, "sess")
    assert len(public) == 2
    assert len(company_map[1]) == 1
    assert len(logs) == 3
    assert all(log.success for log in logs)
