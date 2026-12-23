from pathlib import Path

from app.evaluator.ocr_cache import file_content_hash, get_cached, put_cached


def test_ocr_cache_roundtrip(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr("app.config.settings.evaluator_ocr_cache_dir", cache_dir)
    monkeypatch.setattr("app.config.settings.evaluator_ocr_cache_enabled", True)

    f = tmp_path / "doc.pdf"
    f.write_bytes(b"fake pdf content")

    assert get_cached(f) is None
    put_cached(f, "extracted text", "pdf_ocr", quality_meta={"score": 0.9})
    hit = get_cached(f)
    assert hit is not None
    assert hit[0] == "extracted text"
    assert "cache" in hit[1]
    assert hit[2] is not None
    assert hit[2].get("score") == 0.9


def test_file_hash_stable():
    f = Path("/tmp/not-used")
    # use tmp via write in test
    import tempfile

    with tempfile.NamedTemporaryFile(delete=False) as t:
        t.write(b"abc")
        path = Path(t.name)
    assert file_content_hash(path) == file_content_hash(path)
    path.unlink(missing_ok=True)
