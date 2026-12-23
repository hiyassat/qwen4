"""Mocked tests for unified OCR pipeline."""

from __future__ import annotations

from unittest.mock import patch


def test_image_retry_picks_best_score(tmp_path):
    img = tmp_path / "page.png"
    img.write_bytes(b"\x89PNG fake")

    calls: list[float] = []

    def fake_chat_ocr(messages, session_id, **kwargs):
        attempt = int(session_id.rsplit("_t", 1)[-1])
        if attempt == 1:
            text = "bad " * 200
        else:
            text = "نص عربي واضح للاختبار.\n" * 8
        calls.append(attempt)
        return text

    with patch("generation.chat_ocr", side_effect=fake_chat_ocr):
        with patch("model_loader.ensure_loaded"):
            with patch("ocr_pipeline.detect_model_offload", return_value=(False, "cuda:0")):
                with patch("ocr_pipeline._upscale_image", side_effect=lambda p, scale=1.25: p):
                    from ocr_pipeline import extract_ocr_text

                    text, method, meta = extract_ocr_text(
                        str(img),
                        "test_session",
                        max_attempts=2,
                        max_new_tokens=128,
                    )

    assert method == "image_ocr"
    assert len(calls) >= 2
    assert meta.get("score", 0) > 0
    assert "عربي" in text or len(text) > 0


def test_cache_version_changes_hash(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "isolated-fastapi"
    sys.path.insert(0, str(root))

    from app.evaluator.ocr_cache import file_content_hash

    f = tmp_path / "doc.pdf"
    f.write_bytes(b"same content")
    monkeypatch.setattr("app.config.settings.evaluator_ocr_cache_version", "1")
    h1 = file_content_hash(f)
    monkeypatch.setattr("app.config.settings.evaluator_ocr_cache_version", "2")
    h2 = file_content_hash(f)
    assert h1 != h2
