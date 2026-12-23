from app.evaluator.ocr_quality import assess_ocr_quality, is_image_file


def test_image_short_text_is_poor():
    q, notes = assess_ocr_quality("short", method="image_ocr", path="/a.png", title="Screenshot 1")
    assert q == "poor"
    assert "قصير" in notes or "صورة" in notes


def test_good_text_file():
    text = "يجب على المتعاقد الالتزام بالمواصفات الفنية المعتمدة في العطاء." * 5
    q, _ = assess_ocr_quality(text, method="text", path="/a.txt", title="policy")
    assert q == "good"


def test_pipeline_meta_low_score():
    text = "x " * 50
    q, notes = assess_ocr_quality(
        text,
        method="image_ocr",
        path="/a.png",
        title="shot",
        pipeline_meta={"score": 0.2, "pass": False, "reasons": ["high_repeat_ratio"]},
    )
    assert q in ("low", "poor")
    assert "score" in notes or "high_repeat_ratio" in notes


def test_is_image_by_title():
    assert is_image_file("", "Screenshot 2026-04-05.png")
