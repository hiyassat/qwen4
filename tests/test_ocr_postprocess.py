"""Tests for OCR postprocess: repetition collapse, gibberish filter, sanitize."""

from ocr_postprocess import (
    _collapse_char_runs,
    _drop_gibberish_lines,
    clean_ocr_text,
    sanitize_ocr_text,
)


def test_collapse_same_word_1000_times():
    word = "كلمة"
    line = " ".join([word] * 1000)
    out = clean_ocr_text(line, aggressive=True)
    tokens = out.split()
    assert tokens.count(word) <= 2


def test_collapse_char_runs():
    line = "hello !!!!!!!!!!!!!!!!! world"
    out = _collapse_char_runs(line)
    assert "!!!!!!!!!!!!!!!" not in out
    assert "!" in out


def test_drop_gibberish_line():
    noisy = "!@#$ % ^ & * ( ) { } [ ] < > | \\ / ` ~ … · • " * 20
    kept, dropped = _drop_gibberish_lines([noisy, "نص عربي واضح للاختبار"])
    assert dropped >= 1
    assert any("عربي" in ln for ln in kept)


def test_sanitize_aggressive_improves_repeat():
    repeated = "\n".join(["سطر متكرر للاختبار"] * 50)
    text, meta = sanitize_ocr_text(repeated)
    assert meta.get("score", 0) >= 0
    assert len(text.splitlines()) < 50


def test_sanitize_empty():
    text, meta = sanitize_ocr_text("")
    assert text == ""
    assert meta.get("pass") is False
