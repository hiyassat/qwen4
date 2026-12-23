"""Tests for page-profile detection, prompt assembly, and retry routing."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from ocr_page_profile import (
    PAGE_PROFILES,
    detect_page_profile,
    profile_for_attempt,
    profile_retry_order,
)
from ocr_postprocess import assess_ocr_quality
from prompts import pdf_single_page_ocr_messages


def test_detect_table_profile():
    text = "\n".join(
        [
            "│ col1 │ col2 │ col3 │",
            "│  100 │  200 │  300 │",
            "│  400 │  500 │  600 │",
            "│  700 │  800 │  900 │",
            "│ 1000 │ 1100 │ 1200 │",
        ]
    )
    assert detect_page_profile(text) == "table"


def test_detect_form_profile():
    text = "\n".join(
        [
            "الاسم: أحمد محمد",
            "التاريخ: 2026-01-15",
            "الرقم: 12345",
            "[ ] أوافق على الشروط",
        ]
    )
    assert detect_page_profile(text) == "form"


def test_detect_list_profile():
    text = "\n".join(
        [
            "• البند الأول",
            "• البند الثاني",
            "• البند الثالث",
            "• البند الرابع",
        ]
    )
    assert detect_page_profile(text) == "list"


def test_detect_stamp_profile():
    text = "\n".join(
        [
            "[STAMP]",
            "وزارة التعليم",
        ]
    )
    assert detect_page_profile(text) == "stamp"


def test_detect_financial_profile():
    text = "\n".join(
        [
            "المبلغ: 1,250.50 SAR",
            "الضريبة: + 187.58",
            "الإجمالي: 1,438.08",
            "الخصم: - 50.00",
            "الصافي: 1,388.08",
        ]
    )
    profile = detect_page_profile(text)
    assert profile in ("financial", "form", "table")


def test_assess_ocr_quality_includes_suggested_profile():
    text = "\n".join(
        [
            "• أول",
            "• ثاني",
            "• ثالث",
            "• رابع",
        ]
    )
    q = assess_ocr_quality(text)
    assert "suggested_profile" in q
    assert q["suggested_profile"] in PAGE_PROFILES


def test_looks_table_when_table_detected():
    text = "────────────────────────────\n" + "123 456 789\n" * 6
    q = assess_ocr_quality(text)
    assert q["looks_table"] is True


def test_pdf_prompt_default_has_no_profile_block():
    msgs = pdf_single_page_ocr_messages("/tmp/p.png", 1, 1)
    body = msgs[-1]["content"][-1]["text"]
    assert "تعليمات إضافية لصفحات الجداول" not in body
    assert "تعليمات إضافية لصفحات النماذج" not in body


def test_pdf_prompt_form_profile_includes_form_block():
    msgs = pdf_single_page_ocr_messages("/tmp/p.png", 1, 1, page_profile="form")
    body = msgs[-1]["content"][-1]["text"]
    assert "تعليمات إضافية لصفحات النماذج" in body
    assert "تعزيز نموذج" in body


def test_pdf_prompt_table_mode_backward_compat():
    msgs = pdf_single_page_ocr_messages("/tmp/p.png", 1, 1, table_mode=True)
    body = msgs[-1]["content"][-1]["text"]
    assert "تعليمات إضافية لصفحات الجداول" in body
    assert "تعزيز جدول" in body


def test_profile_retry_order():
    order = profile_retry_order("form")
    assert order[0] == "form"
    assert "table" in order
    assert order[-1] == "generic"


def test_profile_for_attempt_escalates():
    text = "الاسم: x\nالتاريخ: y\n[ ] ok\nرقم: 1"
    q = assess_ocr_quality(text)
    p2 = profile_for_attempt(2, last_text=text, last_quality=q, profiles_used=[])
    p3 = profile_for_attempt(3, last_text=text, last_quality=q, profiles_used=[p2])
    assert p2 is not None
    assert p3 is not None
    assert p3 != p2 or p3 == "generic"


@patch("generation.chat_ocr")
def test_ocr_pdf_page_with_retries_uses_profile_on_fail(mock_chat):
    from ocr_pipeline import ocr_pdf_page_with_retries

    bad = "\n".join(["────────────────────────"] * 8)
    good = "\n".join(
        [
            "الاسم: أحمد",
            "التاريخ: 2026",
            "الرقم: 99",
            "[ ] موافق",
        ]
    )
    mock_chat.side_effect = [bad, good]

    text, meta = ocr_pdf_page_with_retries(
        image_path="/tmp/p1.png",
        pdf_path=None,
        page_num=1,
        total_pages=1,
        session_base="test_sess",
        user_text=None,
        tmpdir=None,
        dpi_kw=None,
        max_attempts=2,
        pdf_max_toks=512,
    )

    assert text == good
    assert meta.get("attempts") == 2
    assert meta.get("profiles_used")
    assert mock_chat.call_count == 2


@patch("generation.chat_ocr")
def test_ocr_pdf_page_stops_on_pass(mock_chat):
    from ocr_pipeline import ocr_pdf_page_with_retries

    ok = "\n".join(
        [
            "سطر واحد",
            "سطر ثاني",
            "سطر ثالث",
            "سطر رابع",
            "سطر خامس",
        ]
    )
    mock_chat.return_value = ok

    text, meta = ocr_pdf_page_with_retries(
        image_path="/tmp/p1.png",
        pdf_path=None,
        page_num=1,
        total_pages=1,
        session_base="test_sess",
        user_text=None,
        tmpdir=None,
        dpi_kw=None,
        max_attempts=3,
        pdf_max_toks=512,
    )

    assert text == ok
    assert meta.get("attempts") == 1
    assert mock_chat.call_count == 1


def test_detect_boq_table_profile():
    from ocr_page_profile import count_boq_table_rows, detect_page_profile

    text = "\n".join(
        [
            "1 1 25 111003 قصبة اريد 1",
            "1 1 25 111020 عمار بن ياسر 2",
            "1 1 25 111044 سوم الثانوية 3",
            "1 1 25 111096 اريد الشاملة 4",
        ]
    )
    assert count_boq_table_rows(text) >= 3
    assert detect_page_profile(text) in ("table", "financial")


def test_drop_decorative_rule_lines():
    from ocr_postprocess import _drop_decorative_rule_lines, assess_ocr_quality

    border = "┌" + "─" * 200 + "┐"
    text = border + "\n" + "1 1 25 111003 school 1\n" + "1 1 25 111020 school 2\n" * 4
    cleaned, dropped = _drop_decorative_rule_lines(text)
    assert dropped >= 1
    assert "┌" not in cleaned
    q = assess_ocr_quality(text)
    assert "rule_line_collapse" not in q.get("reasons", [])


def test_preprocess_returns_temp_png(tmp_path):
    from pathlib import Path

    from PIL import Image

    from ocr_image_preprocess import preprocess_ocr_image

    src = tmp_path / "src.png"
    Image.new("RGB", (64, 64), color=(128, 128, 128)).save(src)
    out = preprocess_ocr_image(str(src), mode="table")
    assert Path(out).is_file()
    if out != str(src):
        Path(out).unlink(missing_ok=True)

