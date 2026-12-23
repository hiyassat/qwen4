"""Unit tests for government_check (no GPU / no model.generate)."""

from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

# ---------------------------------------------------------------------------
# JSON parsing & report formatting (imports verification → generation/torch)
# ---------------------------------------------------------------------------


class TestExtractJsonFromAnswer(unittest.TestCase):
    def test_plain_object(self):
        from government_check.verification import extract_json_from_answer

        raw = '{"overall_pass": true, "summary": "ok", "findings": []}'
        self.assertEqual(extract_json_from_answer(raw), raw)

    def test_fenced_json(self):
        from government_check.verification import extract_json_from_answer

        text = 'Sure.\n```json\n{"overall_pass": false, "summary": "x", "findings": []}\n```'
        out = extract_json_from_answer(text)
        self.assertTrue(out.strip().startswith("{"))
        self.assertIn("overall_pass", out)

    def test_embedded_object(self):
        from government_check.verification import extract_json_from_answer

        text = 'Prefix text {"a": 1} trailing'
        out = extract_json_from_answer(text)
        self.assertEqual(out, '{"a": 1}')


class TestCapVerificationCorpus(unittest.TestCase):
    def test_no_truncation_when_under_cap(self):
        from unittest.mock import patch

        import config
        from government_check.verification import cap_verification_corpus

        with patch.object(config, "GOV_VERIFY_MAX_PUBLIC_CHARS", 10000):
            with patch.object(config, "GOV_VERIFY_MAX_PRIVATE_CHARS", 10000):
                with patch.object(config, "GOV_VERIFY_MAX_DOCUMENT_CHARS", 10000):
                    p, pr, d, w = cap_verification_corpus("ab", "cd", "ef")
        self.assertEqual(p, "ab")
        self.assertEqual(pr, "cd")
        self.assertEqual(d, "ef")
        self.assertEqual(w, [])

    def test_truncation_inserts_marker(self):
        from unittest.mock import patch

        import config
        from government_check.verification import cap_verification_corpus

        blob = "X" * 5000
        with patch.object(config, "GOV_VERIFY_MAX_PUBLIC_CHARS", 400):
            with patch.object(config, "GOV_VERIFY_MAX_PRIVATE_CHARS", 10000):
                with patch.object(config, "GOV_VERIFY_MAX_DOCUMENT_CHARS", 10000):
                    p, pr, d, w = cap_verification_corpus(blob, "ok", "ok")
        self.assertTrue(w)
        self.assertIn("truncated", p.lower())
        self.assertLess(len(p), len(blob))


class TestParseVerificationJson(unittest.TestCase):
    def test_valid_minimal(self):
        from government_check.verification import parse_verification_json

        payload = {
            "overall_pass": True,
            "summary": "خلاصة",
            "findings": [
                {
                    "pass": True,
                    "topic": "t1",
                    "source": "private",
                    "document_where": "page 1",
                    "policy_where": "بند 1",
                    "reason": "matches",
                }
            ],
        }
        import json

        data = parse_verification_json(json.dumps(payload, ensure_ascii=False))
        self.assertTrue(data["overall_pass"])
        self.assertEqual(len(data["findings"]), 1)
        self.assertEqual(data["findings"][0]["source"], "private")

    def test_rejects_bad_source(self):
        from government_check.verification import parse_verification_json

        bad = '{"overall_pass": true, "summary": "", "findings": [{"pass": true, "topic": "x", "source": "both", "document_where": "", "policy_where": "", "reason": ""}]}'
        with self.assertRaises(ValueError):
            parse_verification_json(bad)

    def test_rejects_missing_finding_key(self):
        from government_check.verification import parse_verification_json

        bad = '{"overall_pass": true, "summary": "", "findings": [{"pass": true}]}'
        with self.assertRaises(ValueError):
            parse_verification_json(bad)


class TestFormatVerificationReport(unittest.TestCase):
    def test_smoke(self):
        from government_check.verification import format_verification_report

        data = {
            "overall_pass": False,
            "summary": "One issue",
            "findings": [
                {
                    "pass": False,
                    "topic": "deadline",
                    "source": "public",
                    "document_where": "p2",
                    "policy_where": "section 3",
                    "reason": "missing date",
                }
            ],
        }
        text = format_verification_report(data)
        self.assertIn("Overall pass: False", text)
        self.assertIn("deadline", text)
        self.assertIn("missing date", text)

    def test_grounding_appendix_when_document_provided(self):
        from government_check.verification import format_verification_report

        doc = "نقدّم كفالة بنسبة لا تقل عن ثلاثة بالمائة من قيمة العرض كما هو مطلوب."
        data = {
            "overall_pass": True,
            "summary": "ok",
            "findings": [
                {
                    "pass": True,
                    "topic": "كفالة",
                    "source": "public",
                    "document_where": "نقدّم كفالة بنسبة لا تقل عن ثلاثة بالمائة من قيمة العرض",
                    "policy_where": "3%",
                    "reason": "matches",
                }
            ],
        }
        text = format_verification_report(data, document_text=doc)
        self.assertIn("Grounding check", text)
        self.assertIn("OK:", text)


# ---------------------------------------------------------------------------
# docx + policy loader (light imports)
# ---------------------------------------------------------------------------


class TestReadDocxAsPlainText(unittest.TestCase):
    def test_paragraphs_and_table(self):
        from docx import Document

        from government_check.docx_text import read_docx_as_plain_text

        fd, path = tempfile.mkstemp(suffix=".docx")
        os.close(fd)
        try:
            doc = Document()
            doc.add_paragraph("Line one")
            doc.add_paragraph("العربية")
            table = doc.add_table(rows=1, cols=2)
            table.rows[0].cells[0].text = "A"
            table.rows[0].cells[1].text = "B"
            doc.save(path)
            text = read_docx_as_plain_text(Path(path))
            self.assertIn("Line one", text)
            self.assertIn("العربية", text)
            self.assertIn("A", text)
            self.assertIn("B", text)
            self.assertIn("|", text)
        finally:
            os.unlink(path)


class TestPolicyLoader(unittest.TestCase):
    def test_txt_txt(self):
        from government_check.policy_loader import load_policies

        with tempfile.TemporaryDirectory() as tmp:
            pub = Path(tmp) / "public.txt"
            priv = Path(tmp) / "private.txt"
            pub.write_text("public policy إن", encoding="utf-8")
            priv.write_text("private policy", encoding="utf-8")
            p, pr, meta = load_policies(str(pub), str(priv))
            self.assertIn("public policy", p)
            self.assertEqual(pr.strip(), "private policy")
            self.assertIn("public_path", meta)
            self.assertEqual(meta["public_path"], str(pub.resolve()))

    def test_txt_docx(self):
        from docx import Document

        from government_check.policy_loader import load_policies

        with tempfile.TemporaryDirectory() as tmp:
            pub = Path(tmp) / "public.txt"
            priv = Path(tmp) / "private.docx"
            pub.write_text("PUBLIC", encoding="utf-8")
            doc = Document()
            doc.add_paragraph("PRIVATE DOCX")
            doc.save(str(priv))
            p, pr, meta = load_policies(str(pub), str(priv))
            self.assertEqual(p.strip(), "PUBLIC")
            self.assertIn("PRIVATE DOCX", pr)
            self.assertTrue(meta["private_path"].endswith("private.docx"))

    def test_pdf_policy_uses_extract(self):
        from unittest.mock import patch

        from government_check.policy_loader import load_policies

        with tempfile.TemporaryDirectory() as tmp:
            pub = Path(tmp) / "public.pdf"
            priv = Path(tmp) / "private.txt"
            pub.write_bytes(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
            priv.write_text("PRIVATE TXT", encoding="utf-8")
            with patch(
                "government_check.policy_loader.extract_document_text",
                return_value="PUBLIC FROM PDF",
            ) as m_ext:
                p, pr, meta = load_policies(str(pub), str(priv))
            m_ext.assert_called_once()
            self.assertEqual(p.strip(), "PUBLIC FROM PDF")
            self.assertEqual(pr.strip(), "PRIVATE TXT")
            self.assertTrue(str(meta["public_path"]).endswith("public.pdf"))

    def test_multi_public_concatenates(self):
        from government_check.policy_loader import load_policies_from_path_lists

        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "one.txt"
            b = Path(tmp) / "two.txt"
            priv = Path(tmp) / "priv.txt"
            a.write_text("FIRST", encoding="utf-8")
            b.write_text("SECOND", encoding="utf-8")
            priv.write_text("PRIV", encoding="utf-8")
            pub_t, pr_t, meta = load_policies_from_path_lists(
                [str(a), str(b)],
                [str(priv)],
            )
            self.assertIn("FIRST", pub_t)
            self.assertIn("SECOND", pub_t)
            self.assertIn("POLICY FILE: one.txt", pub_t)
            self.assertEqual(pr_t.strip(), "PRIV")
            self.assertEqual(len(meta["public_paths"]), 2)
            self.assertEqual(len(meta["private_paths"]), 1)


# ---------------------------------------------------------------------------
# document_extract for .txt / .docx only (imports generation — heavier)
# ---------------------------------------------------------------------------


class TestDocumentExtractPlain(unittest.TestCase):
    def test_txt(self):
        from government_check.document_extract import extract_document_text

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".txt",
            delete=False,
            encoding="utf-8",
        ) as f:
            f.write("وثيقة اختبار")
            path = f.name
        try:
            out = extract_document_text(path, session_base="ut_session")
            self.assertEqual(out, "وثيقة اختبار")
        finally:
            os.unlink(path)

    def test_docx(self):
        from docx import Document

        from government_check.document_extract import extract_document_text

        fd, path = tempfile.mkstemp(suffix=".docx")
        os.close(fd)
        try:
            doc = Document()
            doc.add_paragraph("DOC BODY")
            doc.save(path)
            out = extract_document_text(path, session_base="ut_session")
            self.assertIn("DOC BODY", out)
        finally:
            os.unlink(path)

    def test_unsupported_suffix_raises(self):
        from government_check.document_extract import extract_document_text

        fd, path = tempfile.mkstemp(suffix=".xyz")
        os.close(fd)
        try:
            with self.assertRaises(ValueError) as ctx:
                extract_document_text(path, session_base="ut")
            self.assertIn("unsupported", str(ctx.exception).lower())
        finally:
            os.unlink(path)


class TestPdfOcrCacheHelpers(unittest.TestCase):
    def test_write_read_roundtrip(self):
        from government_check.document_extract import (
            _read_pdf_ocr_cache,
            _write_pdf_ocr_cache,
        )

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "entry.txt"
            _write_pdf_ocr_cache(p, "cached مرحبا")
            self.assertEqual(_read_pdf_ocr_cache(p), "cached مرحبا")

    def test_fingerprint_stable_for_same_file(self):
        from unittest.mock import patch

        import config
        from government_check.document_extract import _pdf_ocr_cache_fingerprint

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(b"%PDF-1.4\n%fake\n")
            path = f.name
        try:
            with patch.object(config, "PDF_MAX_PAGES", 7):
                a = _pdf_ocr_cache_fingerprint(path, pdf_max_new_tokens=500)
                b = _pdf_ocr_cache_fingerprint(path, pdf_max_new_tokens=500)
            self.assertEqual(a, b)
            c = _pdf_ocr_cache_fingerprint(path, pdf_max_new_tokens=501)
            self.assertNotEqual(a, c)
        finally:
            os.unlink(path)


class TestParallelPdfRender(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("fitz") is not None,
        "PyMuPDF not installed",
    )
    def test_parallel_render_matches_sequential_count(self):
        import fitz

        from modalities.pdf import cleanup_pdf_temp_dir, render_pdf_pages_to_temp_pngs

        fd, pdf_path = tempfile.mkstemp(suffix=".pdf")
        os.close(fd)
        t1 = t2 = None
        try:
            doc = fitz.open()
            for _ in range(3):
                doc.new_page()
            doc.save(pdf_path)
            doc.close()

            t1, paths1 = render_pdf_pages_to_temp_pngs(
                pdf_path, max_pages=3, zoom=1.5, dpi=None, page_workers=1
            )
            t2, paths2 = render_pdf_pages_to_temp_pngs(
                pdf_path, max_pages=3, zoom=1.5, dpi=None, page_workers=3
            )
            self.assertEqual(len(paths1), 3)
            self.assertEqual(len(paths2), 3)
            for p in paths1 + paths2:
                self.assertTrue(Path(p).is_file())
        finally:
            cleanup_pdf_temp_dir(t1)
            cleanup_pdf_temp_dir(t2)
            try:
                os.unlink(pdf_path)
            except OSError:
                pass


if __name__ == "__main__":
    unittest.main()
