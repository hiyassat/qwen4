"""Unit tests for mode 9 — custom image/PDF + user prompt (no GPU)."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import config

PROJECT_ROOT = Path(config.PROJECT_ROOT)


class TestConfigCustomImageMode(unittest.TestCase):
    def test_mode_9_label_exists(self):
        self.assertIn("9", config.MODE_LABELS)
        self.assertIn("custom", config.MODE_LABELS["9"].lower())

    def test_path_custom_image_resolves_quran_pdf(self):
        raw = config.PATH_CUSTOM_IMAGE
        self.assertTrue(raw.strip())
        path = config.resolve_input_path(raw)
        self.assertTrue(Path(path).is_file(), path)
        self.assertTrue(path.lower().endswith(".pdf"))

    def test_prompt_file_resolves_and_contains_schema(self):
        raw = config.CUSTOM_IMAGE_PROMPT_FILE
        self.assertTrue(raw.strip())
        path = config.resolve_input_path(raw)
        text = Path(path).read_text(encoding="utf-8")
        self.assertIn("Quran page layout analyzer", text)
        self.assertIn("page_width", text)
        self.assertIn("ayahs", text)
        self.assertIn("Return JSON only", text)

    def test_custom_image_system_configured(self):
        sys_text = (config.CUSTOM_IMAGE_SYSTEM or "").strip()
        self.assertIn("JSON", sys_text)


class TestCustomImageMessages(unittest.TestCase):
    def test_single_image_message_structure(self):
        from prompts import custom_image_messages

        msgs = custom_image_messages("/tmp/page.png", "Task A", system_prompt="Sys")
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[0]["content"][0]["text"], "Sys")
        user = msgs[1]["content"]
        types = [b["type"] for b in user]
        self.assertEqual(types, ["image", "text"])
        self.assertEqual(user[0]["image"], "/tmp/page.png")
        self.assertEqual(user[1]["text"], "Task A")

    def test_default_system_when_none(self):
        from prompts import custom_image_messages

        msgs = custom_image_messages("/tmp/x.jpg", "do it")
        self.assertEqual(
            msgs[0]["content"][0]["text"], config.DEFAULT_CUSTOM_IMAGE_SYSTEM
        )

    def test_pdf_multi_page_prepends_page_hint(self):
        from prompts import custom_pdf_messages

        msgs = custom_pdf_messages(
            ["/tmp/p1.png", "/tmp/p2.png"],
            "Detect ayahs",
            system_prompt="S",
        )
        user = msgs[1]["content"]
        self.assertEqual(len([b for b in user if b["type"] == "image"]), 2)
        text = user[-1]["text"]
        self.assertIn("consecutive PDF pages", text)
        self.assertIn("2 pages", text)
        self.assertIn("Detect ayahs", text)

    def test_pdf_single_page_no_multi_hint(self):
        from prompts import custom_pdf_messages

        msgs = custom_pdf_messages(["/tmp/p1.png"], "Only one")
        text = msgs[1]["content"][-1]["text"]
        self.assertNotIn("consecutive PDF pages", text)
        self.assertEqual(text, "Only one")


class TestMushafLayoutValidation(unittest.TestCase):
    def test_valid_minimal_payload(self):
        from custom_image_validate import parse_mushaf_layout_json

        raw = json.dumps(
            {
                "page_width": 800,
                "page_height": 1200,
                "ayahs": [
                    {
                        "ayah_number": 1,
                        "rectangles": [{"x": 10, "y": 20, "width": 100, "height": 30}],
                    }
                ],
            }
        )
        data, errs = parse_mushaf_layout_json(raw)
        self.assertEqual(errs, [])
        self.assertIsNotNone(data)
        self.assertEqual(data["ayahs"][0]["ayah_number"], 1)

    def test_fenced_json(self):
        from custom_image_validate import parse_mushaf_layout_json

        inner = '{"page_width": 1, "page_height": 2, "ayahs": [{"ayah_number": 3, "rectangles": [{"x": 0, "y": 0, "width": 1, "height": 1}]}]}'
        raw = f"```json\n{inner}\n```"
        data, errs = parse_mushaf_layout_json(raw)
        self.assertEqual(errs, [])
        self.assertEqual(data["ayahs"][0]["ayah_number"], 3)

    def test_rejects_missing_ayahs(self):
        from custom_image_validate import parse_mushaf_layout_json

        _, errs = parse_mushaf_layout_json('{"page_width": 1, "page_height": 2}')
        self.assertTrue(any("ayahs" in e for e in errs))

    def test_rejects_bad_rectangle(self):
        from custom_image_validate import validate_mushaf_layout_payload

        errs = validate_mushaf_layout_payload(
            {
                "page_width": 10,
                "page_height": 10,
                "ayahs": [{"ayah_number": 1, "rectangles": [{"x": -1, "y": 0, "width": 1, "height": 1}]}],
            }
        )
        self.assertTrue(any("x" in e for e in errs))


class TestResolveCustomImagePrompt(unittest.TestCase):
    def test_loads_from_prompt_file(self):
        import app

        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("from file\nline2")
            f.flush()
            p = f.name
        try:
            with patch.object(config, "CUSTOM_IMAGE_PROMPT_FILE", p):
                with patch.object(config, "CUSTOM_IMAGE_USER_PROMPT", ""):
                    out = app._resolve_custom_image_prompt()
            self.assertEqual(out, "from file\nline2")
        finally:
            os.unlink(p)

    def test_inline_when_no_file(self):
        import app

        with patch.object(config, "CUSTOM_IMAGE_PROMPT_FILE", ""):
            with patch.object(config, "CUSTOM_IMAGE_USER_PROMPT", "inline task"):
                out = app._resolve_custom_image_prompt()
        self.assertEqual(out, "inline task")

    def test_file_priority_over_inline(self):
        import app

        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("file wins")
            f.flush()
            p = f.name
        try:
            with patch.object(config, "CUSTOM_IMAGE_PROMPT_FILE", p):
                with patch.object(config, "CUSTOM_IMAGE_USER_PROMPT", "inline loses"):
                    out = app._resolve_custom_image_prompt()
            self.assertEqual(out, "file wins")
        finally:
            os.unlink(p)

    def test_multiline_paste_two_blanks_exits_empty(self):
        import app

        # prompt file path, inline prompt, then two blank lines in multiline paste
        with patch.object(config, "CUSTOM_IMAGE_PROMPT_FILE", ""):
            with patch.object(config, "CUSTOM_IMAGE_USER_PROMPT", ""):
                with patch("builtins.input", side_effect=["", "", "", ""]):
                    out = app._resolve_custom_image_prompt()
        self.assertEqual(out, "")


class TestRunCustomImageMode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app as app_mod

        cls.app = app_mod

    def test_missing_file_prints_error(self):
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            self.app.run_custom_image_mode("/nonexistent/no-such-image.png")
        self.assertIn("not found", buf.getvalue().lower())

    def test_empty_prompt_prints_error(self):
        buf = io.StringIO()
        img = PROJECT_ROOT / "image.jpg"
        if not img.is_file():
            self.skipTest("image.jpg missing")
        with patch.object(self.app, "_resolve_custom_image_prompt", return_value=""):
            with patch("sys.stdout", buf):
                self.app.run_custom_image_mode(str(img))
        self.assertIn("prompt", buf.getvalue().lower())

    def test_image_mode_calls_chat(self):
        img = PROJECT_ROOT / "image.jpg"
        if not img.is_file():
            self.skipTest("image.jpg missing")
        with patch.object(self.app, "_resolve_custom_image_prompt", return_value="describe"):
            with patch.object(self.app, "_custom_image_chat", return_value='{"ok": true}') as m_chat:
                with patch("builtins.input", return_value="n"):
                    with patch("sys.stdout", io.StringIO()):
                        self.app.run_custom_image_mode(str(img))
        m_chat.assert_called_once()
        msgs = m_chat.call_args[0][0]
        self.assertEqual(msgs[1]["content"][1]["text"], "describe")

    def test_pdf_page_by_page_calls_chat_per_page(self):
        pdf = config.resolve_input_path(config.PATH_CUSTOM_IMAGE)
        if not Path(pdf).is_file():
            self.skipTest("PATH_CUSTOM_IMAGE PDF missing")
        with patch.object(self.app, "_resolve_custom_image_prompt", return_value="json task"):
            with patch.object(
                self.app,
                "render_pdf_pages_to_temp_pngs",
                return_value=("/tmp/fake", ["/tmp/p1.png", "/tmp/p2.png"]),
            ):
                with patch.object(self.app, "cleanup_pdf_temp_dir"):
                    with patch.object(self.app, "_custom_image_chat", return_value="{}") as m_chat:
                        with patch("builtins.input", return_value="n"):
                            with patch("sys.stdout", io.StringIO()):
                                self.app._run_custom_pdf_mode(pdf, "json task", "Sys")
        self.assertEqual(m_chat.call_count, 2)
        first_task = m_chat.call_args_list[0][0][0][1]["content"][1]["text"]
        self.assertIn("صفحة 1", first_task)
        self.assertIn("json task", first_task)

    def test_pdf_zero_pages_prints_empty_message(self):
        pdf = config.resolve_input_path(config.PATH_CUSTOM_IMAGE)
        buf = io.StringIO()
        with patch.object(
            self.app,
            "render_pdf_pages_to_temp_pngs",
            return_value=("/tmp/fake", []),
        ):
            with patch.object(self.app, "cleanup_pdf_temp_dir"):
                with patch("sys.stdout", buf):
                    self.app._run_custom_pdf_mode(pdf, "task", None)
        self.assertIn("no pages", buf.getvalue().lower())

    def test_modes_includes_9(self):
        self.assertIn("9", self.app.MODES)
        self.assertIs(self.app.MODES["9"][0], self.app.run_custom_image_mode)


class TestMenuPathResolution(unittest.TestCase):
    def test_resolve_at_prefix_pdf(self):
        path = config.resolve_input_path("@خيار الألوان الذهبي.pdf")
        self.assertTrue(Path(path).suffix.lower() == ".pdf")
        self.assertTrue(Path(path).is_file())


if __name__ == "__main__":
    unittest.main()
