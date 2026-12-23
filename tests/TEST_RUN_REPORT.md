# Unit test run report

## How to run

From the project root (with venv activated):

```bash
./tests/run_tests.sh
```

Run only mode 9 (custom image/PDF) tests:

```bash
./tests/run_tests.sh test_custom_image_mode
```

## Latest automated run (2026-05-20)

| Metric       | Value                          |
|--------------|--------------------------------|
| **Result**   | **PASS** — all tests succeeded |
| **Count**    | **44** tests                   |
| **Duration** | ~5–7 s                         |
| **Failures** | 0                              |
| **Errors**   | 0                              |

---

## Mode 9 — `test_custom_image_mode.py` (24 tests)

| Suite | Tests | Focus |
|-------|-------|--------|
| `TestConfigCustomImageMode` | 4 | Mode label, PDF path `@خيار الألوان الذهبي.pdf`, prompt file, system prompt |
| `TestCustomImageMessages` | 4 | `custom_image_messages` / `custom_pdf_messages` structure |
| `TestMushafLayoutValidation` | 4 | JSON schema validation (`custom_image_validate.py`) |
| `TestResolveCustomImagePrompt` | 4 | File vs inline priority, multiline paste cancel |
| `TestRunCustomImageMode` | 6 | Missing file, empty prompt, mocked `chat`, PDF per-page, zero pages |
| `TestMenuPathResolution` | 1 | `@` path resolution for Quran PDF |

### Bugs fixed during this run

1. **Empty PDF pages** — used wrong message (`Image/PDF not found`). Now uses `MSG_CUSTOM_PDF_NO_PAGES`.
2. **Multiline prompt hang** — pressing Enter twice with no text looped forever. Now two consecutive blank lines exit with an empty prompt.
3. **JSON validation** — added `custom_image_validate.py` with `validate_mushaf_layout_payload()` and `parse_mushaf_layout_json()` for Mushaf ayah rectangle responses.

---

## Government check — `test_government_check.py` (20 tests)

| Suite | Tests | Focus |
|-------|-------|--------|
| `TestExtractJsonFromAnswer` | 3 | Markdown fences, embedded JSON |
| `TestParseVerificationJson` | 3 | Valid payloads, invalid `source`, missing keys |
| `TestFormatVerificationReport` | 2 | Human-readable report + grounding appendix |
| `TestReadDocxAsPlainText` | 1 | `.docx` paragraphs + table |
| `TestPolicyLoader` | 4 | Policy pairs, PDF policy extract |
| `TestDocumentExtractPlain` | 3 | `.txt`, `.docx`, unsupported extension |
| `TestCapVerificationCorpus` | 2 | Truncation caps |
| `TestPdfOcrCacheHelpers` | 2 | Cache fingerprint roundtrip |
| `TestParallelPdfRender` | 1 | Parallel vs sequential page count |

---

## Not covered (by design)

- **Live `chat()` / model.generate** — requires GPU and loaded weights.
- **Full PDF rasterization of `خيار الألوان الذهبي.pdf`** — mocked in mode 9 runtime tests; parallel render tested on synthetic 3-page PDF.
- **End-to-end ayah detection accuracy** — vision quality must be validated manually on real Mushaf pages.

## Notes

- Use `./tests/run_tests.sh` or `PYTHONWARNINGS=ignore::DeprecationWarning` for clean output.
- First import of `app` / `torch` adds ~5 s on cold start.
