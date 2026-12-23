# Test Report — Isolated FastAPI Agentic System

**Date:** 2026-06-07  
**Environment:** Python 3.12.2, pytest 9.0.3  
**Project:** `isolated-fastapi/`

---

## Summary

| Metric | Result |
|--------|--------|
| **Total tests** | 27 |
| **Passed** | 27 |
| **Failed** | 0 |
| **Errors** | 0 |
| **Code coverage** | **75%** (1539 statements, 381 missed) |
| **Duration** | ~1.5s |

**Status: ALL TESTS PASSING**

---

## Test Suites

### API integration (`tests/test_api.py`) — 10 tests
| Test | Result |
|------|--------|
| `test_health` | PASS |
| `test_root_lists_evaluator` | PASS |
| `test_agent_tools` | PASS |
| `test_agent_run_list_directory` | PASS |
| `test_ftp_upload_and_list` | PASS |
| `test_memory_session` | PASS |
| `test_audit_logs` | PASS |
| `test_evaluator_status` | PASS |
| `test_evaluator_multipart_run` | PASS |
| `test_evaluator_invalid_file_index` | PASS |

### Evaluator (`tests/test_evaluator_*.py`) — 5 tests
| Test | Result |
|------|--------|
| `test_extract_json_from_markdown_fence` | PASS |
| `test_parse_company_evaluation` | PASS |
| `test_parse_invalid_status_raises` | PASS |
| `test_rule_based_evaluation` | PASS |
| `test_evaluator_run_completes` | PASS |

### Core components — 12 tests
| Module | Tests | Result |
|--------|-------|--------|
| Sandbox | 4 | PASS |
| Audit | 1 | PASS |
| Permissions | 3 | PASS |
| Memory | 2 | PASS |
| Tools | 2 | PASS |

---

## Bugs Found & Fixed

### 1. Test fixture module shadowing (fixed)
**Issue:** `app.agent.__init__.py` exports `orchestrator` singleton, so `app.agent.orchestrator` resolves to the `AgentOrchestrator` instance instead of the module. Monkeypatching `app.agent.orchestrator.orchestrator` failed.

**Fix:** Updated `tests/conftest.py` to use `importlib.import_module("app.agent.orchestrator")` and patch the module object directly, plus patch route-level imports.

### 2. Sandbox singleton not isolated in tests (fixed)
**Issue:** Tools used global `sandbox` instance pointing at real workspace during tests.

**Fix:** Conftest now creates per-test `Sandbox(root=tmp_path)` and patches `app.agent.sandbox.sandbox`.

---

## Coverage Highlights

| Area | Coverage |
|------|----------|
| `app/main.py` | 100% |
| `app/agent/models.py` | 100% |
| `app/evaluator/models.py` | 100% |
| `app/agent/audit.py` | 94% |
| `app/evaluator/engine.py` | 81% |
| `app/agent/orchestrator.py` | 69% |
| `app/evaluator/qwen_bridge.py` | 27% (GPU/Qwen path not exercised in unit tests) |

---

## Reports Generated

| File | Description |
|------|-------------|
| `tests/reports/junit.xml` | JUnit XML for CI |
| `tests/reports/coverage/index.html` | HTML coverage report |
| `tests/reports/TEST_REPORT.md` | This summary |

---

## How to Run

```bash
cd isolated-fastapi
source .venv/bin/activate
pip install -r requirements.txt

# Run all tests
pytest

# With coverage
pytest --cov=app --cov-report=term-missing --cov-report=html:tests/reports/coverage
```

---

## Notes

- FTP server is disabled in tests (`FTP_ENABLED=false` via conftest).
- Qwen OCR bridge is disabled in tests; evaluator uses rule-based fallback for `.txt` files.
- One deprecation warning from Starlette TestClient/httpx (non-blocking).
