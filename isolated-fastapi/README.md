# نظام الحوكمة والوكلاء الأذكياء | Agentic System & AI Orchestration

نظام متكامل يعتمد على هندسة الوكلاء الأذكياء (Agentic AI) داخل FastAPI معزول.

## Architecture

```mermaid
graph LR
    User[User / System] --> Orchestrator[Orchestrator]
    Orchestrator --> Memory[Short & Long-Term Memory]
    Orchestrator --> Tools[Tool Executor]
    Tools --> Sandbox[Sandbox]
    Orchestrator --> Reflection[Reflection]
    Reflection --> Orchestrator
```

### Core Components

| Component | Module | Role |
|-----------|--------|------|
| Orchestrator | `app/agent/orchestrator.py` | Planning + ReAct loop |
| Memory | `app/agent/memory/` | Session context + vector search |
| Tools | `app/agent/tools/` | File, HTTP, SQL, web search |
| Sandbox | `app/agent/sandbox.py` | Isolated file/DB workspace |
| Reflection | `app/agent/reflection.py` | Self-correction after each action |
| HITL | `app/agent/permissions.py` | Approval gates for sensitive ops |
| Audit | `app/agent/audit.py` | Hash-chained immutable logs |

## Setup

```bash
cd isolated-fastapi
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Tests

```bash
pytest
# Coverage report: tests/reports/coverage/index.html
pytest --cov=app --cov-report=html:tests/reports/coverage
```

See `tests/reports/TEST_REPORT.md` for the latest results.

## Run

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open Swagger UI: http://127.0.0.1:8000/docs

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/agent/run` | Start agent with a goal |
| GET | `/agent/runs/{run_id}` | Get run status & steps |
| POST | `/agent/runs/{run_id}/approve` | Approve/reject sensitive action (HITL) |
| GET | `/agent/tools` | List available tools |
| GET | `/memory/sessions/{session_id}` | Short-term session context |
| POST | `/memory/search` | Long-term semantic memory search |
| GET | `/audit/logs` | Compliance audit trail |
| GET | `/ftp/status` | FTP server status & credentials |
| GET | `/ftp/files` | List sandbox files (HTTP) |
| POST | `/ftp/upload` | Upload binary file (HTTP) |
| GET | `/ftp/download` | Download file (HTTP) |
| DELETE | `/ftp/files` | Delete file (HTTP) |

## FTP Access

An embedded FTP server starts with FastAPI and shares the **sandbox workspace**.

| Setting | Default |
|---------|---------|
| Host | `0.0.0.0` |
| Port | `2121` |
| User | `agent` |
| Password | `agentftp` |
| Root | `sandbox/workspace/` |

**Connect with FileZilla / `ftp` client:**
```
ftp://agent:agentftp@127.0.0.1:2121
```

**Or use HTTP API:**
```bash
curl http://127.0.0.1:8000/ftp/status
curl http://127.0.0.1:8000/ftp/files
curl -X POST "http://127.0.0.1:8000/ftp/upload-text" \
  -H "Content-Type: application/json" \
  -d '{"path":"notes/hello.txt","content":"Hello via FTP API"}'
```

Agent tools: `ftp_list`, `ftp_get`, `ftp_put`, `ftp_delete` (upload/delete require HITL approval).

## Evaluator Engine (The Evaluator)

Multi-company compliance evaluation with **dynamic multipart uploads**, **Qwen OCR** (PDF/images/Arabic/English), and structured JSON output.

| Method | Path | Description |
|--------|------|-------------|
| GET | `/evaluator/status` | Qwen bridge status |
| POST | `/evaluator/run` | Start evaluation (multipart) |
| GET | `/evaluator/runs/{run_id}` | Poll results |

**Input shape — all lists of files:**

```
public_policies:  [file, file, ...]
private_policies: [file, file, ...]
companies: [
  company_1: [file, file, ...],   → company_1_files
  company_2: [file, ...],          → company_2_files
]
```

| Form field | Description |
|------------|-------------|
| `companies` | JSON: `[{"company_number":1,"company_name":"شركة 1"}]` (optional — auto from `company_N_files`) |
| `public_policies` | List of public policy files |
| `private_policies` | List of private policy files |
| `company_{N}_files` | List of files for company N |

```bash
curl -X POST http://127.0.0.1:8000/evaluator/run \
  -F 'companies=[{"company_number":1,"company_name":"شركة التقنية"},{"company_number":2,"company_name":"شركة 2"}]' \
  -F "public_policies=@policy1.pdf" \
  -F "public_policies=@policy2.pdf" \
  -F "private_policies=@private.pdf" \
  -F "company_1_files=@company1_bid.pdf" \
  -F "company_2_files=@company2_report.pdf"
```

Supported: `.pdf` (page OCR), `.png/.jpg` (image OCR), `.docx`, `.txt` — powered by the parent Qwen project.

**Node integration:** [README_NODE.md](README_NODE.md) — curl, DB mapping, Express example.  
**AI engineer guide (Arabic):** [README_AI_EVALUATIONS.md](README_AI_EVALUATIONS.md) — full scoring API reference.

## Example: Run an Agent

```bash
curl -X POST http://127.0.0.1:8000/agent/run \
  -H "Content-Type: application/json" \
  -d '{"goal": "List sandbox files and create a summary file"}'
```

If a sensitive tool (e.g. `write_file`) is requested, the run pauses with `status: awaiting_approval`:

```bash
curl -X POST http://127.0.0.1:8000/agent/runs/{run_id}/approve \
  -H "Content-Type: application/json" \
  -d '{"approved": true}'
```

## ReAct Loop

```
Goal → Reasoning → Action (tool) → Observation → Reflection → (repeat or finish)
```

## Safety

- All file/SQL operations run inside `sandbox/workspace/`
- HTTP calls restricted to hosts in `HTTP_ALLOWED_HOSTS`
- Writes and SQL mutations require human approval by default
- Every reasoning step, tool call, and result is audit-logged

## LLM (Qwen 3.5 — default)

The system uses your **local Qwen3.5-9B** from the parent project (`../generation.py`). No external API key is required.

```env
LLM_PROVIDER=qwen
QWEN_PROJECT_ROOT=..
QWEN_ENABLED=true
```

Verify: `GET /health` → `"llm": {"provider": "qwen", "model": "Qwen3.5-9B"}`

Optional external API only if you set `LLM_PROVIDER=openai` and `LLM_API_KEY`.
