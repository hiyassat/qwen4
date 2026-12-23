# Multimodal Assistant FastAPI (Gemini, Claude, OpenAI & Qwen)

High-performance FastAPI service providing HTTP endpoints for all **9 assistant modes** with multi-provider LLM support:
- **Google Gemini** (`gemini-2.5-flash`, `gemini-1.5-pro`, native audio, native PDF, vision)
- **Anthropic Claude** (`claude-3-5-sonnet`, `claude-3-5-haiku`, native PDF documents, vision)
- **OpenAI** (`gpt-4o`, `gpt-4o-mini`, Whisper audio transcription, vision)
- **Local Qwen4** (`Qwen4-35B-A3B` via `transformers>=5.24` / `AutoModelForMultimodalLM`, Ollama, or vLLM/SGLang)

Runs on port **2010** by default.

---

## 🚀 Quick Start

### 1. Configure API Keys (Optional if passed per-request)

Copy `.env.example` to `.env` inside `qwen-fastapi/` (or project root):

```bash
cp .env.example .env
```

Edit `.env`:
```env
# Choose default provider: auto | gemini | claude | openai | qwen
DEFAULT_LLM_PROVIDER=auto

# Provide one or more API keys:
GEMINI_API_KEY=AIzaSy...
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-proj-...

# Port (default 2010)
PORT=2010
```

> **Note**: You do **not** need a GPU or CUDA if you use Gemini, Claude, or OpenAI! The service works anywhere.

### 2. Launch the API Server (Single or Multi-Port)

From the project root:
```bash
chmod +x start-qwen-api.sh

# Run on default port 2010:
./start-qwen-api.sh

# Run on MULTIPLE ports simultaneously (Multi-Port):
PORTS="2010,8000,8080" ./start-qwen-api.sh
```

Or from `qwen-fastapi/`:
```bash
cd qwen-fastapi

# Multi-port runner:
python multi_port.py --ports 2010 8000 8080
```

Interactive Swagger API Documentation: **http://127.0.0.1:2010/docs**

---

## 🔑 How to Provide API Keys

You have 3 flexible ways to provide your API keys:

### Option 1: Global `.env` File
Set `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, or `OPENAI_API_KEY` in `qwen-fastapi/.env`. Any request without explicit keys will use these.

### Option 2: Request Headers
Send provider headers with your requests:
- `X-Provider`: `gemini` | `claude` | `openai` | `qwen`
- `X-Gemini-API-Key`: Your Gemini API key
- `X-Claude-API-Key`: Your Anthropic API key
- `X-OpenAI-API-Key`: Your OpenAI API key
- `X-Model`: Model name override (e.g. `gemini-2.5-flash`, `claude-3-5-sonnet-20241022`, `gpt-4o`)

### Option 3: Form Fields / JSON Body
In multipart form requests (or JSON `/chat`), pass:
- `provider`: `gemini` | `claude` | `openai` | `qwen`
- `api_key`: `AIzaSy...` (or Claude/OpenAI key)
- `model`: e.g. `gemini-2.5-flash`

---

## 📡 Endpoints & Modes Overview

| Mode | Endpoint | Description | Inputs |
|------|----------|-------------|--------|
| **🌟 Unified (All-in-One)** | `POST /all` | **Single multipart endpoint for all modalities** (auto-detects text, image, audio, PDF, video) | `file`, `message`, optional `mode`, `provider`, `api_key` |
| **Chat (JSON)** | `POST /chat` | Pure JSON text chat | `{"message": "...", "provider": "gemini"}` |
| **1 Text Chat** | `POST /modes/1/text` | Multipart text chat | `message`, `session_id`, `provider`, `api_key` |
| **2 Microphone** | `POST /modes/2/microphone` | Voice recording | `audio` file (`.wav`, `.mp3`), `provider`, `api_key` |
| **3 Audio File** | `POST /modes/3/audio` | Audio file summary & analysis | `audio` file, `provider`, `api_key` |
| **4 Image OCR** | `POST /modes/4/image` | Image OCR & vision analysis | `image` file (`.jpg`, `.png`), `provider`, `api_key` |
| **5 Combined** | `POST /modes/5/combined` | Audio + Image + Transcript + Text | optional `audio`, `image`, `transcript`, `user_text` |
| **6 PDF OCR** | `POST /modes/6/pdf` | PDF extraction & OCR | `pdf` file, optional `user_text`, `page_by_page` |
| **7 Video** | `POST /modes/7/video` | Video frame analysis | `video` file (`.mp4`), optional `user_text` |
| **8 Gov Policy** | `POST /modes/8/government-check`| Verify document vs public/private policy | `document`, `public_policies[]`, `private_policies[]` |
| **9 Custom** | `POST /modes/9/custom` | Dynamic prompt on Image or PDF | `file`, `user_prompt`, optional `system_prompt` |
| **Status** | `GET /modes/status` | Server and provider readiness | - |
| **Providers** | `GET /providers` | List available providers and models | - |
| **Test** | `POST /providers/test` | Validate an API key | `{"provider": "gemini", "api_key": "..."}` |

---

## 💻 Curl Examples

### 🌟 Unified All-in-One Endpoint (`POST /all`)
You can send **any** file and **any** prompt to `/all`, and it will automatically detect the modality:
```bash
# Analyze ANY image, PDF, audio, or video with a prompt:
curl -X POST http://127.0.0.1:2010/all \
  -H "X-Gemini-API-Key: YOUR_GEMINI_KEY" \
  -F "file=@document.pdf" \
  -F "message=لخص هذا المستند واذكر أهم النقاط" \
  -F "provider=gemini"

# Or send text chat only:
curl -X POST http://127.0.0.1:2010/all \
  -H "X-Claude-API-Key: YOUR_CLAUDE_KEY" \
  -F "message=مرحباً، كيف يمكنك مساعدتي اليوم؟" \
  -F "provider=claude"
```

### Text Chat with Gemini (JSON)
```bash
curl -X POST http://127.0.0.1:2010/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "ما هي فوائد الذكاء الاصطناعي؟",
    "provider": "gemini",
    "api_key": "YOUR_GEMINI_KEY"
  }'
```

### Image OCR with Claude
```bash
curl -X POST http://127.0.0.1:2010/modes/4/image \
  -H "X-Claude-API-Key: YOUR_CLAUDE_KEY" \
  -F "image=@image.jpg" \
  -F "provider=claude"
```

### Audio File Analysis with Gemini (Native Audio)
```bash
curl -X POST http://127.0.0.1:2010/modes/3/audio \
  -H "X-Gemini-API-Key: YOUR_GEMINI_KEY" \
  -F "audio=@001.mp3" \
  -F "provider=gemini"
```

### PDF OCR & Extraction
```bash
curl -X POST http://127.0.0.1:2010/modes/6/pdf \
  -H "X-Gemini-API-Key: YOUR_GEMINI_KEY" \
  -F "pdf=@arabic_educational_booklet.pdf" \
  -F "user_text=استخرج كل الجداول والنصوص بدقة عالية"
```

### Government Policy Check (Mode 8)
```bash
curl -X POST http://127.0.0.1:2010/modes/8/government-check \
  -H "X-Gemini-API-Key: YOUR_GEMINI_KEY" \
  -F "document=@document.pdf" \
  -F "public_policies=@public_policy.pdf" \
  -F "private_policies=@internal_policy.pdf"
```

### Custom Prompt on Image or PDF (Mode 9)
```bash
curl -X POST http://127.0.0.1:2010/modes/9/custom \
  -H "X-Claude-API-Key: YOUR_CLAUDE_KEY" \
  -F "file=@image.jpg" \
  -F "user_prompt=صف هذه الصورة بالتفصيل واستخرج أي أرقام واردة فيها"
```
