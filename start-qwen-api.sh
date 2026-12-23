#!/usr/bin/env bash
# Start Multimodal FastAPI from anywhere (supports single port or multi-port).
set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
API_DIR="$PROJECT/qwen-fastapi"

if [[ ! -d "$API_DIR/app" ]]; then
  echo "Missing $API_DIR/app"
  exit 1
fi

if [[ -x "$PROJECT/.venv/bin/python" ]] && "$PROJECT/.venv/bin/python" -c "import fastapi" >/dev/null 2>&1; then
  PY="$PROJECT/.venv/bin/python"
elif [[ -x "/home/ubuntu/miniconda3/bin/python3.12" ]]; then
  PY="/home/ubuntu/miniconda3/bin/python3.12"
elif [[ -x "$API_DIR/.venv/bin/python" ]]; then
  PY="$API_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  echo "No suitable Python found."
  exit 1
fi

echo "Using Python: $PY"

# Use the single pre-downloaded Ollama model by default (no HuggingFace re-downloads).
export QWEN_BACKEND="${QWEN_BACKEND:-ollama}"
export QWEN_OLLAMA_BASE_URL="${QWEN_OLLAMA_BASE_URL:-http://127.0.0.1:11434}"
export QWEN_OLLAMA_MODEL="${QWEN_OLLAMA_MODEL:-qwen4:35b-a3b}"
if [[ "$QWEN_BACKEND" == "ollama" ]]; then
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  if ! curl -sf "$QWEN_OLLAMA_BASE_URL/api/tags" >/dev/null 2>&1; then
    if command -v ollama >/dev/null 2>&1; then
      echo "Starting Ollama server..."
      nohup ollama serve >/tmp/ollama-serve.log 2>&1 &
      for _ in $(seq 1 15); do
        curl -sf "$QWEN_OLLAMA_BASE_URL/api/tags" >/dev/null 2>&1 && break
        sleep 1
      done
    else
      echo "Warning: Ollama is not running at $QWEN_OLLAMA_BASE_URL and 'ollama' was not found."
    fi
  fi
  echo "Backend: ollama ($QWEN_OLLAMA_MODEL @ $QWEN_OLLAMA_BASE_URL)"
fi

cd "$API_DIR"

PORTS_TO_USE="${PORTS:-${PORT:-2010}}"
echo "Starting FastAPI on port(s): $PORTS_TO_USE"
exec "$PY" multi_port.py --ports $PORTS_TO_USE "$@"
