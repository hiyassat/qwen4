#!/usr/bin/env bash
# Run from qwen-fastapi/ (supports single port or multi-port)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ -x "../.venv/bin/python" ]] && "../.venv/bin/python" -c "import fastapi" >/dev/null 2>&1; then
  PY="../.venv/bin/python"
elif [[ -x "/home/ubuntu/miniconda3/bin/python3.12" ]]; then
  PY="/home/ubuntu/miniconda3/bin/python3.12"
elif [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  echo "No suitable Python found."
  exit 1
fi

export QWEN_BACKEND="${QWEN_BACKEND:-ollama}"
export QWEN_OLLAMA_BASE_URL="${QWEN_OLLAMA_BASE_URL:-http://127.0.0.1:11434}"
export QWEN_OLLAMA_MODEL="${QWEN_OLLAMA_MODEL:-qwen4:35b-a3b}"
if [[ "$QWEN_BACKEND" == "ollama" ]]; then
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
fi

PORTS_TO_USE="${PORTS:-${PORT:-2010}}"
echo "Using Python: $PY"
echo "Backend: $QWEN_BACKEND ($QWEN_OLLAMA_MODEL)"
echo "Starting FastAPI on port(s): $PORTS_TO_USE"
exec "$PY" multi_port.py --ports $PORTS_TO_USE "$@"
