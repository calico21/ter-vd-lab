#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAB_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/alexr/project_gp_env/bin/python3}"

cd "${LAB_ROOT}"
export PYTHONPATH="${LAB_ROOT}:${PYTHONPATH:-}"

echo "[dev.sh] Starting FastAPI backend on http://127.0.0.1:8000 ..."
"${PYTHON_BIN}" -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload &
API_PID=$!

trap 'kill ${API_PID} 2>/dev/null || true' EXIT

if [ -d "${LAB_ROOT}/frontend/node_modules" ]; then
  echo "[dev.sh] Starting Vite frontend on http://localhost:5173 ..."
  cd "${LAB_ROOT}/frontend"
  npm run dev
else
  echo "[dev.sh] frontend/node_modules not found. Run 'cd frontend && npm install' first."
  wait "${API_PID}"
fi
