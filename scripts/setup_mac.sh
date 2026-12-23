#!/usr/bin/env bash
# setup_mac.sh — one-time setup on macOS: Python env, dependencies, env files, A2A agents.
#
# Usage:  bash scripts/setup_mac.sh
# Env:    PYTHON_VERSION=3.12   (default)  Python used for .venv
#         SKIP_AGENTS_CHECK=1              skip the factcheck_agents import check
#
# Afterwards:  bash scripts/start_agents.sh   (starts the 10 A2A agents, ports 9001-9010)
#              bash scripts/stop_agents.sh

set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON_VERSION="${PYTHON_VERSION:-3.12}"

[ "$(uname -s)" = "Darwin" ] || { echo "ERROR: macOS only." >&2; exit 1; }

echo "==> [1/6] uv"
if ! command -v uv >/dev/null 2>&1; then
  command -v brew >/dev/null 2>&1 || { echo "ERROR: install Homebrew first (https://brew.sh)." >&2; exit 1; }
  brew install uv
fi
uv --version

echo "==> [2/6] Python ${PYTHON_VERSION} + dependencies (.venv, from uv.lock)"
uv sync --python "${PYTHON_VERSION}" --extra dev

PYTHON=".venv/bin/python"

echo "==> [3/6] Env files"
if [ ! -f .env ]; then
  if [ -f .env.mac ]; then cp .env.mac .env; echo "created .env from .env.mac"
  elif [ -f .env.mac.example ]; then cp .env.mac.example .env; echo "created .env from .env.mac.example — edit DATA_ROOT/PLATFORM"
  else cp .env.example .env; echo "created .env from .env.example"; fi
else
  echo ".env already exists — left untouched"
fi

echo "==> [4/6] Jupyter kernel"
"$PYTHON" -m ipykernel install --user --name fake-news-detection --display-name "fake-news-detection (.venv)"

echo "==> [5/6] Agent runtime dirs"
mkdir -p logs .pids

echo "==> [6/6] Verify"
"$PYTHON" - <<'PY'
import torch
print("torch", torch.__version__, "| mps:", torch.backends.mps.is_available())
import transformers, h5py, pandas, sklearn
print("transformers", transformers.__version__)
PY
if [ "${SKIP_AGENTS_CHECK:-0}" != "1" ]; then
  "$PYTHON" -c "from factcheck_agents.config import a2a_ports; print('agents:', ', '.join(f'{k}:{v}' for k, v in a2a_ports().items()))"
fi

echo
echo "Setup done. Next:"
echo "  - Add API keys to .env: OPENAI_API_KEY, TAVILY_API_KEY (see factcheck_agents/README.md)"
echo "  - Set COOLANT_CKPT_PATH in .env if you use a trained COOLANT checkpoint"
echo "  - bash scripts/start_agents.sh"
