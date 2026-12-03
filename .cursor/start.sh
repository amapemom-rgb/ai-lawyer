#!/usr/bin/env bash
# Boot the AI Lawyer API. Safe to run again: if /health already answers, exit.
set -euo pipefail

if [ ! -d /agent/repos/ai-lawyer ]; then
  exit 0
fi
cd /agent/repos/ai-lawyer

if [ ! -x .venv/bin/python ]; then
  echo "ai-lawyer virtualenv is missing (.venv). Run install first." >&2
  exit 1
fi

if curl -sf --max-time 2 http://127.0.0.1:8080/health >/dev/null; then
  echo "AI Lawyer API already listening on port 8080"
  exit 0
fi

exec .venv/bin/python -m src.api.main
