#!/usr/bin/env bash
# Idempotent Cloud Agent install for AI Lawyer.
# Creates a virtualenv, installs Python dependencies, and caches the
# local embedding model that KnowledgeStore loads on first use.
set -euo pipefail

if [ ! -d /agent/repos/ai-lawyer ]; then
  exit 0
fi
cd /agent/repos/ai-lawyer

export DEBIAN_FRONTEND=noninteractive
if ! python3 -c 'import ensurepip' >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y python3-venv
fi

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
# Cloud Agent VMs have no NVIDIA GPU. Install the CPU wheel first so
# sentence-transformers does not pull the multi-gigabyte CUDA build.
# only-if-needed (pip's default) then keeps this wheel when it
# satisfies requirements.txt.
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
# pytest is the test runner; it is not an application dependency.
.venv/bin/pip install pytest

# Cache intfloat/multilingual-e5-base (~1 GB) so API startup does not download it.
.venv/bin/python - <<'PY'
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

HuggingFaceEmbedding(model_name="intfloat/multilingual-e5-base")
print("embedding model cached")
PY
