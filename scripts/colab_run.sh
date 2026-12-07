#!/usr/bin/env bash
set -euo pipefail

# Reproducible git-SHA-pinned burst runner for Google Colab L4 (or remote GPU nodes).
# Usage:
#   ./scripts/colab_run.sh <repo_url> <git_sha> <config_path> [hf_repo_id]

if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
  echo "Usage: $0 <repo_url> <git_sha> <config_path> [hf_repo_id]" >&2
  exit 1
fi

REPO_URL="$1"
GIT_SHA="$2"
CONFIG_PATH="$3"
HF_REPO_ID="${4:-}"

WORKDIR="${JEPA_WORKDIR:-/content/jepa-forge}"
EXP_DIR="$(dirname "$CONFIG_PATH")"

echo "[colab_run] Cloning $REPO_URL into $WORKDIR..."
rm -rf "$WORKDIR"
git clone "$REPO_URL" "$WORKDIR"
cd "$WORKDIR"

echo "[colab_run] Checking out pinned commit $GIT_SHA..."
git checkout --detach "$GIT_SHA"

echo "[colab_run] GPU status:"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

echo "[colab_run] Installing dependencies via uv..."
if ! command -v uv >/dev/null 2>&1; then
  pip install -q uv
fi
uv sync --extra lewm --extra hf

echo "[colab_run] Executing training/evaluation for $CONFIG_PATH..."
uv run python -m jepa_forge.run --config "$CONFIG_PATH"

if [ -n "$HF_REPO_ID" ]; then
  if [ -f "${EXP_DIR}/metrics.json" ]; then
    echo "[colab_run] Uploading ${EXP_DIR}/metrics.json to Hugging Face repo $HF_REPO_ID..."
    uv run hf upload "$HF_REPO_ID" "${EXP_DIR}/metrics.json" "${EXP_DIR}/metrics.json"
  fi
  if [ -d "${EXP_DIR}/checkpoints" ]; then
    echo "[colab_run] Uploading checkpoints to Hugging Face repo $HF_REPO_ID..."
    uv run hf upload "$HF_REPO_ID" "${EXP_DIR}/checkpoints" "${EXP_DIR}/checkpoints"
  fi
fi

echo "[colab_run] Completed pinned run $GIT_SHA."
