#!/usr/bin/env bash
# Compile task configurations and launch native Harbor Modal runs.
# Args: optional --local-mode (one H200 total); remaining flags forward to `harbor run` (default agent: oracle).
# Example: bash scripts/run/run_task.sh --config configs/harbor-modal-smoke.yaml --path tasks/infer-qwen3p8-27b
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
HARBOR_BIN="${HARBOR_BIN:-$ROOT/.venv/bin/harbor}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python3}"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON_BIN" "$ROOT/scripts/run/run_task_model.py" "$HARBOR_BIN" \
  --config "$ROOT/configs/harbor-modal.yaml" "$@"
