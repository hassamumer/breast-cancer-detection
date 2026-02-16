#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "${PROJECT_ROOT}/venv/bin/python3" ]]; then
    PYTHON_BIN="${PROJECT_ROOT}/venv/bin/python3"
  else
    PYTHON_BIN="python3"
  fi
fi
CONFIG_PATH="${1:-configs/config.yaml}"

echo "Using config: ${CONFIG_PATH}"

# Ensure local package imports work when running scripts directly.
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
# Keep matplotlib writable in restricted environments.
export MPLCONFIGDIR="${PROJECT_ROOT}/.mplconfig"
# Default to CPU for compatibility on older GPUs; override externally if needed.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"

"${PYTHON_BIN}" data/inspect_dataset.py --config "${CONFIG_PATH}"
"${PYTHON_BIN}" data/prepare_dataset.py --config "${CONFIG_PATH}"
"${PYTHON_BIN}" data/split_dataset.py --config "${CONFIG_PATH}"

"${PYTHON_BIN}" training/train_baseline.py --config "${CONFIG_PATH}"
"${PYTHON_BIN}" training/train_transfer.py --config "${CONFIG_PATH}"

"${PYTHON_BIN}" evaluation/evaluate.py --config "${CONFIG_PATH}"
"${PYTHON_BIN}" evaluation/error_analysis.py --config "${CONFIG_PATH}"

echo "Pipeline completed."
