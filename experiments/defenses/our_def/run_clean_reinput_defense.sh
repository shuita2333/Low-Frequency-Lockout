#!/usr/bin/env bash
set -euo pipefail

# Reproducible H1 forced clean re-input defense run.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${PYTHON:-${ROOT_DIR}/.venv/bin/python}"
SCRIPT="${ROOT_DIR}/experiments/defenses/our_def/run_clean_reinput_defense.py"

exec "$PYTHON" "$SCRIPT" --phase "${1:-all}" \
  --models all \
  --datasets CoVoST2_en_zh-CN librispeech mmau_speech ravdess \
  --out "${OUT_DIR:-${ROOT_DIR}/runs/clean_reinput_our_def_v3}" \
  --resume
