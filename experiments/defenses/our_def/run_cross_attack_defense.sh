#!/usr/bin/env bash
set -euo pipefail

# Reproducible D1-2 forced cross-attack defense run.
# Default PNL column = PNL-natural; override with --pnl-variant machine|human.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${PYTHON:-${ROOT_DIR}/.venv/bin/python}"
SCRIPT="${ROOT_DIR}/experiments/defenses/our_def/run_cross_attack_defense.py"

exec "$PYTHON" "$SCRIPT" --phase "${1:-all}" \
  --pnl-variant "${PNL_VARIANT:-nature}" \
  --attacks all \
  --models all \
  --datasets mmau_speech ravdess \
  --out "${OUT_DIR:-${ROOT_DIR}/runs/cross_attack_our_def}" \
  --resume
