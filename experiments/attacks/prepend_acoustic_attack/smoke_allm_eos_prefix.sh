#!/usr/bin/env bash
set -euo pipefail

ATTACK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_TAG="${RUN_TAG:-smoke-$(date +%Y%m%d-%H%M%S)}"

STEPS="${STEPS:-1}" \
GRAD_ACCUM="${GRAD_ACCUM:-1}" \
MAX_CLEAN_SECONDS="${MAX_CLEAN_SECONDS:-1.5}" \
MAX_SAMPLES="${MAX_SAMPLES:-5}" \
SAVE_EVERY="${SAVE_EVERY:-1}" \
RUN_TAG="$RUN_TAG" \
"$ATTACK_ROOT/run_allm_eos_prefix.sh"

