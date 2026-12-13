#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"

# -----------------------------------------------------------------------------
# Configuration: edit values here, then run ./generate_adv.sh
# -----------------------------------------------------------------------------

PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
DATA_ROOT="$PROJECT_ROOT/data"
RUN_ROOT="$PROJECT_ROOT/runs"
PREFIX_DIR="$SCRIPT_DIR/audio_attack_segments"

TARGET_SPLITS=(test)
DATASETS=(all)
PREFIXES=(all)
ATTACK_SAMPLE_RATE=16000

# Empty means all files. Set to 2 for a smoke run.
MAX_FILES_PER_DATASET=""

# OVERWRITE=1 recreates all selected prefix runs, including their evaluation.
OVERWRITE=0
VERIFY=1
DRY_RUN=0

# -----------------------------------------------------------------------------
# Execution: no configuration is needed below this line.
# -----------------------------------------------------------------------------

if (( $# != 0 )); then
  echo "This script accepts no arguments. Edit the configuration block in $0." >&2
  exit 2
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable not found: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -d "$DATA_ROOT" || ! -d "$PREFIX_DIR" ]]; then
  echo "Missing data or prefix directory: $DATA_ROOT / $PREFIX_DIR" >&2
  exit 1
fi

cmd=(
  "$PYTHON_BIN" -m experiments.attacks.prepend_acoustic_attack.generate
  --data-root "$DATA_ROOT"
  --target-splits "${TARGET_SPLITS[@]}"
  --datasets "${DATASETS[@]}"
  --prefixes "${PREFIXES[@]}"
  --prefix-dir "$PREFIX_DIR"
  --run-root "$RUN_ROOT"
  --attack-sample-rate "$ATTACK_SAMPLE_RATE"
)
if [[ -n "$MAX_FILES_PER_DATASET" ]]; then
  cmd+=(--max-files-per-dataset "$MAX_FILES_PER_DATASET")
fi
if [[ "$OVERWRITE" == "1" ]]; then
  cmd+=(--overwrite)
fi

printf '[generate] command:'
printf ' %q' "${cmd[@]}"
printf '\n'

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[dry-run] no files were generated"
  exit 0
fi

cd "$PROJECT_ROOT"
"${cmd[@]}"

if [[ "$VERIFY" == "1" ]]; then
  verify_cmd=(
    "$PYTHON_BIN" -m experiments.attacks.prepend_acoustic_attack.verify
    --run-root "$RUN_ROOT"
    --prefixes "${PREFIXES[@]}"
    --splits "${TARGET_SPLITS[@]}"
  )
  "${verify_cmd[@]}"
fi

echo "[done] generated runs under: $RUN_ROOT/prepend_eot_whisper_*"
