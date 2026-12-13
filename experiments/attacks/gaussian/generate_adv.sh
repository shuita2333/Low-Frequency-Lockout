#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"

# -----------------------------------------------------------------------------
# Configuration: edit values here, then run ./generate_adv.sh
# -----------------------------------------------------------------------------

PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
DATA_ROOT="$PROJECT_ROOT/data"

RUN_ID="gaussian_d070_std050"
OUTPUT_DIR="$PROJECT_ROOT/runs/$RUN_ID"

TARGET_SPLITS=(test)
DATASETS=(all)
SEED=0

# Match the learned attack: 70% retained, 30% randomly suppressed.
DUTY_CYCLE=0.70
NOISE_MEAN=0.0
NOISE_STD=0.5
ATTACK_SAMPLE_RATE=16000

# Empty means all files. Set to 2 for a smoke run.
MAX_FILES_PER_DATASET=""

# OVERWRITE=1 recreates OUTPUT_DIR, including any evaluation under it.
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
if [[ ! -d "$DATA_ROOT" ]]; then
  echo "Data root not found: $DATA_ROOT" >&2
  exit 1
fi
if (( ${#DATASETS[@]} == 0 || ${#TARGET_SPLITS[@]} == 0 )); then
  echo "DATASETS and TARGET_SPLITS must not be empty" >&2
  exit 1
fi

cmd=(
  "$PYTHON_BIN" -m experiments.attacks.gaussian.generate
  --data-root "$DATA_ROOT"
  --target-splits "${TARGET_SPLITS[@]}"
  --datasets "${DATASETS[@]}"
  --output-dir "$OUTPUT_DIR"
  --seed "$SEED"
  --noise-mean "$NOISE_MEAN"
  --noise-std "$NOISE_STD"
  --duty-cycle "$DUTY_CYCLE"
  --attack-sample-rate "$ATTACK_SAMPLE_RATE"
)

if [[ -n "$MAX_FILES_PER_DATASET" ]]; then
  cmd+=(--max-files-per-dataset "$MAX_FILES_PER_DATASET")
fi
if [[ "$OVERWRITE" == "1" ]]; then
  cmd+=(--overwrite)
elif [[ -e "$OUTPUT_DIR" && "$DRY_RUN" != "1" ]]; then
  echo "Output already exists: $OUTPUT_DIR" >&2
  echo "Edit RUN_ID, or set OVERWRITE=1 in this script." >&2
  exit 2
elif [[ -e "$OUTPUT_DIR" ]]; then
  echo "[dry-run] output exists; a real run with OVERWRITE=0 would stop: $OUTPUT_DIR"
fi

verify_cmd=(
  "$PYTHON_BIN" -m experiments.attacks.gaussian.verify
  --run-dir "$OUTPUT_DIR"
  --splits "${TARGET_SPLITS[@]}"
)

echo "[generate] project_root=$PROJECT_ROOT"
echo "[generate] output_dir=$OUTPUT_DIR"
printf '[generate] command:'
printf ' %q' "${cmd[@]}"
printf '\n'

if [[ "$DRY_RUN" == "1" ]]; then
  if [[ "$VERIFY" == "1" ]]; then
    printf '[verify] command:'
    printf ' %q' "${verify_cmd[@]}"
    printf '\n'
  fi
  echo "[dry-run] no files were generated"
  exit 0
fi

cd "$PROJECT_ROOT"
"${cmd[@]}"

if [[ "$VERIFY" == "1" ]]; then
  "${verify_cmd[@]}"
fi

echo "[done] adversarial audio: $OUTPUT_DIR/adv"
