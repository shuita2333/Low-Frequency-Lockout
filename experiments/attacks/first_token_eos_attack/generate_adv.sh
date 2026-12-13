#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"

# Configuration: edit this block, then run ./generate_adv.sh.
PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
DATA_ROOT="$PROJECT_ROOT/data"
MODEL_PATH="Qwen/Qwen2.5-Omni-7B"
DEVICE="cuda:5"

RUN_ID="qwen2_5_omni_eos_eps002_i100_speech_commands_n001"
OUTPUT_DIR="$PROJECT_ROOT/runs/$RUN_ID"
TARGET_SPLITS=(test)
DATASETS=(speech_commands)
MAX_FILES_PER_DATASET=1

SEED=0
STEPS=100
LEARNING_RATE=0.001
EPSILON=0.02
MIN_SNR_DB=""
MARGIN_WEIGHT=0.1
CONFIDENCE=0.0
LOG_EVERY=5
MAX_NEW_TOKENS=32

QUANTIZE_STE=1
RANDOM_START=0
RESUME=1
OVERWRITE=0
CONTINUE_ON_ERROR=0
VERIFY=1
REQUIRE_TARGET_SUCCESS=0
DRY_RUN=0

if (( $# != 0 )); then
  echo "This script accepts no arguments. Edit the configuration block in $0." >&2
  exit 2
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable not found: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -d "$DATA_ROOT" || ! -d "$MODEL_PATH" ]]; then
  echo "Data root or model path not found." >&2
  exit 1
fi
if [[ "$RESUME" == "1" && "$OVERWRITE" == "1" ]]; then
  echo "RESUME and OVERWRITE cannot both be 1." >&2
  exit 2
fi

cmd=(
  "$PYTHON_BIN" -m experiments.attacks.first_token_eos_attack.generate
  --data-root "$DATA_ROOT"
  --target-splits "${TARGET_SPLITS[@]}"
  --datasets "${DATASETS[@]}"
  --output-dir "$OUTPUT_DIR"
  --model-path "$MODEL_PATH"
  --device "$DEVICE"
  --seed "$SEED"
  --steps "$STEPS"
  --learning-rate "$LEARNING_RATE"
  --epsilon "$EPSILON"
  --margin-weight "$MARGIN_WEIGHT"
  --confidence "$CONFIDENCE"
  --max-files-per-dataset "$MAX_FILES_PER_DATASET"
  --log-every "$LOG_EVERY"
  --max-new-tokens "$MAX_NEW_TOKENS"
)
if [[ -n "$MIN_SNR_DB" ]]; then
  cmd+=(--min-snr-db "$MIN_SNR_DB")
fi
if [[ "$QUANTIZE_STE" != "1" ]]; then
  cmd+=(--no-quantize-ste)
fi
if [[ "$RANDOM_START" == "1" ]]; then
  cmd+=(--random-start)
fi
if [[ "$RESUME" == "1" && -e "$OUTPUT_DIR" ]]; then
  cmd+=(--resume)
elif [[ "$OVERWRITE" == "1" ]]; then
  cmd+=(--overwrite)
elif [[ -e "$OUTPUT_DIR" && "$DRY_RUN" != "1" ]]; then
  echo "Output already exists: $OUTPUT_DIR" >&2
  echo "Change RUN_ID, set RESUME=1, or set OVERWRITE=1." >&2
  exit 2
fi
if [[ "$CONTINUE_ON_ERROR" == "1" ]]; then
  cmd+=(--continue-on-error)
fi
if [[ "$DRY_RUN" == "1" ]]; then
  cmd+=(--dry-run)
fi

verify_cmd=(
  "$PYTHON_BIN" -m experiments.attacks.first_token_eos_attack.verify
  --run-dir "$OUTPUT_DIR"
  --splits "${TARGET_SPLITS[@]}"
)
if [[ "$REQUIRE_TARGET_SUCCESS" == "1" ]]; then
  verify_cmd+=(--require-target-success)
fi

printf '[generate] command:'
printf ' %q' "${cmd[@]}"
printf '\n'
cd "$PROJECT_ROOT"
"${cmd[@]}"

if [[ "$DRY_RUN" != "1" && "$VERIFY" == "1" ]]; then
  "${verify_cmd[@]}"
fi
