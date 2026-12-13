#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

# -----------------------------------------------------------------------------
# Configuration: edit values here, then run ./generate_adv.sh
# -----------------------------------------------------------------------------

PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
DATA_ROOT="$PROJECT_ROOT/data"

RUN_ID="ill_d070_rms400_numstates4"
OUTPUT_DIR="$PROJECT_ROOT/runs/$RUN_ID"

TRAIN_SPLIT="train"
TARGET_SPLITS=(test)
DATASETS=(all)
SEED=0

DUTY_CYCLE=0.70
DURATION_MODEL_PATH="/path/to/Qwen2.5-Omni-7B"
DURATION_DEVICE="cuda:0"
DURATION_WINDOW_SECONDS=(1 5 10)

# Frame-energy settings are used only when ACTIVE_ONLY=1 for frequency fitting.
FRAME_MS=25
HOP_MS=10
THRESHOLD_MODE="adaptive"
RELATIVE_THRESHOLD_DB=-40
NOISE_PERCENTILE=10
NOISE_MARGIN_DB=6
PEAK_MARGIN_DB=3
ABSOLUTE_ENERGY=1e-6

LOW_FREQ_MIN_HZ=5
LOW_FREQ_MAX_HZ=20
NUM_STATES=4
LAPLACE_ALPHA=1.0
ACTIVE_ONLY=0

ATTACK_SAMPLE_RATE=16000
RMS_BUDGET=4.0
FADE_MS=10
TEMPLATE_OFFSET_POLICY="start"

# Empty means no file limit. Set to 2, for example, for a smoke run.
MAX_FILES_PER_DATASET=""

# OVERWRITE=1 deletes and recreates the entire OUTPUT_DIR, including evaluation.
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
if [[ ! -d "$DURATION_MODEL_PATH" ]]; then
  echo "Duration model directory not found: $DURATION_MODEL_PATH" >&2
  exit 1
fi
if (( ${#DATASETS[@]} == 0 || ${#TARGET_SPLITS[@]} == 0 )); then
  echo "DATASETS and TARGET_SPLITS must not be empty" >&2
  exit 1
fi

cmd=(
  "$PYTHON_BIN" -m produce_attack_audio.cli
  --data-root "$DATA_ROOT"
  --train-split "$TRAIN_SPLIT"
  --target-splits "${TARGET_SPLITS[@]}"
  --datasets "${DATASETS[@]}"
  --output-dir "$OUTPUT_DIR"
  --seed "$SEED"
  --duty-cycle "$DUTY_CYCLE"
  --duration-model-path "$DURATION_MODEL_PATH"
  --duration-device "$DURATION_DEVICE"
  --duration-window-seconds "${DURATION_WINDOW_SECONDS[@]}"
  --frame-ms "$FRAME_MS"
  --hop-ms "$HOP_MS"
  --threshold-mode "$THRESHOLD_MODE"
  --relative-threshold-db "$RELATIVE_THRESHOLD_DB"
  --noise-percentile "$NOISE_PERCENTILE"
  --noise-margin-db "$NOISE_MARGIN_DB"
  --peak-margin-db "$PEAK_MARGIN_DB"
  --absolute-energy "$ABSOLUTE_ENERGY"
  --low-freq-min-hz "$LOW_FREQ_MIN_HZ"
  --low-freq-max-hz "$LOW_FREQ_MAX_HZ"
  --num-states "$NUM_STATES"
  --laplace-alpha "$LAPLACE_ALPHA"
  --attack-sample-rate "$ATTACK_SAMPLE_RATE"
  --rms-budget "$RMS_BUDGET"
  --fade-ms "$FADE_MS"
  --template-offset-policy "$TEMPLATE_OFFSET_POLICY"
)

if [[ -n "$MAX_FILES_PER_DATASET" ]]; then
  cmd+=(--max-files-per-dataset "$MAX_FILES_PER_DATASET")
fi
if [[ "$ACTIVE_ONLY" == "1" ]]; then
  cmd+=(--active-only)
fi
if [[ "$OVERWRITE" == "1" ]]; then
  cmd+=(--overwrite)
elif [[ -e "$OUTPUT_DIR" && "$DRY_RUN" != "1" ]]; then
  echo "Output already exists: $OUTPUT_DIR" >&2
  echo "Edit RUN_ID, or set OVERWRITE=1 in this script to replace the entire run." >&2
  exit 2
elif [[ -e "$OUTPUT_DIR" ]]; then
  echo "[dry-run] output exists; a real run with OVERWRITE=0 would stop: $OUTPUT_DIR"
fi

verify_cmd=(
  "$PYTHON_BIN" -m produce_attack_audio.verify_outputs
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
