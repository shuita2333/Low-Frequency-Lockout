#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"

# -----------------------------------------------------------------------------
# Configuration: edit values here, then run ./generate_adv.sh
# -----------------------------------------------------------------------------

PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
LEGACY_ENV="$PROJECT_ROOT/.envs/aae_deepspeech_py37"
DATA_ROOT="$PROJECT_ROOT/data"

RUN_ID="cw_ds093_this_is_a_test_i1000_n001"
OUTPUT_DIR="$PROJECT_ROOT/runs/$RUN_ID"

TARGET_SPLITS=(test)
DATASETS=(librispeech)
MAX_FILES_PER_DATASET=1
TARGET_PHRASE="this is a test"
SEED=0
ITERATIONS=1000
LEARNING_RATE=100
L2_PENALTY="inf"
CPU_THREADS=16
TIMEOUT_PER_FILE=21600
DECODE_TIMEOUT=600

# The scorer is optional. Empty means DeepSpeech beam search without an LM.
SCORER=""

# This attack is slow. RESUME=1 skips completed per-record results.
RESUME=1
OVERWRITE=0
CONTINUE_ON_ERROR=1
VERIFY=1
REQUIRE_SOURCE_TARGET_SUCCESS=0
DRY_RUN=0

# -----------------------------------------------------------------------------
# Execution: no configuration is needed below this line.
# -----------------------------------------------------------------------------

if (( $# != 0 )); then
  echo "This script accepts no arguments. Edit the configuration block in $0." >&2
  exit 2
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Project Python not found: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -x "$LEGACY_ENV/bin/python" ]]; then
  echo "Legacy attack environment not found: $LEGACY_ENV" >&2
  echo "Run ./setup_no_docker.sh first." >&2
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
if [[ "$OVERWRITE" == "1" && "$RESUME" == "1" ]]; then
  echo "OVERWRITE and RESUME cannot both be 1" >&2
  exit 2
fi

cmd=(
  "$PYTHON_BIN" -m experiments.attacks.audio_adversarial_examples.shared_generate
  --data-root "$DATA_ROOT"
  --target-splits "${TARGET_SPLITS[@]}"
  --datasets "${DATASETS[@]}"
  --output-dir "$OUTPUT_DIR"
  --target-phrase "$TARGET_PHRASE"
  --seed "$SEED"
  --iterations "$ITERATIONS"
  --learning-rate "$LEARNING_RATE"
  --l2-penalty "$L2_PENALTY"
  --max-files-per-dataset "$MAX_FILES_PER_DATASET"
  --legacy-env "$LEGACY_ENV"
  --timeout-per-file "$TIMEOUT_PER_FILE"
  --decode-timeout "$DECODE_TIMEOUT"
  --cpu-threads "$CPU_THREADS"
)
if [[ -n "$SCORER" ]]; then
  cmd+=(--scorer "$SCORER")
fi
if [[ "$RESUME" == "1" ]]; then
  cmd+=(--resume)
fi
if [[ "$OVERWRITE" == "1" ]]; then
  cmd+=(--overwrite)
fi
if [[ "$CONTINUE_ON_ERROR" == "1" ]]; then
  cmd+=(--continue-on-error)
fi
if [[ "$DRY_RUN" == "1" ]]; then
  cmd+=(--dry-run)
fi

verify_cmd=(
  "$PYTHON_BIN" -m experiments.attacks.audio_adversarial_examples.shared_verify
  --run-dir "$OUTPUT_DIR"
  --splits "${TARGET_SPLITS[@]}"
)
if [[ "$REQUIRE_SOURCE_TARGET_SUCCESS" == "1" ]]; then
  verify_cmd+=(--require-source-target-success)
fi

echo "[generate] output_dir=$OUTPUT_DIR"
echo "[generate] target_phrase=$TARGET_PHRASE iterations=$ITERATIONS device=cpu"
printf '[generate] command:'
printf ' %q' "${cmd[@]}"
printf '\n'

cd "$PROJECT_ROOT"
"${cmd[@]}"

if [[ "$DRY_RUN" != "1" && "$VERIFY" == "1" ]]; then
  "${verify_cmd[@]}"
fi
