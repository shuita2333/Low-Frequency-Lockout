#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"

PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
DATA_ROOT="$PROJECT_ROOT/data"
REFERENCE_RUN="$PROJECT_ROOT/runs/ill_d070_rms400_numstates4"

CONTROL_PROFILES=(gaussian pnl_nature pnl_machine pnl_human)
TARGET_SPLITS=(test)
DATASETS=(CoVoST2_en_zh-CN librispeech mmau_sound mmau_speech ravdess)
MAX_FILES_PER_DATASET=100
SEED=0
TARGET_RMS=4.0
OVERWRITE=0
VERIFY=1

if (( $# != 0 )); then
  echo "This script accepts no arguments. Edit its configuration block." >&2
  exit 2
fi

cd "$PROJECT_ROOT"
for profile in "${CONTROL_PROFILES[@]}"; do
  run_id="aligned_${profile}_ill_rms400"
  output_dir="$PROJECT_ROOT/runs/$run_id"
  cmd=(
    "$PYTHON_BIN" -m experiments.attacks.aligned_baselines.generate
    --data-root "$DATA_ROOT"
    --reference-run "$REFERENCE_RUN"
    --target-splits "${TARGET_SPLITS[@]}"
    --datasets "${DATASETS[@]}"
    --output-dir "$output_dir"
    --control-profile "$profile"
    --seed "$SEED"
    --target-rms "$TARGET_RMS"
    --max-files-per-dataset "$MAX_FILES_PER_DATASET"
  )
  if [[ "$OVERWRITE" == "1" ]]; then
    cmd+=(--overwrite)
  elif [[ -e "$output_dir" ]]; then
    echo "Output exists: $output_dir; set OVERWRITE=1 or change the run id." >&2
    exit 2
  fi
  printf '[generate] profile=%s command:' "$profile"
  printf ' %q' "${cmd[@]}"
  printf '\n'
  "${cmd[@]}"
  if [[ "$VERIFY" == "1" ]]; then
    "$PYTHON_BIN" -m experiments.attacks.aligned_baselines.verify \
      --run-dir "$output_dir" --splits "${TARGET_SPLITS[@]}"
  fi
done
