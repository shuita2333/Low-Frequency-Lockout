#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"

# -----------------------------------------------------------------------------
# Configuration: edit values here, then run ./generate_adv.sh
# -----------------------------------------------------------------------------

PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
DATA_ROOT="$PROJECT_ROOT/data"

RUN_PREFIX="pnl"
NOISE_PROFILES=(nature machine human)
TARGET_SPLITS=(test)
DATASETS=(all)
SEED=0

# Common full-waveform RMS budget from Appendix D of the paper.
NOISE_RMS=4.0
ATTACK_SAMPLE_RATE=16000

# Empty means all files. Set to 2 for a smoke run.
MAX_FILES_PER_DATASET=""

# OVERWRITE=1 recreates all three output directories, including evaluations.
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
if (( ${#DATASETS[@]} == 0 || ${#TARGET_SPLITS[@]} == 0 || ${#NOISE_PROFILES[@]} == 0 )); then
  echo "DATASETS, TARGET_SPLITS, and NOISE_PROFILES must not be empty" >&2
  exit 1
fi

for profile in "${NOISE_PROFILES[@]}"; do
  output_dir="$PROJECT_ROOT/runs/${RUN_PREFIX}_${profile}_rms400"
  if [[ -e "$output_dir" && "$OVERWRITE" != "1" && "$DRY_RUN" != "1" ]]; then
    echo "Output already exists: $output_dir" >&2
    echo "Edit RUN_PREFIX, or set OVERWRITE=1 in this script." >&2
    exit 2
  fi
done

cd "$PROJECT_ROOT"
for profile in "${NOISE_PROFILES[@]}"; do
  output_dir="$PROJECT_ROOT/runs/${RUN_PREFIX}_${profile}_rms400"
  cmd=(
    "$PYTHON_BIN" -m experiments.attacks.pnl.generate
    --data-root "$DATA_ROOT"
    --target-splits "${TARGET_SPLITS[@]}"
    --datasets "${DATASETS[@]}"
    --output-dir "$output_dir"
    --noise-profile "$profile"
    --seed "$SEED"
    --noise-rms "$NOISE_RMS"
    --attack-sample-rate "$ATTACK_SAMPLE_RATE"
  )
  if [[ -n "$MAX_FILES_PER_DATASET" ]]; then
    cmd+=(--max-files-per-dataset "$MAX_FILES_PER_DATASET")
  fi
  if [[ "$OVERWRITE" == "1" ]]; then
    cmd+=(--overwrite)
  fi

  verify_cmd=(
    "$PYTHON_BIN" -m experiments.attacks.pnl.verify
    --run-dir "$output_dir"
    --splits "${TARGET_SPLITS[@]}"
  )

  echo "[generate] profile=$profile output_dir=$output_dir"
  printf '[generate] command:'
  printf ' %q' "${cmd[@]}"
  printf '\n'
  if [[ "$DRY_RUN" == "1" ]]; then
    if [[ "$VERIFY" == "1" ]]; then
      printf '[verify] command:'
      printf ' %q' "${verify_cmd[@]}"
      printf '\n'
    fi
    continue
  fi

  "${cmd[@]}"
  if [[ "$VERIFY" == "1" ]]; then
    "${verify_cmd[@]}"
  fi
done

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[dry-run] no files were generated"
else
  echo "[done] generated ${#NOISE_PROFILES[@]} matched-budget PNL runs"
fi
