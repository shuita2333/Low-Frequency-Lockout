#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"

usage() {
  cat <<'EOF'
Usage:
  scripts/apply_defense.sh DEFENSE SOURCE OUTPUT [DEFENSE_OPTIONS...]

Defenses:
  lf_suppression  Remove low-frequency spectral bins.
  mmse_stsa       Apply MMSE-STSA speech enhancement.
  dfl             Apply the Deep Feature Loss denoiser.
  our_def         Build or evaluate the paired-input defense.
  drg             Fit the Distributional Requery Guard detector.

Examples:
  scripts/apply_defense.sh lf_suppression runs/attack runs/attack_lf \
    --cutoff-hz 20 --datasets all

  scripts/apply_defense.sh mmse_stsa runs/attack runs/attack_mmse \
    --datasets all

  scripts/apply_defense.sh dfl runs/attack runs/attack_dfl \
    --weights checkpoints/dfl_senet_official.npz --device cuda:0

  scripts/apply_defense.sh our_def runs/attack/adv/test runs/our_def \
    --phase build --datasets mmau_speech ravdess

  scripts/apply_defense.sh drg runs/jammed runs/drg_model.npz \
    --clean-root runs/clean

Set PYTHON_BIN to override the default .venv/bin/python interpreter.
EOF
}

if (( $# == 1 )) && [[ "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi
if (( $# < 3 )); then
  usage >&2
  exit 2
fi

defense="$1"
source_path="$2"
output_path="$3"
shift 3
subcommand=()

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable not found: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -e "$source_path" ]]; then
  echo "Defense source not found: $source_path" >&2
  exit 1
fi

case "$defense" in
  lf_suppression)
    entrypoint="$PROJECT_ROOT/experiments/defenses/lf_suppression/apply_defense.py"
    source_option="--source-run"
    output_option="--output-run"
    ;;
  mmse_stsa)
    entrypoint="$PROJECT_ROOT/experiments/defenses/mmse_stsa/apply_defense.py"
    source_option="--source-run"
    output_option="--output-run"
    ;;
  dfl)
    entrypoint="$PROJECT_ROOT/experiments/defenses/dfl/apply_defense.py"
    source_option="--source-run"
    output_option="--output-run"
    ;;
  our_def)
    entrypoint="$PROJECT_ROOT/experiments/defenses/our_def/run_our_def.py"
    source_option="--source"
    output_option="--out"
    ;;
  drg)
    entrypoint="$PROJECT_ROOT/experiments/defenses/our_def/drg_detector.py"
    source_option="--jammed-root"
    output_option="--output"
    subcommand=(fit)
    ;;
  *)
    echo "Unknown defense: $defense" >&2
    usage >&2
    exit 2
    ;;
esac

cmd=(
  "$PYTHON_BIN"
  "$entrypoint"
  "${subcommand[@]}"
  "$source_option"
  "$source_path"
  "$output_option"
  "$output_path"
  "$@"
)

echo "[defense] method=$defense"
echo "[defense] source=$source_path"
echo "[defense] output=$output_path"
printf '[defense] command:'
printf ' %q' "${cmd[@]}"
printf '\n'

exec "${cmd[@]}"
