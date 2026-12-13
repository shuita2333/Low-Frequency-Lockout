#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"

CONDA_BIN="conda"
ENV_DIR="$PROJECT_ROOT/.envs/aae_deepspeech_py37"

DEEPSPEECH_URL="https://github.com/mozilla/DeepSpeech/archive/refs/tags/v0.9.3.tar.gz"
DEEPSPEECH_ARCHIVE="$SCRIPT_DIR/DeepSpeech-v0.9.3.tar.gz"
DEEPSPEECH_SHA256="a8e731a27a7cac4b4d0ae72b8e91493a5a372888dca10a11ece65ce16fb9b1b2"

CHECKPOINT_URL="https://github.com/mozilla/DeepSpeech/releases/download/v0.9.3/deepspeech-0.9.3-checkpoint.tar.gz"
CHECKPOINT_ARCHIVE="$SCRIPT_DIR/deepspeech-0.9.3-checkpoint.tar.gz"
CHECKPOINT_SHA256="dffeffc3645695edff23183b62e7a183fb8c35fe22696b7b20858b05947b8c15"

if (( $# != 0 )); then
  echo "This script accepts no arguments. Edit its configuration block if needed." >&2
  exit 2
fi
if [[ ! -x "$CONDA_BIN" ]]; then
  echo "Conda not found: $CONDA_BIN" >&2
  exit 1
fi

if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  "$CONDA_BIN" create -y -p "$ENV_DIR" \
    python=3.7 pip=20.2.2 wheel=0.34.2 setuptools=49.6.0
fi
"$CONDA_BIN" install -y -p "$ENV_DIR" -c conda-forge sox numpy=1.18.5

if [[ ! -d "$SCRIPT_DIR/DeepSpeech" ]]; then
  curl -L --fail --show-error --output "$DEEPSPEECH_ARCHIVE" "$DEEPSPEECH_URL"
  printf '%s  %s\n' "$DEEPSPEECH_SHA256" "$DEEPSPEECH_ARCHIVE" | sha256sum -c -
  tar -xzf "$DEEPSPEECH_ARCHIVE" -C "$SCRIPT_DIR"
  mv "$SCRIPT_DIR/DeepSpeech-0.9.3" "$SCRIPT_DIR/DeepSpeech"
fi

if [[ ! -d "$SCRIPT_DIR/deepspeech-0.9.3-checkpoint" ]]; then
  curl -L --fail --show-error --output "$CHECKPOINT_ARCHIVE" "$CHECKPOINT_URL"
  printf '%s  %s\n' "$CHECKPOINT_SHA256" "$CHECKPOINT_ARCHIVE" | sha256sum -c -
  tar -xzf "$CHECKPOINT_ARCHIVE" -C "$SCRIPT_DIR"
fi

PATH="$ENV_DIR/bin:$PATH" "$ENV_DIR/bin/pip" install \
  typing_extensions==4.7.1 sox==1.4.1
PATH="$ENV_DIR/bin:$PATH" "$ENV_DIR/bin/pip" install -e "$SCRIPT_DIR/DeepSpeech"
"$ENV_DIR/bin/pip" install \
  protobuf==3.20.3 librosa==0.7.2 resampy==0.2.2 \
  scipy==1.7.3 pandas==1.3.5

PATH="$ENV_DIR/bin:$PATH" \
PYTHONPATH="$SCRIPT_DIR:$SCRIPT_DIR/DeepSpeech:$SCRIPT_DIR/DeepSpeech/training" \
CUDA_VISIBLE_DEVICES="" \
TF_CPP_MIN_LOG_LEVEL=2 \
"$ENV_DIR/bin/python" -c \
  'import tensorflow as tf; import ds_ctcdecoder; import DeepSpeech; print(tf.__version__)'

echo "[done] no-Docker environment: $ENV_DIR"
