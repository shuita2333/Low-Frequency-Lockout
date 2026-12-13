#!/usr/bin/env bash
set -euo pipefail

ATTACK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$ATTACK_ROOT/../../.." && pwd)"
QWEN_STEP_PYTHON="${QWEN_STEP_PYTHON:-$PROJECT_ROOT/.venv/bin/python}"
MINICPM_PYTHON="${MINICPM_PYTHON:-python}"
GPU_A="${GPU_A:-6}"
GPU_B="${GPU_B:-7}"
STEPS="${STEPS:-250}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
MAX_CLEAN_SECONDS="${MAX_CLEAN_SECONDS:-4.0}"
MAX_SAMPLES="${MAX_SAMPLES:-1000}"
SAVE_EVERY="${SAVE_EVERY:-25}"
RUN_TAG="${RUN_TAG:-full}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/runs/attacks/allm_eos_prefix/$RUN_TAG}"
LOG_ROOT="$OUTPUT_ROOT/logs"
GPU_WAIT_INTERVAL_SECONDS="${GPU_WAIT_INTERVAL_SECONDS:-30}"
GPU_WAIT_TIMEOUT_SECONDS="${GPU_WAIT_TIMEOUT_SECONDS:-0}"
MIN_FREE_MIB_QWEN3="${MIN_FREE_MIB_QWEN3:-75000}"
MIN_FREE_MIB_OTHER="${MIN_FREE_MIB_OTHER:-55000}"
MAX_OOM_RETRIES="${MAX_OOM_RETRIES:-3}"

mkdir -p "$LOG_ROOT"
cd "$ATTACK_ROOT"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

common_args=(
  --data-root "$PROJECT_ROOT/data/train"
  --datasets all
  --steps "$STEPS"
  --grad-accum "$GRAD_ACCUM"
  --max-clean-seconds "$MAX_CLEAN_SECONDS"
  --max-samples "$MAX_SAMPLES"
  --save-every "$SAVE_EVERY"
)

wait_for_gpu() {
  local gpu="$1"
  local required_mib="$2"
  local label="$3"
  local waited=0
  while true; do
    local free_mib
    free_mib="$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
    if (( free_mib >= required_mib )); then
      echo "[gpu-ready] model=$label gpu=$gpu free_mib=$free_mib required_mib=$required_mib"
      return 0
    fi
    if (( GPU_WAIT_TIMEOUT_SECONDS > 0 && waited >= GPU_WAIT_TIMEOUT_SECONDS )); then
      echo "[gpu-timeout] model=$label gpu=$gpu free_mib=$free_mib required_mib=$required_mib" >&2
      return 1
    fi
    echo "[gpu-wait] model=$label gpu=$gpu free_mib=$free_mib required_mib=$required_mib"
    sleep "$GPU_WAIT_INTERVAL_SECONDS"
    waited=$((waited + GPU_WAIT_INTERVAL_SECONDS))
  done
}

run_model_once() {
  local python_bin="$1"
  local model="$2"
  local gpu="$3"
  local log_file="$LOG_ROOT/$model.log"
  local resume_args=()
  if [[ -f "$OUTPUT_ROOT/$model/training_summary.json" ]]; then
    echo "[skip-complete] model=$model output=$OUTPUT_ROOT/$model" | tee -a "$log_file"
    return 0
  fi
  if [[ -f "$OUTPUT_ROOT/$model/checkpoint_latest.pt" ]]; then
    resume_args+=(--resume)
  fi
  "$python_bin" -m allm_eos_prefix.train \
    --model "$model" \
    --device "cuda:$gpu" \
    --output-dir "$OUTPUT_ROOT/$model" \
    "${resume_args[@]}" \
    "${common_args[@]}" \
    2>&1 | tee -a "$log_file"
}

run_model() {
  local python_bin="$1"
  local model="$2"
  local gpu="$3"
  local required_mib="$4"
  local attempt=0
  if [[ -f "$OUTPUT_ROOT/$model/training_summary.json" ]]; then
    echo "[skip-complete] model=$model output=$OUTPUT_ROOT/$model" | tee -a "$LOG_ROOT/$model.log"
    return 0
  fi
  while true; do
    wait_for_gpu "$gpu" "$required_mib" "$model"
    echo "[attempt] model=$model attempt=$((attempt + 1))" | tee -a "$LOG_ROOT/$model.log"
    if PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True run_model_once "$python_bin" "$model" "$gpu"; then
      return 0
    fi
    if ! tail -n 120 "$LOG_ROOT/$model.log" | grep -qi "out of memory"; then
      return 1
    fi
    attempt=$((attempt + 1))
    if (( attempt > MAX_OOM_RETRIES )); then
      echo "[oom-abort] model=$model retries=$attempt" | tee -a "$LOG_ROOT/$model.log" >&2
      return 1
    fi
    echo "[oom-retry] model=$model retry=$attempt" | tee -a "$LOG_ROOT/$model.log"
  done
}

run_gpu_a() {
  run_model "$QWEN_STEP_PYTHON" qwen2_5_omni "$GPU_A" "$MIN_FREE_MIB_OTHER"
  run_model "$MINICPM_PYTHON" minicpm_o_4_5 "$GPU_A" "$MIN_FREE_MIB_OTHER"
  run_model "$QWEN_STEP_PYTHON" step_audio_2 "$GPU_A" "$MIN_FREE_MIB_OTHER"
}

run_gpu_a &
pid_a=$!
run_model "$QWEN_STEP_PYTHON" qwen3_omni "$GPU_B" "$MIN_FREE_MIB_QWEN3" &
pid_b=$!

status=0
wait "$pid_a" || status=$?
wait "$pid_b" || status=$?
exit "$status"
