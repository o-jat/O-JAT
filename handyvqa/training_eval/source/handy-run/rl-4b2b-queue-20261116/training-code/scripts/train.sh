#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
config="${GU_SFT_CONFIG:-$repo_dir/configs/train.env}"
if [[ ! -f "$config" ]]; then
  echo "Copy configs/train.env.example to configs/train.env and configure model/data paths." >&2
  exit 2
fi
source "$config"
source "$repo_dir/scripts/env.sh"
: "${MODEL_PATH:?Set MODEL_PATH}" "${TRAIN_DATA:?Set TRAIN_DATA}" "${RUN_NAME:?Set RUN_NAME}"
[[ "$RUN_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || { echo 'Invalid RUN_NAME' >&2; exit 2; }
[[ -d "$MODEL_PATH" && -f "$TRAIN_DATA" ]] || { echo 'Local model directory or training JSONL missing' >&2; exit 2; }
args=(--model "$MODEL_PATH" --train-data "$TRAIN_DATA"
  --output-dir "$GU_SFT_STORAGE/runs/$RUN_NAME" --local-files-only
  --batch-size "${BATCH_SIZE:-1}" --grad-accum "${GRAD_ACCUM:-8}"
  --vision-preprocessing "${VISION_PREPROCESSING:-vad}"
  --sample-interval "${SAMPLE_INTERVAL:-10}" --max-image-size "${MAX_IMAGE_SIZE:-512}"
  --sample-fps "${SAMPLE_FPS:-2}" --min-pixels "${MIN_PIXELS:-4096}"
  --max-frames "${MAX_FRAMES:-16}" --max-pixels "${MAX_PIXELS:-262144}"
  --max-length "${MAX_LENGTH:-0}" --precision "${PRECISION:-bf16}"
  --epochs "${EPOCHS:-1}" --learning-rate "${LEARNING_RATE:-5e-6}"
  --lr-scheduler "${LR_SCHEDULER:-linear}" --warmup-ratio "${WARMUP_RATIO:-0}"
  --weight-decay "${WEIGHT_DECAY:-0}"
  --save-steps "${SAVE_STEPS:-100}" --eval-steps "${EVAL_STEPS:-100}"
  --logging-steps "${LOGGING_STEPS:-10}" --workers "${WORKERS:-0}")
[[ -z "${EVAL_DATA:-}" ]] || args+=(--eval-data "$EVAL_DATA")
[[ -z "${VIDEO_ROOT:-}" ]] || args+=(--video-root "$VIDEO_ROOT")
[[ -z "${INPUT_PREFIX:-}" ]] || args+=(--input-prefix "$INPUT_PREFIX")
[[ -z "${DS_CONFIG:-}" ]] || args+=(--deepspeed "$DS_CONFIG")
[[ -z "${RESUME_FROM_CHECKPOINT:-}" ]] || args+=(--resume-from-checkpoint "$RESUME_FROM_CHECKPOINT")
# All remaining CLI flags override the defaults above.
for option in "$@"; do
  if [[ "$option" == --dry-run || "$option" == --check-data ]]; then
    exec python -m gu_sft.train "${args[@]}" "$@"
  fi
done
: "${NPROC_PER_NODE:?Set the GPU count in the training config}"
[[ "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]] || { echo 'NPROC_PER_NODE must be a positive integer' >&2; exit 2; }
if [[ -n "${SLURM_GPUS_ON_NODE:-}" && "$SLURM_GPUS_ON_NODE" != "${NPROC_PER_NODE:-1}" ]]; then
  echo 'NPROC_PER_NODE must match the allocated GPU count' >&2
  exit 2
fi
exec torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-1}" \
  -m gu_sft.train "${args[@]}" "$@"
