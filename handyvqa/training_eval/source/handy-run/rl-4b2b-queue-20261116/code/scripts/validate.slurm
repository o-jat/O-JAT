#!/usr/bin/env bash
# Supplied-history validation only: trained 8B, no SAM or tool execution.
#SBATCH --job-name=gu-handyvqa-val
#SBATCH --partition=secondary
#SBATCH --account=ziyir2-ic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/validation-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/validation-%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Requires a Slurm allocation}"
cd "${GU_SFT_REPO:-/u/ziyir2/GU_SFT}"
source "${GU_SFT_CONFIG:-configs/train.env}"
source scripts/env.sh
source scripts/activate_sft.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
model="$GU_SFT_STORAGE/runs/$RUN_NAME/final"
validation_dir="$GU_SFT_STORAGE/runs/$RUN_NAME/validation-$SLURM_JOB_ID"
mkdir "$validation_dir"
python -m pip freeze > "$validation_dir/packages.txt"
python -m gu_sft.infer --model "$model" --data "$EVAL_DATA" --stage all \
  --precision bf16 --device cuda --max-new-tokens 2048 \
  --output "$validation_dir/predictions.jsonl"
# The VLM process has exited before loading the text metric encoders.
python -m gu_sft.validation_metrics --data "$EVAL_DATA" \
  --predictions "$validation_dir/predictions.jsonl" --output "$validation_dir/metrics.json" \
  --roberta-model "$GU_SFT_STORAGE/models/metrics/roberta-large" \
  --bert-model "$GU_SFT_STORAGE/models/metrics/bert-base-uncased" --device cuda
