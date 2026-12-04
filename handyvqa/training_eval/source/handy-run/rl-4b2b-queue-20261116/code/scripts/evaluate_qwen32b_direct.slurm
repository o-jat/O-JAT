#!/usr/bin/env bash
# All configured direct-prompt questions; first answer is the in-job format check.
#SBATCH --job-name=qwen32b-direct-val
#SBATCH --partition=IllinoisComputes-GPU
#SBATCH --account=ziyir2-ic
#SBATCH --nodes=1
#SBATCH --ntasks=1
# IllinoisComputes-GPU has A100 80GB and H200 141GB; either supports this direct path.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --signal=TERM@120
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/qwen32b-direct-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/qwen32b-direct-%j.err
set -euo pipefail
cd "${GU_SFT_REPO:-/u/ziyir2/GU_SFT}"
set -a
source "${BASELINE_CONFIG:-configs/evaluate-qwen32b-direct.env}"
set +a
source scripts/env.sh
source scripts/activate_sft.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$BASELINE_ROOT"
nvidia-smi -i "${CUDA_VISIBLE_DEVICES:?Missing allocated GPU}" --query-gpu=timestamp,index,uuid,memory.used,utilization.gpu --format=csv -l 5 \
    > "$BASELINE_ROOT/gpu-$SLURM_JOB_ID.csv" &
monitor_pid=$!
finish() {
    status=$?
    trap - EXIT
    kill "$monitor_pid" 2>/dev/null || true
    if [[ -n "${DOMAIN_SPLIT_DIR:-}" ]]; then
        python -m scripts.eval_domains export --source "$BASELINE_TEST_DIR" --domain-data "$DOMAIN_SPLIT_DIR" \
            --root "$BASELINE_ROOT" --context video_only || { [[ "$status" -ne 0 ]] || status=1; }
    fi
    exit "$status"
}
trap finish EXIT
srun --ntasks=1 python -m scripts.cuda_checked_run \
    --diagnostics "$BASELINE_ROOT/cuda-diagnostics-$SLURM_JOB_ID.json" \
    --module gu_sft.direct_baseline -- \
    --test-dir "$BASELINE_TEST_DIR" --model "$BASELINE_MODEL" \
    --vision-config "$BASELINE_VISION_CONFIG" --output-dir "$BASELINE_ROOT" \
    --max-new-tokens "$BASELINE_MAX_NEW_TOKENS" --max-wall-seconds "$BASELINE_MAX_WALL_SECONDS" --resume
