#!/usr/bin/env bash
# Dedicated smoke test. Formal resources are in evaluate_sft_formal.slurm.
#SBATCH --job-name=handyvqa-gpu-smoke
#SBATCH --partition=IllinoisComputes-GPU
#SBATCH --account=ziyir2-ic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=01:30:00
#SBATCH --signal=TERM@120
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/sft-smoke-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/sft-smoke-%j.err
set -euo pipefail
cd "${GU_SFT_REPO:-/u/ziyir2/GU_SFT}"
set -a
source "${EVAL_CONFIG:-configs/evaluate-sft.env}"
set +a
source scripts/env.sh
source scripts/activate_sft.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
IFS=, read -r -a allocated_gpus <<< "${CUDA_VISIBLE_DEVICES:?Missing allocated GPU list}"
[[ ${#allocated_gpus[@]} -eq 1 ]] || { echo 'Smoke requires one full H200 GPU' >&2; exit 1; }
mkdir -p "$EVAL_ROOT"
python -m scripts.check_eval_hardware --shared-smoke --output "$EVAL_ROOT/hardware-$SLURM_JOB_ID.json"
nvidia-smi -i "${allocated_gpus[0]}" --query-gpu=timestamp,index,uuid,memory.used,utilization.gpu --format=csv -l 5 \
    > "$EVAL_ROOT/gpu-${SLURM_JOB_ID}.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
printf '{"passed": false}\n' > "$EVAL_ROOT/tool-smoke-report.json"
printf '{"path": ""}\n' > "$EVAL_ROOT/gpu-smoke-policy-path.json"
smoke_options=()
if [[ "${RESPONSE_ERROR_POLICY:-stop}" == continue ]]; then smoke_options+=(--continue-on-response-error); fi
srun --ntasks=1 python -m gu_sft.smoke_tools --test-dir "$TEST_DIR" --model "$MODEL_PATH" \
    --tools-config "$TOOLS_CONFIG" --output-dir "$EVAL_ROOT/tool-smoke-$SLURM_JOB_ID" \
    --tool-gpu "${allocated_gpus[0]}" --timeout-seconds 2700 "${smoke_options[@]}"
cp "$EVAL_ROOT/tool-smoke-$SLURM_JOB_ID/report.json" "$EVAL_ROOT/tool-smoke-report.json"
policy_smoke_dir="$EVAL_ROOT/gpu-smoke-policy-$SLURM_JOB_ID"
srun --ntasks=1 python -m gu_sft.rollout --test-dir "$TEST_DIR" --model "$MODEL_PATH" \
    --tools-config "$TOOLS_CONFIG" --policy-device cuda:0 --tool-gpu "${allocated_gpus[0]}" \
    --allow-shared-gpu --limit 1 --max-turns "$MAX_TURNS" --max-new-tokens "$MAX_NEW_TOKENS" \
    --question-timeout-seconds "$QUESTION_TIMEOUT_SECONDS" --max-wall-seconds 2400 \
    --output-dir "$policy_smoke_dir"
python -c 'import sys; from gu_sft.rollout import atomic_json; atomic_json(sys.argv[1], {"path":sys.argv[2]})' \
    "$EVAL_ROOT/gpu-smoke-policy-path.json" "$policy_smoke_dir"
python -m scripts.check_eval_ready
if [[ "${AUTO_SUBMIT_FORMAL:-0}" == 1 ]]; then
    python -m scripts.submit_after_smoke
fi
