#!/usr/bin/env bash
#SBATCH --job-name=handyvqa-sft-eval
#SBATCH --partition=secondary
#SBATCH --account=ziyir2-ic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H100:2
#SBATCH --constraint=H100
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=03:30:00
#SBATCH --signal=TERM@120
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/sft-eval-%A_%a.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/sft-eval-%A_%a.err
set -euo pipefail
cd "${GU_SFT_REPO:-/u/ziyir2/GU_SFT}"
set -a
source "${EVAL_CONFIG:-configs/evaluate-sft.env}"
set +a
source scripts/env.sh
source scripts/activate_sft.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
IFS=, read -r -a allocated_gpus <<< "${CUDA_VISIBLE_DEVICES:?Missing allocated GPU list}"
[[ ${#allocated_gpus[@]} -eq 2 ]] || { echo 'Requires two full H100 or H200 GPUs' >&2; exit 1; }
mkdir -p "$EVAL_ROOT"
# Record utilization during the requested evaluation.
nvidia-smi -i "${allocated_gpus[0]},${allocated_gpus[1]}" --query-gpu=timestamp,index,uuid,memory.used,utilization.gpu --format=csv -l 5 \
    > "$EVAL_ROOT/gpu-${SLURM_JOB_ID}.csv" &
monitor_pid=$!
finish() {
    status=$?
    trap - EXIT
    kill "$monitor_pid" 2>/dev/null || true
    if [[ "${EVAL_MODE:-formal}" == formal && -n "${DOMAIN_SPLIT_DIR:-}" ]]; then
        python -m scripts.eval_domains export --source "$TEST_DIR" --domain-data "$DOMAIN_SPLIT_DIR" \
            --root "$EVAL_ROOT" --context tool_rollout || { [[ "$status" -ne 0 ]] || status=1; }
    fi
    exit "$status"
}
trap finish EXIT
common=(--test-dir "$TEST_DIR" --model "$MODEL_PATH" --tools-config "$TOOLS_CONFIG"
        --policy-device cuda:0 --tool-gpu "${allocated_gpus[1]}"
        --max-turns "$MAX_TURNS" --max-new-tokens "$MAX_NEW_TOKENS"
        --question-timeout-seconds "$QUESTION_TIMEOUT_SECONDS" --max-wall-seconds "$MAX_WALL_SECONDS")
if [[ "${EVAL_MODE:-formal}" == smoke || "${EVAL_MODE:-formal}" == gpu-smoke ]]; then
    # Separate forced tool test from model-chosen autonomous conversations.
    # Invalidate prior success before a fresh check; an interrupted attempt cannot leave it trusted.
    printf '{"passed": false}\n' > "$EVAL_ROOT/tool-smoke-report.json"
    if [[ "$EVAL_MODE" == gpu-smoke ]]; then
        printf '{"path": ""}\n' > "$EVAL_ROOT/gpu-smoke-policy-path.json"
    fi
    smoke_options=()
    if [[ "${RESPONSE_ERROR_POLICY:-stop}" == continue ]]; then smoke_options+=(--continue-on-response-error); fi
    if srun --ntasks=1 python -m gu_sft.smoke_tools --test-dir "$TEST_DIR" --model "$MODEL_PATH" \
        --tools-config "$TOOLS_CONFIG" --output-dir "$EVAL_ROOT/tool-smoke-$SLURM_JOB_ID" \
        --tool-gpu "${allocated_gpus[1]}" --timeout-seconds 2700 "${smoke_options[@]}"; then
        cp "$EVAL_ROOT/tool-smoke-$SLURM_JOB_ID/report.json" "$EVAL_ROOT/tool-smoke-report.json"
    else
        exit 1
    fi
    if [[ "$EVAL_MODE" == gpu-smoke ]]; then
        policy_smoke_dir="$EVAL_ROOT/gpu-smoke-policy-$SLURM_JOB_ID"
        srun --ntasks=1 python -m gu_sft.rollout "${common[@]}" --limit 1 --output-dir "$policy_smoke_dir"
        python -c 'import sys; from gu_sft.rollout import atomic_json; atomic_json(sys.argv[1], {"path":sys.argv[2]})' \
            "$EVAL_ROOT/gpu-smoke-policy-path.json" "$policy_smoke_dir"
        python -m scripts.check_eval_ready
        if [[ "${AUTO_SUBMIT_FORMAL:-0}" == 1 ]]; then
            python -m scripts.submit_after_smoke
        fi
    fi
elif [[ "${EVAL_MODE:-formal}" == pilot ]]; then
    if [[ -f "$EVAL_ROOT/pilot/run.json" ]]; then common+=(--resume); fi
    srun --ntasks=1 python -m gu_sft.rollout "${common[@]}" --question-ids "$PILOT_IDS" --output-dir "$EVAL_ROOT/pilot"
else
    if [[ "${VALIDATION_MODE:-gpu}" == direct ]]; then
        # Direct evaluation runs only the requested samples, without preflight probes.
        common+=(--skip-preflight)
    else
        python -m scripts.check_eval_ready
        python -m scripts.check_eval_hardware --output "$EVAL_ROOT/hardware-$SLURM_JOB_ID.json"
    fi
    shard="${SLURM_ARRAY_TASK_ID:?Requires an array task}"
    shard_dir="$EVAL_ROOT/shard-$shard"
    if [[ -f "$shard_dir/run.json" ]]; then common+=(--resume); fi
    srun --ntasks=1 python -m gu_sft.rollout "${common[@]}" --shard-index "$shard" --num-shards "$NUM_SHARDS" --output-dir "$shard_dir"
fi
