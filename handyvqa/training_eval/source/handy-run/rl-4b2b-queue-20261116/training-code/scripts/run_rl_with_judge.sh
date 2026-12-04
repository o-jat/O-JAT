#!/usr/bin/env bash
# One judge GPU is separate from all policy/reference training GPUs.
set -euo pipefail
: "${GU_RL_TRAIN_GPUS:?Set the number of policy GPUs}"
: "${JUDGE_MODEL:?Set a separate frozen Qwen judge}"
: "${SLURM_JOB_ID:?Run inside the full training allocation}"
source scripts/env.sh
export GU_SFT_VENV="${GU_SFT_VENV:-$GU_SFT_STORAGE/venvs/rl}"
source scripts/activate_sft.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
IFS=',' read -r -a allocated_gpus <<< "${CUDA_VISIBLE_DEVICES:?Slurm must expose the allocated GPUs}"
if (( ${#allocated_gpus[@]} != GU_RL_TRAIN_GPUS + 1 )); then
    echo 'Allocation must contain policy GPUs plus one dedicated judge GPU' >&2
    exit 1
fi
judge_gpu="${allocated_gpus[$GU_RL_TRAIN_GPUS]}"
policy_gpus=$(IFS=','; echo "${allocated_gpus[*]:0:$GU_RL_TRAIN_GPUS}")
diagnostics="$GU_SFT_STORAGE/logs/rl-${SLURM_JOB_ID}-judge"
mkdir -p "$diagnostics"
export GU_RL_JUDGE_STATE_FILE="$diagnostics/ready.json"
CUDA_VISIBLE_DEVICES="$judge_gpu" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u scripts/rl_judge_server.py \
    --model "$JUDGE_MODEL" --cache "$GU_SFT_STORAGE/cache/rl_judge/report-scores.sqlite3" \
    --journal "$diagnostics/scores.jsonl" --state-file "$GU_RL_JUDGE_STATE_FILE" \
    > "$diagnostics/server.log" 2>&1 &
judge_pid=$!
trap 'kill "$judge_pid" 2>/dev/null || true; wait "$judge_pid" 2>/dev/null || true' EXIT
for ((attempt=0; attempt<600; attempt++)); do
    if [[ -s "$GU_RL_JUDGE_STATE_FILE" ]]; then break; fi
    if ! kill -0 "$judge_pid" 2>/dev/null; then
        echo "Judge startup failed; inspect $diagnostics/server.log" >&2
        exit 1
    fi
    sleep 1
done
[[ -s "$GU_RL_JUDGE_STATE_FILE" ]] || { echo 'Judge startup timed out' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$policy_gpus"
bash training/run_rl_v5.slurm "$@"
