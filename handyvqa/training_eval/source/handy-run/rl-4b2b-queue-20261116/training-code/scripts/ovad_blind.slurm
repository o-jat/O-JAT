#!/usr/bin/env bash
#SBATCH --job-name=ovad-blind-32b
#SBATCH --partition=secondary
#SBATCH --account=ziyir2-ic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H100:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/ovad-blind-%A_%a.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/ovad-blind-%A_%a.err
set -euo pipefail
cd "${OVAD_REPO:-/u/ziyir2/GU_SFT}"
source scripts/env.sh
source scripts/activate_sft.sh
: "${OVAD_ROOT:?Specify the prepared run root}"
if [[ -n "${OVAD_CAMPAIGN:-}" ]]; then
    if python -m scripts.ovad_queue_race eligible --campaign "$OVAD_CAMPAIGN" --route "${OVAD_ROUTE:?}"; then
        :
    else
        eligible=$?
        [[ $eligible == 99 ]] && exit 0
        exit "$eligible"
    fi
fi
IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:?Two allocated GPUs required}"
[[ ${#gpus[@]} == 2 ]] || { echo 'Expected exactly two allocated GPUs' >&2; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ready="$TMPDIR/ovad-server-ready.json"
python -c 'from pathlib import Path; import sys; Path(sys.argv[1]).unlink(missing_ok=True)' "$ready"
model=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_path"])' "$OVAD_ROOT/plan.json")
CUDA_VISIBLE_DEVICES="${gpus[0]}" python -m gu_sft.ovad_server --model "$model" --ready "$ready" \
    > "$OVAD_ROOT/server-${SLURM_JOB_ID}.log" 2>&1 &
server_pid=$!
cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
trap cleanup EXIT
for ((i=0; i<240; i++)); do
    [[ -f "$ready" ]] && break
    kill -0 "$server_pid" 2>/dev/null || { echo 'VLM server failed; inspect server log' >&2; exit 1; }
    sleep 5
done
[[ -f "$ready" ]] || { echo 'VLM server startup timed out' >&2; exit 1; }
endpoint=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["endpoint"])' "$ready")
args=(--root "$OVAD_ROOT" --endpoint "$endpoint")
if [[ "${OVAD_PILOT:-0}" == 1 ]]; then
    args+=(--pilot)
else
    args+=(--shard "${SLURM_ARRAY_TASK_ID:?Expected a shard array}")
fi
CUDA_VISIBLE_DEVICES="${gpus[1]}" OVAD_TRACKING_GPU="${gpus[1]}" \
    python -m gu_sft.ovad_blind run "${args[@]}"
if [[ "${OVAD_PILOT:-0}" == 1 && "${OVAD_AUTO_SUBMIT:-0}" == 1 ]]; then
    python -m scripts.submit_ovad_blind --root "$OVAD_ROOT" --formal
fi
