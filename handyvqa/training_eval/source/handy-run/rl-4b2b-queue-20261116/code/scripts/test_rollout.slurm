#!/usr/bin/env bash
# Configure MODEL_PATH, TOOLS_CONFIG, OUTPUT_DIR before an explicitly authorized submission.
#SBATCH --job-name=handyvqa-test
#SBATCH --partition=secondary
#SBATCH --account=ziyir2-ic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H100:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=04:00:00
#SBATCH --signal=TERM@120
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/test-rollout-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/test-rollout-%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Requires an allocation}"
: "${MODEL_PATH:?Set the full policy checkpoint to evaluate}"
: "${TOOLS_CONFIG:?Set the local tool configuration JSON}"
: "${OUTPUT_DIR:?Set a dedicated evaluation output directory}"
cd "${GU_SFT_REPO:-/u/ziyir2/GU_SFT}"
source scripts/env.sh
source scripts/activate_sft.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
IFS=, read -r -a allocated_gpus <<< "${CUDA_VISIBLE_DEVICES:?Slurm must expose allocated GPUs}"
if [[ ${#allocated_gpus[@]} -ne 2 ]]; then
    echo 'Expected two allocated GPUs: policy on the first, tools on the second.' >&2
    exit 1
fi
test_dir="${TEST_DIR:-/scratch/ziyir2/GU_SFT/data/handyvqa-test-single-answer-v1}"
args=(--test-dir "$test_dir" --model "$MODEL_PATH" --tools-config "$TOOLS_CONFIG"
      --output-dir "$OUTPUT_DIR" --policy-device cuda:0 --tool-gpu "${allocated_gpus[1]}"
      --question-timeout-seconds "${QUESTION_TIMEOUT_SECONDS:-1800}" --max-wall-seconds "${MAX_WALL_SECONDS:-12600}")
if [[ "${RESUME:-0}" == 1 ]]; then args+=(--resume); fi
srun --ntasks=1 python -m gu_sft.rollout "${args[@]}"
python -c 'import json,sys; p=json.load(open(sys.argv[1])); sys.exit(0 if p["complete"] else "Incomplete: resume the run before scoring")' "$OUTPUT_DIR/progress.json"
python -m gu_sft.evaluate_test --test-dir "$test_dir" \
    --predictions "$OUTPUT_DIR/predictions.jsonl" --output "$OUTPUT_DIR/metrics-$SLURM_JOB_ID.json"
