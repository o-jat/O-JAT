#!/usr/bin/env bash
#SBATCH --job-name=gu-rl-cpu-pipeline
#SBATCH --account=ziyir2-ic
#SBATCH --partition=ic-highmem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=700G
#SBATCH --time=2-00:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/rl-cpu-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/rl-cpu-%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Run in the requested CPU allocation}"
: "${GU_SFT_REPO:?Set the CPU run source snapshot}"
: "${OUTPUT_DIR:?Set a separate CPU run output directory}"
: "${MODEL_PATH:?Set the SFT policy checkpoint}"
: "${JUDGE_MODEL:?Set the frozen report judge checkpoint}"
: "${SFT_JSONL:?Set real HandVQA training data}"
cd "$GU_SFT_REPO"
source scripts/env.sh
export GU_SFT_VENV="$GU_SFT_STORAGE/venvs/rl"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
source scripts/activate_sft.sh
export CUDA_VISIBLE_DEVICES="" ACCELERATE_USE_CPU=true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONFAULTHANDLER=1
unset LOCAL_RANK RANK WORLD_SIZE LOCAL_WORLD_SIZE ACCELERATE_USE_DEEPSPEED
diagnostics="$GU_SFT_STORAGE/logs/rl-cpu-${SLURM_JOB_ID}"
mkdir -p "$diagnostics"
export GU_RL_JUDGE_STATE_FILE="$diagnostics/judge-ready.json"
# CPU report scoring can exceed the GPU client's ten-minute request budget.
export GU_RL_JUDGE_TIMEOUT_SECONDS=43200
python -u scripts/rl_judge_server.py --device cpu --precision fp32 \
    --model "$JUDGE_MODEL" --cache "$diagnostics/judge-cache.sqlite3" \
    --journal "$diagnostics/judge-scores.jsonl" --state-file "$GU_RL_JUDGE_STATE_FILE" \
    > "$diagnostics/judge.log" 2>&1 &
judge_pid=$!
trap 'kill "$judge_pid" 2>/dev/null || true; wait "$judge_pid" 2>/dev/null || true' EXIT
while [[ ! -s "$GU_RL_JUDGE_STATE_FILE" ]]; do
    if ! kill -0 "$judge_pid" 2>/dev/null; then
        echo "CPU judge exited during model loading; inspect $diagnostics/judge.log" >&2
        wait "$judge_pid"
        exit 1
    fi
    sleep 2
done
# Two sampled real training rows: one final answer and one tool turn.
# Two generations per prompt and two optimizer steps exercise real GRPO,
# checkpointing and final export without mocks or extra test inference.
python -u training/rl.py \
    --task handyvqa --use_cpu --precision fp32 \
    --input "$SFT_JSONL" --model_id "$MODEL_PATH" --output_dir "$OUTPUT_DIR" \
    --frame_cache_dir "$GU_SFT_STORAGE/cache/rl_frames" \
    --max_samples 2 --sample_strategy stratified --answer_frac 0.5 \
    --epochs 1 --batch_size 1 --grad_accum 2 --num_generations 2 \
    --steps_per_generation 2 --num_iterations 1 --max_steps 2 \
    --loss_type grpo --epsilon 0.2 --beta 0.01 \
    --tool_alpha1 0.4 --tool_alpha2 0.3 --reward_design paper_judge \
    --judge_model "$JUDGE_MODEL" --tool_sft_coef 0 --no-freeze_vision_encoder \
    --log_completion_rewards --max_completion_length 1024 \
    --learning_rate 1e-6 --warmup_ratio 0.03 \
    --lr_scheduler_type constant_with_warmup --optim adamw_torch \
    --save_steps 1 --logging_steps 1 "$@"
