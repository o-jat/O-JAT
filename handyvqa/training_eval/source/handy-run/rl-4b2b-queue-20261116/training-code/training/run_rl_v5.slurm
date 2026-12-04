#!/usr/bin/env bash
#SBATCH --job-name=gu-handyvqa-rl
#SBATCH --account=ziyir2-ic
#SBATCH --partition=IllinoisComputes-GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:3
#SBATCH --mem=320G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --exclude=ccc0390
#SBATCH --cpus-per-task=20
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/rl-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/rl-%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Run only in an explicitly authorized Slurm allocation}"
cd "${GU_SFT_REPO:-/u/ziyir2/GU_SFT}"
source scripts/env.sh
export GU_SFT_VENV="${GU_SFT_VENV:-$GU_SFT_STORAGE/venvs/rl}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
source scripts/activate_sft.sh
# The RL environment imports SFT packages through .pth; their command-line
# executables (including Ninja) must also be available. Keep RL Python first.
export PATH="$PATH:$GU_SFT_STORAGE/venvs/sft/bin"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,COLL
export TORCH_NCCL_TRACE_BUFFER_SIZE=2000
export TORCH_NCCL_DUMP_ON_TIMEOUT=1
export TORCH_NCCL_DESYNC_DEBUG=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=3
export TORCH_NCCL_ENABLE_MONITORING=1
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=120
export TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC=10000
export PYTHONFAULTHANDLER=1
export PYTHONUNBUFFERED=1
export GU_RL_EXPECTED_WORLD_SIZE="${GU_RL_TRAIN_GPUS:?}"
diagnostics_dir="$GU_SFT_STORAGE/logs/rl-${SLURM_JOB_ID}-diagnostics"
mkdir -p "$diagnostics_dir"
export NCCL_DEBUG_FILE="$diagnostics_dir/nccl.%h.%p.log"
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE="$diagnostics_dir/nccl_trace_rank_"

MODEL_PATH="${MODEL_PATH:-$GU_SFT_STORAGE/runs/qwen3vl-8b-handyvqa-trainval-002/final}"
# Task-prompt-v2 amendment: preserve queued jobs whose submission environment
# exports the historical dataset. Only redirect that exact legacy path.
if [[ "${SFT_JSONL:-}" == "$GU_SFT_STORAGE/data/handyvqa-trainval-v1/train.jsonl" ]]; then
    export SFT_JSONL="$GU_SFT_STORAGE/data/handyvqa-trainval-task-v2/train.jsonl"
fi
SFT_JSONL="${SFT_JSONL:-$GU_SFT_STORAGE/data/handyvqa-trainval-task-v2/train.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$GU_SFT_STORAGE/runs/qwen3vl-8b-handyvqa-rl-008}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-configs/deepspeed/zero2-cpu-optimizer.json}"
if [[ "$DEEPSPEED_CONFIG" == configs/deepspeed/zero3-cpu-optimizer.json ]]; then
    DEEPSPEED_CONFIG=configs/deepspeed/zero2-cpu-optimizer.json
fi
[[ -d "$MODEL_PATH" && -f "$SFT_JSONL" ]] || { echo 'Model/data missing' >&2; exit 1; }
# Build on the allocated node, using the node-specific extension cache.
# Catch missing build tools before the expensive dataset/model initialization.
python -c 'from deepspeed.ops.op_builder import CPUAdamBuilder; CPUAdamBuilder().load()'
python -m pip freeze > "$GU_SFT_STORAGE/logs/rl-${SLURM_JOB_ID}-packages.txt"
nvidia-smi --query-gpu=timestamp,index,uuid,memory.total,memory.used,utilization.gpu --format=csv --loop=10 > "$GU_SFT_STORAGE/logs/rl-${SLURM_JOB_ID}-gpu.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT

# Answer-focused phase: all 750 answers plus 188 tool rows, one epoch.
# Start policy/reference directly from the SFT export with a fresh optimizer/schedule.
# The generation batch remains eight completions for either policy world size.
# Checkpoints survive interruption/preemption; invoke again with --resume.
# Disable automatic requeue: a fresh invocation cannot reopen a nonempty run.
# The supervisor only watches fatal errors and cleans up the process group;
# torchrun is the sole distributed launcher. Successful training has no watchdog deadline.
python scripts/rl_failfast.py --logs "$diagnostics_dir" -- \
    python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$GU_RL_TRAIN_GPUS" \
    --max-restarts=0 --monitor-interval=1 --log-dir "$diagnostics_dir/workers" --tee=3 \
    scripts/rl_allocation.py \
    --task handyvqa \
    --input "$SFT_JSONL" \
    --model_id "$MODEL_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --frame_cache_dir "$GU_SFT_STORAGE/cache/rl_frames" \
    --deepspeed "$DEEPSPEED_CONFIG" \
    --ddp_timeout 300 \
    --max_samples "${MAX_SAMPLES:-938}" \
    --sample_strategy stratified \
    --answer_frac "${ANSWER_FRAC:-0.8}" \
    --epochs "${EPOCHS:-1}" \
    --batch_size 1 \
    --grad_accum "${RL_GRAD_ACCUM:?}" \
    --num_generations 8 \
    --steps_per_generation "${RL_STEPS_PER_GENERATION:?}" \
    --num_iterations 1 \
    --loss_type grpo \
    --epsilon 0.2 \
    --beta 0.01 \
    --tool_alpha1 0.4 \
    --tool_alpha2 0.3 \
    --reward_design paper_judge \
    --judge_model "$JUDGE_MODEL" \
    --tool_sft_coef 0 \
    --no-freeze_vision_encoder \
    --log_completion_rewards \
    --max_completion_length 1024 \
    --learning_rate 1e-6 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type constant_with_warmup \
    --optim adamw_torch \
    --save_steps 5 \
    --logging_steps 1 \
    --max_steps "${MAX_STEPS:--1}" \
    "$@"
