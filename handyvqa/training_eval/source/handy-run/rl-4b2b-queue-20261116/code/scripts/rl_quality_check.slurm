#!/usr/bin/env bash
#SBATCH --job-name=gu-rl-quality
#SBATCH --account=ziyir2-ic
#SBATCH --partition=secondary
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H100:2
#SBATCH --mem=256G
#SBATCH --cpus-per-task=16
#SBATCH --time=03:30:00
#SBATCH --array=0-1%1
#SBATCH --no-requeue
#SBATCH --exclude=ccc0390
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/rl-quality-%A_%a.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/rl-quality-%A_%a.err
set -euo pipefail
: "${SLURM_JOB_ID:?Run within Slurm}"
: "${GU_RL_QUALITY_ROOT:?Set the isolated experiment directory}"
cd "$GU_RL_QUALITY_ROOT/source"
source scripts/env.sh
export GU_SFT_VENV="$GU_SFT_STORAGE/venvs/rl"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
source scripts/activate_sft.sh
export PATH="$PATH:$GU_SFT_STORAGE/venvs/sft/bin"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export GU_RL_EXPECTED_WORLD_SIZE=2 PYTHONFAULTHANDLER=1
export NCCL_DEBUG=WARN
export GU_RL_QUALITY_ARM=control
learning_rate=1e-5
if [[ "$SLURM_ARRAY_TASK_ID" == 1 ]]; then
    export GU_RL_QUALITY_ARM=candidate
    learning_rate=1e-6
fi
export GU_RL_QUALITY_DIR="$GU_RL_QUALITY_ROOT/$GU_RL_QUALITY_ARM"
export GU_RL_QUALITY_EVAL_DATA="$GU_RL_QUALITY_ROOT/fixed-records.jsonl"
export GU_RL_LEGACY_REWARD="$GU_RL_QUALITY_ROOT/legacy-rl-data.py"
mkdir -p "$GU_RL_QUALITY_DIR"
python -m pip freeze > "$GU_RL_QUALITY_DIR/packages.txt"
nvidia-smi > "$GU_RL_QUALITY_DIR/gpus.txt"
python -c 'from deepspeed.ops.op_builder import CPUAdamBuilder; CPUAdamBuilder().load()'
# Same sampler, eight prompt groups/update, four-update warmup, and 32 updates
# in both arms. Keep the full 938-row corpus to preserve the historical prefix.
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
    --max-restarts=0 --monitor-interval=1 \
    scripts/rl_quality_probe.py \
    --task handyvqa \
    --input "$GU_SFT_STORAGE/data/handyvqa-trainval-v1/train.jsonl" \
    --model_id "$GU_SFT_STORAGE/runs/qwen3vl-8b-handyvqa-rl-002/checkpoint-70" \
    --output_dir "$GU_RL_QUALITY_DIR/run" \
    --frame_cache_dir "$GU_SFT_STORAGE/cache/rl_frames" \
    --deepspeed configs/deepspeed/zero3-cpu-optimizer.json \
    --ddp_timeout 300 --max_samples 938 --sample_strategy stratified --answer_frac 0.8 \
    --epochs 1 --batch_size 1 --grad_accum 32 --num_generations 8 \
    --steps_per_generation 4 --num_iterations 1 --loss_type grpo \
    --epsilon 0.2 --beta 0.01 --tool_alpha1 0.4 --tool_alpha2 0.3 \
    --max_completion_length 1024 --learning_rate "$learning_rate" \
    --warmup_ratio 0.125 --lr_scheduler_type constant_with_warmup --optim adamw_torch \
    --save_steps 10 --logging_steps 1 --max_steps 32
