#!/usr/bin/env bash
#SBATCH --job-name=gu-rl-runtime-check
#SBATCH --account=ziyir2-ic
#SBATCH --partition=secondary
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H100:2
#SBATCH --mem=256G
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=16
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/rl-runtime-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/rl-runtime-%j.err
set -euo pipefail
cd /u/ziyir2/GU_SFT
source scripts/env.sh
export GU_SFT_VENV="$GU_SFT_STORAGE/venvs/rl"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
source scripts/activate_sft.sh
export PATH="$PATH:$GU_SFT_STORAGE/venvs/sft/bin"
python -c 'from deepspeed.ops.op_builder import CPUAdamBuilder; CPUAdamBuilder().load()'
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export GU_RL_AUDIT_DIR="$GU_SFT_STORAGE/runs/handyvqa-rl-runtime-check-001/job-$SLURM_JOB_ID"
mkdir -p "$GU_RL_AUDIT_DIR"
python -m pip freeze > "$GU_RL_AUDIT_DIR/packages.txt"
nvidia-smi > "$GU_RL_AUDIT_DIR/gpus.txt"
nvidia-smi --query-gpu=timestamp,index,uuid,memory.total,memory.used,utilization.gpu --format=csv --loop=2 > "$GU_RL_AUDIT_DIR/nvidia-smi.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
args=(--task handyvqa
 --input "$GU_SFT_STORAGE/runs/handyvqa-rl-runtime-check-001/smoke.jsonl"
 --model_id "$GU_SFT_STORAGE/runs/qwen3vl-8b-handyvqa-trainval-002/final"
 --output_dir "$GU_RL_AUDIT_DIR/run"
 --frame_cache_dir "$GU_SFT_STORAGE/cache/rl_frames"
 --deepspeed configs/deepspeed/zero3-cpu-optimizer.json
 --max_samples 0 --answer_frac .25 --sample_strategy stratified
 --epochs 2 --batch_size 1 --grad_accum 32 --num_generations 8
 --steps_per_generation 4 --num_iterations 1 --loss_type grpo
 --epsilon .2 --beta .01 --tool_alpha1 .4 --tool_alpha2 .3 --tool_wrong_stage_reward .2
 --answer_partial_reward .2
 --max_completion_length 1024 --learning_rate 1e-6 --warmup_ratio .03
 --lr_scheduler_type constant_with_warmup --optim adamw_torch
 --save_steps 1 --logging_steps 1 --max_steps 2)
export GU_RL_PHASE=initial GU_RL_STOP_AFTER_STEP=1
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 scripts/rl_runtime_probe.py "${args[@]}"
export GU_RL_PHASE=resumed GU_RL_STOP_AFTER_STEP=0
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 scripts/rl_runtime_probe.py "${args[@]}" --resume
