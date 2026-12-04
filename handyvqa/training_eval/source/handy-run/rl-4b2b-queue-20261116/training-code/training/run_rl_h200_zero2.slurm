#!/usr/bin/env bash
#SBATCH --job-name=gu-rl-z2-h200
#SBATCH --account=ziyir2-ic
#SBATCH --partition=IllinoisComputes-GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:3
#SBATCH --mem=320G
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --exclude=ccc0390
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/rl-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/rl-%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Run within Slurm}"
cd "${GU_SFT_REPO:-/u/ziyir2/GU_SFT}"
export DEEPSPEED_CONFIG=configs/deepspeed/zero2-cpu-optimizer.json
export OUTPUT_DIR="${OUTPUT_DIR:-${GU_SFT_STORAGE:-/scratch/ziyir2/GU_SFT}/runs/qwen3vl-8b-handyvqa-rl-008}"
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
# Reuse the fresh/resume/completion guard and sole torchrun launcher. Resource
# directives inside the nested scripts do not change this H200 allocation.
exec bash training/run_rl_chunks.slurm
