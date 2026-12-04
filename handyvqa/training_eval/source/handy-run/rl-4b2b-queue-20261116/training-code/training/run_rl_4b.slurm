#!/usr/bin/env bash
# Production RL only; submit with afterok on the corresponding 4B SFT job.
#SBATCH --job-name=gu-4b-rl
#SBATCH --account=ziyir2-ic
#SBATCH --partition=IllinoisComputes-GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:3
#SBATCH --mem=320G
#SBATCH --cpus-per-task=20
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --exclude=ccc0390
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/rl-4b-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/rl-4b-%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Run within Slurm}"
cd "${GU_SFT_REPO:-/u/ziyir2/GU_SFT}"
set -a
source configs/train-rl-4b-task-v2.env
set +a
exec bash training/run_rl_chunks.slurm
