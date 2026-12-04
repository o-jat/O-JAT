#!/usr/bin/env bash
# Qwen3-VL-8B-Instruct SFT only. Submit only after explicit user instruction.
#SBATCH --job-name=gu-handyvqa-8b
#SBATCH --partition=secondary
#SBATCH --account=ziyir2-ic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:H100:2
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/train-8b-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/train-8b-%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Run this script only in an explicitly authorized Slurm job}"
repo_dir="${GU_SFT_REPO:-/u/ziyir2/GU_SFT}"
cd "$repo_dir"
source "${GU_SFT_CONFIG:-configs/train.env}"
[[ "${NPROC_PER_NODE:-}" == 2 ]] || { echo 'This job template requires NPROC_PER_NODE=2' >&2; exit 2; }
# CPU Adam runs in both ranks; divide the CPU allocation between them.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$((SLURM_CPUS_PER_TASK / NPROC_PER_NODE))}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
source scripts/env.sh
source scripts/activate_sft.sh
python -m pip freeze > "$GU_SFT_STORAGE/logs/train-${SLURM_JOB_ID}-packages.txt"
# Training includes held-out loss evaluation; post-SFT inference is a separate task.
bash scripts/train.sh "$@"
