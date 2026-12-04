#!/usr/bin/env bash
#SBATCH --job-name=gu-stage2-merge
#SBATCH --partition=secondary
#SBATCH --account=ziyir2-ic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/merge-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/merge-%j.err
set -euo pipefail
cd /u/ziyir2/GU_SFT
source scripts/env.sh
# The venv's interpreter needs this shared library; avoid interactive profiles.
export LD_LIBRARY_PATH="/sw/apps/python/3.11.11/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# The cluster Python module injects system packages via PYTHONPATH.
# Keep this venv isolated from those packages.
unset PYTHONPATH
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
source "$GU_SFT_STORAGE/venvs/merge/bin/activate"
python -m pip freeze > "$GU_SFT_STORAGE/logs/merge-${SLURM_JOB_ID}-packages.txt"
python scripts/merge_stage2_adapter.py \
  --base Qwen/Qwen3-VL-32B-Instruct \
  --adapter QiLong26/Qwen3-VL-32B-stage2-SFT-adapter \
  --device-map cpu --allow-download
