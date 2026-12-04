#!/usr/bin/env bash
# CPU-only: decode all media, tokenize all 3,000 rows, and run the test suite.
#SBATCH --job-name=gu-sft-preflight
#SBATCH --partition=secondary
#SBATCH --account=ziyir2-ic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/preflight-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/preflight-%j.err
set -euo pipefail
cd "${GU_SFT_REPO:-/u/ziyir2/GU_SFT}"
source "${GU_SFT_CONFIG:-configs/train.env}"
source scripts/env.sh
source scripts/activate_sft.sh
python -m pip check
python -m unittest discover -s tests -v
python -m gu_sft.check_media --dataset-root "$DATASET_ROOT" \
  --output "$GU_SFT_STORAGE/logs/media-${SLURM_JOB_ID}.json"
bash scripts/train.sh --dry-run --dry-run-report "$GU_SFT_STORAGE/logs/preflight-${SLURM_JOB_ID}.json"
