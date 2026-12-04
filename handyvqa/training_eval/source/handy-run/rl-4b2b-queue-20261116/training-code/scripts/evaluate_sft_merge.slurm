#!/usr/bin/env bash
# Run only after every formal shard succeeds; merge refuses missing questions.
#SBATCH --job-name=handyvqa-sft-merge
#SBATCH --partition=secondary
#SBATCH --account=ziyir2-ic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/sft-merge-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/sft-merge-%j.err
set -euo pipefail
cd "${GU_SFT_REPO:?Requires the frozen source directory}"
bash scripts/evaluate_sft.sh merge
