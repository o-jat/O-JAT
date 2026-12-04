#!/usr/bin/env bash
#SBATCH --job-name=ovad-blind-score
#SBATCH --partition=scavenger
#SBATCH --account=ziyir2-ic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/ovad-blind-score-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/ovad-blind-score-%j.err
set -euo pipefail
cd /u/ziyir2/GU_SFT
source scripts/env.sh
source scripts/activate_sft.sh
: "${OVAD_ROOT:?Specify the prepared run root}"
python -m gu_sft.ovad_blind merge --root "$OVAD_ROOT"
# A different process opens the key only after the predictions have been frozen.
python -m gu_sft.ovad_score --root "$OVAD_ROOT" \
    --key /scratch/ziyir2/GU_SFT/data/handyvqa-validation-v1/test.jsonl
