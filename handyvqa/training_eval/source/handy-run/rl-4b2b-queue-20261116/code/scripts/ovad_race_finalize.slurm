#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/ovad545-finalize-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/ovad545-finalize-%j.err
set -euo pipefail
cd "${OVAD_REPO:?}"
source scripts/env.sh
source scripts/activate_sft.sh
args=(--campaign "${OVAD_CAMPAIGN:?}" --repair-round "${OVAD_REPAIR_ROUND:-0}")
if [[ -n "${OVAD_FINAL_ROUTE:-}" ]]; then args+=(--route "$OVAD_FINAL_ROUTE"); fi
python -m scripts.ovad_race_finalize "${args[@]}"
