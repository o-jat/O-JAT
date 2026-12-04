#!/usr/bin/env bash
#SBATCH --job-name=handyvqa-retained-merge
#SBATCH --partition=secondary
#SBATCH --account=ziyir2-ic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/retained-merge-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/retained-merge-%j.err
set -euo pipefail
cd "${GU_SFT_REPO:?Requires frozen source}"
set -a
source "${EVAL_CONFIG:?Requires evaluation config}"
set +a
source scripts/env.sh
source scripts/activate_sft.sh
python -m scripts.retry_eval merge --root "$EVAL_ROOT" --manifest "$RETAINED_EVAL_MANIFEST"
