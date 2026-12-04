#!/usr/bin/env bash
#SBATCH --job-name=gu-handyvqa-rl-chunk
#SBATCH --account=ziyir2-ic
#SBATCH --partition=IllinoisComputes-GPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:3
#SBATCH --mem=320G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --exclude=ccc0390
#SBATCH --cpus-per-task=20
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/rl-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/rl-%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Run within Slurm}"
: "${OUTPUT_DIR:?Set one shared output directory for the entire job chain}"
cd "${GU_SFT_REPO:-/u/ziyir2/GU_SFT}"
source scripts/env.sh
export GU_SFT_VENV="${GU_SFT_VENV:-$GU_SFT_STORAGE/venvs/rl}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
source scripts/activate_sft.sh
mode=$(python scripts/rl_chunk_state.py "$OUTPUT_DIR" --previous-job "${RL_PREVIOUS_JOB:-}")
echo "RL allocation $SLURM_JOB_ID: mode=$mode, output=$OUTPUT_DIR"
case "$mode" in
    done) echo 'RL phase already completed; exiting.'; exit 0 ;;
    fresh) resume_args=() ;;
    resume) resume_args=(--resume) ;;
    *) echo "Unexpected run mode: $mode" >&2; exit 1 ;;
esac
# The nested launcher's SBATCH directives are comments here. Resources come
# from this script and sbatch command-line overrides; scientific settings stay there.
bash scripts/run_rl_with_judge.sh "${resume_args[@]}"
# Reached only after training AND final export return successfully.
python scripts/rl_allocation_state.py "$OUTPUT_DIR"
