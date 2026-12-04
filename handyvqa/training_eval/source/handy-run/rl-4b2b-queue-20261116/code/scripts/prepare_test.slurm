#!/usr/bin/env bash
#SBATCH --job-name=handyvqa-test-audit
#SBATCH --account=ziyir2-ic
#SBATCH --partition=secondary,scavenger
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --chdir=/u/ziyir2/GU_SFT
#SBATCH --output=/scratch/ziyir2/GU_SFT/logs/test-prepare-%j.out
#SBATCH --error=/scratch/ziyir2/GU_SFT/logs/test-prepare-%j.err
set -euo pipefail
srun --cpu-bind=none python3 -u scripts/prepare_handyvqa_test.py \
  --host-a /scratch/ziyir2/handyvqa_host_A \
  --host-b /scratch/ziyir2/handyvqa_host_B \
  --official-root /scratch/ziyir2/GU_SFT/data/audits/handyvqa-test-hf/30d7f45cbcd14cfbd28862e50e865a5b8f878d98 \
  --training-data /scratch/ziyir2/GU_SFT/data/handyvqa-trainval-v1/train.jsonl \
  --output /scratch/ziyir2/GU_SFT/data/handyvqa-test-v1 \
  --ffmpeg-dir /scratch/ziyir2/handyvqa_tools/ffmpeg-7.0.2-amd64-static \
  --workers 8
