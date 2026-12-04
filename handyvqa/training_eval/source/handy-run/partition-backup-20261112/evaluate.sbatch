#!/bin/bash
#SBATCH --job-name=handy-a40-backup
#SBATCH --account=bgiv-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/work/nvme/bgiv/ziyir2/handy-run/partition-backup-20261112/logs/%x-%A_%a.out
#SBATCH --error=/work/nvme/bgiv/ziyir2/handy-run/partition-backup-20261112/logs/%x-%A_%a.err
set -euo pipefail
source /work/nvme/bgiv/ziyir2/handy-run/partition-backup-20261112/env.sh
bash "$ROUTE/build-on-start.sh"
exec "$HANDY_ROOT/ovad-evaluation/.venv-policy/bin/python" "$ROUTE/worker.py" "${1:?campaign required}"
