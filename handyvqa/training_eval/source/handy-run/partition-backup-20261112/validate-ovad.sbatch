#!/bin/bash
#SBATCH --job-name=handy-a40-ovad-test
#SBATCH --account=bgiv-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=3
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=01:00:00
#SBATCH --output=/work/nvme/bgiv/ziyir2/handy-run/partition-backup-20261112/logs/%x-%j.out
#SBATCH --error=/work/nvme/bgiv/ziyir2/handy-run/partition-backup-20261112/logs/%x-%j.err
set -euo pipefail
source /work/nvme/bgiv/ziyir2/handy-run/partition-backup-20261112/env.sh
test -s "$ROUTE/validation/passed.json"
exec "$HANDY_ROOT/ovad-evaluation/.venv-policy/bin/python" "$ROUTE/worker.py" ovad --smoke
