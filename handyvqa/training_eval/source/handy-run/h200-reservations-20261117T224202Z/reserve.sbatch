#!/bin/bash
#SBATCH --account=bgiv-delta-gpu
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=2-00:00:00
#SBATCH --no-requeue
set -euo pipefail
exec /usr/bin/python3 /work/nvme/bgiv/ziyir2/handy-run/h200-reservations-20261117T224202Z/run_workload.py "${1:?reservation slot required}"
