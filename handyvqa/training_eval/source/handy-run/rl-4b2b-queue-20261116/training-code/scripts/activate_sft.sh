#!/usr/bin/env bash
# Source from the repository after scripts/env.sh, on login or compute nodes.
export LD_LIBRARY_PATH="/sw/apps/python/3.11.11/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export MAX_JOBS="${MAX_JOBS:-2}"
export PYTHONUNBUFFERED=1
export CUDA_HOME="${GU_SFT_CUDA_HOME:-/sw/apps/cuda/12.6}"
export PATH="$CUDA_HOME/bin:$PATH"
source "${GU_SFT_VENV:-$GU_SFT_STORAGE/venvs/sft}/bin/activate"
