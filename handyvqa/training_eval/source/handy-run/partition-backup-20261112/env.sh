#!/bin/bash
source /work/nvme/bgiv/ziyir2/handy-run/env.sh
export ROUTE="$HANDY_ROOT/partition-backup-20261112"
export TORCH_CUDA_ARCH_LIST=8.6
export TORCH_EXTENSIONS_DIR="$ROUTE/extensions/torch-cache"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=4
export PATH="$HANDY_ROOT/ovad-evaluation/.venv-tools/bin:$PATH"
unset RL_EVAL_CAMPAIGN RL_EVAL_ROUTE OVAD_CAMPAIGN OVAD_ROUTE OVAD_AUTO_SUBMIT
