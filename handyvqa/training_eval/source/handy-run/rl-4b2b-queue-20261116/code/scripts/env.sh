#!/usr/bin/env bash
# Source before environment installation and training. No downloads occur here.
export GU_SFT_STORAGE="${GU_SFT_STORAGE:-/scratch/ziyir2/GU_SFT}"
export HF_HOME="$GU_SFT_STORAGE/cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_HOME="$GU_SFT_STORAGE/cache/torch"
# CPUAdam uses -march=native. Do not reuse a login-node binary on a GPU node
# with a different CPU instruction set. Ranks on the same node share the build.
export TORCH_EXTENSIONS_DIR="$GU_SFT_STORAGE/cache/torch_extensions/${SLURMD_NODENAME:-${HOSTNAME:-local}}"
export TRITON_CACHE_DIR="$GU_SFT_STORAGE/cache/triton/${SLURM_JOB_ID:-local}"
export XDG_CACHE_HOME="$GU_SFT_STORAGE/cache/xdg"
export PIP_CACHE_DIR="$GU_SFT_STORAGE/cache/pip"
export TMPDIR="$GU_SFT_STORAGE/tmp/${SLURM_JOB_ID:-local}"
export PYTHONNOUSERSITE=1
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" \
  "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$TMPDIR" \
  "$GU_SFT_STORAGE/models" "$GU_SFT_STORAGE/data" "$GU_SFT_STORAGE/runs" "$GU_SFT_STORAGE/logs"
