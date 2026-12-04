export HANDY_ROOT=/work/nvme/bgiv/ziyir2/handy-run
export HF_HOME="$HANDY_ROOT/cache/huggingface"
export PIP_CACHE_DIR="$HANDY_ROOT/cache/pip"
export TORCH_EXTENSIONS_DIR="$HANDY_ROOT/cache/torch_extensions"
export CUDA_HOME=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/cuda/12.9
export PATH="$CUDA_HOME/bin:/sw/rh9.4/spack/v1.0.0/sw/linux-x86_64_v2/ffmpeg-7.1-3avnbo4/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=2
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export NVHPC_CUDA_HOME="$CUDA_HOME" CUDATOOLKIT_HOME="$CUDA_HOME"
export CC=/opt/rh/gcc-toolset-14/root/usr/bin/gcc
export CXX=/opt/rh/gcc-toolset-14/root/usr/bin/g++
export CPATH="$CUDA_HOME/include:/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/math_libs/12.9/include"
unset C_INCLUDE_PATH CPLUS_INCLUDE_PATH
export LIBRARY_PATH="$CUDA_HOME/lib64:/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/math_libs/12.9/lib64"
HANDY_LIBRARY_PATH_CLEAN=''
IFS=: read -ra HANDY_LIBRARY_PATH_PARTS <<< "${LD_LIBRARY_PATH:-}"
for HANDY_LIBRARY_PATH_PART in "${HANDY_LIBRARY_PATH_PARTS[@]}"; do
 case "$HANDY_LIBRARY_PATH_PART" in */hpc_sdk/*|'') ;; *) HANDY_LIBRARY_PATH_CLEAN="${HANDY_LIBRARY_PATH_CLEAN:+$HANDY_LIBRARY_PATH_CLEAN:}$HANDY_LIBRARY_PATH_PART";; esac
done
export LD_LIBRARY_PATH="$HANDY_LIBRARY_PATH_CLEAN"
unset HANDY_LIBRARY_PATH_CLEAN HANDY_LIBRARY_PATH_PARTS HANDY_LIBRARY_PATH_PART
