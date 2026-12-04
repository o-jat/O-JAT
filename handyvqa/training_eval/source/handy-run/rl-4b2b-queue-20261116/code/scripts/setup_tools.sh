#!/usr/bin/env bash
# Build a separate tool runtime on scratch. Does not modify the SFT environment.
set -euo pipefail
cd "${GU_SFT_REPO:-/u/ziyir2/GU_SFT}"
source scripts/env.sh
source scripts/activate_sft.sh
tool_env="$GU_SFT_STORAGE/venvs/tools"
tool_sources="$GU_SFT_STORAGE/tools/thirdparty"
export TMPDIR="$GU_SFT_STORAGE/tmp/tools-build"
export TORCH_EXTENSIONS_DIR="$GU_SFT_STORAGE/cache/torch_extensions/tools-build"
export CUDA_HOME="${GU_SFT_CUDA_HOME:-/sw/apps/cuda/12.6}"
export PATH="$tool_env/bin:$CUDA_HOME/bin:$PATH"
export MAX_JOBS=2 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST=9.0
export SAM2_BUILD_ALLOW_ERRORS=0
mkdir -p "$TMPDIR" "$TORCH_EXTENSIONS_DIR"
if [[ ! -f "$tool_env/.base-clone-complete" ]]; then
    /scratch/ziyir2/GU_SFT/venvs/sft/bin/python -m venv --without-pip "$tool_env"
    rsync -a --exclude='__pycache__' \
        "$GU_SFT_STORAGE/venvs/sft/lib/python3.11/site-packages/" \
        "$tool_env/lib/python3.11/site-packages/"
    touch "$tool_env/.base-clone-complete"
fi
"$tool_env/bin/python" scripts/setup_tool_sources.py
if [[ "${1:-all}" == deps || "${1:-all}" == all ]]; then
    # Legacy MMCV/SAM3 still import pkg_resources, removed in newer setuptools.
    "$tool_env/bin/python" -m pip install setuptools==75.3.0 wheel
    "$tool_env/bin/python" -m pip install --no-build-isolation -r scripts/requirements-tools.txt
fi
if [[ "${1:-all}" == extensions || "${1:-all}" == all ]]; then
    "$tool_env/bin/python" -m pip install --no-build-isolation --no-deps -e "$tool_sources/detectron2"
    "$tool_env/bin/python" -m pip install --no-build-isolation --no-deps -e "$tool_sources/sam2"
    "$tool_env/bin/python" -m pip install --no-build-isolation --no-deps -e "$tool_sources/sam3"
    # CropFormer and FC-CLIP import the same MSDA ABI; build one shared extension.
    "$tool_env/bin/python" -m pip install --no-build-isolation --no-deps \
        "$tool_sources/Entity/Entityv2/CropFormer/mask2former/modeling/pixel_decoder/ops"
    "$tool_env/bin/python" -m pip check
    "$tool_env/bin/python" -m pip freeze > "$GU_SFT_STORAGE/logs/tool-packages.txt"
fi
