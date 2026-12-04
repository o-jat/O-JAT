#!/bin/bash
set -euo pipefail
source /work/nvme/bgiv/ziyir2/handy-run/env.sh
export PATH="$HANDY_ROOT/ovad-evaluation/.venv-tools/bin:$PATH"
export CUDA_VISIBLE_DEVICES=''
TOOLS="$HANDY_ROOT/ovad-evaluation/.venv-tools/bin/python"
for vendor in detectron2 sam2 sam3; do
 FORCE_CUDA=1 SAM2_BUILD_ALLOW_ERRORS=0 "$TOOLS" -m pip install --no-build-isolation --no-deps -e "$HANDY_ROOT/ovad-evaluation/thirdparty/$vendor"
done
FORCE_CUDA=1 "$TOOLS" -m pip install --no-build-isolation --no-deps "$HANDY_ROOT/ovad-evaluation/thirdparty/Entity/Entityv2/CropFormer/mask2former/modeling/pixel_decoder/ops"
for env in rl-4b/.venv ovad-evaluation/.venv-policy ovad-evaluation/.venv-tools; do
 "$HANDY_ROOT/$env/bin/python" -m pip freeze > "$HANDY_ROOT/$env/freeze.txt"
done
printf 'Native extension installation complete\n'
