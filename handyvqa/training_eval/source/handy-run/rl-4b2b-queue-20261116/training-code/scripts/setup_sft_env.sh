#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/env.sh
export LD_LIBRARY_PATH="/sw/apps/python/3.11.11/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset PYTHONPATH
if [[ ! -x "$GU_SFT_STORAGE/venvs/sft/bin/python" ]]; then
  /sw/apps/python/3.11.11/bin/python3.11 -m venv "$GU_SFT_STORAGE/venvs/sft"
fi
source scripts/activate_sft.sh
python -m pip install --upgrade pip setuptools wheel packaging ninja
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
DS_BUILD_OPS=0 python -m pip install --no-build-isolation -r requirements.txt
python -m pip check
python -m pip freeze > "$GU_SFT_STORAGE/logs/sft-packages.txt"
