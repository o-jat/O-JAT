#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/env.sh
export LD_LIBRARY_PATH="/sw/apps/python/3.11.11/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset PYTHONPATH
base_env="$GU_SFT_STORAGE/venvs/sft"
rl_env="$GU_SFT_STORAGE/venvs/rl"
[[ -x "$base_env/bin/python" ]] || { echo 'Prepare the SFT environment first.' >&2; exit 1; }
if [[ ! -x "$rl_env/bin/python" ]]; then
  /sw/apps/python/3.11.11/bin/python3.11 -m venv "$rl_env"
fi
# Reuse the existing CUDA/SFT packages through a .pth file. Additional RL
# packages live in the RL venv; this never upgrades packages in the SFT venv.
"$rl_env/bin/python" - "$base_env" <<'PY'
import pathlib, sys, sysconfig
base = pathlib.Path(sys.argv[1]) / "lib/python3.11/site-packages"
(pathlib.Path(sysconfig.get_paths()["purelib"]) / "sft_base.pth").write_text(str(base) + "\n")
PY
"$rl_env/bin/python" -m pip install -r requirements-rl.txt
"$rl_env/bin/python" -m pip check
"$rl_env/bin/python" -m pip freeze > "$GU_SFT_STORAGE/logs/rl-packages.txt"
