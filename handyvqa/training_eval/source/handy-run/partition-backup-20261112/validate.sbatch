#!/bin/bash
#SBATCH --job-name=handy-a40-validate
#SBATCH --account=bgiv-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=01:00:00
#SBATCH --output=/work/nvme/bgiv/ziyir2/handy-run/partition-backup-20261112/logs/%x-%j.out
#SBATCH --error=/work/nvme/bgiv/ziyir2/handy-run/partition-backup-20261112/logs/%x-%j.err
set -euo pipefail
source /work/nvme/bgiv/ziyir2/handy-run/partition-backup-20261112/env.sh
export FORCE_CUDA=1 SAM2_BUILD_ALLOW_ERRORS=0
TOOLS="$HANDY_ROOT/ovad-evaluation/.venv-tools/bin/python"
for vendor in detectron2 sam2; do
    cd "$ROUTE/thirdparty/$vendor"
    "$TOOLS" setup.py build_ext --inplace --force > "$ROUTE/logs/build-$vendor.log" 2>&1
done
cd "$ROUTE/thirdparty/Entity/Entityv2/CropFormer/mask2former/modeling/pixel_decoder/ops"
"$TOOLS" setup.py build_ext --build-lib "$ROUTE/extensions" --force > "$ROUTE/logs/build-msda.log" 2>&1
cd "$ROUTE"
export PYTHONPATH="$ROUTE/extensions:$ROUTE/thirdparty/detectron2:$ROUTE/thirdparty/sam2:$ROUTE/thirdparty/sam3"
"$TOOLS" "$ROUTE/validate-kernels.py"
IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:?allocation required}"
[[ "${#GPUS[@]}" -eq 4 ]]
PYTHONPATH="$ROUTE/tools:$PYTHONPATH" CUDA_VISIBLE_DEVICES="${GPUS[2]},${GPUS[3]}" \
    QWEN_MODEL_PATH="$HANDY_ROOT/models/Qwen3-VL-32B-Instruct" \
    "$TOOLS" "$ROUTE/validate-model.py"
"$HANDY_ROOT/ovad-evaluation/.venv-policy/bin/python" "$ROUTE/worker.py" 32b-original --smoke
"$TOOLS" -c 'import json,os,time; from pathlib import Path; p=Path(os.environ["ROUTE"])/"validation/passed.json"; p.write_text(json.dumps(dict(job_id=os.environ["SLURM_JOB_ID"],time=time.time()))+"\n")'
