#!/bin/bash
# Build runtime dependencies once; no validation or inference tests.
set -euo pipefail
# Preserve authorized campaign allocations when startup compilation fails.
if [[ "${HANDY_SUPERVISED_BOOTSTRAP:-0}" != "1" ]]; then
    case "${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-}}" in
        23886706|23886707|23886709|23886708|23886710)
            exec "/work/nvme/bgiv/ziyir2/handy-run/ovad-evaluation/.venv-policy/bin/python" "/work/nvme/bgiv/ziyir2/handy-run/rl-4b2b-queue-20261116/allocation_supervisor.py" --job "${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}" --bootstrap "/work/nvme/bgiv/ziyir2/handy-run/partition-single-a100-20261113/build-on-start.sh"
            ;;
    esac
fi
source /work/nvme/bgiv/ziyir2/handy-run/partition-single-a100-20261113/env.sh
exec 9> "$ROUTE/extensions/build.lock"
flock 9
if [[ ! -f "$ROUTE/extensions/a100-build-complete" ]]; then
    export FORCE_CUDA=1 SAM2_BUILD_ALLOW_ERRORS=0
    TOOLS="$HANDY_ROOT/ovad-evaluation/.venv-tools/bin/python"
    for vendor in detectron2 sam2; do
        cd "$ROUTE/thirdparty/$vendor"
        "$TOOLS" setup.py build_ext --inplace --force > "$ROUTE/logs/build-$vendor.log" 2>&1
    done
    cd "$ROUTE/thirdparty/Entity/Entityv2/CropFormer/mask2former/modeling/pixel_decoder/ops"
    "$TOOLS" setup.py build_ext --build-lib "$ROUTE/extensions" --force > "$ROUTE/logs/build-msda.log" 2>&1
    printf 'Compiled A100 runtime extensions by job %s\n' "${SLURM_JOB_ID:-unknown}" > "$ROUTE/extensions/a100-build-complete"
fi
flock -u 9
