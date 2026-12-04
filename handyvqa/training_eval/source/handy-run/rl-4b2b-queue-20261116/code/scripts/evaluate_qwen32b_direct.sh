#!/usr/bin/env bash
set -euo pipefail
cd "${GU_SFT_REPO:-/u/ziyir2/GU_SFT}"
export BASELINE_CONFIG="${BASELINE_CONFIG:-$PWD/configs/evaluate-qwen32b-direct.env}"
set -a
source "$BASELINE_CONFIG"
set +a
source scripts/env.sh
source scripts/activate_sft.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "${1:-plan}" in
    plan)
        printf 'Model: %s\nSamples: %s\nOutput: %s\n' "$BASELINE_MODEL" "$BASELINE_TEST_DIR" "$BASELINE_ROOT"
        echo 'Direct visual prompting, one generation per question, no tools, BF16, one A100 80GB or H200, four-hour limit.' ;;
    preflight)
        python -m gu_sft.direct_baseline --test-dir "$BASELINE_TEST_DIR" --model "$BASELINE_MODEL" \
            --vision-config "$BASELINE_VISION_CONFIG" --output-dir "$BASELINE_ROOT" \
            --max-new-tokens "$BASELINE_MAX_NEW_TOKENS" --preflight-only ;;
    submit|resume)
        sbatch --export=ALL scripts/evaluate_qwen32b_direct.slurm ;;
    *) echo 'Usage: evaluate_qwen32b_direct.sh {plan|preflight|submit|resume}' >&2; exit 2 ;;
esac
