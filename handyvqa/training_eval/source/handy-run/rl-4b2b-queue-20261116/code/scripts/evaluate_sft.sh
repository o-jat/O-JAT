#!/usr/bin/env bash
# No default submission. Run `bash scripts/evaluate_sft.sh plan` to review.
set -euo pipefail
cd "${GU_SFT_REPO:-/u/ziyir2/GU_SFT}"
export EVAL_CONFIG="${EVAL_CONFIG:-$PWD/configs/evaluate-sft.env}"
set -a
source "$EVAL_CONFIG"
set +a
source scripts/env.sh
source scripts/activate_sft.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "${1:-plan}" in
    plan)
        printf 'Policy: %s\nTools: %s\nData: %s\nOutputs: %s\nShards: %s; concurrent pairs: %s\n' \
            "$MODEL_PATH" "$TOOLS_CONFIG" "$TEST_DIR" "$EVAL_ROOT" "$NUM_SHARDS" "$CONCURRENCY"
        echo 'Formal task: 2 H100 GPUs, 8 CPUs, 192 GiB host RAM, 3h30m, secondary.'
        echo 'Smoke: 1 H200, 90 minutes, IllinoisComputes-GPU; policy and tool models share that GPU.'
        printf 'Validation mode: %s\n' "${VALIDATION_MODE:-gpu}"
        printf 'Response failure policy: %s (continue records sample failures without blocking evaluation).\n' "${RESPONSE_ERROR_POLICY:-stop}"
        echo 'Current order: smoke-and-submit, resume (if needed), merge. GPU execution faults remain blocking.'
        ;;
    mock-check)
        python -m scripts.mock_sft_evaluation --test-dir "$TEST_DIR" --model "$MODEL_PATH" --tools-config "$TOOLS_CONFIG" \
            --output-dir "$(dirname "$MOCK_REPORT")" --num-shards "$NUM_SHARDS" --max-turns "$MAX_TURNS" \
            --max-new-tokens "$MAX_NEW_TOKENS" --question-timeout-seconds "$QUESTION_TIMEOUT_SECONDS"
        ;;
    check)
        python -m gu_sft.rollout --test-dir "$TEST_DIR" --model "$MODEL_PATH" --tools-config "$TOOLS_CONFIG" \
            --output-dir "$EVAL_ROOT" --tool-gpu 1 --check-only
        ;;
    pilot)
        export EVAL_MODE=pilot
        sbatch --export=ALL scripts/evaluate_sft_formal.slurm
        ;;
    smoke|gpu-smoke|smoke-and-submit)
        export EVAL_MODE=gpu-smoke AUTO_SUBMIT_FORMAL=0
        if [[ "$1" == smoke-and-submit ]]; then export AUTO_SUBMIT_FORMAL=1; fi
        sbatch --export=ALL scripts/evaluate_sft.slurm
        ;;
    queue-formal)
        python -m scripts.submit_after_smoke --dependency-smoke "${2:?Provide the smoke job ID}"
        ;;
    submit)
        python -m scripts.check_eval_ready
        export EVAL_MODE=formal
        sbatch --export=ALL --array="0-$((NUM_SHARDS-1))%$CONCURRENCY" scripts/evaluate_sft_formal.slurm
        ;;
    resume)
        python -m scripts.check_eval_ready
        shard_list=$(python - <<'PY'
import json, os
from pathlib import Path
root=Path(os.environ['EVAL_ROOT'])
pending=[]
for i in range(int(os.environ['NUM_SHARDS'])):
    p=root/f'shard-{i}'/'progress.json'
    if not p.exists() or not json.loads(p.read_text())['complete']:
        pending.append(str(i))
print(','.join(pending))
PY
)
        if [[ -z "$shard_list" ]]; then echo 'All shards complete.'; exit 0; fi
        export EVAL_MODE=formal
        sbatch --export=ALL --array="$shard_list%$CONCURRENCY" scripts/evaluate_sft_formal.slurm
        ;;
    merge)
        python -m gu_sft.merge_rollouts --root "$EVAL_ROOT" --test-dir "$TEST_DIR"
        python -m gu_sft.evaluate_test --test-dir "$TEST_DIR" --predictions "$EVAL_ROOT/predictions.jsonl" \
            --output "$EVAL_ROOT/metrics.json"
        if [[ -n "${DOMAIN_SPLIT_DIR:-}" ]]; then
            python -m scripts.eval_domains export --source "$TEST_DIR" --domain-data "$DOMAIN_SPLIT_DIR" \
                --root "$EVAL_ROOT" --context tool_rollout
        fi
        ;;
    *) echo 'Usage: evaluate_sft.sh {plan|check|mock-check|smoke|pilot|gpu-smoke|smoke-and-submit|queue-formal SMOKE_JOB_ID|submit|resume|merge}' >&2; exit 2 ;;
esac
