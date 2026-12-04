#!/bin/bash
set -euo pipefail
source /work/nvme/bgiv/ziyir2/handy-run/env.sh
export PYTHONPATH="$HANDY_ROOT/policy-evaluation-original/code"
PY="$HANDY_ROOT/ovad-evaluation/.venv-policy/bin/python"
EVAL="$HANDY_ROOT/runs/eval-4b-original"
"$PY" -m gu_sft.merge_rollouts --root "$EVAL" --test-dir "$HANDY_ROOT/data/policy-validation"
"$PY" -m gu_sft.evaluate_test --test-dir "$HANDY_ROOT/data/policy-validation" --predictions "$EVAL/predictions.jsonl" --output "$EVAL/metrics.json"
