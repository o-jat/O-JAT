#!/usr/bin/env bash
# The first evaluation task captures live source; every task then invokes the
# existing SFT pipeline from that shared snapshot. Resources are CLI flags.
set -euo pipefail
: "${RL_EVAL_CONTROL:?Missing evaluation control directory}"
: "${RL_EVAL_STAGE:?Missing evaluation stage}"
export GU_SFT_STORAGE=/scratch/ziyir2/GU_SFT
export GU_SFT_VENV="$GU_SFT_STORAGE/venvs/sft"
export LD_LIBRARY_PATH="/sw/apps/python/3.11.11/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
if [[ "$RL_EVAL_STAGE" == formal && ! -f "$RL_EVAL_CONTROL/ready.json" ]]; then
    cd "${RL_EVAL_LIVE_REPO:?Missing live repository}"
    source scripts/env.sh
    source scripts/activate_sft.sh
    if ! "$GU_SFT_VENV/bin/python" -m scripts.queue_rl_eval start "$RL_EVAL_CONTROL/plan.json"; then
        # Stop pending shards too if RL did not complete or capture failed.
        scancel --quiet "${SLURM_ARRAY_JOB_ID:?Missing evaluation array ID}"
        exit 1
    fi
fi
[[ -f "$RL_EVAL_CONTROL/ready.json" ]] || { echo 'Evaluation snapshot is not ready' >&2; exit 1; }
export GU_SFT_REPO="$RL_EVAL_CONTROL/source"
export EVAL_CONFIG="$GU_SFT_REPO/evaluation.env"
if [[ -n "${RL_EVAL_ROUTE:-}" ]]; then
    export EVAL_CONFIG="$RL_EVAL_CONTROL/routes/$RL_EVAL_ROUTE/evaluation.env"
fi
export AUTO_SUBMIT_FORMAL=0
cd "$GU_SFT_REPO"
case "$RL_EVAL_STAGE" in
    formal)
        export EVAL_MODE=formal
        if [[ -n "${RL_EVAL_CAMPAIGN:-}" ]]; then
            status=0
            "$GU_SFT_VENV/bin/python" -m scripts.rl_eval_queue_race eligible \
                --campaign "$RL_EVAL_CAMPAIGN" --route "$RL_EVAL_ROUTE" || status=$?
            if [[ "$status" == 99 ]]; then exit 0; fi
            if [[ "$status" != 0 ]]; then exit "$status"; fi
        fi
        status=0
        bash scripts/evaluate_sft_formal.slurm || status=$?
        if [[ -n "${RL_EVAL_CAMPAIGN:-}" ]]; then
            "$GU_SFT_VENV/bin/python" -m scripts.rl_eval_queue_race confirm \
                --campaign "$RL_EVAL_CAMPAIGN" --route "$RL_EVAL_ROUTE" || true
        fi
        exit "$status"
        ;;
    merge)
        if [[ -n "${RL_EVAL_CAMPAIGN:-}" ]]; then
            export EVAL_CONFIG=$(
                "$GU_SFT_VENV/bin/python" -m scripts.rl_eval_queue_race select --campaign "$RL_EVAL_CAMPAIGN"
            )
            [[ -f "$EVAL_CONFIG" ]] || { echo 'No complete evaluation route to score' >&2; exit 1; }
        fi
        exec bash scripts/evaluate_sft.sh merge
        ;;
    *) echo "Unknown evaluation stage: $RL_EVAL_STAGE" >&2; exit 1 ;;
esac
