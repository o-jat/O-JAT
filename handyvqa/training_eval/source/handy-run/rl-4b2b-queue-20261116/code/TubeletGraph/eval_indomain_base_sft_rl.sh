#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Run IPAD test-split evaluation for 3 models:
#   1) before_sft:     base / pre-trained model
#   2) after_sft:      SFT model
#   3) after_sft_rl:   SFT-RL model
#
# This wrapper calls eval_indomain_ipad.py once per model.
# eval_indomain_ipad.py itself will run:
#   inference.py -> collect reports -> eval_general.py -> metrics_ipad_<split>.txt
# Then this wrapper records all metrics into one summary file.
# ============================================================

# ---------- User-editable paths ----------
PROJECT_DIR="${PROJECT_DIR:-/home/ziyir2/VAD-RL/TubeletGraph}"
VQA_DATA="${VQA_DATA:-/home/ziyir2/VAD-RL/datasets/vqa_data/IPAD_VQA.jsonl}"
CONFIG="${CONFIG:-${PROJECT_DIR}/configs/default.yaml}"

# Location of your Python eval script.
EVAL_SCRIPT="${EVAL_SCRIPT:-${PROJECT_DIR}/eval_indomain_ipad.py}"

# Split to evaluate.
SPLIT="${SPLIT:-test}"

# Base directory for isolated intermediate outputs.
# Each model will get its own output root under this folder.
OUTPUT_BASE="${OUTPUT_BASE:-/home/ziyir2/VAD-RL/ipad_three_model_eval}"

# Where final eval_results/<run_name> will be saved.
# By default, eval_indomain_ipad.py saves to ${PROJECT_DIR}/eval_results/<run_name>.
RESULTS_BASE="${RESULTS_BASE:-${PROJECT_DIR}/eval_results}"

# Optional Hugging Face token.
HF_TOKEN="${HF_TOKEN:-}"

# Inference knobs.
SAMPLE_INTERVAL="${SAMPLE_INTERVAL:-25}"
MAX_TURNS="${MAX_TURNS:-7}"
MAX_IMAGE_SIZE="${MAX_IMAGE_SIZE:-512}"
NUM_WORKERS="${NUM_WORKERS:-1}"
VLM_TOOL_MODEL="${VLM_TOOL_MODEL:-qwen}"

# If you only want a small debug run, set e.g.:
#   SUBSET=5 bash run_three_ipad_models_eval.sh
SUBSET="${SUBSET:-}"

# Set FORCE=1 to avoid accidentally reusing previous reports.
FORCE="${FORCE:-1}"

# ---------- Models ----------
# If your actual SFT model ID is different, change SFT_MODEL below.
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
SFT_MODEL="${SFT_MODEL:-LongQ/Qwen3-VL-8B-VQA-SFT}"
SFT_RL_MODEL="${SFT_RL_MODEL:-LongQ/Qwen3-VL-8B-VQA-SFT-RL}"

# Optional: pin ONE tool/grounding model for all three runs so the only variable
# across runs is the main reasoning model. If empty, each run uses its own
# --model-id as the tool model (original behavior).
TOOL_MODEL="${TOOL_MODEL:-}"

RUN_LABELS=(
  "before_sft"
  "after_sft"
  "after_sft_rl"
)

MODEL_IDS=(
  "${BASE_MODEL}"
  "${SFT_MODEL}"
  "${SFT_RL_MODEL}"
)

# ---------- Validation ----------
if [[ ! -d "${PROJECT_DIR}" ]]; then
  echo "[error] PROJECT_DIR does not exist: ${PROJECT_DIR}" >&2
  exit 1
fi

if [[ ! -f "${VQA_DATA}" ]]; then
  echo "[error] VQA_DATA does not exist: ${VQA_DATA}" >&2
  exit 1
fi

if [[ ! -f "${CONFIG}" ]]; then
  echo "[error] CONFIG does not exist: ${CONFIG}" >&2
  exit 1
fi

if [[ ! -f "${EVAL_SCRIPT}" ]]; then
  echo "[error] EVAL_SCRIPT does not exist: ${EVAL_SCRIPT}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_BASE}"
mkdir -p "${RESULTS_BASE}"

SUMMARY_FILE="${RESULTS_BASE}/ipad_${SPLIT}_three_model_metrics_summary.txt"
: > "${SUMMARY_FILE}"

{
  echo "IPAD ${SPLIT} split three-model evaluation"
  echo "Date: $(date)"
  echo "PROJECT_DIR: ${PROJECT_DIR}"
  echo "VQA_DATA: ${VQA_DATA}"
  echo "CONFIG: ${CONFIG}"
  echo "OUTPUT_BASE: ${OUTPUT_BASE}"
  echo
} >> "${SUMMARY_FILE}"

# Track whether any model failed, but keep going so the summary is complete.
OVERALL_STATUS=0

# ---------- Run loop ----------
for i in "${!RUN_LABELS[@]}"; do
  LABEL="${RUN_LABELS[$i]}"
  MODEL_ID="${MODEL_IDS[$i]}"

  if [[ -n "${TOOL_MODEL}" ]]; then
    TOOL_MODEL_ID="${TOOL_MODEL}"
  else
    TOOL_MODEL_ID="${MODEL_ID}"
  fi

  RUN_NAME="ipad_${SPLIT}_${LABEL}"
  OUTPUT_ROOT="${OUTPUT_BASE}/${RUN_NAME}"
  RESULTS_DIR="${RESULTS_BASE}/${RUN_NAME}"
  LOG_FILE="${RESULTS_DIR}/run.log"
  METRICS_FILE="${RESULTS_DIR}/metrics_ipad_${SPLIT}.txt"
  MISSING_FILE="${RESULTS_DIR}/reports_for_eval/missing_reports.txt"

  mkdir -p "${RESULTS_DIR}"

  echo "============================================================"
  echo "[run] ${LABEL}"
  echo "[model] ${MODEL_ID}"
  echo "[run_name] ${RUN_NAME}"
  echo "[output_root] ${OUTPUT_ROOT}"
  echo "[results_dir] ${RESULTS_DIR}"
  echo "============================================================"

  CMD=(
    python "${EVAL_SCRIPT}"
    --project-dir "${PROJECT_DIR}"
    --vqa-data "${VQA_DATA}"
    --config "${CONFIG}"
    --model-id "${MODEL_ID}"
    --tool-model-id "${TOOL_MODEL_ID}"
    --run-name "${RUN_NAME}"
    --results-dir "${RESULTS_DIR}"
    --output-root "${OUTPUT_ROOT}"
    --split "${SPLIT}"
    --sample-interval "${SAMPLE_INTERVAL}"
    --max-turns "${MAX_TURNS}"
    --max-image-size "${MAX_IMAGE_SIZE}"
    --num-workers "${NUM_WORKERS}"
    --vlm-tool-model "${VLM_TOOL_MODEL}"
    --force "${FORCE}"
    --patch-source 1
    --patch-qwen-manager 1
  )

  if [[ -n "${HF_TOKEN}" ]]; then
    CMD+=(--hf-token "${HF_TOKEN}")
  fi

  if [[ -n "${SUBSET}" ]]; then
    CMD+=(--subset "${SUBSET}")
  fi

  printf '%q ' "${CMD[@]}" > "${RESULTS_DIR}/wrapper_command.txt"
  echo >> "${RESULTS_DIR}/wrapper_command.txt"

  # This Python script runs inference and then calls eval_general.py internally.
  # Temporarily disable -e so one failing model does not abort the whole run;
  # capture the Python script's exit code (not tee's) via PIPESTATUS.
  set +e
  "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
  RUN_STATUS=${PIPESTATUS[0]}
  set -e

  if [[ "${RUN_STATUS}" -ne 0 ]]; then
    echo "[warn] ${LABEL} exited with status ${RUN_STATUS}; recording partial results and continuing." >&2
    OVERALL_STATUS=1
  fi

  echo
  echo "[record] collecting metrics for ${LABEL}"

  {
    echo "============================================================"
    echo "RUN_LABEL: ${LABEL}"
    echo "MODEL_ID: ${MODEL_ID}"
    echo "RUN_NAME: ${RUN_NAME}"
    echo "RESULTS_DIR: ${RESULTS_DIR}"
    echo "OUTPUT_ROOT: ${OUTPUT_ROOT}"
    echo "METRICS_FILE: ${METRICS_FILE}"
    echo "LOG_FILE: ${LOG_FILE}"
    echo "RUN_STATUS: ${RUN_STATUS}"

    if [[ -f "${MISSING_FILE}" ]]; then
      echo "WARNING: missing reports found: ${MISSING_FILE}"
      echo "Missing report count: $(wc -l < "${MISSING_FILE}")"
    else
      echo "Missing reports: none recorded"
    fi

    echo
    echo "----- METRICS BEGIN -----"
    if [[ -f "${METRICS_FILE}" ]]; then
      cat "${METRICS_FILE}"
    else
      echo "[error] Metrics file not found: ${METRICS_FILE}"
    fi
    echo "----- METRICS END -----"
    echo
  } >> "${SUMMARY_FILE}"

  echo "[done] ${LABEL}"
  echo "[metrics] ${METRICS_FILE}"
  echo "[summary] ${SUMMARY_FILE}"
  echo

done

echo "============================================================"
if [[ "${OVERALL_STATUS}" -ne 0 ]]; then
  echo "[all done] Three-model evaluation finished WITH ERRORS (see RUN_STATUS in summary)."
else
  echo "[all done] Three-model evaluation finished."
fi
echo "[summary] ${SUMMARY_FILE}"
echo "============================================================"
exit "${OVERALL_STATUS}"
