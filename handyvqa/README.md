# HanDyVQA · Ego4D / O-VAD / SFT / RL

Complete workflow: **Ego4D clipping → OVAD API distillation → SFT synthesis → SFT training → GRPO RL → policy evaluation → LLM judging**.
Requires Linux, Python 3.11, and FFmpeg. Visual tools and training require NVIDIA GPUs.
Supply videos, weights, environments, credentials, and runtime outputs separately.

| Directory / entry point | Purpose |
|---|---|
| `clip_ego4d.py`, `ego4d_clipping.py` | Generate training clips from local Ego4D full-scale videos |
| `distill_handyvqa.py`, `task_*.py`, `TubeletGraph/`, `annotate/` | API teacher and local OVAD visual tools |
| `build_sft_data.py`, `sft_templates.py` | Four-round SFT data synthesis |
| `training_eval/` | November 21, 2026 training/evaluation transfer, with original files and checksums |
| `eval/video_llm_judge.py`, `LLM_JUDGE.txt` | Updated video-based judge with 1–5 ratings |
| `eval/llm_judge.py` | Separate text-only semantic support protocol with 0–1 scores |
| `thirdparty/` | Visual dependency sources with their licenses; build CUDA extensions locally |

## 1. Environment and configuration

See [SETUP.md](docs/SETUP.md) for installation and required weights. Run from the repository root:

```bash
export REPO="$PWD"
cp .env.example .env             # Fill in API keys; do not commit .env.
python3 scripts/configure_distillation.py
```

Review GPU assignments, both Python environments, and weight paths in the generated
`configs/handyvqa.local.yaml`. Select `responses` or `chat` with `distillation.api`.
The launcher reads `TEACHER_API_KEY`, `TEACHER_MODEL`, and `TEACHER_BASE_URL` from `.env`.

## 2. Ego4D clipping

Name source videos `<video_uid>.mp4`. This repository includes annotations; supply Ego4D RGB videos separately.

```bash
export EGO4D_ROOT=/absolute/path/to/full_scale
python3 clip_ego4d.py --questions data/annotations/selected_train.jsonl \
  --source-root "$EGO4D_ROOT" --output data/clipped_train --dry-run
python3 clip_ego4d.py --questions data/annotations/selected_train.jsonl \
  --source-root "$EGO4D_ROOT" --output data/clipped_train
```

The default selection contains 750 training questions across `state/process/location/parts`.
Clips cover `[time−2.5s, time+2.5s]`, clamped to source boundaries, and use 480p / 30 FPS H.264 without audio.
Each clip is decoded for verification; records include boundaries, settings, and source/clip SHA256 hashes.
Repeating the command verifies and reuses completed clips while preserving source videos.
Use a new output directory when annotations or settings change. With existing clips, skip this step
and pass annotations plus `--video-root` directly to the distillation runner.

## 3. OVAD API distillation and SFT synthesis

```bash
bash run_handyvqa.sh -c configs/handyvqa.local.yaml \
  --questions data/clipped_train/questions.jsonl --output outputs/teacher_train --preflight
bash run_handyvqa.sh -c configs/handyvqa.local.yaml \
  --questions data/clipped_train/questions.jsonl --output outputs/teacher_train --verbose
python3 build_sft_data.py -i outputs/teacher_train/build_input.jsonl \
  -o outputs/teacher_train/sft_training.jsonl --template-mode varied --seed 42
export SFT_DATA="$REPO/outputs/teacher_train/sft_training.jsonl"
```

Preflight makes no API calls. Actual distillation incurs API charges; repeat the same command to resume.
Add `--limit 5` for a pilot. OVAD generates recognition/grounding, tracking/state evidence, and a final report,
with configured corrections for incorrect answers.
Only accepted training samples are synthesized. Each question produces four records with fields
`system/instruction/input/history/output`. Templates generate the first three tool calls and short rationales;
observations come from OVAD, and the final target preserves the actual teacher response.
Synthesis makes no additional API calls and refuses to overwrite existing outputs.
`input` references a local video path. Labels can provide private teacher supervision, so this step is unsuitable
for blind evaluation. `build_sft_data_summary.py` optionally exports a summary version that omits detailed event lists.

## 4. SFT and RL training

Keep `training_eval/` unchanged and create a separate working tree:

```bash
(cd training_eval && sha256sum --quiet -c SHA256SUMS)
export HANDY_ROOT="$REPO/workspace/handy-run"  # This directory must not already exist.
python3 training_eval/scripts/prepare_transfer.py --destination "$HANDY_ROOT"
export CAMPAIGN="$HANDY_ROOT/rl-4b2b-queue-20261116"
export TRAIN_PY="$HANDY_ROOT/rl-4b/.venv/bin/python"
```

Prepare models, videos, and separate training/inference/tool environments using the
[transfer README](training_eval/README.md#3-assets-to-supply-separately).
Newly synthesized five-field JSONL can be used directly without format conversion:

```bash
cd "$CAMPAIGN/training-code"
PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0,1 "$TRAIN_PY" -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node=2 --max-restarts=0 -m gu_sft.train \
  --train-data "$SFT_DATA" --model "$HANDY_ROOT/models/Qwen3-VL-2B-Instruct" \
  --output-dir "$CAMPAIGN/training/sft" \
  --deepspeed configs/deepspeed/zero3-cpu-optimizer.json \
  --epochs 1 --batch-size 1 --grad-accum 8 --learning-rate 5e-6 \
  --vision-preprocessing vad --sample-interval 10 --max-image-size 512 \
  --precision bf16 --attention sdpa --save-steps 20 --logging-steps 1 \
  --workers 0 --save-total-limit 2
```

RL uses the separate training package. In `$HANDY_ROOT/standalone-rl/config.json`, check `sft_model`,
set `train_jsonl` to the actual absolute path in `$SFT_DATA`, and assign two policy GPUs plus a dedicated judge GPU:

```bash
"$TRAIN_PY" "$HANDY_ROOT/standalone-rl/training_recipe.py" \
  --config "$HANDY_ROOT/standalone-rl/config.json"
```

The algorithm is GRPO. Preserve the original training reward judge; it uses a separate protocol from the report judges below.
Resuming requires a complete optimizer checkpoint; a `final/` weights export cannot restore optimizer state.
The original 3,000-row training manifest remains available for historical reproduction.
Select newly distilled data explicitly through the paths above.

## 5. Policy evaluation and updated LLM judge

Inside a real Slurm GPU allocation, run `make_eval_plan.py` and `gpu_worker.py` following the
[evaluation instructions](training_eval/README.md#7-evaluate-sft-or-rl-policies).
The bundle evaluates **503 single-answer validation questions**, rather than the full test set.
Training and evaluation use independently deployed `gu_sft` versions in `training-code/` and `code/`, respectively.
Combine `EVAL_RUN/records/*.json` into `predictions.jsonl`, then run the bundled `gu_sft.evaluate_test` scorer.

The updated judge uses the exact **LLM_JUDGE.txt** rubric, question, all accepted answer texts, final report,
and chronological video frames sampled at 4 Hz plus the final frame. It returns seven integer ratings from 1 to 5 and `reason`.
Return to the repository root and export API environment variables:

```bash
cd "$REPO"
set -a; source .env; set +a
python3 eval/video_llm_judge.py \
  --metadata "$CAMPAIGN/data/test.jsonl" --predictions /path/to/predictions.jsonl \
  --video-root "$HANDY_ROOT/media/eval" --output outputs/video_judge --dry-run
# Remove --dry-run to execute API judging.
```

The cache records the protocol, prompt, frame hashes, and raw responses. Use a new output directory when inputs,
model, or sampling settings change. Reports accompanying abstentions are judged. Failed or missing reports reduce
coverage without receiving fabricated 1–5 ratings. Report mean ratings and coverage separately;
sampled frames do not guarantee coverage of every video detail.
`eval/llm_judge.py` and `eval/prompts/report_support_v2.txt` retain the text-only 0–1 protocol;
its scores cannot be directly combined with the updated ratings.

## Validation and provenance

```bash
python3 -m unittest discover -s tests -v
```

Tests use synthetic data and mock APIs. Validate GPU training, CUDA installation, and paid API execution on the destination machine.
[Source notes](provenance/NOTICE.md) and [import hashes](provenance/import.json) distinguish current data-generation sources
from the original transfer. Historical documentation and the five-case script are references;
their linked prior outputs are not distributed here.
