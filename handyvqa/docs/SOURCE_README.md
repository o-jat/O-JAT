# O-VAD: Industrial Video Anomaly Detection through Object-Centric Tracking and Reasoning

## Ego4D → OVAD API distillation → SFT data synthesis

This workflow uses the data-generation code from the source checkout.
`sft-rl-training-eval-20261121T041142Z.tar.gz` provides the subsequent model
training/evaluation handoff. It contains no source videos and is separate from the API distillation entry point.

| Stage | Code | Output |
| --- | --- | --- |
| Ego4D clipping | `clip_ego4d.py`; shared encoding/verification in `ego4d_clipping.py` | `videos/<category>/<question_id>.mp4`, `records/`, `questions.jsonl` |
| OVAD teacher distillation | `run_handyvqa.sh` → `distill_handyvqa.py`; prompts/API in `task_prompts.py`, `task_runtime.py` | Stage 1/2/3 evidence, raw API responses, `build_input.jsonl` |
| Four-round SFT synthesis | `build_sft_data.py`, `sft_templates.py` | `sft_training.jsonl` |
| Optional summary export | `build_sft_data_summary.py` | SFT JSONL with lossy compression of tracking evidence |

**1. Prepare inputs and clip videos.** Supply downloaded Ego4D full-scale videos
named `<video_uid>.mp4`, and install `ffmpeg` / `ffprobe` with libx264.
The example uses the existing 750-question `selected_train.jsonl`. With `train.jsonl`,
selection is still restricted to training questions in `state/process/location/parts`.
Annotation `time` values are seconds in the source video.

```bash
export EGO4D_ROOT=/absolute/path/to/ego4d/full_scale

# Check annotations and source paths without creating files.
python3 clip_ego4d.py --questions data/handyvqa/selected_train.jsonl \
  --source-root "$EGO4D_ROOT" --output data/handyvqa/clipped_train --dry-run

python3 clip_ego4d.py --questions data/handyvqa/selected_train.jsonl \
  --source-root "$EGO4D_ROOT" --output data/handyvqa/clipped_train
```

Default windows are `[time - 2.5s, time + 2.5s]`, clamped to source boundaries.
Outputs use 480p / 30 FPS H.264 without audio. Each clip is decoded for verification;
records include source/clip SHA256 hashes, boundaries, and settings. Repeated commands
verify and reuse clips. Use a new output directory when inputs or settings change.
Source videos are preserved. With existing clips, skip this step and pass annotations
plus `--video-root data/handyvqa/videos` to the distillation runner.
The historical `handyvqa_validation_download/download_and_clip.py` task handles
validation-specific S3 downloads, cache cleanup, and sharding. Its `assignment.json`,
configuration, and runtime state are separate from training clipping.

**2. Run OVAD with an API teacher.** Set `TEACHER_API_KEY` (or `OPENAI_API_KEY`)
and `TEACHER_MODEL` in `.env`; set `TEACHER_BASE_URL` for a custom endpoint.
Check both Python environments, GPU assignments, weight paths, and `distillation.api`
(`responses` or `chat`) in `configs/handyvqa.yaml`. Local visual tools require GPUs;
the API provides visual descriptions and answers.

```bash
bash run_handyvqa.sh --questions data/handyvqa/clipped_train/questions.jsonl \
  --output outputs/teacher_train --preflight

bash run_handyvqa.sh --questions data/handyvqa/clipped_train/questions.jsonl \
  --output outputs/teacher_train --verbose
```

`--preflight` makes no teacher API calls. The second command incurs API charges;
repeat it to resume. OVAD performs recognition/grounding, tracking/state analysis,
and final answering. Incorrect answers receive up to two corrective retries,
controlled by configuration. Only training samples whose answers match the labels
and whose status is `accepted` enter synthesis. Labels can serve as private teacher
supervision, so this workflow is unsuitable for blind evaluation.

**3. Synthesize SFT JSONL.**

```bash
python3 build_sft_data.py -i outputs/teacher_train/build_input.jsonl \
  -o outputs/teacher_train/sft_training.jsonl --template-mode varied --seed 42
```

Each accepted question produces four records: `recog → caption → track → final answer`,
with fields `system/instruction/input/history/output`. Templates generate the first
three tool calls and short rationales. Observations come from OVAD, and the final
round preserves the actual teacher response. Synthesis makes no additional API calls.
The builder checks evidence, video hashes, question identity, and answer consistency,
and refuses to overwrite existing outputs. `input` references a local video path;
video data is not embedded. For a summary export, use `build_sft_data_summary.py`;
it discards detailed event lists and is therefore lossy.

## Local HanDyVQA distillation

This checkout starts from upstream commit `77ea20a7c597949b59d856a67f721e73f18769f3`.
The original anomaly-detection CLI remains available. The local HanDyVQA entry point is `run_handyvqa.sh`.
The previous `handy_recovered_pipeline` project and its samples remain separate.

### Environment and execution

The launcher loads `/home/fqtuser/O_V_distill/.env` without displaying its values.
It uses the local `.workers/sam3` and `.workers/tubelet` Python environments.
`TEACHER_MODEL` selects the teacher. The current environment selects `gpt-4.1` through the Responses API.
The config reuses the local SAM3, SAM2.1, CropFormer, and FC-CLIP checkpoints.
No checkpoint download or package upgrade is required.

The local environments, editable package sources, compiled extensions, weights, and HanDyVQA data reside in this checkout.
The pipeline does not require the previous project directories.
Environment specifications are in `requirements/`. Large runtime assets and credentials are excluded from Git.
The migration backup is `.migration-backups/local-20261013/`. It contains original files and a change manifest.
Old project directories remain untouched until the user removes them separately.

Existing output directories contain `relocated_config.yaml` with their original settings and updated local paths.
Use that config with `-c` to resume an old run. Do not apply the new relevance policies to old evidence.
New runs use `configs/handyvqa.yaml` and a new output directory.
Migration updated only paths and derived sample identities in existing results, not VLM responses or evidence descriptions.

Set both sampling controls in `configs/handyvqa.yaml`. No code edits are required.
`tracking_frame_stride` keeps every Nth source frame for SAM2 tracking.
The runner also keeps the mask anchor and the last source frame.
`sample_interval` selects every Nth **tracking frame** for VLM state comparisons.
The VLM also compares the last tracking frame. This setting does not reduce SAM2 computation.
Stage 1 and final-report image selection remain unchanged.

For example, set `tracking_frame_stride: 5` and `sample_interval: 5`.
At 30 source FPS, the nominal comparison interval is `5 * 5 / 30`, or 0.833 seconds.
A 150-frame video uses 31 tracking frames when the mask anchor is already on the stride grid.
An anchor outside that grid adds one more frame. These additions make some intervals shorter.
The runner records exact source indices and times in `work/frame_maps/<question_id>.json`.
It maps the mask anchor to the tracking sequence automatically.
`stage2/<question_id>.json` includes this mapping and source times for state changes.
Native frame fields still refer to the tracking sequence. Fields named `*_source_frame` refer to the original video.
The caption's recommended FPS remains tool metadata. It does not override YAML sampling settings.

Use the three-step workflow above. For a pilot, add `--limit 5` to the distillation
commands and choose a separate output directory such as `outputs/native_5samples`.

`--limit 5` selects five source questions, including completed questions in this new run.
It does not count old stride5 results as new results. Five accepted videos produce 20 SFT records.
Rejected videos produce no training records. The builder refuses to overwrite an existing output file.
Code changes do not invalidate checkpoints. The runner does not check source-code hashes.
Configuration, model, question, and video checks remain active.
If only the two sampling settings change, repeat the same command with the same `--output` value.
The runner selects `sampling_runs/stride<N>_interval<M>` inside that directory and prints its resolved path.
Each variant has separate stage results, caches, and `build_input.jsonl`. Previous results remain unchanged.
Use the printed variant directory as the input location for `build_sft_data.py`.
An existing variant resumes its own results. A new variant starts from Stage 1.
Other evidence-related configuration changes still require a new output directory.
The retry budget is a scheduling setting. Changing it does not invalidate saved evidence.
For an intentional prompt change, use a new output directory to keep datasets separate.

The runner resumes at the last completed stage:

- If a final report exists, the runner reads that attempt's saved result without new VLM calls.
- If the answer is incorrect, the GPT judge guides the next correction when the retry budget permits it.
- If Stage 1 is complete, the runner reuses its frames, mask, caption, and grounding.
- If native tracking is complete, the runner skips vision computation and continues VLM semantic analysis.
- If a matching VLM response exists, the parser reads that response without an API request.
- If no response exists for a required request, the runner calls the VLM.

The parser accepts both JSON objects and labelled text for tracking descriptions.
It validates required fields before conversion. It preserves the raw response file.
Old parse-error markers clear after the same cached response passes validation.
An older run keeps its batch identifier after the runner checks its saved configuration.
That identifier does not act as a source-code check.

### Adaptive grounding and tracking safeguards

New runs use `stage1_scan_policy: missing_targets_v1`,
`stage2_instance_policy: grounded_identity_v2`, and `stage2_mask_policy: nonempty_masks_v1`.
Use a new output directory. These settings reject caches from earlier policies without code hashes.

Stage 1 scans `stage1_initial_scan_frames: 5` frames first. If any target is missing,
it scans up to `stage1_additional_scan_frames: 5` new frames. It selects one anchor
by target coverage, then mask area. It does not combine masks from different frames.
`segmentation_metadata.json` records scanned frames and missing targets, including empty results.
An empty result fails with `empty_segmentation`. Partial coverage remains available for review.

Stage 2 sends the Stage 1 mask ID and entity label with each instance request.
The VLM must identify the marked region, not a nearby object. It reports `consistent`,
`conflict`, or `uncertain`. A conflict or uncertainty permits one identity review.
An unresolved instance keeps its masks but produces no semantic state events.
These checks are model judgments, not a guarantee of correct visual identification.

Every contour input must have a decodable, nonempty mask with the image dimensions.
Invalid inputs do not reach the VLM. State comparisons skip a pair if either mask is invalid.
They do not connect frames across the skipped interval or convert missing evidence into no change.
`tracking_audit` records skipped calls. `tracking_quality` carries those gaps into the state
summary and final report. The SFT schema and answer-correction policy remain unchanged.

### Relevant targets and instance evidence

The HanDyVQA config enables two policies under `distillation`:

- `stage1_target_policy: question_relevant_v1` selects visibly supported, question-relevant entities before SAM3 segmentation.
- `stage2_instance_policy: grounded_identity_v2` binds tracking requests to the current instance and checks its Stage 1 identity.

Stage 1 keeps the complete recognition list in `obj.json`.
Only selected entities become segmentation targets. An empty selection fails Stage 1 instead of tracking all recognized objects.
The anchor selection prioritizes distinct retained target prompts, then total mask area.
Stage 1 records `tracking_targets` and `unresolved_entities`. The mask directory also contains `segmentation_metadata.json`.
Existing mask deduplication and area filters remain active.

Stage 2 treats nearby objects as interaction context, not as evidence that the tracked instance changed.
Visibility checks return one JSON string: `"yes"` or `"no"`. Both marked objects must be visible for `"yes"`.
The shared system prompt, tracking sampling settings, and corrective retry rules remain unchanged.
Identity requests add `IDENTITY_STATUS` and `IDENTITY_REASON`. Other parser labels remain unchanged.

Use a new output directory when enabling these policies for an existing run.
Configuration checks reject evidence from the previous policy. No source-code hash check is added.

`build_sft_data.py` removes six fields from exported Stage 2 observations:
`start_frame`, `end_frame`, `start_time_seconds`, `end_time_seconds`, `change_type`, and `object_idx`.
This applies recursively to nested records. It does not change saved stage files or reports.
Descriptions, source-frame indices, event order, repeated events, and all seven `structured_state` fields remain intact.
This export reduces metadata. It does not summarize or merge clips.
The output schema remains `{system, instruction, input, history, output}`.

### Prompt audit and task scope

The supplied builder has one system prompt with all three tools.
However, its system prompt includes an anomaly-specific reasoning instruction.
Upstream internal VLM calls also use different system prompts, or no system prompt.
Therefore, upstream does not satisfy the requested invariant without a task adapter.

For HanDyVQA, every VLM call and exported record uses `task_prompts.SYSTEM_PROMPT`.
It preserves the supplied tool definitions, examples, and response-tag protocol.
It removes the anomaly-specific reasoning instruction. It does not assign tools to stages.
The native pipeline still executes its stages in order.
The teacher is not an autonomous tool scheduler in this offline data-generation workflow.

Task instructions are separate from the system prompt:

- Stage 1 saves four-field visual grounding, object names, the caption, and recommended FPS.
- Stage 2 saves native predictions and seven-field structured state evidence.
- Stage 3 saves `report`, a zero-based `answer`, and `confidence`.

The state instruction preserves the `explicit`, `partial`, and `none` transition rules.
Active caption and tracking instructions no longer request anomaly or severity judgments.
The HanDyVQA report replaces the anomaly-specific `prompt_vad.py` path.
Legacy anomaly prompts remain available only to the original CLI.
The initial attempt retains the existing policy: only Stage 2 receives direct private answer supervision.
The initial Stage 3 response receives no direct answer hint. Its Stage 2 evidence is supervised.
After an incorrect answer, every executed VLM stage in a correction receives the label as private guidance.
The label includes accepted answer indices and their option texts. It does not replace visual evidence.
The acceptance gate checks whether the selected option belongs to `answer_idx`.
Correct options pass without a judge call, regardless of the teacher's self-reported confidence.
The legacy `min_confidence` config value no longer gates new attempts.
New reports record `acceptance_policy: answer_match` and `min_confidence: 0.0` for builder compatibility.
The exporter excludes private context and rejects explicit supervision disclosures.

### Tracking response fields and format retries

Tracking workers parse only the content inside `<answer>`. They never use `<think>` to fill missing fields.
Required labels can appear in any order. Each label must appear once and have a valid, nonempty value.
JSON values and labelled text can span multiple lines. Additional fields remain in the raw response but do not enter native tracking results.
The parser still rejects duplicate labels, missing fields, invalid types, and invalid enum values.
Wrapper validation and private-supervision checks remain active.

A tracking call can make at most two format retries (`task_runtime.MAX_FORMAT_RETRIES`), in addition to its initial request.
Each retry uses the same images and original instructions, plus a format-only correction.
It does not repeat segmentation or propagation, and does not add answer guidance.
This limit is separate from answer-correction retries and the API client's network retries.
Stage 1 calls, Stage 2 structured-state summaries, and Stage 3 reports retain their existing validation policy.

`samples/<id>/vlm_format_retries/<stage>/<call>/` stores the original failure, retry responses, errors, and request-start markers.
The selected raw response stays at the original `vlm_responses/<stage>/<call>.json` path for compatibility.
Its `signature` identifies the actual request. A successful retry also records `parent_signature` and `format_retry_index`.
The archive remains separate from selected-response exports and SFT data.
Resume reuses a valid selected response and does not reset the format-retry budget.
A started retry without a saved response consumes its slot, to avoid duplicate requests after interruption.
When all format retries fail, the runner records the sample failure and continues with the next sample.

### GPT-guided corrections for incorrect answers

Set `distillation.max_corrective_retries: 2` and `distillation.judge_model: gpt-4.1` in YAML.
`MAX_CORRECTIVE_RETRIES` caps the budget at 2. Values 0, 1, and 2 are valid. The default is 2.
The old `max_full_retries` key remains a fallback when the new key is absent.
There is one initial attempt and at most two corrective attempts per question.

After each Stage 3 response, compare the selected option with `answer_idx`:

1. A correct option passes immediately. Do not call the judge or start another correction.
2. An incorrect option, including null, calls the GPT judge with the report and ground-truth option texts.
3. For correction 1, a score strictly greater than 0.7 reuses Stage 1/2 and generates a new Stage 3 response.
4. For correction 1, a score at or below 0.7 triggers a complete Stage 1/2/3 run.
5. Correction 2 always runs Stage 1/2/3 again, regardless of the preceding score.

The judge scores report-text support for the accepted answer, not the already incorrect option index or the teacher's confidence.
Its prompt accounts for state, process, location, and parts questions.
It assesses textual agreement with ground truth, not independently verified visual truth.
A high judge score never makes an incorrect option acceptable.
The judge uses the existing API endpoint and credentials, with the separately configured GPT model.
Its private input, raw response, score, and explanation stay outside SFT records and the public VLM response archive.
Each attempt stores its judge response in `samples/<id>/judge/<signature>.private.json` under that attempt's directory.
The corrective summary links to those records. Identical judge requests reuse cached responses.
Malformed responses and request failures stop that sample as a failure. They do not create a default score or consume another correction.

Corrections use `corrective_retries/<id>/attempt_1/` and `corrective_retries/<id>/attempt_2/`.
This separates the new policy from older `retries/` directories, which remain unchanged.
Each correction has its own runtime configuration, context, stage files, work directory, and VLM cache.
The report-only correction snapshots Stage 1/2 JSON with `reused_from` provenance and references the original frames, masks, and native predictions.
It does not repeat recognition, segmentation, propagation, or Stage 2 semantic analysis.
Its Stage 3 call receives label guidance and does not reuse the previous Stage 3 response.
A full correction recomputes all stages, including segmentation and SAM2 propagation.
It does not reuse another attempt's generated artifacts. Model weights and the source video remain shared.
Interrupted attempts can resume their own work. Repeating the command does not reset the corrective-attempt budget.

`samples/<id>/corrective_summary.json` records all attempts, judge results, retry modes, and the selected entry.
The root `build_input.jsonl` selects only the first correct result, if one exists.
If every attempt is incorrect, it selects the highest-scoring incorrect result. Equal scores select the earliest attempt.
Such samples retain `review_required` status and a `skip_reason`. They appear in `skipped_samples.jsonl` and do not enter SFT.
The original responses remain available for audit. Selecting a final result does not delete earlier artifacts.
The root Stage 3 report remains the initial report. Use the manifest to locate the selected final report and its stage files.
Existing correct reports remain reusable without judge calls.
For an old correct report rejected only by confidence, the runner creates an accepted export view without overwriting the source report.
No source-code hash checks are added. Model, question, video, and evidence-setting checks remain active.

### Saved files and builder input

| File under the output directory | Contents |
| --- | --- |
| `stage1/<id>_mask/obj.json` | Native object-name list |
| `stage1/<id>.json` | Caption, grounding, mask and frame references |
| `stage2/<id>/native/*.json` | Native TubeletGraph prediction and semantic results |
| `stage2/<id>.json` | State changes, interactions, and structured state |
| `stage3/<id>_report.json` | Flat report with intermediate evidence and final response |
| `samples/<id>/vlm_responses/<stage>/*.json` | Raw VLM responses, public prompts, and image hashes |
| `samples/<id>/context.private.json` | Private teacher context. Do not use this file as SFT input |
| `vlm_responses.json` | Combined, indented JSON of all VLM response records |
| `build_input.jsonl` | Manifest for `build_sft_data.py` |

Each accepted manifest row contains `split: "train"`, `status: "accepted"`, `question_id`,
`video_path`, `question`, `options`, `answer_idx`, `obj_path`, `stage1_path`, `stage2_path`, and `report_path`.
The stage paths replace the attachment's machine-specific `/u/...` to `/work/nvme/...` conversion.
The adapted builder reads all three stages. It checks that the files describe the same question and run.

The builder preserves the attachment's four-round structure and five-field schema:
`{system, instruction, input, history, output}`.
The rounds target `recog`, `caption`, `track`, and the final answer.
History pairs retain the attachment's order: `[assistant_tool_call, environment_information]`.
The first three tool targets use seeded templates, not recorded teacher-generated tool calls.
The final target preserves the actual Stage 3 VLM response.
Task content changes from anomalies and severity to the HanDyVQA question and answer.
The attachment itself is not modified. Its unmodified anomaly-only builder is not suitable for this task.

### Task-aware tool templates

All four builders share `sft_templates.py`. New builds default to `--template-mode varied --seed 42`.
Each of the first three rounds selects one of 20 English templates for its tool.
The selected text includes a focus sentence for the question type:

- `state`: visible conditions and supported changes, without assuming a transition.
- `process`: participants, context, and the order and manner of actions.
- `location`: reference objects, positions, and spatial relationships, without assuming movement.
- `parts`: visible components and their relationship to the whole object, without assuming a change.

The builder uses `question_type`, or the question ID prefix when that field is absent.
Unknown task types receive a general video-question focus.
Selection uses only the seed, question ID, and task type. It does not read labels, answers, or future observations.
The same inputs select the same templates across builders, independent of manifest order and skipped rows.
Changing the seed can select different wording. A small dataset can still contain repeated templates.
Each question still produces four records, not all template combinations.
Later history entries reuse the selected tool targets exactly.

Only synthetic tool rationales vary. The system, instruction, tool arguments, observations, and actual final teacher response do not change.
The summary and compression policies remain separate from template selection.
These templates are not extracted teacher reasoning. No model calls or source-code hash checks are added.
Use `--template-mode fixed` to reproduce the previous three fixed rationales. The seed has no effect in fixed mode.
`--original-output` writes full-evidence samples with the same selected templates, not necessarily the previous fixed wording.
Export statistics include the template mode, seed, and version. Training records retain only the original five fields.

```bash
python3 build_sft_data_summary.py \
  -i outputs/native_5samples_5stride/build_input.jsonl \
  -o outputs/native_5samples_5stride/sft_training_summary_varied.jsonl \
  --template-mode varied --seed 42
```

Existing exports and stage files remain unchanged. Choose a new output path for each build.

### Supported SFT builders

`build_sft_data.py` exports detailed observations with the six metadata fields omitted as described above.
`build_sft_data_summary.py` exports an overall description derived from structured state evidence.
Both builders use four training rounds and the same five-field schema.
The summary builder includes its own path-validation and JSONL helpers.
It does not import either compacted builder.

The compacted and compacted-merge CLI scripts are retired and are not included in this checkout.
Their codec libraries remain available. Unit tests still check these codecs.
Tests that require the retired CLI scripts explicitly skip them.

### Overall-description experiment (lossy)

`build_sft_data_summary.py` is a separate experimental builder. It does not change the previous builders.
It replaces the detailed track lists with an overall English description and its transition status.
It does not repeat `structured_state` in the track observation. The original object remains in the Stage 2 file.
The description uses the existing Stage 2 `structured_state` only.
It retains available descriptions of the entity, before state, action, observation, after state, and overall change.
It does not create a transition when the state records none. Missing endpoints remain absent.
The builder does not use the Stage 3 answer or report to create tool evidence.
It does not call a model or rewrite the stored observations with new claims.

This version intentionally omits all detailed state-change records and interaction lists from the SFT track observation.
Clip boundaries, event counts, timestamps, and facts absent from the structured state are not recoverable from that observation.
The original stage files and earlier exports remain available. This is not lossless compression.
The five-field SFT schema, prompts, first three targets, and final assistant response remain unchanged.
The experiment does not verify that the shorter evidence supports every detail of the original final response.
Evaluate answer quality before replacing the full-evidence training dataset, especially for counting and event-order questions.
This export-only experiment does not reduce pipeline inference time.

```bash
python3 build_sft_data_summary.py \
  -i outputs/native_5samples_5stride/build_input.jsonl \
  -o outputs/native_5samples_5stride/sft_training_summary.jsonl
```

The command reports `lossless: false` and the number of omitted event records.
Use a new output path. Existing files are not overwritten.
Optionally use `--original-output <new-path.jsonl>` to also export the original training samples.

### Local verification

```bash
.workers/tubelet/bin/python -m unittest discover -s tests -v
/home/fqtuser/O_V_distill/.workers/sam3/bin/python tests/gpu_smoke.py
```

Unit tests use synthetic data and mock responses. The GPU smoke test uses two synthetic frames.
Neither test calls the teacher API. A real distillation run is a separate verification step.
The synthetic fixture can produce no candidate object for semantic comparison.
In that case, the smoke test checks FC-CLIP loading but skips its candidate comparison.

---

### [Project Page](https://o-vad.github.io/) | [Paper](https://arxiv.org/abs/2607.18142) | [Code](https://github.com/o-vad/O-VAD)

Official implementation of the ECCV 2026 paper *"O-VAD: Industrial Video Anomaly Detection through Object-Centric Tracking and Reasoning"*.

O-VAD is a **training-free agentic framework**. It requires no fine-tuning, no domain-knowledge injection, and no predefined anomaly taxonomy. Instead of predicting a binary normal/abnormal label, it reasons about **object state evolution** and emits a structured report naming the abnormal object, the frames where the anomaly occurs, its type and severity, and a causal explanation.

![O-VAD framework](assets/framework.png)

*<b>(a) Object Grounding</b> — a VLM lists the distinct objects in the scene and describes their material and initial state; SAM turns those phrases into a first-frame mask prompt. <b>(b) Object-Centric State Tracking</b> — CropFormer + SAM build spatiotemporal partitions, held together by semantic and proximity constraints, and a VLM labels the state changes and interactions between them. <b>(c) State-Aware Anomaly Reasoning</b> — a chain of thought runs from process understanding through observation, expectation, comparison and causation to classification and severity, with a post-verification pass over the candidate anomaly frames, producing a report at the video, frame and object level.*

> O-VAD's Stage 2 is built on [TubeletGraph](https://github.com/YihongSun/TubeletGraph) (NeurIPS 2025). This repository carries only the parts of it that O-VAD executes; for VOST/VSCOS/M³-VOS tracking evaluation, see the upstream repository. This file is the complete O-VAD guide.

---

## Table of Contents

1. [Pipeline Overview](#1-pipeline-overview)
2. [Installation](#2-installation)
3. [Data Preparation](#3-data-preparation)
4. [Configuration (required edits)](#4-configuration-required-edits)
5. [Running Inference](#5-running-inference)
6. [Outputs](#6-outputs)
7. [Evaluation](#7-evaluation)
8. [Running on Your Own Video](#8-running-on-your-own-video)
9. [Repository Map](#9-repository-map)
10. [Citation](#10-citation)

---

## 1. Pipeline Overview

O-VAD runs **ground → track → reason**. Each stage writes to disk, so a crashed run resumes from the last completed stage rather than restarting.

| Stage | What it does | Models | Code |
|:--|:--|:--|:--|
| **1. Object Grounding** | A VLM enumerates the objects in the scene as a structured inventory; SAM3 converts each text prompt into a first-frame mask. A second VLM call produces a temporal caption and a recommended FPS (2–10) for Stage 2. | VLM + SAM3 | [annotate/vlm_mask_grounded.py](annotate/vlm_mask_grounded.py) |
| **2. Object-Centric State Tracking** | Builds spatiotemporal tubelets from the Stage 1 masks, keeping identity through deformation, splitting, and occlusion via spatial proximity + CLIP semantic consistency. A VLM labels state-change events on the resulting graph. | CropFormer + SAM2 + FC-CLIP + VLM | [TubeletGraph/run.py](TubeletGraph/run.py), [TubeletGraph/vlm/prompt_vlm.py](TubeletGraph/vlm/prompt_vlm.py) |
| **3. State-Aware Reasoning** | Six-step chain-of-thought over the state graph (observation → expectation → comparison → causation → classification → severity), separating *expected process actions* from *failure outcomes*, with confidence-gated visual verification. | VLM | [TubeletGraph/vlm/prompt_vad.py](TubeletGraph/vlm/prompt_vad.py) |

The three stages are orchestrated by [pipeline.py](pipeline.py), which handles video decoding, VQA-file filtering, dynamic FPS, scratch cleanup, and report writing. One driver serves all benchmarks: everything dataset-specific (on-disk layout, storage-path anchoring, sample discovery, grounding prompts) lives in a `DatasetAdapter` subclass selected by `--dataset`.

---

## 2. Installation

Tested with `python=3.10`, `torch==2.7.0+cu126`, `torchvision==0.22.0+cu126` on a 4×A40 node. A single GPU with ≥24 GB is sufficient when using the OpenAI backbone; the local Qwen backbone additionally needs GPU capacity for the vLLM server, which you run separately.

### 2.1 Environment and core dependencies

```bash
git clone --recurse-submodules https://github.com/o-vad/O-VAD.git
cd O-VAD

conda create -n ovad python=3.10 -y
conda activate ovad

pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
bash thirdparty/setup_ckpts.sh    # downloads CropFormer / SAM2.1 / FC-CLIP weights into ./_ckpts
```

> If you already cloned without `--recurse-submodules`, run `git submodule update --init --recursive`.

### 2.2 SAM2 (tracking backbone, Stage 2)

```bash
cd thirdparty/sam2
pip install -e .
pip install -e ".[notebooks]"
python setup.py build_ext --inplace
cd ../..
```

### 2.3 SAM3 (text-prompted grounding, Stage 1)

Stage 1 imports `sam3.model_builder`, so SAM3 must be installed as a package and you must be logged in to Hugging Face to pull its weights.

```bash
cd thirdparty/sam3
pip install -e .
cd ../..

pip install huggingface_hub
huggingface-cli login    # accept the SAM3 model licence on the Hub first
```

### 2.4 CropFormer / detectron2 (entity segmentation, Stage 2)

```bash
cd thirdparty
git clone https://github.com/facebookresearch/detectron2.git
python -m pip install -e detectron2 --no-build-isolation
ln -s "$(pwd)"/Entity/Entityv2/CropFormer detectron2/projects/CropFormer
cd detectron2/projects/CropFormer/mask2former/modeling/pixel_decoder/ops
bash make.sh
cd ../../../../../../../..
# conda install -c conda-forge libstdcxx-ng   # only if a libstdc++ version mismatch occurs
```

### 2.5 FC-CLIP (semantic consistency, Stage 2)

```bash
cd thirdparty/fc-clip
pip install -r requirements.txt
cd ../..
```

### 2.6 VLM backend

**Option A — OpenAI API (default, used for all reported results):**

```bash
export OPENAI_API_KEY="sk-..."   # add to ~/.bashrc to persist
```

**Option B — local Qwen3-VL:** no extra client-side packages. You run an OpenAI-compatible server (vLLM) in a separate environment and point the pipeline at it — see [§4.3](#43-vlm-backbone).

### 2.7 Optional: evaluation extras

`eval/eval_bert.py` and the BERT-score branch of `eval/eval_general.py` need embedding models that are not in `requirements.txt`:

```bash
pip install sentence-transformers   # for --model sbert (default)
pip install transformers            # for --model bert
```

### 2.8 Verify the install

```bash
python -c "import torch, sam2; from sam3.model_builder import build_sam3_image_model; print('ok', torch.cuda.is_available())"
ls _ckpts   # expect CropFormer_hornet_3x_03823a.pth, sam2.1_hiera_large.pt, fcclip_cocopan.pth
```

---

## 3. Data Preparation

O-VAD is evaluated on three benchmarks. Each needs (a) the videos and (b) a **VQA JSONL** file supplying ground truth and the split assignment.

> **Naming note:** the dataset called **LiquidAD** in the paper and on the project page is referred to as **AutoLab** throughout this codebase (`--dataset autolab`). They are the same data.

### 3.1 Phys-AD (22 object categories)

```bash
unzip Phys_AD_Data_part_0000_of_0006.zip -d Phys-AD
```

Expected layout: `Phys-AD/<category>/<split>/<anomaly_type>/<id>.mp4`, e.g. `Phys-AD/ball/test/insufficient_gas/0008.mp4`.

### 3.2 IPAD (16 scenes, synthetic + real)

```bash
pip install gdown
gdown 1kuNG0OaNJnji1y122q3gxy7SF7iXABV4
unzip IPAD_dataset.zip -d IPAD
```

Expected layout: `IPAD/IPAD_dataset/<subject>/<split>/frames/<seq>`, e.g. `IPAD/IPAD_dataset/R01/testing/frames/02`.

### 3.3 AutoLab / LiquidAD (8 pipette types)

**Not publicly available.** For access, contact the corresponding author of
*"Deep video anomaly detection in automated laboratory setting"*.

Expected layout once obtained: `AutoLab/<split>/<subset>/`, e.g. `AutoLab/test/abnormal_1/`.

### 3.4 VQA files

Each dataset needs a VQA JSONL (one JSON object per line) that supplies ground truth and drives sample discovery. Two are shipped:

```
dataset/PhysAD_VQA.jsonl     6426 entries
dataset/IPAD_VQA.jsonl       1068 entries
```

AutoLab's is not included, since the dataset itself is not public ([§3.3](#33-autolab--liquidad-8-pipette-types)).

```json
{"video_path": "/abs/path/Phys-AD/ball/test/insufficient_gas/0008.mp4",
 "org_split": "test",
 "answer": "Abnormal",
 "context": "insufficient_gas"}
```

| Field | Meaning |
|:--|:--|
| `video_path` | Absolute path to the video / frame directory. **Must be rewritten to your local paths** — see [§4.1](#41-point-the-vqa-files-at-your-data). |
| `org_split` | Split tag matched against `--split`. |
| `answer` | `"Normal"` or `"Abnormal"` — video-level ground truth. |
| `context` | Phys-AD → anomaly-type string (or `"normal"`); IPAD → per-frame 0/1 list; AutoLab → `[start_frame, end_frame]`. |

---

## 4. Configuration (required edits)

Four things must be adapted before the first run. Steps 4.1 and 4.2 are **mandatory** — the shipped values point at the authors' cluster.

### 4.1 Point the VQA files at your data

The shipped JSONL files use a placeholder prefix, `dataset/`. Rewrite it to wherever your videos actually live:

```bash
sed -i 's#"video_path": "dataset/#"video_path": "/your/data/root/#g' \
    dataset/PhysAD_VQA.jsonl dataset/IPAD_VQA.jsonl
```

Afterwards each `video_path` must resolve to a file (Phys-AD) or a frame directory (IPAD) on your machine — sample discovery drops anything it cannot find, and a wrong prefix silently yields "No samples found".

The `Phys-AD/` and `IPAD/IPAD_dataset/` components must stay in the path: storage layout under `STAGE1/2/3_ROOT` is anchored on them.

### 4.2 Set the output roots in the pipeline

[pipeline.py](pipeline.py) hardcodes three stage roots near the top of the file:

```python
STAGE1_ROOT = Path("/work/nvme/bgiv/username/stage1")   # grounding masks
STAGE2_ROOT = Path("/work/nvme/bgiv/username/stage2")   # tubelets + state graphs
STAGE3_ROOT = Path("/work/nvme/bgiv/username/stage3")   # anomaly reports
```

Point these at fast local storage — Stage 2 writes per-frame tubelet data and is I/O heavy:

```bash
grep -n "STAGE._ROOT = Path" pipeline.py
```

### 4.3 VLM backbone

O-VAD uses **one VLM for all three stages**. `--vlm` selects it and is authoritative — a mixed run is not reachable through `pipeline.py`.

| `--vlm` | Talks to | Needs |
|:--|:--|:--|
| `openai` | `api.openai.com`, using `vlm.openai_model`. Used for all reported results. | `OPENAI_API_KEY` |
| `qwen` | An OpenAI-compatible server you run, e.g. vLLM | GPU(s) for the server |

Both speak the same OpenAI protocol, so only the endpoint differs — no in-process model loading, and no `transformers` on the client side. One config key per backbone:

```yaml
vlm:
  openai_model: gpt-5.2                 # --vlm openai
  base_url: http://127.0.0.1:8000/v1    # --vlm qwen
```

`base_url` is read only by the qwen backbone, so leaving it set does not affect `--vlm openai`. For qwen, the model name comes from the server's own `/v1/models` — nothing to keep in sync.

**Using a local Qwen3-VL.** Install vLLM in a **separate environment** (it pins its own torch, which will fight the SAM2/CropFormer stack):

```bash
pip install vllm
vllm serve Qwen/Qwen3-VL-32B-Instruct --port 8000 \
    --limit-mm-per-prompt '{"image": 16}' --max-model-len 32768
```

> `--limit-mm-per-prompt` is **required**: vLLM allows one image per request by default, while Stage 1 sends up to 8 caption frames in a single call.

Then `--vlm qwen`. `$OVAD_VLM_BASE_URL` overrides the config. `pipeline.py` resolves the endpoint once and exports it to Stages 2 and 3, which run as separate processes, and prints what it resolved:

```
[VLM] backbone=qwen  model=Qwen3-VL-30B-A3B-Instruct  endpoint=http://127.0.0.1:8000/v1  (all three stages)
```

If `--vlm qwen` is passed with no server configured, the run stops immediately rather than failing per sample.

> **Reproducing the paper:** all reported numbers used the OpenAI backbone. The Qwen path is for local/offline inference and was not used for published results.

**Known limitation on the qwen backbone.** `locate_group_bbox` (used only by `--dataset autolab`) asks the VLM for a bounding box; Qwen3-VL returns coordinates in its own resized image space, so the box is rejected and Stage 1 segments the full frame instead. Other stages are unaffected.

### 4.4 Model checkpoints (optional)

`configs/default.yaml` also holds the CropFormer / SAM2.1 / FC-CLIP weight paths (`./_ckpts/...`), tubelet thresholds, and the `Ours_abl_*` ablation variants (proximity constraint off, semantic constraint off, both off). Defaults reproduce the paper.

---

## 5. Running Inference

One driver serves every benchmark:

```
python pipeline.py analyze <ROOT> --dataset <NAME> -c <CONFIG> --vqa_file <JSONL> [options]
```

`<ROOT>` is searched recursively; discovered samples are then filtered by `--split` and by membership in `--vqa_file`. Point it at the dataset root or at a single category to process a subset.

**Phys-AD**

```bash
python pipeline.py analyze /data/Phys-AD/ball --dataset physad \
    -c configs/default.yaml \
    --vqa_file dataset/PhysAD_VQA.jsonl \
    --vlm openai --fps 3 --sample_interval 60 \
    --split test
```

**IPAD**

```bash
python pipeline.py analyze /data/IPAD/IPAD_dataset/S04 --dataset ipad \
    -c configs/default.yaml \
    --vqa_file dataset/IPAD_VQA.jsonl \
    --vlm openai --fps 3 --sample_interval 25 \
    --split test
```

**AutoLab / LiquidAD** — dataset and its VQA file are not public ([§3.3](#33-autolab--liquidad-8-pipette-types)):

```bash
python pipeline.py analyze /data/AutoLab/test/abnormal_1 --dataset autolab \
    -c configs/default.yaml \
    --vqa_file /data/AutoLab/autolab.jsonl \
    --dataset_root /data/AutoLab \
    --vlm openai --fps 3 --sample_interval 60 \
    --split test
```

Every flag is documented in the driver itself, along with the parameter
settings used for the reported results:

```bash
python pipeline.py --help
```

Samples whose report already exists are skipped, so an interrupted run resumes where it stopped. `--sample_id_s` / `--sample_id_e` slice the sample list to spread a run across jobs or GPUs.

---

## 6. Outputs

Stage outputs mirror the dataset's directory structure under each root:

```
$STAGE1_ROOT/PhysAD/ball/test/insufficient_gas/0008_mask/0000000.png   # grounding masks
$STAGE2_ROOT/PhysAD/ball/test/insufficient_gas/0008/                   # tubelets + state graph
$STAGE3_ROOT/PhysAD/ball/test/insufficient_gas/0008_report.json        # anomaly report
```

Local scratch (`_custom_dataset/`, `_interm_out/`, `_pred_out/`) is created under the project root and cleaned per sample; `--keep-scratch` retains it. Frames are staged in `$TMPDIR`.

Each report is a structured JSON document:

```json
{
  "video_name": "IPAD-01",
  "anomaly_detected": true,
  "num_anomalies": 1,
  "overall_severity": "high",
  "anomalies": [{
    "anomaly_type": "process_anomaly",
    "anomaly_subtype": "disappearance",
    "severity": "critical",
    "description": "The cardboard box disappeared between frames 190-200 ...",
    "affected_objects": ["3"],
    "start_frame": 190,
    "end_frame": 200,
    "confidence": 0.85,
    "reasoning_trace": {
      "step1_observation": "...", "step2_expectation": "...",
      "step3_comparison":  "...", "step4_causation":   "...",
      "step5_classification": "...", "step6_severity":  "..."
    }
  }]
}
```

`*_report.json` is the only artefact Stage 3 writes; the formatted report also goes to stdout (`-v`).

> **Sanity check:** a healthy report has all six `reasoning_trace` steps populated. An empty `anomalies` list with `"overall_severity": "N/A"` means Stage 3 produced nothing parseable and the fallback stub was written.

---

## 7. Evaluation

### 7.1 Detection metrics

[eval/eval_general.py](eval/eval_general.py) scores a directory of reports against a VQA file:

```bash
python eval/eval_general.py \
    --dataset physad \
    --vqa  dataset/PhysAD_VQA.jsonl \
    --reports $STAGE3_ROOT/PhysAD
```

| `--dataset` | Metrics reported |
|:--|:--|
| `physad` | Video-level Accuracy / Precision / Recall / F1 / AUROC + BERT score |
| `ipad` | Video-level 5 metrics + frame-level Acc / P / R / F1 / AUROC |
| `autolab` | Video-level 5 metrics + frame-level metrics (GT `[start, end]` span expanded per frame) |

`--reports` is searched recursively for `*_report.json`. Reports match VQA entries by normalising the video path into `video_name` (`/…/IPAD_dataset/R01/testing/frames/02` → `R01_testing_frames_02`), so an unexpected `video_name` goes silently unmatched — check the reported entry count.

A frame counts as abnormal if it falls inside any predicted `[start_frame, end_frame]`; AUROC uses the confidence score.

### 7.2 Description quality (Sentence-BERT)

[eval/eval_bert.py](eval/eval_bert.py) measures semantic similarity between the predicted anomaly type/subtype and the ground-truth context, per Phys-AD subset:

```bash
python eval/eval_bert.py \
    --outputs $STAGE3_ROOT/PhysAD \
    --vqa dataset/PhysAD_VQA.jsonl \
    --model sbert          # sbert = all-MiniLM-L6-v2 (default) | bert = bert-base-uncased CLS
```

`--outputs` accepts either a directory of per-sample JSON files or a single JSON list.

---

## 8. Running on Your Own Video

For a single video with no VQA file, run **Stage 2** directly through [quick_run.py](quick_run.py), supplying the first-frame mask yourself:

```bash
python quick_run.py \
    --input_dir  <FRAME_DIR>        \
    --input_mask <FIRST_FRAME.png>  \
    --fps 30 --vlm_model openai   # openai | qwen, same choice as --vlm
```

- `--input_dir`: directory of frames named `0000000.jpg, 0000001.jpg, …`
- `--input_mask`: PNG whose pixel values are object IDs (`0` = background, `1..N` = objects, `255` = ignore)
- `--mask_frame_id`: frame the mask corresponds to, if not frame 0
- `--hint_str`: optional scene hint passed to the VLM

This stops after the state graph. To get an anomaly report, run Stage 3 on the result:

```bash
python TubeletGraph/vlm/prompt_vad.py \
    -c configs/default.yaml -p <FRAME_DIR_NAME> \
    --video_path <FRAME_DIR> --vlm openai \
    --output_dir output/anomaly_reports --detect_anomalies
```

To generate the mask automatically instead of drawing it, call the Stage 1 grounding module directly — [annotate/vlm_mask_grounded.py](annotate/vlm_mask_grounded.py) exposes `SAM3Segmenter`, which turns VLM-produced object phrases into masks.

For a full custom **dataset**, write a VQA JSONL matching [§3.4](#34-vqa-files) and add a `DatasetAdapter` subclass to [pipeline.py](pipeline.py):

- set `kind` — `"video"` for `.mp4` samples, `"sequence"` for frame directories
- implement `unique_stem` and `nvme_rel` for your layout
- register it in the `ADAPTERS` dict

Override `discover`, `grounding_objects` or `resolve_normal_reference` only if your layout needs them; the base class covers the common case.

---

## 9. Repository Map

Files on the O-VAD execution path are marked ★.

```
.
├── pipeline.py            ★ unified 3-stage driver (--dataset physad|ipad|autolab)
├── quick_run.py           ★ Stage 2 driver: frames + first-frame mask → state graph
├── utils.py               ★ shared config / mask / IO helpers
├── annotate/
│   └── vlm_mask_grounded.py   ★ Stage 1: VLM grounding + SAM3 segmentation
├── TubeletGraph/
│   ├── run.py                 ★ Stage 2 orchestrator (spawns the four steps below)
│   ├── entity_segmentation/cropformer.py   ★
│   ├── tubelet/compute_tubelets_sam.py     ★
│   ├── semantic_sim/compute_sim_fcclip.py  ★
│   ├── get_prediction.py                   ★
│   ├── tracker/{__init__,sam2,ours}.py     ★
│   └── vlm/
│       ├── prompt_vlm.py      ★ Stage 2: object state tracking
│       └── prompt_vad.py      ★ Stage 3: reasoning + report generation
├── eval/
│   ├── build_custom_dataset.py ★ called by quick_run.py
│   ├── eval_general.py          detection metrics (video- and frame-level)
│   └── eval_bert.py             Sentence-BERT description scoring
├── configs/default.yaml     ★ models, thresholds, VLM backbone
├── dataset/                   VQA ground-truth JSONL for Phys-AD and IPAD
├── thirdparty/              ★ sam2, sam3, Entity/CropFormer, fc-clip, setup_ckpts.sh
└── run_pipe.slurm             SLURM template
```

Running the pipeline creates `_custom_dataset/`, `_interm_out/`, `_pred_out/` and `splits/custom/` under the project root as transient scratch, all cleaned per sample. Every persistent artefact lands under `STAGE1_ROOT` / `STAGE2_ROOT` / `STAGE3_ROOT` ([§6](#6-outputs)).

---



## 10. Citation

If you find our work useful, please cite:

```bibtex
@article{yuan2026vad,
  title={O-VAD: Industrial Video Anomaly Detection through Object-Centric Tracking and Reasoning},
  author={Yuan, Mei and Long, Qi and Wu, Qifeng and Li, Zhenyang and Zhao, Yizhou and Wang, Lei and Liu, Yang and Xu, Min},
  journal={arXiv preprint arXiv:2607.18142},
  year={2026}
}
```

O-VAD builds on TubeletGraph — please also cite:

```bibtex
@article{sun2025tracking,
  title={Tracking and Understanding Object Transformations},
  author={Sun, Yihong and Yang, Xinyu and Sun, Jennifer J and Hariharan, Bharath},
  journal={Advances in Neural Information Processing Systems},
  year={2025}
}
```

## HanDyVQA SFT preparation

`sft_handyvqa.py` trains dense Qwen3-VL models with full parameters using the
existing `system/instruction/input/history/output` JSONL. Both original and
summary exports are supported. Each question must have four consistent rounds.
Only the current `output` and its chat termination are supervised; system,
images, historical assistant turns, tool observations, and padding are masked.
The assistant generation header is also masked. Frames are ordered images,
matching the previous VAD script, not Qwen's native timestamped video input.

Install `requirements/handyvqa-sft.txt` in a separate environment after choosing
the appropriate PyTorch/CUDA build. Do not alter the distillation worker environments.
This script targets Transformers 4.57.1; GPU training must be checked in the
eventual training environment. API references: [Trainer](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/trainer)
and [Qwen3-VL processor](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_vl/processing_qwen3_vl.py).

First, inspect a dataset without loading any model or ML dependencies:

```bash
python sft_handyvqa.py \
  --train-data outputs/selected_train_full/sft_training_summary.jsonl --check-data
```

Fill these variables for the eventual environment. Empty values below are
intentional placeholders. No GPUs or model paths are inferred from this checkout.

```bash
SFT_MODEL=""          # Local dense Qwen3-VL checkpoint or Hugging Face model ID
SFT_TRAIN_DATA=""     # Frozen four-round training JSONL
SFT_OUTPUT_DIR=""     # New local directory
SFT_GPU_IDS=""        # Example: 0,1
SFT_GPU_COUNT=""      # Example: 2

# Check every actual multimodal batch and loss boundary, without model weights.
python sft_handyvqa.py --model "$SFT_MODEL" \
  --train-data "$SFT_TRAIN_DATA" --dry-run

# Single GPU (run only after filling the variables).
CUDA_VISIBLE_DEVICES="$SFT_GPU_IDS" python sft_handyvqa.py \
  --model "$SFT_MODEL" --train-data "$SFT_TRAIN_DATA" \
  --output-dir "$SFT_OUTPUT_DIR"

# Multiple GPUs; optional --deepspeed /path/to/config.json for parameter sharding.
CUDA_VISIBLE_DEVICES="$SFT_GPU_IDS" torchrun --standalone \
  --nproc_per_node="$SFT_GPU_COUNT" sft_handyvqa.py \
  --model "$SFT_MODEL" --train-data "$SFT_TRAIN_DATA" \
  --output-dir "$SFT_OUTPUT_DIR"
```

Defaults are provisional: BF16, 1 epoch, learning rate `5e-6`, per-device batch
size 1, accumulation 8, at most 16 frames at approximately 2 FPS over the entire
clip, 262144 pixels per image, and 8192 total tokens. Effective batch size is
`batch_size * grad_accum * world_size`. DDP replicates model and optimizer state;
more GPUs do not automatically make full-parameter training fit. Select a
DeepSpeed configuration for your hardware if necessary. BF16 requires suitable
hardware; `--precision fp16` uses FP32 weights with mixed precision.

Frame count and pixel limits are configurable. Inputs are decoded once per
sample and a bounded in-memory frame cache is used per worker/rank. Full and
prefix sequences still require two processor passes to verify their exact
multimodal token boundary. Sequence overflow, failed video decoding, malformed
targets, and inconsistent trajectories fail explicitly; no answer is truncated.
Run `--dry-run --batch-size 2` to also check mixed-length batching. Relative
visual paths resolve against the JSONL directory or `--video-root`. Frame
directories require `--directory-fps` and are sorted by natural filename order.

Use `--eval-data /path/to/distilled_validation.jsonl` for separate per-stage
validation losses. The raw `data/handyvqa/validation.jsonl` is not SFT-ready.
No automatic row split is performed. Input path overlap is rejected, and shared
`question_id`, `video_id`, or `narration_uid` values are rejected when metadata is
present. Legacy five-field exports cannot detect source-video overlap across
differently named clips: check this upstream. Validation loss does not measure
multiple-choice accuracy or end-to-end tool execution; those require a separate
generation evaluator and tool runtime.

Checkpoints include optimizer state and are saved every `--save-steps` plus the
last training step. Resume with `--resume-from-checkpoint "$SFT_OUTPUT_DIR/checkpoint-N"`
and the same dataset, model, visual settings, and output directory. Do not change
the GPU world size if exact continuation is needed. `sft_run.json` records the
initial settings and dataset SHA-256 hashes; visual files must also remain fixed.
Final weights and processor are written to `final/`. Nothing is uploaded to HF.
Use the standard `HF_TOKEN` environment variable if model access requires authentication.

Before a production run, rebuild and freeze the intended accepted-data snapshot:
the existing exported SFT file may predate the latest distillation manifest.
This script validates its input export; it does not regenerate data, audit teacher
evidence quality, or infer which manifest version should be trained.

## Report semantic evaluation with an LLM judge

See [LLM judge implementation and evaluation results](eval/LLM_JUDGE.md) for the
request format, scoring rules, caching behavior, and untrained 8B results.

`eval/llm_judge.py` scores saved report text against the full ground-truth option
contents, using the question and all alternative options. It evaluates every
supplied report, regardless of the selected answer, independently of the training
retry judge. The rubric covers semantic correctness, question-relevant completeness,
option discrimination, missing evidence, and contradictions.

```bash
python eval/llm_judge.py \
  --metadata handyvqa_validation_download/metadata/validation.jsonl \
  --predictions outputs/gpt4o_direct_validation/predictions.jsonl \
  --output outputs/gpt4o_direct_validation/llm_judge.json \
  --model gpt-4.1
```

Set `OPENAI_API_KEY`; optionally set `OVAD_VLM_BASE_URL`, `OPENAI_BASE_URL`, or
`--base-url` for a compatible endpoint. Use `--api responses` for the Responses
API (the default is `chat`). Add `--dry-run` to validate inputs and count option
judgements without making API calls.

Both inputs are JSONL, joined by unique `question_id`. Metadata requires
`question`, `options` (a list of texts), and `answer_idx` (zero-based accepted
indices). Predictions use a string `report`, falling back to `evidence`; select
another field with `--report-field FIELD`. Empty report strings are evaluated;
missing or non-string fields fail validation. The selected answer, confidence,
and private metadata are excluded from judge requests.

Each judge response must contain exactly `score`, `semantic_correctness`,
`information_completeness`, `option_discrimination`, and `reason`. Scores must be
finite numbers in [0, 1] with at most two decimal places. Overall support is judged
directly rather than computed as the mean of diagnostics. When multiple options
are accepted, each is judged separately; the sample uses the highest overall score
and that same judgement's diagnostics. All option judgements are retained.

The output contains per-sample results and mean scores overall and by question
type. Missing predictions are listed and mark the evaluation incomplete; means
cover supplied predictions only. Requests and raw responses are cached beside
the output in `<output_stem>_cache/` (or `--cache-dir`). Unchanged requests reuse
the cache; malformed or truncated responses fail explicitly and remain available
for inspection. API calls have no automatic retries. No scores are fabricated
on failure.

## Acknowledgements

This project builds on [TubeletGraph](https://github.com/YihongSun/TubeletGraph), [SAM 2](https://github.com/facebookresearch/sam2), [SAM 3](https://github.com/facebookresearch/sam3), [CropFormer / Entity](https://github.com/qqlu/Entity), [FC-CLIP](https://github.com/bytedance/fc-clip), and [detectron2](https://github.com/facebookresearch/detectron2). We thank the authors for releasing their code.
