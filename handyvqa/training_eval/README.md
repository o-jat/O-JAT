# SFT + RL training and evaluation transfer

Collected **2026-11-20 America/Chicago / 2026-11-21 UTC** from the deployed
`/work/nvme/bgiv/ziyir2/handy-run/rl-4b2b-queue-20261116` campaign.
This supersedes the November 10 code archives for this workflow.
The collection matched **all 479 deployed source manifest entries**, and every
collected source file was checked again for changes during collection. Before
packaging, embedded API credentials were removed from two legacy `run_pipe.slurm`
scripts; these now read `OPENAI_API_KEY` from the environment. The other 477
deployed entries are unchanged. `provenance/transfer-edits.json` records the edits;
`source-files.json` keeps both original and packaged hashes for those two files.
See `provenance/collection.json` and `provenance/source-files.json` for exact
source paths, timestamps, sizes, SHA256 values, and the deployed manifest hash.

## 1. What is included

| Path | Purpose |
|---|---|
| `source/handy-run/rl-4b2b-queue-20261116/training-code/` | Current SFT and GRPO training package, DeepSpeed configs, scripts, CPU tests |
| `source/handy-run/rl-4b2b-queue-20261116/code/` | Deployed policy inference, rollout, tool workers, scoring, prompts |
| `source/handy-run/rl-4b2b-queue-20261116/tool-repo/` | TubeletGraph and task tools used by evaluation |
| Campaign top-level Python files | Allocation supervisor, training recovery, batch engine, persistent policy/tool servers, category/ID selection |
| Campaign `config/` and `data/` | Hardware tool configs, visual settings, 503-question annotations/prompts/labels |
| `source/handy-run/data/rl-resume70/train.jsonl` | Actual training manifest used by the deployed SFT/RL pipeline |
| `source/handy-run/ovad-evaluation/thirdparty/` | Detectron2, SAM2, SAM3, FC-CLIP, Entity/CropFormer source and licenses; native binaries excluded |
| `provenance/installed-{training,policy,tools}.txt` | Installed package versions read from environment metadata |
| `provenance/models/`, `provenance/model-metadata/` | Model origin records and tokenizer/config metadata; no weights |
| `scripts/prepare_transfer.py` | Create a fresh working tree and relocate paths; CPU only |
| `scripts/make_eval_plan.py` | Create a separate 503-question evaluation plan; CPU only |
| `SHA256SUMS`, `VALIDATION.json` | Bundle integrity and checks performed during preparation |

The training and evaluation `gu_sft` trees are intentionally separate: they are
the independently deployed versions. Use `training-code` for training and `code`
for evaluation. Do not merge them by filename or replace one with the other.

Included updates cover complete-checkpoint validation, checkpoint retention and
recovery, training progress publication, shared tool scheduling and policy
workers, and the latest H200 assignment/credit-saving controller changes.
Historical `.slurm`/`.sbatch` launchers and deployment JSON files retain their
original cluster settings for reference. They are not ready-to-submit templates
for a different cluster.

**Not included:** model weights, video files, virtual environments, compiled CUDA
extensions, optimizer checkpoints, live results, process state, locks, and caches.
This is a code/configuration handoff, not a live campaign resume image.
The older standalone OVAD application is not fully repackaged; its top-level
support files are included only where used by this pipeline.

## 2. Transfer and verify

Transfer the `.tar.gz` and its `.tar.gz.sha256` sibling from this bundle's parent
directory. Example from the destination machine, replacing the host and timestamp:

```bash
rsync -avP ziyir2@SOURCE_HOST:/u/ziyir2/transfer/sft-rl-training-eval-TIMESTAMP.tar.gz ./
rsync -avP ziyir2@SOURCE_HOST:/u/ziyir2/transfer/sft-rl-training-eval-TIMESTAMP.tar.gz.sha256 ./
sha256sum -c sft-rl-training-eval-TIMESTAMP.tar.gz.sha256
tar -xzf sft-rl-training-eval-TIMESTAMP.tar.gz
cd sft-rl-training-eval-TIMESTAMP
sha256sum -c SHA256SUMS
```

Keep this extracted bundle unchanged. Create a distinct working copy:

```bash
export BUNDLE="$PWD"
export HANDY_ROOT=/absolute/path/to/new-handy-run
python3 "$BUNDLE/scripts/prepare_transfer.py" --destination "$HANDY_ROOT"
export CAMPAIGN="$HANDY_ROOT/rl-4b2b-queue-20261116"
```

The destination must not already exist. The helper copies sources, relocates the
original run-root and video paths, restores internal third-party links, updates
the evaluation annotation checksums, and prepares a standalone RL launcher.
It records its changes in `transfer-relocation.json`. It does not install packages,
copy large assets, launch a worker, submit a job, or connect to the old campaign.

Original `source-sha256.json`/`external-sha256.json` are historical deployment
records. They no longer validate a relocated tree, and the old dispatcher will
reject it. See section 9 before using the multi-job controller.

## 3. Assets to supply separately

### Videos

`provenance/media-files.json` gives every distinct source video and its destination
relative to `HANDY_ROOT`. Training videos go to `media/train/<category>/<file>`;
evaluation videos go to `media/eval/<category>/<file>`. The relocation helper has
already rewritten the JSONL inputs to these destinations. Copy videos according
to this mapping, preserving bytes. Do not change `video_sha256` to hide a mismatch.
The existing `handy-supplement-20261110.tar.gz` is a possible source for training
videos, but is not part of this archive.

The training manifest contains **3,000 rows / 750 four-turn trajectories**.
The historical original 4B SFT validation split is not packaged. The current
pipeline uses the supplied one-epoch training recipe; do not invent a split and
claim it reproduces that training.

### Models

| Destination or setting | Required asset |
|---|---|
| `models/Qwen3-VL-2B-Instruct/` | Base model for the deployed 2B SFT recipe |
| `models/Qwen3-VL-32B-Instruct/` | Full general model for Stage 1/3 and the RL judge |
| `models/Qwen3-VL-32B-stage2-SFT-merged/` | Full merged specialist for Stage 2; an adapter alone is insufficient |
| `models/handy-4b-full-rl-8c0e650b27f5/` | Deployed 4B RL policy, if evaluating that policy |
| `CAMPAIGN/training/sft/final/` | SFT output, or separately copied full SFT model for starting RL |
| `CAMPAIGN/training/rl/final/` | RL output, or separately copied full 2B RL model for evaluation |
| Any complete model directory passed to `--model` | SFT/RL policy to evaluate with the same fixed tool pipeline |
| `models/tools/sam3.pt` | SAM3 checkpoint |
| `models/tools/sam2.1_hiera_large.pt` | SAM2.1 large checkpoint |
| `models/tools/CropFormer_hornet_3x_03823a.pth` | CropFormer checkpoint |
| `models/tools/fcclip_cocopan.pth` | FC-CLIP checkpoint |
| `models/tools/open_clip_model.safetensors` | CLIP checkpoint |

Copy complete model directories, including tokenizer, processor, chat template,
config, index and every weight shard. Provenance records identify the 4B deployed
policy as `Joshkn/handy-4b-sft` at
`8c0e650b27f569554e2ccbf2ba99a20d861ece73` despite the repository's SFT name;
preserve the recorded revision and do not infer training stage from its name.
The 8B RL source record is `Joshkn/Handyvqa-Qwen-8B-RL` at
`baac522718c3a1a60def69aeca4efd330b8030fc`. Stage 2 adapter provenance identifies
`QiLong26/Qwen3-VL-32B-stage2-SFT-adapter` at
`6f6206bbc35dfec1299835ea8e7fe30a1e641119`.
These are captured local provenance records, not newly verified Hub downloads.

If merging Stage 2 again, use
`training-code/scripts/merge_stage2_adapter.py --help` and its
`requirements-merge.txt`. `merge-stage2-streaming.py` is the original cluster
helper and still needs its adapter-source path reviewed. Prefer transferring the
existing merged model plus its `merge-provenance.json` for exact reproduction.

## 4. Python and native dependencies

Use Linux, Python **3.11**, NVIDIA GPUs and a compatible CUDA toolkit/compiler.
The captured training stack uses torch **2.8.0+cu126**, torchvision **0.23.0+cu126**,
transformers **4.57.1**, accelerate **1.11.0**, DeepSpeed **0.18.2**, TRL **0.24.0**,
and qwen-vl-utils **0.0.14**. Tool dependencies use NumPy **1.26.4**, whereas
training/policy use **2.2.6**: keep these environments separate.

```bash
python3.11 -m venv "$HANDY_ROOT/rl-4b/.venv"
python3.11 -m venv "$HANDY_ROOT/ovad-evaluation/.venv-policy"
python3.11 -m venv "$HANDY_ROOT/ovad-evaluation/.venv-tools"
export TRAIN_PY="$HANDY_ROOT/rl-4b/.venv/bin/python"
export POLICY_PY="$HANDY_ROOT/ovad-evaluation/.venv-policy/bin/python"
export TOOLS_PY="$HANDY_ROOT/ovad-evaluation/.venv-tools/bin/python"

"$TRAIN_PY" -m pip install -r "$CAMPAIGN/training-code/requirements-rl.txt"
"$POLICY_PY" -m pip install -r "$HANDY_ROOT/ovad-evaluation/requirements-policy.txt"
"$TOOLS_PY" -m pip install -r "$HANDY_ROOT/ovad-evaluation/requirements-tools.txt"
"$TOOLS_PY" -m pip install qwen-vl-utils==0.0.14
```

Install the matching CUDA torch wheel if your package index resolves a different
build. Compare installed packages against `provenance/installed-*.txt`; those
files are an environment inventory, not portable lockfiles (native/editable
packages need local builds). Install ffmpeg and make it available on `PATH`.
Set `CUDA_HOME`, `CC`, `CXX`, and `TORCH_CUDA_ARCH_LIST` for your machine.
The archived `env.sh` contains Delta-specific compiler, CUDA and ffmpeg paths;
do not source it unchanged on another machine.

Build the native tool extensions on the destination using its CUDA toolkit:

```bash
export FORCE_CUDA=1 SAM2_BUILD_ALLOW_ERRORS=0
for vendor in detectron2 sam2 sam3; do
  "$TOOLS_PY" -m pip install --no-build-isolation --no-deps -e \
    "$HANDY_ROOT/ovad-evaluation/thirdparty/$vendor"
done
"$TOOLS_PY" -m pip install --no-build-isolation --no-deps \
  "$HANDY_ROOT/ovad-evaluation/thirdparty/Entity/Entityv2/CropFormer/mask2former/modeling/pixel_decoder/ops"
```

Some vendored packages may require additional build dependencies; use the
captured tools inventory to resolve them. The archive does not contain prebuilt
`.so` files. Installation and GPU execution on the receiving machine have not
been validated by this packaging task.

## 5. SFT training

Run from `training-code`, with two allocated policy GPUs and full model/data assets.
The command below is the deployed `train_pipeline.sft_command` recipe:

```bash
cd "$CAMPAIGN/training-code"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
# CUDA_VISIBLE_DEVICES must name the two policy GPUs assigned to this job.
"$TRAIN_PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
  --max-restarts=0 -m gu_sft.train \
  --train-data "$HANDY_ROOT/data/rl-resume70/train.jsonl" \
  --model "$HANDY_ROOT/models/Qwen3-VL-2B-Instruct" \
  --output-dir "$CAMPAIGN/training/sft" \
  --deepspeed "$CAMPAIGN/training-code/configs/deepspeed/zero3-cpu-optimizer.json" \
  --epochs 1 --batch-size 1 --grad-accum 8 --learning-rate 5e-6 \
  --vision-preprocessing vad --sample-interval 10 --max-image-size 512 \
  --precision bf16 --attention sdpa --save-steps 20 --logging-steps 1 \
  --workers 0 --save-total-limit 2
```

Expected artifacts include `training-progress.json`, complete `checkpoint-*`
directories, and the completed `final/` model. Resume only from a complete
checkpoint with `--resume-from-checkpoint /path/to/checkpoint-N`.
The allocation controller adds deadline-aware checkpointing and readiness markers;
the direct CLI above does not publish the controller's `sft-ready.json` marker.
`training/stage2_sft.py` and `training/sft_VAD_updated.py` are also included for
their separate recipes; they are not the entry point of the deployed 2B policy SFT.

## 6. RL training

The generated `standalone-rl/config.json` points to the relocated data and SFT
output. Review it and set `policy_gpus` to two allocated GPU tokens and `judge_gpu`
to a distinct GPU. This wrapper is appropriate when the full BF16 32B judge fits
on one dedicated GPU, such as an H200. The deployed `train_pipeline.py` supports
sharding the judge across two A40/A100 GPUs while retaining two policy ranks.

```bash
"$TRAIN_PY" "$HANDY_ROOT/standalone-rl/training_recipe.py" \
  --config "$HANDY_ROOT/standalone-rl/config.json"
```

The wrapper starts the judge, waits for its process-specific readiness, launches
two torchrun policy ranks, and cleans up its judge on exit. It runs in offline
mode, so all model assets must already be local. For a valid complete optimizer
checkpoint, add `--resume` (or set the JSON boolean `resume` to true).
Do not resume using a `final/` weights export: it lacks the optimizer/RNG state.
The wrapper's output directory must be empty for a fresh run.

Preserved RL settings from `training_recipe.py`:

| Setting | Value |
|---|---|
| Algorithm / loss | GRPO / `grpo` |
| Sampling | `max_samples=938`, stratified, answer fraction 0.8 |
| Epochs / batch / accumulation | 1 / 1 per device / 32 |
| Generations / steps per generation / iterations | 8 / 4 / 1 |
| Learning rate / warmup | 1e-6 / 0.03, constant with warmup |
| Epsilon / beta | 0.2 / 0.01 |
| Reward | `paper_judge`, tool alpha1=0.4, alpha2=0.3 |
| Tool SFT coefficient | 0 |
| Vision encoder | Unfrozen |
| Completion tokens | 1024 |
| Optimizer / DeepSpeed | AdamW / ZeRO-2 CPU optimizer offload |
| Save / logging interval | 10 / 1 steps |

The judge evaluates final-answer reports against the supplied correct option;
it does not judge tool turns. Preserve `gu_sft/rl_paper_rewards.py` and
`gu_sft/rl_judge.py` when comparing results. Review training progress and complete
checkpoints, not just process exit codes. Logs for the standalone wrapper are
beside the output directory under `<output-name>-launcher-logs/`.

## 7. Evaluate SFT or RL policies

The packaged dataset is **503 single-answer validation questions** (`dataset_split=val`),
not the official full test set. `test_prompts.jsonl` is the inference input;
`labels.json` is scoring-only. Preserve question IDs, options, system/instruction
text, and the original split. The same evaluation worker can receive a complete
SFT or RL policy path; both use the fixed general Stage 1/3 and specialist Stage 2
tool configuration in this example.

For a new independent run, `make_eval_plan.py` prepares all 503 IDs for a single
policy worker, in cohorts of five, using stage-swapped tools. It uses the current
production `gpu_worker.py`. It does not reproduce the old campaign's multi-job
scheduling, two-policy-worker placement, or throughput. Use distinct GPUs with
enough room for the BF16 32B tools; the simplest example is one policy H200 plus
one dedicated tool H200. Multi-GPU tool groups can be passed as comma-separated
CUDA tokens. Never reuse this plan concurrently.

First verify all configured assets in `config/tools-h200-rl.json` exist. Then,
inside a valid Slurm GPU allocation (the unchanged tool server requires the real
`SLURM_JOB_ID` and validates local process/allocation identity):

```bash
export POLICY_GPU=0 TOOL_GPUS=1  # replace with this allocation's actual GPU tokens
export POLICY_MODEL="$CAMPAIGN/training/rl/final"  # or training/sft/final
export EVAL_RUN="$HANDY_ROOT/evaluations/2b-rl-run1"
python3 "$BUNDLE/scripts/make_eval_plan.py" \
  --root "$HANDY_ROOT" --model "$POLICY_MODEL" --label 2b-rl \
  --run "$EVAL_RUN" --policy-gpu "$POLICY_GPU" --tool-gpus "$TOOL_GPUS"
cd "$CAMPAIGN"
PYTHONPATH="$CAMPAIGN/code" CUDA_VISIBLE_DEVICES="$POLICY_GPU" \
  "$POLICY_PY" gpu_worker.py --plan "$EVAL_RUN/plan.json"
```

Use a new `--run` path for each run. This helper intentionally has no automatic
resume/retry selection: interrupted evaluation needs an explicit reconciliation
of already committed IDs before creating a disjoint remainder plan. The existing
campaign controller implements this for multi-job operation (section 9).
Outside Slurm, the unchanged server requires an allocation-identity adaptation;
do not invent a job ID to bypass that contract.

Preserved evaluation settings: 8 turns, 4096 output tokens, 3600 seconds active
question budget, 1800 seconds active tracking budget, tracking change limit 3000,
tracking stride 5, state-change interval 4, grounding interval 10, and five initial
plus five additional Stage 1 scan frames. Scheduling waits are excluded from the
active question clock in the batch engine. Visual preprocessing uses VAD,
interval 10, image size 512; see `config/vision.json` for all settings.

Results are committed to `EVAL_RUN/records/<question_id>.json` and
`EVAL_RUN/output/records/`; the latter is the batch's audit copy.
`output/run.json`, `output/attempts/`, worker status and model logs preserve
execution evidence. A committed record can represent failure; it is not
necessarily a valid or correct answer.

For scoring, combine the shared record directory into predictions, then run the
packaged scorer. Use a fresh output filename:

```bash
"$POLICY_PY" - "$EVAL_RUN" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
rows = [json.loads(p.read_text()) for p in sorted((root/'records').glob('*.json'))]
with (root/'predictions.jsonl').open('x') as stream:
    for row in rows:
        stream.write(json.dumps(row, ensure_ascii=False)+'\n')
PY
PYTHONPATH="$CAMPAIGN/code" "$POLICY_PY" -m gu_sft.evaluate_test \
  --test-dir "$CAMPAIGN/data" --predictions "$EVAL_RUN/predictions.jsonl" \
  --output "$EVAL_RUN/metrics.json" --context tool_rollout
```

Scoring checks question/video/prompt identity and duplicate/unknown IDs. Accuracy
uses all retained questions as the denominator; missing, invalid and failed
answers count as incorrect. Report coverage and failures alongside accuracy.
The generic `gu_sft.rollout` CLI has separate GPU-preflight requirements and
rejects `--skip-preflight`; the current campaign runs through `gpu_worker.py`.

## 8. CPU checks and validation limits

`VALIDATION.json` records checks performed on this bundle. They cover source hash
agreement, Python/shell syntax, dataset structure, relocation, and selected
existing CPU regression tests. The bundle has not been GPU-trained or evaluated
as part of packaging. No environment was installed and no live worker was changed.

After installing dependencies, run relevant checks locally on CPU. Submitted
jobs should run the requested production training/evaluation only; do not add
synthetic scores or test inference to those jobs. Source `AGENTS.md` requirements
are preserved in `training-code/AGENTS.md`.

Common migration failures:

- `FileNotFoundError` for videos/models: finish the external asset mapping; editing
  the JSONL path alone does not move media.
- Missing `MultiScaleDeformableAttention`/SAM/Detectron2 imports: rebuild the native
  extensions for the destination's CUDA/toolchain and use the tools environment.
- Stage 2 missing full weights: supply the merged specialist, not only its adapter.
- Source/checksum mismatch: distinguish the immutable archive from the relocated
  working copy; regenerate a new deployment identity if deploying controllers.
- Incomplete RL resume: transfer all optimizer shards, RNG state, trainer state,
  checkpoint-completion metadata and run manifests, or start fresh from SFT.
- Judge/tool OOM: preserve two policy ranks and allocate sufficient distinct GPU
  capacity for the full BF16 32B model; do not silently change quantization/rewards.

## 9. Multi-job scheduler handoff

The entire current campaign controller is included for an informed migration,
including `dispatch.py`, `allocation_supervisor.py`, `eval_runtime.py`,
`shared_stage.py`, `stage_parallel.py`, `category_selection.py`, and training
recovery helpers. Its old deployment is tied to specific Slurm jobs, model
identities, category assignments, absolute hashes, readiness markers, and locks.

Before using it on another cluster, create a fresh campaign deployment with new
job IDs/ownership, correct account/partition/GPU topology, new data/model paths,
new source/external hashes, and fresh lock/state directories. Remove or replace
old notification thread IDs, Codex CLI paths, assignment request paths and old
training handoff job IDs. Supply real final-model readiness evidence if skipping
training. The original H200 reservation launchers reference the old workload
files and are archival support, not standalone submission scripts.

The independent commands above let the recipient train and evaluate without
replaying those old controller actions. Any multi-job redeployment is a separate
integration step and must reconcile results/sample assignments if continuing an
existing run.
