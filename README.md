# O-JAT: Object-centric Reasoning-Action-Observation Joint Agentic Training for Video Understanding

[Project webpage](https://o-jat.github.io/) · [Paper](http://arxiv.org/abs/2612.06478)

An agentic video understanding system for PhysAD anomaly detection and HandyVQA question answering, with a light-weight orchestrator and a tool space containing `segment`, `narrate`, and `track`. The system is trained through reasoning-action-observation joint agentic training: tool enhancement, orchestrator enhancement, and orchestrator RL.

Clone the repository with [Git LFS](https://git-lfs.com/) to download the supplied training corpus:

```bash
git lfs install
git clone https://github.com/o-jat/O-JAT.git
cd O-JAT
```

Run the commands from this directory. Complete environment setup before downloading data.

## Phys-AD

### Environment setup

```bash
conda create -n ojat python=3.10 -y
conda activate ojat
conda install -c conda-forge ffmpeg unzip -y
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install 'git+https://github.com/facebookresearch/sam3.git@2ec3c0711a9719ac324388adc662e471f8fe2168'
hf auth login
```

Request access to [SAM3 weights](https://huggingface.co/facebook/sam3). Weights download automatically; alternatively set `SAM3_CHECKPOINT=/path/to/sam3.pt`. Inference loads the 8B orchestrator, the 32B tool model and its LoRA adapter, and SAM3 on the visible CUDA devices. Set `CUDA_VISIBLE_DEVICES` for your allocation. Third-party source and weights are installed separately.

### Data preparation

Download [PhysAD](https://huggingface.co/datasets/guoliz/Phys-AD) and extract all archives:

```bash
hf download guoliz/Phys-AD --repo-type dataset --local-dir data/downloads/physad
mkdir -p data/Phys-AD
for archive in data/downloads/physad/*.zip; do unzip -oq "$archive" -d data/Phys-AD; done
python prepare_physad.py --root data/Phys-AD
```

`--root` must contain category directories, for example `gear/train/0000.mp4`; point it at the extracted category root if the archives add a parent directory. The recorded lists in `splits/` reproduce 5,000 train, 1,276 test, and 150 held-out object videos. Use the recorded split, including when a training video lives under a dataset `test/` directory. The supplied `data/PhysAD_VQA.jsonl` preserves our split and evaluation annotations. The command rebases it and the supplied SFT corpus to your local video paths.

### Quick test

Run one PhysAD test video with the released Hugging Face checkpoints:

```bash
python evaluate.py --quick --output outputs/quick
```

The defaults are [trained orchestrator](https://huggingface.co/QiLong26/Qwen3-VL-8B-VQA-SFT-RL-v3), [track adapter](https://huggingface.co/QiLong26/Qwen3-VL-32B-stage2-SFT-adapter), and `Qwen/Qwen3-VL-32B-Instruct` for the base tool model. `segment` and `narrate` use the base model; the adapter is enabled only for state-change extraction. Reports, conversations, and metrics are written under the output directory. Use a fresh output directory for each run. Checkpoint calls are normalized to the current tool names at the model boundary.

### Full test

Run all 1,276 PhysAD test videos:

```bash
python evaluate.py --output outputs/full
```

Each sample has at most four tool calls followed by an answer-only fifth round. Invalid or missing final answers are counted as failures. Override `--orchestrator-model-id` and `--track-adapter` to evaluate your own checkpoints.

### Training preparation

The supplied prompts and tool calls use `segment`, `narrate`, and `track`. `data/PhysAD_VQA_sft.jsonl` contains 19,812 interaction rows from 4,953 training videos. Dataset preparation above updates its video paths. Build the specialist rows and set your output repositories:

```bash
python build_tool_enhance_data.py -i data/PhysAD_VQA_sft.jsonl -o data/PhysAD_tool_enhance.jsonl
export HF_NAMESPACE=your-hf-username
export HF_TOKEN=your-write-token
```

### Tool enhancement

```bash
python tool_enhance.py --data_path data/PhysAD_tool_enhance.jsonl \
  --hf_repo "$HF_NAMESPACE/ojat-track" --adapter_repo "$HF_NAMESPACE/ojat-track-adapter" \
  --output_dir checkpoints/track --epochs 2 --batch_size 1 --grad_accum 8 \
  --learning_rate 1e-4 --max_frames 8 --max_image_size 512 --max_seq_len 16384 --no_merge
```

### Orchestrator enhancement

```bash
python orchestrator_enhance.py --data_path data/PhysAD_VQA_sft.jsonl \
  --hf_repo "$HF_NAMESPACE/ojat-sft" --hf_token "$HF_TOKEN" \
  --output_dir checkpoints/orchestrator_enhance --epochs 3 --batch_size 1 --grad_accum 8 \
  --learning_rate 5e-6 --sample_interval 25 --max_image_size 512 --save_steps 200
```

### Orchestrator RL

```bash
python orchestrator_rl.py --input data/PhysAD_VQA_sft.jsonl --vqa_path data/PhysAD_VQA.jsonl \
  --model_id "$HF_NAMESPACE/ojat-sft" --hf_repo "$HF_NAMESPACE/ojat-rl" \
  --output_dir checkpoints/orchestrator_rl --max_samples 900 --sample_strategy stratified \
  --answer_frac 0.7 --answer_abnormal_frac 0.5 --anomaly_scorer hybrid \
  --epochs 2 --batch_size 1 --grad_accum 32 --num_generations 8 --steps_per_generation 8 \
  --max_completion_length 3072 --learning_rate 5e-6 --warmup_ratio 0.03 \
  --lr_scheduler_type cosine --optim adamw_bnb_8bit --save_steps 25
```

The released recipe uses teacher tool histories. To train with deployment-generated histories instead, regenerate all three tools on training videos and merge their outputs before RL:

```bash
python prep_physad_frames.py --vqa data/PhysAD_VQA.jsonl --split train --per_class 0 \
  --out_root outputs/train_frames --out_jsonl data/PhysAD_train_frames.jsonl
python build_orchestrator_rl_data.py --mode gen --frames_jsonl data/PhysAD_train_frames.jsonl \
  --adapter "$HF_NAMESPACE/ojat-track-adapter" --tool_cache off
python build_orchestrator_rl_data.py --mode merge --input data/PhysAD_VQA_sft.jsonl \
  --output data/PhysAD_rl.jsonl --subset data/PhysAD_VQA.jsonl --split_tag train --min_coverage 1
```

Use `--input data/PhysAD_rl.jsonl` in the RL command. Labels belong only in teacher supervision and reward computation; tool regeneration receives frames and detected objects.

### Optional enhancement-data rebuild

To rebuild from raw PhysAD annotations, first provide the teacher object annotations and reports:

```text
data/teacher/segment/PhysAD/<category>/<video-relative-stem>_mask/obj.json
data/teacher/orchestrator/PhysAD/<category>/<video-relative-stem>_report.json
```

For example, `gear/test/crack/0007.mp4` maps to `PhysAD/gear/test/crack/0007_report.json`. Reports contain `narration`, `state_changes`, `identified_events`, `reasoning_trace`, `anomalies`, `overall_confidence`, and `summary`; `obj.json` contains the segmented object list. Teacher reports are intermediate inputs, not part of the raw dataset download. Rebuild the four-round corpus with:

```bash
SEGMENT_ROOT=data/teacher/segment ORCHESTRATOR_ROOT=data/teacher/orchestrator \
  python build_orchestrator_enhance_data.py -i data/PhysAD_VQA.jsonl -o data/PhysAD_VQA_sft_rebuilt.jsonl
```

Skip this step when using the supplied SFT corpus.

### CPU checks

```bash
python -B smoke_test.py
```

These CPU tests exercise imports, training argument compatibility, video decoding, split integrity, data builders, completion loss masks, tool-cache isolation, agent stopping/failure handling, and rewards using synthetic inputs. They do not load model weights or verify CUDA inference/training.

## HandyVQA

### Environment setup

```bash
cd handyvqa
export REPO="$PWD"
export BUNDLE="$REPO/training_eval"
python3.11 -m venv .workers/sam3
python3.11 -m venv .workers/tubelet
.workers/sam3/bin/pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
  -r requirements/ovad-sam3.in openai pyyaml omegaconf scipy matplotlib tqdm imageio mediapy
.workers/tubelet/bin/pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
  -r requirements/ovad-tubelet.in openai
.workers/sam3/bin/pip install --no-build-isolation --no-deps -e thirdparty/sam3
.workers/tubelet/bin/pip install --no-build-isolation --no-deps -e thirdparty/detectron2
.workers/tubelet/bin/pip install --no-build-isolation --no-deps -e thirdparty/sam2
.workers/tubelet/bin/pip install --no-build-isolation --no-deps \
  thirdparty/Entity/Entityv2/CropFormer/mask2former/modeling/pixel_decoder/ops
export TEACHER_PY="$REPO/.workers/sam3/bin/python"
cp .env.example .env
# Fill TEACHER_API_KEY, TEACHER_MODEL and TEACHER_BASE_URL in .env.
"$TEACHER_PY" scripts/configure_distillation.py
```

Install FFmpeg with libx264 on `PATH`. Set `CUDA_HOME`, `CC`, `CXX`, and `TORCH_CUDA_ARCH_LIST` for your destination before building native extensions. Supply `_ckpts/sam3.pt`, `_ckpts/sam2.1_hiera_large.pt`, `_ckpts/CropFormer_hornet_3x_03823a.pth`, `_ckpts/fcclip_cocopan.pth`, and `_ckpts/convnext_large_d_320.pt`. Review their paths, the two worker Python paths, and GPU assignments in generated `configs/handyvqa.local.yaml`. The default assigns segmentation to GPU 0 and tracking to GPU 1. Choose `responses` or `chat` with `distillation.api`.

The `.in` requirements describe installable worker dependencies. `.resolved.txt` files and `training_eval/provenance/installed-*.txt` capture historical environments, including machine-specific editable paths. Keep workers separate because their NumPy requirements differ; do not combine the generic `handyvqa/requirements.txt` with the SAM3 requirements.

### Data preparation

The repository supplies `data/annotations/{train,selected_train,validation}.jsonl`; provide Ego4D RGB source videos separately as `<video_uid>.mp4`.

```bash
export EGO4D_ROOT=/absolute/path/to/full_scale
"$TEACHER_PY" clip_ego4d.py --questions data/annotations/selected_train.jsonl \
  --source-root "$EGO4D_ROOT" --output data/clipped_train --dry-run
"$TEACHER_PY" clip_ego4d.py --questions data/annotations/selected_train.jsonl \
  --source-root "$EGO4D_ROOT" --output data/clipped_train
```

The selected training set has 750 questions across state, process, location, and parts. Clips cover `[time−2.5s, time+2.5s]`, clamped to source boundaries, at 480p/30 FPS H.264 without audio. Preparation verifies decoding and records clip boundaries and source/clip SHA256 hashes. Repeating the command verifies and reuses completed clips. Choose a new output directory if settings or annotations change. For existing clips, pass the corresponding question manifest and `--video-root` to distillation instead.

### Quick test and enhancement

```bash
bash run_handyvqa.sh -c configs/handyvqa.local.yaml \
  --questions data/clipped_train/questions.jsonl --output outputs/teacher_pilot --preflight
bash run_handyvqa.sh -c configs/handyvqa.local.yaml \
  --questions data/clipped_train/questions.jsonl --output outputs/teacher_pilot --limit 5 --verbose
```

Preflight makes no API calls. The second command executes paid teacher calls and local visual tools. For the full selected training set, use a fresh directory and omit `--limit`:

```bash
bash run_handyvqa.sh -c configs/handyvqa.local.yaml \
  --questions data/clipped_train/questions.jsonl --output outputs/teacher_train --verbose
"$TEACHER_PY" build_orchestrator_enhance_data.py \
  -i outputs/teacher_train/build_input.jsonl -o outputs/teacher_train/orchestrator_enhance.jsonl \
  --template-mode varied --seed 42
export SFT_DATA="$REPO/outputs/teacher_train/orchestrator_enhance.jsonl"
```

Repeat the same distillation command to resume. Teacher supervision may use answer labels and corrections.

### Tool enhancement

The training and evaluation packages are independently deployed `gu_sft` versions: `training-code/` trains policies; `code/` evaluates them. Create a new working copy with local paths and normalized legacy prompts/trajectories:

```bash
(cd "$BUNDLE" && sha256sum --quiet -c SHA256SUMS)
export HANDY_ROOT="$REPO/workspace/handy-run"
"$TEACHER_PY" "$BUNDLE/scripts/prepare_transfer.py" --destination "$HANDY_ROOT"
export CAMPAIGN="$HANDY_ROOT/rl-4b2b-queue-20261116"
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
export FORCE_CUDA=1 SAM2_BUILD_ALLOW_ERRORS=0
for vendor in detectron2 sam2 sam3; do
  "$TOOLS_PY" -m pip install --no-build-isolation --no-deps -e \
    "$HANDY_ROOT/ovad-evaluation/thirdparty/$vendor"
done
"$TOOLS_PY" -m pip install --no-build-isolation --no-deps \
  "$HANDY_ROOT/ovad-evaluation/thirdparty/Entity/Entityv2/CropFormer/mask2former/modeling/pixel_decoder/ops"
```

`HANDY_ROOT` must not exist beforehand. The captured training stack uses torch 2.8.0+cu126, torchvision 0.23.0+cu126, transformers 4.57.1, accelerate 1.11.0, DeepSpeed 0.18.2, TRL 0.24.0, and qwen-vl-utils 0.0.14. Install the matching CUDA wheels if your package index chooses another build. Tools use NumPy 1.26.4; training/policy use 2.2.6. Review historical cluster launchers before adapting them; do not source the old machine-specific `env.sh` unchanged.

Supply complete model directories (tokenizer, processor, config, chat template, and all weight shards):

| Destination under `HANDY_ROOT` | Asset |
|---|---|
| `models/Qwen3-VL-2B-Instruct/` | Base orchestrator for the supplied enhancement recipe |
| `models/Qwen3-VL-32B-Instruct/` | General model for segmentation/narration, state summarization, and the separate RL judge |
| `models/Qwen3-VL-32B-stage2-SFT-merged/` | Enhanced `track` specialist; evaluation requires merged weights |
| `models/tools/` | `sam3.pt`, `sam2.1_hiera_large.pt`, `CropFormer_hornet_3x_03823a.pth`, `fcclip_cocopan.pth`, `open_clip_model.safetensors` |
| `CAMPAIGN/training/sft/final/` or `CAMPAIGN/training/rl/final/` | Complete trained orchestrator to resume from weights or evaluate |

The specialist adapter is `QiLong26/Qwen3-VL-32B-stage2-SFT-adapter`, recorded revision `6f6206bbc35dfec1299835ea8e7fe30a1e641119`. Supply the existing merged specialist or merge the adapter:

```bash
"$TRAIN_PY" -m pip install -r "$CAMPAIGN/training-code/scripts/requirements-merge.txt"
"$TRAIN_PY" "$CAMPAIGN/training-code/scripts/merge_track_adapter.py" \
  --base "$HANDY_ROOT/models/Qwen3-VL-32B-Instruct" \
  --adapter QiLong26/Qwen3-VL-32B-stage2-SFT-adapter --allow-download \
  --output "$HANDY_ROOT/models/Qwen3-VL-32B-stage2-SFT-merged"
```

### Orchestrator enhancement

Use two allocated policy GPUs. Newly synthesized five-field JSONL is accepted directly:

```bash
cd "$CAMPAIGN/training-code"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
"$TRAIN_PY" -m gu_sft.orchestrator_enhance --train-data "$SFT_DATA" \
  --check-data --skip-media-check
CUDA_VISIBLE_DEVICES=0,1 "$TRAIN_PY" -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node=2 --max-restarts=0 -m gu_sft.orchestrator_enhance \
  --train-data "$SFT_DATA" --model "$HANDY_ROOT/models/Qwen3-VL-2B-Instruct" \
  --output-dir "$CAMPAIGN/training/sft" \
  --deepspeed configs/deepspeed/zero3-cpu-optimizer.json \
  --epochs 1 --batch-size 1 --grad-accum 8 --learning-rate 5e-6 \
  --vision-preprocessing vad --sample-interval 10 --max-image-size 512 \
  --precision bf16 --attention sdpa --save-steps 20 --logging-steps 1 \
  --workers 0 --save-total-limit 2
```

Use `--check-data` without `--skip-media-check` to also verify local video paths. Outputs include progress, complete `checkpoint-*` directories, and the `final/` model. Resume enhancement with `--resume-from-checkpoint /path/to/checkpoint-N`.

### Orchestrator RL

Configure the standalone recipe with the enhancement output, selected training manifest, two policy GPUs, and a distinct judge GPU:

```bash
"$TRAIN_PY" - "$HANDY_ROOT/standalone-rl/config.json" "$SFT_DATA" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
config = json.loads(path.read_text())
config.update(train_jsonl=str(Path(sys.argv[2]).resolve()),
              policy_gpus=['0', '1'], judge_gpu='2')
path.write_text(json.dumps(config, indent=2) + '\n')
PY
"$TRAIN_PY" "$HANDY_ROOT/standalone-rl/orchestrator_rl.py" \
  --config "$HANDY_ROOT/standalone-rl/config.json"
```


### Evaluation: quick and full testing


```bash
export POLICY_GPU=0 TOOL_GPUS=1
export POLICY_MODEL="$CAMPAIGN/training/rl/final"  # or training/sft/final
export EVAL_RUN="$HANDY_ROOT/evaluations/2b-rl-run1"
"$TEACHER_PY" "$BUNDLE/scripts/make_eval_plan.py" \
  --root "$HANDY_ROOT" --model "$POLICY_MODEL" --label 2b-rl \
  --run "$EVAL_RUN" --policy-gpu "$POLICY_GPU" --tool-gpus "$TOOL_GPUS"
cd "$CAMPAIGN"
PYTHONPATH="$CAMPAIGN/code" CUDA_VISIBLE_DEVICES="$POLICY_GPU" \
  "$POLICY_PY" gpu_worker.py --plan "$EVAL_RUN/plan.json"
```

For a quick policy test, add `--limit 1` to `make_eval_plan.py` and use a fresh `--run` directory. Results are committed to `$EVAL_RUN/records/<question_id>.json`; a committed record may contain a failure. Combine and score them with the evaluation package:

```bash
"$POLICY_PY" - "$EVAL_RUN" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
with (root/'predictions.jsonl').open('x') as stream:
    for path in sorted((root/'records').glob('*.json')):
        stream.write(json.dumps(json.loads(path.read_text()), ensure_ascii=False)+'\n')
PY
PYTHONPATH="$CAMPAIGN/code" "$POLICY_PY" -m gu_sft.evaluate_test \
  --test-dir "$CAMPAIGN/data" --predictions "$EVAL_RUN/predictions.jsonl" \
  --output "$EVAL_RUN/metrics.json" --context tool_rollout
```

### CPU checks

```bash
cd "$REPO"
"$TEACHER_PY" -B -m unittest discover -s tests -v
```

These tests use synthetic inputs and mock APIs. GPU training, CUDA extension builds, full inference, and paid API judging require destination validation. Source notices and licenses remain under `handyvqa/provenance/` and vendored directories. Historical source documents and hashes record the imported versions; `training_eval/SHA256SUMS` checks the current maintained bundle. Follow this root README for current commands.

## Citation

```bibtex
@misc{long2026ojatobjectcentricreasoningactionobservationjoint,
      title={O-JAT: Object-centric Reasoning-Action-Observation Joint Agentic Training for Video Understanding},
      author={Qi Long and Ziyi Rong and Mei Yuan and Yizhou Zhao and Lei Wang and Yang Liu and Min Xu},
      year={2026},
      eprint={2612.06478},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.06478},
}
```
