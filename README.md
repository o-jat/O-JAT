# O-JATf

[Project webpage](https://o-jat.github.io/) · [Paper]() (coming soon)

An agentic video anomaly detection system with a light-weight orchestrator and a tool space containing `segment`, `narrate`, and `track`. The system is trained via reasoning-action-observation joint three-stage agentic training.

Clone the repository with [Git LFS](https://git-lfs.com/) to download the supplied training corpus:

```bash
git lfs install
git clone https://github.com/o-jat/O-JATf.git
cd O-JATf
```

Run the commands from this directory. Complete environment setup before downloading data.

## Datasets

Download [PhysAD](https://huggingface.co/datasets/guoliz/Phys-AD) and extract all archives:

```bash
hf download guoliz/Phys-AD --repo-type dataset --local-dir data/downloads/physad
mkdir -p data/Phys-AD
for archive in data/downloads/physad/*.zip; do unzip -oq "$archive" -d data/Phys-AD; done
python prepare_physad.py --root data/Phys-AD
```

`--root` must contain category directories, for example `gear/train/0000.mp4`; point it at the extracted category root if the archives add a parent directory. The recorded lists in `splits/` reproduce 5,000 train, 1,276 test, and 150 held-out object videos. Use the recorded split, including when a training video lives under a dataset `test/` directory. The supplied `data/PhysAD_VQA.jsonl` preserves our split and evaluation annotations. The command rebases it and the supplied SFT corpus to your local video paths.

HanDyVQA data preparation, inference, and training are left unimplemented for now.

## Environment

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

## Quick test

Run one PhysAD test video with the released Hugging Face checkpoints:

```bash
python evaluate.py --quick --output outputs/quick
```

The defaults are [trained orchestrator](https://huggingface.co/QiLong26/Qwen3-VL-8B-VQA-SFT-RL-v3), [track adapter](https://huggingface.co/QiLong26/Qwen3-VL-32B-stage2-SFT-adapter), and `Qwen/Qwen3-VL-32B-Instruct` for the base tool model. `segment` and `narrate` use the base model; the adapter is enabled only for state-change extraction. Reports, conversations, and metrics are written under the output directory. Use a fresh output directory for each run. Checkpoint calls are normalized to the current tool names at the model boundary.

## Full test

Run all 1,276 PhysAD test videos:

```bash
python evaluate.py --output outputs/full
```

Each sample has at most four tool calls followed by an answer-only fifth round. Invalid or missing final answers are counted as failures. Override `--orchestrator-model-id` and `--track-adapter` to evaluate your own checkpoints.

## Training

The supplied prompts and tool calls use `segment`, `narrate`, and `track`. `data/PhysAD_VQA_sft.jsonl` contains 19,812 interaction rows from 4,953 training videos. Dataset preparation above updates its video paths. Build the specialist rows and set your output repositories:

```bash
python build_tool_enhance_data.py -i data/PhysAD_VQA_sft.jsonl -o data/PhysAD_tool_enhance.jsonl
export HF_NAMESPACE=your-hf-username
export HF_TOKEN=your-write-token
```

Tool enhancement:

```bash
python tool_enhance.py --data_path data/PhysAD_tool_enhance.jsonl \
  --hf_repo "$HF_NAMESPACE/ojat-track" --adapter_repo "$HF_NAMESPACE/ojat-track-adapter" \
  --output_dir checkpoints/track --epochs 2 --batch_size 1 --grad_accum 8 \
  --learning_rate 1e-4 --max_frames 8 --max_image_size 512 --max_seq_len 16384 --no_merge
```

Orchestrator enhancement:

```bash
python orchestrator_enhance.py --data_path data/PhysAD_VQA_sft.jsonl \
  --hf_repo "$HF_NAMESPACE/ojat-sft" --hf_token "$HF_TOKEN" \
  --output_dir checkpoints/orchestrator_enhance --epochs 3 --batch_size 1 --grad_accum 8 \
  --learning_rate 5e-6 --sample_interval 25 --max_image_size 512 --save_steps 200
```

Orchestrator RL:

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

## Optional: rebuild SFT data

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

## Smoke tests

```bash
python -B smoke_test.py
```

These CPU tests exercise imports, training argument compatibility, video decoding, split integrity, data builders, completion loss masks, tool-cache isolation, agent stopping/failure handling, and rewards using synthetic inputs. They do not load model weights or verify CUDA inference/training.
