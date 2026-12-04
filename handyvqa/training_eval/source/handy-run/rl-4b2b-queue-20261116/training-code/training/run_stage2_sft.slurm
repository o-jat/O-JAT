#!/bin/bash

#SBATCH --job-name="stage2_sft"
#SBATCH --account="bgiv-delta-gpu"
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpuH200x8
#SBATCH --mem=200g
#SBATCH --time=24:00:00
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=run_stage2_sft.o%j
#SBATCH --error=run_stage2_sft.e%j

# ---------------------------------------------------------------------------
# Stage-2 state-change SFT: Qwen3-VL-32B + LoRA on one H200.
#
# WHY THIS RUN EXISTS (VAD_RL.md S8.1)
#   Plan A's reasoner is at chance because its training-time `track` output was
#   label-leaked (pipe_PhysAD_gen2.py --hint + LLM-judge rejection sampling) and
#   the hint is gone at inference. Training STAGE 2 moves that supervision onto a
#   model that only sees pixels. This is the prerequisite for rebuilding the
#   agentic SFT set; do not retrain the reasoner before this lands.
#
# SIZING (all measured, not estimated -- see stage2_sft.py header)
#   rows      : 4 999 (`stage == "state"` of PhysAD_VQA_sft_planB.jsonl)
#   sequence  : median 4.0 k, p99 11.1 k, max 14.7 k tokens -> nothing truncated
#               at --max_seq_len 16384, so the collator's truncation guard never
#               fires and no JSON target is ever cut in half.
#   model     : 33.36 B params -> 66.7 GB bf16 frozen. LoRA r=32 matches 448
#               modules (64 layers x 7 projections, 0 in the vision tower) =
#               268.4 M trainable -> 4.29 GB fp32 weights+grads+Adam.
#   memory    : 66.7 GB base + 4.3 GB LoRA + ~9 GB checkpointed activations
#               + ~21 GB fp32 logits at the longest row = ~110 GB of 140 GB.
#               batch_size MUST stay 1.
#   steps     : 4 999 x 2 epochs / (1 x 8) = ~1 250 optimizer steps.
#   walltime  : ~6 h training + ~10 min merge + the 67 GB upload. 24 h is slack.
#
# ARTIFACTS -- nothing is kept locally (VAD_RL.md S9.1 (2))
#   QiLong26/Qwen3-VL-32B-stage2-SFT-adapter   LoRA adapter, pushed FIRST
#   QiLong26/Qwen3-VL-32B-stage2-SFT           merged bf16 model (67 GB),
#                                              loadable by a plain
#                                              from_pretrained -- inference.py
#                                              and qwen_manager.py do not know
#                                              about adapters.
# ---------------------------------------------------------------------------

source /u/qilong/utils/miniconda3/etc/profile.d/conda.sh
conda activate tubeletgraph
cd /u/qilong/anomaly_detect/ST-VAD/TubeletGraph

# HF caches, tempfiles and checkpoints off the 102 GB $HOME quota; does hf auth.
# Exports HF_HOME, HF_TOKEN, TMPDIR, JOB_STAGE, CKPT_BASE.
source ./env_common.sh || exit 1

BASE_MODEL=/projects/bgiv/qilong/Qwen3-VL-32B-Instruct
PLANB_DATA=/u/qilong/anomaly_detect/datasets/vqa_data/PhysAD_VQA_sft_planB.jsonl

# Preflight. The selftest builds real batches with the real processor and
# asserts the loss mask lands exactly on <state>...</state><|im_end|>. It needs
# no GPU and no model weights, so a data-path regression costs 30 s here instead
# of a 6 h job that trains on a misaligned target.
python -u stage2_sft.py --selftest --selftest_n 3 \
    --model_id "${BASE_MODEL}" --data_path "${PLANB_DATA}" || exit 1

python -u stage2_sft.py \
    --model_id "${BASE_MODEL}" \
    --data_path "${PLANB_DATA}" \
    --stage_filter state \
    --hf_repo "QiLong26/Qwen3-VL-32B-stage2-SFT" \
    --hf_token "${HF_TOKEN}" \
    --max_frames 8 \
    --max_image_size 512 \
    --max_seq_len 16384 \
    --lora_r 32 --lora_alpha 64 --lora_dropout 0.05 \
    --epochs 2 \
    --batch_size 1 \
    --grad_accum 8 \
    --learning_rate 1e-4 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --save_steps 200 \
    --logging_steps 10 \
    --dataloader_num_workers 6 \
    --attn_implementation sdpa \
    --resume
