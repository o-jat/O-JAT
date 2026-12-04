#!/bin/bash

#SBATCH --job-name="run_sft" 
#SBATCH --account="bgiv-delta-gpu"       
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=gpuH200x8
#SBATCH --mem=128g   # smoke job 21516865 peaked at 54.6g of 64g with 0 dataloader
                     # workers; 4 workers each hold decoded frames, so leave headroom
#SBATCH --time=48:00:00
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=run_sft.o%j
#SBATCH --error=run_sft.e%j

source /u/qilong/utils/miniconda3/etc/profile.d/conda.sh
conda activate tubeletgraph
cd /u/qilong/anomaly_detect/ST-VAD/TubeletGraph

# Keeps the HF hub/xet caches, tempfiles and checkpoints off the 102 GB $HOME
# quota (they go to /work/nvme + node-local /tmp) and does the `hf auth login`.
# Exports: HF_HOME, HF_HUB_CACHE, HF_XET_CACHE, TMPDIR, JOB_STAGE, CKPT_BASE.
source ./env_common.sh || exit 1

# ---------------------------------------------------------------------------
# Budget (measured on smoke job 21516865): 10.7 s/optimizer-step.
#   19 996 rows x 3 epochs / grad_accum 8 = 7 498 steps ~= 22 h.
# --time was 4:00:00, which could not finish; 48 h leaves ~26 h of slack.
# NO local checkpoints: the only artifact is the final push to the Hub. Weights
# are staged through node-local /tmp ($JOB_STAGE), which is reaped with the job.
# If the run is killed it must start over -- add `--save_steps 500 --resume` to
# trade ~161 GB of NVMe for restartability.
# ---------------------------------------------------------------------------


python sft.py \
		--model_id "Qwen/Qwen3-VL-8B-Instruct" \
    --data_path "/u/qilong/anomaly_detect/datasets/vqa_data/PhysAD_VQA_sft.jsonl" \
    --hf_repo "QiLong26/Qwen3-VL-8B-VQA-SFT" \
    --hf_token "${HF_TOKEN}" \
    --sample_interval 25 \
    --epochs 3 \
    --batch_size 1 \
    --grad_accum 8 \
    --learning_rate 5e-6 \
    --max_image_size 512
