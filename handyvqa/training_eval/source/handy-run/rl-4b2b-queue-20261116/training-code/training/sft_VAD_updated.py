import json
import logging
import argparse
import os
import os.path as osp
from pathlib import Path
from typing import List, Tuple, Any

import torch
import numpy as np
from datasets import Dataset
from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    TrainingArguments,
    Trainer
)
from qwen_vl_utils import process_vision_info

# --- DEPENDENCY CHECKS FOR EXTRACTION LOGIC ---
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

HAS_NUMPY = True

# --- LOGGING SETUP ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# --- 1. FRAME EXTRACTION LOGIC ---
def extract_frames_from_video(video_path: str, sample_interval: int = 10) -> List[Tuple[int, Any]]:
    """Extract frames from video at specified interval."""
    if not HAS_CV2:
        logger.warning("OpenCV not available, cannot extract frames")
        return []
    
    frames = []
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        logger.error(f"Failed to open video: {video_path}")
        return []
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_idx % sample_interval == 0:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append((frame_idx, frame_rgb))
        
        frame_idx += 1
    
    cap.release()
    logger.info(f"Extracted {len(frames)} frames from video {video_path}")
    return frames

def load_frames_from_dir(frames_dir: str, sample_interval: int = 10) -> List[Tuple[int, Any]]:
    """Load frames from a directory of images."""
    frames = []
    
    if not osp.isdir(frames_dir):
        logger.warning(f"Frames directory not found: {frames_dir}")
        return []
    
    # Find all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(Path(frames_dir).glob(f"*{ext}"))
        image_files.extend(Path(frames_dir).glob(f"*{ext.upper()}"))
    
    image_files = sorted(image_files)
    
    for i, img_path in enumerate(image_files):
        if i % sample_interval == 0:
            if HAS_CV2:
                frame = cv2.imread(str(img_path))
                if frame is not None:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append((i, frame_rgb))
            elif HAS_PIL:
                frame = Image.open(img_path)
                frames.append((i, np.array(frame) if HAS_NUMPY else frame))
    
    logger.info(f"Loaded {len(frames)} frames from directory {frames_dir}")
    return frames


# --- SMOKE-TEST SUBSAMPLING -------------------------------------------------
def _limit_samples(rows, max_samples, key=None):
    """Keep only the first ``max_samples`` rows (smoke tests).

    ``max_samples <= 0`` disables the cap, i.e. normal full training.
    """
    if not max_samples or max_samples <= 0:
        return rows
    return rows[:max_samples]


# --- 2. DATA LOADING (Raw Dicts Only) ---
def load_data(file_path: str, max_samples: int = 0):
    """Simply loads the JSONL into a HF dataset without breaking PIL images."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            data.append(json.loads(line))
    n_all = len(data)
    data = _limit_samples(data, max_samples)
    # Always log the row count. Previously this logged ONLY when a cap was
    # active, so "full dataset" was evidenced by the ABSENCE of a line -- easy
    # to misread. Now the log states which mode the run is in, unambiguously.
    if len(data) != n_all:
        logger.warning("*** SMOKE MODE: sample cap active -- using %d of %d rows. ***",
                       len(data), n_all)
    else:
        logger.info("FULL DATASET: %d rows (no --max_samples cap).", n_all)
    return Dataset.from_list(data)

# --- 3. CUSTOM DATA COLLATOR (On-the-fly Image Extraction) ---
class VQADataCollator:
    def __init__(self, processor, sample_interval: int, max_image_size: int):
        self.processor = processor
        self.sample_interval = sample_interval
        self.max_image_size = max_image_size

    def _load_pil_frames(self, item):
        """Decode this row's video / frame dir into PIL images, ONCE.

        Called once per sample in __call__ and the result reused for both the
        `full` and `prefix` message builds. Previously _build_messages did its
        own decode, so every sample was decoded TWICE per training step -- with
        dataloader_num_workers=0 that ran synchronously in the training loop and
        was ~60% of the measured 10.7 s/step.
        """
        input_path = item.get("input")
        if not input_path:
            return []

        if osp.isdir(input_path):
            raw_frames = load_frames_from_dir(input_path, self.sample_interval)
        elif osp.isfile(input_path):
            raw_frames = extract_frames_from_video(input_path, self.sample_interval)
        else:
            logger.warning(f"Input path does not exist: {input_path}")
            return []

        # Downsize to max_image_size so the per-frame vision-token budget
        # matches inference (inference.py thumbnails to the same cap); without
        # this the argument was dead and training saw full-resolution frames,
        # inflating input length and diverging from the deployed pipeline.
        pil_frames = []
        for idx, frame_data in raw_frames:
            pil_img = Image.fromarray(frame_data) if isinstance(frame_data, np.ndarray) else frame_data
            if self.max_image_size and self.max_image_size > 0:
                pil_img.thumbnail(
                    (self.max_image_size, self.max_image_size),
                    Image.Resampling.LANCZOS,
                )
            pil_frames.append(pil_img)
        return pil_frames

    def _build_messages(self, item, include_output: bool, pil_frames):
        """
        Build the message list for a single data item.

        Args:
            item:           One dict from the JSONL dataset.
            include_output: If True, append the final assistant turn (<output>).
                            If False, stop before it so we can measure the
                            prefix length and mask everything up to that point.
            pil_frames:     Already-decoded frames from _load_pil_frames.
        """
        messages = []

        # A. System Prompt
        if item.get("system"):
            messages.append({
                "role": "system",
                "content": [{"type": "text", "text": item["system"]}]
            })

        # B. Input frames (decoded once by the caller)
        user_content = [{"type": "image", "image": img} for img in pil_frames]

        # C. Instruction
        if item.get("instruction"):
            user_content.append({"type": "text", "text": item["instruction"]})

        messages.append({"role": "user", "content": user_content})

        # D. Multi-turn History (Thoughts, Tools, and Information)
        for turn in item.get("history", []):
            messages.append({"role": "assistant", "content": [{"type": "text", "text": turn[0]}]})
            messages.append({"role": "user",      "content": [{"type": "text", "text": turn[1]}]})

        # E. Final Output Answer — only included when requested
        if include_output and item.get("output"):
            messages.append({
                "role": "assistant",
                "content": [{"type": "text", "text": item["output"]}]
            })

        return messages

    def __call__(self, features):
        # ------------------------------------------------------------------ #
        # Build TWO parallel sets of messages per sample:                     #
        #   full_messages    – everything including the final <output> turn   #
        #   prefix_messages  – everything EXCEPT the final <output> turn      #
        #                                                                      #
        # We tokenise both, then set labels to -100 for all positions that    #
        # belong to the prefix (i.e. not part of the target <output>).        #
        # ------------------------------------------------------------------ #
        full_messages_list   = []
        prefix_messages_list = []

        for item in features:
            pil_frames = self._load_pil_frames(item)          # decode ONCE per sample
            full_messages_list.append(self._build_messages(item, True, pil_frames))
            prefix_messages_list.append(self._build_messages(item, False, pil_frames))

        # ---------- helper: tokenise a list of message sequences ---------- #
        def encode_messages(messages_list):
            texts = [
                self.processor.apply_chat_template(
                    msg, tokenize=False, add_generation_prompt=False
                )
                for msg in messages_list
            ]

            batch_image_inputs = []
            batch_video_inputs = []
            for msg in messages_list:
                image_inputs, video_inputs = process_vision_info(msg)
                if image_inputs:
                    batch_image_inputs.extend(image_inputs)
                if video_inputs:
                    batch_video_inputs.extend(video_inputs)

            encoded = self.processor(
                text=texts,
                images=batch_image_inputs if batch_image_inputs else None,
                videos=batch_video_inputs if batch_video_inputs else None,
                padding=True,
                return_tensors="pt",
            )
            return encoded
        # ------------------------------------------------------------------ #

        full_batch   = encode_messages(full_messages_list)
        prefix_batch = encode_messages(prefix_messages_list)

        # Start with a copy of the full input_ids as labels
        labels = full_batch["input_ids"].clone()

        # For each sample, compute the (unpadded) prefix length and mask it
        for i in range(len(features)):
            # prefix_batch uses left-padding by default in HF processors, but
            # we need the *actual* token count without padding on the right.
            # attention_mask == 1 marks real tokens; sum gives us that count.
            prefix_real_len = prefix_batch["attention_mask"][i].sum().item()

            # In the full_batch the sequence is also padded; find where real
            # tokens start to correctly align the prefix offset.
            full_real_len  = full_batch["attention_mask"][i].sum().item()
            full_seq_len   = full_batch["input_ids"].shape[1]

            # Number of leading pad tokens in the full sequence
            full_pad_left  = full_seq_len - full_real_len

            # Mask everything up to (and including) the last prefix token.
            # Tokens that come after this position belong to the <output> turn.
            mask_until = full_pad_left + prefix_real_len
            labels[i, :mask_until] = -100

        # Also mask all padding tokens in the labels
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        full_batch["labels"] = labels
        return full_batch


# --- 4. MAIN EXECUTION ---

def _default_output_dir(hf_repo: str, save_steps: int) -> str:
    """Where the Hub push is staged from.

    Default (save_steps=0, no intermediate checkpoints): $JOB_STAGE on
    node-local /tmp. Trainer must materialise the weights on disk before it can
    upload them, so a staging dir is unavoidable -- but node-local /tmp is
    ephemeral, reaped with the job, and counts against no quota. Nothing
    persists locally; the only lasting artifact is the final Hub push.

    Only if you opt into intermediate checkpoints (--save_steps > 0) do they go
    to $CKPT_BASE on NVMe, where they survive a job kill so --resume can use
    them. A full-parameter 8B checkpoint is ~80 GB (bf16 weights + fp32 AdamW
    state), and save_total_limit=1 writes the new one before deleting the old,
    so budget ~161 GB transiently per job.
    """
    if save_steps > 0:
        base = os.environ.get("CKPT_BASE")
        if base:
            return os.path.join(base, (hf_repo or "run").replace("/", "__"))
    return os.environ.get("JOB_STAGE") or os.path.join(
        os.environ.get("TMPDIR", "/tmp"), "vadrl_stage")

def main():
    parser = argparse.ArgumentParser(description="Full SFT for Qwen3-VL without Quantization/LoRA")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--data_path", type=str, required=True, help="Path to vqa_data.jsonl")
    parser.add_argument("--hf_repo", type=str, required=True, help="Target Hugging Face repository")
    parser.add_argument("--hf_token", type=str, required=True, help="Hugging Face access token")
    parser.add_argument("--sample_interval", type=int, default=10, help="Frame extraction sampling interval")
    parser.add_argument("--max_image_size", type=int, default=512, help="Max width/height for frames to prevent OOM")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--max_samples", type=int, default=0,
                        help="Cap the number of training rows (smoke tests). 0 = use all.")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Staging/checkpoint dir. Defaults to $JOB_STAGE (per-job node-local "
                             "scratch set by env_common.sh) so nothing lands under $HOME.")
    parser.add_argument("--save_steps", type=int, default=0,
                        help="0 (default) = NO local checkpoints; the only artifact is the final "
                             "push to the Hub. Set >0 to also write a resumable checkpoint every "
                             "N steps to $CKPT_BASE on NVMe (~80 GB each) for --resume.")
    parser.add_argument("--logging_steps", type=int, default=10,
                        help="Log the training loss every N optimizer steps. The old value "
                             "(50) meant short runs finished with no loss curve at all.")
    parser.add_argument("--dataloader_num_workers", type=int, default=4,
                        help="Decode frames in worker processes so video decoding overlaps "
                             "GPU compute. Was unset (0) = decode blocked the training loop.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from the newest checkpoint in --output_dir if one exists.")
    args = parser.parse_args()
    if not args.output_dir:
        args.output_dir = _default_output_dir(args.hf_repo, args.save_steps)
    os.makedirs(args.output_dir, exist_ok=True)
    logger.info("Checkpoint / Hub-staging dir: %s", args.output_dir)

    logger.info("Loading basic dataset structure...")
    dataset = load_data(args.data_path, args.max_samples)
    
    logger.info("Loading processor and model (Full parameters, bf16)...")
    processor = AutoProcessor.from_pretrained(args.model_id, token=args.hf_token)
    
    # Removed device_map="auto" to allow DistributedDataParallel (DDP) / DeepSpeed to work properly across 8 GPUs
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        token=args.hf_token
    )
    
    # Crucial setting for Gradient Checkpointing
    model.config.use_cache = False
    
    collator = VQADataCollator(processor, args.sample_interval, args.max_image_size)
    
    logger.info("Setting up training arguments...")
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        bf16=True,
        learning_rate=args.learning_rate,
        save_strategy="steps" if args.save_steps > 0 else "no",
        save_steps=args.save_steps if args.save_steps > 0 else 500,
        save_total_limit=1,
        push_to_hub=True,
        hub_model_id=args.hf_repo,
        hub_token=args.hf_token,
        hub_strategy="end",
        remove_unused_columns=False,
        logging_steps=max(1, args.logging_steps),
        dataloader_num_workers=args.dataloader_num_workers,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False}
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
    )
    
    resume_ckpt = None
    if args.resume:
        ckpts = sorted((c for c in Path(args.output_dir).glob("checkpoint-*")
                        if c.is_dir() and c.name.split("-")[-1].isdigit()),
                       key=lambda c: int(c.name.split("-")[-1]))
        if ckpts:
            resume_ckpt = str(ckpts[-1])
            logger.info("Resuming from %s", resume_ckpt)
        else:
            logger.info("--resume given but no checkpoint under %s; starting fresh.", args.output_dir)

    logger.info("Starting Full SFT Training...")
    trainer.train(resume_from_checkpoint=resume_ckpt)
    
    logger.info("Pushing final weights directly to Hugging Face...")
    trainer.push_to_hub("Completed full SFT - pushing weights")
    processor.push_to_hub(args.hf_repo, token=args.hf_token)
    logger.info("Training and Upload successfully completed!")

if __name__ == "__main__":
    main()
