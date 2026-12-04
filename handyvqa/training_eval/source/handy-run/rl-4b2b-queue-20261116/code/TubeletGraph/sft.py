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

# --- 2. DATA LOADING (Raw Dicts Only) ---
def load_data(file_path: str):
    """Simply loads the JSONL into a HF dataset without breaking PIL images."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            data.append(json.loads(line))
    return Dataset.from_list(data)

# --- 3. CUSTOM DATA COLLATOR (On-the-fly Image Extraction) ---
class VQADataCollator:
    def __init__(self, processor, sample_interval: int, max_image_size: int):
        self.processor = processor
        self.sample_interval = sample_interval
        self.max_image_size = max_image_size

    def _build_messages(self, item, include_output: bool):
        """
        Build the message list for a single data item.

        Args:
            item:           One dict from the JSONL dataset.
            include_output: If True, append the final assistant turn (<output>).
                            If False, stop before it so we can measure the
                            prefix length and mask everything up to that point.
        """
        messages = []

        # A. System Prompt
        if item.get("system"):
            messages.append({
                "role": "system",
                "content": [{"type": "text", "text": item["system"]}]
            })

        # B. Input Processing (Video / Image Dir -> PIL Images)
        user_content = []
        if item.get("input"):
            input_path = item["input"]
            raw_frames = []

            if osp.isdir(input_path):
                raw_frames = load_frames_from_dir(input_path, self.sample_interval)
            elif osp.isfile(input_path):
                raw_frames = extract_frames_from_video(input_path, self.sample_interval)
            else:
                logger.warning(f"Input path does not exist: {input_path}")

            # Convert extracted arrays to PIL Images right before processing
            for idx, frame_data in raw_frames:
                if isinstance(frame_data, np.ndarray):
                    pil_img = Image.fromarray(frame_data)
                else:
                    pil_img = frame_data
                user_content.append({"type": "image", "image": pil_img})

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
            full_messages_list.append(self._build_messages(item, include_output=True))
            prefix_messages_list.append(self._build_messages(item, include_output=False))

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
    args = parser.parse_args()

    logger.info("Loading basic dataset structure...")
    dataset = load_data(args.data_path)
    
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
        output_dir="/tmp/qwen3_sft_staging",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        bf16=True,
        learning_rate=args.learning_rate,
        save_strategy="no",
        push_to_hub=True,
        hub_model_id=args.hf_repo,
        hub_token=args.hf_token,
        hub_strategy="end",
        remove_unused_columns=False,
        logging_steps=50,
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
    
    logger.info("Starting Full SFT Training...")
    trainer.train()
    
    logger.info("Pushing final weights directly to Hugging Face...")
    trainer.push_to_hub("Completed full SFT - pushing weights")
    processor.push_to_hub(args.hf_repo, token=args.hf_token)
    logger.info("Training and Upload successfully completed!")

if __name__ == "__main__":
    main()
