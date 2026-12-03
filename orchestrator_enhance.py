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
    Trainer,
)
from qwen_vl_utils import process_vision_info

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
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def extract_frames_from_video(
    video_path: str, sample_interval: int = 10
) -> List[Tuple[int, Any]]:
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
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append((frame_idx, frame_rgb))
        frame_idx += 1
    cap.release()
    logger.info(f"Extracted {len(frames)} frames from video {video_path}")
    return frames


def load_frames_from_dir(
    frames_dir: str, sample_interval: int = 10
) -> List[Tuple[int, Any]]:
    frames = []
    if not osp.isdir(frames_dir):
        logger.warning(f"Frames directory not found: {frames_dir}")
        return []
    image_extensions = [".jpg", ".jpeg", ".png", ".bmp"]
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


def _limit_samples(rows, max_samples, key=None):
    if not max_samples or max_samples <= 0:
        return rows
    return rows[:max_samples]


def load_data(file_path: str, max_samples: int = 0):
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data.append(json.loads(line))
    n_all = len(data)
    data = _limit_samples(data, max_samples)
    if len(data) != n_all:
        logger.warning(
            "*** SMOKE MODE: sample cap active -- using %d of %d rows. ***",
            len(data),
            n_all,
        )
    else:
        logger.info("FULL DATASET: %d rows (no --max_samples cap).", n_all)
    return Dataset.from_list(data)


class VQADataCollator:

    def __init__(self, processor, sample_interval: int, max_image_size: int):
        self.processor = processor
        self.sample_interval = sample_interval
        self.max_image_size = max_image_size

    def _load_pil_frames(self, item):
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
        pil_frames = []
        for idx, frame_data in raw_frames:
            pil_img = (
                Image.fromarray(frame_data)
                if isinstance(frame_data, np.ndarray)
                else frame_data
            )
            if self.max_image_size and self.max_image_size > 0:
                pil_img.thumbnail(
                    (self.max_image_size, self.max_image_size), Image.Resampling.LANCZOS
                )
            pil_frames.append(pil_img)
        return pil_frames

    def _build_messages(self, item, include_output: bool, pil_frames):
        messages = []
        if item.get("system"):
            messages.append(
                {
                    "role": "system",
                    "content": [{"type": "text", "text": item["system"]}],
                }
            )
        user_content = [{"type": "image", "image": img} for img in pil_frames]
        if item.get("instruction"):
            user_content.append({"type": "text", "text": item["instruction"]})
        messages.append({"role": "user", "content": user_content})
        for turn in item.get("history", []):
            messages.append(
                {"role": "assistant", "content": [{"type": "text", "text": turn[0]}]}
            )
            messages.append(
                {"role": "user", "content": [{"type": "text", "text": turn[1]}]}
            )
        if include_output and item.get("output"):
            messages.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": item["output"]}],
                }
            )
        return messages

    def __call__(self, features):
        full_messages_list = []
        prefix_messages_list = []
        for item in features:
            pil_frames = self._load_pil_frames(item)
            if not pil_frames:
                raise ValueError(f"No frames decoded for {item.get('input')}")
            full_messages_list.append(self._build_messages(item, True, pil_frames))
            prefix_messages_list.append(self._build_messages(item, False, pil_frames))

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

        full_batch = encode_messages(full_messages_list)
        prefix_batch = encode_messages(prefix_messages_list)
        labels = full_batch["input_ids"].clone()
        for i in range(len(features)):
            prefix_real_len = prefix_batch["attention_mask"][i].sum().item()
            full_real_len = full_batch["attention_mask"][i].sum().item()
            full_seq_len = full_batch["input_ids"].shape[1]
            full_pad_left = (
                (full_seq_len - full_real_len)
                if self.processor.tokenizer.padding_side == "left"
                else 0
            )
            mask_until = full_pad_left + prefix_real_len
            labels[i, :mask_until] = -100
        labels[full_batch["attention_mask"] == 0] = -100
        if any(not (row != -100).any() for row in labels):
            raise ValueError("A training row has no supervised completion tokens")
        full_batch["labels"] = labels
        return full_batch


def _default_output_dir(hf_repo: str, save_steps: int) -> str:
    if save_steps > 0:
        base = os.environ.get("CKPT_BASE")
        if base:
            return os.path.join(base, (hf_repo or "run").replace("/", "__"))
    return os.environ.get("TRAIN_WORK_DIR") or os.path.join(
        os.environ.get("TMPDIR", "/tmp"), "orchestrator_enhance"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Full SFT for Qwen3-VL without Quantization/LoRA"
    )
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument(
        "--data_path", type=str, required=True, help="Path to vqa_data.jsonl"
    )
    parser.add_argument(
        "--hf_repo", type=str, required=True, help="Target Hugging Face repository"
    )
    parser.add_argument(
        "--hf_token", type=str, required=True, help="Hugging Face access token"
    )
    parser.add_argument(
        "--sample_interval",
        type=int,
        default=10,
        help="Frame extraction sampling interval",
    )
    parser.add_argument(
        "--max_image_size",
        type=int,
        default=512,
        help="Max width/height for frames to prevent OOM",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-06)
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="Cap the number of training rows (smoke tests).",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None, help="Staging/checkpoint dir."
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=0,
        help="0 (default) = NO local checkpoints; the only artifact is the final push to the Hub.",
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=10,
        help="Log the training loss every N optimizer steps.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=4,
        help="Decode frames in worker processes so video decoding overlaps GPU compute.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the newest checkpoint in --output_dir if one exists.",
    )
    args = parser.parse_args()
    if not args.output_dir:
        args.output_dir = _default_output_dir(args.hf_repo, args.save_steps)
    os.makedirs(args.output_dir, exist_ok=True)
    logger.info("Checkpoint / Hub-staging dir: %s", args.output_dir)
    logger.info("Loading basic dataset structure...")
    dataset = load_data(args.data_path, args.max_samples)
    logger.info("Loading processor and model (Full parameters, bf16)...")
    processor = AutoProcessor.from_pretrained(args.model_id, token=args.hf_token)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, token=args.hf_token
    )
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
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=dataset, data_collator=collator
    )
    resume_ckpt = None
    if args.resume:
        ckpts = sorted(
            (
                c
                for c in Path(args.output_dir).glob("checkpoint-*")
                if c.is_dir() and c.name.split("-")[-1].isdigit()
            ),
            key=lambda c: int(c.name.split("-")[-1]),
        )
        if ckpts:
            resume_ckpt = str(ckpts[-1])
            logger.info("Resuming from %s", resume_ckpt)
        else:
            logger.info(
                "--resume given but no checkpoint under %s; starting fresh.",
                args.output_dir,
            )
    logger.info("Starting Full SFT Training...")
    trainer.train(resume_from_checkpoint=resume_ckpt)
    logger.info("Pushing final weights directly to Hugging Face...")
    trainer.push_to_hub("Completed full SFT - pushing weights")
    processor.push_to_hub(args.hf_repo, token=args.hf_token)
    logger.info("Training and Upload successfully completed!")


if __name__ == "__main__":
    main()
