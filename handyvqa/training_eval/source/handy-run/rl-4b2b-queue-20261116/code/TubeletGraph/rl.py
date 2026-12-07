#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from datasets import Dataset, Image as HFImage, Sequence as HFSequence
from PIL import Image as PILImage
from transformers import AutoProcessor
from trl import GRPOConfig, GRPOTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

TOOL_ORDER = ["segment", "narrate", "track"]
REASONING_STEPS = [
    "###observation",
    "###expectation",
    "###comparison",
    "###causation",
    "###classification",
    "###severity",
]


def _evenly_sample(items: Sequence[Any], n: int) -> List[Any]:
    items = list(items)
    if n <= 0:
        return []
    if len(items) <= n:
        return items
    if n == 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / (n - 1)
    return [items[round(i * step)] for i in range(n)]


def _warn_if_large_image(path: Path, max_image_size: int) -> None:
    if max_image_size <= 0:
        return
    try:
        with PILImage.open(path) as img:
            w, h = img.size
        if max(w, h) > max_image_size:
            logger.warning(
                "Image %s is %dx%d, larger than max_image_size=%d; it will still be loaded lazily and resized by the processor.",
                path, w, h, max_image_size
            )
    except Exception as e:
        logger.warning("Could not inspect image size for %s: %s", path, e)


def _collect_local_image_paths(input_spec: Any, max_frames: int, max_image_size: int) -> List[str]:
    """
    Supports:
      - a single local image path
      - a local directory of images
      - a list/tuple of local image paths
      - a JSON list string of paths

    No image bytes are cached here. Only paths are stored in the dataset.
    Images are decoded later, on demand, by datasets.Image + TRL.
    """
    if input_spec is None:
        return []

    if isinstance(input_spec, (list, tuple)):
        out: List[str] = []
        for item in input_spec:
            out.extend(_collect_local_image_paths(item, max_frames=1, max_image_size=max_image_size))
        return _evenly_sample(out, max_frames)

    if not isinstance(input_spec, str):
        return []

    s = input_spec.strip()
    if not s:
        return []

    if s.startswith("[") and s.endswith("]"):
        try:
            maybe_list = json.loads(s)
            if isinstance(maybe_list, list):
                return _collect_local_image_paths(maybe_list, max_frames=max_frames, max_image_size=max_image_size)
        except Exception:
            pass

    p = Path(s).expanduser()

    if p.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in exts)
        files = _evenly_sample(files, max_frames)
        for f in files:
            _warn_if_large_image(f, max_image_size)
        return [str(f) for f in files]

    if p.is_file():
        suffix = p.suffix.lower()
        if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            _warn_if_large_image(p, max_image_size)
            return [str(p)]
        logger.warning("Unsupported file type for input path: %s", p)
        return []

    logger.warning("Input path not found: %s", p)
    return []


def _normalize_history(history: Any) -> List[Any]:
    if history is None:
        return []
    if isinstance(history, list):
        return history
    if isinstance(history, str):
        try:
            parsed = json.loads(history)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
    return []


def _build_prompt_messages(row: Dict[str, Any], num_images: int) -> List[Dict[str, Any]]:
    """
    Conversational prompt for GRPO VLM.
    Must use standard multimodal list-of-dicts format.
    """
    messages: List[Dict[str, Any]] = []

    # 1. System Prompt
    system_text = str(row.get("system", "") or "").strip()
    if system_text:
        messages.append({
            "role": "system", 
            "content": [{"type": "text", "text": system_text}]
        })

    # 2. User Prompt (Images + Instruction)
    user_content: List[Dict[str, Any]] = [{"type": "image"}] * num_images
    instruction = str(row.get("instruction", "") or "").strip()
    user_content.append({"type": "text", "text": instruction if instruction else " "})
    
    messages.append({"role": "user", "content": user_content})

    # 3. History
    history = _normalize_history(row.get("history", []))
    for item in history:
        assistant_text = ""
        info_text = ""

        if isinstance(item, dict):
            assistant_text = str(item.get("assistant", item.get("assistant_text", "")) or "")
            info_text = str(item.get("information", item.get("info", item.get("info_text", ""))) or "")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            assistant_text = str(item[0] or "")
            info_text = str(item[1] or "")
        else:
            continue

        messages.append({
            "role": "assistant", 
            "content": [{"type": "text", "text": assistant_text}]
        })
        messages.append({
            "role": "user", 
            "content": [{"type": "text", "text": f"<information>{info_text}</information>"}]
        })

    return messages


def _last_tool_in_history(history: Any) -> Optional[str]:
    for item in reversed(_normalize_history(history)):
        assistant_text = ""
        if isinstance(item, dict):
            assistant_text = str(item.get("assistant", item.get("assistant_text", "")) or "")
        elif isinstance(item, (list, tuple)) and len(item) >= 1:
            assistant_text = str(item[0] or "")
        else:
            continue

        m = re.search(r"<tool>\s*(.*?)\s*</tool>", assistant_text, re.DOTALL)
        if not m:
            continue
        try:
            tool_json = json.loads(m.group(1).strip())
            name = tool_json.get("name", "")
            if name in TOOL_ORDER:
                return name
        except Exception:
            continue
    return None


def _normalize_text_block(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        if x.get("type") == "text" and isinstance(x.get("text"), str):
            return x["text"]
        if "content" in x:
            return _normalize_text_block(x["content"])
        if "text" in x and isinstance(x["text"], str):
            return x["text"]
        return json.dumps(x, ensure_ascii=False)
    if isinstance(x, list):
        parts = [_normalize_text_block(y) for y in x]
        return "\n".join(p for p in parts if p)
    return str(x)


def _completion_to_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return _normalize_text_block(completion.get("content", completion))
    if isinstance(completion, list):
        texts = []
        for item in completion:
            if isinstance(item, dict) and "content" in item:
                texts.append(_normalize_text_block(item["content"]))
            else:
                texts.append(_normalize_text_block(item))
        return "\n".join(t for t in texts if t).strip()
    return str(completion)


def _extract_answer_json(text: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL)
    if not m:
        return None
    raw = m.group(1).strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        return None
    return None


def _extract_anomalies(text: str) -> List[Dict[str, Any]]:
    parsed = _extract_answer_json(text)
    if not parsed:
        return []
    anomalies = parsed.get("anomalies", [])
    return anomalies if isinstance(anomalies, list) else []


def _r_tool_format(c: str) -> float:
    has_think = bool(re.search(r"<think>.*?</think>", c, re.DOTALL))
    has_tool = bool(re.search(r"<tool>.*?</tool>", c, re.DOTALL))
    return 1.0 if (has_think and has_tool) else 0.0


def _r_tool_json_valid(c: str) -> float:
    m = re.search(r"<tool>\s*(.*?)\s*</tool>", c, re.DOTALL)
    if not m:
        return 0.0
    try:
        td = json.loads(m.group(1).strip())
    except Exception:
        return 0.0
    if td.get("name", "") in TOOL_ORDER and isinstance(td.get("arguments"), dict):
        return 1.0
    return 0.5


def _r_tool_sequence(c: str, last_tool: Optional[str]) -> float:
    m = re.search(r"<tool>\s*(.*?)\s*</tool>", c, re.DOTALL)
    if not m:
        return 0.0
    try:
        tool_name = json.loads(m.group(1).strip()).get("name", "")
    except Exception:
        return 0.0

    expected = {None: "segment", "segment": "narrate", "narrate": "track", "track": None}
    exp = expected.get(last_tool)
    if exp is None:
        return 0.0
    return 1.0 if tool_name == exp else 0.0


def _r_answer_format(c: str) -> float:
    score = 0.0
    score += 0.3 if re.search(r"<think>.*?</think>", c, re.DOTALL) else 0.0
    score += 0.3 if re.search(r"<answer>.*?</answer>", c, re.DOTALL) else 0.0

    parsed = _extract_answer_json(c)
    if parsed:
        required = {"reasoning_trace", "anomalies", "overall_confidence", "summary"}
        score += 0.4 * len(required & set(parsed.keys())) / len(required)

    return min(score, 1.0)


def _r_reasoning_steps(c: str) -> float:
    parsed = _extract_answer_json(c)
    trace = ""
    if parsed and isinstance(parsed.get("reasoning_trace", ""), str):
        trace = parsed["reasoning_trace"]

    if not trace:
        tm = re.search(r"<think>(.*?)</think>", c, re.DOTALL)
        trace = tm.group(1) if tm else c

    last_pos = -1
    count = 0
    lowered = trace.lower()
    for step in REASONING_STEPS:
        pos = lowered.find(step.lower())
        if pos != -1 and pos > last_pos:
            count += 1
            last_pos = pos
    return count / len(REASONING_STEPS)


def _r_anomaly_accuracy(c: str, gt_output: str) -> float:
    pred = _extract_anomalies(c)
    gt = _extract_anomalies(gt_output)

    video_f1 = 1.0 if (len(pred) > 0) == (len(gt) > 0) else 0.0

    if not gt:
        frame_iou = 1.0 if not pred else 0.0
    elif not pred:
        frame_iou = 0.0
    else:
        ious = []
        for g in gt:
            gs, ge = int(g.get("start_frame", 0)), int(g.get("end_frame", 0))
            best = 0.0
            for p in pred:
                ps, pe = int(p.get("start_frame", 0)), int(p.get("end_frame", 0))
                inter = max(0, min(ge, pe) - max(gs, ps))
                union = max(1, max(ge, pe) - min(gs, ps))
                best = max(best, inter / union)
            ious.append(best)
        frame_iou = float(np.mean(ious)) if ious else 0.0

    return 0.5 * video_f1 + 0.5 * frame_iou


def reward_func(prompts, completions, **kwargs) -> List[float]:
    """
    Extra dataset columns are forwarded as kwargs by TRL.
    """
    turn_type = kwargs.get("turn_type", kwargs.get("turn_types"))
    gt_output = kwargs.get("gt_output", kwargs.get("gt_outputs"))
    last_tool = kwargs.get("last_tool", kwargs.get("last_tools"))

    n = len(completions)

    def _broadcast(x, default=""):
        if isinstance(x, (list, tuple)):
            return list(x)
        if x is None:
            return [default] * n
        return [x] * n

    turn_types = _broadcast(turn_type, default="answer")
    gt_outputs = _broadcast(gt_output, default="")
    last_tools = _broadcast(last_tool, default="")

    rewards = []
    for completion, ttype, gt_out, lt in zip(completions, turn_types, gt_outputs, last_tools):
        c = _completion_to_text(completion)

        if ttype == "tool":
            r = (
                0.40 * _r_tool_format(c)
                + 0.30 * _r_tool_json_valid(c)
                + 0.30 * _r_tool_sequence(c, lt if lt else None)
            )
        else:
            r = (
                0.25 * _r_answer_format(c)
                + 0.35 * _r_reasoning_steps(c)
                + 0.40 * _r_anomaly_accuracy(c, gt_out)
            )

        rewards.append(float(r))
    return rewards


def build_dataset(jsonl_path: str, max_sample_frames: int, max_image_size: int) -> Dataset:
    rows: List[Dict[str, Any]] = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):

            # # Testing!!!
            # if len(rows) > 30:
            #     break
                
            line = line.strip()
            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning("Skipping malformed JSON line %d: %s", lineno, e)
                continue

            gt_output = str(row.get("output", "") or "")
            if not gt_output:
                continue

            if "<tool>" in gt_output:
                turn_type = "tool"
            elif "<answer>" in gt_output:
                turn_type = "answer"
            else:
                logger.warning("Line %d: output has neither <tool> nor <answer>; skipping.", lineno)
                continue

            input_spec = row.get("images", row.get("image", row.get("input", "")))
            image_paths = _collect_local_image_paths(
                input_spec,
                max_frames=max_sample_frames,
                max_image_size=max_image_size,
            )

            if not image_paths:
                logger.warning("Line %d: no valid local images found; skipping.", lineno)
                continue

            history = row.get("history", []) or []
            last_tool = _last_tool_in_history(history) or ""
            
            # FIX: Pass the length of image_paths so placeholders can be generated
            prompt_messages = _build_prompt_messages(row, num_images=len(image_paths))

            rows.append(
                {
                    "prompt": prompt_messages,
                    "images": image_paths,
                    "turn_type": turn_type,
                    "gt_output": gt_output,
                    "last_tool": last_tool,
                }
            )

    if not rows:
        raise ValueError(f"No valid rows found in {jsonl_path}")

    ds = Dataset.from_list(rows)
    ds = ds.cast_column("images", HFSequence(HFImage()))
    tool_count = sum(1 for r in rows if r["turn_type"] == "tool")
    ans_count = sum(1 for r in rows if r["turn_type"] == "answer")
    logger.info("Loaded %d rows (tool=%d, answer=%d).", len(rows), tool_count, ans_count)
    return ds


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GRPO VLM training from SFT JSONL with local image paths.")
    p.add_argument("--input", required=True, help="Path to JSONL file.")
    p.add_argument("--model_id", required=True, help="Local checkpoint path or HF model id.")
    p.add_argument("--hf_repo", required=True, help="HF repo id to push to.")
    p.add_argument("--hf_token", default=None, help="HF write token; if omitted, uses your logged-in HF session if available.")
    p.add_argument("--max_sample_frames", type=int, default=8)
    p.add_argument("--max_image_size", type=int, default=512)

    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=1e-6)
    p.add_argument("--max_completion_length", type=int, default=1024)
    p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--loss_type", choices=["grpo", "dr_grpo", "dapo", "bnpo"], default="dapo")

    p.add_argument("--trust_remote_code", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--logging_steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataloader_num_workers", type=int, default=0)
    return p


def main() -> None:
    args = get_parser().parse_args()

    logger.info("Loading processor: %s", args.model_id)
    proc_kwargs: Dict[str, Any] = {}
    if args.hf_token:
        proc_kwargs["token"] = args.hf_token
    if args.trust_remote_code:
        proc_kwargs["trust_remote_code"] = True
    processor = AutoProcessor.from_pretrained(args.model_id, **proc_kwargs)

    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token

    logger.info("Building dataset...")
    dataset = build_dataset(args.input, args.max_sample_frames, args.max_image_size)

    with tempfile.TemporaryDirectory(prefix="grpo_vlm_out_") as tmp_out:
        grpo_kwargs: Dict[str, Any] = dict(
            output_dir=tmp_out,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.learning_rate,
            bf16=True,
            num_generations=args.num_generations,
            max_completion_length=args.max_completion_length,
            beta=args.beta,
            loss_type=args.loss_type,
            scale_rewards=True,
            save_strategy="no",
            logging_steps=args.logging_steps,
            report_to="none",
            remove_unused_columns=False,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            dataloader_num_workers=args.dataloader_num_workers,
            seed=args.seed,
            use_cache=False,
            push_to_hub=True,
            hub_model_id=args.hf_repo,
            hub_token=args.hf_token,
            hub_strategy="end",
            model_init_kwargs={
                "torch_dtype": torch.bfloat16,
            },
        )

        if args.trust_remote_code:
            grpo_kwargs["model_init_kwargs"]["trust_remote_code"] = True

        grpo_config = GRPOConfig(**grpo_kwargs)

        logger.info("Creating GRPOTrainer...")
        trainer = GRPOTrainer(
            model=args.model_id,
            reward_funcs=reward_func,
            args=grpo_config,
            train_dataset=dataset,
            processing_class=processor,
        )

        if hasattr(trainer.model, "config") and hasattr(trainer.model.config, "use_cache"):
            trainer.model.config.use_cache = False

        logger.info("Starting training...")
        trainer.train()

        logger.info("Pushing model and processor to Hub: %s", args.hf_repo)
        trainer.push_to_hub(commit_message="Completed GRPO VLM training", token=args.hf_token)

    logger.info("Done.")


if __name__ == "__main__":
    main()
    