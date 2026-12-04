"""HanDyVQA generation using supplied histories and the SFT visual preprocessing.

Each row is an independent generation from its recorded context. This does not
execute tools or feed gold output into the model. Default: final-answer rows.
"""
import argparse
import json
import math
from pathlib import Path

from .data import STAGES, jsonl_lines, resolve_input_path, tagged_json, validate_answer, question_options
from .vision import VISION_DEFAULTS, make_frame_loader, processor_image_kwargs, messages_for


def read_prompts(filename, video_root=None, input_prefix=None, stage="answer", check_media=True):
    """Accept distilled JSONL or prompt-only rows; never require/use gold output."""
    source = Path(filename).resolve()
    rows, seen = [], set()
    for line_no, line in jsonl_lines(source):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            for key in ("system", "instruction", "input"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"{key} must be a nonempty string")
            history = row.get("history", [])
            if not isinstance(history, list) or len(history) not in range(4):
                raise ValueError("history must contain 0 to 3 pairs")
            for pair in history:
                if (not isinstance(pair, list) or len(pair) != 2
                        or any(not isinstance(s, str) or not s.strip() for s in pair)):
                    raise ValueError("history entries must be two nonempty strings")
            current_stage = STAGES[len(history)]
            if stage != "all" and current_stage != stage:
                continue
            path = resolve_input_path(row["input"], source, video_root, input_prefix)
            if check_media and not path.exists():
                raise ValueError(f"Missing visual input: {path}")
            identity = (str(path), row["system"], row["instruction"], len(history))
            if identity in seen:
                raise ValueError("Duplicate question/round")
            seen.add(identity)
            row.pop("output", None)
            row.update(input=str(path), history=history, _stage=current_stage,
                       _source=f"{source}:{line_no}")
            rows.append(row)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"{source}:{line_no}: {exc}") from exc
    if not rows:
        raise ValueError(f"No {stage} rows in {source}")
    return rows


def parse_prediction(text, row):
    if row["_stage"] == "answer":
        if "<tool>" in text:
            raise ValueError("Expected an answer, received a tool call")
        options = question_options(row)
        return validate_answer(tagged_json(text, "answer"),
                               len(options) if options is not None else None)
    if "<answer>" in text:
        raise ValueError("Expected a tool call, received an answer")
    tool = tagged_json(text, "tool")
    if tool.get("name") != row["_stage"] or not isinstance(tool.get("arguments"), dict):
        raise ValueError(f"Expected a {row['_stage']} tool call")
    return tool


def visual_settings(model, overrides, run_config=None):
    settings = dict(VISION_DEFAULTS)
    if run_config:
        config = Path(run_config)
    else:
        config = Path(model) / "gu_sft_config.json" if model else Path("__no_model__")
        if model and not config.is_file():
            # Checkpoints and older final exports retain their run manifest nearby.
            config = Path(model).parent / "sft_run.json"
    if run_config or config.is_file():
        saved = json.loads(config.read_text(encoding="utf-8"))
        saved = saved.get("arguments", saved)
        # Exports written before VAD alignment used uniform frame sampling.
        settings["vision_preprocessing"] = saved.get("vision_preprocessing", "uniform")
        settings.update({key: saved[key] for key in settings if key in saved})
    settings.update({key: value for key, value in overrides.items() if value is not None})
    for key, value in settings.items():
        if key == "vision_preprocessing":
            if value not in ("vad", "uniform"):
                raise ValueError(f"Invalid visual preprocessing: {value}")
            continue
        if key == "directory_fps" and value is None:
            continue
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid visual setting: {key}")
    if settings["min_pixels"] > settings["max_pixels"]:
        raise ValueError("min_pixels must not exceed max_pixels")
    return settings


def encode_prompt(processor, loader, row):
    frames = loader(row["input"])
    if not frames:
        raise ValueError(f"No images for {row['_source']}")
    messages = messages_for(row, frames)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=frames, padding=True, truncation=False, return_tensors="pt")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="HanDyVQA JSONL, including the supplied observations")
    p.add_argument("--model", help="Trained final/ directory or model ID")
    p.add_argument("--output", help="New predictions JSONL; refuses overwrite")
    p.add_argument("--stage", choices=(*STAGES, "all"), default="answer")
    p.add_argument("--video-root")
    p.add_argument("--input-prefix")
    p.add_argument("--run-config", help="Explicit sft_run.json or gu_sft_config.json")
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--check-data", action="store_true", help="Check prompts without media or ML dependencies")
    p.add_argument("--dry-run", action="store_true", help="Decode and tokenize without loading model weights")
    p.add_argument("--max-new-tokens", type=int, default=2048, help="Generation budget; input is never truncated")
    p.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    for key in VISION_DEFAULTS:
        p.add_argument("--" + key.replace("_", "-"), type=str if key == "vision_preprocessing" else float if key.endswith("fps") else int,
                       help="Override saved training preprocessing")
    args = p.parse_args()
    if args.input_prefix and not args.video_root:
        p.error("--input-prefix requires --video-root")
    if args.max_new_tokens <= 0:
        p.error("--max-new-tokens must be positive")
    if not args.check_data and not args.model:
        p.error("Supply --model for dry-run or inference")
    if not args.check_data and not args.dry_run and not args.output:
        p.error("Supply --output for inference")
    if args.output and Path(args.output).exists():
        p.error("Output already exists; select a new predictions file")
    rows = read_prompts(args.data, args.video_root, args.input_prefix, args.stage, not args.check_data)
    settings = visual_settings(args.model, {key: getattr(args, key) for key in VISION_DEFAULTS}, args.run_config)
    print(json.dumps({"rows": len(rows), "stage": args.stage, "preprocessing": settings,
                      "context": "supplied_history"}), flush=True)
    if args.check_data:
        return
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=not args.allow_download,
                                             **processor_image_kwargs(settings))
    processor.tokenizer.padding_side = "left"
    loader = make_frame_loader(settings)
    if args.dry_run:
        lengths = [int(encode_prompt(processor, loader, row)["attention_mask"].sum()) for row in rows]
        print(json.dumps({"checked": len(lengths), "max_prompt_tokens": max(lengths)}), flush=True)
        return
    import torch
    from transformers import Qwen3VLForConditionalGeneration
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, local_files_only=not args.allow_download, device_map=args.device,
        torch_dtype={"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.precision])
    model.eval()
    model.config.use_cache = True
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        for index, row in enumerate(rows, 1):
            inputs = encode_prompt(processor, loader, row).to(model.device)
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                           use_cache=True, pad_token_id=processor.tokenizer.pad_token_id,
                                           eos_token_id=processor.tokenizer.eos_token_id)
            text = processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:],
                                          skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            record = {"source": row["_source"], "input": row["input"], "instruction": row["instruction"],
                      "stage": row["_stage"], "context": "supplied_history", "response": text}
            for key in ("question_id", "video_id", "narration_uid", "question_type"):
                if key in row:
                    record[key] = row[key]
            try:
                record["prediction"] = parse_prediction(text, row)
                record["valid"] = True
            except ValueError as exc:
                record.update(valid=False, error=str(exc))
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            if index % 10 == 0 or index == len(rows):
                print(f"Generated {index}/{len(rows)} supplied-history rows", flush=True)


if __name__ == "__main__":
    main()
