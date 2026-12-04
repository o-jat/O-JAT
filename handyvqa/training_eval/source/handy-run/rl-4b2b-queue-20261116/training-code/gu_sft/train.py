"""Full-parameter Qwen3-VL SFT with optional DeepSpeed, local models by default."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from .data import STAGES, read_data, audit, check_split_overlap
from .vision import VISION_DEFAULTS, make_frame_loader, processor_image_kwargs, HandyVQACollator

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-data", required=True)
    p.add_argument("--eval-data", help="Separate, four-round distilled validation JSONL")
    p.add_argument("--video-root", help="Base for relative input paths; default: each JSONL directory")
    p.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct", help="Local model path or HF model ID")
    p.add_argument("--output-dir", help="New local training directory; fill before training")
    p.add_argument("--check-data", action="store_true", help="Validate data only; no ML dependencies")
    p.add_argument("--dry-run", action="store_true", help="Check all batches with processor; no model weights")
    p.add_argument("--dry-run-report", help="New JSON report of multimodal token lengths")
    p.add_argument("--local-files-only", action="store_true", default=True, help="Default: never download models")
    p.add_argument("--allow-download", dest="local_files_only", action="store_false")
    p.add_argument("--input-prefix", help="Old absolute video prefix to replace with --video-root")
    p.add_argument("--skip-media-check", action="store_true", help="Only with --check-data: schema/trajectory audit without videos")
    p.add_argument("--max-steps", type=int, default=-1, help="Positive value overrides epochs; useful for smoke tests")
    p.add_argument("--vision-preprocessing", choices=("vad", "uniform"), default="vad")
    p.add_argument("--sample-interval", type=int, default=10, help="VAD: take every Nth source frame; no frame cap")
    p.add_argument("--max-image-size", type=int, default=512, help="VAD: thumbnail longest edge before Qwen vision preprocessing")
    p.add_argument("--sample-fps", type=float, default=2.0, help="Legacy uniform mode only")
    p.add_argument("--max-frames", type=int, default=16)
    p.add_argument("--min-pixels", type=int, default=4096)
    p.add_argument("--max-pixels", type=int, default=262144)
    p.add_argument("--max-length", type=int, default=0, help="Optional token-length guard; 0 disables it (no truncation)")
    p.add_argument("--directory-fps", type=float, help="FPS of pre-extracted frame directories")
    p.add_argument("--frame-cache-size", type=int, default=2, help="Videos cached per worker/rank")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--learning-rate", type=float, default=5e-6)
    p.add_argument("--warmup-ratio", type=float, default=0.0)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--lr-scheduler", choices=("linear", "cosine"), default="linear")
    p.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--attention", choices=("sdpa", "eager", "flash_attention_2"), default="sdpa")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--eval-steps", type=int, default=100)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--save-total-limit", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume-from-checkpoint", help="Explicit Trainer checkpoint directory")
    p.add_argument("--deepspeed", help="Optional DeepSpeed config JSON; select for your GPUs")
    args = p.parse_args()
    if args.skip_media_check and not args.check_data:
        p.error("--skip-media-check is only allowed with --check-data")
    if args.dry_run_report and not args.dry_run:
        p.error("--dry-run-report requires --dry-run")
    if args.input_prefix and not args.video_root:
        p.error("--input-prefix requires --video-root")
    if args.max_steps != -1 and args.max_steps <= 0:
        p.error("--max-steps must be positive or -1")
    for name in ("sample_interval", "max_image_size", "sample_fps", "max_frames", "min_pixels", "max_pixels", "batch_size",
                 "grad_accum", "epochs", "learning_rate", "save_steps", "eval_steps", "logging_steps", "save_total_limit"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive and finite")
    if (args.min_pixels > args.max_pixels or args.frame_cache_size < 0 or args.workers < 0 or args.max_length < 0
            or not 0 <= args.warmup_ratio <= 1 or not math.isfinite(args.weight_decay) or args.weight_decay < 0):
        p.error("Invalid pixel limits, cache size, workers, max length, warmup ratio, or weight decay")
    if args.directory_fps is not None and (not math.isfinite(args.directory_fps) or args.directory_fps <= 0):
        p.error("--directory-fps must be positive and finite")
    if not args.check_data and not args.model:
        p.error("Supply --model for dry-run or training")
    if not args.check_data and not args.dry_run and not args.output_dir:
        p.error("Supply --output-dir for training")
    return args


def main():
    args = parse_args()
    train = read_data(args.train_data, args.video_root, args.input_prefix, not args.skip_media_check)
    evaluation = read_data(args.eval_data, args.video_root, args.input_prefix, not args.skip_media_check) if args.eval_data else []
    summaries = {"train": audit(train)}
    if evaluation:
        summaries["validation"] = audit(evaluation)
        check_split_overlap(train, evaluation)
    print(json.dumps(summaries, indent=2), flush=True)
    if args.check_data:
        return
    manifest = {"supervision": "current_assistant_with_header", "arguments": vars(args), "data": summaries,
                "world_size": int(os.environ.get("WORLD_SIZE", "1")),
                "deepspeed_config": json.loads(Path(args.deepspeed).read_text()) if args.deepspeed else None,
                "sha256": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                           for name in (args.train_data, args.eval_data) if name}}
    if not args.dry_run:
        output = Path(args.output_dir)
        if output.exists() and any(output.iterdir()) and not args.resume_from_checkpoint:
            raise ValueError("Output directory is not empty; select a new directory or explicitly resume")
        if args.resume_from_checkpoint:
            checkpoint = Path(args.resume_from_checkpoint).resolve()
            if checkpoint.parent != output.resolve() or not (checkpoint / "trainer_state.json").is_file():
                raise ValueError("Resume requires a Trainer checkpoint inside the original output directory")
            manifest_path = output / "sft_run.json"
            if not manifest_path.exists():
                raise ValueError("Missing original sft_run.json")
            original = json.loads(manifest_path.read_text())
            if original.get("supervision") != manifest["supervision"]:
                raise ValueError("Resume supervision changed; start a new run for assistant-header supervision")
            if original.get("world_size") != manifest["world_size"] or original.get("deepspeed_config") != manifest["deepspeed_config"]:
                raise ValueError("Resume requires the same world size and DeepSpeed configuration")
            if original["sha256"] != manifest["sha256"]:
                raise ValueError("Resume requires the same dataset snapshot")
            original_args = dict(original["arguments"])
            # Old checkpoints predate the VAD mode and must retain uniform sampling.
            original_args.setdefault("vision_preprocessing", "uniform")
            original_args.setdefault("sample_interval", 10)
            original_args.setdefault("max_image_size", 512)
            for key in ("model", "vision_preprocessing", "sample_interval", "max_image_size",
                        "sample_fps", "max_frames", "min_pixels", "max_pixels", "max_length",
                        "directory_fps", "video_root", "input_prefix", "precision", "batch_size", "grad_accum", "seed",
                        "learning_rate", "warmup_ratio", "weight_decay", "lr_scheduler"):
                if original_args[key] != vars(args)[key]:
                    raise ValueError(f"Resume configuration changed: {key}")
    from transformers import AutoProcessor
    visual = {key: vars(args)[key] for key in VISION_DEFAULTS}
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=args.local_files_only,
                                             **processor_image_kwargs(visual))
    processor.tokenizer.padding_side = "right"
    if processor.tokenizer.pad_token_id is None:
        raise ValueError("The model tokenizer must define a pad token")
    loader = make_frame_loader(visual, args.frame_cache_size)
    collator = HandyVQACollator(processor, loader, args.max_length)
    if args.dry_run:
        if args.dry_run_report and Path(args.dry_run_report).exists():
            raise ValueError("Dry-run report already exists")
        reports = []
        for split, rows in (("train", train), ("validation", evaluation)):
            lengths, targets = [], []
            samples = []
            for start in range(0, len(rows), args.batch_size):
                selected = rows[start:start + args.batch_size]
                batch = collator(selected)
                batch_lengths = batch["attention_mask"].sum(dim=1).tolist()
                batch_targets = (batch["labels"] != -100).sum(dim=1).tolist()
                lengths.extend(batch_lengths)
                targets.extend(batch_targets)
                samples.extend({"question_id": row.get("question_id"), "stage": row["_stage"],
                                "tokens": length, "target_tokens": target}
                               for row, length, target in zip(selected, batch_lengths, batch_targets))
                if len(lengths) % 100 == 0:
                    print(f"{split}: decoded/tokenized {len(lengths)}/{len(rows)} rows", flush=True)
            if lengths:
                ordered = sorted(lengths)
                report = {"split": split, "checked": len(lengths), "max_tokens": max(lengths),
                          "median_tokens": ordered[len(ordered) // 2],
                          "p95_tokens": ordered[min(len(ordered) - 1, int(len(ordered) * .95))],
                          "min_target_tokens": min(targets), "max_target_tokens": max(targets)}
                print(json.dumps(report), flush=True)
                reports.append({**report, "samples": samples})
        if args.dry_run_report:
            with Path(args.dry_run_report).open("x") as stream:
                stream.write(json.dumps({"manifest": manifest, "splits": reports}, indent=2) + "\n")
        return

    import torch
    from transformers import Qwen3VLForConditionalGeneration, Trainer, TrainerCallback, TrainingArguments, set_seed

    from .rl_checkpoint import CompleteCheckpointMixin
    from .allocation_checkpoint import make_callback, write_progress
    class CompleteTrainer(CompleteCheckpointMixin, Trainer):
        pass

    class SaveLastStep(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step >= state.max_steps:
                control.should_save = True
            return control

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a GPU allocation; use --check-data on the login node")
    set_seed(args.seed)
    # Construct TrainingArguments first so ZeRO-3 can initialize model loading.
    training_args = TrainingArguments(
        output_dir=str(output), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio, weight_decay=args.weight_decay, lr_scheduler_type=args.lr_scheduler,
        bf16=args.precision == "bf16", fp16=args.precision == "fp16",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False, dataloader_num_workers=args.workers,
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=args.save_total_limit,
        eval_strategy="steps" if evaluation else "no", eval_steps=args.eval_steps,
        logging_steps=args.logging_steps, report_to="none", push_to_hub=False,
        prediction_loss_only=True, seed=args.seed, data_seed=args.seed,
        ddp_find_unused_parameters=False, deepspeed=args.deepspeed,
        label_names=["labels"],
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        # Native fp16 AMP needs fp32 trainable parameters for GradScaler.
        # DeepSpeed manages its own parameter precision when enabled.
        args.model, torch_dtype=torch.bfloat16 if args.precision == "bf16" else torch.float32,
        attn_implementation=args.attention, local_files_only=args.local_files_only)
    model.config.use_cache = False
    eval_sets = {stage: [r for r in evaluation if r["_stage"] == stage] for stage in STAGES} if evaluation else None
    trainer = CompleteTrainer(model=model, args=training_args, train_dataset=train,
                      eval_dataset=eval_sets, data_collator=collator, processing_class=processor,
                      callbacks=[SaveLastStep(), make_callback()])
    if trainer.is_world_process_zero():
        output.mkdir(parents=True, exist_ok=True)
        manifest_path = output / "sft_run.json"
        if not args.resume_from_checkpoint:
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_state()
    trainer.save_metrics("train", result.metrics)
    progress = write_progress(output, trainer.state, trainer.accelerator)
    if not progress["complete"]:
        print("Allocation slice finished; complete optimizer checkpoint saved for continuation", flush=True)
        return
    if evaluation:
        trainer.save_metrics("eval", trainer.evaluate())
    model.config.use_cache = True
    trainer.save_model(str(output / "final"))
    if trainer.is_world_process_zero():
        processor.save_pretrained(output / "final")
        (output / "final" / "gu_sft_config.json").write_text(
            json.dumps(visual, indent=2) + "\n",
            encoding="utf-8")


if __name__ == "__main__":
    main()
