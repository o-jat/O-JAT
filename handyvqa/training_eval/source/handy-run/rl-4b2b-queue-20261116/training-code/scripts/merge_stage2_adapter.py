#!/usr/bin/env python3
"""One-time PEFT merge. The inference singleton only loads the resulting full model."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Local Qwen3-VL-32B-Instruct directory or Hub ID")
    parser.add_argument("--adapter", default="QiLong26/Qwen3-VL-32B-stage2-SFT-adapter")
    parser.add_argument("--output", default="/scratch/ziyir2/GU_SFT/models/Qwen3-VL-32B-stage2-SFT-merged")
    parser.add_argument("--allow-download", action="store_true", help="Otherwise all weights must already be local/cached")
    parser.add_argument("--device-map", choices=("cpu", "auto"), default="cpu",
                        help="CPU merge needs substantial RAM for the 32B weights and merge buffers")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    staging = output.with_name(output.name + ".merging")
    if output.exists() or staging.exists():
        parser.error("Output or .merging directory already exists; choose a new output path")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    storage = Path(os.environ.get("GU_SFT_STORAGE", "/scratch/ziyir2/GU_SFT"))
    cache = Path(os.environ.get("HF_HOME", str(storage / "cache/huggingface"))) / "hub"
    kwargs = dict(local_files_only=not args.allow_download, cache_dir=str(cache))
    print(f"Loading processor: {args.base}", flush=True)
    processor = AutoProcessor.from_pretrained(args.base, **kwargs)
    print(f"Loading base model on {args.device_map}: {args.base}", flush=True)
    base = AutoModelForImageTextToText.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, device_map=args.device_map, **kwargs
    )
    print(f"Loading adapter: {args.adapter}", flush=True)
    adapted = PeftModel.from_pretrained(base, args.adapter, is_trainable=False, **kwargs)
    print("Merging adapter into full model (safe_merge=True)", flush=True)
    merged = adapted.merge_and_unload(safe_merge=True)
    merged.eval()
    staging.mkdir(parents=True, exist_ok=False)
    print(f"Saving full model to {staging}", flush=True)
    merged.save_pretrained(staging, safe_serialization=True, max_shard_size="5GB")
    processor.save_pretrained(staging)
    # A failed save leaves .merging for inspection, never a partial inference model.
    if not (staging / "config.json").is_file() or (staging / "adapter_config.json").exists():
        raise RuntimeError("Expected a complete merged model, not adapter-only output")
    staging.rename(output)
    print(f"Saved full model: {output}", flush=True)


if __name__ == "__main__":
    main()
