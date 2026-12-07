"""CPU-only 8B pre-submission audit; never loads weights or submits jobs.

Requires the training environment and qwen-vl-utils==0.0.14 for the VAD
reference collator. Model configuration/tokenizer files must already be local.
"""
import argparse
import ast
from collections import Counter
import json
import logging
import os.path as osp
from pathlib import Path
import sys
from typing import Any, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gu_sft.data import audit, read_data, check_split_overlap
from gu_sft.infer import encode_prompt, parse_prediction
from gu_sft.prepare import sha256
from gu_sft.vision import VISION_DEFAULTS, make_frame_loader, processor_image_kwargs, HandyVQACollator, messages_for


def reference_collator(filename):
    """Execute only the reference's frame functions and collator, never its main."""
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from qwen_vl_utils import process_vision_info
    tree = ast.parse(Path(filename).read_text())
    names = {"extract_frames_from_video", "load_frames_from_dir", "VQADataCollator"}
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    scope = dict(torch=torch, np=np, cv2=cv2, Image=Image, process_vision_info=process_vision_info,
                 osp=osp, Path=Path, List=List, Tuple=Tuple, Any=Any,
                 HAS_CV2=True, HAS_PIL=True, HAS_NUMPY=True, logger=logging.getLogger("vad-reference"))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(filename), "exec"), scope)
    return scope["VQADataCollator"]


def distribution(values):
    ordered = sorted(values)
    return {"min": ordered[0], "median": ordered[len(ordered) // 2],
            "p95": ordered[min(len(ordered) - 1, int(len(ordered) * .95))], "max": ordered[-1]}


def expanded_text(processor, messages, tokens_per_image, generation=False):
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation)
    return text.replace(processor.image_token, processor.image_token * tokens_per_image)


def main():
    import torch
    from PIL import Image
    from accelerate import init_empty_weights
    from qwen_vl_utils import fetch_image
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration, TrainingArguments
    from dataclasses import fields

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processor", required=True)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--prepared-data", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise ValueError("Use a new audit output file")
    torch.set_num_threads(2)
    root, prepared = Path(args.dataset_root), Path(args.prepared_data)
    splits = {s: read_data(prepared / f"{s}.jsonl") for s in ("train", "validation")}
    check_split_overlap(splits["train"], splits["validation"])
    rows = splits["train"] + splits["validation"]
    media = {r["question_id"]: r for r in map(json.loads, (root / "media_manifest.jsonl").read_text().splitlines())}
    prep = json.loads((prepared / "preparation.json").read_text())
    for name in splits:
        assert sha256(prepared / f"{name}.jsonl") == prep["output_sha256"][name]
    for item in media.values():
        assert sha256(root / item["video_path"]) == item["video_sha256"]
    for row in rows:
        assert row["input"] == str((root / media[row["question_id"]]["video_path"]).resolve())
        assert row["video_id"] == media[row["question_id"]]["ego4d_video_id"]
        parse_prediction(row["output"], row)
    print("All media hashes, paths, split metadata and 3,000 parser round trips passed", flush=True)

    config = AutoConfig.from_pretrained(args.processor, local_files_only=True)
    with init_empty_weights():
        model = Qwen3VLForConditionalGeneration(config)
    parameters = sum(t.numel() for t in model.parameters())
    largest = max(sum(t.numel() for t in module.parameters(recurse=False)) for module in model.modules())
    memory = {"parameters": parameters, "largest_module_parameters": largest,
              "bf16_weight_gib": 2 * parameters / 2**30,
              "vision_parameters": sum(t.numel() for t in model.model.visual.parameters()),
              "zero3_optimizer_offload_host_gib_with_1_5_safety": parameters * 16 * 1.5 / 2**30,
              "estimates_exclude_activations_cuda_workspace_and_communication": True,
              "per_gpu_gib": {str(g): {"zero3": (18 * parameters / g + 4 * largest) / 2**30,
                                      "zero3_cpu_optimizer": (2 * parameters / g + 4 * largest) / 2**30}
                              for g in (1, 2, 3, 4, 8)}}
    del model
    current = AutoProcessor.from_pretrained(args.processor, local_files_only=True,
                                            **processor_image_kwargs(VISION_DEFAULTS))
    vad = AutoProcessor.from_pretrained(args.processor, local_files_only=True)
    reference = reference_collator(Path(__file__).resolve().parents[1] / "sft_VAD_updated.py")(vad, 10, 512)
    loader = make_frame_loader(VISION_DEFAULTS)
    current.tokenizer.padding_side = "right"
    collator = HandyVQACollator(current, loader)
    plans, representatives = {}, {}
    for qid, item in media.items():
        meta = item["observed_video_metadata"]
        w, h, count = int(meta["width"]), int(meta["height"]), int(meta["nb_frames"])
        image = Image.new("RGB", (w, h))
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)
        image = fetch_image({"image": image})
        vad_tokens = vad.image_processor.get_number_of_image_patches(image.height, image.width, {}) // 4
        current_tokens = current.image_processor.get_number_of_image_patches(image.height, image.width, {}) // 4
        plans[qid] = {"current": (len(range(0, count, 10)), current_tokens),
                      "vad": (len(range(0, count, 10)), vad_tokens)}
        representatives.setdefault((w, h), qid)

    exact, actual_checks, lengths = {}, [], {}
    for mode, processor in (("current", current), ("vad", vad)):
        lengths[mode] = {}
        for split, records in splits.items():
            stats = []
            for start in range(0, len(records), 64):
                batch = records[start:start + 64]
                full_texts, prefix_texts, prompt_texts = [], [], []
                for row in batch:
                    n, tokens = plans[row["question_id"]][mode]
                    messages = messages_for(row, [None] * n)
                    prefix_texts.append(expanded_text(processor, messages, tokens))
                    prompt_texts.append(expanded_text(processor, messages, tokens, generation=True))
                    messages.append({"role": "assistant", "content": [{"type": "text", "text": row["output"]}]})
                    full_texts.append(expanded_text(processor, messages, tokens))
                full = processor.tokenizer(full_texts, padding=False, truncation=False)["input_ids"]
                prefix = processor.tokenizer(prefix_texts, padding=False, truncation=False)["input_ids"]
                prompts = processor.tokenizer(prompt_texts, padding=False, truncation=False)["input_ids"]
                for row, ids, pre, prompt in zip(batch, full, prefix, prompts):
                    assert ids[:len(pre)] == pre and ids[:len(prompt)] == prompt
                    supervised = processor.tokenizer.decode(ids[len(pre):], skip_special_tokens=False)
                    assert supervised == '<|im_start|>assistant\n' + row["output"] + '<|im_end|>\n'
                    stats.append({"question_id": row["question_id"], "stage": row["_stage"],
                                  "tokens": len(ids), "prompt_tokens": len(prompt),
                                  "target_tokens": len(ids) - len(pre)})
                    if row["question_id"] in representatives.values():
                        exact[(mode, row["question_id"], row["_stage"])] = ids
            lengths[mode][split] = {"rows": len(stats), "tokens": distribution([s["tokens"] for s in stats]),
                                    "prompt_tokens": distribution([s["prompt_tokens"] for s in stats]),
                                    "target_tokens": distribution([s["target_tokens"] for s in stats]),
                                    "by_stage": {stage: distribution([s["tokens"] for s in stats if s["stage"] == stage])
                                                 for stage in ("segment", "narrate", "track", "answer")},
                                    "samples": stats}
            print(mode, split, lengths[mode][split]["tokens"], flush=True)

    # Validate the image-grid calculation against actual RGB processing in both
    # implementations, across every source resolution and all four stages.
    for row in rows:
        if row["question_id"] not in representatives.values():
            continue
        batches = {}
        for mode, c in (("current", collator), ("vad", reference)):
            batch = c([row])
            batches[mode] = batch
            ids = batch["input_ids"][0, batch["attention_mask"][0].bool()].tolist()
            assert ids == exact[(mode, row["question_id"], row["_stage"])]
            processor = current if mode == "current" else vad
            labels = batch["labels"][0]
            target = processor.tokenizer.decode(labels[labels != -100], skip_special_tokens=False)
            assert target == '<|im_start|>assistant\n' + row["output"] + '<|im_end|>\n'
            if mode == "current":
                prompt = encode_prompt(current, loader, row)["input_ids"][0].tolist()
                assert ids[:len(prompt)] == prompt
            actual_checks.append({"mode": mode, "question_id": row["question_id"], "stage": row["_stage"]})
        assert batches["current"].keys() == batches["vad"].keys()
        for key in batches["current"]:
            assert torch.equal(batches["current"][key], batches["vad"][key]), key
    print("Actual RGB collator/reference checks passed:", len(actual_checks), flush=True)

    defaults = {f.name: str(f.default) for f in fields(TrainingArguments)}
    result = {"model_source": json.loads((Path(args.processor) / "audit_source.json").read_text()),
              "model_weights_present_at_configured_path": Path('/scratch/ziyir2/GU_SFT/models/Qwen3-VL-8B-Instruct/model.safetensors.index.json').exists(),
              "splits": {name: audit(records) for name, records in splits.items()},
              "verified_video_hashes": len(media), "parser_round_trips": len(rows),
              "training_arguments_defaults": {k: defaults[k] for k in
                  ("optim", "adam_beta1", "adam_beta2", "adam_epsilon", "lr_scheduler_type", "warmup_ratio", "warmup_steps", "weight_decay", "max_grad_norm")},
              "context_capacity": config.text_config.max_position_embeddings,
              "visual_settings": VISION_DEFAULTS,
              "reference_full_tensor_equality_checks": len(actual_checks) // 2,
              "memory_estimates": memory, "multimodal_token_lengths": lengths,
              "frame_counts": {mode: dict(Counter(str(p[mode][0]) for p in plans.values())) for mode in ("current", "vad")},
              "actual_rgb_checks": actual_checks,
              "length_method": "All rows tokenized with exact image-grid counts; RGB collators cross-checked for every source resolution and stage",
              "vad_reference_sha256": sha256(Path(__file__).resolve().parents[1] / 'sft_VAD_updated.py'),
              "jobs_submitted": False, "weights_loaded": False}
    with output.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print("Audit saved:", output)


if __name__ == "__main__":
    main()
