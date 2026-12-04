"""CPU-only checkpoint/schema and DeepSpeed configuration checks; no training.

Run after exporting configs/train.env in the installed training environment.
"""
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, Qwen3VLForConditionalGeneration, TrainingArguments, get_scheduler
from transformers.integrations.deepspeed import HfTrainerDeepSpeedConfig, unset_hf_deepspeed_config
from deepspeed.runtime.zero.config import DeepSpeedZeroConfig
from deepspeed.ops.op_builder import CPUAdamBuilder


def main():
    torch.set_num_threads(2)
    model_path = Path(os.environ["MODEL_PATH"])
    storage = Path(os.environ["GU_SFT_STORAGE"])
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    manifest = json.loads((model_path / "download_manifest.json").read_text())
    assert manifest["repo_id"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert config.model_type == "qwen3_vl"
    with init_empty_weights():
        model = Qwen3VLForConditionalGeneration(config)
    expected = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    parameters = sum(value.numel() for value in model.parameters())
    del model
    index = json.loads((model_path / "model.safetensors.index.json").read_text())
    shapes, dtypes = {}, set()
    for shard in sorted(set(index["weight_map"].values())):
        with safe_open(model_path / shard, framework="pt", device="cpu") as checkpoint:
            for key in checkpoint.keys():
                assert key not in shapes and index["weight_map"][key] == shard
                tensor = checkpoint.get_slice(key)
                shapes[key] = tuple(tensor.get_shape())
                dtypes.add(tensor.get_dtype())
    assert shapes == expected, "Checkpoint tensor names/shapes do not match installed model implementation"
    assert dtypes == {"BF16"}
    assert parameters == 8767123696
    print(f"Checkpoint matches installed implementation: {len(shapes)} BF16 tensors, {parameters:,} parameters", flush=True)

    # Use real Trainer defaults on CPU, then supply the planned world size to
    # the config resolver. This does not initialize distributed workers/engines.
    args = TrainingArguments(
        output_dir=str(storage / "runs" / os.environ["RUN_NAME"]), use_cpu=True, bf16=True,
        learning_rate=float(os.environ["LEARNING_RATE"]),
        per_device_train_batch_size=int(os.environ["BATCH_SIZE"]),
        gradient_accumulation_steps=int(os.environ["GRAD_ACCUM"]),
        num_train_epochs=float(os.environ["EPOCHS"]),
        warmup_ratio=float(os.environ["WARMUP_RATIO"]), weight_decay=float(os.environ["WEIGHT_DECAY"]),
        lr_scheduler_type=os.environ["LR_SCHEDULER"], report_to="none")
    proxy = SimpleNamespace(**vars(args))
    proxy.world_size = int(os.environ["NPROC_PER_NODE"])
    proxy.get_warmup_steps = args.get_warmup_steps
    assert proxy.world_size == 2
    rows = sum(bool(line.strip()) for line in Path(os.environ["TRAIN_DATA"]).read_text().splitlines())
    batch = proxy.world_size * args.per_device_train_batch_size * args.gradient_accumulation_steps
    steps = math.ceil(rows / batch)
    ds = HfTrainerDeepSpeedConfig(os.environ["DS_CONFIG"])
    ds.trainer_config_process(proxy)
    ds.trainer_config_finalize(proxy, SimpleNamespace(config=config), steps)
    zero = DeepSpeedZeroConfig(**ds.config["zero_optimization"])
    assert zero.stage == 3 and zero.offload_optimizer.device == "cpu" and zero.offload_param is None
    assert ds.config["train_batch_size"] == 16 and ds.config["bf16"]["enabled"]
    assert ds.config["optimizer"]["params"]["weight_decay"] == 0
    # Load the extension without updating any model or taking an optimizer step.
    extension = CPUAdamBuilder().load(verbose=False)
    assert hasattr(extension, "create_adam")
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=args.learning_rate, weight_decay=0)
    scheduler = get_scheduler(args.lr_scheduler_type, optimizer, num_warmup_steps=args.get_warmup_steps(steps),
                              num_training_steps=steps)
    assert scheduler.get_last_lr() == [5e-6]
    assert scheduler.lr_lambdas[0](steps) == 0
    output = Path(args.output_dir)
    assert not output.exists() or not any(output.iterdir()), "Fresh run output directory is not empty"
    report = {"model": manifest["repo_id"], "revision": manifest["revision"], "parameters": parameters,
              "checkpoint_tensor_shapes_checked": len(shapes), "checkpoint_dtypes": sorted(dtypes),
              "resolved_deepspeed": ds.config, "cpu_adam_extension_load": "passed",
              "global_batch": batch, "expected_optimizer_steps": steps,
              "scheduler": str(args.lr_scheduler_type), "warmup_steps": args.get_warmup_steps(steps),
              "initial_lr": scheduler.get_last_lr()[0], "final_lr_factor": scheduler.lr_lambdas[0](steps),
              "fresh_output_directory": str(output), "jobs_submitted": False,
              "training_started": False, "gpu_execution_tested": False}
    target = storage / "logs" / "8b-final-setup-check.json"
    with target.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    unset_hf_deepspeed_config()
    print(f"Resolved ZeRO-3 CPU optimizer offload: batch {batch}, {steps} steps, zero warmup; extension load passed", flush=True)
    print(f"Report: {target}", flush=True)


if __name__ == "__main__":
    main()
