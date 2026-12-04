import os
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoProcessor, AutoModelForImageTextToText
from accelerate import init_empty_weights, infer_auto_device_map


def plan_gpu_device_map(model, memory):
    """Use the supplied reserved-memory budgets without balancing them again."""
    device_map = infer_auto_device_map(
        model, max_memory=dict(memory), dtype=torch.bfloat16,
        no_split_module_classes=model._get_no_split_modules('sequential'),
    )
    invalid = {name: str(device) for name, device in device_map.items()
               if not isinstance(device, int) or device not in memory}
    if not device_map or invalid:
        raise RuntimeError('BF16 GPU-only placement rejected before loading weights: ' +
                           json.dumps(dict(max_memory_bytes=memory, invalid_devices=invalid,
                                           device_map=device_map)))
    return device_map


class QwenSingleton:
    _model = None
    _processor = None
    _memory_plan = None
    # Full model exported by scripts/merge_stage2_adapter.py, not an adapter repo.
    _model_id = "/scratch/ziyir2/GU_SFT/models/Qwen3-VL-32B-stage2-SFT-merged"

    @classmethod
    def release(cls):
        """Release the detector before the next independent vision model loads."""
        import gc
        cls._model = cls._processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @classmethod
    def get_model_and_processor(cls):
        """Load a full model once; preserve the original caller interface."""
        if cls._model is None or cls._processor is None:
            model_id = os.environ.get("QWEN_MODEL_PATH", cls._model_id)
            if model_id.startswith("/") and not os.path.isfile(os.path.join(model_id, "config.json")):
                raise FileNotFoundError(
                    f"Full model not found at {model_id}. "
                    "Run scripts/merge_stage2_adapter.py first, or set QWEN_MODEL_PATH "
                    "to a complete merged model directory."
                )
            print(f"Loading Qwen model: {model_id}")
            processor = AutoProcessor.from_pretrained(model_id)
            count=torch.cuda.device_count()
            reserves=json.loads(os.environ.get('HANDY_MODEL_RESERVES_GIB','null'))
            if reserves is None:reserves=[16,4] if count==2 else [20]+[6]*(count-1)
            if len(reserves)!=count:raise ValueError('Model reserve count differs from allocation')
            memory={i:int(torch.cuda.mem_get_info(i)[0]-reserves[i]*2**30) for i in range(count)}
            index=Path(model_id)/'model.safetensors.index.json'
            weights=(sum((Path(model_id)/n).stat().st_size for n in set(json.loads(index.read_text())['weight_map'].values()))
                     if index.exists() else (Path(model_id)/'model.safetensors').stat().st_size)
            if any(v<=0 for v in memory.values()) or sum(memory.values())<weights+2**30:
                raise RuntimeError('Insufficient GPU headroom for BF16 32B server')
            # Build only metadata, then validate the complete map before reading
            # shards. balanced_low_0 would shrink GPU0's already-reserved budget
            # to an exact remainder and make the largest-layer reserve spill.
            with init_empty_weights():
                skeleton = AutoModelForImageTextToText.from_config(
                    AutoConfig.from_pretrained(model_id), dtype=torch.bfloat16)
            skeleton.tie_weights()
            if skeleton._keep_in_fp32_modules:
                raise RuntimeError('Unexpected FP32-only modules require explicit placement accounting')
            device_map = plan_gpu_device_map(skeleton, memory)
            del skeleton
            cls._memory_plan = dict(strategy='sequential_reserved_budgets',
                max_memory_bytes=memory, reserves_gib=reserves, checkpoint_bytes=weights,
                device_map=device_map, cpu_disk_offload=False)
            print(json.dumps(dict(event='gpu_only_model_plan', **cls._memory_plan)), flush=True)
            model = AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=torch.bfloat16,
                device_map=device_map, max_memory=memory
            )
            model.eval()
            cls._model, cls._processor = model, processor
        return cls._model, cls._processor
