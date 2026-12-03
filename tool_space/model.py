import os
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

DEFAULT_TOOL_VLM = "Qwen/Qwen3-VL-32B-Instruct"


class ToolModel:
    _model = None
    _processor = None
    _model_id = os.environ.get("TOOL_VLM_MODEL_ID", "").strip() or DEFAULT_TOOL_VLM

    @classmethod
    def get_model_and_processor(cls):
        if cls._model is None or cls._processor is None:
            print(f"Loading tool model: {cls._model_id}")
            cls._processor = AutoProcessor.from_pretrained(cls._model_id)
            cls._model = AutoModelForImageTextToText.from_pretrained(
                cls._model_id, torch_dtype=torch.bfloat16, device_map="auto"
            )
            cls._model.eval()
            dmap = getattr(cls._model, "hf_device_map", None) or {}
            spilled = sorted(
                (k for (k, v) in dmap.items() if str(v) in ("cpu", "disk", "meta"))
            )
            if not dmap:
                spilled = sorted(
                    (
                        n
                        for (n, prm) in cls._model.named_parameters()
                        if prm.device.type in ("meta", "cpu")
                    )
                )
            if spilled:
                raise RuntimeError(
                    f"Tool model has modules outside CUDA devices: {spilled[:3]}"
                )
            devs = (
                sorted({str(v) for v in dmap.values()})
                if dmap
                else sorted({str(prm.device) for prm in cls._model.parameters()})
            )
            print(f"✓ Qwen3-VL fully resident on GPU: {devs}")
        else:
            pass
        return (cls._model, cls._processor)
