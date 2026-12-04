import os

import torch
from transformers import AutoProcessor, AutoModelForImageTextToText


class QwenSingleton:
    _model = None
    _processor = None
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
            model = AutoModelForImageTextToText.from_pretrained(
                model_id, torch_dtype=torch.bfloat16,
                device_map=os.environ.get("QWEN_DEVICE_MAP", "auto")
            )
            model.eval()
            cls._model, cls._processor = model, processor
        return cls._model, cls._processor
