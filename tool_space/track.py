import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple
import torch
from PIL import Image
from tool_space.model import ToolModel

logger = logging.getLogger(__name__)


class TrackTool:

    def __init__(
        self,
        adapter_id: str,
        hf_token: Optional[str] = None,
        max_frames: int = 8,
        max_image_size: int = 512,
        max_new_tokens: int = 12288,
    ):
        self.adapter_id = adapter_id
        self.hf_token = hf_token
        self.max_frames = max_frames
        self.max_image_size = max_image_size
        self.max_new_tokens = max_new_tokens
        self.model = None
        self.processor = None

    def load(self):
        from peft import PeftModel

        base, processor = ToolModel.get_model_and_processor()
        if str(self.adapter_id).strip().lower() in ("", "none", "base", "null"):
            self.adapter_id = "base"
            self.model = base
            self.processor = processor
            logger.info(
                "track runs ADAPTER-FREE on the resident base 32B (hint-free environment; no LoRA injected)."
            )
            return
        logger.info(
            "Loading track specialist adapter %s onto the resident 32B …",
            self.adapter_id,
        )
        kw = {"token": self.hf_token} if self.hf_token else {}
        peft_model = PeftModel.from_pretrained(base, self.adapter_id, **kw)
        peft_model.eval()
        peft_model.disable_adapter_layers()
        self.model = peft_model
        self.processor = processor
        lora_params = [
            (n, p) for (n, p) in peft_model.named_parameters() if "lora_" in n
        ]
        for _, p in lora_params:
            p.data = p.data.to(torch.bfloat16)
        stray = sorted(
            (n for (n, p) in lora_params if p.device.type in ("cpu", "meta"))
        )
        if stray:
            raise RuntimeError(
                f"track adapter {self.adapter_id}: {len(stray)} LoRA tensor(s) on cpu/meta (first: {stray[0]}). The adapter must sit on the same devices as the base it wraps."
            )
        n_lora = sum(
            (1 for (n, _) in peft_model.named_modules() if n.endswith("lora_A.default"))
        )
        devs = sorted({str(p.device) for (_, p) in lora_params})
        logger.info(
            "track specialist ready: %d LoRA modules (%d tensors, bf16) on %s, adapter DISABLED (enabled only inside the track tool).",
            n_lora,
            len(lora_params),
            devs,
        )
        if n_lora != 448:
            logger.warning(
                "Expected 448 LoRA modules (64 layers x 7 projections), got %d. Check the adapter matches this base.",
                n_lora,
            )

    @torch.no_grad()
    def generate_state_changes(
        self, frames: List[Image.Image], objects: List[str]
    ) -> Tuple[Optional[dict], str]:
        from tool_space.track_prompts import (
            TRACK_SYSTEM_PROMPT,
            TRACK_INSTRUCTION_PROMPT,
        )

        instruction = TRACK_INSTRUCTION_PROMPT.format(
            objects=json.dumps(objects, ensure_ascii=False)
        )
        content: List[Dict[str, Any]] = [
            {"type": "image", "image": im} for im in frames
        ]
        content.append({"type": "text", "text": instruction})
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": TRACK_SYSTEM_PROMPT}],
            },
            {"role": "user", "content": content},
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text],
            images=frames if frames else None,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)
        _peft = hasattr(self.model, "enable_adapter_layers")
        if _peft:
            self.model.enable_adapter_layers()
        try:
            gen = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )
        finally:
            if _peft:
                self.model.disable_adapter_layers()
        trimmed = [o[len(i) :] for (i, o) in zip(inputs.input_ids, gen)]
        raw = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return (_extract_tagged_json(raw, "state"), raw)


def _extract_tagged_json(text: str, tag: str) -> Optional[dict]:
    m = re.search(f"<{tag}>\\s*(.*?)\\s*</{tag}>", text, re.DOTALL)
    if not m:
        m2 = re.search("\\{.*\\}", text, re.DOTALL)
        raw = m2.group(0) if m2 else None
    else:
        raw = re.sub(
            "^```(?:json)?\\s*|\\s*```$", "", m.group(1).strip(), flags=re.IGNORECASE
        ).strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None
