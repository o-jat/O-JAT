"""Verify BF16 32B inference across two A40 GPUs before enabling evaluations."""
import json
import os
from pathlib import Path
from PIL import Image
import torch
from qwen_manager import QwenSingleton

D = Path(__file__).resolve().parent
assert torch.cuda.device_count() == 2
assert all(torch.cuda.get_device_capability(i) == (8, 6) for i in range(2))
model, processor = QwenSingleton.get_model_and_processor()
assert not any(str(v) in ('cpu', 'disk') for v in model.hf_device_map.values())
messages = [dict(role='user', content=[dict(type='image', image=Image.new('RGB', (224, 224), 'red')),
    dict(type='text', text='Name the color in this image.')])]
inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors='pt').to(model.device)
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=16, do_sample=False)
text = processor.batch_decode(output[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)[0]
assert text.strip(), 'Empty generated response'
result = dict(model=os.environ['QWEN_MODEL_PATH'], dtype=str(model.dtype), device_map=model.hf_device_map, response=text)
(D/'validation/model.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result), flush=True)
