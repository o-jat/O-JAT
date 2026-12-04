"""Local, serial Qwen3-VL chat endpoint for the native O-VAD workers."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path
import time
import traceback
import uuid


MODEL_ID = 'Qwen/Qwen3-VL-32B-Instruct'


def convert_messages(messages, edge=512):
    from PIL import Image
    converted, images = [], []
    for message in messages:
        content = message['content']
        if isinstance(content, str):
            converted.append(dict(role=message['role'], content=content))
            continue
        blocks = []
        for block in content:
            if block['type'] == 'text':
                blocks.append(block)
            elif block['type'] == 'image_url':
                url = block['image_url']['url']
                if not url.startswith('data:image/') or ';base64,' not in url:
                    raise ValueError('Only inline images are accepted')
                image = Image.open(BytesIO(base64.b64decode(url.split(';base64,', 1)[1]))).convert('RGB')
                image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
                blocks.append(dict(type='image', image=image))
                images.append(image)
            else:
                raise ValueError('Unsupported image/text block')
        converted.append(dict(role=message['role'], content=blocks))
    return converted, images


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--ready', required=True)
    p.add_argument('--port', type=int, default=0)
    args = p.parse_args()
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly the allocated VLM GPU')
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16,
        device_map='cuda:0', attn_implementation='sdpa').eval()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, value):
            data = json.dumps(value, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/v1/models':
                self.reply(200, dict(object='list', data=[dict(id=MODEL_ID, object='model', owned_by='local')]))
            else:
                self.reply(404, dict(error=dict(message='Unknown path')))

        def do_POST(self):
            if self.path != '/v1/chat/completions':
                return self.reply(404, dict(error=dict(message='Unknown path')))
            started = time.monotonic()
            try:
                request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if request.get('model') != MODEL_ID or request.get('stream', False):
                    raise ValueError('Expected the stock 32B model and non-streaming generation')
                messages, images = convert_messages(request['messages'])
                if not images:
                    raise ValueError('Every O-VAD call must include fresh visual evidence')
                limit = request.get('max_tokens', 2048)
                if type(limit) is not int or not 1 <= limit <= 4096:
                    raise ValueError('Invalid generation limit')
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[text], images=images, padding=True, truncation=False,
                                   return_tensors='pt').to(model.device)
                tokens = inputs['input_ids'].shape[1]
                if tokens + limit > model.config.text_config.max_position_embeddings:
                    raise ValueError('Context limit exceeded; evidence will not be truncated')
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=limit, do_sample=False,
                        use_cache=True, pad_token_id=processor.tokenizer.pad_token_id,
                        eos_token_id=processor.tokenizer.eos_token_id)
                suffix = generated[:, tokens:]
                raw = processor.batch_decode(suffix, skip_special_tokens=True,
                                              clean_up_tokenization_spaces=False)[0]
                count = suffix.shape[1]
                self.reply(200, dict(id='chatcmpl-' + uuid.uuid4().hex, object='chat.completion',
                    created=int(time.time()), model=MODEL_ID,
                    choices=[dict(index=0, message=dict(role='assistant', content=raw),
                                  finish_reason='length' if count == limit else 'stop')],
                    usage=dict(prompt_tokens=tokens, completion_tokens=count, total_tokens=tokens+count)))
                print(json.dumps(dict(event='generated', images=len(images), input_tokens=tokens,
                                      output_tokens=count, seconds=time.monotonic()-started)), flush=True)
            except Exception as exc:
                traceback.print_exc()
                self.reply(500, dict(error=dict(message=type(exc).__name__ + ': ' + str(exc), type='generation_error')))

    server = HTTPServer(('127.0.0.1', args.port), Handler)
    path = Path(args.ready)
    path.write_text(json.dumps(dict(endpoint=f'http://127.0.0.1:{server.server_port}/v1',
                                   model=MODEL_ID, model_path=args.model,
                                   gpu=torch.cuda.get_device_name(0), image_max_edge=512)) + '\n')
    server.serve_forever()


if __name__ == '__main__':
    main()
