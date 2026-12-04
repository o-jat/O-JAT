#!/usr/bin/env python3
"""One frozen Qwen judge on a dedicated GPU, shared by local training ranks."""
import argparse
from http.server import BaseHTTPRequestHandler,HTTPServer
import json
import os
from pathlib import Path
import secrets
import sqlite3
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gu_sft.rl_judge import (PROMPT,judge_configuration,parse_judge_output,
                             request_digest,validate_receipt,JudgeContextLimit,unscorable_receipt)


class CachedJudge:
    def __init__(self,configuration,cache,journal,generate):
        self.configuration,self.journal,self.generate = configuration,Path(journal),generate
        Path(cache).parent.mkdir(parents=True,exist_ok=True)
        self.connection = sqlite3.connect(cache,timeout=60)
        self.connection.execute('CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, receipt TEXT NOT NULL)')

    def score(self,item):
        # Only the four named text fields are accepted by the model prompt.
        if set(item) != {'question','options','gold_option','report'}:
            raise ValueError('Invalid judge input fields')
        if (not isinstance(item['question'],str) or not item['question'].strip()
                or not isinstance(item['options'],list) or not item['options']
                or any(not isinstance(x,str) or not x.strip() for x in item['options'])
                or item['gold_option'] not in item['options'] or not isinstance(item['report'],str)):
            raise ValueError('Invalid judge input types or gold option')
        key = request_digest(item,self.configuration)
        hit = self.connection.execute('SELECT receipt FROM scores WHERE key=?',(key,)).fetchone()
        if hit:
            receipt = json.loads(hit[0])
            validate_receipt(item,receipt,self.configuration)
            return receipt
        messages = [dict(role='system',content=PROMPT),
                    dict(role='user',content=json.dumps(item,ensure_ascii=False))]
        attempts = []
        for attempt in range(self.configuration['invalid_output_retries']+1):
            try:
                raw = self.generate(messages)
            except JudgeContextLimit as exc:
                return self.unscorable(item,attempts,'context_limit',exc)
            except Exception as exc:
                # Only actual CUDA OOM is recoverable here. Device errors,
                # corrupt model state and programmer errors must stay visible.
                import torch
                if not isinstance(exc,torch.cuda.OutOfMemoryError):
                    raise
                torch.cuda.empty_cache()
                return self.unscorable(item,attempts,'out_of_memory',exc)
            if not isinstance(raw,str):
                raise TypeError('Judge generator must return decoded text')
            attempts.append(raw)
            try:
                value = parse_judge_output(raw,self.configuration.get('output_format','score_reason_json'))
                break
            except (ValueError,TypeError) as exc:
                if attempt == self.configuration['invalid_output_retries']:
                    if self.configuration.get('unscorable_policy')=='mask_entire_prompt_group_v1':
                        return self.unscorable(item,attempts,'invalid_output',exc)
                    raise ValueError('Frozen judge repeatedly returned invalid score output') from exc
                repair = ('Return only one number from 0 to 1 with at most two decimal places. '
                          'No JSON object, reason, explanation, Markdown, or tags. Follow the original rubric.'
                          if self.configuration.get('output_format')=='score_only' else
                          'Return only one JSON object with exactly score and reason. score must be a finite number from 0 to 1 with at most two decimal places. Follow the original rubric.')
                messages.extend([dict(role='assistant',content=raw),dict(role='user',content=repair)])
        receipt = dict(**value,configuration=self.configuration,request_sha256=key,raw_attempts=attempts)
        validate_receipt(item,receipt,self.configuration)
        self.append(dict(input=item,receipt=receipt,time=time.time()))
        self.connection.execute('INSERT INTO scores VALUES (?,?)',(key,json.dumps(receipt,ensure_ascii=False)))
        self.connection.commit()
        return receipt

    def unscorable(self,item,attempts,kind,error):
        receipt=unscorable_receipt(item,self.configuration,attempts,kind,error)
        validate_receipt(item,receipt,self.configuration)
        # Never cache a transient failure as a permanent answer score.
        self.append(dict(input=item,receipt=receipt,time=time.time()))
        print(f'JUDGE_UNSCORABLE: {kind}; rollout group will be excluded from loss',flush=True)
        return receipt

    def append(self,row):
        self.journal.parent.mkdir(parents=True,exist_ok=True)
        with self.journal.open('a') as stream:
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            stream.flush()
            os.fsync(stream.fileno())


def load_generator(model_path,configuration,device='cuda:0',precision='bf16'):
    import torch
    from transformers import AutoConfig,AutoTokenizer,AutoModelForCausalLM,Qwen3VLForConditionalGeneration
    cpu = device == 'cpu'
    if not cpu and torch.cuda.device_count()<1:
        raise ValueError('Report judge must see dedicated GPUs')
    # Check the allocated card before loading a 62-GiB BF16 judge. Do not
    # silently quantize it or share a policy GPU to make it fit.
    index=Path(model_path)/'model.safetensors.index.json'
    weight_bytes=json.loads(index.read_text()).get('metadata',{}).get('total_size',0) if index.exists() else 0
    free,total=(None,None) if cpu else tuple(sum(torch.cuda.mem_get_info(i)[k] for i in range(torch.cuda.device_count())) for k in (0,1))
    if not cpu and weight_bytes and free < weight_bytes+8*2**30:
        raise RuntimeError('Dedicated judge GPU has insufficient free memory for BF16 weights plus scratch space')
    config = AutoConfig.from_pretrained(model_path,local_files_only=True)
    cls = Qwen3VLForConditionalGeneration if config.model_type=='qwen3_vl' else AutoModelForCausalLM
    dtype = torch.float32 if precision == 'fp32' else torch.bfloat16
    load_kwargs = dict(attn_implementation='sdpa') if cpu else {}
    if cpu:
        model = cls.from_pretrained(model_path,dtype=dtype,local_files_only=True,**load_kwargs).to(device)
    else:
        model = cls.from_pretrained(model_path,dtype=dtype,local_files_only=True,device_map='auto',
            max_memory={i:torch.cuda.mem_get_info(i)[0]-4*2**30 for i in range(torch.cuda.device_count())})
        if any(str(v) in ('cpu','disk') for v in model.hf_device_map.values()):
            raise RuntimeError('Judge must fit entirely on its dedicated GPUs')
        device = model.device
    model.eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    print(json.dumps(dict(judge_device=str(device),precision=precision,
                          judge_gpu=None if cpu else torch.cuda.get_device_name(0),
                          total_gib=None if cpu else total/2**30,
                          weights_gib=weight_bytes/2**30,allocated_gib=None if cpu else torch.cuda.memory_allocated()/2**30,
                          max_input_tokens=configuration['max_input_tokens'],batch_size=1)),flush=True)

    def generate(messages):
        text = tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,
                                             enable_thinking=False)
        inputs = tokenizer(text,return_tensors='pt',truncation=False,add_special_tokens=False)
        if inputs['input_ids'].shape[1] > configuration['max_input_tokens']:
            raise JudgeContextLimit('Judge input exceeds the frozen context budget; refusing to truncate evidence')
        inputs = {key:value.to(device) for key,value in inputs.items()}
        with torch.inference_mode():
            ids = model.generate(**inputs,do_sample=False,max_new_tokens=configuration['max_new_tokens'],
                                 use_cache=True,pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(ids[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True).strip()
    return generate


def serve(judge,state_file):
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def reply(self,status,value):
            payload = json.dumps(value,ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError,ConnectionResetError):
                # A timed-out client may retry; successful scores are cached.
                pass

        def do_GET(self):
            if self.headers.get('Authorization') != 'Bearer '+token:
                return self.reply(403,dict(error='Unauthorized'))
            self.reply(200,dict(configuration=judge.configuration,ready=True))

        def do_POST(self):
            if self.path!='/score' or self.headers.get('Authorization') != 'Bearer '+token:
                return self.reply(403,dict(error='Unauthorized'))
            try:
                size = int(self.headers.get('Content-Length','0'))
                if not 0 < size <= 2**20:
                    raise ValueError('Invalid request size')
                body = json.loads(self.rfile.read(size))
                items = body['items']
                if not isinstance(items,list) or not 1 <= len(items) <= 8:
                    raise ValueError('Judge batches must contain 1 to 8 reports')
                self.reply(200,dict(results=[judge.score(item) for item in items]))
            except Exception as exc:
                print(f'JUDGE_REQUEST_FAILED: {type(exc).__name__}: {exc}',flush=True)
                self.reply(503,dict(error=f'{type(exc).__name__}: {exc}'))

    server = HTTPServer(('127.0.0.1',0),Handler)
    state = dict(url=f'http://127.0.0.1:{server.server_port}',token=token,
                 pid=os.getpid(),configuration=judge.configuration)
    path = Path(state_file)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state,indent=2)+'\n')
    temporary.chmod(0o600)
    os.replace(temporary,path)
    print('Frozen report judge ready',flush=True)
    server.serve_forever()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--cache',required=True)
    p.add_argument('--journal',required=True)
    p.add_argument('--state-file',required=True)
    p.add_argument('--device',choices=('cuda:0','cpu'),default='cuda:0')
    p.add_argument('--precision',choices=('bf16','fp32'),default='bf16')
    args = p.parse_args()
    configuration = judge_configuration(args.model)
    if args.device == 'cpu' or args.precision != 'bf16':
        generate = load_generator(args.model,configuration,device=args.device,precision=args.precision)
    else:
        generate = load_generator(args.model,configuration)
    judge = CachedJudge(configuration,args.cache,args.journal,generate)
    # Score only real final-answer reports requested by training. Startup
    # checks model/runtime configuration; it does not invent scored reports.
    serve(judge,args.state_file)


if __name__=='__main__':
    main()
