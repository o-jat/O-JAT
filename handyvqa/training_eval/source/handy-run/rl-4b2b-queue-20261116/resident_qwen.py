"""Allocation-local tensor RPC for one resident general Qwen model.

Callers retain their processors and decoding. Only generate() moves to the
resident process, preserving the exact tensors and generation arguments.
"""
import argparse
import io
import json
import os
from pathlib import Path
import select
import socket
import socketserver
import struct
import time
import traceback

MAX_BYTES=2*1024**3

def read_exact(stream,count):
    chunks=[]
    while count:
        block=stream.recv(min(count,1024**2))
        if not block:raise ConnectionError('Resident Qwen connection closed')
        chunks.append(block);count-=len(block)
    return b''.join(chunks)

def receive(stream):
    import torch
    size=struct.unpack('!Q',read_exact(stream,8))[0]
    if size>MAX_BYTES:raise ValueError('Resident Qwen message exceeds 2 GiB')
    return torch.load(io.BytesIO(read_exact(stream,size)),map_location='cpu',weights_only=True)

def send(stream,value):
    import torch
    buffer=io.BytesIO();torch.save(value,buffer);data=buffer.getvalue()
    if len(data)>MAX_BYTES:raise ValueError('Resident Qwen message exceeds 2 GiB')
    stream.sendall(struct.pack('!Q',len(data)));stream.sendall(data)

def tensors_to(value,device):
    import torch
    if isinstance(value,torch.Tensor):return value.detach().to(device)
    if isinstance(value,dict):return {k:tensors_to(v,device) for k,v in value.items()}
    if isinstance(value,list):return [tensors_to(v,device) for v in value]
    if isinstance(value,tuple):return tuple(tensors_to(v,device) for v in value)
    return value

def request(endpoint,model_path,kwargs):
    # There is deliberately no automatic retry: one call must mean one inference.
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as stream:
        stream.settimeout(3600)
        stream.connect(endpoint)
        send(stream,dict(model_path=str(Path(model_path).resolve()),kwargs=tensors_to(kwargs,'cpu'), metadata={k:os.environ.get(k) for k in ('HANDY_SAMPLE_ID','HANDY_TOOL_NAME','HANDY_TOOL_CALL_ID')}))
        result=receive(stream)
    if result.get('error'):raise RuntimeError('Resident Qwen: '+result['error'])
    return result['tokens']

class Service:
    def __init__(self,model,model_path,*,cancel_factory=None):
        self.model=model;self.model_path=str(Path(model_path).resolve())
        self.requests=0;self.cancel_factory=cancel_factory

    def generate(self,payload,connection):
        import torch
        if payload.get('model_path')!=self.model_path:raise ValueError('Requested model differs from resident general 32B')
        kwargs=payload.get('kwargs')
        if not isinstance(kwargs,dict):raise ValueError('Expected generation keyword arguments')
        if 'stopping_criteria' in kwargs:raise ValueError('Caller-supplied stopping objects are not supported by tensor RPC')
        if self.model.device.type == 'cuda':
            free,_=torch.cuda.mem_get_info(self.model.device)
            required = (4 if len(set(map(str, self.model.hf_device_map.values()))) > 1 else 16)*1024**3
            if free < required:raise RuntimeError('Resident GPU has insufficient generation headroom')
            torch.cuda.reset_peak_memory_stats(self.model.device)
        kwargs=tensors_to(kwargs,self.model.device)
        if self.cancel_factory is not None:kwargs['stopping_criteria']=self.cancel_factory(connection)
        self.requests+=1
        with torch.inference_mode():tokens=self.model.generate(**kwargs)
        if not isinstance(tokens,torch.Tensor):raise TypeError('Expected generated token tensor')
        return tokens.detach().cpu()

class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        started=time.monotonic()
        try:
            payload=receive(self.request)
            tokens=self.server.service.generate(payload,self.request)
            send(self.request,dict(tokens=tokens))
            import torch
            memory = {}
            if self.server.service.model.device.type == 'cuda':
                memory = dict(peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3, peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3, free_gib=torch.cuda.mem_get_info()[0]/1024**3)
            print(json.dumps(dict(event='resident_generate',request=self.server.service.requests, metadata=payload.get('metadata'), memory=memory, seconds=time.monotonic()-started)),flush=True)
        except Exception as exc:
            traceback.print_exc()
            try:send(self.request,dict(error=f'{type(exc).__name__}: {exc}'))
            except (OSError,ConnectionError):pass

def cancellation(connection):
    import torch
    from transformers import StoppingCriteria,StoppingCriteriaList
    class Disconnected(StoppingCriteria):
        def __call__(self,input_ids,scores,**kwargs):
            try:
                readable=select.select([connection],[],[],0)[0]
                ended=bool(readable) and not connection.recv(1,socket.MSG_PEEK|socket.MSG_DONTWAIT)
            except OSError:ended=True
            return torch.full((input_ids.shape[0],),ended,dtype=torch.bool,device=input_ids.device)
    return StoppingCriteriaList([Disconnected()])

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--manager',required=True)
    p.add_argument('--socket',required=True);p.add_argument('--ready',required=True);args=p.parse_args()
    import importlib.util
    os.environ['QWEN_MODEL_PATH']=args.model
    # Import the hardware-specific original loader by path, bypassing the client shim.
    spec=importlib.util.spec_from_file_location('_resident_original_loader',args.manager)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    model,_=module.QwenSingleton.get_model_and_processor()
    if any(str(x) in {'cpu','disk'} for x in getattr(model,'hf_device_map',{}).values()):
        raise RuntimeError('Resident 32B must fit on the existing tool GPU allocation')
    service=Service(model,args.model,cancel_factory=cancellation)
    with socketserver.UnixStreamServer(args.socket,Handler) as server:
        os.chmod(args.socket,0o600);server.service=service
        ready=Path(args.ready)
        data=dict(socket=args.socket,model_path=service.model_path,pid=os.getpid(),model_loads=1,
                  visible_gpus=os.environ.get('CUDA_VISIBLE_DEVICES'), job_id=os.environ.get('SLURM_JOB_ID'), node=socket.gethostname().split('.')[0])
        temporary=ready.with_suffix('.tmp');temporary.write_text(json.dumps(data)+'\n');temporary.replace(ready)
        print(json.dumps(dict(event='resident_model_loaded',**data)),flush=True)
        server.serve_forever(poll_interval=0.2)

if __name__=='__main__':main()
