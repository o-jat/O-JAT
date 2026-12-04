"""One full BF16 32B server on an explicitly reserved GPU group."""
import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import socket
import socketserver
import torch

D=Path(__file__).resolve().parent
R=D

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--ready',required=True)
    p.add_argument('--socket',required=True);a=p.parse_args()
    spec=importlib.util.spec_from_file_location('rpc',R/'resident_qwen.py');rpc=importlib.util.module_from_spec(spec);spec.loader.exec_module(rpc)
    spec=importlib.util.spec_from_file_location('loader',R/'qwen_manager.py');loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader)
    os.environ.update(QWEN_MODEL_PATH=a.model,QWEN_DEVICE_MAP='sequential' if torch.cuda.device_count()>1 else 'cuda:0')
    assert torch.cuda.device_count() >= 1, 'Need an assigned tool GPU'
    before=[dict(uuid=str(torch.cuda.get_device_properties(i).uuid),free_bytes=torch.cuda.mem_get_info(i)[0],total_bytes=torch.cuda.mem_get_info(i)[1]) for i in range(torch.cuda.device_count())]
    model,_=loader.QwenSingleton.get_model_and_processor()
    assert not any(str(x) in ('cpu','disk') for x in model.hf_device_map.values()), 'BF16 server cannot offload to CPU/disk'
    class Handler(rpc.Handler):
        def handle(self):
            try:super().handle()
            finally:gc.collect();torch.cuda.empty_cache()
    with socketserver.UnixStreamServer(a.socket,Handler) as server:
        os.chmod(a.socket,0o600);server.service=rpc.Service(model,a.model,cancel_factory=rpc.cancellation)
        ready=Path(a.ready);tmp=ready.with_suffix('.tmp')
        data=dict(model_path=str(Path(a.model).resolve()),socket=a.socket,pid=os.getpid(),
            job_id=os.environ['SLURM_JOB_ID'],node=socket.gethostname().split('.')[0],
            visible_gpus=os.environ['CUDA_VISIBLE_DEVICES'],model_loads=1,
            allocated_gib=torch.cuda.memory_allocated()/1024**3,free_gib=torch.cuda.mem_get_info()[0]/1024**3,
            memory_before=before,memory_after=[dict(uuid=str(torch.cuda.get_device_properties(i).uuid),free_bytes=torch.cuda.mem_get_info(i)[0],allocated_bytes=torch.cuda.memory_allocated(i)) for i in range(torch.cuda.device_count())],
            memory_plan=loader.QwenSingleton._memory_plan,
            reserved_headroom_gib=json.loads(os.environ.get('HANDY_MODEL_RESERVES_GIB','null')),device_map={k:str(v) for k,v in model.hf_device_map.items()})
        tmp.write_text(json.dumps(data));tmp.replace(ready);print(json.dumps(data),flush=True)
        server.serve_forever(poll_interval=.2)

if __name__=='__main__':main()
