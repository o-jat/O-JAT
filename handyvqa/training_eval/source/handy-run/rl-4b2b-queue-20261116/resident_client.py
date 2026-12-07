"""Route only explicitly enabled jobs and the exact general checkpoint to RPC."""
import importlib.util
import json
import os
from pathlib import Path
import socket

D = Path(__file__).resolve().parent
_clients = {}
_rpc = None

def read_route(model_path):
    job = os.environ.get('SLURM_JOB_ID', '')
    assigned = os.environ.get('HANDY_RESIDENT_ROUTES')
    if assigned:
        import importlib.util
        spec=importlib.util.spec_from_file_location("_runtime_common",D/"common.py")
        common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
        proc_identity=common.proc_identity
        routes = json.loads(Path(assigned).read_text())
        model = str(Path(model_path).resolve())
        route = routes['models'].get(model)
        if route is None:raise RuntimeError('Model was not assigned to this resident runtime')
        ready = json.loads(Path(route['ready']).read_text())
        allocated = set(routes['allocation_gpus'])
        caller = set(os.environ.get('CUDA_VISIBLE_DEVICES','').split(','))
        if (routes.get('job_id') != job or ready.get('job_id') != job
                or routes.get('node') != socket.gethostname().split('.')[0]
                or ready.get('node') != routes['node']
                or not caller or not caller <= allocated
                or set(route['gpus']) - allocated
                or ready.get('visible_gpus') != ','.join(route['gpus'])
                or str(Path(ready['model_path']).resolve()) != model
                or ready.get('pid') != route['identity']['pid']
                or proc_identity(ready['pid']) != route['identity']
                or not Path(ready['socket']).is_socket()):
            raise RuntimeError('Resident server allocation/model/process identity mismatch')
        return ready
    phase_path = os.environ.get('HANDY_PHASE_READY')
    if phase_path:
        phase = json.loads(Path(phase_path).read_text())
        if (str(Path(model_path).resolve()) != str(Path(phase['model_path']).resolve())
                or phase.get('job_id') != job
                or phase.get('node') != socket.gethostname().split('.')[0]
                or phase.get('visible_gpus') != os.environ.get('CUDA_VISIBLE_DEVICES')
                or not Path(phase['socket']).is_socket()):
            raise RuntimeError('Requested checkpoint is not the current GPU stage model')
        return phase
    specialist_path = os.environ.get('HANDY_SPECIALIST_READY')
    if specialist_path:
        specialist = json.loads(Path(specialist_path).read_text())
        if str(Path(model_path).resolve()) == str(Path(specialist['model_path']).resolve()):
            if (specialist.get('job_id') != job
                    or specialist.get('node') != socket.gethostname().split('.')[0]
                    or not Path(specialist['socket']).is_socket()):
                raise RuntimeError('Specialist server identity does not match this job/node/model')
            return specialist
    routes = json.loads((D/'routes.json').read_text())
    route = routes.get(job)
    if not route or not route.get('enabled'):
        return None
    if str(Path(model_path).resolve()) != route['model_path']:
        return None  # The specialist must still use its own local weights.
    ready = json.loads(Path(route['ready']).read_text())
    if (ready.get('job_id') != job or ready.get('node') != socket.gethostname().split('.')[0]
            or ready.get('model_path') != route['model_path']):
        raise RuntimeError('Resident server identity does not match this job/node/model')
    if not Path(ready['socket']).is_socket():
        raise RuntimeError('Enabled resident server socket is unavailable; refusing silent reload')
    return ready

def rpc_module():
    global _rpc
    if _rpc is None:
        spec = importlib.util.spec_from_file_location('_handy_segment_rpc', D/'resident_qwen.py')
        _rpc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_rpc)
    return _rpc

class RemoteModel:
    def __init__(self, ready, config):
        import torch
        self.ready = ready
        self.config = config
        self.device = torch.device('cpu')
        self.dtype = torch.bfloat16

    def eval(self):
        return self

    def parameters(self, recurse=True):
        import torch
        yield torch.empty(0, device='cpu')

    def generate(self, **kwargs):
        return rpc_module().request(self.ready['socket'], self.ready['model_path'], kwargs)

def get_model_and_processor(model_path):
    ready = read_route(model_path)
    if ready is None:
        return None
    key = (ready['socket'], ready['model_path'], ready['pid'])
    if key not in _clients:
        from transformers import AutoConfig, AutoProcessor
        config = AutoConfig.from_pretrained(ready['model_path'], local_files_only=True)
        processor = AutoProcessor.from_pretrained(ready['model_path'], local_files_only=True)
        _clients[key] = (RemoteModel(ready, config), processor)
        print(json.dumps(dict(event='resident_general32b_client', server_pid=ready['pid'],
            job_id=ready['job_id'], gpu_uuid=ready['visible_gpus'], socket=ready['socket'],
            sample_id=os.environ.get('HANDY_SAMPLE_ID'), tool=os.environ.get('HANDY_TOOL_NAME'))), flush=True)
    return _clients[key]
