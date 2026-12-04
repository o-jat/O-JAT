"""Allocation-bound resident model servers and persistent policy workers."""
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import uuid
from common import D, R, atomic, read, proc_identity, stop_owned, start_owned

GIB = 2**30

def weights_size(model):
    folder = Path(model)
    index = folder / 'model.safetensors.index.json'
    if index.exists():
        return sum((folder / name).stat().st_size for name in set(read(index)['weight_map'].values()))
    return (folder / 'model.safetensors').stat().st_size

def choose_profile(gpus, hardware, devices, weight_bytes=64*GIB):
    """Admission uses observed free memory, with explicit reserves for CV/KV/policy."""
    by_uuid = {d['uuid']: d for d in devices}
    free = [int(by_uuid[g].get('free', int(by_uuid[g]['memory'] * .97))) for g in gpus]
    def fits(indices, reserves):
        return all(free[i] > r*GIB for i,r in zip(indices,reserves)) and sum(free[i]-r*GIB for i,r in zip(indices,reserves)) >= weight_bytes + 3*GIB
    def group(indices, reserves):
        return dict(gpus=[gpus[i] for i in indices], reserves_gib=reserves)
    if hardware == 'h200' and len(gpus) >= 2 and fits([0],[40]) and fits([1],[30]):
        return dict(mode='dual_resident', general=group([0],[40]), specialist=group([1],[30]),
                    lanes=[dict(policy_gpu=gpus[0]),dict(policy_gpu=gpus[1])],
                    reason='Both 32B models remain resident, one on each H200; two colocated policy workers.')
    if len(gpus) >= 6 and fits([0,1,2],[20,12,12]) and fits([3,4],[4,4]):
        return dict(mode='dual_resident', general=group([0,1,2],[20,12,12]), specialist=group([3,4],[4,4]),
                    lanes=[dict(policy_gpu=gpus[5])], reason='Three GPUs for general/CV, two for specialist, one dedicated policy GPU.')
    # Four A40s have enough aggregate memory only when both sharded groups retain
    # explicit generation headroom and the specialist group also reserves a policy.
    if hardware == 'a40' and len(gpus) == 4 and fits([0,1],[16,4]) and fits([2,3],[18,4]):
        return dict(mode='dual_resident', general=group([0,1],[16,4]), specialist=group([2,3],[18,4]),
                    lanes=[dict(policy_gpu=gpus[2])], reason='Measured A40 memory admits dual sharded servers and one colocated policy.')
    if len(gpus) < 3:
        raise ValueError('This allocation cannot fit policy plus a BF16 32B tool model')
    tools = list(range(1,len(gpus)))
    reserves = [16,4] if len(tools)==2 else [20]+[12]*(len(tools)-1)
    if not fits(tools,reserves):
        raise ValueError('Insufficient measured free memory for the BF16 tool model and production headroom')
    return dict(mode='stage_swap', general=group(tools,reserves), specialist=group(tools,reserves),
                lanes=[dict(policy_gpu=gpus[0])], reason='Keep policy resident; switch the 32B model only at stage boundaries.')

def admit_policy_workers(profile, devices, count, policy_weight_bytes):
    if count != 2 or len(profile['lanes']) != 1:
        raise ValueError('Two-worker override requires one existing dedicated policy lane')
    gpu=profile['lanes'][0]['policy_gpu']
    if gpu in set(profile['general']['gpus']) | set(profile['specialist']['gpus']):
        raise ValueError('Two policy workers require a dedicated policy GPU')
    device=next(d for d in devices if d['uuid']==gpu)
    # Both BF16 policies stay resident. Serialize loading/generation and reserve
    # 12 GiB for one active generation plus 2 GiB allocation guard.
    required=count*(policy_weight_bytes+GIB)+14*GIB
    free=int(device.get('free',0))
    if free < required:
        raise ValueError(f'Two-policy memory admission failed: free={free}, required={required}')
    result=dict(profile,lanes=[dict(policy_gpu=gpu) for _ in range(count)],
        policy_admission=dict(worker_count=count,weight_bytes_each=policy_weight_bytes,
                              observed_free_bytes=free,required_bytes=required,
                              serialized_generation=True,generation_headroom_gib=12))
    return result

class EvaluationRuntime:
    """Use one run call per lane; different lanes may be called concurrently."""
    def __init__(self, worker_dir, gpus, hardware, devices, deadline, status, tools_config, policy_workers=None, policy_models=None):
        self.root=Path(worker_dir)/'runtime';self.root.mkdir(parents=True,exist_ok=True)
        self.gpus=list(gpus);self.deadline=deadline;self.status=status
        self.tools_path=str(tools_config);self.tools=read(tools_config)
        self.profile=choose_profile(gpus,hardware,devices,max(weights_size(self.tools['qwen_model']),weights_size(self.tools['stage2_model'])))
        if policy_workers is not None:
            if not policy_models:raise ValueError('Policy models required for worker admission')
            self.profile=admit_policy_workers(self.profile,devices,policy_workers,max(weights_size(p) for p in policy_models))
        self.shared_stage=None
        self.lanes=self.profile['lanes'];self.workers={};self.servers=[];self.sequences={}
        self.init_lock=threading.Lock();self.lane_locks=[threading.Lock() for _ in self.lanes]
        self.started=False;self.closed=False;self.processes=[];self.process_lock=threading.Lock()
        self.routes=self.root/'resident-routes.json'
        atomic(self.root/'resource-profile.json',self.profile)
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def _start(self, command, env, log):
        with self.process_lock:
            if self.closed:raise RuntimeError('Runtime closed before process launch')
            with Path(log).open('a') as stream:
                child=start_owned(command,env=env,cwd=D,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            self.processes.append(child)
        atomic(str(log)+'.process.json',dict(command=command,identity=proc_identity(child.pid),job=os.environ['SLURM_JOB_ID']))
        return child
    def _await(self, path, child, limit):
        while not Path(path).exists():
            if self.closed:raise RuntimeError('Runtime closed while waiting for production worker')
            if child.poll() is not None:raise RuntimeError(f'Production process {child.pid} exited {child.returncode}; expected {path}')
            if time.monotonic()>=min(limit,self.deadline):raise TimeoutError('Allocation deadline reached while waiting for '+str(path))
            time.sleep(.2)
        if self.closed:raise RuntimeError('Runtime closed before worker response')
        return read(path)
    def _servers(self):
        with self.init_lock:
            if self.started:return
            if self.closed:raise RuntimeError('Runtime already closed')
            if self.profile['mode']=='dual_resident':
                routes={};loading=[]
                try:
                    for name,key in [('general','qwen_model'),('specialist','stage2_model')]:
                        group=self.profile[name];ready=self.root/(name+'.ready.json')
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(group['gpus']),
                                 HANDY_MODEL_RESERVES_GIB=json.dumps(group['reserves_gib']))
                        for item in ['HANDY_PHASE_READY','HANDY_SPECIALIST_READY','HANDY_RESIDENT_ROUTES']:env.pop(item,None)
                        child=self._start([self.tools['python'],str(D/'phase_server.py'),'--model',self.tools[key],
                                           '--ready',str(ready),'--socket',f'/tmp/h42-{os.getpid()}-{uuid.uuid4().hex[:10]}.sock'],env,self.root/(name+'.log'))
                        self.servers.append(child)
                        loading.append((name,key,group,ready,child,time.monotonic()+1200))
                    # The models occupy disjoint GPU groups; load both concurrently.
                    for name,key,group,ready,child,limit in loading:
                        value=self._await(ready,child,limit)
                        if (value['pid']!=child.pid or value['visible_gpus']!=','.join(group['gpus'])
                                or value['job_id']!=os.environ['SLURM_JOB_ID']
                                or value['node']!=__import__('socket').gethostname().split('.')[0]
                                or str(Path(value['model_path']).resolve())!=str(Path(self.tools[key]).resolve())):
                            raise ValueError('Resident server identity mismatch')
                        routes[str(Path(self.tools[key]).resolve())]=dict(ready=str(ready),identity=proc_identity(child.pid),
                              gpus=group['gpus'],lock=str(self.root/(name+'.execution.lock')))
                    atomic(self.routes,dict(job_id=os.environ['SLURM_JOB_ID'],allocation_gpus=self.gpus,
                           node=__import__('socket').gethostname().split('.')[0],models=routes))
                except BaseException:
                    for child in self.servers:stop_owned(child)
                    self.servers=[]
                    raise
            if self.profile['mode']=='stage_swap' and len(self.lanes)>1:
                from shared_stage import SharedStageManager
                self.shared_stage=SharedStageManager(self);self.shared_stage.start()
            self.started=True
            self.status('evaluation_runtime_ready',runtime_profile=self.profile)
    def run(self, plan, batch_dir, lane_index=0):
        with self.lane_locks[lane_index]:
            self._servers()
            if self.closed:raise RuntimeError('Runtime already closed')
            lane=self.lanes[lane_index];folder=self.root/f'lane-{lane_index}';folder.mkdir(exist_ok=True)
            plan=dict(plan,policy_gpu=lane['policy_gpu'],tool_gpus=','.join(self.profile['general']['gpus']),
                      runtime_profile=self.profile,runtime_lane=lane_index,allocation_deadline_monotonic=self.deadline,
                      resident_routes=str(self.routes) if self.profile['mode']=='dual_resident' else None,
                      model_reserves_gib=self.profile['general']['reserves_gib'],
                      shared_stage=str(self.shared_stage.config) if self.shared_stage else None,
                      policy_execution_lock=str(self.root/'policy.execution.lock') if self.profile.get('policy_admission') else None)
            atomic(Path(batch_dir)/'plan.json',plan)
            if lane_index not in self.workers:
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=lane['policy_gpu'],PYTHONPATH=str(D/'code'),
                         HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONNOUSERSITE='1',
                         RESPONSE_ERROR_POLICY='continue',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
                for key in ['HANDY_PHASE_READY','HANDY_SPECIALIST_READY','HANDY_RESIDENT_ROUTES','HANDY_PREFLIGHT_LOCAL_LOAD',
                            'HANDY_POLICY_ADAPTER_AUDIT_DIR','HANDY_REMAINING_SPEC','HANDY_ATTACH_JOB_ID']:env.pop(key,None)
                child=self._start([str(R/'ovad-evaluation/.venv-policy/bin/python'),str(D/'gpu_worker.py'),
                                   '--serve',str(folder)],env,folder/'worker.log')
                self.workers[lane_index]=child;self.sequences[lane_index]=0
            child=self.workers[lane_index];sequence=self.sequences[lane_index];self.sequences[lane_index]+=1
            request=folder/f'request-{sequence:06d}.json';response=folder/f'response-{sequence:06d}.json';nonce=uuid.uuid4().hex
            atomic(request,dict(plan=str(Path(batch_dir)/'plan.json'),nonce=nonce))
            result=self._await(response,child,self.deadline)
            if result.get('nonce')!=nonce:raise ValueError('Persistent worker response identity mismatch')
            if result.get('status')!='complete':raise RuntimeError('Evaluation worker failed: '+result.get('error','unknown'))
            return result
    def close(self):
        with self.process_lock:
            if self.closed:return
            self.closed=True
            # Include processes registered before workers/servers publication, so
            # cancellation during startup cannot leave an untracked child.
            children=list(self.processes)
            children += [p for p in list(self.workers.values())+list(self.servers) if p not in children]
        if self.shared_stage is not None:self.shared_stage.close()
        for child in reversed(children):stop_owned(child)
