"""One allocation-owned swappable tool server, with exclusive client leases."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import socket
import threading
import time
import uuid
from common import D, atomic, read, proc_identity, stop_owned

@contextmanager
def execution_lock(path, deadline=None):
    """FIFO admission prevents a busy lane from overtaking queued tool work."""
    if not path:
        yield
        return
    path=Path(path);queue=path.with_name(path.name+'.queue');queue.mkdir(exist_ok=True)
    identity=proc_identity(os.getpid());node=socket.gethostname()
    ticket=None;acquired=False;started=time.monotonic()
    with path.open('a+') as stream, (queue/'guard.lock').open('a+') as guard:
        def enter_guard():
            fcntl.flock(guard,fcntl.LOCK_EX)
        def leave_guard():
            fcntl.flock(guard,fcntl.LOCK_UN)
        enter_guard()
        try:
            counter=queue/'sequence.json'
            sequence=int(read(counter)['next']) if counter.exists() else 0
            atomic(counter,dict(next=sequence+1))
            ticket=queue/f'{sequence:020d}.ticket.json'
            atomic(ticket,dict(identity=identity,node=node,sequence=sequence))
        finally:leave_guard()
        try:
            while True:
                if deadline is not None and time.monotonic()>=deadline:
                    raise TimeoutError('Allocation deadline during FIFO execution wait')
                enter_guard()
                try:
                    tickets=sorted(queue.glob('*.ticket.json'))
                    for pending in tickets:
                        value=read(pending)
                        if value.get('node')==node and proc_identity(value['identity']['pid'])!=value['identity']:
                            pending.unlink()
                    tickets=sorted(queue.glob('*.ticket.json'))
                    if tickets and tickets[0]==ticket:
                        try:
                            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                            acquired=True
                        except BlockingIOError:pass
                    if acquired:
                        atomic(queue/'last-grant.json',dict(sequence=sequence,identity=identity,
                               waited_seconds=time.monotonic()-started,granted_unix=time.time()))
                finally:leave_guard()
                if acquired:break
                time.sleep(.1)
            yield
        finally:
            enter_guard()
            try:
                if acquired:fcntl.flock(stream,fcntl.LOCK_UN)
                if ticket is not None and ticket.exists():ticket.unlink()
            finally:leave_guard()

class SharedStageManager:
    def __init__(self, runtime):
        self.runtime=runtime;self.root=runtime.root/'shared-stage';self.root.mkdir(exist_ok=True)
        self.requests=self.root/'requests';self.requests.mkdir(exist_ok=True)
        self.ready=self.root/'current.ready.json';self.config=self.root/'config.json'
        self.child=None;self.model=None;self.lease=None;self.stopping=threading.Event()
        self.group=runtime.profile['general'];self.allowed={str(Path(runtime.tools[k]).resolve()) for k in ('qwen_model','stage2_model')}
        self.identity=proc_identity(os.getpid())
        atomic(self.config,dict(job=os.environ['SLURM_JOB_ID'],node=socket.gethostname().split('.')[0],
            owner=self.identity,gpus=self.group['gpus'],models=sorted(self.allowed),
            ready=str(self.ready),lock=str(self.root/'execution.lock'),requests=str(self.requests)))
        self.thread=threading.Thread(target=self.serve,name='shared-stage-manager',daemon=True)
    def start(self):self.thread.start()
    def ensure(self, model):
        if self.model==model and self.child is not None and self.child.poll() is None:
            return dict(ready=str(self.ready),identity=proc_identity(self.child.pid),model=model)
        if self.child is not None:stop_owned(self.child)
        self.child=None;self.model=None
        if self.ready.exists():self.ready.unlink()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(self.group['gpus']),
                 HANDY_MODEL_RESERVES_GIB=json.dumps(self.group['reserves_gib']))
        for key in ['HANDY_PHASE_READY','HANDY_SPECIALIST_READY','HANDY_RESIDENT_ROUTES']:env.pop(key,None)
        self.child=self.runtime._start([self.runtime.tools['python'],str(D/'phase_server.py'),
            '--model',model,'--ready',str(self.ready),'--socket',f'/tmp/h42-shared-{os.getpid()}-{uuid.uuid4().hex[:8]}.sock'],
            env,self.root/('model-'+str(time.time_ns())+'.log'))
        value=self.runtime._await(self.ready,self.child,time.monotonic()+1200)
        if (value.get('error') or value.get('pid')!=self.child.pid or value.get('job_id')!=os.environ['SLURM_JOB_ID']
            or value.get('node')!=socket.gethostname().split('.')[0]
            or value.get('visible_gpus')!=','.join(self.group['gpus'])
            or str(Path(value.get('model_path','')).resolve())!=model):
            raise RuntimeError('Shared stage server identity mismatch')
        self.model=model
        return dict(ready=str(self.ready),identity=proc_identity(self.child.pid),model=model)
    def handle(self, request):
        registered={child.pid for child in self.runtime.workers.values()}
        if (request.get('job')!=os.environ['SLURM_JOB_ID'] or request['client']['pid'] not in registered
                or proc_identity(request['client']['pid'])!=request['client']):
            raise RuntimeError('Shared stage client ownership mismatch')
        if request['action']=='release':
            if self.lease!=request['client']:raise RuntimeError('Shared stage release by non-owner')
            self.lease=None
            return dict(status='released')
        if request['action']!='acquire' or request.get('model') not in self.allowed:
            raise ValueError('Unassigned shared stage request')
        if self.lease is not None:
            # Never swap over orphaned tool children if a worker died mid-call.
            raise RuntimeError('Previous shared stage lease was not released; allocation cleanup required')
        self.lease=request['client']
        return self.ensure(request['model'])
    def serve(self):
        while not self.stopping.is_set() and not self.runtime.closed:
            for path in sorted(self.requests.glob('*.request.json')):
                response=path.with_name(path.name.replace('.request.json','.response.json'))
                if response.exists():continue
                try:request=read(path)
                except FileNotFoundError:continue
                try:value=dict(ok=True,**self.handle(request))
                except Exception as exc:value=dict(ok=False,error=f'{type(exc).__name__}: {exc}')
                atomic(response,dict(value,nonce=request.get('nonce')))
            self.stopping.wait(.1)
    def close(self):
        self.stopping.set();self.thread.join(timeout=3)

class SharedStageClient:
    def __init__(self, config, gpus, deadline):
        self.config=read(config);self.deadline=deadline;self.client=proc_identity(os.getpid())
        if (self.config['job']!=os.environ['SLURM_JOB_ID'] or self.config['node']!=socket.gethostname().split('.')[0]
                or ','.join(self.config['gpus'])!=gpus):raise RuntimeError('Shared stage allocation mismatch')
        self.ready=Path(self.config['ready'])
    def request(self, action, model=None):
        nonce=uuid.uuid4().hex;root=Path(self.config['requests']);path=root/(nonce+'.request.json');response=root/(nonce+'.response.json')
        atomic(path,dict(nonce=nonce,action=action,model=model,client=self.client,job=os.environ['SLURM_JOB_ID']))
        while not response.exists():
            if proc_identity(self.config['owner']['pid'])!=self.config['owner']:
                raise RuntimeError('Shared stage manager is no longer owned')
            if self.deadline and time.monotonic()>=self.deadline:raise TimeoutError('Shared stage response deadline')
            time.sleep(.1)
        value=read(response)
        # Delete request first, preventing a repeated operation after response removal.
        path.unlink();response.unlink()
        if value.get('nonce')!=nonce or not value.get('ok'):raise RuntimeError(value.get('error','Shared stage response mismatch'))
        return value
    @contextmanager
    def locked(self, model):
        model=str(Path(model).resolve())
        with execution_lock(self.config['lock'],self.deadline):
            value=self.request('acquire',model)
            try:
                if value['model']!=model or proc_identity(value['identity']['pid'])!=value['identity']:
                    raise RuntimeError('Shared stage process identity changed')
                os.environ.pop('HANDY_RESIDENT_ROUTES',None)
                os.environ['HANDY_PHASE_READY']=str(self.ready)
                yield
            finally:
                self.request('release')
