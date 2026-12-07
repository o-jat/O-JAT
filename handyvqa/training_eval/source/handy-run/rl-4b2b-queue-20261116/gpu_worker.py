"""Persistent policy lane with the unchanged 8B RL rollout engine and shared stage servers."""
import argparse
import hashlib
import fcntl
import gc
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import uuid
from common import start_owned
from shared_stage import SharedStageClient, execution_lock

D=Path(__file__).resolve().parent;B=D.parents[1]
sys.path.insert(0,str(D/'code'))
from gu_sft import rollout as core
from gu_sft.tool_backend import ProcessToolBackend,ToolExecutionError,ToolTimeout,tool_environment
from gu_sft.infer import visual_settings
from batch_engine import BatchEngine,REAL_MONOTONIC
from stage_parallel import StageParallelEngine


class StageModel:
    def __init__(self,run,rank,gpu,config,routes=None,reserves=None,deadline=None,shared=None):
        self.run,self.rank,self.gpu,self.config=run,rank,gpu,config
        self.child=None;self.model=None;self.sequence=0
        self.ready=run/f'gpu-{rank}.phase.ready.json'
        self.routes=routes;self.reserves=reserves;self.deadline=deadline
        self.shared=SharedStageClient(shared,gpu,deadline) if shared else None
        if self.shared:self.ready=self.shared.ready

    def stop(self):
        if self.child and self.child.poll() is None:
            self.child.terminate()
            try:self.child.wait(timeout=20)
            except subprocess.TimeoutExpired:self.child.kill();self.child.wait()
        self.child=None;self.model=None

    def route(self,phase):
        model=self.config['track_model' if phase=='track' else 'qwen_model']
        return json.loads(Path(self.routes).read_text())['models'][str(Path(model).resolve())]

    @contextmanager
    def locked(self,phase):
        # Acquire before starting per-question execution clocks and tool timeouts.
        # General/CV work is serialized, but a different lane can use track.
        if self.shared:
            model=self.config['track_model' if phase=='track' else 'qwen_model']
            with self.shared.locked(model):yield
            return
        if not self.routes:
            yield
            return
        with execution_lock(self.route(phase)['lock'],self.deadline):
            yield

    def use(self,phase):
        model=self.config['track_model' if phase=='track' else 'qwen_model']
        if self.shared:
            # The allocation owner loads only while locked() holds the shared
            # tool lease, immediately before the actual tool operation.
            os.environ['HANDY_PHASE_READY']=str(self.ready)
            return
        if self.routes:
            self.ready=Path(self.route(phase)['ready']);self.model=model
            os.environ['HANDY_RESIDENT_ROUTES']=str(self.routes)
            os.environ['HANDY_PHASE_READY']=str(self.ready)
            return
        if self.model==model and self.child and self.child.poll() is None:
            os.environ['HANDY_PHASE_READY']=str(self.ready)
            return
        self.stop();self.sequence+=1
        if self.ready.exists():self.ready.unlink()
        endpoint=f'/tmp/h42-{os.getpid()}-{self.sequence}.sock'
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=self.gpu,HANDY_MODEL_RESERVES_GIB=json.dumps(self.reserves))
        for key in ['HANDY_PHASE_READY','HANDY_SPECIALIST_READY','HANDY_RESIDENT_ROUTES']:env.pop(key,None)
        with (self.run/f'gpu-{self.rank}-model-{self.sequence}.log').open('w') as log:
            self.child=start_owned([self.config['python'],str(D/'phase_server.py'),
                '--model',model,'--ready',str(self.ready),'--socket',endpoint],
                env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        limit=min(REAL_MONOTONIC()+1200,self.deadline or float('inf'))
        while not self.ready.exists():
            if self.child.poll() is not None or REAL_MONOTONIC()>limit:raise RuntimeError('Stage model failed to load')
            time.sleep(2)
        ready=json.loads(self.ready.read_text())
        if ready.get('error'):raise RuntimeError(ready['error'])
        assert ready['pid']==self.child.pid and ready['visible_gpus']==self.gpu
        self.model=model
        os.environ['HANDY_PHASE_READY']=str(self.ready)
        print(json.dumps(dict(event='stage_model_ready',rank=self.rank,phase=phase,model=model,pid=self.child.pid)),flush=True)


def evaluate_plan(plan_path,cache):

    plan=json.loads(Path(plan_path).read_text());rank=plan.get('runtime_lane',0);run=Path(plan_path).parent
    parallel=bool(plan.get('stage_parallel'))
    if parallel and (not plan.get('resident_routes') or plan.get('runtime_profile',{}).get('mode')!='dual_resident'):
        raise ValueError('Stage parallel execution requires two resident tool groups')
    if parallel:
        profile=plan['runtime_profile']
        if set(profile['general']['gpus']) & set(profile['specialist']['gpus']):
            raise ValueError('Parallel tool groups must use disjoint allocation GPUs')
    assert os.environ['CUDA_VISIBLE_DEVICES']==plan['policy_gpu']
    output=Path(plan['output']);output.mkdir(parents=True,exist_ok=False);records=output/'records';records.mkdir()
    config=json.loads(Path(plan['tools_config']).read_text())
    by_id={r['question_id']:r for r in core.load_test_prompts(plan['dataset'])}
    rows=[by_id[q] for q in plan['question_ids']]
    manifest=dict(plan,model=core.model_identity(plan['model']),scheduling='stage_parallel_resident_groups' if parallel else 'stage_cohorts_dedicated_policy_and_sharded_tools',
        timeout_clock='active_execution',scheduling_wait_excluded=True,tracking_change_limit=3000,
        code_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (D/'code/gu_sft').glob('*.py')},
        scheduler_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in D.glob('*.py')})
    core.atomic_json(output/'run.json',manifest)
    settings=visual_settings(plan['model'],{},Path(plan['run_config']))
    with execution_lock(plan.get('policy_execution_lock'),plan.get('allocation_deadline_monotonic')):
        if cache.get('model') != plan['model']:
            cache.pop('policy',None);gc.collect()
            import torch
            torch.cuda.empty_cache()
            from eval_runtime import weights_size,GIB
            if torch.cuda.mem_get_info()[0] < weights_size(plan['model'])+8*GIB:
                raise RuntimeError('Insufficient GPU headroom for the production policy and generation')
            cache['policy']=core.Policy(plan['model'],settings,4096,'cuda:0');cache['model']=plan['model']
            if torch.cuda.mem_get_info()[0] < 6*GIB:raise RuntimeError('Loaded policy leaves insufficient generation headroom')
            core.atomic_json(run/'policy-memory.json',dict(model=plan['model'],pid=os.getpid(),gpu=plan['policy_gpu'],free_bytes=torch.cuda.mem_get_info()[0],allocated_bytes=torch.cuda.memory_allocated()))
    policy=cache['policy']
    if 'stage' not in cache:
        cache['stage']=StageModel(run,rank,plan['tool_gpus'],config,plan.get('resident_routes'),
                                 plan.get('model_reserves_gib'),plan.get('allocation_deadline_monotonic'),plan.get('shared_stage'))
    stage=cache['stage'];stage.run=run
    os.environ.pop('HANDY_SPECIALIST_READY',None)
    contexts={};engine=None;phase_counter=0;question_states={};current_phase='segment'
    phase_counter_lock=threading.Lock()
    def worker_status(phase,**fields):
        core.atomic_json(run/f'worker-{rank}.status.json',dict(rank=rank,pid=os.getpid(),phase=phase,
            gpu=plan['tool_gpus'],completed=len(list(records.glob('*.json'))),
            selected=len(rows),updated_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),**fields))
    def directory(q):
        qid=q['row']['question_id']
        if qid not in contexts:
            attempt=output/'attempts'/qid/uuid.uuid4().hex;attempt.mkdir(parents=True)
            contexts[qid]=(attempt,ProcessToolBackend(config,q['row'],attempt,plan['tool_gpus']))
        return contexts[qid]
    def checkpoint(q,record):
        attempt,_=directory(q);core.atomic_json(attempt/'partial-record.json',record)
    def generate(q,prompt,mode):
        remaining=q['clock'].remaining()
        if remaining<=0:raise core.QuestionTimeout('Active processing budget exhausted')
        # A40 policy shares a specialist GPU. Serialize their activations while
        # allowing the disjoint general group to continue other samples.
        policy_group=next((phase for phase,key in [('track','specialist'),('segment','general')]
                           if plan['policy_gpu'] in plan['runtime_profile'][key]['gpus']),None)
        with execution_lock(plan.get('policy_execution_lock'),plan.get('allocation_deadline_monotonic')):
            with stage.locked(policy_group) if parallel and policy_group else nullcontext():
                with engine.clock.using(None):
                    started=REAL_MONOTONIC()
                    try:value=policy(prompt,deadline=started+remaining,mode=mode)
                    finally:
                        if plan.get('policy_execution_lock'):
                            import torch
                            torch.cuda.empty_cache()  # Release this lane's unused KV/activation cache before the next lane.
                    elapsed=REAL_MONOTONIC()-started
        return value,elapsed
    def prepare(q,name,arguments):
        attempt,backend=directory(q)
        with stage.locked('segment'):
            started=REAL_MONOTONIC()
            try:
                obs=backend.call(name,arguments,phase='prepare_track' if name=='track' else None,
                                 deadline=started+q['clock'].remaining())
                elapsed=REAL_MONOTONIC()-started
                is_context=name=='track' and isinstance(obs,dict) and {'config','state','audit_path','question','graph_evidence','timing'}<=set(obs)
                return dict(active_seconds=elapsed,context=obs if is_context else None,
                            observation=None if is_context else obs,env=backend.last_env,response=str(backend.last_response))
            except Exception as exc:return dict(active_seconds=REAL_MONOTONIC()-started,error=exc)
    def phase_status(phase,count):
        nonlocal current_phase
        if parallel:
            current_phase='stage_parallel'
            worker_status(current_phase,in_progress=count)
            return
        current_phase=phase
        worker_status('loading_'+phase,in_progress=count);stage.use(phase)
        worker_status(phase,in_progress=count)
    def progress(q,state):
        from collections import Counter
        question_states[q['row']['question_id']]=state
        worker_status(current_phase,stage_counts=dict(Counter(question_states.values())),question_states=dict(question_states))
    def run_phase(phase,questions):
        nonlocal phase_counter
        with phase_counter_lock:
            phase_counter+=1;sequence=phase_counter
        ready=Path(stage.route(phase)['ready']) if stage.routes else stage.ready
        items=[]
        for q in questions:
            attempt,_=directory(q);response=attempt/f'{phase}-{sequence}.json'
            env=dict(q['tool_env'],HANDY_PHASE_READY=str(ready));env.pop('HANDY_SPECIALIST_READY',None)
            items.append(dict(question_id=q['row']['question_id'],context=q['context'],native=q.get('native'),
                env=env,response=str(response),budget_seconds=min(q['clock'].remaining()-120,1800-q['track_active_seconds'])))
        request=run/f'gpu-{rank}-{phase}-{sequence}.request.json';core.atomic_json(request,dict(phase=phase,items=items))
        env=tool_environment(config,plan['tool_gpus']);env['HANDY_PHASE_READY']=str(ready)
        worker_status('waiting_'+phase, in_progress=len(questions))
        with stage.locked(phase):
            worker_status('stage_parallel' if parallel else phase, in_progress=len(questions))
            with (run/f'gpu-{rank}-{phase}-{sequence}.log').open('w') as log:
                child=start_owned([config['python'],str(D/'run_phase.py'),'--request',str(request)],
                    env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try: code=child.wait()
                finally:
                    if child.poll() is None:
                        os.killpg(child.pid,signal.SIGTERM)
                        try:child.wait(timeout=20)
                        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        results=[]
        for q,item in zip(questions,items):
            path=Path(item['response'])
            result=json.loads(path.read_text()) if path.exists() else dict(active_seconds=0,error=dict(error=f'Stage process exited {code}',failure_kind='execution'))
            if result.get('error'):
                payload=result['error'];result['error']=ToolTimeout(payload['error']) if payload.get('failure_kind')=='tool_timeout' else ToolExecutionError(payload)
            elif phase=='orchestrator':core.atomic_json(Path(q['tool_response']),dict(observation=result['value']))
            results.append(result)
        return results
    def commit(q,result):
        attempt,backend=directory(q);result.update(attempt_dir=str(attempt),max_new_tokens=4096,
            tracking_change_limit=3000,cohort_size=plan['batch_size'])
        core.atomic_json(attempt/'partial-record.json',result);core.atomic_json(records/(q['row']['question_id']+'.json'),result)
        result.update(campaign_id=plan['campaign_id'],model_label=plan['model_label'],config_hash=plan['config_hash'],run_manifest=str(output/'run.json'))
        core.atomic_json(Path(plan['shared_records'])/(q['row']['question_id']+'.json'),result)
        print(json.dumps(dict(event='question_complete',question_id=q['row']['question_id'],valid=result.get('valid'),
            active_seconds=result['active_seconds'],wall_seconds=result['wall_elapsed_seconds'])),flush=True)
        # Keep prepared frames and evidence for audit across stage boundaries.
    def interrupted(signum,frame):raise core.RunInterrupted('Allocation interruption '+str(signum))
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,interrupted)
    try:
        stage.use('segment')
        core.atomic_json(run/f'worker-{rank}.ready.json',dict(pid=os.getpid(),gpu=plan['tool_gpus'],policy_workers=1,stage_models=1))
        for offset in range(0,len(rows),plan['batch_size']):
            cohort=rows[offset:offset+plan['batch_size']];phase_status('segment',len(cohort))
            question_states={q['question_id']:'segment' for q in cohort}
            engine_type=StageParallelEngine if parallel else BatchEngine
            engine=engine_type(core,generate,prepare,run_phase,commit,checkpoint,clock_mode='active',workers=1,phase_status=phase_status)
            engine.progress=progress
            engine.run(cohort)
        worker_status('complete')
    except BaseException:
        stage.stop()
        raise


def main():
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--plan');group.add_argument('--serve');args=parser.parse_args()
    cache={}
    def interrupted(signum,frame):raise core.RunInterrupted('Allocation interruption '+str(signum))
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,interrupted)
    try:
        if args.plan:
            evaluate_plan(args.plan,cache);return
        directory=Path(args.serve);sequence=0
        while True:
            request=directory/f'request-{sequence:06d}.json'
            response=directory/f'response-{sequence:06d}.json'
            while not request.exists():time.sleep(.2)
            value=json.loads(request.read_text())
            try:
                evaluate_plan(value['plan'],cache)
                core.atomic_json(response,dict(nonce=value['nonce'],status='complete',pid=os.getpid()))
            except BaseException as exc:
                core.atomic_json(response,dict(nonce=value['nonce'],status='failed',error=f'{type(exc).__name__}: {exc}',pid=os.getpid()))
                raise
            sequence+=1
    finally:
        if cache.get('stage'):cache['stage'].stop()

if __name__=='__main__':main()
