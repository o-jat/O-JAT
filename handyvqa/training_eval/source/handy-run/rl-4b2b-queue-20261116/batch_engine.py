"""Stage cohorts with two concurrent policy calls and one tool-model kind at a time."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import copy
import threading
import time

REAL_MONOTONIC = time.monotonic


class QuestionClock:
    def __init__(self, mode, limit=3600):
        if mode not in ('active', 'wall'): raise ValueError(mode)
        self.mode, self.limit = mode, limit
        self.started = REAL_MONOTONIC()
        self.used = 0.0

    def now(self):
        return self.started+self.used if self.mode=='active' else REAL_MONOTONIC()

    def charge(self, seconds): self.used += max(0.0, seconds)

    def remaining(self): return self.started+self.limit-self.now()


class ClockRouter:
    def __init__(self): self.local=threading.local()

    def monotonic(self):
        clock=getattr(self.local,'clock',None)
        return clock.now() if clock else REAL_MONOTONIC()

    @contextmanager
    def using(self, clock):
        old=getattr(self.local,'clock',None);self.local.clock=clock
        try: yield
        finally: self.local.clock=old


class BatchEngine:
    def __init__(self, core, policy, prepare_tool, run_phase, commit, checkpoint,
                 *, clock_mode, workers=2, phase_status=lambda *a,**k:None):
        self.core=core;self.policy=policy;self.prepare_tool=prepare_tool
        self.run_phase=run_phase;self.commit=commit;self.checkpoint=checkpoint
        self.clock_mode=clock_mode;self.workers=workers;self.phase_status=phase_status
        self.clock=ClockRouter()
        self.progress=lambda q,state:None

    def run(self, rows):
        previous_time=self.core.time;self.core.time=self.clock
        questions=[]
        try:
            for row in rows:
                q={'row':row,'clock':QuestionClock(self.clock_mode),'result':None,'partial':{},'pending':None}
                def save(record,q=q):
                    q['partial']=copy.deepcopy(record);self.checkpoint(q,record)
                def generate(prompt,*,deadline=None,mode='normal',q=q):
                    value,elapsed=self.policy(q,prompt,mode)
                    q['clock'].charge(elapsed)
                    return value
                with self.clock.using(q['clock']):
                    q['steps']=self.core.rollout_steps(row,generate,max_turns=8,
                        deadline=q['clock'].started+3600,on_checkpoint=save)
                questions.append(q)
            with ThreadPoolExecutor(max_workers=self.workers) as policies, ThreadPoolExecutor(max_workers=1) as tools:
                policy_futures={};tool_futures={};parked=[]
                def advance(q,observation=None,error=None,initial=False):
                    with self.clock.using(q['clock']):
                        try:
                            action=next(q['steps']) if initial else q['steps'].throw(error) if error else q['steps'].send(observation)
                            return ('tool',action)
                        except StopIteration as done:return ('done',done.value)
                        except self.core.QuestionTimeout as exc:
                            return ('done',dict(q['partial'],valid=False,error=str(exc),stop_reason='question_timeout'))
                def submit(q,**kwargs):policy_futures[policies.submit(advance,q,**kwargs)]=q
                def finish(q,result):
                    result.update(timeout_clock='active_execution' if self.clock_mode=='active' else 'monotonic_wall',
                        active_seconds=q['clock'].used,wall_elapsed_seconds=REAL_MONOTONIC()-q['clock'].started,
                        scheduling_wait_excluded=self.clock_mode=='active')
                    q['result']=result;self.commit(q,result)
                    self.progress(q,'complete')
                for q in questions:submit(q,initial=True)
                while any(q['result'] is None for q in questions):
                    while policy_futures or tool_futures:
                        finished,_=wait([*policy_futures,*tool_futures],return_when=FIRST_COMPLETED)
                        for future in finished:
                            if future in policy_futures:
                                q=policy_futures.pop(future);kind,value=future.result()
                                if kind=='done':finish(q,value);continue
                                q['pending']=value
                                tool_futures[tools.submit(self.prepare_tool,q,*value)]=q
                            else:
                                q=tool_futures.pop(future)
                                try:result=future.result()
                                except Exception as exc:submit(q,error=exc);continue
                                q['clock'].charge(result['active_seconds'])
                                if result.get('context') is not None:
                                    q['context']=result['context'];q['track_active_seconds']=result['active_seconds']
                                    q['tool_env']=result['env'];q['tool_response']=result['response'];parked.append(q)
                                    self.progress(q,'awaiting_track')
                                elif result.get('error') is not None:submit(q,error=result['error'])
                                else:submit(q,observation=result['observation'])
                    if parked:
                        batch,parked=parked,[]
                        for phase in ('track','orchestrator'):
                            eligible=[q for q in batch if not q.get('phase_error')]
                            if not eligible:break
                            self.phase_status(phase,len(eligible))
                            results=self.run_phase(phase,eligible)
                            for q,result in zip(eligible,results):
                                q['clock'].charge(result['active_seconds'])
                                q['track_active_seconds']+=result['active_seconds']
                                if result.get('error') is not None:q['phase_error']=result['error']
                                elif phase=='track':q['native']=result['value']
                                else:q['observation']=result['value']
                                self.progress(q,phase+'_complete')
                        self.phase_status('segment',sum(q['result'] is None for q in questions))
                        for q in batch:
                            error=q.pop('phase_error',None)
                            submit(q,error=error,observation=q.get('observation'))
                    elif not policy_futures and any(q['result'] is None for q in questions):
                        raise RuntimeError('Scheduler has unfinished questions but no runnable work')
            return [q['result'] for q in questions]
        finally:
            for q in questions:
                q['steps'].close()
            self.core.time=previous_time
