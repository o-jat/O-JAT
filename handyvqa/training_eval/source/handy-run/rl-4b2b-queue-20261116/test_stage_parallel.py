"""Deterministic CPU fixtures; no synthetic work is sent to a GPU allocation."""
import ast
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import threading
import time
import unittest

from stage_parallel import StageParallelEngine


class FakeCore:
    QuestionTimeout = TimeoutError
    time = time

    @staticmethod
    def rollout_steps(row, generate, **kwargs):
        observed=[]
        try:
            for tool in ('segment','narrate','track'):
                generate(row)
                observed.append((yield tool,{}))
            generate(row)
            return dict(question_id=row['question_id'],valid=True,observations=observed)
        except ValueError as exc:
            return dict(question_id=row['question_id'],valid=False,error=str(exc))


class StageParallelTests(unittest.TestCase):
    def build(self, prepare=None, phase=None):
        self.commits=[]
        def policy(q,prompt,mode):return {},.25
        def default_prepare(q,name,args):
            if name=='track':return dict(active_seconds=1,context={'qid':q['row']['question_id']},env={},response='unused')
            return dict(active_seconds=1,observation=name)
        def default_phase(name,questions):
            q=questions[0]
            if name=='orchestrator':self.assertEqual(q['native'],'native')
            return [dict(active_seconds=2 if name=='track' else 3,value='native' if name=='track' else 'observation')]
        self.default_prepare=default_prepare;self.default_phase=default_phase
        core=SimpleNamespace(time=time,QuestionTimeout=TimeoutError,rollout_steps=FakeCore.rollout_steps)
        return StageParallelEngine(core,policy,prepare or default_prepare,phase or default_phase,
            lambda q,result:self.commits.append(result),lambda *a:None,clock_mode='active',workers=1)

    def test_track_overlaps_other_sample_prepare_and_orchestrator(self):
        a_track=threading.Event();b_prepared=threading.Event();a_finished=threading.Event()
        def prepare(q,name,args):
            if q['row']['question_id']=='b' and name=='track':
                self.assertTrue(a_track.wait(3),'cohort barrier prevented track from starting')
                b_prepared.set()
            return self.default_prepare(q,name,args)
        def phase(name,questions):
            qid=questions[0]['row']['question_id']
            if name=='track' and qid=='a':
                a_track.set();self.assertTrue(b_prepared.wait(3))
            if name=='track' and qid=='b':
                self.assertTrue(a_finished.wait(3),'orchestrator waited for all track work')
            if name=='orchestrator' and qid=='a':a_finished.set()
            return self.default_phase(name,questions)
        engine=self.build(prepare,phase)
        result=engine.run([{'question_id':'a'},{'question_id':'b'}])
        self.assertEqual(len(self.commits),2)
        self.assertEqual({x['question_id'] for x in result},{'a','b'})
        self.assertTrue(all(x['valid'] and x['active_seconds']==9 for x in result))

    def test_tool_errors_return_to_only_the_affected_question(self):
        phases=[]
        def phase(name,questions):
            qid=questions[0]['row']['question_id'];phases.append((qid,name))
            if qid=='bad' and name=='track':return [dict(active_seconds=2,error=ValueError('tool failure'))]
            return self.default_phase(name,questions)
        engine=self.build(phase=phase)
        result={x['question_id']:x for x in engine.run([{'question_id':'bad'},{'question_id':'good'}])}
        self.assertFalse(result['bad']['valid']);self.assertTrue(result['good']['valid'])
        self.assertNotIn(('bad','orchestrator'),phases)
        self.assertEqual(result['good']['observations'],['segment','narrate','observation'])

    def test_general_queue_never_runs_prepare_and_orchestrator_concurrently(self):
        lock=threading.Lock()
        def guarded(fn,*args):
            self.assertTrue(lock.acquire(blocking=False),'two general operations overlapped')
            try:return fn(*args)
            finally:lock.release()
        def prepare(*args):return guarded(self.default_prepare,*args)
        def phase(name,questions):
            return guarded(self.default_phase,name,questions) if name=='orchestrator' else self.default_phase(name,questions)
        engine=self.build(prepare,phase)
        self.assertEqual(len(engine.run([{'question_id':str(i)} for i in range(20)])),20)

    def test_policy_waits_for_shared_specialist_lock_before_timing(self):
        tree=ast.parse(Path(__file__).with_name('gpu_worker.py').read_text())
        outer=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate_plan')
        fn=next(n for n in outer.body if isinstance(n,ast.FunctionDef) and n.name=='generate')
        events=[]
        @contextmanager
        def locked(phase):
            events.append(('lock',phase));yield;events.append(('unlock',phase))
        @contextmanager
        def using(clock):yield
        ticks=iter([100.,102.])
        def clock():events.append('timer');return next(ticks)
        def policy(*args,**kwargs):events.append('policy');return 'output'
        ns=dict(parallel=True,plan={'policy_gpu':'gpu2','runtime_profile':{'specialist':{'gpus':['gpu2','gpu3']}}},
                stage=SimpleNamespace(locked=locked),engine=SimpleNamespace(clock=SimpleNamespace(using=using)),
                REAL_MONOTONIC=clock,policy=policy,execution_lock=lambda *args:using(None))
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'generate-fixture','exec'),ns)
        value,elapsed=ns['generate']({'clock':SimpleNamespace(remaining=lambda:100)},None,'normal')
        self.assertEqual((value,elapsed),('output',2))
        self.assertEqual(events,[('lock','track'),'timer','policy','timer',('unlock','track')])


if __name__=='__main__':unittest.main()
