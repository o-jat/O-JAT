"""CPU-only runtime admission, allocation routing, locking, and persistent IPC checks."""
import contextlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from common import D, atomic, proc_identity, start_owned
from eval_runtime import EvaluationRuntime, choose_profile, GIB
import resident_client
from gpu_worker import StageModel


def devices(count, gib):
    return [dict(uuid=f'GPU-{i}', memory=int(gib*GIB), free=int(gib*GIB)) for i in range(count)]

class RuntimeTests(unittest.TestCase):
    def test_capacity_profiles(self):
        for hw,count,memory,mode,lanes in [
            ('h200',2,135,'dual_resident',2),('a100',4,38,'stage_swap',1),
            ('a100',6,38,'dual_resident',1),('a40',3,44.5,'stage_swap',1),
            ('a40',4,44.5,'dual_resident',1),('a40',4,41,'stage_swap',1)]:
            ds=devices(count,memory)
            result=choose_profile([d['uuid'] for d in ds],hw,ds,62*GIB)
            self.assertEqual(result['mode'],mode)
            self.assertEqual(len(result['lanes']),lanes)
        with self.assertRaises(ValueError):
            ds=devices(3,20);choose_profile([d['uuid'] for d in ds],'a40',ds,62*GIB)

    def test_resident_route_checks_allocation_and_process_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);endpoint=root/'server.sock'
            with socket.socket(socket.AF_UNIX) as listener:
                listener.bind(str(endpoint))
                model=str(root/'model');ready=root/'ready.json';routes=root/'routes.json'
                identity=proc_identity(os.getpid());node=socket.gethostname().split('.')[0]
                atomic(ready,dict(pid=os.getpid(),job_id='test-job',node=node,model_path=model,
                                  visible_gpus='GPU-1',socket=str(endpoint)))
                mapping=dict(job_id='test-job',node=node,allocation_gpus=['GPU-0','GPU-1'],
                             models={model:dict(ready=str(ready),identity=identity,gpus=['GPU-1'],lock=str(root/'lock'))})
                atomic(routes,mapping)
                with patch.dict(os.environ,{'SLURM_JOB_ID':'test-job','CUDA_VISIBLE_DEVICES':'GPU-0','HANDY_RESIDENT_ROUTES':str(routes)}):
                    self.assertEqual(resident_client.read_route(model)['visible_gpus'],'GPU-1')
                    with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'GPU-not-allocated'}):
                        with self.assertRaises(RuntimeError):resident_client.read_route(model)
                    mapping['models'][model]['identity']=dict(identity,start_ticks='wrong')
                    atomic(routes,mapping)
                    with self.assertRaises(RuntimeError):resident_client.read_route(model)

    def test_stage_lock_separates_general_and_specialist(self):
        import fcntl
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);routes=root/'routes.json';general=root/'general.lock';special=root/'special.lock'
            cfg=dict(qwen_model=str(root/'general'),stage2_model=str(root/'specialist'))
            atomic(routes,dict(models={cfg['qwen_model']:dict(lock=str(general)),cfg['stage2_model']:dict(lock=str(special))}))
            stage=StageModel(root,0,'GPU-0',cfg,str(routes),deadline=time.monotonic()+5)
            entered=threading.Event();finished=threading.Event()
            def wait_general():
                with stage.locked('stage1'):entered.set()
                finished.set()
            with general.open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                worker=threading.Thread(target=wait_general);worker.start()
                self.assertFalse(entered.wait(.2))
                # Stage 2 remains usable while another lane owns general/CV work.
                with stage.locked('stage2'):pass
                fcntl.flock(lock,fcntl.LOCK_UN)
            self.assertTrue(finished.wait(2));worker.join()

    def test_runtime_reuses_policy_process_and_sequences_requests(self):
        fake_worker='''import json,time,sys,os
from pathlib import Path
p=Path(sys.argv[1]);i=0
while True:
 q=p/f'request-{i:06d}.json'
 if not q.exists():time.sleep(.01);continue
 v=json.loads(q.read_text());r=p/f'response-{i:06d}.json';t=r.with_suffix('.tmp')
 t.write_text(json.dumps(dict(nonce=v['nonce'],status='complete',pid=os.getpid())))
 t.replace(r);i+=1
'''
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{'SLURM_JOB_ID':'test-runtime'}):
            ds=devices(4,38);root=Path(tmp)
            runtime=EvaluationRuntime(root,[d['uuid'] for d in ds],'a100',ds,time.monotonic()+15,
                                      lambda *a,**k:None,D/'config/tools-a100-rl.json')
            starts=[]
            def start(command,env,log):
                folder=command[-1]
                child=start_owned([sys.executable,'-c',fake_worker,folder],env=env)
                starts.append(child)
                return child
            runtime._start=start
            try:
                for i in range(2):
                    batch=root/f'batch-{i}';batch.mkdir()
                    result=runtime.run(dict(model_label='4b-rl',question_ids=[str(i)]),batch)
                    self.assertEqual(result['status'],'complete')
                self.assertEqual(len(starts),1)
                self.assertEqual(runtime.sequences[0],2)
            finally:runtime.close()
            self.assertIsNotNone(starts[0].poll())
            runtime.close()

if __name__=='__main__':unittest.main()
