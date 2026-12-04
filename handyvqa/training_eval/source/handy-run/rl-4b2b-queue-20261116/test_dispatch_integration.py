"""CPU fixtures only: real claim locks, parallel dispatch, and owned cleanup."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import common
import dispatch

class DispatchIntegrationTests(unittest.TestCase):
    def test_two_lanes_cover_each_model_once_and_reuse_models(self):
        self.check_two_lanes()

    def test_four_b_priority_waits_for_all_four_b_commits(self):
        self.check_two_lanes(priority=['4b-rl', '2b-rl'])

    def check_two_lanes(self, priority=None):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'campaign/data').mkdir(parents=True)
            (root/'hotfixes').mkdir()
            d = root/'campaign'
            rows = [dict(question_id=f'q{i}') for i in range(503)]
            (d/'data/test_prompts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            job = '999999999'
            cfg = dict(hardware='h200', gpu_count=2, training_candidate=False)
            if priority:
                cfg['evaluation_priority'] = priority
            manifest = dict(status='deployed', jobs={job:cfg}, models={'4b-rl':'four','2b-rl':'two'},
                            training_base_model='base', batch_size=5)
            for name, value in [('deployment.json', manifest), ('source-sha256.json', {}), ('external-sha256.json', {})]:
                common.atomic(d/name, value)
            seen, model_history, active = set(), {0:[],1:[]}, set()
            guard=threading.Lock()
            class Runtime:
                def __init__(self,*args):self.lanes=[{},{}]
                def __enter__(self):return self
                def close(self):pass
                def run(self, plan, batch_dir, lane_index=0):
                    with guard:
                        if priority and plan['model_label'] == '2b-rl':
                            if len(list((d/'results/4b-rl/records').glob('*.json'))) != 503:
                                raise AssertionError('2B evaluation started before all 4B records committed')
                        active.add(lane_index)
                        model_history[lane_index].append(plan['model_label'])
                    time.sleep(.001)
                    for qid in plan['question_ids']:
                        key=(plan['model_label'],qid)
                        with guard:
                            if key in seen:raise AssertionError('Duplicate question assignment')
                            seen.add(key)
                        common.atomic(Path(plan['shared_records'])/(qid+'.json'),
                                      dict(question_id=qid,model_label=plan['model_label'],
                                           config_hash=plan['config_hash'],stop_reason='final_answer'))
            original_claim=dispatch.claim
            def claim(rows,label,count,config_hash):
                return original_claim(rows,label,count,config_hash,d)
            with patch.object(dispatch,'D',d), patch.object(dispatch,'R',root), \
                 patch.object(dispatch,'claim',side_effect=claim), patch.object(dispatch,'ready',return_value=True), \
                 patch.object(dispatch,'model_files',return_value={}), patch.object(dispatch,'seconds_left',return_value=3600), \
                 patch.object(dispatch,'allocation',return_value=(['GPU-a','GPU-b'],{'devices':[]})), \
                 patch.dict(sys.modules,eval_runtime=SimpleNamespace(EvaluationRuntime=Runtime)), \
                 patch.dict(os.environ,SLURM_JOB_ID=job), patch.object(sys,'argv',['dispatch','--job',job]), \
                 redirect_stdout(io.StringIO()):
                dispatch.main()
            self.assertEqual(len(seen),1006)
            self.assertEqual(active,{0,1})
            self.assertTrue(all(len(set(labels))<=2 for labels in model_history.values()))
            # Sticky model ownership prevents reload thrashing every cohort.
            for labels in model_history.values():
                self.assertLessEqual(sum(a!=b for a,b in zip(labels,labels[1:])),1)

    def test_dead_parent_cleanup_preserves_unrelated_process(self):
        with tempfile.TemporaryDirectory() as folder:
            pidfile=Path(folder)/'child.pid'
            script="import subprocess,sys; from pathlib import Path; p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True);Path(sys.argv[1]).write_text(str(p.pid))"
            child=common.start_owned([sys.executable,'-c',script,str(pidfile)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            unrelated=common.start_owned([sys.executable,'-c','import time;time.sleep(30)'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try:
                child.wait(timeout=5)
                orphan=int(pidfile.read_text())
                self.assertIn(orphan,common.scoped_processes(child.ownership_token))
                common.stop_owned(child)
                limit=time.monotonic()+3
                while time.monotonic()<limit:
                    try:state=Path(f'/proc/{orphan}/stat').read_text().split(') ',1)[1].split()[0]
                    except FileNotFoundError:break
                    if state=='Z':break
                    time.sleep(.02)
                else:self.fail('Owned orphan survived cleanup')
                self.assertIsNone(unrelated.poll())
            finally:
                common.stop_owned(child)
                common.stop_owned(unrelated)

    def test_stale_long_allocation_does_not_delay_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            value=dict(worker='long',hardware='a100',available_for_training=True,
                       updated_unix=100,remaining_seconds=100000)
            common.atomic(root/'training/candidates/long.json',value)
            self.assertTrue(dispatch.longer_training_candidate('short',root,now=150))
            self.assertFalse(dispatch.longer_training_candidate('short',root,now=250))

if __name__=='__main__':unittest.main()
