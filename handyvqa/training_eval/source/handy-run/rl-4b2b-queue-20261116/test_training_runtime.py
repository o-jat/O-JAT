"""CPU-only production training lifecycle checks; not submitted to Slurm."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import train_pipeline as pipeline


def module(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value

CP=module(pipeline.CODE/'gu_sft/rl_checkpoint.py','checkpoint_test')
AC=module(pipeline.CODE/'gu_sft/allocation_checkpoint.py','allocation_test')


def make_checkpoint(root, step, maximum=188):
    folder=root/f'checkpoint-{step}';folder.mkdir(parents=True)
    tag=f'global_step{step}';(folder/tag).mkdir()
    (folder/'trainer_state.json').write_text(json.dumps(dict(global_step=step,max_steps=maximum)))
    (folder/'latest').write_text(tag)
    for rank in range(2):
        (folder/f'rng_state_{rank}.pth').write_bytes(b'cpu-test-placeholder')
        (folder/tag/f'zero_pp_rank_{rank}_mp_rank_00_model_states.pt').write_bytes(b'cpu-test-placeholder')
        (folder/tag/f'bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt').write_bytes(b'cpu-test-placeholder')
    CP.mark_checkpoint_complete(folder,2,True,zero_stage=3)
    (root/'training-progress.json').write_text(json.dumps(dict(global_step=step,max_steps=maximum,complete=step>=maximum)))
    return folder


class TrainingRuntimeTests(unittest.TestCase):
    def test_hardware_capacity_preserves_two_rank_recipe(self):
        self.assertFalse(pipeline.training_capacity(2,'h200')['rl'])
        self.assertTrue(pipeline.training_capacity(2,'h200')['sft'])
        self.assertTrue(pipeline.training_capacity(3,'h200')['rl'])
        self.assertFalse(pipeline.training_capacity(3,'a40')['rl'])
        self.assertTrue(pipeline.training_capacity(4,'a40')['rl'])
        self.assertTrue(pipeline.training_capacity(4,'a100')['rl'])

    def test_rl_only_manifest_still_has_explicit_sft_initializer(self):
        cfg=dict(training_data='/data/train.jsonl',training_base_model='/models/2b',models={'2b-rl':'/future/rl'})
        command=pipeline.sft_command(cfg,Path('/output'),'/output/checkpoint-20')
        self.assertIn('--nproc_per_node=2',command)
        self.assertEqual(command[command.index('--model')+1],'/models/2b')
        self.assertEqual(command[command.index('--epochs')+1],'1')
        self.assertEqual(command[command.index('--grad-accum')+1],'8')
        self.assertEqual(command[-2:],['--resume-from-checkpoint','/output/checkpoint-20'])

    def test_latest_complete_checkpoint_skips_truncated_new_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);older=make_checkpoint(root,20);newer=make_checkpoint(root,40)
            (newer/'global_step40/bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt').write_bytes(b'cut')
            self.assertEqual(pipeline.checkpoint(root),str(older))
            selected = pipeline.prepare_output(root, root / 'ready.json')
            self.assertEqual(selected, str(older))
            self.assertTrue(older.is_dir())
            self.assertFalse(newer.exists())
            preserved = list((root / 'incomplete-checkpoints').glob('checkpoint-40-*'))
            self.assertEqual(len(preserved), 1)
            self.assertEqual((preserved[0] / 'global_step40/bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt').read_bytes(), b'cut')

    def test_partial_slice_zero_exit_never_publishes_sft_model(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(pipeline,'D',Path(tmp)),patch.dict(os.environ,SLURM_JOB_ID='test'):
            root=Path(tmp)
            def run(*args,**kwargs):make_checkpoint(root/'training/sft',20)
            events=[]
            with patch.object(pipeline,'run_owned',side_effect=run),patch.object(pipeline,'model_files') as weights:
                result=pipeline.train(['a','b','c','d'],pipeline.time.monotonic()+3600,
                                      {'training_data':'/data/train.jsonl'},lambda *a,**k:events.append((a,k)),'a40')
            self.assertEqual(result['status'],'yielded')
            self.assertEqual(result['phase'],'sft')
            self.assertFalse((root/'training/sft-ready.json').exists())
            self.assertFalse((root/'training/rl-ready.json').exists())
            weights.assert_not_called()

    def test_sft_completed_on_two_gpus_waits_for_rl_capacity(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(pipeline,'D',Path(tmp)),patch.dict(os.environ,SLURM_JOB_ID='test'):
            root=Path(tmp)
            def run(*args,**kwargs):make_checkpoint(root/'training/sft',188)
            with patch.object(pipeline,'run_owned',side_effect=run),patch.object(pipeline,'model_files',return_value={'weights':10}),patch.object(pipeline,'start_owned') as popen:
                result=pipeline.train(['a','b'],pipeline.time.monotonic()+3600,
                                      {'training_data':'/data/train.jsonl'},lambda *a,**k:None,'h200')
            self.assertEqual(result['status'],'waiting_for_rl_capacity')
            self.assertTrue((root/'training/sft-ready.json').exists())
            self.assertFalse((root/'training/rl-ready.json').exists())
            popen.assert_not_called()

    def test_partial_rl_slice_does_not_publish_rl_ready(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(pipeline,'D',Path(tmp)),patch.dict(os.environ,SLURM_JOB_ID='test'):
            root=Path(tmp);(root/'training').mkdir()
            (root/'training/sft-ready.json').write_text(json.dumps(dict(files={'weights':10})))
            # Recipe is production code; copy it into the isolated CPU fixture.
            (root/'training_recipe.py').write_bytes((Path(__file__).parent/'training_recipe.py').read_bytes())
            def start(command,**kwargs):
                ready=Path(command[command.index('--state-file')+1]);ready.write_text(json.dumps(dict(pid=123)))
                return SimpleNamespace(pid=123,poll=lambda:None)
            def run(*args,**kwargs):make_checkpoint(root/'training/rl',5,118)
            with patch.object(pipeline,'model_files',return_value={'weights':10}),patch.object(pipeline,'start_owned',side_effect=start),patch.object(pipeline,'run_owned',side_effect=run),patch.object(pipeline,'stop_owned') as stop:
                result=pipeline.train(['a','b','c','d'],pipeline.time.monotonic()+3600,
                                      {'training_data':'/data/train.jsonl'},lambda *a,**k:None,'a100')
            self.assertEqual(result['status'],'yielded')
            self.assertEqual(result['phase'],'rl')
            self.assertFalse((root/'training/rl-ready.json').exists())
            stop.assert_called_once()

    def test_progress_ahead_of_committed_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);make_checkpoint(root,20)
            (root/'training-progress.json').write_text(json.dumps(dict(global_step=21,max_steps=188,complete=False)))
            with self.assertRaisesRegex(ValueError,'ahead'):pipeline.slice_result(root)

    def test_deadline_stops_before_next_long_step_and_requests_save(self):
        with patch.dict(sys.modules,{'transformers':SimpleNamespace(TrainerCallback=object)}):
            cb=AC.make_callback()
        cb.deadline=100;cb.step_started=85;cb.longest_step=0
        control=SimpleNamespace(should_save=False,should_training_stop=False)
        with patch.object(AC.time,'time',return_value=95):
            cb.on_step_end(None,SimpleNamespace(global_step=20,max_steps=188),control)
        self.assertTrue(control.should_save)
        self.assertTrue(control.should_training_stop)
        self.assertFalse(AC.progress_record(SimpleNamespace(global_step=20,max_steps=188))['complete'])
        self.assertTrue(AC.progress_record(SimpleNamespace(global_step=188,max_steps=188))['complete'])

    def test_rl_reward_functions_and_recipe_unchanged(self):
        previous=Path(__file__).parent.parent/'rl-4b'
        for relative in ['gu_sft/rl_judge.py','gu_sft/rl_paper_rewards.py','gu_sft/rl_trainer.py']:
            self.assertEqual((pipeline.CODE/relative).read_bytes(),(previous/'code'/relative).read_bytes())
        def definitions(path):
            tree=ast.parse(path.read_text())
            return {n.name:ast.dump(n,include_attributes=False) for n in tree.body
                    if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name!='main'}
        self.assertEqual(definitions(pipeline.CODE/'training/rl.py'),definitions(previous/'code/training/rl.py'))
        expected = (previous/'run.py').read_text().replace("'--save_steps', '5'", "'--save_steps', '10'")
        self.assertEqual((Path(__file__).parent/'training_recipe.py').read_text(), expected)

    def test_resume_uses_requested_save_interval_and_preserves_step(self):
        with patch.dict(sys.modules, {'transformers': SimpleNamespace(TrainerCallback=object)}):
            callback = AC.make_callback()
        callback.deadline = None
        state = SimpleNamespace(global_step=5, max_steps=118, save_steps=5)
        callback.on_train_begin(SimpleNamespace(save_steps=10), state, SimpleNamespace())
        self.assertEqual(state.save_steps, 10)
        self.assertEqual(state.global_step, 5)

if __name__=='__main__':unittest.main()
