import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import common
from training_handoff import successful_training_job


class TrainingHandoffTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        validator = self.root/'training-code/gu_sft/rl_checkpoint.py'
        validator.parent.mkdir(parents=True)
        shutil.copy2(Path(__file__).parent/'training-code/gu_sft/rl_checkpoint.py', validator)
        spec = importlib.util.spec_from_file_location('test_handoff_checkpoint', validator)
        self.cp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.cp)

    def checkpoint(self, job='23886709', step=5):
        folder = self.root/f'training/rl/checkpoint-{step}'
        folder.mkdir(parents=True)
        (folder/'trainer_state.json').write_text(json.dumps({'global_step':step}))
        for name in ['rng_state.pth','optimizer.pt','scheduler.pt','model.safetensors']:
            (folder/name).write_bytes(b'CPU-test checkpoint inventory')
        with patch.dict(os.environ, SLURM_JOB_ID=job):
            self.cp.mark_checkpoint_complete(folder, 1, False)
        return folder

    def test_no_handoff_before_a_real_complete_checkpoint(self):
        self.assertFalse(successful_training_job('23886709', root=self.root))
        folder = self.checkpoint()
        marker = folder/'checkpoint_complete.json'
        self.assertTrue(successful_training_job('23886709', root=self.root))
        marker.unlink()
        self.assertFalse(successful_training_job('23886709', root=self.root))

    def test_reject_wrong_owner_insufficient_progress_or_truncated_save(self):
        self.checkpoint(job='24093295', step=5)
        folder = self.checkpoint(step=1)
        self.assertFalse(successful_training_job('23886709', root=self.root))
        folder = self.checkpoint(step=10)
        (folder/'optimizer.pt').write_bytes(b'cut')
        self.assertFalse(successful_training_job('23886709', root=self.root))

    def test_primary_transitions_to_eval_only_when_backup_checkpoint_is_valid(self):
        cfg = {'jobs': {'23847582': {'training_candidate':False,
            'task_overrides': {'0': {'training_candidate':True, 'retain_training_allocation':True,
                                   'yield_training_after_job':'23886709', 'handoff_minimum_steps':5}}},
                       '23886709': {'training_candidate':True, 'retain_training_allocation':True}}}
        with patch.object(common, 'D', self.root):
            self.assertTrue(common.resolve_job_configuration(cfg,'23847582','0')['training_candidate'])
            self.checkpoint()
            actual = common.resolve_job_configuration(cfg,'23847582','0')
            self.assertFalse(actual['training_candidate'])
            self.assertFalse(actual['retain_training_allocation'])
            self.assertTrue(actual['training_handoff_verified'])
            self.assertTrue(common.resolve_job_configuration(cfg,'23886709','single')['training_candidate'])
            self.assertFalse(common.resolve_job_configuration(cfg,'23847582','1')['training_candidate'])


if __name__ == '__main__':
    unittest.main()
