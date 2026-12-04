import copy
import os
import types
import unittest
from unittest.mock import patch

from task_devices import configure_devices, device_pair, stage_environment, worker_environment, without_device_settings
from task_resume import checkpoint_configuration, resolve_run


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {'distillation': {'sam3_gpu': 0, 'tracking_gpu': 1, 'sample_interval': 2}}

    def test_stage_environments_are_separate(self):
        base = {'CUDA_VISIBLE_DEVICES': '0', 'KEEP': 'yes'}
        self.assertEqual(stage_environment(self.cfg, 'sam3', base)['CUDA_VISIBLE_DEVICES'], '0')
        env = stage_environment(self.cfg, 'tracking', base)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '1')
        self.assertEqual(env['KEEP'], 'yes')
        self.assertEqual(base['CUDA_VISIBLE_DEVICES'], '0')
        self.assertEqual(worker_environment(0, [0], env)['CUDA_VISIBLE_DEVICES'], '1')

    def test_legacy_worker_routing_is_unchanged(self):
        self.assertEqual(worker_environment(1, [0, 2], {})['CUDA_VISIBLE_DEVICES'], '2')
        self.assertEqual(stage_environment({}, 'tracking', {'CUDA_VISIBLE_DEVICES': '3'}), {'CUDA_VISIBLE_DEVICES': '3'})

    def test_native_worker_preserves_the_pinned_gpu(self):
        from TubeletGraph import run
        with patch.dict(os.environ, {'OVAD_TRACKING_GPU': '1', 'CUDA_VISIBLE_DEVICES': '1'}), patch.object(run, 'run_command') as call:
            run.run_worker(['python', 'worker.py'], 'worker', 0, [0])
        self.assertEqual(call.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '1')

    def test_resume_routes_semantic_subprocess_to_tracking_gpu(self):
        import task_resume
        checkpoint = {'complete': False, 'instances': 1, 'config_path': '/tmp/config.yaml',
                      'pred_name': 'sample', 'mask_frame_id': 0}
        cfg = copy.deepcopy(self.cfg)
        cfg['distillation']['tracking_python'] = 'worker-python'
        with patch.object(task_resume.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0)) as call, patch.object(
                task_resume, 'tracking_checkpoint', return_value={'complete': True, 'directory': '/tmp/pred'}):
            result = task_resume.resume_tracking('/tmp', cfg, '/tmp', 'sample', {}, 'model', checkpoint=checkpoint)
        self.assertEqual(result, '/tmp/pred')
        self.assertEqual(call.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '1')

    def test_invalid_devices_and_pinned_parallelism_fail(self):
        for value in (-1, True, '1', None):
            cfg = copy.deepcopy(self.cfg)
            cfg['distillation']['tracking_gpu'] = value
            with self.assertRaises(ValueError):
                device_pair(cfg)
        with self.assertRaises(ValueError):
            worker_environment(0, [0, 1], {'OVAD_TRACKING_GPU': '1'})

    def test_routing_does_not_change_old_checkpoint_identity(self):
        old = without_device_settings(self.cfg)
        record = resolve_run(old, 'model', '')
        self.assertEqual(resolve_run(self.cfg, 'model', '', record)['signature'], record['signature'])
        self.assertEqual(checkpoint_configuration(old), checkpoint_configuration(self.cfg))
        self.assertIn('tracking_gpu', self.cfg['distillation'])

    def test_configure_routes_parent_before_cuda_initialization(self):
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_initialized=lambda: False))
        with patch.dict('sys.modules', torch=torch), patch.dict(os.environ, {}, clear=True):
            configure_devices(self.cfg)
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '0')
            self.assertEqual(os.environ['OVAD_TRACKING_GPU'], '1')

    def test_retargeting_initialized_cuda_fails(self):
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_initialized=lambda: True))
        with patch.dict('sys.modules', torch=torch), patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                configure_devices(self.cfg)
