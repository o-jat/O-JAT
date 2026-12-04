import os
import unittest
from unittest.mock import patch

from common import resolve_job_configuration
from training_recovery import job_configuration


class TaskConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.config = {'jobs': {
            '23847582': {'training_candidate': False, 'gpu_count': 4, 'walltime': '02:00:00',
                         'task_overrides': {'0': {'training_candidate': True, 'walltime': '06:00:00',
                                                 'retain_training_allocation': True,
                                                 'repair_notification_thread_id': 'owner'}}},
            '23847586': {'training_candidate': False, 'walltime': '2-00:00:00',
                         'evaluation_priority': ['4b-rl', '2b-rl']}}}

    def test_exact_task_routes_training_and_failure_recovery(self):
        with patch.dict(os.environ, SLURM_ARRAY_JOB_ID='23847582', SLURM_ARRAY_TASK_ID='0', SLURM_JOB_ID='24093295'):
            cfg = resolve_job_configuration(self.config)
            self.assertTrue(cfg['training_candidate'])
            self.assertTrue(cfg['retain_training_allocation'])
            self.assertEqual(cfg['walltime'], '06:00:00')
            self.assertEqual(cfg['gpu_count'], 4)
            self.assertEqual(job_configuration(self.config), cfg)

    def test_sibling_tasks_are_evaluation_only(self):
        for task in range(1, 182):
            cfg = resolve_job_configuration(self.config, '23847582', task)
            self.assertFalse(cfg['training_candidate'])
            self.assertNotIn('retain_training_allocation', cfg)
            self.assertEqual(cfg['walltime'], '02:00:00')

    def test_previous_training_task_now_prioritizes_four_b_evaluation(self):
        cfg = resolve_job_configuration(self.config, '23847586', '13')
        self.assertFalse(cfg['training_candidate'])
        self.assertEqual(cfg['evaluation_priority'][0], '4b-rl')
        self.assertEqual(cfg['walltime'], '2-00:00:00')


if __name__ == '__main__':
    unittest.main()
