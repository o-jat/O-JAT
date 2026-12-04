import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import allocation_supervisor as supervisor
import training_recovery as recovery


class AllocationRecoveryTests(unittest.TestCase):
    def test_failed_rl_preserves_checkpoint_and_waits_for_changed_source(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(recovery, 'D', Path(tmp)), \
             patch.dict(os.environ, SLURM_JOB_ID='allocation13', SLURM_ARRAY_JOB_ID='23847586'):
            root = Path(tmp)
            checkpoint = root/'training/rl/checkpoint-5/optimizer.pt'
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b'preserved optimizer state')
            cfg = {'jobs': {'23847586': {'retain_training_allocation': True}}}
            events = []
            def status(phase, **fields):
                events.append(phase)
            def fail(*args, **kwargs):
                raise RuntimeError('injected RL failure')
            result = recovery.attempt(fail, ['a','b','c','d'], 9999, cfg, status, 'a40', 'old')
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(checkpoint.read_bytes(), b'preserved optimizer state')
            self.assertTrue(recovery.retain_for_repair(cfg, 'old', status))
            self.assertFalse(recovery.retain_for_repair(cfg, 'fixed', status))
            self.assertEqual(events, ['training_failed_allocation_retained']*2)
            self.assertEqual(len(list((root/'training/failures').glob('*.json'))), 1)

    def test_notification_failure_is_durable_and_not_repeated(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(recovery, 'D', Path(tmp)), \
             patch.dict(os.environ, SLURM_JOB_ID='allocation13', SLURM_ARRAY_JOB_ID='23847586', SLURM_ARRAY_TASK_ID='13'):
            cfg = {'jobs': {'23847586': {'repair_notification_thread_id': 'exact-thread',
                                       'repair_notification_cli': '/fake/codex'}}}
            failure = dict(source_manifest_sha256='version1', error='real failure evidence')
            with patch.object(recovery.subprocess, 'run', side_effect=subprocess.TimeoutExpired('codex', 20)) as notify:
                recovery.notify_failure(failure, cfg)
                recovery.notify_failure(failure, cfg)
            notify.assert_called_once()
            command = notify.call_args.args[0]
            self.assertEqual(command[:4], ['/fake/codex', 'queue', '--thread', 'exact-thread'])
            self.assertIn('--resume', command)
            record = json.loads(next((Path(tmp)/'training/repair-notifications').glob('*.json')).read_text())
            self.assertEqual(record['status'], 'notification_failed_or_uncertain')
            self.assertEqual(record['failure'], failure)

    def test_failure_gate_does_not_change_other_jobs_policy(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(recovery, 'D', Path(tmp)), \
             patch.dict(os.environ, SLURM_JOB_ID='other', SLURM_ARRAY_JOB_ID='other'):
            self.assertFalse(recovery.retain_for_repair({'jobs': {'other': {}}}, 'source', lambda *a, **k: None))

    def run_supervisor(self, repair, bootstrap=False):
        now = [0]
        launched, cleaned, events, notifications = [], [], [], []
        def launch(*args, **kwargs):
            child = SimpleNamespace(pid=len(launched)+1, ownership_token=str(len(launched)),
                                    poll=lambda: 0 if len(launched) >= 3 else 1)
            launched.append(child)
            return child
        def sleep(seconds):
            now[0] += seconds
        with tempfile.TemporaryDirectory() as tmp:
            runner = supervisor.Supervisor(['worker'], tmp, 4000,
                lambda: 'fixed' if repair and now[0] >= 150 else 'old',
                lambda: len(launched) >= 3, bootstrap=bootstrap,
                clock=lambda: now[0], sleep=sleep, launch=launch,
                cleanup=lambda child: cleaned.append(child.pid), survivors=lambda token: {},
                failure_notify=lambda code: notifications.append(code))
            runner.status = lambda phase, **fields: events.append((phase, now[0]))
            self.assertEqual(runner.run(), 0)
        self.assertEqual(notifications, [1, 1])
        return launched, cleaned, events, now[0]

    def test_worker_crashes_retain_allocation_then_restart_after_repair(self):
        launched, cleaned, events, elapsed = self.run_supervisor(repair=True)
        self.assertEqual(len(launched), 3)
        self.assertEqual(cleaned, [1,2,3])
        self.assertIn('allocation_retained_awaiting_repair', [p for p,t in events])
        self.assertEqual(events[-1][0], 'campaign_complete')
        self.assertGreaterEqual(elapsed, 150)

    def test_no_repair_retains_allocation_until_deadline_without_retry_loop(self):
        launched, cleaned, events, elapsed = self.run_supervisor(repair=False)
        self.assertEqual(len(launched), 2)
        self.assertEqual(elapsed, 4000)
        self.assertEqual(events[-1][0], 'allocation_deadline_reached')

    def test_bootstrap_crashes_also_retain_allocation_until_repaired(self):
        launched, cleaned, events, elapsed = self.run_supervisor(repair=True, bootstrap=True)
        self.assertEqual(len(launched), 3)
        self.assertIn('allocation_retained_awaiting_repair', [p for p,t in events])
        self.assertEqual(events[-1][0], 'bootstrap_complete')


if __name__ == '__main__':
    unittest.main()
