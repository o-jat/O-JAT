import errno
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import allocation_supervisor as supervisor


class SupervisorStorageTests(unittest.TestCase):
    def test_status_uses_independent_filesystem_after_quota_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'quota/24093295/dispatch'
            fallback = Path(tmp)/'fallback'
            original = supervisor.atomic
            def atomic(path, value):
                if str(path).startswith(str(Path(tmp)/'quota')):
                    raise OSError(errno.EDQUOT, 'Disk quota exceeded')
                original(path, value)
            with patch.object(supervisor, 'atomic', side_effect=atomic), \
                 patch.dict(os.environ, HANDY_SUPERVISOR_FALLBACK_ROOT=str(fallback)), \
                 patch('builtins.print', side_effect=OSError(errno.EDQUOT, 'Slurm log quota exceeded')):
                supervisor.record_status(root, {'status':'allocation_retained_awaiting_repair'})
            record = json.loads((fallback/'24093295/dispatch/status.json').read_text())
            self.assertEqual(record['status'], 'allocation_retained_awaiting_repair')
            self.assertIn('Disk quota exceeded', record['status_write_error'])

    def test_supervisor_survives_full_status_filesystems_and_stdout(self):
        now, launched, cleaned = [0], [], []
        def launch(*args, **kwargs):
            child = SimpleNamespace(pid=len(launched)+1, ownership_token='owned', poll=lambda:1)
            launched.append(child)
            return child
        def sleep(seconds):
            now[0] += seconds
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(supervisor, 'atomic', side_effect=OSError(errno.EDQUOT, 'quota exceeded')), \
             patch('builtins.print', side_effect=OSError(errno.EDQUOT, 'stdout quota exceeded')):
            runner = supervisor.Supervisor(['worker'], Path(tmp)/'job/dispatch', 4000,
                lambda:'unchanged', lambda:False, clock=lambda:now[0], sleep=sleep,
                launch=launch, cleanup=lambda p:cleaned.append(p.pid), survivors=lambda token:{})
            result = runner.run()
        self.assertEqual(result, 0)
        self.assertEqual(now[0], 4000)
        self.assertEqual(len(launched), 2)
        self.assertEqual(cleaned, [1, 2])


if __name__ == '__main__':
    unittest.main()
