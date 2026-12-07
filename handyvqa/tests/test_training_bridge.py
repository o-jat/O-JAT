"""Validate fresh synthesized trajectories against the preserved training consumer."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import build_orchestrator_enhance_data
from test_distillation import Fixture

ROOT = Path(__file__).resolve().parents[1]


class TrainingBridgeTests(unittest.TestCase):
    def test_synthesized_data_passes_training_schema_and_trajectory_audit(self):
        fixture = Fixture()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        build_orchestrator_enhance_data.create_multi_round_dataset(fixture.input, fixture.output)
        package = ROOT/'training_eval/source/handy-run/rl-4b2b-queue-20261116/training-code'
        env = {**os.environ, 'PYTHONPATH': str(package)}
        result = subprocess.run([sys.executable, '-c',
            'import json,sys; from gu_sft.data import read_data,audit; '
            'print(json.dumps(audit(read_data(sys.argv[1]))))', str(fixture.output)],
            cwd=package, env=env, check=True, capture_output=True, text=True)
        summary = json.loads(result.stdout)
        self.assertEqual(summary['rows'], 4)
        self.assertEqual(summary['questions'], 1)
        self.assertEqual(summary['stages'], {'segment': 1, 'narrate': 1, 'track': 1, 'answer': 1})

    def test_generated_configuration_resolves_checkout_paths(self):
        import yaml
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'local.yaml'
            subprocess.run([sys.executable, str(ROOT/'scripts/configure_distillation.py'),
                            '--output', str(output)], check=True, capture_output=True)
            config = yaml.safe_load(output.read_text())
            self.assertEqual(config['distillation']['sam3_checkpoint'], str(ROOT/'_ckpts/sam3.pt'))
            self.assertNotIn('@REPO_ROOT@', output.read_text())
            again = subprocess.run([sys.executable, str(ROOT/'scripts/configure_distillation.py'),
                                    '--output', str(output)], capture_output=True)
            self.assertNotEqual(again.returncode, 0)
