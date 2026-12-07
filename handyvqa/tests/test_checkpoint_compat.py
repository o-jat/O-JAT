"""Released checkpoint aliases must reach the current training/evaluation tools."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from checkpoint_compat import normalize_tool_name, normalize_trajectory_text

ROOT = Path(__file__).resolve().parents[1]


class CheckpointCompatibilityTests(unittest.TestCase):
    def test_only_known_tool_names_are_aliased(self):
        self.assertEqual(normalize_tool_name('recog'), 'segment')
        self.assertEqual(normalize_tool_name('caption'), 'narrate')
        self.assertEqual(normalize_tool_name('track'), 'track')
        self.assertEqual(normalize_tool_name('unknown'), 'unknown')
        self.assertEqual(normalize_tool_name({}), {})

    def test_legacy_trajectory_migration_keeps_other_content(self):
        text = '<tool>{"name":"caption","arguments":{"objects":["cup"]}}</tool>'
        self.assertEqual(normalize_trajectory_text(text), text.replace('caption', 'narrate'))
        self.assertEqual(normalize_trajectory_text('recognition and captioning'), 'recognition and captioning')

    def test_both_policy_parsers_accept_legacy_and_current_calls(self):
        code = '''
import json
from gu_sft.data import parse_action
for name, canonical, args in [('recog','segment',{'num_scan_frames':5}),
                              ('segment','segment',{'num_scan_frames':5}),
                              ('caption','narrate',{'objects':['cup']}),
                              ('narrate','narrate',{'objects':['cup']}),
                              ('track','track',{'fps':3})]:
    text='<think>Inspect visible evidence.</think><tool>'+json.dumps(dict(name=name,arguments=args))+'</tool>'
    kind, action=parse_action(text)
    assert kind=='tool' and action['name']==canonical, action
try:
    parse_action('<think>Inspect.</think><tool>{"name":{},"arguments":{}}</tool>')
except ValueError:
    pass
else:
    raise AssertionError('Malformed tool name was accepted')
'''
        campaign = ROOT/'training_eval/source/handy-run/rl-4b2b-queue-20261116'
        for package in ('code', 'training-code'):
            with self.subTest(package=package):
                env = {**os.environ, 'PYTHONPATH': str(campaign/package)}
                subprocess.run([sys.executable, '-B', '-c', code], cwd=campaign/package,
                               env=env, check=True, capture_output=True, text=True)
