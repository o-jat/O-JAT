from collections import defaultdict
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from trl import GRPOTrainer

from gu_sft.rl_logging import CompletionJournal, reward_components, summarize_completions
from gu_sft.rl_trainer import HandVQAGRPOTrainer, freeze_visual_parameters


def tool_row():
    return dict(task='handyvqa', question_id='q1', question_type='parts', turn_type='tool',
                expected_tool='narrate', tool_evidence=['segment'], gold_answer=None,
                option_count=None, images=[object()])


def samples():
    valid = '<think>Scan.</think><tool>{"name":"segment","arguments":{"num_scan_frames":1}}</tool>'
    texts = [valid]*4+[valid.replace('</think>', '</think>assistant')]*4
    prompt = [dict(role='user', content=[dict(type='image', image=object()), dict(type='text', text='Question')])]
    return [tool_row() for _ in texts], [prompt]*8, [[dict(role='assistant', content=s)] for s in texts], [[1, 2]]*8


class FreezeVisionTests(unittest.TestCase):
    def test_real_optimizer_step_changes_language_and_preserves_vision(self):
        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.visual = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
        model.model.language_model = torch.nn.Linear(2, 1)
        before = {name:p.detach().clone() for name, p in model.named_parameters()}
        report = freeze_visual_parameters(model)
        self.assertEqual(report['frozen_vision_tensors'], 4)
        self.assertEqual(report['frozen_vision_parameters'], 12)
        self.assertEqual(report['trainable_parameters'], 3)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
        model.model.language_model(model.model.visual(torch.ones(1, 2))).sum().backward()
        optimizer.step()
        for name, parameter in model.named_parameters():
            if '.visual.' in name:
                self.assertFalse(parameter.requires_grad)
                self.assertIsNone(parameter.grad)
                torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
        self.assertFalse(torch.equal(model.model.language_model.bias, before['model.language_model.bias']))

    def test_wrong_architecture_cannot_silently_skip_vision_freezing(self):
        with self.assertRaisesRegex(ValueError, 'no visual parameters'):
            freeze_visual_parameters(torch.nn.Linear(2, 1))


class CompletionLoggingTests(unittest.TestCase):
    def journal(self, root):
        return CompletionJournal(root, 0, 1, 'job-1', 8, dict(
            alpha1=.4, alpha2=.3, tool_wrong_stage_reward=.2, answer_partial_reward=.2))

    def test_saved_records_can_be_rescored_without_loading_a_model(self):
        with tempfile.TemporaryDirectory() as root:
            journal = self.journal(root)
            records = journal.generated(*samples(), step=0, microstep=0, generation=0)
            raw = [json.loads(s) for s in (Path(root)/'raw-completions-rank0.jsonl').read_text().splitlines()]
            self.assertEqual(len(raw), 8)
            self.assertNotIn('reward', raw[0])
            prompts = (Path(root)/'prompts-rank0.jsonl').read_text().splitlines()
            self.assertEqual(len(prompts), 1)
            self.assertEqual(json.loads(prompts[0])['messages'][0]['content'][0], {'type':'image'})
            scored = journal.scored(records, [.2]*4+[0.]*4, [1.]*4+[-1.]*4)
            saved = [json.loads(s) for s in (Path(root)/'completions-rank0.jsonl').read_text().splitlines()]
            for row in saved:
                self.assertAlmostEqual(reward_components(row['response'], row, row['reward_parameters'])['computed_reward'], row['reward'])
            summary = summarize_completions(scored, 8)
            self.assertEqual(summary['narrate']['parser_valid'], .5)
            self.assertEqual(summary['narrate']['stage_correct'], 0)
            self.assertEqual(summary['narrate']['zero_reward_variance'], 0)
            self.assertNotIn('option_correct', summary['all'])

    def test_reward_failure_keeps_the_raw_generation(self):
        with tempfile.TemporaryDirectory() as root:
            fake = object.__new__(HandVQAGRPOTrainer)
            fake.completion_journal = self.journal(root)
            fake.state = SimpleNamespace(global_step=0)
            fake._step, fake._generation_index = 0, 0
            with patch.object(GRPOTrainer, '_calculate_rewards', side_effect=RuntimeError('reward failed')):
                with self.assertRaisesRegex(RuntimeError, 'reward failed'):
                    HandVQAGRPOTrainer._calculate_rewards(fake, *samples())
            self.assertEqual(len((Path(root)/'raw-completions-rank0.jsonl').read_text().splitlines()), 8)
            self.assertFalse((Path(root)/'completions-rank0.jsonl').exists())

    def test_answer_diagnostics_separate_structure_from_option_correctness(self):
        row = dict(turn_type='answer', option_count=5, gold_answer=0)
        text = '<think>Evidence.</think><answer>{"report":"Seen.","answer":1,"confidence":0.9}</answer>'
        result = reward_components(text, row, {})
        self.assertTrue(result['parser_valid'])
        self.assertFalse(result['option_correct'])
        self.assertEqual(result['computed_reward'], .2)
        result = reward_components(text.replace('</think>', '</think>assistant'), row, {})
        self.assertTrue(result['json_valid'])
        self.assertTrue(result['schema_valid'])
        self.assertFalse(result['parser_valid'])
        self.assertEqual(result['computed_reward'], 0)

    def test_incomplete_groups_and_reward_mismatches_are_detected(self):
        with tempfile.TemporaryDirectory() as root:
            journal = self.journal(root)
            records = journal.generated(*samples(), step=0, microstep=0, generation=0)
            with self.assertRaisesRegex(ValueError, 'disagree'):
                journal.scored(records, [1.]*8, [0.]*8)
            good = journal.scored(records, [.2]*4+[0.]*4, [1.]*4+[-1.]*4)
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                summarize_completions(good[:-1], 8)

    def test_trainer_hooks_preserve_actual_rewards_and_advantages(self):
        with tempfile.TemporaryDirectory() as root:
            inputs, prompts, completions, ids = samples()
            trainer = object.__new__(HandVQAGRPOTrainer)
            trainer.completion_journal = self.journal(root)
            trainer._generation_index = 0
            trainer._step = 0
            trainer.state = SimpleNamespace(global_step=0)
            trainer.reward_weights = torch.ones(1)
            trainer.num_generations = 8
            trainer.model = SimpleNamespace(training=True)
            trainer.accelerator = SimpleNamespace(process_index=0, is_main_process=True)
            trainer._metrics = {'train':defaultdict(list)}
            actual = torch.tensor([[.2]]*4+[[0.]]*4)
            expected = dict(advantages=torch.tensor([1.]*4+[-1.]*4))
            def generate(self, rows):
                self._calculate_rewards(rows, prompts, completions, ids)
                return expected
            with patch.object(GRPOTrainer, '_calculate_rewards', return_value=actual), \
                    patch.object(GRPOTrainer, '_generate_and_score_completions', generate):
                result = trainer._generate_and_score_completions(inputs)
            self.assertIs(result, expected)
            self.assertEqual(trainer._metrics['train']['quality/narrate/parser_valid'], [.5])
            self.assertEqual(len((Path(root)/'completions-rank0.jsonl').read_text().splitlines()), 8)

    def test_reward_journal_moves_cpu_weights_to_reward_device(self):
        # Meta tensors exercise the cross-device boundary without allocating a GPU.
        with tempfile.TemporaryDirectory() as root:
            trainer = object.__new__(HandVQAGRPOTrainer)
            trainer.completion_journal = self.journal(root)
            trainer._generation_index = 0
            trainer._step = 0
            trainer.state = SimpleNamespace(global_step=0)
            trainer.reward_weights = torch.tensor([0.4, 0.6], device='cpu')
            trainer.answer_judge = None
            rewards = torch.empty((8, 2), device='meta')
            with patch.object(GRPOTrainer, '_calculate_rewards', return_value=rewards):
                actual = trainer._calculate_rewards(*samples())
            self.assertIs(actual, rewards)
            self.assertEqual(trainer._generation_rewards.device.type, 'meta')
            self.assertEqual(trainer._generation_rewards.shape, (8,))
            torch.testing.assert_close(trainer.reward_weights, torch.tensor([0.4, 0.6]))


if __name__ == '__main__':
    unittest.main()
