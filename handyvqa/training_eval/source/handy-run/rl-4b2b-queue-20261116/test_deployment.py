"""CPU-only checks; never called by submitted jobs."""
import importlib.util
import json
import multiprocessing
import re
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from common import D, read, atomic, model_files
import dispatch
import train_pipeline

def other_claim(root, queue):
    rows = [{'question_id': str(i)} for i in range(10)]
    selected, handles = dispatch.claim(rows, '2b-base', 5, 'fingerprint', Path(root))
    queue.put(selected)
    for handle in handles:
        handle.close()

class DeploymentTests(unittest.TestCase):
    def test_preserved_gpu_requests_and_training_eligibility(self):
        for job, cfg in read(D / 'deployment.json')['jobs'].items():
            scheduler = (D / 'backups' / f'slurm-{job}.txt').read_text()
            count = int(re.search(r'ReqTRES=.*?gres/gpu=(\d+)', scheduler).group(1))
            self.assertEqual(cfg['gpu_count'], count)
            self.assertEqual(cfg['training_candidate'], count >= 4)

    def test_claims_disjoint_and_recover_after_release(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = [{'question_id': str(i)} for i in range(10)]
            selected, handles = dispatch.claim(rows, '2b-base', 5, 'fingerprint', root)
            ctx = multiprocessing.get_context('spawn')
            queue = ctx.Queue()
            proc = ctx.Process(target=other_claim, args=(folder, queue))
            proc.start()
            second = queue.get(timeout=10)
            proc.join(10)
            self.assertEqual(proc.exitcode, 0)
            self.assertFalse(set(selected) & set(second))
            self.assertEqual(set(selected + second), {str(i) for i in range(10)})
            atomic(root / 'results/2b-base/records/0.json', dict(question_id='0', model_label='2b-base',
                   config_hash='fingerprint', stop_reason='final_answer'))
            for handle in handles:
                handle.close()
            recovered, handles = dispatch.claim(rows, '2b-base', 10, 'fingerprint', root)
            self.assertEqual(set(recovered), {str(i) for i in range(1, 10)})
            for handle in handles:
                handle.close()

    def test_mismatched_result_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'record.json'
            atomic(p, dict(question_id='x', model_label='4b-rl', config_hash='old', stop_reason='final_answer'))
            with self.assertRaises(ValueError):
                dispatch.complete(p, 'x', '4b-rl', 'new')

    def test_unpublished_rl_is_not_ready(self):
        m = read(D / 'deployment.json')
        self.assertFalse(dispatch.ready('2b-rl', m))
        self.assertTrue(dispatch.ready('4b-rl', m))

    def test_incomplete_training_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'sft'
            output.mkdir()
            (output / 'partial').write_text('preserve')
            with patch.object(train_pipeline, 'checkpoint', return_value=None):
                self.assertIsNone(train_pipeline.prepare_output(output, Path(folder) / 'ready.json'))
            self.assertFalse(output.exists())
            self.assertEqual(next(Path(folder).glob('sft.incomplete-*')).joinpath('partial').read_text(), 'preserve')

    def test_published_model_shards_valid(self):
        m = read(D / 'deployment.json')
        for label in ('4b-rl',):
            self.assertTrue(model_files(m['models'][label]))

    def test_eval_protocol_and_base_tool_distinction(self):
        source = Path(read(D / 'deployment.json')['reference_code'])
        for name in ('rollout.py', 'tool_worker.py', 'vision.py', 'infer.py', 'data.py'):
            self.assertEqual((D / 'code/gu_sft' / name).read_bytes(), (source / 'code/gu_sft' / name).read_bytes())
        self.assertEqual((D / 'batch_engine.py').read_bytes(), (source / 'batch_engine.py').read_bytes())
        for hw in ('a100', 'a40'):
            base = read(D / 'config' / f'tools-{hw}-base.json')
            rl = read(D / 'config' / f'tools-{hw}-rl.json')
            self.assertEqual(base['stage2_model'], base['qwen_model'])
            self.assertNotEqual(rl['stage2_model'], rl['qwen_model'])

    def test_rl_reward_and_training_recipe_preserved(self):
        original = D.parent / 'rl-4b/code'
        for name in ('gu_sft/rl_judge.py', 'gu_sft/rl_paper_rewards.py', 'gu_sft/rl_trainer.py'):
            self.assertEqual((D / 'training-code' / name).read_bytes(), (original / name).read_bytes())
        expected = (D.parent / 'rl-4b/run.py').read_text().replace("'--save_steps', '5'", "'--save_steps', '10'")
        self.assertEqual((D / 'training_recipe.py').read_text(), expected)

if __name__ == '__main__':
    unittest.main()
