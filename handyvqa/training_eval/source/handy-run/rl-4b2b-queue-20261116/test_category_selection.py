from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import dispatch
import category_selection as c
from common import atomic


class CategorySelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rows = [dict(question_id=f'{cat}_{i}', question_type=cat)
                     for cat in ['a', 'b', 'c'] for i in range(10)]
        self.policy = dict(mode='category_deficit', config_hash='cfg', seed='fixed',
                           membership_sha256=c.membership_hash(self.rows),
                           category_counts=dict(Counter(r['question_type'] for r in self.rows)))
        atomic(self.root/'selection-policy.json', self.policy)
        self.handles = []
        self.addCleanup(lambda: [h.close() for h in self.handles])

    def commit(self, qid, reason='final_answer'):
        atomic(self.root/'results/model/records'/f'{qid}.json',
               dict(question_id=qid, model_label='model', config_hash='cfg', stop_reason=reason))

    def claim(self, n):
        ids, handles = dispatch.claim(self.rows, 'model', n, 'cfg', self.root)
        self.handles.extend(handles)
        return ids

    def test_corrects_existing_skew_and_counts_failures_as_coverage(self):
        for i in range(8):self.commit(f'a_{i}', 'final_answer_invalid' if i == 0 else 'final_answer')
        ids = self.claim(16)
        self.assertEqual(Counter(i.split('_')[0] for i in ids), {'b': 8, 'c': 8})
        self.assertEqual(len(set(ids)), 16)

    def test_inflight_counts_prevent_overallocating_category(self):
        for i in range(6):
            h = dispatch.lock(self.root/'results/model/locks'/f'a_{i}.lock')
            self.handles.append(h)
        ids = self.claim(12)
        self.assertEqual(Counter(i.split('_')[0] for i in ids), {'b': 6, 'c': 6})

    def test_parallel_claims_are_disjoint_and_jointly_balanced(self):
        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(self.claim, 5) for _ in range(2)]
            groups = [f.result() for f in futures]
        self.assertFalse(set(groups[0]) & set(groups[1]))
        counts = Counter(q.split('_')[0] for g in groups for q in g)
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_rejects_wrong_population_before_claiming(self):
        rows = self.rows[:-1]
        with self.assertRaises(ValueError):dispatch.claim(rows, 'model', 5, 'cfg', self.root)
        self.assertFalse(list((self.root/'results/model/locks').glob('*.lock')))

    def test_order_does_not_depend_on_dataset_rotation(self):
        before = self.claim(5)
        for h in self.handles:h.close()
        self.handles.clear()
        self.rows = self.rows[9:] + self.rows[:9]
        self.assertEqual(before, self.claim(5))

    def test_failed_decision_write_releases_claims(self):
        with patch.object(dispatch, 'atomic', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):self.claim(5)
        self.assertEqual(len(self.claim(30)), 30)


if __name__ == '__main__':unittest.main()
