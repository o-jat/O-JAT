from collections import Counter
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import category_selection as c
import dispatch
from common import atomic


class AllocationSelectionTests(unittest.TestCase):
    def test_real_quotas_cover_objects_and_all_positive_categories_first(self):
        policy = json.loads((Path(__file__).parent/'allocation-selection.json').read_text())
        target = {'action':90, 'process':89, 'location':93, 'state':92, 'parts':93, 'objects':46}
        for assignment in policy['jobs'].values():
            quotas = assignment['new_sample_quotas']
            progress = Counter()
            available = {k:list(range(v)) for k,v in target.items()}
            sequence = []
            for _ in range(sum(quotas.values())):
                cat = c.horizon_category(assignment, progress, available, target)
                sequence.append(cat); progress[cat] += 1; available[cat].pop()
            positive = {k for k,v in quotas.items() if v}
            self.assertEqual(sequence[0], 'objects')
            self.assertEqual(set(sequence[:len(positive)]), positive)
            self.assertEqual(progress, +Counter(quotas))
            self.assertIsNone(c.horizon_category(assignment, progress, available, target))

    def test_real_claims_account_for_prior_claims_and_do_not_duplicate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [dict(question_id=f'{cat}_{i}', question_type=cat)
                    for cat in ['state','action','objects'] for i in range(10)]
            target = {'state':10,'action':10,'objects':10}
            base = ['state_0','state_1','state_2','state_3']
            assignment = dict(model_label='model', baseline_ids=base,
                baseline_category_counts={'state':4}, new_sample_quotas={'state':0,'action':3,'objects':3})
            atomic(root/'selection-policy.json',dict(mode='category_deficit',config_hash='cfg',
                membership_sha256=c.membership_hash(rows),category_counts=target,seed='fixed'))
            atomic(root/'allocation-selection.json',dict(config_hash='cfg',
                membership_sha256=c.membership_hash(rows),jobs={'123':assignment}))
            for qid in base:
                atomic(root/'results/model/records'/f'{qid}.json',dict(question_id=qid,
                    model_label='model',config_hash='cfg',stop_reason='final_answer'))
            handles=[]
            try:
                with patch.dict(os.environ,SLURM_JOB_ID='123'):
                    first,h=dispatch.claim(rows,'model',2,'cfg',root);handles.extend(h)
                    second,h=dispatch.claim(rows,'model',4,'cfg',root);handles.extend(h)
                self.assertFalse(set(first)&set(second))
                self.assertEqual(Counter(q.split('_')[0] for q in first+second),{'action':3,'objects':3})
                decisions=[json.loads(p.read_text()) for p in (root/'results/model/selection-decisions').glob('*.json')]
                self.assertTrue(all(v['allocation_horizon']['job']=='123' for v in decisions))
                self.assertTrue(any(sum(v['allocation_horizon']['admitted_before'].values())==2 for v in decisions))
            finally:
                for h in handles:h.close()

    def test_exhausted_category_does_not_block_other_quotas(self):
        assignment=dict(new_sample_quotas={'a':3,'b':2},baseline_category_counts={})
        self.assertEqual(c.horizon_category(assignment,Counter(),{'a':[],'b':[1]}, {'a':5,'b':5}), 'b')

    def test_quota_counts_held_work_without_repeating_coverage_round(self):
        assignment=dict(new_sample_quotas={'a':9,'b':1},baseline_category_counts={})
        self.assertEqual(c.horizon_category(assignment,Counter(a=1),{'a':[1],'b':[2]}, {'a':5,'b':5}), 'b')


if __name__ == '__main__':unittest.main()
