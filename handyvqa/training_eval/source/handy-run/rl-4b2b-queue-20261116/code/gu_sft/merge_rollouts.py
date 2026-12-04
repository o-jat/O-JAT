"""Merge disjoint shards with matching provenance; never silently omit questions."""
import argparse
import json
from pathlib import Path
import statistics
import uuid
import os

from .rollout import atomic_json, load_test_prompts, sha256


def merge(root, test_dir, allow_partial=False, *, allow_simulation=False):
    root = Path(root)
    expected = [r['question_id'] for r in load_test_prompts(test_dir)]
    expected_set = set(expected)
    plans, records = set(), {}
    reference = None
    manifests = sorted(root.glob('shard-*/run.json'))
    if not manifests:
        raise ValueError('No shard manifests')
    for file in manifests:
        identity = json.loads(file.read_text())
        if identity['prompts_sha256'] != sha256(Path(test_dir) / 'test_prompts.jsonl'):
            raise ValueError('Shard prompt checksum differs from requested test set')
        ids = identity.pop('question_ids')
        if len(ids) != len(set(ids)) or plans.intersection(ids) or not set(ids) <= expected_set:
            raise ValueError('Overlapping, duplicate or unknown shard question IDs')
        plans.update(ids)
        if reference is None:
            reference = identity
        elif reference != identity:
            raise ValueError('Shard model/data/code/config provenance differs')
        for record in (file.parent / 'records').glob('*.json'):
            value = json.loads(record.read_text())
            if value.get('simulation_only') and not allow_simulation:
                raise ValueError('Simulated records cannot be merged as real evaluation')
            qid = value['question_id']
            if qid not in ids or record.stem != qid or qid in records:
                raise ValueError('Record does not belong to a unique shard')
            records[qid] = value
    if not allow_partial and (plans != expected_set or set(records) != expected_set):
        raise ValueError(f'Incomplete evaluation: {len(records)}/{len(expected)} records; resume unfinished shards')
    target = root / ('predictions.partial.jsonl' if allow_partial else 'predictions.jsonl')
    if target.exists():
        raise ValueError(f'Merged output already exists: {target}')
    temporary = root / (uuid.uuid4().hex + '.tmp')
    with temporary.open('x') as stream:
        for qid in expected:
            if qid in records:
                stream.write(json.dumps(records[qid], ensure_ascii=True) + '\n')
    os.replace(temporary, target)
    elapsed = [r['elapsed_seconds'] for r in records.values() if 'elapsed_seconds' in r]
    report = dict(expected=len(expected), received=len(records), complete=set(records)==expected_set,
                  seconds_per_question_mean=statistics.mean(elapsed) if elapsed else None,
                  seconds_per_question_median=statistics.median(elapsed) if elapsed else None,
                  question_gpu_hours=2*sum(elapsed)/3600,
                  cost_excludes_startup_idle_and_interrupted_attempts=True)
    if any(r.get('simulation_only') for r in records.values()):
        report.update(simulation_only=True, question_gpu_hours=None)
    atomic_json(target.with_suffix('.summary.json'), report)
    return target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True)
    p.add_argument('--test-dir', required=True)
    p.add_argument('--allow-partial', action='store_true')
    a = p.parse_args()
    print(merge(a.root, a.test_dir, a.allow_partial))


if __name__ == '__main__':
    main()
