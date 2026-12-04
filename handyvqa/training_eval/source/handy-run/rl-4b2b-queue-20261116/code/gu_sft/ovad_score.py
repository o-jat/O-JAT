"""Score frozen O-VAD predictions in a separate process with the held-out key."""
import argparse
from collections import Counter
import json
from pathlib import Path
from .ovad_blind import sha, save, validate_record


def score(root, key):
    root = Path(root)
    plan = json.loads((root/'plan.json').read_text())
    frozen = json.loads((root/'predictions.frozen.json').read_text())
    if sha(root/'predictions.jsonl') != frozen['sha256']:
        raise ValueError('Frozen prediction checksum mismatch')
    public = {r['question_id']:r for r in plan['items']}
    rows = [json.loads(x) for x in (root/'predictions.jsonl').read_text().splitlines()]
    if len(rows) != len(public) or len({r['question_id'] for r in rows}) != len(rows):
        raise ValueError('Incomplete or duplicate predictions')
    for row in rows:
        validate_record(row, public[row['question_id']])
    # The key is opened only after frozen predictions have been validated.
    annotations = [json.loads(x) for x in Path(key).read_text().splitlines() if x.strip()]
    gold = {r['question_id']:r for r in annotations}
    if len(gold) != len(annotations) or set(gold) != set(public):
        raise ValueError('Key must contain each expected ID exactly once')
    counts = {}
    details = []
    for row in rows:
        truth = gold[row['question_id']]
        item = public[row['question_id']]
        if truth['question'] != item['question'] or truth['options'] != item['options']:
            raise ValueError('Question or option order differs from held-out key')
        accepted = truth['answer_idx']
        if (not isinstance(accepted, list) or not accepted
                or any(type(x) is not int or not 0 <= x < len(item['options']) for x in accepted)):
            raise ValueError('Invalid accepted-answer indices')
        correct = row['status'] == 'answered' and row['answer'] in accepted
        for category in ['overall', item['question_type']]:
            c = counts.setdefault(category, Counter())
            c['total'] += 1; c['correct'] += int(correct); c[row['status']] += 1
        details.append(dict(question_id=row['question_id'], correct=correct, accepted_indices=accepted))
    metrics = {k: dict(v, accuracy=v['correct']/v['total']) for k,v in counts.items()}
    result = dict(metrics=metrics, predictions_sha256=frozen['sha256'], key_sha256=sha(key),
                  denominator_policy='All 545 questions; abstentions, failures and timeouts are incorrect',
                  per_question=details)
    if (root/'metrics.json').exists():
        raise FileExistsError('Metrics already exist')
    save(root/'metrics.json', result)
    print(json.dumps(metrics, indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True); p.add_argument('--key',required=True)
    args=p.parse_args(); score(args.root,args.key)


if __name__ == '__main__': main()
