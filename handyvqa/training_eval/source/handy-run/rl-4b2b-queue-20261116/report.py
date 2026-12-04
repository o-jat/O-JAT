"""Read committed production records; separate coverage, validity and accuracy."""
import json
import sys
import time
from common import D, read, atomic
sys.path.insert(0, str(D / 'code'))
from gu_sft.evaluate_test import load_subset, score

def main():
    rows, prompts = load_subset(D / 'data')
    deployment = read(D / 'deployment.json')
    report = dict(campaign_id=D.name, observed_unix=time.time(), models={},
                  training={p.stem: read(p) for p in (D / 'training').glob('*-ready.json')},
                  workers=[read(p) for p in (D / 'state').glob('*/status.json')])
    for label in deployment['models']:
        records = [read(p) for p in (D / 'results' / label / 'records').glob('*.json')]
        value = score(rows, prompts, records)
        value.update(selected=len(rows), committed=len(records), remaining=len(rows)-len(records))
        report['models'][label] = value
    atomic(D / 'report.json', report)
    print(json.dumps(dict(campaign_id=D.name, training=report['training'], workers=report['workers'],
          models={k: dict(committed=v['committed'], remaining=v['remaining'], **v['metrics']['overall'])
                  for k, v in report['models'].items()}), indent=2))

if __name__ == '__main__':
    main()
